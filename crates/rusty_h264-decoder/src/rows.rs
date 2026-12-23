//! Reference pictures that are read while they are still being decoded.
//!
//! A frame thread owns the [`PicWriter`] of its picture and shows each macroblock
//! row once the loop filter can't change it any more. Pictures predicted from it
//! hold the [`SharedPic`] and wait for just the rows they read.

use crate::mb16::cpystat;
use crate::sync::{Arc, Condvar, CondvarPf, Mutex, MutexPf, Once};
use crate::{Motion, CPAD, LPAD};
use alloc::{boxed::Box, vec::Vec};
use core::sync::atomic::{AtomicUsize, Ordering};
use rusty_h264_accel::{GrowPlane, PlaneWriter};

/// Rows at the bottom of a filtered macroblock row that the filter of the next
/// one still changes: three of luma, one of chroma (§8.7). Even, for chroma.
const UNSETTLED: usize = 4;

/// Luma rows of a reference, from the top of the picture, that predicting the
/// `h` rows at `y` with the vertical vector `mv_y` reads: the block, and three
/// more for the six-tap filter. Enough for the chroma of the same block too. A
/// block above the picture reads its first row, of chroma too.
#[inline]
pub(crate) fn rows_read(y: usize, h: usize, mv_y: i32) -> usize {
    (y as isize + (mv_y >> 2) as isize + h as isize + 3).max(2) as usize
}

/// A picture that others may read before it is complete.
#[derive(Debug)]
pub(crate) struct SharedPic {
    planes: [Arc<GrowPlane>; 3],
    /// Luma rows that are final. All of them once the picture is complete.
    rows: AtomicUsize,
    ch: usize,
    #[cfg(debug_assertions)]
    len: [usize; 3],
    /// One for each macroblock row, there before the row's samples are.
    motion: Box<[Once<Motion>]>,
    lock: Mutex<()>,
    grew: Condvar,
}

impl SharedPic {
    /// Waits until `rows` luma rows are final (the whole picture, if it has fewer).
    #[inline]
    pub fn wait(&self, rows: usize) {
        let rows = rows.min(self.ch);
        if self.rows.load(Ordering::Acquire) < rows {
            self.wait_slow(rows);
        }
    }

    #[cold]
    #[inline(never)]
    fn wait_slow(&self, rows: usize) {
        let mut g = self.lock.lock_pf();
        while self.rows.load(Ordering::Acquire) < rows {
            g = self.grew.wait_pf(g);
        }
    }

    /// Padded plane `c` (0 = Y), at least down to luma row `rows`.
    #[inline]
    pub fn plane(&self, c: usize, rows: usize) -> &[u8] {
        self.wait(rows);
        let plane = self.planes[c].get();
        // Which rows are there by now is a matter of timing. Tests get only those
        // that were asked for, so that asking for too few fails every time.
        #[cfg(debug_assertions)]
        if rows < self.ch {
            let (h, pad, rows) = if c == 0 { (self.ch, LPAD, rows) } else { (self.ch / 2, CPAD, rows / 2) };
            let stride = self.len[c] / (h + 2 * pad);
            return &plane[..(pad + rows) * stride];
        }
        plane
    }

    /// The motion of macroblock row `mb_y`.
    #[inline]
    pub fn motion(&self, mb_y: usize) -> &Motion {
        const NONE: &Motion = &Motion::NONE;
        self.wait((mb_y + 1) * 16 - UNSETTLED);
        self.motion.get(mb_y).and_then(Once::get).unwrap_or(NONE)
    }

    fn show(&self, rows: usize) {
        let _g = self.lock.lock_pf();
        self.rows.store(rows, Ordering::Release);
        self.grew.notify_all();
    }
}

/// Fills one [`SharedPic`]. Dropped before the end (an error, a panic), it completes
/// the picture with what it has, so nobody waits for ever.
#[derive(Debug)]
pub(crate) struct PicWriter {
    planes: [PlaneWriter; 3],
    pic: Arc<SharedPic>,
    cw: usize,
    /// Motion rows of an earlier picture, for their allocations.
    spare: Vec<Motion>,
}

impl PicWriter {
    /// For a picture of `cw` x `ch`, in the memory of an earlier one of that size
    /// if `old` has one that nobody holds any more.
    pub fn new(cw: usize, ch: usize, old: &mut Vec<Arc<SharedPic>>) -> Self {
        let len = |pad: usize, w: usize, h: usize| (w + 2 * pad) * (h + 2 * pad);
        let lens = [
            len(LPAD, cw, ch),
            len(CPAD, cw / 2, ch / 2),
            len(CPAD, cw / 2, ch / 2),
        ];
        let mut spare = Vec::new();
        let mut planes = lens.map(|_| None);
        // Pictures of another size would never fit again.
        old.retain(|p| p.ch == ch && p.planes[0].get().len() == lens[0] || Arc::strong_count(p) > 1);
        if let Some(i) = old.iter().position(|p| Arc::strong_count(p) == 1) {
            if let Ok(pic) = Arc::try_unwrap(old.swap_remove(i)) {
                spare = pic.motion.into_vec().into_iter().filter_map(Once::into_inner).collect();
                planes = pic.planes.map(PlaneWriter::reuse);
            }
        }
        let mut lens = lens.into_iter();
        let planes = planes.map(|p| {
            let n = lens.next().unwrap_or(0);
            p.filter(|p| p.capacity() == n).unwrap_or_else(|| {
                cpystat::note(&cpystat::PLANE_MISS, n);
                PlaneWriter::new(n)
            })
        });
        let pic = Arc::new(SharedPic {
            planes: [planes[0].reader(), planes[1].reader(), planes[2].reader()],
            rows: AtomicUsize::new(0),
            ch,
            #[cfg(debug_assertions)]
            len: [planes[0].capacity(), planes[1].capacity(), planes[2].capacity()],
            motion: (0..ch / 16).map(|_| Once::new()).collect(),
            lock: Mutex::new(()),
            grew: Condvar::new(),
        });
        old.push(Arc::clone(&pic));
        Self { planes, pic, cw, spare }
    }

    pub fn pic(&self) -> &Arc<SharedPic> {
        &self.pic
    }

    /// Shows macroblock rows up to `mb_rows`, whose filtering is done, except for
    /// the last few pixel rows, which the next macroblock row's filter reaches.
    /// `motion` makes the motion of one of them, out of a spare one.
    pub fn filtered(&mut self, rec: [&[u8]; 3], mb_rows: usize, motion: impl Fn(usize, Motion) -> Motion) {
        let rows = (mb_rows * 16).saturating_sub(UNSETTLED);
        if rows > self.pic.rows.load(Ordering::Relaxed) && rows < self.pic.ch {
            self.copy(rec, rows, motion);
            self.pic.show(rows);
        }
    }

    /// Completes the picture.
    pub fn finish(mut self, rec: [&[u8]; 3], motion: impl Fn(usize, Motion) -> Motion) {
        self.copy(rec, self.pic.ch, motion);
        // `drop` adds the rows below the picture and wakes the others.
    }

    /// Copies the luma rows up to `rows`, and their chroma, with the edge samples
    /// repeated to the sides and above. And the motion.
    fn copy(&mut self, rec: [&[u8]; 3], rows: usize, motion: impl Fn(usize, Motion) -> Motion) {
        let done = self.pic.rows.load(Ordering::Relaxed);
        for mb_y in done.div_ceil(16)..rows.div_ceil(16) {
            if let Some(row) = self.pic.motion.get(mb_y) {
                let _ = row.set(motion(mb_y, self.spare.pop().unwrap_or(Motion::NONE)));
            }
        }
        for (c, (plane, rec)) in self.planes.iter_mut().zip(rec).enumerate() {
            let (w, pad, from, to) = match c {
                0 => (self.cw, LPAD, done, rows),
                _ => (self.cw / 2, CPAD, done / 2, rows / 2),
            };
            let Some(src) = rec.get(from * w..to * w) else {
                continue;
            };
            let stride = w + 2 * pad;
            let above = if from == 0 { pad } else { 0 };
            plane.append((above + to - from) * stride, |_, out| {
                let (top, out) = out.split_at_mut(above * stride);
                for (src, out) in src.chunks_exact(w).zip(out.chunks_exact_mut(stride)) {
                    let (Some(&first), Some(&last)) = (src.first(), src.last()) else {
                        continue;
                    };
                    out[..pad].fill(first);
                    out[pad..pad + w].copy_from_slice(src);
                    out[pad + w..].fill(last);
                }
                if let Some(first) = out.get(..stride) {
                    top.chunks_exact_mut(stride).for_each(|row| row.copy_from_slice(first));
                }
            });
        }
    }
}

impl Drop for PicWriter {
    fn drop(&mut self) {
        for (c, plane) in self.planes.iter_mut().enumerate() {
            let stride = if c == 0 { self.cw + 2 * LPAD } else { self.cw / 2 + 2 * CPAD };
            let left = plane.capacity() - plane.reader().get().len();
            plane.append(left, |done, out| {
                // The last row again: right below the picture, and the best there
                // is in a picture that was cut short.
                match done.len().checked_sub(stride).and_then(|at| done.get(at..)) {
                    Some(last) => out.chunks_exact_mut(stride).for_each(|row| row.copy_from_slice(last)),
                    None => out.fill(128),
                }
            });
        }
        self.pic.show(self.pic.ch);
    }
}
