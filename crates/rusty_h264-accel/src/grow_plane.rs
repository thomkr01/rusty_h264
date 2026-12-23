//! A byte buffer that one thread fills from the front while others read the part
//! that is already final. The decoder's frame threads share reference pictures
//! this way: a picture can be predicted from while its lower rows are decoded.
//!
//! `[0, ready)` is never written again until the buffer is taken back by
//! [`PlaneWriter::reuse`], which needs the only handle to it. `[ready, len)` is
//! touched by the one [`PlaneWriter`] alone. So no byte is ever both writable
//! and visible to a reader.
extern crate alloc;
use alloc::{boxed::Box, sync::Arc, vec};
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicUsize, Ordering};

/// The reading side: a prefix that only grows.
pub struct GrowPlane {
    buf: Box<[UnsafeCell<u8>]>,
    ready: AtomicUsize,
}

// SAFETY: shared access hands out `[0, ready)` only, which nobody writes while a
// shared handle exists; the rest is reached through the single `PlaneWriter`.
unsafe impl Sync for GrowPlane {}

impl GrowPlane {
    /// The bytes that are final.
    #[inline]
    pub fn get(&self) -> &[u8] {
        let n = self.ready.load(Ordering::Acquire);
        // SAFETY: `n <= buf.len()` (only `append` stores it, after a checked split),
        // `UnsafeCell<u8>` has the layout of `u8`, every byte is initialised, and
        // `[0, n)` is not written while `self` is borrowed (see the module text).
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr().cast::<u8>(), n) }
    }
}

impl core::fmt::Debug for GrowPlane {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "GrowPlane({}/{})", self.get().len(), self.buf.len())
    }
}

/// The writing side. There is one for each [`GrowPlane`], and it can't be cloned.
#[derive(Debug)]
pub struct PlaneWriter(Arc<GrowPlane>);

impl PlaneWriter {
    /// An empty buffer with room for `len` bytes.
    pub fn new(len: usize) -> Self {
        let zeroed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
        // SAFETY: `UnsafeCell<u8>` has the size, alignment and validity of `u8`,
        // and the slice length is unchanged, so the allocation is the same one.
        let buf = unsafe { Box::from_raw(Box::into_raw(zeroed) as *mut [UnsafeCell<u8>]) };
        Self(Arc::new(GrowPlane {
            buf,
            ready: AtomicUsize::new(0),
        }))
    }

    /// Takes a buffer back to fill it again, unless somebody still holds it.
    pub fn reuse(mut plane: Arc<GrowPlane>) -> Option<Self> {
        // The only handle: no reader, and no `PlaneWriter`, as that holds one too.
        *Arc::get_mut(&mut plane)?.ready.get_mut() = 0;
        Some(Self(plane))
    }

    /// A handle for the readers.
    pub fn reader(&self) -> Arc<GrowPlane> {
        Arc::clone(&self.0)
    }

    /// Room in the whole buffer.
    pub fn capacity(&self) -> usize {
        self.0.buf.len()
    }

    /// Lets `fill` write the next `n` bytes, then shows them to the readers.
    /// `fill` also gets everything written before. `false` if `n` does not fit.
    pub fn append(&mut self, n: usize, fill: impl FnOnce(&[u8], &mut [u8])) -> bool {
        // Only this handle stores `ready`, so its own last value is current.
        let at = self.0.ready.load(Ordering::Relaxed);
        let Some(end) = at.checked_add(n).filter(|&end| end <= self.0.buf.len()) else {
            return false;
        };
        let Some(rest) = self.0.buf.get(at..end) else {
            return false;
        };
        // SAFETY: `rest` is `[ready, end)`: inside the buffer, initialised, and seen
        // by no reader before the store below. `&mut self` on the only writer makes
        // this the only reference to it, and `UnsafeCell` permits the write.
        let out = unsafe {
            core::slice::from_raw_parts_mut(UnsafeCell::raw_get(rest.as_ptr()), rest.len())
        };
        fill(self.0.get(), out);
        self.0.ready.store(end, Ordering::Release);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readers_see_only_final_bytes() {
        let mut w = PlaneWriter::new(4096);
        let r = w.reader();
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| loop {
                    let seen = r.get();
                    assert!(seen.iter().enumerate().all(|(i, &b)| b == (i / 64) as u8 + 1));
                    if seen.len() == 4096 {
                        break;
                    }
                });
            }
            for k in 0..64u8 {
                assert!(w.append(64, |done, out| {
                    assert_eq!(done.len(), usize::from(k) * 64);
                    out.fill(k + 1);
                }));
            }
        });
        assert!(!w.append(1, |_, _| ()));
    }

    #[test]
    fn a_buffer_in_use_is_not_reused() {
        let mut w = PlaneWriter::new(8);
        assert!(w.append(8, |_, out| out.fill(7)));
        let (a, b) = (w.reader(), w.reader());
        assert!(PlaneWriter::reuse(a).is_none()); // `w` and `b` hold it
        drop(w);
        let w = PlaneWriter::reuse(b).expect("the only handle");
        assert!(w.reader().get().is_empty());
        assert_eq!(w.capacity(), 8);
    }
}
