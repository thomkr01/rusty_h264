//! Decoding several pictures at the same time.
//!
//! One picture's macroblocks depend on each other in order, so the unit of work is
//! the picture: one worker parses, reconstructs and filters it, as ffmpeg's frame
//! threads do. The calling thread does everything that depends on the order of
//! the stream, from the slice headers alone: order counts, reference marking and
//! output order. Workers therefore never wait for each other's bookkeeping, only
//! for the samples (and, in B-pictures, the motion) they predict from: see
//! [`crate::rows`]. A chain of P-pictures runs in parallel this way too.
//!
//! Measure with `bench/pinmt.ps1` — not the 1T CPU race.

use crate::params::{ActiveSps, Pps};
use crate::rows::{PicWriter, SharedPic};
use crate::sync::{Arc, Mutex, MutexPf};
use crate::{parse_marking, DecodeError, Decoder, Mmco, Motion, PocState, Ref, RefFrame};
use alloc::collections::{BTreeMap, VecDeque};
use rusty_h264_common::nal::{emulation_unprevent, split_annex_b};
use rusty_h264_common::{BitReader, NalUnitType, YuvFrame};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

/// `RS_H264_FRAME_THREADS` — 0/unset/1 = serial; N>1 = worker count.
pub(crate) fn frame_threads() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("RS_H264_FRAME_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    })
}

/// The part of a slice header that pictures are told apart and put in order by.
struct Head {
    first_mb: usize,
    is_idr: bool,
    ref_idc: u8,
    sps: Arc<ActiveSps>,
    /// For the decoder in `mb16::interlaced`. Nothing below is filled in then.
    interlaced: bool,
    frame_num: u32,
    idr_pic_id: u32,
    poc_lsb: u32,
    delta_poc: [i32; 2],
    redundant: bool,
    mmco: Vec<Mmco>,
    long_term: bool,
}

impl Head {
    fn parse(rbsp: &[u8], is_idr: bool, ref_idc: u8, d: &Decoder) -> Result<Self, DecodeError> {
        let mut r = BitReader::new(rbsp);
        let first_mb = r.read_ue()? as usize;
        let slice_type = r.read_ue()?;
        let pps = d.pps.get(&r.read_ue()?).ok_or(DecodeError::MissingParameterSet)?;
        let sps = d.sps.get(&pps.seq_parameter_set_id).ok_or(DecodeError::MissingParameterSet)?;
        let mut h = Self {
            first_mb,
            is_idr,
            ref_idc,
            sps: Arc::clone(sps),
            interlaced: false,
            frame_num: r.read_bits(sps.log2_max_frame_num)?,
            idr_pic_id: 0,
            poc_lsb: 0,
            delta_poc: [0; 2],
            redundant: false,
            mmco: Vec::new(),
            long_term: false,
        };
        let field_pic = !sps.frame_mbs_only && r.read_bit()?;
        h.interlaced = Decoder::needs_interlaced(sps, pps, field_pic, slice_type % 5 == 1);
        if h.interlaced {
            return Ok(h);
        }
        if is_idr {
            h.idr_pic_id = r.read_ue()?;
        }
        if sps.pic_order_cnt_type == 0 {
            h.poc_lsb = r.read_bits(sps.log2_max_pic_order_cnt_lsb)?;
            if pps.bottom_field_pic_order_present {
                h.delta_poc[1] = r.read_se()?;
            }
        } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero {
            h.delta_poc[0] = r.read_se()?;
            if pps.bottom_field_pic_order_present {
                h.delta_poc[1] = r.read_se()?;
            }
        }
        h.redundant = pps.redundant_pic_cnt_present_flag && r.read_ue()? != 0;
        if ref_idc != 0 && !h.redundant {
            (h.mmco, h.long_term) = parse_marking(&mut r, pps, slice_type, is_idr)?;
        }
        Ok(h)
    }

    /// Whether a slice with this header starts a new picture after `prev`
    /// (§7.4.1.2.4). Also when its first slice was lost.
    fn starts_picture(&self, prev: &Self) -> bool {
        self.first_mb == 0
            || self.frame_num != prev.frame_num
            || self.is_idr != prev.is_idr
            || (self.ref_idc == 0) != (prev.ref_idc == 0)
            || self.idr_pic_id != prev.idr_pic_id
            || self.poc_lsb != prev.poc_lsb
            || self.delta_poc != prev.delta_poc
    }

    fn size(&self) -> (usize, usize) {
        (self.sps.pic_width_in_mbs * 16, self.sps.pic_height_in_mbs * 16)
    }
}

/// A picture for a worker, with the decoder state it starts from.
struct Job {
    seq: u64,
    head: Head,
    /// The slices, without emulation prevention.
    slices: Vec<Vec<u8>>,
    sps: BTreeMap<u32, Arc<ActiveSps>>,
    pps: BTreeMap<u32, Arc<Pps>>,
    refs: Vec<Ref>,
    prev_ref_frame_num: u32,
    poc: PocState,
    writer: Option<PicWriter>,
    spare: Option<YuvFrame>,
}

struct Done {
    seq: u64,
    frame: YuvFrame,
    error: Option<DecodeError>,
}

fn work(d: &mut Decoder, mut job: Job) -> Done {
    let run = catch_unwind(AssertUnwindSafe(|| {
        d.cur = None;
        d.sps = job.sps;
        d.pps = job.pps;
        d.refs = job.refs.clone();
        d.prev_ref_frame_num = job.prev_ref_frame_num;
        d.poc = job.poc;
        d.writer = job.writer.take();
        if let Some(frame) = job.spare.take() {
            d.recycle_frame(frame);
        }
        let mut frame = Ok(None);
        for slice in &job.slices {
            // A slice before this one is lost.
            let next_mb = d.cur.as_ref().map_or(0, |pic| pic.next_mb);
            if BitReader::new(slice).read_ue().is_ok_and(|first_mb| first_mb as usize > next_mb) {
                break;
            }
            frame = d.decode_slice(slice, job.head.is_idr, job.head.ref_idc);
            if !matches!(frame, Ok(None)) {
                break;
            }
        }
        let error = match frame {
            Ok(Some(frame)) => return (frame, None),
            Ok(None) => DecodeError::Truncated,
            Err(e) => e,
        };
        (d.conceal(&job.head.sps, job.refs.first()), Some(error))
    }));
    let (frame, error) = run.unwrap_or_else(|_| {
        // Its state may be anything. (The picture's writer went with it.)
        *d = Decoder::new();
        let frame = d.conceal(&job.head.sps, None);
        (frame, Some(DecodeError::Internal("a picture's decoder panicked")))
    });
    // Neither may keep a picture from being used again.
    d.refs.clear();
    d.retired.clear();
    Done { seq: job.seq, frame, error }
}

/// Decodes a stream on several threads, as it arrives: NAL units in, pictures out
/// in display order. The pictures are those of [`Decoder`], byte for byte.
///
/// ```no_run
/// # let packets: Vec<Vec<u8>> = Vec::new();
/// let mut decoder = rusty_h264_decoder::StreamDecoder::new(4, 2);
/// for nal in &packets {
///     for frame in decoder.decode_nal(nal)? {
///         // show it, then: decoder.recycle_frame(frame);
///     }
/// }
/// for frame in decoder.flush() { /* the last ones */ }
/// # Ok::<(), rusty_h264_decoder::DecodeError>(())
/// ```
///
/// A damaged picture does not stop the stream: what can't be decoded of it is taken
/// from the picture before, and [`StreamDecoder::take_error`] tells.
///
/// Interlaced streams are decoded on the calling thread.
pub struct StreamDecoder {
    /// Parameter sets, reference marking and order counts, in stream order. It also
    /// decodes what the workers can't.
    d: Decoder,
    open: Option<(Head, Vec<Vec<u8>>)>,
    pool: Vec<Arc<SharedPic>>,
    spare: Vec<YuvFrame>,
    jobs: Option<mpsc::Sender<Job>>,
    done: mpsc::Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
    running: usize,
    next_seq: u64,
    reorder: usize,
    /// Pictures whose turn is not known yet: (IDR period, order count, number).
    waiting: Vec<(u32, i32, u64)>,
    /// Pictures in display order.
    turn: VecDeque<u64>,
    ready: BTreeMap<u64, YuvFrame>,
    error: Option<DecodeError>,
}

impl StreamDecoder {
    /// `threads` pictures are decoded at the same time. A picture is held back until
    /// `reorder` others came after it or a new IDR period starts: the stream's
    /// `max_num_reorder_frames`, or 16 if it does not say.
    pub fn new(threads: usize, reorder: usize) -> Self {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (tx, done) = mpsc::channel();
        let queue = Arc::new(Mutex::new(queue));
        let workers = (0..threads.max(1))
            .map(|_| {
                let (queue, tx) = (Arc::clone(&queue), tx.clone());
                thread::spawn(move || {
                    let mut d = Decoder::new();
                    loop {
                        let job = queue.lock_pf().recv();
                        let Ok(job) = job else { return };
                        if tx.send(work(&mut d, job)).is_err() {
                            return;
                        }
                    }
                })
            })
            .collect();
        Self {
            d: Decoder::new(),
            open: None,
            pool: Vec::new(),
            spare: Vec::new(),
            jobs: Some(jobs),
            done,
            workers,
            running: 0,
            next_seq: 0,
            reorder,
            waiting: Vec::new(),
            turn: VecDeque::new(),
            ready: BTreeMap::new(),
            error: None,
        }
    }

    /// Takes one NAL unit, without a start code or length, and returns the pictures
    /// that are ready. Waits only when all threads have work.
    ///
    /// An error means that this unit was left out. The stream can go on.
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<Vec<YuvFrame>, DecodeError> {
        let Some((&header, body)) = nal.split_first() else {
            return Ok(Vec::new());
        };
        let nal_type = NalUnitType::from_id(header);
        match nal_type {
            NalUnitType::Sps => {
                let s = ActiveSps::parse(&emulation_unprevent(body))?;
                self.submit();
                self.d.sps.insert(s.seq_parameter_set_id, Arc::new(s));
            }
            NalUnitType::Pps => {
                let p = Pps::parse(&emulation_unprevent(body))?;
                self.submit();
                self.d.pps.insert(p.pic_parameter_set_id, Arc::new(p));
            }
            NalUnitType::IdrSlice | NalUnitType::NonIdrSlice => {
                let is_idr = nal_type == NalUnitType::IdrSlice;
                self.slice(emulation_unprevent(body).into_owned(), is_idr, (header >> 5) & 3)?;
            }
            _ => {}
        }
        Ok(self.take_ready(false))
    }

    /// Returns all pictures that were not returned yet, at the end of the stream or
    /// before a jump. After it, go on with an IDR picture.
    pub fn flush(&mut self) -> Vec<YuvFrame> {
        self.submit();
        while let Ok(Some(frame)) = self.here(|d| Ok(d.flush())) {
            self.finished(frame);
        }
        self.settle();
        self.take_ready(true)
    }

    /// How many pictures were begun and not returned yet. A picture that is lost in
    /// a damaged stream does not count any more, so a player can tell which of its
    /// time stamps belong to no picture.
    pub fn pending(&self) -> usize {
        let field = self.d.interlaced.as_ref().is_some_and(|e| e.is_open());
        self.waiting.len() + self.turn.len() + usize::from(self.open.is_some()) + usize::from(field)
    }

    /// Hands a frame back, so that a later picture is decoded into its memory.
    pub fn recycle_frame(&mut self, frame: YuvFrame) {
        if self.spare.len() < self.workers.len() {
            self.spare.push(frame);
        }
    }

    /// The first error in a picture since the last call.
    pub fn take_error(&mut self) -> Option<DecodeError> {
        self.error.take()
    }

    /// Runs `decode` on this thread. A panic in it is an error, as in a worker.
    fn here<T>(
        &mut self,
        decode: impl FnOnce(&mut Decoder) -> Result<T, DecodeError>,
    ) -> Result<T, DecodeError> {
        catch_unwind(AssertUnwindSafe(|| decode(&mut self.d))).unwrap_or_else(|_| {
            // Its state may be anything.
            let old = core::mem::replace(&mut self.d, Decoder::new());
            (self.d.sps, self.d.pps, self.d.period) = (old.sps, old.pps, old.period.wrapping_add(1));
            Err(DecodeError::Internal("a picture's decoder panicked"))
        })
    }

    fn slice(&mut self, rbsp: Vec<u8>, is_idr: bool, ref_idc: u8) -> Result<(), DecodeError> {
        let head = Head::parse(&rbsp, is_idr, ref_idc, &self.d)?;
        if self.d.interlaced.is_some() && !head.interlaced && is_idr && head.first_mb == 0 {
            self.d.leave_interlaced();
            self.finish_late();
        }
        if head.interlaced || self.d.interlaced.is_some() {
            // These need the references of the pictures before them as they are.
            self.submit();
            let res = self.here(|d| d.decode_slice(&rbsp, is_idr, ref_idc));
            self.finish_late();
            return res.map(|_| ());
        }
        if head.redundant {
            return Ok(());
        }
        if self.open.as_ref().is_some_and(|(first, _)| head.starts_picture(first)) {
            self.submit();
        }
        match &mut self.open {
            // Sent twice, or damaged. There are never more slices than macroblocks.
            Some((last, _)) if head.first_mb <= last.first_mb => return Err(DecodeError::Truncated),
            Some((last, slices)) => {
                last.first_mb = head.first_mb;
                slices.push(rbsp);
            }
            None => self.open = Some((head, vec![rbsp])),
        }
        Ok(())
    }

    /// Does the open picture's bookkeeping and gives it to the workers. The steps
    /// and their order are those of `Decoder::decode_slice`.
    fn submit(&mut self) {
        let Some((head, slices)) = self.open.take() else {
            return;
        };
        let (d, sps) = (&mut self.d, &head.sps);
        let (cw, ch) = head.size();
        let max_refs = sps.max_num_ref_frames.max(1) as usize;
        if head.is_idr {
            d.period = d.period.wrapping_add(1);
        }
        if !sps.frame_mbs_only {
            d.note_field_pocs(sps, head.is_idr, head.ref_idc, head.frame_num, head.poc_lsb, head.delta_poc);
        }
        let before = d.poc.clone();
        let poc =
            d.poc.compute_poc(sps, head.is_idr, head.ref_idc, head.frame_num, head.poc_lsb, head.delta_poc);
        let reset = head.mmco.contains(&Mmco::Reset);
        if reset {
            d.poc.reset(head.delta_poc[1]);
        }
        d.keep_refs_of(cw, ch);
        if head.is_idr {
            d.refs.clear();
        } else if sps.gaps_in_frame_num_allowed {
            d.insert_frame_num_gaps(head.frame_num, 1 << sps.log2_max_frame_num, max_refs, cw, ch);
        }
        let (refs, prev_ref_frame_num) = (d.refs.clone(), d.prev_ref_frame_num);
        d.set_display_order(poc, head.is_idr, reset);
        let writer = (head.ref_idc != 0).then(|| {
            let writer = PicWriter::new(cw, ch, &mut self.pool);
            let reference = RefFrame {
                cw,
                ch,
                shared: Some(Arc::clone(writer.pic())),
                frame_num: head.frame_num,
                poc: if reset { 0 } else { poc },
                motion: Motion::NONE,
                long_term: head.long_term,
                ..RefFrame::default()
            };
            d.prev_ref_frame_num = d.apply_ref_marking(
                reference,
                &head.mmco,
                head.frame_num,
                sps.log2_max_frame_num,
                max_refs,
            );
            writer
        });
        d.retired.clear();
        let seq = self.next_seq;
        let place = (d.period, d.last_poc, seq);
        let job = Job {
            seq,
            slices,
            sps: d.sps.clone(),
            pps: d.pps.clone(),
            refs,
            prev_ref_frame_num,
            poc: before,
            writer,
            spare: self.spare.pop(),
            head,
        };
        self.next_seq += 1;
        self.place(place);
        // One more than there are threads, so that none waits for this one.
        // And no pile of finished pictures behind a slow one.
        let most = self.workers.len() + 1;
        while self.running >= most
            || self.turn.len() > most && self.running > 0 && !self.turn.front().is_some_and(|n| self.ready.contains_key(n))
        {
            self.collect();
        }
        if self.jobs.as_ref().is_some_and(|jobs| jobs.send(job).is_ok()) {
            self.running += 1;
        }
    }

    /// Waits for one picture.
    fn collect(&mut self) {
        match self.done.recv() {
            Ok(done) => self.store(done),
            Err(_) => self.running = 0, // no worker is left
        }
    }

    fn store(&mut self, done: Done) {
        self.running -= 1;
        self.ready.insert(done.seq, done.frame);
        if self.error.is_none() {
            self.error = done.error;
        }
    }

    /// Waits for all pictures.
    fn settle(&mut self) {
        while self.running > 0 {
            self.collect();
        }
    }

    /// Takes the pictures that `d` decoded itself.
    fn finish_late(&mut self) {
        while let Some(frame) = self.d.next_late() {
            self.finished(frame);
        }
    }

    fn finished(&mut self, frame: YuvFrame) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.ready.insert(seq, frame);
        self.place((self.d.last_period, self.d.last_poc, seq));
    }

    /// Puts a picture in display order as far as it is known.
    fn place(&mut self, picture: (u32, i32, u64)) {
        if self.waiting.last().is_some_and(|last| last.0 != picture.0) {
            self.all_in_turn();
        }
        self.waiting.push(picture);
        while self.waiting.len() > self.reorder {
            let first = self.waiting.iter().enumerate().min_by_key(|(_, p)| **p);
            let Some((i, _)) = first else { break };
            let (.., seq) = self.waiting.remove(i);
            self.turn.push_back(seq);
        }
    }

    fn all_in_turn(&mut self) {
        self.waiting.sort_unstable();
        self.turn.extend(self.waiting.drain(..).map(|(.., seq)| seq));
    }

    fn take_ready(&mut self, all: bool) -> Vec<YuvFrame> {
        while let Ok(done) = self.done.try_recv() {
            self.store(done);
        }
        if all {
            self.all_in_turn();
        }
        let mut out = Vec::new();
        while let Some(frame) = self.turn.front().and_then(|seq| self.ready.remove(seq)) {
            self.turn.pop_front();
            out.push(frame);
        }
        out
    }
}

impl Drop for StreamDecoder {
    fn drop(&mut self) {
        self.jobs = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

pub(crate) fn decode_stream_threaded(
    annex_b: &[u8],
    threads: usize,
) -> Result<Vec<YuvFrame>, DecodeError> {
    let mut out = Vec::new();
    decode_stream_threaded_sink(annex_b, threads, |f| out.push(f))?;
    Ok(out)
}

/// Frame-MT decode that feeds each display-ordered frame to `sink` (pinmt /
/// `decode_bench` timed path can drop without retaining all YUV).
pub(crate) fn decode_stream_threaded_sink(
    annex_b: &[u8],
    threads: usize,
    mut sink: impl FnMut(YuvFrame),
) -> Result<usize, DecodeError> {
    // As the serial path: each IDR period sorted as a whole, and no damage.
    let mut stream = StreamDecoder::new(threads, usize::MAX);
    let mut n = 0;
    let mut give = |frames: Vec<YuvFrame>| {
        n += frames.len();
        frames.into_iter().for_each(&mut sink);
    };
    for nal in split_annex_b(annex_b) {
        give(stream.decode_nal(nal)?);
        if let Some(e) = stream.take_error() {
            return Err(e);
        }
    }
    give(stream.flush());
    stream.take_error().map_or(Ok(n), Err)
}
