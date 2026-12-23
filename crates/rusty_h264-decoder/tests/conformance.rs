// Dev/test target, not shipped: a panic here IS the diagnostic (that is what an
// assertion is). The workspace's unwrap/expect/panic denials exist to keep them
// off the decoder's untrusted-input path, so they are relaxed for this file.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One small stream per defect found by running the JVT-AVC_V1 suite (issue #44)
//! and x264 streams around it, and one per tool added since. 0.17.4 fails every
//! vector here, `params_change` only with threads.
//!
//! `yuv` is the FNV-1a of ffmpeg's decode (display order, I420). The exception is
//! `order_reset`: its pictures match ffmpeg's, but ffmpeg guesses the reorder
//! depth and drops two of them, so its order is the one §8.2.1 and C.4.4 ask for
//! (the suite's MR3/MR4/MR5_TANDBERG streams check the same rule officially).
//!
//! x264 made the streams; what no encoder emits (per-slice filter parameters,
//! List 1 co-located motion, the marking operations) was edited into the CAVLC
//! slice headers. From `mbaff_cabac` to `cr_qp` they are x264 streams too, four of them with headers
//! rewritten by `bench/rewrite_headers.py`: nothing at hand encodes field pictures.

#[cfg(feature = "std")]
use rusty_h264_common::nal::split_annex_b;
use rusty_h264_common::YuvFrame;
#[cfg(feature = "std")]
use rusty_h264_decoder::StreamDecoder;
use rusty_h264_decoder::{au_is_idr, split_access_units, Decoder};

struct Vector {
    name: &'static str,
    stream: &'static [u8],
    yuv: u64,
}

const VECTORS: &[Vector] = &[
    Vector {
        name: "crop", // a window with left, right, top and bottom offsets
        stream: include_bytes!("../../../tests/conformance_data/crop.264"),
        yuv: 0x605e62511c29a7b0,
    },
    Vector {
        name: "pcm_cabac0", // I_PCM next to high-QP macroblocks, CAVLC: PCM filters as qP 0
        stream: include_bytes!("../../../tests/conformance_data/pcm_cabac0.264"),
        yuv: 0x6c2012a934485e36,
    },
    Vector {
        name: "pcm_cabac1", // the same under CABAC
        stream: include_bytes!("../../../tests/conformance_data/pcm_cabac1.264"),
        yuv: 0x65763c819303c081,
    },
    Vector {
        name: "midrow_slices", // slices that start mid-row, CABAC, 8x8 transform, B pictures
        stream: include_bytes!("../../../tests/conformance_data/midrow_slices.264"),
        yuv: 0x1c98b61092d54e71,
    },
    Vector {
        name: "midrow_constrained_intra", // slices that start mid-row under constrained intra, CAVLC
        stream: include_bytes!("../../../tests/conformance_data/midrow_constrained_intra.264"),
        yuv: 0xff1b5d7ee259c846,
    },
    Vector {
        name: "filter_per_slice", // every slice with its own filter on/off/idc 2 and offsets
        stream: include_bytes!("../../../tests/conformance_data/filter_per_slice.264"),
        yuv: 0xa22e741b7050b0ba,
    },
    Vector {
        name: "direct_from_list1", // temporal direct whose co-located block has only List 1 motion
        stream: include_bytes!("../../../tests/conformance_data/direct_from_list1.264"),
        yuv: 0x3154b56e5f38b16b,
    },
    Vector {
        name: "long_term_multislice", // a long-term assignment repeated in each of three slices
        stream: include_bytes!("../../../tests/conformance_data/long_term_multislice.264"),
        yuv: 0x291808d771accb0c,
    },
    Vector {
        name: "order_reset", // operation 5 in the middle of a B-picture stream
        stream: include_bytes!("../../../tests/conformance_data/order_reset.264"),
        yuv: 0x19af463467259e16,
    },
    Vector {
        name: "params_change", // SPS and PPS ids redefined half way
        stream: include_bytes!("../../../tests/conformance_data/params_change.264"),
        yuv: 0x8e552cb4ad466598,
    },
    // From here on: what 0.17 refused, and `cr_qp`, which it decoded wrongly.
    Vector {
        name: "mbaff_cabac", // frame/field macroblock pairs, CABAC, 8x8 transform, temporal direct, B references
        stream: include_bytes!("../../../tests/conformance_data/mbaff_cabac.264"),
        yuv: 0x18df5b3bd640db4c,
    },
    Vector {
        name: "mbaff_cavlc", // the same choice per pair, CAVLC, bottom field first, spatial direct, three slices
        stream: include_bytes!("../../../tests/conformance_data/mbaff_cavlc.264"),
        yuv: 0x51daab3b1faa5abe,
    },
    Vector {
        name: "fields", // every picture a field
        stream: include_bytes!("../../../tests/conformance_data/fields.264"),
        yuv: 0x055e323d4d69d3ad,
    },
    Vector {
        name: "paff", // frames, then fields that refer to them
        stream: include_bytes!("../../../tests/conformance_data/paff.264"),
        yuv: 0x4968e520bc5ce1c9,
    },
    Vector {
        name: "weighted_b", // explicit weighted bi-prediction
        stream: include_bytes!("../../../tests/conformance_data/weighted_b.264"),
        yuv: 0x1067aeaac681b451,
    },
    Vector {
        name: "cr_qp", // a Cr QP offset that differs from the Cb one
        stream: include_bytes!("../../../tests/conformance_data/cr_qp.264"),
        yuv: 0x3fcf85517478cc0b,
    },
    Vector {
        name: "above_picture", // blocks predicted from far above the picture
        stream: include_bytes!("../../../tests/conformance_data/above_picture.264"),
        yuv: 0x741a40d36d38694a,
    },
];

fn fnv1a(frames: &[YuvFrame]) -> u64 {
    let planes = frames.iter().flat_map(|f| [&f.y, &f.u, &f.v]);
    planes.flatten().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn check(how: &str, decode: impl Fn(&[u8]) -> Vec<YuvFrame>) {
    let wrong: Vec<_> = VECTORS
        .iter()
        .filter(|v| fnv1a(&decode(v.stream)) != v.yuv)
        .map(|v| v.name)
        .collect();
    assert!(wrong.is_empty(), "{how}: wrong pictures from {wrong:?}");
}

#[test]
fn whole_stream() {
    check("decode_stream", |s| {
        Decoder::new().decode_stream(s).expect("decode")
    });
}

#[cfg(feature = "std")]
#[test]
fn whole_stream_threaded() {
    check("4 threads", |s| {
        Decoder::new().decode_stream_threaded(s, 4).expect("decode")
    });
}

/// NAL units as a player hands them over.
#[cfg(feature = "std")]
#[test]
fn stream_on_threads() {
    for threads in [1, 3, 8] {
        check(&format!("a stream on {threads} threads"), |s| {
            let mut dec = StreamDecoder::new(threads, 16);
            let mut out = Vec::new();
            for nal in split_annex_b(s) {
                for f in dec.decode_nal(nal).expect("decode") {
                    out.push(f.clone());
                    dec.recycle_frame(f);
                }
            }
            out.extend(dec.flush());
            assert_eq!(dec.take_error(), None);
            out
        });
    }
}

/// A damaged picture ends neither the stream nor the program, and gives the same
/// pictures however many threads there are.
#[cfg(feature = "std")]
#[test]
fn damaged_stream_on_threads() {
    let decode = |s: &[u8], threads| {
        let mut dec = StreamDecoder::new(threads, 16);
        let mut out = Vec::new();
        for nal in split_annex_b(s) {
            out.extend(dec.decode_nal(nal).unwrap_or_default());
        }
        out.extend(dec.flush());
        fnv1a(&out)
    };
    for v in VECTORS {
        for k in 1..8 {
            let mut s = v.stream.to_vec();
            let at = s.len() * k / 8;
            s[at..].iter_mut().take(3).for_each(|b| *b ^= 0x55);
            assert_eq!(decode(&s, 1), decode(&s, 5), "{} damaged at {at}", v.name);
        }
    }
}

/// NAL units get lost. A picture without one of its slices is an error.
#[cfg(feature = "std")]
#[test]
fn lost_units_on_threads() {
    let decode = |nals: &[&[u8]], lost: usize, threads| {
        let mut dec = StreamDecoder::new(threads, 16);
        let mut out = Vec::new();
        for (_, nal) in nals.iter().enumerate().filter(|(i, _)| *i != lost) {
            for f in dec.decode_nal(nal).unwrap_or_default() {
                out.push(f.clone());
                dec.recycle_frame(f);
            }
        }
        out.extend(dec.flush());
        (fnv1a(&out), dec.take_error())
    };
    for v in VECTORS {
        let nals = split_annex_b(v.stream);
        for lost in (0..nals.len()).step_by(nals.len() / 8 + 1) {
            assert_eq!(decode(&nals, lost, 1), decode(&nals, lost, 5), "{} without {lost}", v.name);
        }
        if v.name == "midrow_slices" {
            // Its last unit is the last slice of a picture, the one before it a slice too.
            let (last, middle) = (nals.len() - 1, nals.len() - 2);
            assert!(decode(&nals, last, 5).1.is_some() && decode(&nals, middle, 5).1.is_some());
        }
    }
}

/// The way an application drives the decoder: one access unit at a time, every
/// frame handed back for reuse, ordered by `last_poc` within an IDR period.
#[test]
fn one_access_unit_at_a_time() {
    fn flush(period: &mut Vec<(i32, YuvFrame)>, out: &mut Vec<YuvFrame>) {
        period.sort_by_key(|p| p.0);
        out.extend(period.drain(..).map(|p| p.1));
    }
    check("access units", |s| {
        let mut dec = Decoder::new();
        let (mut period, mut out) = (Vec::new(), Vec::new());
        for au in split_access_units(s) {
            if au_is_idr(au) {
                flush(&mut period, &mut out);
            }
            if let Some(f) = dec.decode(au).expect("decode") {
                period.push((dec.last_poc(), f.clone()));
                dec.recycle_frame(f);
            }
        }
        while let Some(f) = dec.flush() {
            period.push((dec.last_poc(), f));
        }
        flush(&mut period, &mut out);
        out
    });
}

/// A field whose other half never comes is output by the next frame or `flush`.
#[test]
fn single_field_at_the_end() {
    let s = include_bytes!("../../../tests/conformance_data/fields.264");
    let aus = split_access_units(s);
    let mut dec = Decoder::new();
    let mut got = Vec::new();
    for au in &aus[..aus.len() - 1] {
        if let Some(f) = dec.decode(au).expect("decode") {
            // Its old samples must not show through the missing lines.
            got.push(f.clone());
            dec.recycle_frame(f);
        }
    }
    assert_eq!(got.len(), aus.len() / 2 - 1);
    let half = dec.flush().expect("the single field");
    assert!(dec.flush().is_none());
    let rows: Vec<&[u8]> = half.y.chunks(half.width).collect();
    assert!(rows.chunks(2).all(|pair| pair[0] == pair[1]));
    let whole = Decoder::new().decode_stream(s).expect("decode");
    let last: Vec<&[u8]> = whole[got.len()].y.chunks(half.width).collect();
    assert!((0..rows.len()).step_by(2).all(|y| rows[y] == last[y]));
}

/// Damaged input: one more slice for a field that is already complete. It once
/// reached records the field had handed on, and panicked.
#[test]
fn slice_for_a_finished_field() {
    let s = include_bytes!("../../../tests/fuzz_seeds/late_field_slice.264");
    let mut dec = Decoder::new();
    let failed = split_access_units(s).into_iter().any(|au| dec.decode(au).is_err());
    assert!(failed);
    while dec.flush().is_some() {}
}

/// A stream that says Baseline, which has no B slices, and has them anyway. Its
/// references keep no motion for them, so the pictures can differ, but all are there.
#[test]
fn b_slices_in_a_baseline_stream() {
    let main = include_bytes!("../../../tests/conformance_data/direct_from_list1.264");
    let mut baseline = main.to_vec();
    let sps = baseline.windows(4).position(|w| w[..3] == [0, 0, 1] && w[3] & 31 == 7).unwrap();
    assert_eq!(baseline[sps + 4], 77);
    baseline[sps + 4] = 66;
    let pictures = |stream: &[u8]| Decoder::new().decode_stream(stream).unwrap();
    assert_eq!(pictures(main).len(), pictures(&baseline).len());
}

/// A damaged stream that goes on in another size without a picture to start from.
#[test]
fn size_changes_without_an_idr() {
    let streams: [&[u8]; 4] = [
        include_bytes!("../../../tests/conformance_data/direct_from_list1.264"),
        include_bytes!("../../../tests/conformance_data/weighted_b.264"),
        include_bytes!("../../../tests/conformance_data/midrow_slices.264"),
        include_bytes!("../../../tests/fuzz_seeds/cabac_b.264"),
    ];
    let mut sizes = std::collections::BTreeSet::new();
    for first in streams {
        for then in streams {
            let sps = |s: &[u8]| split_annex_b(s).into_iter().find(|n| n[0] & 31 == 7).map(<[u8]>::to_vec).unwrap();
            let info = rusty_h264_decoder::StreamInfo::parse(&sps(then)).unwrap();
            sizes.insert((info.width, info.height));
            let units = split_annex_b(first).into_iter().chain(split_annex_b(then).into_iter().filter(|n| n[0] & 31 != 5));
            let mut stream = StreamDecoder::new(2, 2);
            let mut serial = Decoder::new();
            for unit in units {
                let _ = stream.decode_nal(unit);
                let _ = serial.decode(&[&[0, 0, 1], unit].concat());
                // (A panic in a worker is an error there.)
                let e = stream.take_error().map(|e| format!("{e:?}"));
                assert!(!e.as_ref().is_some_and(|e| e.contains("panicked")), "{e:?}");
            }
        }
    }
    assert!(sizes.len() > 1, "{sizes:?}");
}

/// A sequence parameter set with another height, in macroblock rows of a field.
fn with_height(sps: &[u8], rows: u32) -> Vec<u8> {
    // Without the bytes that keep a start code out.
    let kept = |i: &usize| *i < 6 || sps[i - 2..=*i] != [0, 0, 3];
    let bits: String = (4..sps.len()).filter(kept).map(|i| format!("{:08b}", sps[i])).collect();
    let ue = |at: usize| {
        let zeros = bits[at..].find('1').unwrap();
        (u32::from_str_radix(&bits[at + zeros..=at + 2 * zeros], 2).unwrap() - 1, at + 2 * zeros + 1)
    };
    assert_eq!(sps[1], 100);
    let mut at = ue(ue(ue(ue(0).1).1).1).1; // the id, the chroma format and the depths
    assert_eq!(&bits[at..at + 2], "00"); // no scaling lists
    at = ue(at + 2).1; // the length of frame_num
    let (kind, next) = ue(at);
    at = if kind == 0 { ue(next).1 } else { next };
    assert_ne!(kind, 1);
    at = ue(ue(at).1 + 1).1; // the references, gaps, the width
    let code = format!("{rows:b}");
    let mut out = bits[..at].to_owned() + &"0".repeat(code.len() - 1) + &code + &bits[ue(at).1..];
    out += &"0".repeat(out.len().wrapping_neg() % 8);
    let mut unit = sps[..4].to_vec();
    for i in (0..out.len()).step_by(8) {
        let byte = u8::from_str_radix(&out[i..i + 8], 2).unwrap();
        if byte <= 3 && unit.ends_with(&[0, 0]) {
            unit.push(3);
        }
        unit.push(byte);
    }
    unit
}

/// A damaged stream whose first field says another size than its second.
#[test]
fn size_changes_between_two_fields() {
    let s = include_bytes!("../../../tests/conformance_data/fields.264");
    let units = split_annex_b(s);
    let sps = *units.iter().find(|n| n[0] & 31 == 7).unwrap();
    let info = rusty_h264_decoder::StreamInfo::parse(sps).unwrap();
    let small = with_height(sps, 1);
    let less = rusty_h264_decoder::StreamInfo::parse(&small).unwrap();
    assert!(less.width == info.width && less.height < info.height);
    let fields = units.iter().filter(|n| matches!(n[0] & 31, 1 | 5)).count();
    for at in 0..fields {
        let (mut stream, mut n) = (StreamDecoder::new(2, 2), 0);
        for unit in &units {
            let field = matches!(unit[0] & 31, 1 | 5);
            if field && n == at {
                let _ = stream.decode_nal(&small);
            }
            let res = stream.decode_nal(unit).map(|_| ());
            assert!(!format!("{res:?}").contains("panicked"), "{at}: {res:?}");
            if field && n == at {
                let _ = stream.decode_nal(sps);
            }
            n += usize::from(field);
        }
    }
}

/// A player that keeps one time stamp for each picture has to know which are lost.
#[test]
fn pending_counts_no_lost_picture() {
    for s in [
        &include_bytes!("../../../tests/conformance_data/fields.264")[..],
        include_bytes!("../../../tests/conformance_data/weighted_b.264"),
    ] {
        let units = split_annex_b(s);
        for lost in 0..units.len() {
            let mut stream = StreamDecoder::new(2, 2);
            for (i, unit) in units.iter().enumerate() {
                // The first bytes are right, so the picture begins.
                let unit = if i == lost && matches!(unit[0] & 31, 1 | 5) { &unit[..unit.len().min(9)] } else { unit };
                let _ = stream.decode_nal(unit);
            }
            // Only a frame that is incomplete at the end can be counted and not come.
            let pending = stream.pending();
            let left = stream.flush().len();
            assert!(left == pending || lost + 2 >= units.len() && left + 1 == pending, "{lost}: {left} of {pending}");
            assert_eq!(stream.pending().min(1), pending - left);
        }
    }
}
