//! Compresses and unpacks separate Zstandard frames.
use crate::voxels::{Error, Result};
use zstd::{
    bulk,
    zstd_safe::{self, CParameter, DCtx, DParameter, InBuffer, OutBuffer, ResetDirective},
};

/// A 22-bit window limit lets the decoder refer back at most 4 MiB.
const WINDOW_LOG: u32 = 22;

/// Compresses `raw` into one frame. High levels use a smaller history window than usual, so that
/// [`decompress_parts`] accepts the result.
pub fn compress(raw: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut context = bulk::Compressor::new(level)?;
    // Keep the smaller default windows through level 16.
    if level > 16 {
        context.set_parameter(CParameter::WindowLog(WINDOW_LOG))?;
    }
    Ok(context.compress(raw)?)
}

/// Unpacks one frame in order, calling `sink` with each full scratch buffer and any final
/// partial one. Pass a `scratch` that isn't empty, and the frame's length after unpacking.
///
/// Returns an error for invalid data, for a wrong length and if `sink` fails. Earlier calls to
/// `sink` may already have written data. Needs up to 5 MiB of memory, whatever the length.
pub fn decompress_parts(
    frame: &[u8],
    len: usize,
    scratch: &mut [u8],
    mut sink: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let failed = |_: usize| Error::Invalid("zstd data");
    // Reject extra frames even when the library could decode them together.
    if zstd_safe::find_frame_compressed_size(frame) != Ok(frame.len())
        || !matches!(zstd_safe::get_frame_content_size(frame), Ok(Some(n)) if n == len as u64)
    {
        return Err(Error::Invalid("zstd frame"));
    }
    if scratch.is_empty() {
        return Err(Error::Invalid("zstd scratch"));
    }

    let mut context = DCtx::try_create().ok_or(Error::Invalid("zstd workspace allocation"))?;
    context
        .set_parameter(DParameter::WindowLogMax(WINDOW_LOG))
        .and_then(|_| context.reset(ResetDirective::SessionOnly))
        .map_err(failed)?;
    let mut input = InBuffer::around(frame);
    // Zero means the decoder has delivered all output for this frame.
    let mut left = 1;
    let mut rest = len;
    while rest > 0 {
        let room = rest.min(scratch.len());
        let part = &mut scratch[..room];
        let mut out = OutBuffer::around(&mut *part);
        let mut filled = 0;
        while filled < room {
            let before = input.pos;
            left = context
                .decompress_stream(&mut out, &mut input)
                .map_err(failed)?;
            let stuck = out.pos() == filled && input.pos == before;
            filled = out.pos();
            if stuck || (left == 0 && filled < room) {
                return Err(Error::Invalid("zstd frame ended early"));
            }
        }
        sink(part)?;
        rest -= room;
    }

    // The checksum or a final empty block can follow the last output byte.
    while left != 0 {
        let before = input.pos;
        let mut extra = [0u8];
        let mut out = OutBuffer::around(&mut extra[..]);
        left = context
            .decompress_stream(&mut out, &mut input)
            .map_err(failed)?;
        if out.pos() != 0 || (left != 0 && input.pos == before) {
            return Err(Error::Invalid("zstd frame length"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack(frame: &[u8], len: usize, room: usize) -> Result<Vec<u8>> {
        let mut out = vec![];
        decompress_parts(frame, len, &mut vec![0; room], |part| {
            assert!(part.len() == room || out.len() + part.len() == len);
            out.extend_from_slice(part);
            Ok(())
        })?;
        Ok(out)
    }

    #[test]
    fn frames_unpack_through_buffers_of_any_size() {
        let source: Vec<u8> = (0..4096u32).map(|i| (i * i / 64) as u8).collect();
        let frame = compress(&source, 3).unwrap();
        for room in [1, 7, 1024, 4095, 4096, 65536] {
            assert_eq!(unpack(&frame, 4096, room).unwrap(), source);
            assert!(unpack(&frame, 4095, room).is_err());
            assert!(unpack(&frame, 4097, room).is_err());
        }
        assert!(unpack(&frame, 4096, 0).is_err());

        // Reject incomplete and repeated frames, and any trailing bytes.
        for n in 0..frame.len() {
            assert!(unpack(&frame[..n], 4096, 1024).is_err());
        }
        assert!(unpack(&[&frame[..], &[0]].concat(), 4096, 1024).is_err());
        assert!(unpack(&[&frame[..], &frame[..]].concat(), 8192, 1024).is_err());
        let stop = |_: &[u8]| Err(Error::Invalid("stop"));
        assert!(decompress_parts(&frame, 4096, &mut [0; 64], stop).is_err());
    }

    #[test]
    fn every_level_stays_within_the_accepted_window() {
        // Use enough input to need a larger window than the decoder accepts.
        let source: Vec<u8> = (0..5u32 << 18)
            .flat_map(|i| (i >> 9).to_le_bytes())
            .collect();
        for level in [-5, 1, 3, 9, 16, 17, 19, 20, 22] {
            let frame = compress(&source, level).unwrap();
            let same = unpack(&frame, source.len(), 65536).unwrap() == source;
            assert!(same, "level {level}");
        }

        // Without the limit, the same data needs too much memory to unpack.
        let frame = bulk::Compressor::new(22).unwrap().compress(&source);
        assert!(unpack(&frame.unwrap(), source.len(), 65536).is_err());
    }
}
