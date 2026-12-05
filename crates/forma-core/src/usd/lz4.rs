//! LZ4 block codec and the `TfFastCompression` framing used by crate files
//! (USD Core Specification v1.1.0, "LZ4 Compression").
//!
//! Framing: the first byte of a compressed buffer is the chunk count. `0` means the rest of
//! the buffer is one LZ4 block. Otherwise each chunk is a little-endian `i32` byte size
//! followed by one LZ4 block of that size (the layout OpenUSD writes; chunks only appear for
//! inputs larger than [`LZ4_MAX_INPUT_SIZE`], so they are practically never seen).
//!
//! The decoder is bounds-checked, never writes past `max_out` bytes and never panics. The
//! encoder is a greedy single-probe hash matcher producing valid blocks (last five bytes are
//! literals, the last match starts at least twelve bytes before the end).

/// Largest input of a single LZ4 block (`LZ4_MAX_INPUT_SIZE`).
pub const LZ4_MAX_INPUT_SIZE: usize = 0x7E00_0000;

const MIN_MATCH: usize = 4;
/// A match may not start in the last `MF_LIMIT` bytes of a block.
const MF_LIMIT: usize = 12;
/// The last `LAST_LITERALS` bytes of a block are always literals.
const LAST_LITERALS: usize = 5;
const HASH_LOG: u32 = 13;
const MAX_DISTANCE: usize = 65_535;

/// Decode one LZ4 block into at most `max_out` bytes.
pub fn decompress_block(src: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    decompress_block_into(src, max_out, &mut out)?;
    Ok(out)
}

/// Decode one LZ4 block, appending to `out`; at most `max_out` bytes are appended.
fn decompress_block_into(src: &[u8], max_out: usize, out: &mut Vec<u8>) -> Result<(), String> {
    let base = out.len();
    let limit = base.checked_add(max_out).ok_or("lz4: output size overflow")?;
    let mut i = 0usize;
    if src.is_empty() {
        return Ok(());
    }
    loop {
        let token = *src.get(i).ok_or("lz4: truncated block (token)")?;
        i += 1;
        // Literal run.
        let mut lit = usize::from(token >> 4);
        if lit == 15 {
            loop {
                let b = *src.get(i).ok_or("lz4: truncated literal length")?;
                i += 1;
                lit = lit.checked_add(usize::from(b)).ok_or("lz4: literal length overflow")?;
                if b != 255 {
                    break;
                }
            }
        }
        let lit_end = i.checked_add(lit).ok_or("lz4: literal length overflow")?;
        let lits = src.get(i..lit_end).ok_or("lz4: literal run past end of input")?;
        if out.len() + lit > limit {
            return Err("lz4: output exceeds the expected size".into());
        }
        out.extend_from_slice(lits);
        i = lit_end;
        if i == src.len() {
            // The last sequence holds literals only.
            return Ok(());
        }
        // Match.
        let lo = *src.get(i).ok_or("lz4: truncated match offset")?;
        let hi = *src.get(i + 1).ok_or("lz4: truncated match offset")?;
        i += 2;
        let offset = usize::from(lo) | (usize::from(hi) << 8);
        if offset == 0 || offset > out.len() - base {
            return Err("lz4: match offset out of range".into());
        }
        let mut mlen = usize::from(token & 15);
        if mlen == 15 {
            loop {
                let b = *src.get(i).ok_or("lz4: truncated match length")?;
                i += 1;
                mlen = mlen.checked_add(usize::from(b)).ok_or("lz4: match length overflow")?;
                if b != 255 {
                    break;
                }
            }
        }
        let mlen = mlen.checked_add(MIN_MATCH).ok_or("lz4: match length overflow")?;
        if mlen > limit - out.len() {
            return Err("lz4: output exceeds the expected size".into());
        }
        let start = out.len() - offset;
        if offset >= mlen {
            out.extend_from_within(start..start + mlen);
        } else {
            // Overlapping copy: the pattern of `offset` bytes repeats.
            out.reserve(mlen);
            for k in 0..mlen {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
}

fn read32(src: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]])
}

fn hash(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_LOG)) as usize
}

fn put_len(out: &mut Vec<u8>, mut rest: usize) {
    while rest >= 255 {
        out.push(255);
        rest -= 255;
    }
    out.push(rest as u8);
}

fn put_sequence(out: &mut Vec<u8>, lits: &[u8], m: Option<(usize, usize)>) {
    let lit_nib = lits.len().min(15) as u8;
    let match_nib = match m {
        Some((_, mlen)) => (mlen - MIN_MATCH).min(15) as u8,
        None => 0,
    };
    out.push((lit_nib << 4) | match_nib);
    if lits.len() >= 15 {
        put_len(out, lits.len() - 15);
    }
    out.extend_from_slice(lits);
    if let Some((offset, mlen)) = m {
        out.extend_from_slice(&(offset as u16).to_le_bytes());
        if mlen - MIN_MATCH >= 15 {
            put_len(out, mlen - MIN_MATCH - 15);
        }
    }
}

/// Encode `src` as one LZ4 block (`src.len()` must not exceed [`LZ4_MAX_INPUT_SIZE`]).
/// Deterministic. An empty input encodes as the single token byte `0`.
pub fn compress_block(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut out = Vec::with_capacity(n / 2 + 16);
    let mut anchor = 0usize;
    if n > MF_LIMIT {
        // Positions are stored +1 so that 0 means "empty".
        let mut table = vec![0u32; 1 << HASH_LOG];
        let match_start_limit = n - MF_LIMIT;
        let match_end_limit = n - LAST_LITERALS;
        let mut i = 0usize;
        while i <= match_start_limit {
            let v = read32(src, i);
            let h = hash(v);
            let cand = table[h] as usize;
            table[h] = (i + 1) as u32;
            if cand != 0 && i + 1 - cand <= MAX_DISTANCE && read32(src, cand - 1) == v {
                let c = cand - 1;
                let mut mlen = MIN_MATCH;
                while i + mlen < match_end_limit && src[c + mlen] == src[i + mlen] {
                    mlen += 1;
                }
                put_sequence(&mut out, &src[anchor..i], Some((i - c, mlen)));
                i += mlen;
                anchor = i;
            } else {
                i += 1;
            }
        }
    }
    put_sequence(&mut out, &src[anchor..], None);
    out
}

/// Worst-case size of [`compress`] output for `n` input bytes.
pub fn compress_bound(n: usize) -> usize {
    n + n / 255 + 16 + 1 + 4 * (n / LZ4_MAX_INPUT_SIZE + 1)
}

/// `TfFastCompression` encode: chunk-count byte, then one block (count 0) or sized chunks.
pub fn compress(src: &[u8]) -> Result<Vec<u8>, String> {
    compress_chunked(src, LZ4_MAX_INPUT_SIZE)
}

/// [`compress`] with an explicit chunk size (exposed for tests of the chunked layout).
pub fn compress_chunked(src: &[u8], chunk_size: usize) -> Result<Vec<u8>, String> {
    if chunk_size == 0 || chunk_size > LZ4_MAX_INPUT_SIZE {
        return Err("lz4: invalid chunk size".into());
    }
    if src.len() <= chunk_size {
        let mut out = vec![0u8];
        out.extend_from_slice(&compress_block(src));
        return Ok(out);
    }
    let chunks = src.len().div_ceil(chunk_size);
    if chunks > 127 {
        return Err("lz4: input too large to compress".into());
    }
    let mut out = vec![chunks as u8];
    for chunk in src.chunks(chunk_size) {
        let block = compress_block(chunk);
        let size = i32::try_from(block.len()).map_err(|_| "lz4: chunk too large".to_string())?;
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&block);
    }
    Ok(out)
}

/// `TfFastCompression` decode into at most `max_out` bytes.
pub fn decompress(src: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let (&chunks, rest) = src.split_first().ok_or("lz4: empty compressed buffer")?;
    if chunks == 0 {
        return decompress_block(rest, max_out);
    }
    if chunks > 127 {
        return Err("lz4: invalid chunk count".into());
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    for _ in 0..chunks {
        let head = rest.get(pos..pos + 4).ok_or("lz4: truncated chunk size")?;
        let size = i32::from_le_bytes([head[0], head[1], head[2], head[3]]);
        let size = usize::try_from(size).map_err(|_| "lz4: negative chunk size".to_string())?;
        pos += 4;
        let end = pos.checked_add(size).ok_or("lz4: chunk size overflow")?;
        let block = rest.get(pos..end).ok_or("lz4: chunk past end of input")?;
        let room = (max_out - out.len()).min(LZ4_MAX_INPUT_SIZE);
        decompress_block_into(block, room, &mut out)?;
        pos = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 33) as u32
    }

    fn sample(len: usize, seed: u64, alphabet: u32) -> Vec<u8> {
        let mut s = seed;
        (0..len).map(|_| (lcg(&mut s) % alphabet) as u8).collect()
    }

    #[test]
    fn known_block() {
        // Hand-assembled: 4 literals "abcd", match offset 4 length 8, then 5 literals.
        let block = [0x44, b'a', b'b', b'c', b'd', 4, 0, 0x50, b'v', b'w', b'x', b'y', b'z'];
        assert_eq!(decompress_block(&block, 64).unwrap(), b"abcdabcdabcdvwxyz");
        assert!(decompress_block(&block, 16).is_err());
    }

    #[test]
    fn round_trip_edge_sizes() {
        for len in (0..80).chain([255, 256, 269, 270, 271, 4096, 65_535, 65_536, 70_001]) {
            for (seed, alphabet) in [(1u64, 256u32), (2, 4), (3, 1), (4, 17)] {
                let data = sample(len, seed + len as u64, alphabet);
                let block = compress_block(&data);
                assert_eq!(decompress_block(&block, len).unwrap(), data, "len {len} alphabet {alphabet}");
                let framed = compress(&data).unwrap();
                assert!(framed.len() <= compress_bound(len));
                assert_eq!(framed[0], 0);
                assert_eq!(decompress(&framed, len).unwrap(), data);
                if len > 0 {
                    assert!(decompress(&framed, len - 1).is_err(), "cap must be enforced (len {len})");
                }
            }
        }
    }

    #[test]
    fn compresses_repetitive_data() {
        let pattern = sample(300, 9, 256);
        let data: Vec<u8> = pattern.iter().cycle().take(20_000).copied().collect();
        assert!(compress_block(&data).len() < data.len() / 10);
        assert_eq!(decompress_block(&compress_block(&data), data.len()).unwrap(), data);
        let zeros = vec![0u8; 100_000];
        assert!(compress_block(&zeros).len() < 500);
        assert_eq!(decompress_block(&compress_block(&zeros), zeros.len()).unwrap(), zeros);
    }

    #[test]
    fn chunked_layout() {
        let data = sample(10_000, 5, 7);
        let framed = compress_chunked(&data, 3000).unwrap();
        assert_eq!(framed[0], 4);
        assert_eq!(decompress(&framed, data.len()).unwrap(), data);
        assert!(decompress(&framed, data.len() - 1).is_err());
        assert!(decompress(&framed[..framed.len() - 3], data.len()).is_err());
        assert!(compress_chunked(&data, 10).is_err());
    }

    #[test]
    fn rejects_corrupt_input() {
        assert!(decompress(&[], 10).is_err());
        // Offset 0.
        assert!(decompress_block(&[0x10, b'a', 0, 0], 100).is_err());
        // Offset beyond the output.
        assert!(decompress_block(&[0x10, b'a', 5, 0], 100).is_err());
        // Literal run past the end.
        assert!(decompress_block(&[0x50, b'a'], 100).is_err());
        // Unterminated length extension.
        assert!(decompress_block(&[0xF0, 255, 255], 100).is_err());
        // Missing offset bytes.
        assert!(decompress_block(&[0x10, b'a', 1], 100).is_err());
        // Huge match length against a small cap.
        assert!(decompress_block(&[0x1F, b'a', 1, 0, 255, 255, 255, 0], 64).is_err());
        // Negative chunk size.
        assert!(decompress(&[1, 0xFF, 0xFF, 0xFF, 0xFF], 10).is_err());
    }

    #[test]
    fn decoder_survives_mutation() {
        let data = sample(3000, 11, 5);
        let framed = compress(&data).unwrap();
        let mut seed = 77u64;
        for _ in 0..3000 {
            let mut bad = framed.clone();
            let at = lcg(&mut seed) as usize % bad.len();
            bad[at] ^= 1 << (lcg(&mut seed) % 8);
            let _ = decompress(&bad, data.len());
            let cut = lcg(&mut seed) as usize % bad.len();
            let _ = decompress(&bad[..cut], data.len());
        }
    }
}
