//! Compressed integer arrays of crate files (USD Core Specification v1.1.0, "Compressed
//! Integer Arrays").
//!
//! Encoding of `n` integers of width `W` bytes (4 or 8):
//!
//! 1. differences from the previous value (the first is taken against 0), wrapping;
//! 2. the most common difference, as a signed `W`-byte integer;
//! 3. `n` two-bit codes, four per byte starting at the low bits, zero padded: `0` = the common
//!    value, `1` = a signed `W/4`-byte integer, `2` = `W/2` bytes, `3` = `W` bytes;
//! 4. the difference values the codes call for, in order.
//!
//! The encoded buffer is then LZ4-compressed with the [`super::lz4`] framing. An array of
//! zero integers has an empty compressed buffer.

use super::lz4;

/// Size of the encoded (pre-LZ4) buffer for `n` integers of `width` bytes in the worst case.
pub fn encoded_bound(n: usize, width: usize) -> Option<usize> {
    if n == 0 {
        return Some(0);
    }
    n.checked_mul(width)?.checked_add(width)?.checked_add(n.checked_mul(2)?.checked_add(7)? / 8)
}

macro_rules! int_codec {
    ($encode:ident, $decode:ident, $compress:ident, $decompress:ident, $full:ty, $half:ty, $quarter:ty) => {
        /// Encode to the pre-LZ4 byte layout.
        pub fn $encode(values: &[$full]) -> Vec<u8> {
            const W: usize = std::mem::size_of::<$full>();
            if values.is_empty() {
                return Vec::new();
            }
            let mut deltas: Vec<$full> = Vec::with_capacity(values.len());
            let mut prev: $full = 0;
            for &v in values {
                deltas.push(v.wrapping_sub(prev));
                prev = v;
            }
            // Most common difference; the largest value wins a tie (as OpenUSD does).
            let mut sorted = deltas.clone();
            sorted.sort_unstable();
            let mut common = sorted[0];
            let mut best = 0usize;
            let mut run_start = 0usize;
            for i in 1..=sorted.len() {
                if i == sorted.len() || sorted[i] != sorted[run_start] {
                    if i - run_start >= best {
                        best = i - run_start;
                        common = sorted[run_start];
                    }
                    run_start = i;
                }
            }
            let code_bytes = (values.len() * 2).div_ceil(8);
            let mut out = Vec::with_capacity(W + code_bytes + values.len());
            out.extend_from_slice(&common.to_le_bytes());
            out.resize(W + code_bytes, 0);
            for (i, &d) in deltas.iter().enumerate() {
                let code: u8 = if d == common {
                    0
                } else if let Ok(q) = <$quarter>::try_from(d) {
                    out.extend_from_slice(&q.to_le_bytes());
                    1
                } else if let Ok(h) = <$half>::try_from(d) {
                    out.extend_from_slice(&h.to_le_bytes());
                    2
                } else {
                    out.extend_from_slice(&d.to_le_bytes());
                    3
                };
                out[W + i / 4] |= code << (2 * (i % 4));
            }
            out
        }

        /// Decode `n` integers from the pre-LZ4 byte layout.
        pub fn $decode(data: &[u8], n: usize) -> Result<Vec<$full>, String> {
            const W: usize = std::mem::size_of::<$full>();
            const H: usize = std::mem::size_of::<$half>();
            const Q: usize = std::mem::size_of::<$quarter>();
            if n == 0 {
                return Ok(Vec::new());
            }
            let code_bytes = n.checked_mul(2).and_then(|b| b.checked_add(7)).ok_or("integer array too large")? / 8;
            let head = data.get(..W).ok_or("compressed integers: truncated common value")?;
            let mut buf = [0u8; W];
            buf.copy_from_slice(head);
            let common = <$full>::from_le_bytes(buf);
            let values_at = W.checked_add(code_bytes).ok_or("integer array too large")?;
            let codes = data.get(W..values_at).ok_or("compressed integers: truncated codes")?;
            let mut pos = values_at;
            let mut out: Vec<$full> = Vec::with_capacity(n);
            let mut prev: $full = 0;
            for i in 0..n {
                let code = (codes[i / 4] >> (2 * (i % 4))) & 3;
                let delta: $full = match code {
                    0 => common,
                    1 => {
                        let b = data.get(pos..pos + Q).ok_or("compressed integers: truncated values")?;
                        pos += Q;
                        let mut t = [0u8; Q];
                        t.copy_from_slice(b);
                        <$full>::from(<$quarter>::from_le_bytes(t))
                    }
                    2 => {
                        let b = data.get(pos..pos + H).ok_or("compressed integers: truncated values")?;
                        pos += H;
                        let mut t = [0u8; H];
                        t.copy_from_slice(b);
                        <$full>::from(<$half>::from_le_bytes(t))
                    }
                    _ => {
                        let b = data.get(pos..pos + W).ok_or("compressed integers: truncated values")?;
                        pos += W;
                        let mut t = [0u8; W];
                        t.copy_from_slice(b);
                        <$full>::from_le_bytes(t)
                    }
                };
                prev = prev.wrapping_add(delta);
                out.push(prev);
            }
            Ok(out)
        }

        /// Encode and LZ4-compress (the bytes stored after the `u64` compressed size).
        pub fn $compress(values: &[$full]) -> Result<Vec<u8>, String> {
            if values.is_empty() {
                return Ok(Vec::new());
            }
            lz4::compress(&$encode(values))
        }

        /// Decompress and decode `n` integers. The caller bounds `n` (the decoded vector
        /// takes `n * W` bytes); the LZ4 output is capped at the worst-case encoded size.
        pub fn $decompress(data: &[u8], n: usize) -> Result<Vec<$full>, String> {
            const W: usize = std::mem::size_of::<$full>();
            if n == 0 {
                return Ok(Vec::new());
            }
            let bound = encoded_bound(n, W).ok_or("integer array too large")?;
            let encoded = lz4::decompress(data, bound)?;
            // Check the minimum size before `decode` allocates room for `n` values.
            if encoded.len() < W + (n * 2).div_ceil(8) {
                return Err("compressed integers: buffer too small for the element count".into());
            }
            $decode(&encoded, n)
        }
    };
}

int_codec!(encode_i32, decode_i32, compress_i32, decompress_i32, i32, i16, i8);
int_codec!(encode_i64, decode_i64, compress_i64, decompress_i64, i64, i32, i16);

/// `u32` view of [`compress_i32`] (indices are stored as their two's complement bits).
pub fn compress_u32(values: &[u32]) -> Result<Vec<u8>, String> {
    let signed: Vec<i32> = values.iter().map(|&v| v as i32).collect();
    compress_i32(&signed)
}

/// `u32` view of [`decompress_i32`].
pub fn decompress_u32(data: &[u8], n: usize) -> Result<Vec<u32>, String> {
    Ok(decompress_i32(data, n)?.into_iter().map(|v| v as u32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *seed >> 16
    }

    #[test]
    fn spec_example() {
        // Core spec example: [123, 124, 125, 100125, 100125, 100126, 100126].
        let values = [123, 124, 125, 100_125, 100_125, 100_126, 100_126];
        let enc = encode_i32(&values);
        let mut want = Vec::new();
        want.extend_from_slice(&1i32.to_le_bytes());
        // Codes, low bits first: 01 00 00 11 | 01 00 01 (pad 00).
        want.push(0b1100_0001);
        want.push(0b0001_0001);
        want.push(123);
        want.extend_from_slice(&100_000i32.to_le_bytes());
        want.push(0);
        want.push(0);
        assert_eq!(enc, want);
        assert_eq!(decode_i32(&enc, values.len()).unwrap(), values);
    }

    #[test]
    fn round_trip_edges_32() {
        let cases: Vec<Vec<i32>> = vec![
            vec![],
            vec![0],
            vec![i32::MIN],
            vec![i32::MAX, i32::MIN, 0, -1, 1, 127, 128, -128, -129, 32_767, 32_768, -32_768, -32_769],
            vec![4; 1000],
            (0..1001).collect(),
            (0..17).map(|i| i * 70_000).collect(),
            vec![-1, -1, -1],
        ];
        for values in cases {
            let c = compress_i32(&values).unwrap();
            assert_eq!(decompress_i32(&c, values.len()).unwrap(), values);
            let u: Vec<u32> = values.iter().map(|&v| v as u32).collect();
            assert_eq!(decompress_u32(&compress_u32(&u).unwrap(), u.len()).unwrap(), u);
        }
    }

    #[test]
    fn round_trip_edges_64() {
        let cases: Vec<Vec<i64>> = vec![
            vec![],
            vec![i64::MIN, i64::MAX, 0, 1, -1],
            vec![32_767, 32_768, -32_768, -32_769, 2_147_483_647, 2_147_483_648, -2_147_483_648, -2_147_483_649],
            vec![7; 33],
            (0..300).map(|i| i64::from(i) * 5_000_000_000).collect(),
        ];
        for values in cases {
            let c = compress_i64(&values).unwrap();
            assert_eq!(decompress_i64(&c, values.len()).unwrap(), values);
        }
    }

    #[test]
    fn round_trip_random() {
        let mut seed = 42u64;
        for round in 0..60 {
            let n = (lcg(&mut seed) % 700) as usize;
            let shift = (round % 4) * 8 + 4;
            let v32: Vec<i32> = (0..n).map(|_| (lcg(&mut seed) as i32) >> (32 - shift)).collect();
            assert_eq!(decompress_i32(&compress_i32(&v32).unwrap(), n).unwrap(), v32);
            let v64: Vec<i64> = (0..n).map(|_| ((lcg(&mut seed) << 20 ^ lcg(&mut seed)) as i64) >> (round % 60)).collect();
            assert_eq!(decompress_i64(&compress_i64(&v64).unwrap(), n).unwrap(), v64);
        }
    }

    #[test]
    fn rejects_corrupt() {
        let values: Vec<i32> = (0..100).map(|i| i * i * 1000).collect();
        let enc = encode_i32(&values);
        assert!(decode_i32(&enc[..enc.len() - 1], values.len()).is_err());
        assert!(decode_i32(&enc[..3], values.len()).is_err());
        assert!(decode_i32(&enc[..10], values.len()).is_err());
        let c = compress_i32(&values).unwrap();
        // Claiming more elements than the buffer holds.
        assert!(decompress_i32(&c, 1_000_000).is_err());
        assert!(decompress_i32(&c, usize::MAX / 2).is_err());
        assert!(decompress_i32(&c[..c.len() / 2], values.len()).is_err());
        assert!(decompress_i32(&[], 3).is_err());
        let mut seed = 5u64;
        for _ in 0..2000 {
            let mut bad = c.clone();
            let at = lcg(&mut seed) as usize % bad.len();
            bad[at] ^= 1 << (lcg(&mut seed) % 8);
            let _ = decompress_i32(&bad, values.len());
            let _ = decompress_i64(&bad, values.len());
        }
    }
}
