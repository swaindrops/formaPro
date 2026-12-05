//! The single seam between the baker and the texture APIs that `forma-core` gains in the
//! texture-mapping Phases 1 and 4 (`ImageRef`, `TextureRef`, material texture slots,
//! `Face::uvs1`, image decoding and PNG encoding).
//!
//! Those APIs are not on this branch yet. Everything else in the crate goes through the
//! functions here, so switching to the real APIs is a change to this file only:
//!
//! | Function here | Becomes |
//! |---|---|
//! | [`encode_png`] | `forma_core::image::encode_png_rgba` |
//! | [`decode_image`] | `forma_core::image::decode` (PNG + baseline JPEG) |
//! | [`face_uvs`] for set 1 | `Face::uvs1` |
//! | [`assign_textures`] | `ImageRef::from_bytes` + `Material::*_tex` slots |
//!
//! [`TEXTURE_SLOTS_AVAILABLE`] and [`IMAGE_DECODE_AVAILABLE`] tell callers which parts work.

use forma_core::{Face, PolyMesh};

/// True once `forma-core` materials carry texture slots and [`assign_textures`] is live.
pub const TEXTURE_SLOTS_AVAILABLE: bool = false;
/// True once [`decode_image`] can read PNG/JPEG files.
pub const IMAGE_DECODE_AVAILABLE: bool = false;
/// True once the second UV set (`Face::uvs1`) exists.
pub const UV_SET_1_AVAILABLE: bool = false;

/// Decoded 8-bit RGBA image, row-major from the top-left (glTF UV convention).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Image {
    /// Wrap raw RGBA8 pixels. Fails when the buffer length does not match the dimensions.
    pub fn from_rgba(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if width == 0 || height == 0 {
            return Err("image has zero size".into());
        }
        if data.len() != expected {
            return Err(format!(
                "image buffer is {} bytes, expected {expected} for {width}x{height} RGBA",
                data.len()
            ));
        }
        Ok(Self { width, height, data })
    }

    #[inline]
    fn texel(&self, x: i64, y: i64) -> [f64; 4] {
        let w = i64::from(self.width);
        let h = i64::from(self.height);
        let xi = x.rem_euclid(w) as usize;
        let yi = y.rem_euclid(h) as usize;
        let i = (yi * self.width as usize + xi) * 4;
        match self.data.get(i..i + 4) {
            Some(p) => [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])],
            None => [0.0; 4],
        }
    }

    /// Bilinear sample with repeat wrapping. `u` runs right and `v` down from the top-left;
    /// texel centers sit at half-integer pixel coordinates. Returns channels in `0..=1`.
    pub fn sample_bilinear(&self, u: f64, v: f64) -> [f64; 4] {
        if !u.is_finite() || !v.is_finite() {
            return [0.0; 4];
        }
        let fx = (u - u.floor()) * f64::from(self.width) - 0.5;
        let fy = (v - v.floor()) * f64::from(self.height) - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let (x0, y0) = (x0 as i64, y0 as i64);
        let c00 = self.texel(x0, y0);
        let c10 = self.texel(x0 + 1, y0);
        let c01 = self.texel(x0, y0 + 1);
        let c11 = self.texel(x0 + 1, y0 + 1);
        let mut out = [0.0; 4];
        for (c, o) in out.iter_mut().enumerate() {
            let top = c00[c] + (c10[c] - c00[c]) * tx;
            let bot = c01[c] + (c11[c] - c01[c]) * tx;
            *o = (top + (bot - top) * ty) / 255.0;
        }
        out
    }
}

/// Decode an encoded image file for box projection.
///
/// Pending: `forma-core`'s decoder (`decode_png` / `decode_jpeg`) has not landed on this
/// branch, so this always fails with an explanatory message.
pub fn decode_image(_bytes: &[u8]) -> Result<Image, String> {
    Err("image decoding is not available yet: it needs forma-core's PNG/JPEG decoder \
         (texture-mapping Phase 1), which this build does not include"
        .into())
}

/// UVs of `face` in UV set `set`, when the face has one UV per corner in that set.
pub fn face_uvs(face: &Face, set: u8) -> Option<&[[f32; 2]]> {
    match set {
        0 if !face.uvs.is_empty() && face.uvs.len() == face.verts.len() => Some(&face.uvs),
        // Pending: set 1 reads `face.uvs1` once Phase 1 adds it.
        _ => None,
    }
}

/// Number of faces that carry UVs in `set`.
pub fn faces_with_uvs(mesh: &PolyMesh, set: u8) -> usize {
    mesh.faces.iter().filter(|f| face_uvs(f, set).is_some()).count()
}

/// Encoded PNGs to attach to a part's material. `None` leaves a slot unchanged.
#[derive(Debug, Clone, Default)]
pub struct TextureAssignment<'a> {
    /// Stem used for image names, normally the part name.
    pub name: &'a str,
    pub uv_set: u8,
    pub base_color_png: Option<&'a [u8]>,
    /// ORM image: R = occlusion, G = roughness, B = metallic.
    pub orm_png: Option<&'a [u8]>,
    /// The ORM image's G/B channels hold baked roughness/metallic.
    pub orm_has_roughness: bool,
    pub orm_has_metallic: bool,
    /// The ORM image's R channel holds baked ambient occlusion.
    pub orm_has_occlusion: bool,
    pub normal_png: Option<&'a [u8]>,
}

/// Attach baked images to every material of `mesh`.
///
/// Pending: needs `ImageRef::from_bytes`, `TextureRef` and the `Material` texture slots from
/// Phase 1. Until then this fails and leaves `mesh` untouched.
pub fn assign_textures(_mesh: &mut PolyMesh, _textures: &TextureAssignment<'_>) -> Result<(), String> {
    Err("material texture slots are not available yet: they need forma-core's Phase 1 \
         texture API, which this build does not include"
        .into())
}

// ---------------------------------------------------------------------------------------
// PNG encoding. Temporary private encoder (fixed-Huffman deflate with LZ77 matching);
// replace the body of `encode_png` with `forma_core::image::encode_png_rgba` when it lands.
// ---------------------------------------------------------------------------------------

/// Encode 8-bit RGBA pixels as a PNG file.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize, height as usize);
    let row = w.checked_mul(4).ok_or_else(|| "png: width overflow".to_string())?;
    let expected = row.checked_mul(h).ok_or_else(|| "png: size overflow".to_string())?;
    if width == 0 || height == 0 {
        return Err("png: image has zero size".into());
    }
    if rgba.len() != expected {
        return Err(format!(
            "png: buffer is {} bytes, expected {expected} for {width}x{height} RGBA",
            rgba.len()
        ));
    }

    // Filter type 0 (None) on every scanline.
    let mut raw = Vec::with_capacity(expected + h);
    for line in rgba.chunks_exact(row) {
        raw.push(0);
        raw.extend_from_slice(line);
    }

    let mut zlib = vec![0x78, 0x01];
    deflate_fixed(&raw, &mut zlib);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit, RGBA, deflate, adaptive, no interlace
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &zlib);
    write_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

fn write_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *slot = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += u32::from(x);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

struct BitSink<'a> {
    out: &'a mut Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitSink<'_> {
    /// Append `n` bits, least significant first.
    #[inline]
    fn put(&mut self, value: u32, n: u32) {
        self.acc |= u64::from(value) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    /// Append an `n`-bit Huffman code, most significant bit first.
    #[inline]
    fn put_code(&mut self, code: u32, n: u32) {
        self.put(code.reverse_bits() >> (32 - n), n);
    }

    fn literal_or_length(&mut self, sym: u32) {
        match sym {
            0..=143 => self.put_code(0x30 + sym, 8),
            144..=255 => self.put_code(0x190 + (sym - 144), 9),
            256..=279 => self.put_code(sym - 256, 7),
            _ => self.put_code(0xC0 + (sym - 280), 8),
        }
    }

    fn finish(&mut self) {
        if self.bits > 0 {
            self.out.push(self.acc as u8);
            self.acc = 0;
            self.bits = 0;
        }
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// One final fixed-Huffman deflate block with greedy hash-chain LZ77 matching.
fn deflate_fixed(raw: &[u8], out: &mut Vec<u8>) {
    const HASH_BITS: u32 = 15;
    const WINDOW: usize = 32768;
    const MAX_LEN: usize = 258;
    const CHAIN: usize = 16;
    const NONE: u32 = u32::MAX;

    let mut sink = BitSink { out, acc: 0, bits: 0 };
    sink.put(1, 1); // BFINAL
    sink.put(1, 2); // BTYPE = fixed Huffman

    let n = raw.len();
    let mut head = vec![NONE; 1 << HASH_BITS];
    let mut prev = vec![NONE; n];
    let hash = |i: usize| -> usize {
        let v = u32::from(raw[i]) | (u32::from(raw[i + 1]) << 8) | (u32::from(raw[i + 2]) << 16);
        (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize
    };

    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 3 <= n {
            let max_len = MAX_LEN.min(n - i);
            let mut cand = head[hash(i)];
            let mut steps = 0;
            while cand != NONE && steps < CHAIN {
                let c = cand as usize;
                if i - c > WINDOW {
                    break;
                }
                let mut l = 0;
                while l < max_len && raw[c + l] == raw[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = i - c;
                    if l == max_len {
                        break;
                    }
                }
                cand = prev[c];
                steps += 1;
            }
        }

        let advance = if best_len >= 3 {
            let li = LEN_BASE.partition_point(|&b| usize::from(b) <= best_len) - 1;
            sink.literal_or_length(257 + li as u32);
            sink.put((best_len - usize::from(LEN_BASE[li])) as u32, u32::from(LEN_EXTRA[li]));
            let di = DIST_BASE.partition_point(|&b| usize::from(b) <= best_dist) - 1;
            sink.put_code(di as u32, 5);
            sink.put((best_dist - usize::from(DIST_BASE[di])) as u32, u32::from(DIST_EXTRA[di]));
            best_len
        } else {
            sink.literal_or_length(u32::from(raw[i]));
            1
        };
        for j in i..i + advance {
            if j + 3 <= n {
                let hj = hash(j);
                prev[j] = head[hj];
                head[hj] = j as u32;
            }
        }
        i += advance;
    }
    sink.literal_or_length(256);
    sink.finish();
}

#[cfg(test)]
pub(crate) mod test_inflate {
    //! Minimal zlib/PNG reader for tests: fixed-Huffman and stored blocks, filter type 0.

    use super::{DIST_BASE, DIST_EXTRA, LEN_BASE, LEN_EXTRA};

    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl Bits<'_> {
        fn bit(&mut self) -> u32 {
            let b = (self.data[self.pos >> 3] >> (self.pos & 7)) & 1;
            self.pos += 1;
            u32::from(b)
        }
        fn bits(&mut self, n: u32) -> u32 {
            (0..n).fold(0, |acc, i| acc | (self.bit() << i))
        }
        fn code(&mut self, n: u32) -> u32 {
            (0..n).fold(0, |acc, _| (acc << 1) | self.bit())
        }
    }

    fn inflate(data: &[u8]) -> Vec<u8> {
        let mut r = Bits { data, pos: 0 };
        let mut out = Vec::new();
        loop {
            let last = r.bits(1);
            assert_eq!(r.bits(2), 1, "test inflate only reads fixed-Huffman blocks");
            loop {
                let mut c = r.code(7);
                let sym = if c <= 0x17 {
                    256 + c
                } else {
                    c = (c << 1) | r.bit();
                    if (0x30..=0xBF).contains(&c) {
                        c - 0x30
                    } else if (0xC0..=0xC7).contains(&c) {
                        280 + c - 0xC0
                    } else {
                        c = (c << 1) | r.bit();
                        144 + c - 0x190
                    }
                };
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym - 257) as usize;
                    let len = usize::from(LEN_BASE[li]) + r.bits(u32::from(LEN_EXTRA[li])) as usize;
                    let di = r.code(5) as usize;
                    let dist = usize::from(DIST_BASE[di]) + r.bits(u32::from(DIST_EXTRA[di])) as usize;
                    for _ in 0..len {
                        out.push(out[out.len() - dist]);
                    }
                }
            }
            if last == 1 {
                return out;
            }
        }
    }

    /// Decode a PNG written by `encode_png` back to `(width, height, rgba)`.
    pub(crate) fn decode_png(png: &[u8]) -> (u32, u32, Vec<u8>) {
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let mut pos = 8;
        let (mut w, mut h) = (0u32, 0u32);
        let mut idat = Vec::new();
        while pos < png.len() {
            let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
            let tag = &png[pos + 4..pos + 8];
            let body = &png[pos + 8..pos + 8 + len];
            let crc = u32::from_be_bytes([
                png[pos + 8 + len],
                png[pos + 9 + len],
                png[pos + 10 + len],
                png[pos + 11 + len],
            ]);
            assert_eq!(crc, super::crc32(&png[pos + 4..pos + 8 + len]), "chunk crc");
            match tag {
                b"IHDR" => {
                    w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                    h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                    assert_eq!(&body[8..13], &[8, 6, 0, 0, 0]);
                }
                b"IDAT" => idat.extend_from_slice(body),
                _ => {}
            }
            pos += 12 + len;
        }
        assert_eq!(&idat[..2], &[0x78, 0x01]);
        let raw = inflate(&idat[2..idat.len() - 4]);
        let adler = u32::from_be_bytes([
            idat[idat.len() - 4],
            idat[idat.len() - 3],
            idat[idat.len() - 2],
            idat[idat.len() - 1],
        ]);
        assert_eq!(adler, super::adler32(&raw), "adler32");
        let row = w as usize * 4;
        let mut rgba = Vec::with_capacity(row * h as usize);
        for line in raw.chunks_exact(row + 1) {
            assert_eq!(line[0], 0, "filter type");
            rgba.extend_from_slice(&line[1..]);
        }
        (w, h, rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trips_flat_noisy_and_repetitive_images() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let flat = vec![200u8; 64 * 48 * 4];
        let noisy: Vec<u8> = (0..33 * 17 * 4).map(|_| next()).collect();
        let stripes: Vec<u8> = (0..300 * 7 * 4).map(|i| ((i / 4) % 5 * 50) as u8).collect();
        for (w, h, px) in [(64u32, 48u32, flat), (33, 17, noisy), (300, 7, stripes), (1, 1, vec![1, 2, 3, 4])] {
            let png = encode_png(w, h, &px).expect("encode");
            let (dw, dh, back) = test_inflate::decode_png(&png);
            assert_eq!((dw, dh), (w, h));
            assert_eq!(back, px);
        }
    }

    #[test]
    fn png_compresses_flat_images_and_rejects_bad_input() {
        let flat = vec![128u8; 256 * 256 * 4];
        let png = encode_png(256, 256, &flat).expect("encode");
        assert!(png.len() < 8 * 1024, "flat image should compress, got {} bytes", png.len());
        assert!(encode_png(0, 4, &[]).is_err());
        assert!(encode_png(2, 2, &[0; 15]).is_err());
    }

    #[test]
    fn crc_and_adler_known_values() {
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn bilinear_sampling_uses_texel_centers_and_repeats() {
        // 2x1 image: black, white.
        let img = Image::from_rgba(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).expect("image");
        assert!((img.sample_bilinear(0.25, 0.5)[0] - 0.0).abs() < 1e-12);
        assert!((img.sample_bilinear(0.75, 0.5)[0] - 1.0).abs() < 1e-12);
        assert!((img.sample_bilinear(0.5, 0.5)[0] - 0.5).abs() < 1e-12);
        // Wraps: u = 0 sits halfway between the last and first texel.
        assert!((img.sample_bilinear(0.0, 0.5)[0] - 0.5).abs() < 1e-12);
        assert!((img.sample_bilinear(-3.25, 7.5)[0] - 1.0).abs() < 1e-12);
        assert_eq!(img.sample_bilinear(f64::NAN, 0.0), [0.0; 4]);
        assert!(Image::from_rgba(2, 2, vec![0; 3]).is_err());
        assert!(Image::from_rgba(0, 2, Vec::new()).is_err());
    }

    #[test]
    fn pending_apis_fail_cleanly() {
        assert!(decode_image(&[0x89, b'P', b'N', b'G']).is_err());
        let mut mesh = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
        assert!(assign_textures(&mut mesh, &TextureAssignment::default()).is_err());
        assert_eq!(faces_with_uvs(&mesh, 0), 0);
        assert_eq!(faces_with_uvs(&mesh, 1), 0);
    }
}
