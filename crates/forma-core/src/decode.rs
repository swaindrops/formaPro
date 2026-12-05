//! Std-only image decoding for texture mapping: PNG (all color types / bit depths, Adam7),
//! baseline JPEG (Huffman, 4:4:4 / 4:2:2 / 4:2:0 / 4:4:0, restart markers), glTF-convention
//! texture sampling, sRGB transfer helpers and an RGBA PNG encoder.
//!
//! Every decoder returns `Err` on malformed input; none of them panic. Output sizes are capped
//! by the header dimensions (max 16384 per side) and by the compressed payload size, so a small
//! file cannot force a huge allocation.

use crate::render::{crc32, encode_png_bpp};

/// 8-bit RGBA image, row-major, top row first.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Texture wrap mode (glTF sampler wrapS / wrapT). `Mirror` = MIRRORED_REPEAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WrapMode {
    #[default]
    Repeat,
    Clamp,
    Mirror,
}

const MAX_DIM: u32 = 16384;
const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn err<T>(msg: &str) -> Result<T, String> {
    Err(msg.to_string())
}

/// Decode a PNG or JPEG, chosen by magic bytes.
pub fn decode(bytes: &[u8]) -> Result<RgbaImage, String> {
    if bytes.starts_with(&PNG_SIG) {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg(bytes)
    } else {
        err("unsupported image format (expected PNG or JPEG)")
    }
}

/// Encode 8-bit RGBA as PNG (Sub filter + fixed-Huffman deflate, shared with the renderer).
/// The file is RGBA (color type 6) when any pixel is translucent and RGB (color type 2) when
/// the image is fully opaque; both decode back to the same RGBA pixels.
/// Returns an empty Vec when `w` or `h` is 0; missing pixel bytes are treated as zero.
pub fn encode_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let need = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if rgba.len() >= need {
        // Fully opaque images (every baked map) are written as 8-bit RGB: the alpha byte
        // costs a whole literal per pixel in the fixed-Huffman stream and decodes to 255 anyway.
        if rgba[..need].chunks_exact(4).all(|p| p[3] == 255) {
            let rgb: Vec<u8> = rgba[..need].chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            return encode_png_bpp(w, h, &rgb, 3, 2);
        }
        encode_png_bpp(w, h, rgba, 4, 6)
    } else {
        let mut padded = rgba.to_vec();
        padded.resize(need, 0);
        encode_png_bpp(w, h, &padded, 4, 6)
    }
}

// ---------------------------------------------------------------------------------------------
// sRGB
// ---------------------------------------------------------------------------------------------

/// sRGB-encoded value (0..1) to linear (IEC 61966-2-1 piecewise curve).
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear value (0..1) to sRGB encoding (inverse of [`srgb_to_linear`]).
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

// ---------------------------------------------------------------------------------------------
// Sampling (glTF UV: u right, v down, origin top-left, texel centers at (i + 0.5) / n)
// ---------------------------------------------------------------------------------------------

fn wrap_index(i: i64, n: usize, mode: WrapMode) -> usize {
    let n = n as i64;
    let r = match mode {
        WrapMode::Repeat => i.rem_euclid(n),
        WrapMode::Clamp => i.clamp(0, n - 1),
        WrapMode::Mirror => {
            let m = i.rem_euclid(2 * n);
            if m < n {
                m
            } else {
                2 * n - 1 - m
            }
        }
    };
    r as usize
}

impl RgbaImage {
    fn is_valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.data.len() >= (self.width as usize) * (self.height as usize) * 4
    }

    fn texel(&self, x: usize, y: usize) -> [f32; 4] {
        let i = (y * self.width as usize + x) * 4;
        match self.data.get(i..i + 4) {
            Some(p) => [p[0], p[1], p[2], p[3]].map(|c| c as f32 / 255.0),
            None => [0.0; 4],
        }
    }

    /// Nearest-texel sample; returns RGBA in 0..1 (raw stored values, no color conversion).
    pub fn sample_nearest(&self, u: f32, v: f32, wrap_s: WrapMode, wrap_t: WrapMode) -> [f32; 4] {
        if !self.is_valid() {
            return [0.0; 4];
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let fx = (finite(u) * w as f64).floor() as i64;
        let fy = (finite(v) * h as f64).floor() as i64;
        self.texel(wrap_index(fx, w, wrap_s), wrap_index(fy, h, wrap_t))
    }

    /// Bilinear sample; returns RGBA in 0..1 (raw stored values, no color conversion).
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap_s: WrapMode, wrap_t: WrapMode) -> [f32; 4] {
        if !self.is_valid() {
            return [0.0; 4];
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let fx = finite(u) * w as f64 - 0.5;
        let fy = finite(v) * h as f64 - 0.5;
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = ((fx - x0) as f32, (fy - y0) as f32);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let xa = wrap_index(x0, w, wrap_s);
        let xb = wrap_index(x0.saturating_add(1), w, wrap_s);
        let ya = wrap_index(y0, h, wrap_t);
        let yb = wrap_index(y0.saturating_add(1), h, wrap_t);
        let (p00, p10, p01, p11) = (self.texel(xa, ya), self.texel(xb, ya), self.texel(xa, yb), self.texel(xb, yb));
        let mut out = [0.0f32; 4];
        for (c, o) in out.iter_mut().enumerate() {
            let top = p00[c] + (p10[c] - p00[c]) * tx;
            let bot = p01[c] + (p11[c] - p01[c]) * tx;
            *o = top + (bot - top) * ty;
        }
        out
    }
}

fn finite(x: f32) -> f64 {
    if x.is_finite() {
        x as f64
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------------------------
// Inflate (RFC 1950 / 1951)
// ---------------------------------------------------------------------------------------------

/// LSB-first bit reader; reading past the end yields zero padding and then an error on consume.
struct BitIn<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
    pad: u32,
}

impl<'a> BitIn<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitIn { data, pos: 0, buf: 0, n: 0, pad: 0 }
    }

    fn refill(&mut self) {
        while self.n <= 56 {
            let b = match self.data.get(self.pos) {
                Some(&b) => {
                    self.pos += 1;
                    b
                }
                None => {
                    self.pad += 8;
                    0
                }
            };
            self.buf |= (b as u64) << self.n;
            self.n += 8;
        }
    }

    fn peek(&mut self, k: u32) -> u32 {
        if self.n < k {
            self.refill();
        }
        (self.buf & ((1u64 << k) - 1)) as u32
    }

    fn consume(&mut self, k: u32) -> Result<(), String> {
        if self.n < k {
            self.refill();
        }
        self.buf >>= k;
        self.n -= k;
        if self.n < self.pad {
            return err("deflate stream truncated");
        }
        Ok(())
    }

    fn bits(&mut self, k: u32) -> Result<u32, String> {
        let v = self.peek(k);
        self.consume(k)?;
        Ok(v)
    }

    fn align(&mut self) {
        let r = self.n % 8;
        self.buf >>= r;
        self.n -= r;
    }

    /// Byte offset of the next unread whole byte (after `align`).
    fn byte_pos(&self) -> usize {
        self.pos - ((self.n.saturating_sub(self.pad)) / 8) as usize
    }
}

const FAST_BITS: u32 = 10;

/// Canonical Huffman decoder: 10-bit lookup table plus bit-serial fallback for longer codes.
struct Huff {
    fast: Vec<u16>, // sym << 4 | len, 0 = not in table
    counts: [u16; 16],
    syms: Vec<u16>,
}

impl Huff {
    fn new(lens: &[u8]) -> Result<Huff, String> {
        let mut counts = [0u16; 16];
        for &l in lens {
            if l > 15 {
                return err("bad code length");
            }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return err("over-subscribed Huffman code");
            }
        }
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + counts[l];
        }
        let mut syms = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                let o = &mut offs[l as usize];
                if let Some(slot) = syms.get_mut(*o as usize) {
                    *slot = s as u16;
                }
                *o += 1;
            }
        }
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for l in 1..16 {
            code = (code + counts[l - 1] as u32) << 1;
            next[l] = code;
        }
        let mut fast = vec![0u16; 1 << FAST_BITS];
        for (s, &l) in lens.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as u32;
            let c = next[l as usize];
            next[l as usize] += 1;
            if l <= FAST_BITS {
                let rev = c.reverse_bits() >> (32 - l);
                let mut j = rev as usize;
                while j < fast.len() {
                    fast[j] = ((s as u16) << 4) | l as u16;
                    j += 1 << l;
                }
            }
        }
        Ok(Huff { fast, counts, syms })
    }

    fn decode(&self, br: &mut BitIn) -> Result<u16, String> {
        let e = self.fast[br.peek(FAST_BITS) as usize];
        if e != 0 {
            br.consume((e & 15) as u32)?;
            return Ok(e >> 4);
        }
        // Bit-serial canonical decode (puff style).
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for &count in &self.counts[1..] {
            code |= br.bits(1)? as i32;
            let count = count as i32;
            if code - count < first {
                return self
                    .syms
                    .get((index + code - first) as usize)
                    .copied()
                    .ok_or_else(|| "bad Huffman code".to_string());
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        err("bad Huffman code")
    }
}

const LBASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn inflate_block(br: &mut BitIn, out: &mut Vec<u8>, cap: usize, lit: &Huff, dist: &Huff) -> Result<(), String> {
    loop {
        let sym = lit.decode(br)? as usize;
        if sym < 256 {
            if out.len() >= cap {
                return err("decompressed data exceeds expected size");
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = sym - 257;
            let (&base, &ext) = LBASE.get(li).zip(LEXT.get(li)).ok_or("bad length code")?;
            let len = base as usize + br.bits(ext as u32)? as usize;
            let di = dist.decode(br)? as usize;
            let (&base, &ext) = DBASE.get(di).zip(DEXT.get(di)).ok_or("bad distance code")?;
            let d = base as usize + br.bits(ext as u32)? as usize;
            if d > out.len() {
                return err("deflate distance too far back");
            }
            if out.len() + len > cap {
                return err("decompressed data exceeds expected size");
            }
            let start = out.len() - d;
            for i in 0..len {
                let b = out[start + i];
                out.push(b);
            }
        }
    }
}

/// Raw DEFLATE decode into `out`, never growing it beyond `cap` bytes.
fn inflate(br: &mut BitIn, out: &mut Vec<u8>, cap: usize) -> Result<(), String> {
    loop {
        let last = br.bits(1)?;
        match br.bits(2)? {
            0 => {
                br.align();
                let len = br.bits(16)?;
                let nlen = br.bits(16)?;
                if len != !nlen & 0xFFFF {
                    return err("stored block length mismatch");
                }
                if out.len() + len as usize > cap {
                    return err("decompressed data exceeds expected size");
                }
                for _ in 0..len {
                    out.push(br.bits(8)? as u8);
                }
            }
            1 => {
                let mut lens = [8u8; 288];
                lens[144..256].fill(9);
                lens[256..280].fill(7);
                let lit = Huff::new(&lens)?;
                let dist = Huff::new(&[5u8; 30])?;
                inflate_block(br, out, cap, &lit, &dist)?;
            }
            2 => {
                let hlit = br.bits(5)? as usize + 257;
                let hdist = br.bits(5)? as usize + 1;
                let hclen = br.bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return err("bad dynamic block header");
                }
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl = [0u8; 19];
                for &o in &ORDER[..hclen] {
                    cl[o] = br.bits(3)? as u8;
                }
                let clh = Huff::new(&cl)?;
                let mut lens = vec![0u8; hlit + hdist];
                let mut i = 0;
                while i < lens.len() {
                    let sym = clh.decode(br)?;
                    let (val, rep) = match sym {
                        0..=15 => (sym as u8, 1),
                        16 => {
                            let prev = *lens.get(i.wrapping_sub(1)).ok_or("repeat with no previous length")?;
                            (prev, 3 + br.bits(2)? as usize)
                        }
                        17 => (0, 3 + br.bits(3)? as usize),
                        _ => (0, 11 + br.bits(7)? as usize),
                    };
                    if i + rep > lens.len() {
                        return err("code lengths overflow");
                    }
                    lens[i..i + rep].fill(val);
                    i += rep;
                }
                if lens[256] == 0 {
                    return err("missing end-of-block code");
                }
                let lit = Huff::new(&lens[..hlit])?;
                let dist = Huff::new(&lens[hlit..])?;
                inflate_block(br, out, cap, &lit, &dist)?;
            }
            _ => return err("invalid deflate block type"),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// zlib (RFC 1950) decode with Adler-32 verification; output capped at `cap` bytes.
fn zlib_decompress(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return err("zlib stream too short");
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0F != 8 || cmf >> 4 > 7 || ((cmf as u32) << 8 | flg as u32) % 31 != 0 {
        return err("bad zlib header");
    }
    if flg & 0x20 != 0 {
        return err("zlib preset dictionary not supported");
    }
    let body = &data[2..];
    let mut br = BitIn::new(body);
    let mut out = Vec::with_capacity(cap);
    inflate(&mut br, &mut out, cap)?;
    br.align();
    let p = br.byte_pos();
    let tail = body.get(p..p + 4).ok_or("missing Adler-32 checksum")?;
    if u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]) != adler32(&out) {
        return err("Adler-32 mismatch");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------------------------

const ADAM7: [(usize, usize, usize, usize); 7] =
    [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

fn be32(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "unexpected end of data".to_string())
}

/// Decode a PNG to RGBA8 (16-bit samples keep their high byte).
pub fn decode_png(bytes: &[u8]) -> Result<RgbaImage, String> {
    if !bytes.starts_with(&PNG_SIG) {
        return err("not a PNG (bad signature)");
    }
    let mut pos = 8;
    let mut hdr: Option<(u32, u32, u8, u8, u8)> = None;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut trns: Option<Vec<u8>> = None;
    let mut idat = Vec::new();
    let mut ended = false;
    while !ended {
        let len = be32(bytes, pos)? as usize;
        if len > 0x7FFF_FFFF {
            return err("PNG chunk too long");
        }
        let tag: [u8; 4] = bytes
            .get(pos + 4..pos + 8)
            .and_then(|t| t.try_into().ok())
            .ok_or("truncated PNG chunk")?;
        let data = bytes.get(pos + 8..pos + 8 + len).ok_or("truncated PNG chunk")?;
        if be32(bytes, pos + 8 + len)? != crc32(&tag, data) {
            return err("PNG chunk CRC mismatch");
        }
        pos += 12 + len;
        if hdr.is_none() && &tag != b"IHDR" {
            return err("PNG must start with IHDR");
        }
        match &tag {
            b"IHDR" => {
                if hdr.is_some() || len != 13 {
                    return err("bad IHDR");
                }
                let (w, h) = (be32(data, 0)?, be32(data, 4)?);
                let (depth, ct) = (data[8], data[9]);
                if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
                    return Err(format!("unsupported PNG size {w}x{h} (1..={MAX_DIM})"));
                }
                let ok = match ct {
                    0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
                    3 => matches!(depth, 1 | 2 | 4 | 8),
                    2 | 4 | 6 => matches!(depth, 8 | 16),
                    _ => false,
                };
                if !ok || data[10] != 0 || data[11] != 0 || data[12] > 1 {
                    return err("unsupported PNG color type / bit depth / method");
                }
                hdr = Some((w, h, depth, ct, data[12]));
            }
            b"PLTE" => {
                if len % 3 != 0 || len == 0 || len > 768 {
                    return err("bad PLTE");
                }
                palette = data.chunks_exact(3).map(|c| [c[0], c[1], c[2], 255]).collect();
            }
            b"tRNS" => trns = Some(data.to_vec()),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => ended = true,
            _ => {
                if tag[0] & 0x20 == 0 {
                    return Err(format!("unknown critical PNG chunk {}", String::from_utf8_lossy(&tag)));
                }
            }
        }
    }
    let (w, h, depth, ct, interlace) = hdr.ok_or("missing IHDR")?;
    if idat.is_empty() {
        return err("missing IDAT");
    }
    if ct == 3 {
        if palette.is_empty() {
            return err("palette image without PLTE");
        }
        if let Some(t) = &trns {
            for (p, &a) in palette.iter_mut().zip(t.iter()) {
                p[3] = a;
            }
        }
    }
    let channels = match ct {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    let key: Option<[u16; 3]> = match (ct, &trns) {
        (0, Some(t)) if t.len() >= 2 => {
            let g = u16::from_be_bytes([t[0], t[1]]);
            Some([g, g, g])
        }
        (2, Some(t)) if t.len() >= 6 => Some([
            u16::from_be_bytes([t[0], t[1]]),
            u16::from_be_bytes([t[2], t[3]]),
            u16::from_be_bytes([t[4], t[5]]),
        ]),
        _ => None,
    };
    let (wu, hu) = (w as usize, h as usize);
    let bits_pp = channels * depth as usize;
    let fbpp = (bits_pp / 8).max(1);
    let passes: Vec<(usize, usize, usize, usize, usize, usize)> = if interlace == 1 {
        ADAM7
            .iter()
            .map(|&(x0, y0, dx, dy)| (x0, y0, dx, dy, wu.saturating_sub(x0).div_ceil(dx), hu.saturating_sub(y0).div_ceil(dy)))
            .collect()
    } else {
        vec![(0, 0, 1, 1, wu, hu)]
    };
    let raw_size: usize = passes
        .iter()
        .filter(|p| p.4 > 0 && p.5 > 0)
        .map(|p| p.5 * (1 + (p.4 * bits_pp).div_ceil(8)))
        .sum();
    // Deflate expands at most ~1032:1; reject impossible ratios before allocating (bomb guard).
    if raw_size as u64 > idat.len() as u64 * 1032 + 1024 {
        return err("PNG image data too short for its dimensions");
    }
    let raw = zlib_decompress(&idat, raw_size)?;
    if raw.len() != raw_size {
        return err("PNG image data size mismatch");
    }
    let mut out = vec![0u8; wu * hu * 4];
    let maxv = (1u32 << depth) - 1;
    let to8 = |s: u16| -> u8 {
        match depth {
            16 => (s >> 8) as u8,
            8 => s as u8,
            _ => (s as u32 * 255 / maxv) as u8,
        }
    };
    let mut off = 0;
    for &(x0, y0, dx, dy, pw, ph) in &passes {
        if pw == 0 || ph == 0 {
            continue;
        }
        let rb = (pw * bits_pp).div_ceil(8);
        let mut prev = vec![0u8; rb];
        let mut cur = vec![0u8; rb];
        for py in 0..ph {
            let ft = raw[off];
            cur.copy_from_slice(&raw[off + 1..off + 1 + rb]);
            off += 1 + rb;
            unfilter(ft, &mut cur, &prev, fbpp)?;
            let sample = |i: usize| -> u16 {
                match depth {
                    16 => u16::from_be_bytes([cur[2 * i], cur[2 * i + 1]]),
                    8 => cur[i] as u16,
                    d => {
                        let bit = i * d as usize;
                        ((cur[bit / 8] >> (8 - d as usize - bit % 8)) as u16) & maxv as u16
                    }
                }
            };
            let y = y0 + py * dy;
            for px in 0..pw {
                let x = x0 + px * dx;
                let s = px * channels;
                let rgba = match ct {
                    0 => {
                        let g = sample(s);
                        let a = if key.is_some_and(|k| k[0] == g) { 0 } else { 255 };
                        let g = to8(g);
                        [g, g, g, a]
                    }
                    2 => {
                        let c = [sample(s), sample(s + 1), sample(s + 2)];
                        let a = if key == Some(c) { 0 } else { 255 };
                        [to8(c[0]), to8(c[1]), to8(c[2]), a]
                    }
                    3 => *palette.get(sample(s) as usize).ok_or("palette index out of range")?,
                    4 => {
                        let g = to8(sample(s));
                        [g, g, g, to8(sample(s + 1))]
                    }
                    _ => [to8(sample(s)), to8(sample(s + 1)), to8(sample(s + 2)), to8(sample(s + 3))],
                };
                let o = (y * wu + x) * 4;
                out[o..o + 4].copy_from_slice(&rgba);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    }
    Ok(RgbaImage { width: w, height: h, data: out })
}

fn unfilter(ft: u8, cur: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), String> {
    match ft {
        0 => {}
        1 => {
            for i in bpp..cur.len() {
                cur[i] = cur[i].wrapping_add(cur[i - bpp]);
            }
        }
        2 => {
            for (c, &p) in cur.iter_mut().zip(prev) {
                *c = c.wrapping_add(p);
            }
        }
        3 => {
            for i in 0..cur.len() {
                let left = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                cur[i] = cur[i].wrapping_add(((left + prev[i] as u16) / 2) as u8);
            }
        }
        4 => {
            for i in 0..cur.len() {
                let (a, b, c) = if i >= bpp {
                    (cur[i - bpp] as i16, prev[i] as i16, prev[i - bpp] as i16)
                } else {
                    (0, prev[i] as i16, 0)
                };
                let p = a + b - c;
                let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                let pred = if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                };
                cur[i] = cur[i].wrapping_add(pred as u8);
            }
        }
        _ => return err("bad PNG filter type"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// JPEG (baseline sequential Huffman)
// ---------------------------------------------------------------------------------------------

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
    54, 47, 55, 62, 63,
];

/// MSB-first entropy-coded-segment reader: unstuffs 0xFF00 and feeds zeros once a marker is reached.
struct JBits<'a> {
    d: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
    marker: bool,
}

impl JBits<'_> {
    fn fill(&mut self) {
        while self.n <= 56 {
            let mut b = 0u8;
            if !self.marker {
                match self.d.get(self.pos) {
                    Some(0xFF) => {
                        if self.d.get(self.pos + 1) == Some(&0) {
                            b = 0xFF;
                            self.pos += 2;
                        } else {
                            self.marker = true;
                        }
                    }
                    Some(&x) => {
                        b = x;
                        self.pos += 1;
                    }
                    None => self.marker = true,
                }
            }
            self.buf |= (b as u64) << (56 - self.n);
            self.n += 8;
        }
    }

    fn get(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        if self.n < k {
            self.fill();
        }
        let v = (self.buf >> (64 - k)) as u32;
        self.buf <<= k;
        self.n -= k;
        v
    }

    /// Byte-align at a restart boundary and skip the RSTn marker (resyncing past stray bytes).
    fn restart(&mut self) {
        self.buf = 0;
        self.n = 0;
        self.marker = false;
        while let Some(&b) = self.d.get(self.pos) {
            if b != 0xFF {
                self.pos += 1;
                continue;
            }
            match self.d.get(self.pos + 1) {
                Some(0xD0..=0xD7) => {
                    self.pos += 2;
                    return;
                }
                Some(0) => self.pos += 2,
                _ => return,
            }
        }
    }
}

struct JHuff {
    fast: [u16; 512], // len << 8 | sym, 0 = miss
    maxcode: [i32; 17],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
}

impl JHuff {
    fn new(counts: &[u8], vals: &[u8]) -> Result<JHuff, String> {
        let mut h = JHuff { fast: [0; 512], maxcode: [-1; 17], valptr: [0; 17], mincode: [0; 17], vals: vals.to_vec() };
        let (mut code, mut k) = (0i32, 0i32);
        for l in 1..=16usize {
            h.valptr[l] = k;
            h.mincode[l] = code;
            for _ in 0..counts[l - 1] {
                if l <= 9 {
                    let sym = *vals.get(k as usize).ok_or("bad DHT")? as u16;
                    let base = (code as usize) << (9 - l);
                    for e in h.fast.iter_mut().skip(base).take(1 << (9 - l)) {
                        *e = (l as u16) << 8 | sym;
                    }
                }
                code += 1;
                k += 1;
            }
            if code >= 1 << l {
                return err("bad JPEG Huffman table");
            }
            if counts[l - 1] > 0 {
                h.maxcode[l] = code - 1;
            }
            code <<= 1;
        }
        Ok(h)
    }

    fn decode(&self, br: &mut JBits) -> Result<u8, String> {
        if br.n < 16 {
            br.fill();
        }
        let peek = (br.buf >> 48) as u32;
        let e = self.fast[(peek >> 7) as usize];
        if e != 0 {
            br.get((e >> 8) as u32);
            return Ok(e as u8);
        }
        for l in 10..=16usize {
            let code = (peek >> (16 - l)) as i32;
            if code <= self.maxcode[l] {
                br.get(l as u32);
                let i = self.valptr[l] + code - self.mincode[l];
                return self.vals.get(i as usize).copied().ok_or_else(|| "bad Huffman code".to_string());
            }
        }
        err("bad JPEG Huffman code")
    }
}

fn extend(v: u32, s: u32) -> i32 {
    if s == 0 {
        0
    } else if v < 1 << (s - 1) {
        v as i32 - (1 << s) + 1
    } else {
        v as i32
    }
}

struct JComp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    plane: Vec<u8>,
    pw: usize,
    pred: i32,
}

struct Frame {
    w: usize,
    h: usize,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
    comps: Vec<JComp>,
}

/// Decode a baseline (SOF0/SOF1, 8-bit, Huffman) JPEG to RGBA8. Progressive, lossless,
/// arithmetic-coded and CMYK files return `Err`.
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbaImage, String> {
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return err("not a JPEG (missing SOI)");
    }
    let mut pos = 2;
    let mut qt = [[0u16; 64]; 4];
    let mut qset = [false; 4];
    let mut dc: [Option<JHuff>; 4] = [None, None, None, None];
    let mut ac: [Option<JHuff>; 4] = [None, None, None, None];
    let mut frame: Option<Frame> = None;
    let mut restart = 0usize;
    let mut adobe: Option<u8> = None;
    let mut scans = 0;
    loop {
        if bytes.get(pos) != Some(&0xFF) {
            return err("JPEG truncated or missing marker (no EOI)");
        }
        while bytes.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let marker = *bytes.get(pos).ok_or("JPEG truncated (no EOI)")?;
        pos += 1;
        match marker {
            0xD9 => break,
            0xD0..=0xD8 | 0x01 => continue,
            _ => {}
        }
        let len = bytes.get(pos..pos + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize).ok_or("JPEG truncated")?;
        let seg = bytes.get(pos + 2..pos + len).filter(|_| len >= 2).ok_or("JPEG segment truncated")?;
        pos += len;
        match marker {
            0xDB => {
                let mut s = seg;
                while let Some((&pt, rest)) = s.split_first() {
                    let (pq, tq) = ((pt >> 4) as usize, (pt & 15) as usize);
                    let n = if pq == 0 { 64 } else { 128 };
                    if pq > 1 || tq > 3 || rest.len() < n {
                        return err("bad DQT");
                    }
                    for i in 0..64 {
                        qt[tq][ZIGZAG[i]] =
                            if pq == 0 { rest[i] as u16 } else { u16::from_be_bytes([rest[2 * i], rest[2 * i + 1]]) };
                    }
                    qset[tq] = true;
                    s = &rest[n..];
                }
            }
            0xC4 => {
                let mut s = seg;
                while let Some((&tc, rest)) = s.split_first() {
                    let counts = rest.get(..16).ok_or("bad DHT")?;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    let vals = rest.get(16..16 + total).ok_or("bad DHT")?;
                    let (class, th) = (tc >> 4, (tc & 15) as usize);
                    if class > 1 || th > 3 || total > 256 {
                        return err("bad DHT");
                    }
                    let t = JHuff::new(counts, vals)?;
                    if class == 0 {
                        dc[th] = Some(t);
                    } else {
                        ac[th] = Some(t);
                    }
                    s = &rest[16 + total..];
                }
            }
            0xC0 | 0xC1 => {
                if frame.is_some() {
                    return err("multiple SOF markers");
                }
                frame = Some(parse_sof(seg, bytes.len())?);
            }
            0xC2 | 0xC6 | 0xCA | 0xCE => return err("progressive JPEG is not supported"),
            0xC3 | 0xC7 | 0xCB | 0xCF => return err("lossless JPEG is not supported"),
            0xC5 | 0xC9 | 0xCC | 0xCD => return err("arithmetic-coded / hierarchical JPEG is not supported"),
            0xDD => {
                restart = seg.get(..2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize).ok_or("bad DRI")?;
            }
            0xEE => {
                if seg.starts_with(b"Adobe") && seg.len() >= 12 {
                    adobe = Some(seg[11]);
                }
            }
            0xDA => {
                let f = frame.as_mut().ok_or("SOS before SOF")?;
                pos = decode_scan(bytes, pos, seg, f, &qt, &qset, &dc, &ac, restart)?;
                scans += 1;
            }
            _ => {}
        }
    }
    let f = frame.ok_or("JPEG has no frame")?;
    if scans == 0 {
        return err("JPEG has no scan data");
    }
    let planes: Vec<Vec<u8>> = f.comps.iter().map(|c| upsample(c, &f)).collect();
    let n = f.w * f.h;
    let mut out = vec![255u8; n * 4];
    if let [g] = planes.as_slice() {
        for (o, &y) in out.chunks_exact_mut(4).zip(g) {
            o[..3].fill(y);
        }
    } else if let [p0, p1, p2] = planes.as_slice() {
        let ids: Vec<u8> = f.comps.iter().map(|c| c.id).collect();
        let rgb = match adobe {
            Some(t) => t == 0,
            None => ids == b"RGB",
        };
        for (i, o) in out.chunks_exact_mut(4).enumerate() {
            if rgb {
                o[..3].copy_from_slice(&[p0[i], p1[i], p2[i]]);
            } else {
                o[..3].copy_from_slice(&ycc_to_rgb(p0[i], p1[i], p2[i]));
            }
        }
    }
    Ok(RgbaImage { width: f.w as u32, height: f.h as u32, data: out })
}

fn parse_sof(seg: &[u8], file_len: usize) -> Result<Frame, String> {
    if seg.len() < 6 || seg[0] != 8 {
        return err("only 8-bit baseline JPEG is supported");
    }
    let h = u16::from_be_bytes([seg[1], seg[2]]) as usize;
    let w = u16::from_be_bytes([seg[3], seg[4]]) as usize;
    if w == 0 || h == 0 || w > MAX_DIM as usize || h > MAX_DIM as usize {
        return Err(format!("unsupported JPEG size {w}x{h} (1..={MAX_DIM})"));
    }
    let nc = seg[5] as usize;
    if nc != 1 && nc != 3 {
        return Err(format!("unsupported JPEG component count {nc} (only grayscale and YCbCr/RGB)"));
    }
    let cs = seg.get(6..6 + 3 * nc).ok_or("bad SOF")?;
    let mut comps = Vec::with_capacity(nc);
    for c in cs.chunks_exact(3) {
        let (hs, vs, tq) = ((c[1] >> 4) as usize, (c[1] & 15) as usize, c[2] as usize);
        if !(1..=2).contains(&hs) || !(1..=2).contains(&vs) || tq > 3 {
            return err("unsupported JPEG sampling factors (max 2x2)");
        }
        comps.push(JComp { id: c[0], h: hs, v: vs, tq, plane: Vec::new(), pw: 0, pred: 0 });
    }
    if nc == 1 {
        comps[0].h = 1;
        comps[0].v = 1;
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let mcux = w.div_ceil(8 * hmax);
    let mcuy = h.div_ceil(8 * vmax);
    let blocks: usize = comps.iter().map(|c| mcux * mcuy * c.h * c.v).sum();
    // Every coded block costs at least 2 bits, so a valid file cannot hold more than 4 per byte.
    if blocks > file_len.saturating_mul(4) + 64 {
        return err("JPEG dimensions too large for its data size");
    }
    for c in &mut comps {
        c.pw = mcux * c.h * 8;
        c.plane = vec![128u8; c.pw * mcuy * c.v * 8];
    }
    Ok(Frame { w, h, hmax, vmax, mcux, mcuy, comps })
}

#[expect(clippy::too_many_arguments, reason = "decoder state passed explicitly to keep the scan loop flat")]
fn decode_scan(
    bytes: &[u8],
    start: usize,
    seg: &[u8],
    f: &mut Frame,
    qt: &[[u16; 64]; 4],
    qset: &[bool; 4],
    dc: &[Option<JHuff>; 4],
    ac: &[Option<JHuff>; 4],
    restart: usize,
) -> Result<usize, String> {
    let ns = *seg.first().ok_or("bad SOS")? as usize;
    let cs = seg.get(1..1 + 2 * ns).ok_or("bad SOS")?;
    if ns == 0 || ns > f.comps.len() {
        return err("bad SOS component count");
    }
    let mut sc: Vec<(usize, &JHuff, &JHuff)> = Vec::with_capacity(ns);
    for c in cs.chunks_exact(2) {
        let ci = f.comps.iter().position(|k| k.id == c[0]).ok_or("SOS references unknown component")?;
        let d = dc.get((c[1] >> 4) as usize).and_then(|t| t.as_ref()).ok_or("missing DC Huffman table")?;
        let a = ac.get((c[1] & 15) as usize).and_then(|t| t.as_ref()).ok_or("missing AC Huffman table")?;
        if !qset[f.comps[ci].tq] {
            return err("missing quantization table");
        }
        sc.push((ci, d, a));
    }
    let mut br = JBits { d: bytes, pos: start, buf: 0, n: 0, marker: false };
    for c in &mut f.comps {
        c.pred = 0;
    }
    let (mx, my) = if ns == 1 {
        let c = &f.comps[sc[0].0];
        ((f.w * c.h).div_ceil(f.hmax).div_ceil(8), (f.h * c.v).div_ceil(f.vmax).div_ceil(8))
    } else {
        (f.mcux, f.mcuy)
    };
    let mut coef = [0i64; 64];
    for m in 0..mx * my {
        if restart > 0 && m > 0 && m % restart == 0 {
            br.restart();
            for c in &mut f.comps {
                c.pred = 0;
            }
        }
        let (mcx, mcy) = (m % mx, m / mx);
        for &(ci, dct, act) in &sc {
            let comp = &mut f.comps[ci];
            let (bh, bv) = if ns == 1 { (1, 1) } else { (comp.h, comp.v) };
            for by in 0..bv {
                for bx in 0..bh {
                    decode_block(&mut br, dct, act, &qt[comp.tq], &mut comp.pred, &mut coef)?;
                    let (x, y) = ((mcx * bh + bx) * 8, (mcy * bv + by) * 8);
                    let pw = comp.pw;
                    if let Some(dst) = comp.plane.get_mut(y * pw + x..) {
                        idct_islow(&coef, dst, pw);
                    }
                }
            }
        }
    }
    // Resume marker parsing at the next real marker.
    let mut p = br.pos;
    while p + 1 < bytes.len() {
        if bytes[p] == 0xFF && !matches!(bytes[p + 1], 0x00 | 0xD0..=0xD7 | 0xFF) {
            return Ok(p);
        }
        p += 1;
    }
    Ok(bytes.len())
}

fn decode_block(
    br: &mut JBits,
    dc: &JHuff,
    ac: &JHuff,
    q: &[u16; 64],
    pred: &mut i32,
    coef: &mut [i64; 64],
) -> Result<(), String> {
    coef.fill(0);
    let t = dc.decode(br)? as u32;
    if t > 15 {
        return err("bad DC coefficient size");
    }
    *pred = pred.wrapping_add(extend(br.get(t), t));
    coef[0] = *pred as i64 * q[0] as i64;
    let mut k = 1;
    while k < 64 {
        let rs = ac.decode(br)? as u32;
        let (r, s) = ((rs >> 4) as usize, rs & 15);
        if s == 0 {
            if r != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += r;
        if k > 63 {
            return err("AC coefficient index out of range");
        }
        let z = ZIGZAG[k];
        coef[z] = extend(br.get(s), s) as i64 * q[z] as i64;
        k += 1;
    }
    Ok(())
}

/// libjpeg `jpeg_idct_islow` (accurate integer IDCT), bit-exact rounding; writes an 8x8 block.
fn idct_islow(coef: &[i64; 64], out: &mut [u8], stride: usize) {
    const CB: u32 = 13;
    const P1: u32 = 2;
    let mut ws = [0i64; 64];
    let ds = |x: i64, n: u32| (x + (1 << (n - 1))) >> n;
    fn butterfly(s: [i64; 8]) -> ([i64; 4], [i64; 4]) {
        let z1 = (s[2] + s[6]) * 4433;
        let tmp2 = z1 - s[6] * 15137;
        let tmp3 = z1 + s[2] * 6270;
        let tmp0 = (s[0] + s[4]) << 13;
        let tmp1 = (s[0] - s[4]) << 13;
        let even = [tmp0 + tmp3, tmp1 + tmp2, tmp1 - tmp2, tmp0 - tmp3];
        let (t0, t1, t2, t3) = (s[7], s[5], s[3], s[1]);
        let (z1, z2, z3, z4) = (t0 + t3, t1 + t2, t0 + t2, t1 + t3);
        let z5 = (z3 + z4) * 9633;
        let (z1, z2) = (z1 * -7373, z2 * -20995);
        let (z3, z4) = (z3 * -16069 + z5, z4 * -3196 + z5);
        let odd = [t0 * 2446 + z1 + z3, t1 * 16819 + z2 + z4, t2 * 25172 + z2 + z3, t3 * 12299 + z1 + z4];
        (even, odd)
    }
    for c in 0..8 {
        let s: [i64; 8] = std::array::from_fn(|r| coef[r * 8 + c]);
        if s[1..].iter().all(|&v| v == 0) {
            for r in 0..8 {
                ws[r * 8 + c] = s[0] << P1;
            }
            continue;
        }
        let (e, o) = butterfly(s);
        let n = CB - P1;
        let col = [e[0] + o[3], e[1] + o[2], e[2] + o[1], e[3] + o[0], e[3] - o[0], e[2] - o[1], e[1] - o[2], e[0] - o[3]];
        for (r, v) in col.iter().enumerate() {
            ws[r * 8 + c] = ds(*v, n);
        }
    }
    for r in 0..8 {
        let s: [i64; 8] = std::array::from_fn(|c| ws[r * 8 + c]);
        let row: [i64; 8] = if s[1..].iter().all(|&v| v == 0) {
            [ds(s[0], P1 + 3); 8]
        } else {
            let (e, o) = butterfly(s);
            let n = CB + P1 + 3;
            [e[0] + o[3], e[1] + o[2], e[2] + o[1], e[3] + o[0], e[3] - o[0], e[2] - o[1], e[1] - o[2], e[0] - o[3]]
                .map(|v| ds(v, n))
        };
        if let Some(dst) = out.get_mut(r * stride..r * stride + 8) {
            for (d, v) in dst.iter_mut().zip(row) {
                *d = (v + 128).clamp(0, 255) as u8;
            }
        }
    }
}

/// libjpeg fixed-point YCbCr -> RGB (SCALEBITS = 16).
fn ycc_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
    const HALF: i32 = 1 << 15;
    let r = y + ((91881 * cr + HALF) >> 16);
    let g = y + ((-22554 * cb + HALF - 46802 * cr) >> 16);
    let b = y + ((116130 * cb + HALF) >> 16);
    [r, g, b].map(|v| v.clamp(0, 255) as u8)
}

/// Upsample a component plane to full image size with libjpeg's "fancy" (triangle) filters.
fn upsample(c: &JComp, f: &Frame) -> Vec<u8> {
    let (w, h) = (f.w, f.h);
    let (rh, rv) = (f.hmax / c.h, f.vmax / c.v);
    let cw = (w * c.h).div_ceil(f.hmax);
    let ch = (h * c.v).div_ceil(f.vmax);
    let px = |x: usize, y: usize| -> i32 { c.plane.get(y * c.pw + x).copied().unwrap_or(128) as i32 };
    let mut out = vec![0u8; w * h];
    let mut row = vec![0i32; 2 * cw];
    for y in 0..h {
        let iy = y / rv;
        // Neighbour row for vertical triangle filter (edge rows replicate).
        let ny = if y % 2 == 0 { iy.saturating_sub(1) } else { (iy + 1).min(ch - 1) };
        match (rh, rv) {
            (1, 1) => {
                for (x, r) in row.iter_mut().take(cw).enumerate() {
                    *r = px(x, y);
                }
            }
            (1, _) => {
                let bias = if y % 2 == 0 { 1 } else { 2 };
                for (x, r) in row.iter_mut().take(cw).enumerate() {
                    *r = (3 * px(x, iy) + px(x, ny) + bias) >> 2;
                }
            }
            (_, 1) if cw > 2 => {
                let v: Vec<i32> = (0..cw).map(|x| px(x, y)).collect();
                row[0] = v[0];
                row[1] = (v[0] * 3 + v[1] + 2) >> 2;
                for i in 1..cw - 1 {
                    row[2 * i] = (v[i] * 3 + v[i - 1] + 1) >> 2;
                    row[2 * i + 1] = (v[i] * 3 + v[i + 1] + 2) >> 2;
                }
                row[2 * cw - 2] = (v[cw - 1] * 3 + v[cw - 2] + 1) >> 2;
                row[2 * cw - 1] = v[cw - 1];
            }
            (_, _) if cw > 2 => {
                let s: Vec<i32> = (0..cw).map(|x| 3 * px(x, iy) + px(x, ny)).collect();
                row[0] = (s[0] * 4 + 8) >> 4;
                row[1] = (s[0] * 3 + s[1] + 7) >> 4;
                for i in 1..cw - 1 {
                    row[2 * i] = (s[i] * 3 + s[i - 1] + 8) >> 4;
                    row[2 * i + 1] = (s[i] * 3 + s[i + 1] + 7) >> 4;
                }
                row[2 * cw - 2] = (s[cw - 1] * 3 + s[cw - 2] + 8) >> 4;
                row[2 * cw - 1] = (s[cw - 1] * 4 + 7) >> 4;
            }
            _ => {
                // Box filter (libjpeg uses it when the downsampled width is <= 2).
                for (x, r) in row.iter_mut().enumerate() {
                    *r = px(x / 2, iy);
                }
            }
        }
        for (o, &v) in out[y * w..(y + 1) * w].iter_mut().zip(&row) {
            *o = v.clamp(0, 255) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_modes() {
        let r: Vec<usize> = (-3..6).map(|i| wrap_index(i, 3, WrapMode::Repeat)).collect();
        assert_eq!(r, [0, 1, 2, 0, 1, 2, 0, 1, 2]);
        let c: Vec<usize> = (-3..6).map(|i| wrap_index(i, 3, WrapMode::Clamp)).collect();
        assert_eq!(c, [0, 0, 0, 0, 1, 2, 2, 2, 2]);
        let m: Vec<usize> = (-3..9).map(|i| wrap_index(i, 3, WrapMode::Mirror)).collect();
        assert_eq!(m, [2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2]);
    }

    #[test]
    fn inflate_fixed_and_stored() {
        // "abc" stored, then zlib fixed block from the repo encoder via a 1x1 PNG.
        let stored = [0x78, 0x01, 0x01, 3, 0, 0xFC, 0xFF, b'a', b'b', b'c', 0x02, 0x4D, 0x01, 0x27];
        assert_eq!(zlib_decompress(&stored, 3).as_deref(), Ok(&b"abc"[..]));
        assert!(zlib_decompress(&stored, 2).is_err(), "cap enforced");
        let mut bad = stored;
        bad[13] ^= 1;
        assert!(zlib_decompress(&bad, 3).is_err(), "adler checked");
    }

    #[test]
    fn idct_dc_only() {
        let mut coef = [0i64; 64];
        coef[0] = 80; // DC 80 -> +10
        let mut out = [0u8; 64];
        idct_islow(&coef, &mut out, 8);
        assert!(out.iter().all(|&v| v == 138));
    }
}
