//! Image decoder tests: PNG (hand-built streams for every color type / depth, Adam7, palette,
//! tRNS), JPEG (Pillow fixtures + hand-built DC-only streams), malformed input, sampling.

use forma_core::decode::{
    decode, decode_jpeg, decode_png, encode_png_rgba, linear_to_srgb, srgb_to_linear, RgbaImage, WrapMode,
};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/jpeg/");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIX}{name}")).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
}

/// Deterministic LCG.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

// ------------------------------------------------------------------------------------------
// PNG builders
// ------------------------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { 0xEDB8_8320 ^ (crc >> 1) } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// zlib stream made of stored blocks (small block size to exercise multi-block streams).
fn zlib_stored(raw: &[u8], block: usize) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if raw.is_empty() { vec![raw] } else { raw.chunks(block).collect() };
    for (i, c) in chunks.iter().enumerate() {
        z.push(u8::from(i + 1 == chunks.len()));
        let len = c.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(c);
    }
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut td = tag.to_vec();
    td.extend_from_slice(data);
    out.extend_from_slice(&td);
    out.extend_from_slice(&crc32(&td).to_be_bytes());
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = ((p - a as i16).abs(), (p - b as i16).abs(), (p - c as i16).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Forward-filter one scanline with filter `ft`.
fn filter_row(ft: u8, row: &[u8], prev: &[u8], bpp: usize) -> Vec<u8> {
    let mut out = vec![ft];
    for i in 0..row.len() {
        let a = if i >= bpp { row[i - bpp] } else { 0 };
        let b = prev[i];
        let c = if i >= bpp { prev[i - bpp] } else { 0 };
        let pred = match ft {
            0 => 0,
            1 => a,
            2 => b,
            3 => ((a as u16 + b as u16) / 2) as u8,
            _ => paeth(a, b, c),
        };
        out.push(row[i].wrapping_sub(pred));
    }
    out
}

/// Pack samples (one u16 per channel sample) of `w` pixels into a scanline.
fn pack_row(samples: &[u16], depth: u8) -> Vec<u8> {
    match depth {
        16 => samples.iter().flat_map(|s| s.to_be_bytes()).collect(),
        8 => samples.iter().map(|&s| s as u8).collect(),
        d => {
            let mut out = vec![0u8; (samples.len() * d as usize).div_ceil(8)];
            for (i, &s) in samples.iter().enumerate() {
                let bit = i * d as usize;
                out[bit / 8] |= (s as u8) << (8 - d as usize - bit % 8);
            }
            out
        }
    }
}

struct PngSpec<'a> {
    w: usize,
    h: usize,
    depth: u8,
    ct: u8,
    channels: usize,
    interlace: bool,
    samples: &'a [u16], // w*h*channels, row-major
    extra: &'a [(&'a [u8; 4], Vec<u8>)],
}

fn build_png(s: &PngSpec, block: usize) -> Vec<u8> {
    let bits_pp = s.channels * s.depth as usize;
    let bpp = (bits_pp / 8).max(1);
    let passes: Vec<(usize, usize, usize, usize)> = if s.interlace {
        vec![(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    } else {
        vec![(0, 0, 1, 1)]
    };
    let mut raw = Vec::new();
    let mut ft = 0u8;
    for (x0, y0, dx, dy) in passes {
        let pw = s.w.saturating_sub(x0).div_ceil(dx);
        let ph = s.h.saturating_sub(y0).div_ceil(dy);
        if pw == 0 || ph == 0 {
            continue;
        }
        let mut prev = vec![0u8; (pw * bits_pp).div_ceil(8)];
        for py in 0..ph {
            let y = y0 + py * dy;
            let mut row = Vec::new();
            for px in 0..pw {
                let x = x0 + px * dx;
                let i = (y * s.w + x) * s.channels;
                row.extend_from_slice(&s.samples[i..i + s.channels]);
            }
            let packed = pack_row(&row, s.depth);
            raw.extend(filter_row(ft, &packed, &prev, bpp));
            ft = (ft + 1) % 5;
            prev = packed;
        }
    }
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(s.w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(s.h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[s.depth, s.ct, 0, 0, u8::from(s.interlace)]);
    chunk(&mut png, b"IHDR", &ihdr);
    for (tag, data) in s.extra {
        chunk(&mut png, tag, data);
    }
    let z = zlib_stored(&raw, block);
    // Split IDAT in two chunks to exercise concatenation.
    let mid = z.len() / 2;
    chunk(&mut png, b"IDAT", &z[..mid]);
    chunk(&mut png, b"tEXt", b"k\0v");
    chunk(&mut png, b"IDAT", &z[mid..]);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn to8(s: u16, depth: u8) -> u8 {
    match depth {
        16 => (s >> 8) as u8,
        8 => s as u8,
        d => (s as u32 * 255 / ((1u32 << d) - 1)) as u8,
    }
}

fn random_samples(rng: &mut Rng, n: usize, depth: u8) -> Vec<u16> {
    let max = if depth == 16 { 0xFFFF } else { (1u32 << depth) - 1 };
    (0..n).map(|_| (rng.next() % (max + 1)) as u16).collect()
}

#[test]
fn png_encode_decode_round_trip() {
    let mut rng = Rng(7);
    for &(w, h) in &[(1u32, 1u32), (2, 3), (33, 17), (64, 5)] {
        let data: Vec<u8> = (0..w * h * 4).map(|_| (rng.next() % 7 * 40) as u8).collect();
        let png = encode_png_rgba(w, h, &data);
        let img = decode_png(&png).expect("round trip decode");
        assert_eq!(img, RgbaImage { width: w, height: h, data: data.clone() });
        assert_eq!(decode(&png).expect("dispatch"), img);
    }
    assert!(encode_png_rgba(0, 5, &[]).is_empty());
}

#[test]
fn png_all_color_types_and_depths() {
    let mut rng = Rng(42);
    let cases: &[(u8, usize, &[u8])] =
        &[(0, 1, &[1, 2, 4, 8, 16]), (2, 3, &[8, 16]), (4, 2, &[8, 16]), (6, 4, &[8, 16])];
    for &(ct, ch, depths) in cases {
        for &depth in depths {
            for interlace in [false, true] {
                let (w, h) = (13, 11);
                let samples = random_samples(&mut rng, w * h * ch, depth);
                let png = build_png(
                    &PngSpec { w, h, depth, ct, channels: ch, interlace, samples: &samples, extra: &[] },
                    97,
                );
                let img = decode_png(&png).unwrap_or_else(|e| panic!("ct {ct} depth {depth} il {interlace}: {e}"));
                assert_eq!((img.width, img.height), (w as u32, h as u32));
                for p in 0..w * h {
                    let s = &samples[p * ch..p * ch + ch];
                    let px = &img.data[p * 4..p * 4 + 4];
                    let exp = match ct {
                        0 => [to8(s[0], depth), to8(s[0], depth), to8(s[0], depth), 255],
                        2 => [to8(s[0], depth), to8(s[1], depth), to8(s[2], depth), 255],
                        4 => [to8(s[0], depth), to8(s[0], depth), to8(s[0], depth), to8(s[1], depth)],
                        _ => [to8(s[0], depth), to8(s[1], depth), to8(s[2], depth), to8(s[3], depth)],
                    };
                    assert_eq!(px, exp, "ct {ct} depth {depth} il {interlace} pixel {p}");
                }
            }
        }
    }
}

#[test]
fn png_palette_trns_and_color_keys() {
    let mut rng = Rng(3);
    for depth in [1u8, 2, 4, 8] {
        let n = 1usize << depth.min(5);
        let pal: Vec<u8> = (0..n * 3).map(|_| (rng.next() & 0xFF) as u8).collect();
        let trns: Vec<u8> = (0..n / 2).map(|i| (i * 37 % 256) as u8).collect();
        let (w, h) = (9, 7);
        let samples: Vec<u16> = (0..w * h).map(|_| (rng.next() % n as u32) as u16).collect();
        for interlace in [false, true] {
            let extra = [(b"PLTE", pal.clone()), (b"tRNS", trns.clone())];
            let png =
                build_png(&PngSpec { w, h, depth, ct: 3, channels: 1, interlace, samples: &samples, extra: &extra }, 1000);
            let img = decode_png(&png).expect("palette decode");
            for (p, &i) in samples.iter().enumerate() {
                let i = i as usize;
                let a = trns.get(i).copied().unwrap_or(255);
                assert_eq!(&img.data[p * 4..p * 4 + 4], &[pal[3 * i], pal[3 * i + 1], pal[3 * i + 2], a]);
            }
        }
    }
    // Gray 16-bit color key, RGB 8-bit color key.
    let samples: Vec<u16> = vec![0x1234, 0x1235, 0xFFFF, 0x1234];
    let png = build_png(
        &PngSpec {
            w: 2,
            h: 2,
            depth: 16,
            ct: 0,
            channels: 1,
            interlace: false,
            samples: &samples,
            extra: &[(b"tRNS", vec![0x12, 0x34])],
        },
        5,
    );
    let img = decode_png(&png).expect("gray16 key");
    let alphas: Vec<u8> = img.data.chunks(4).map(|p| p[3]).collect();
    assert_eq!(alphas, [0, 255, 255, 0]);
    assert_eq!(img.data[4], 0x12);
    let samples: Vec<u16> = vec![1, 2, 3, 3, 2, 1];
    let png = build_png(
        &PngSpec {
            w: 2,
            h: 1,
            depth: 8,
            ct: 2,
            channels: 3,
            interlace: false,
            samples: &samples,
            extra: &[(b"tRNS", vec![0, 3, 0, 2, 0, 1])],
        },
        5,
    );
    let img = decode_png(&png).expect("rgb key");
    assert_eq!(img.data, [1, 2, 3, 255, 3, 2, 1, 0]);
    // Palette image with an out-of-range index and without PLTE are errors.
    let s = [5u16];
    let p = build_png(
        &PngSpec { w: 1, h: 1, depth: 8, ct: 3, channels: 1, interlace: false, samples: &s, extra: &[(b"PLTE", vec![0; 6])] },
        5,
    );
    assert!(decode_png(&p).is_err());
    let p = build_png(&PngSpec { w: 1, h: 1, depth: 8, ct: 3, channels: 1, interlace: false, samples: &s, extra: &[] }, 5);
    assert!(decode_png(&p).is_err());
}

#[test]
fn png_adam7_matches_non_interlaced() {
    let mut rng = Rng(99);
    for &(w, h) in &[(1usize, 1usize), (3, 2), (8, 8), (17, 9)] {
        let samples = random_samples(&mut rng, w * h * 4, 8);
        let mk = |il| {
            build_png(
                &PngSpec { w, h, depth: 8, ct: 6, channels: 4, interlace: il, samples: &samples, extra: &[] },
                64,
            )
        };
        let a = decode_png(&mk(false)).expect("plain");
        let b = decode_png(&mk(true)).expect("adam7");
        assert_eq!(a, b, "{w}x{h}");
        assert_eq!(a.data, samples.iter().map(|&s| s as u8).collect::<Vec<_>>());
    }
}

#[test]
fn png_dynamic_huffman_fixture() {
    let img = decode_png(&fixture("dyn_rgba_33x17.png")).expect("dynamic huffman png");
    assert_eq!((img.width, img.height), (33, 17));
    assert_eq!(img.data, fixture("dyn_rgba_33x17.rgba"));
}

#[test]
fn png_rejects_bad_headers() {
    let s = [0u16];
    let ok = build_png(&PngSpec { w: 1, h: 1, depth: 8, ct: 0, channels: 1, interlace: false, samples: &s, extra: &[] }, 5);
    assert!(decode_png(&ok).is_ok());
    let mut bad_crc = ok;
    bad_crc[29] ^= 1;
    assert!(decode_png(&bad_crc).is_err());
    // Oversized dimensions (valid CRC) are rejected before any allocation.
    for (w, h) in [(0u32, 1u32), (16385, 1), (1, 70000)] {
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = w.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"IDAT", &zlib_stored(&[0], 10));
        chunk(&mut png, b"IEND", &[]);
        assert!(decode_png(&png).is_err());
    }
    // Decompression bomb guard: 16384x16384 RGBA claims 1 GiB from a tiny IDAT.
    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = 16384u32.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&16384u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &zlib_stored(&[0; 100], 10));
    chunk(&mut png, b"IEND", &[]);
    assert!(decode_png(&png).is_err());
}

// ------------------------------------------------------------------------------------------
// JPEG
// ------------------------------------------------------------------------------------------

fn compare(name: &str) {
    let img = decode_jpeg(&fixture(&format!("{name}.jpg"))).unwrap_or_else(|e| panic!("{name}: {e}"));
    let rgb = fixture(&format!("{name}.rgb"));
    assert_eq!(img.data.len() / 4, rgb.len() / 3, "{name} size");
    let (mut max, mut sum) = (0i32, 0i64);
    for (p, q) in img.data.chunks(4).zip(rgb.chunks(3)) {
        assert_eq!(p[3], 255);
        for c in 0..3 {
            let d = (p[c] as i32 - q[c] as i32).abs();
            max = max.max(d);
            sum += d as i64;
        }
    }
    let mean = sum as f64 / rgb.len() as f64;
    assert!(max <= 3 && mean <= 1.0, "{name}: max {max} mean {mean:.3}");
}

#[test]
fn jpeg_matches_pillow() {
    for (name, w, h) in [
        ("gray_16x16", 16, 16),
        ("gray_33x17", 33, 17),
        ("444_33x17", 33, 17),
        ("422_33x17", 33, 17),
        ("420_16x16", 16, 16),
        ("420_33x17", 33, 17),
        ("420_restart_33x17", 33, 17),
        ("rgb_adobe_16x16", 16, 16),
    ] {
        let img = decode(&fixture(&format!("{name}.jpg"))).expect("dispatch");
        assert_eq!((img.width, img.height), (w, h));
        compare(name);
    }
}

#[test]
fn jpeg_progressive_is_clear_error() {
    let e = decode_jpeg(&fixture("progressive_16x16.jpg")).expect_err("progressive");
    assert!(e.contains("progressive"), "{e}");
}

/// Minimal DC-only baseline JPEG writer: every 8x8 block is flat, q = 8 so value = 128 + dc.
struct JpegWriter {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl JpegWriter {
    fn bits(&mut self, v: u32, k: u32) {
        for i in (0..k).rev() {
            self.acc = (self.acc << 1) | ((v >> i) & 1);
            self.n += 1;
            if self.n == 8 {
                let b = self.acc as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0);
                }
                self.acc = 0;
                self.n = 0;
            }
        }
    }
    fn flush(&mut self) {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.bits((1 << pad) - 1, pad);
        }
    }
    /// DC table: categories 0..=11, all 4-bit codes; AC table: EOB only, 1-bit code '0'.
    fn block(&mut self, diff: i32) {
        let cat = 32 - diff.unsigned_abs().leading_zeros();
        self.bits(cat, 4);
        let v = if diff < 0 { diff - 1 } else { diff } as u32 & ((1 << cat) - 1);
        self.bits(v, cat);
        self.bits(0, 1);
    }
}

/// comps: (id, h, v); dc(ci, block_x, block_y) gives each block's DC (value - 128).
fn build_jpeg(w: u16, h: u16, comps: &[(u8, u8, u8)], restart: u16, dc: &dyn Fn(usize, usize, usize) -> i32) -> Vec<u8> {
    let mut o = vec![0xFF, 0xD8];
    o.extend_from_slice(&[0xFF, 0xDB, 0, 67, 0]);
    o.extend_from_slice(&[8u8; 64]);
    let mut counts = [0u8; 16];
    counts[3] = 12;
    let mut dht = vec![0x00];
    dht.extend_from_slice(&counts);
    dht.extend(0u8..12);
    counts = [0u8; 16];
    counts[0] = 1;
    dht.push(0x10);
    dht.extend_from_slice(&counts);
    dht.push(0x00);
    o.extend_from_slice(&[0xFF, 0xC4]);
    o.extend_from_slice(&(dht.len() as u16 + 2).to_be_bytes());
    o.extend_from_slice(&dht);
    if restart > 0 {
        o.extend_from_slice(&[0xFF, 0xDD, 0, 4]);
        o.extend_from_slice(&restart.to_be_bytes());
    }
    o.extend_from_slice(&[0xFF, 0xC0]);
    o.extend_from_slice(&(8 + 3 * comps.len() as u16).to_be_bytes());
    o.push(8);
    o.extend_from_slice(&h.to_be_bytes());
    o.extend_from_slice(&w.to_be_bytes());
    o.push(comps.len() as u8);
    for &(id, ch, cv) in comps {
        o.extend_from_slice(&[id, ch << 4 | cv, 0]);
    }
    o.extend_from_slice(&[0xFF, 0xDA]);
    o.extend_from_slice(&(6 + 2 * comps.len() as u16).to_be_bytes());
    o.push(comps.len() as u8);
    for &(id, _, _) in comps {
        o.extend_from_slice(&[id, 0x00]);
    }
    o.extend_from_slice(&[0, 63, 0]);
    let hmax = comps.iter().map(|c| c.1 as usize).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.2 as usize).max().unwrap_or(1);
    let (mx, my) = ((w as usize).div_ceil(8 * hmax), (h as usize).div_ceil(8 * vmax));
    let mut jw = JpegWriter { out: Vec::new(), acc: 0, n: 0 };
    let mut pred = vec![0i32; comps.len()];
    let mut rst = 0u8;
    for m in 0..mx * my {
        if restart > 0 && m > 0 && m % restart as usize == 0 {
            jw.flush();
            jw.out.extend_from_slice(&[0xFF, 0xD0 + rst]);
            rst = (rst + 1) % 8;
            pred.fill(0);
        }
        for (ci, &(_, ch, cv)) in comps.iter().enumerate() {
            let (ch, cv) = if comps.len() == 1 { (1, 1) } else { (ch as usize, cv as usize) };
            for by in 0..cv {
                for bx in 0..ch {
                    let v = dc(ci, (m % mx) * ch + bx, (m / mx) * cv + by);
                    jw.block(v - pred[ci]);
                    pred[ci] = v;
                }
            }
        }
    }
    jw.flush();
    o.extend_from_slice(&jw.out);
    o.extend_from_slice(&[0xFF, 0xD9]);
    o
}

#[test]
fn jpeg_hand_built_exact() {
    // Grayscale 24x16 with a restart every 2 blocks: each block value is exact.
    let f = |_: usize, bx: usize, by: usize| (bx as i32 * 30 - 40) + by as i32 * 7;
    let jpg = build_jpeg(24, 16, &[(1, 1, 1)], 2, &f);
    let img = decode_jpeg(&jpg).expect("hand-built gray");
    for y in 0..16 {
        for x in 0..24 {
            let v = (128 + f(0, x / 8, y / 8)) as u8;
            assert_eq!(&img.data[(y * 24 + x) * 4..][..4], &[v, v, v, 255], "({x},{y})");
        }
    }
    // 4:4:0 (Y 1x2, chroma 1x1) and 4:2:0, with flat chroma: output = Y through the YCbCr matrix.
    for (yh, yv) in [(1u8, 2u8), (2, 2), (2, 1)] {
        let f = |ci: usize, bx: usize, by: usize| match ci {
            0 => (bx * 13 + by * 29) as i32 % 90 - 45,
            1 => 20,
            _ => -30,
        };
        let jpg = build_jpeg(20, 20, &[(1, yh, yv), (2, 1, 1), (3, 1, 1)], 0, &f);
        let img = decode_jpeg(&jpg).unwrap_or_else(|e| panic!("{yh}x{yv}: {e}"));
        for y in 0..20 {
            for x in 0..20 {
                let yy = 128.0 + f(0, x / 8, y / 8) as f64;
                let (cb, cr) = (20.0, -30.0);
                let exp = [yy + 1.402 * cr, yy - 0.344136 * cb - 0.714136 * cr, yy + 1.772 * cb];
                let px = &img.data[(y * 20 + x) * 4..][..4];
                for c in 0..3 {
                    assert!((px[c] as f64 - exp[c].clamp(0.0, 255.0)).abs() <= 1.0, "{yh}x{yv} ({x},{y}) {px:?} {exp:?}");
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// Malformed input
// ------------------------------------------------------------------------------------------

fn all_fixtures() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = [
        "gray_16x16.jpg",
        "444_33x17.jpg",
        "422_33x17.jpg",
        "420_33x17.jpg",
        "420_restart_33x17.jpg",
        "rgb_adobe_16x16.jpg",
        "progressive_16x16.jpg",
        "dyn_rgba_33x17.png",
    ]
    .iter()
    .map(|n| fixture(n))
    .collect();
    v.push(encode_png_rgba(5, 4, &[7; 80]));
    let s: Vec<u16> = (0..30).collect();
    v.push(build_png(&PngSpec { w: 5, h: 3, depth: 16, ct: 4, channels: 2, interlace: true, samples: &s, extra: &[] }, 9));
    v
}

#[test]
fn truncation_never_panics() {
    for f in all_fixtures() {
        for n in 0..f.len() {
            let _ = decode(&f[..n]);
        }
    }
}

#[test]
fn random_byte_flips_never_panic() {
    let mut rng = Rng(2026);
    let fixtures = all_fixtures();
    for i in 0..4000 {
        let mut f = fixtures[i % fixtures.len()].clone();
        for _ in 0..1 + rng.next() % 4 {
            let at = rng.next() as usize % f.len();
            f[at] = rng.next() as u8;
        }
        if let Ok(img) = decode(&f) {
            assert_eq!(img.data.len(), img.width as usize * img.height as usize * 4);
        }
    }
    // Garbage and empty inputs.
    for n in [0usize, 1, 2, 8, 100] {
        let junk: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        assert!(decode(&junk).is_err());
    }
    assert!(decode_jpeg(&[0xFF, 0xD8]).is_err());
    assert!(decode_png(&[137, 80, 78, 71, 13, 10, 26, 10]).is_err());
}

// ------------------------------------------------------------------------------------------
// Sampling
// ------------------------------------------------------------------------------------------

/// 2x2 image: texel (x, y) has red = 100*x, green = 100*y.
fn quad() -> RgbaImage {
    let mut data = Vec::new();
    for y in 0..2u8 {
        for x in 0..2u8 {
            data.extend_from_slice(&[100 * x, 100 * y, 0, 255]);
        }
    }
    RgbaImage { width: 2, height: 2, data }
}

fn close(a: [f32; 4], r: f32, g: f32) {
    assert!((a[0] - r / 255.0).abs() < 1e-5 && (a[1] - g / 255.0).abs() < 1e-5 && a[3] == 1.0, "{a:?} vs {r},{g}");
}

#[test]
fn sampling_nearest_and_bilinear() {
    use WrapMode::{Clamp, Mirror, Repeat};
    let img = quad();
    for m in [Repeat, Clamp, Mirror] {
        // Texel centers (v down: v = 0.25 is the top row).
        close(img.sample_nearest(0.25, 0.25, m, m), 0.0, 0.0);
        close(img.sample_nearest(0.75, 0.25, m, m), 100.0, 0.0);
        close(img.sample_nearest(0.25, 0.75, m, m), 0.0, 100.0);
        close(img.sample_bilinear(0.75, 0.75, m, m), 100.0, 100.0);
        close(img.sample_bilinear(0.5, 0.5, m, m), 50.0, 50.0);
        close(img.sample_nearest(0.0, 0.0, m, m), 0.0, 0.0);
    }
    // u = 1.0 is the right edge: repeat wraps to texel 0, clamp and mirror stay on texel 1.
    close(img.sample_nearest(1.0, 0.25, Repeat, Repeat), 0.0, 0.0);
    close(img.sample_nearest(1.0, 0.25, Clamp, Clamp), 100.0, 0.0);
    close(img.sample_nearest(1.0, 0.25, Mirror, Mirror), 100.0, 0.0);
    close(img.sample_nearest(1.25, 0.25, Mirror, Mirror), 100.0, 0.0);
    close(img.sample_nearest(1.75, 0.25, Mirror, Mirror), 0.0, 0.0);
    close(img.sample_nearest(-0.25, 0.25, Repeat, Repeat), 100.0, 0.0);
    close(img.sample_nearest(-0.25, 0.25, Mirror, Mirror), 0.0, 0.0);
    close(img.sample_nearest(-5.0, 9.0, Clamp, Clamp), 0.0, 100.0);
    // Bilinear at the left edge (u = 0): repeat blends with the far texel, clamp/mirror do not.
    close(img.sample_bilinear(0.0, 0.25, Repeat, Repeat), 50.0, 0.0);
    close(img.sample_bilinear(0.0, 0.25, Clamp, Clamp), 0.0, 0.0);
    close(img.sample_bilinear(0.0, 0.25, Mirror, Mirror), 0.0, 0.0);
    close(img.sample_bilinear(1.0, 1.0, Clamp, Clamp), 100.0, 100.0);
    close(img.sample_bilinear(1.0, 1.0, Repeat, Repeat), 50.0, 50.0);
    close(img.sample_bilinear(0.375, 0.25, Clamp, Clamp), 25.0, 0.0);
    // Non-finite and empty inputs do not panic.
    let _ = img.sample_bilinear(f32::NAN, f32::INFINITY, Repeat, Mirror);
    assert_eq!(RgbaImage::default().sample_nearest(0.5, 0.5, Repeat, Repeat), [0.0; 4]);
}

#[test]
fn srgb_curves() {
    assert!((srgb_to_linear(0.5) - 0.214_041).abs() < 1e-5);
    assert!((linear_to_srgb(0.18) - 0.461_356).abs() < 1e-4);
    assert_eq!(srgb_to_linear(0.0), 0.0);
    assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
    for i in 0..=1000 {
        let c = i as f32 / 1000.0;
        assert!((linear_to_srgb(srgb_to_linear(c)) - c).abs() < 1e-5, "{c}");
    }
    for i in 0..=255u32 {
        let c = i as f32 / 255.0;
        assert_eq!((linear_to_srgb(srgb_to_linear(c)) * 255.0).round() as u32, i);
    }
}
