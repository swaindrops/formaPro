//! Deterministic mutation fuzzing: malformed images and textured GLBs must return `Err` or a
//! well-formed result, never panic, and never allocate far beyond the input size.
use forma_core::decode::{decode, encode_png_rgba, WrapMode};
use forma_core::export::write_glb_bytes;
use forma_core::image::probe;
use forma_core::import::read_glb_bytes;
use forma_core::primitives::make_box;
use forma_core::{ImageRef, Material, TexTransform, TextureRef};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn mutate(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut b = src.to_vec();
    match rng.below(5) {
        0 => b.truncate(rng.below(b.len())),
        1 => {
            let (at, n) = (rng.below(b.len()), 1 + rng.below(8));
            for k in 0..n {
                if let Some(x) = b.get_mut(at + k) {
                    *x = rng.next() as u8;
                }
            }
        }
        2 => {
            let at = rng.below(b.len());
            b[at] ^= 1 << rng.below(8);
        }
        3 => {
            let at = rng.below(b.len());
            b[at] = [0u8, 0xFF, 0x7F, 0x80][rng.below(4)];
        }
        _ => {
            let (at, n) = (rng.below(b.len()), rng.below(64));
            let chunk: Vec<u8> = b[at..(at + n).min(b.len())].to_vec();
            let to = rng.below(b.len());
            b.splice(to..to, chunk);
        }
    }
    b
}

fn iterations() -> usize {
    std::env::var("FORMA_FUZZ_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(1500)
}

#[test]
fn mutated_images_never_panic() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jpeg");
    let mut seeds: Vec<Vec<u8>> = Vec::new();
    for name in ["420_33x17.jpg", "422_33x17.jpg", "444_33x17.jpg", "420_restart_33x17.jpg", "gray_33x17.jpg", "rgb_adobe_16x16.jpg", "progressive_16x16.jpg", "dyn_rgba_33x17.png"] {
        seeds.push(std::fs::read(dir.join(name)).expect("fixture"));
    }
    let px: Vec<u8> = (0..9 * 7 * 4).map(|i| (i * 37 % 251) as u8).collect();
    seeds.push(encode_png_rgba(9, 7, &px));
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for i in 0..iterations() {
        let seed = &seeds[i % seeds.len()];
        let mut bytes = mutate(&mut rng, seed);
        if rng.below(3) == 0 {
            bytes = mutate(&mut rng, &bytes);
        }
        let _ = probe(&bytes);
        if let Ok(img) = decode(&bytes) {
            assert!(img.width > 0 && img.height > 0);
            assert_eq!(img.data.len(), img.width as usize * img.height as usize * 4);
            // Bomb guard: decoded size stays within a sane factor of the input.
            assert!(img.data.len() <= bytes.len() * 4 * 1100 + 4096 * 1100, "{} bytes -> {} px bytes", bytes.len(), img.data.len());
            for (u, v) in [(0.0f32, 0.0f32), (-3.7, 9.2), (f32::NAN, 0.5), (f32::INFINITY, f32::NEG_INFINITY), (1e30, -1e30)] {
                for w in [WrapMode::Repeat, WrapMode::Clamp, WrapMode::Mirror] {
                    let s = img.sample_bilinear(u, v, w, w);
                    let n = img.sample_nearest(u, v, w, w);
                    assert!(s.iter().chain(n.iter()).all(|c| c.is_finite()));
                }
            }
        }
    }
}

#[test]
fn mutated_textured_glb_never_panics() {
    let px: Vec<u8> = (0..4 * 4 * 4).map(|i| (i * 53 % 255) as u8).collect();
    let img = ImageRef::from_bytes("t.png", encode_png_rgba(4, 4, &px)).expect("img");
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    for f in &mut m.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        f.uvs1 = f.uvs.clone();
    }
    let mut t = TextureRef::new(img);
    t.transform = Some(TexTransform { offset: [0.1, 0.2], rotation: 0.5, scale: [2.0, 3.0] });
    let mut n = t.clone();
    n.tex_coord = 1;
    m.assign_material(Material { base_color_tex: Some(t), normal_tex: Some(n), ..Default::default() }, None);
    let glb = write_glb_bytes(&m, true).expect("glb");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for i in 0..iterations() {
        let mut bytes = glb.clone();
        if i % 2 == 0 {
            // Keep the container valid and damage JSON digits / structure so the texture
            // and accessor paths are reached with hostile indices and numbers.
            let at = 20 + rng.below(json_len);
            let c = bytes[at];
            bytes[at] = if c.is_ascii_digit() { b"0123456789"[rng.below(10)] } else { [b'9', b'-', b'0', b' ', b'e'][rng.below(5)] };
        } else {
            bytes = mutate(&mut rng, &bytes);
        }
        if let Ok(mesh) = read_glb_bytes(&bytes) {
            // Whatever loaded must be usable by the texture-aware paths.
            let _ = write_glb_bytes(&mesh, true);
            let _ = forma_core::export::write_obj_bytes(&mesh);
            if i % 16 == 0 && !mesh.faces.is_empty() {
                let _ = forma_core::render::render_view_png_bytes(&mesh, 128, "iso");
                let _ = forma_core::render::render_view_png_bytes(&mesh, 128, "uv");
            }
        }
    }
}
