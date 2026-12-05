//! KHR_texture_transform convention, pinned across every path that applies a UV transform.
//!
//! The published matrix is `uv' = T * R * S * uv` with `R = [[cos r, sin r], [-sin r, cos r]]`:
//!
//! ```text
//! u' =  cos(r) * sx * u + sin(r) * sy * v + ox
//! v' = -sin(r) * sx * u + cos(r) * sy * v + oy
//! ```
//!
//! The preview sampler (`TexTransform` on the material), the baked `UvOp::Transform`
//! (`uv_transform(...)`, degrees) and the GLB export/import round trip must all show the same
//! texel at the same surface point.
use forma_core::decode::{decode_png, encode_png_rgba, RgbaImage};
use forma_core::export::write_glb_bytes;
use forma_core::import::read_glb_bytes;
use forma_core::math::Vec3;
use forma_core::render::render_view_png_bytes;
use forma_core::uv_project::project_uvs;
use forma_core::{Filter, ImageRef, Material, PolyMesh, TexTransform, TextureRef, UvFaces, UvOp};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];

const OFFSET: [f64; 2] = [0.3, 0.1];
const ROTATE_DEG: f64 = 30.0;
const TILE: [f64; 2] = [2.0, 1.5];

/// 2x2 image: red | green over blue | white (top row first).
fn checker2() -> ImageRef {
    let px: Vec<u8> = [RED, GREEN, BLUE, WHITE].concat();
    ImageRef::from_bytes("c2.png", encode_png_rgba(2, 2, &px)).expect("png")
}

/// Unit quad facing the front camera, glTF UVs with (0,0) at the top-left.
fn quad() -> PolyMesh {
    let mut m = PolyMesh::new();
    let a = m.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let b = m.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let c = m.add_vert(Vec3::new(1.0, 0.0, 1.0));
    let d = m.add_vert(Vec3::new(0.0, 0.0, 1.0));
    let fi = m.add_face(vec![a, b, c, d], 0, None);
    m.faces[fi].uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    m
}

fn textured(mut m: PolyMesh, transform: Option<TexTransform>) -> PolyMesh {
    let mut t = TextureRef::new(checker2());
    t.filter = Filter::Nearest;
    t.transform = transform;
    let id = m.add_material(Material {
        name: "tex".into(),
        color: [1.0, 1.0, 1.0, 1.0],
        base_color_tex: Some(t),
        ..Default::default()
    });
    for f in &mut m.faces {
        f.mat_id = id;
    }
    m
}

fn front(m: &PolyMesh) -> RgbaImage {
    decode_png(&render_view_png_bytes(m, 256, "front").expect("render")).expect("decode")
}

/// Front view framing of a unit quad at 256 px (same constants as `texture_render.rs`).
fn at(img: &RgbaImage, u: f64, v: f64) -> [u8; 3] {
    let scale = 0.86 * 234.0;
    let (x, y) = ((128.0 + (u - 0.5) * scale) as usize, (139.0 + (v - 0.5) * scale) as usize);
    let i = (y * img.width as usize + x) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

fn is_color(c: [u8; 3], want: [u8; 4]) -> bool {
    (0..3).all(|k| if want[k] == 255 { c[k] > 150 } else { c[k] < 30 })
}

/// Texel the spec matrix selects for surface UV `(u, v)`, or `None` close to a texel border.
fn spec_texel(u: f64, v: f64) -> Option<[u8; 4]> {
    let (s, c) = ROTATE_DEG.to_radians().sin_cos();
    let tu = c * TILE[0] * u + s * TILE[1] * v + OFFSET[0];
    let tv = -s * TILE[0] * u + c * TILE[1] * v + OFFSET[1];
    let (fu, fv) = (tu.rem_euclid(1.0), tv.rem_euclid(1.0));
    let near = |f: f64| f < 0.06 || (f - 0.5).abs() < 0.06 || f > 0.94;
    if near(fu) || near(fv) {
        return None;
    }
    Some(match (fu < 0.5, fv < 0.5) {
        (true, true) => RED,
        (false, true) => GREEN,
        (true, false) => BLUE,
        (false, false) => WHITE,
    })
}

fn probes() -> Vec<(f64, f64, [u8; 4])> {
    let mut out = Vec::new();
    for i in 1..10 {
        for j in 1..10 {
            let (u, v) = (i as f64 / 10.0, j as f64 / 10.0);
            if let Some(want) = spec_texel(u, v) {
                out.push((u, v, want));
            }
        }
    }
    out
}

fn khr() -> TexTransform {
    TexTransform {
        offset: [OFFSET[0] as f32, OFFSET[1] as f32],
        rotation: ROTATE_DEG.to_radians() as f32,
        scale: [TILE[0] as f32, TILE[1] as f32],
    }
}

fn assert_matches_spec(img: &RgbaImage, what: &str) {
    let probes = probes();
    assert!(probes.len() > 30, "need enough probes away from texel borders, got {}", probes.len());
    // The probes must tell the two rotation directions apart, or the test pins nothing.
    let colors: std::collections::BTreeSet<[u8; 4]> = probes.iter().map(|p| p.2).collect();
    assert_eq!(colors.len(), 4);
    for (u, v, want) in probes {
        let got = at(img, u, v);
        assert!(is_color(got, want), "{what}: surface uv ({u},{v}) shows {got:?}, spec says {want:?}");
    }
}

#[test]
fn material_transform_samples_the_spec_texel() {
    assert_matches_spec(&front(&textured(quad(), Some(khr()))), "material TexTransform");
}

#[test]
fn baked_uv_transform_matches_the_material_transform() {
    let mut baked = quad();
    let op = UvOp::Transform { tile: TILE, offset: OFFSET, rotate: ROTATE_DEG, set: 0, faces: UvFaces::All };
    assert_eq!(project_uvs(&mut baked, &op, &[0]).expect("transform"), 1);
    let img = front(&textured(baked, None));
    assert_matches_spec(&img, "baked uv_transform");
    // Same picture as the sampler-side transform, up to float rounding on texel borders.
    let live = front(&textured(quad(), Some(khr())));
    let differing = img.data.chunks_exact(4).zip(live.data.chunks_exact(4)).filter(|(a, b)| a != b).count();
    assert!(differing < 400, "{differing} pixels differ between baked and sampler transform");
}

#[test]
fn glb_round_trip_keeps_the_transform_and_the_picture() {
    let src = textured(quad(), Some(khr()));
    let glb = write_glb_bytes(&src, true).expect("glb");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_len]).expect("json");
    let x = &json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"];
    let num = |v: &serde_json::Value| v.as_f64().expect("number");
    assert!((num(&x["rotation"]) - ROTATE_DEG.to_radians()).abs() < 1e-6, "rotation is radians: {x}");
    assert!((num(&x["offset"][0]) - OFFSET[0]).abs() < 1e-6 && (num(&x["offset"][1]) - OFFSET[1]).abs() < 1e-6);
    assert!((num(&x["scale"][0]) - TILE[0]).abs() < 1e-6 && (num(&x["scale"][1]) - TILE[1]).abs() < 1e-6);

    let back = read_glb_bytes(&glb).expect("import");
    let t = back.materials[0].base_color_tex.as_ref().expect("texture").transform.expect("transform");
    assert_eq!(t, khr());
    assert_matches_spec(&front(&back), "re-imported GLB");
}
