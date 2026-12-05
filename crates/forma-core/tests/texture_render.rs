//! Phase 3 texture mapping: textured software preview and UV layout views.
use forma_core::decode::{decode, decode_png, encode_png_rgba, RgbaImage};
use forma_core::math::Vec3;
use forma_core::primitives::make_box;
use forma_core::render::{render_uv_layout_png_bytes, render_view_png_bytes, render_view_png_bytes_with_unit};
use forma_core::units::Unit;
use forma_core::{Filter, ImageRef, Material, PolyMesh, Scene, TexTransform, TextureRef, Wrap};

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];

/// 2x2 image: red | green over blue | white (top row first).
fn checker2() -> ImageRef {
    let px: Vec<u8> = [RED, GREEN, BLUE, WHITE].concat();
    ImageRef::from_bytes("c2.png", encode_png_rgba(2, 2, &px)).expect("png")
}

fn solid(c: [u8; 4]) -> ImageRef {
    ImageRef::from_bytes("solid.png", encode_png_rgba(1, 1, &c)).expect("png")
}

fn fixture(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jpeg").join(name);
    std::fs::read(p).expect("fixture")
}

/// Unit quad in the XZ plane facing the front camera (-Y), size `s`, glTF UVs with (0,0) top-left.
fn quad(s: f64, uvs: bool) -> PolyMesh {
    let mut m = PolyMesh::new();
    let a = m.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let b = m.add_vert(Vec3::new(s, 0.0, 0.0));
    let c = m.add_vert(Vec3::new(s, 0.0, s));
    let d = m.add_vert(Vec3::new(0.0, 0.0, s));
    let fi = m.add_face(vec![a, b, c, d], 0, None);
    if uvs {
        m.faces[fi].uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    }
    m
}

fn tex_mat(t: TextureRef) -> Material {
    Material { name: "tex".into(), color: [1.0, 1.0, 1.0, 1.0], base_color_tex: Some(t), ..Default::default() }
}

fn with_mat(mut m: PolyMesh, mat: Material) -> PolyMesh {
    let id = m.add_material(mat);
    for f in &mut m.faces {
        f.mat_id = id;
    }
    m
}

fn front(m: &PolyMesh) -> RgbaImage {
    decode_png(&render_view_png_bytes(m, 256, "front").expect("render")).expect("decode")
}

fn px(img: &RgbaImage, x: usize, y: usize) -> [u8; 3] {
    let i = (y * img.width as usize + x) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

// Front view framing of a unit quad at 256 px: scale 0.86 * 234, center (128, 139).
const SCALE: f64 = 0.86 * 234.0;
fn uv_px(u: f64, v: f64) -> (usize, usize) {
    ((128.0 + (u - 0.5) * SCALE) as usize, (139.0 + (v - 0.5) * SCALE) as usize)
}

fn at(img: &RgbaImage, u: f64, v: f64) -> [u8; 3] {
    let (x, y) = uv_px(u, v);
    px(img, x, y)
}

fn is_color(c: [u8; 3], want: [u8; 4]) -> bool {
    // Lit by ~0.75 in the front view: dominant channels high, others near zero.
    (0..3).all(|k| if want[k] == 255 { c[k] > 150 } else { c[k] < 30 })
}

#[test]
fn checker_quad_renders_texels_at_known_pixels() {
    let m = with_mat(quad(1.0, true), tex_mat(TextureRef::new(checker2())));
    let img = front(&m);
    for (u, v, want) in [(0.25, 0.25, RED), (0.75, 0.25, GREEN), (0.25, 0.75, BLUE), (0.75, 0.75, WHITE)] {
        let c = at(&img, u, v);
        assert!(is_color(c, want), "uv ({u},{v}) = {c:?}, want {want:?}");
    }
    // Factor multiplies the texture.
    let mut mat = tex_mat(TextureRef::new(checker2()));
    mat.color = [0.5, 1.0, 1.0, 1.0];
    let half = front(&with_mat(quad(1.0, true), mat));
    let (full_r, half_r) = (at(&img, 0.75, 0.75)[0] as i32, at(&half, 0.75, 0.75)[0] as i32);
    assert!((full_r / 2 - half_r).abs() <= 2, "{full_r} vs {half_r}");
}

#[test]
fn wrap_modes_and_transform_show_in_pixels() {
    let render = |wrap: Wrap| {
        let mut t = TextureRef::new(checker2());
        t.filter = Filter::Nearest;
        t.wrap_s = wrap;
        t.wrap_t = wrap;
        t.transform = Some(TexTransform { offset: [0.0, 0.0], rotation: 0.0, scale: [2.0, 2.0] });
        front(&with_mat(quad(1.0, true), tex_mat(t)))
    };
    // uv (0.625, 0.875) * 2 = (1.25, 1.75)
    let repeat = render(Wrap::Repeat);
    assert!(is_color(at(&repeat, 0.625, 0.875), BLUE), "repeat");
    assert!(is_color(at(&repeat, 0.125, 0.125), RED), "tile 0");
    assert!(is_color(at(&repeat, 0.375, 0.125), GREEN), "tile 0 right");
    assert!(is_color(at(&render(Wrap::Clamp), 0.625, 0.875), WHITE), "clamp");
    assert!(is_color(at(&render(Wrap::Mirror), 0.625, 0.875), GREEN), "mirror");

    // Rotation pi/2 with offset (0, 1): uv' = (v, 1 - u) (KHR_texture_transform, counter-clockwise).
    let mut t = TextureRef::new(checker2());
    t.filter = Filter::Nearest;
    t.transform = Some(TexTransform { offset: [0.0, 1.0], rotation: std::f32::consts::FRAC_PI_2, scale: [1.0, 1.0] });
    let rot = front(&with_mat(quad(1.0, true), tex_mat(t)));
    assert!(is_color(at(&rot, 0.25, 0.25), BLUE), "rot TL {:?}", at(&rot, 0.25, 0.25));
    assert!(is_color(at(&rot, 0.75, 0.25), RED), "rot TR {:?}", at(&rot, 0.75, 0.25));
}

#[test]
fn filter_linear_blends_nearest_does_not() {
    let render = |f: Filter| {
        let mut t = TextureRef::new(checker2());
        t.filter = f;
        front(&with_mat(quad(1.0, true), tex_mat(t)))
    };
    // Pixel column just left of the u = 0.5 texel boundary.
    let (x, y) = uv_px(0.5, 0.25);
    let lin = px(&render(Filter::Linear), x - 1, y);
    let near = px(&render(Filter::Nearest), x - 1, y);
    assert!(lin[0] > 60 && lin[1] > 60, "linear mixes red and green: {lin:?}");
    assert!(near[0] > 150 && near[1] < 30, "nearest picks one texel: {near:?}");
}

#[test]
fn jpeg_texture_renders_and_progressive_shows_checker() {
    let white = front(&with_mat(quad(1.0, true), tex_mat(TextureRef::new(solid(WHITE)))));
    let lum = at(&white, 0.5, 0.5)[0] as f32 / 255.0;

    let bytes = fixture("444_33x17.jpg");
    let decoded = decode(&bytes).expect("baseline jpeg decodes");
    let mut t = TextureRef::new(ImageRef::from_bytes("a.jpg", bytes).expect("jpg"));
    t.filter = Filter::Nearest;
    let img = front(&with_mat(quad(1.0, true), tex_mat(t)));
    for (u, v) in [(0.3, 0.3), (0.6, 0.4), (0.8, 0.8)] {
        let (x, y) = uv_px(u, v);
        // Exact UV of that pixel center.
        let su = (x as f64 + 0.5 - (128.0 - 0.5 * SCALE)) / SCALE;
        let sv = (y as f64 + 0.5 - (139.0 - 0.5 * SCALE)) / SCALE;
        let s = decoded.sample_nearest(su as f32, sv as f32, Default::default(), Default::default());
        let c = px(&img, x, y);
        for k in 0..3 {
            let want = s[k] * lum * 255.0;
            assert!((c[k] as f32 - want).abs() <= 3.0, "jpeg uv ({u},{v}) ch{k}: {} vs {want}", c[k]);
        }
    }

    // Progressive JPEG is not decodable: gray 8x8 checker over UV 0..1.
    let prog = ImageRef::from_bytes("p.jpg", fixture("progressive_16x16.jpg")).expect("probe");
    let img = front(&with_mat(quad(1.0, true), tex_mat(TextureRef::new(prog))));
    let a = at(&img, 1.0 / 16.0, 1.0 / 16.0);
    let b = at(&img, 3.0 / 16.0, 1.0 / 16.0);
    assert!(a[0] == a[1] && a[1] == a[2] && b[0] == b[1] && b[1] == b[2], "gray {a:?} {b:?}");
    assert!(a[0] > b[0] + 30, "checker contrast {a:?} {b:?}");
    assert_eq!(at(&img, 3.0 / 16.0, 3.0 / 16.0), a, "diagonal tiles match");

    // Missing image bytes (e.g. deserialized material) also show the checker.
    let mut missing = checker2();
    missing.bytes = Default::default();
    let img = front(&with_mat(quad(1.0, true), tex_mat(TextureRef::new(missing))));
    assert_eq!(at(&img, 1.0 / 16.0, 1.0 / 16.0), a);
}

#[test]
fn missing_uvs_use_export_box_projection() {
    // Faces without UVs are filled exactly as the exporters fill them (natural UVs), so the
    // preview of a UV-less textured quad equals the preview of the same quad with those UVs stored.
    let mut t = TextureRef::new(checker2());
    t.filter = Filter::Nearest;
    let bare = with_mat(quad(1.0, false), tex_mat(t.clone()));
    let img = front(&bare);
    let mut filled = bare;
    forma_core::natural_uv_fill(&mut filled);
    assert!(filled.faces.iter().all(|f| f.uvs.len() == f.verts.len()), "natural fill gives every face UVs");
    assert_eq!(front(&filled), img, "preview uses the export fallback UVs");
    assert!(img.data.chunks_exact(4).any(|p| is_color([p[0], p[1], p[2]], RED)), "texture visible");
    assert!(img.data.chunks_exact(4).any(|p| is_color([p[0], p[1], p[2]], BLUE)), "texture visible");

    // The fallback scales with the part, so a 1000 mm quad looks like a 1 m quad.
    let mm = with_mat(quad(1000.0, false), tex_mat(t));
    let a = render_view_png_bytes_with_unit(&mm, 256, "front", Unit::Millimeter).expect("mm");
    assert_eq!(decode_png(&a).expect("png"), img);
}

#[test]
fn translucent_texture_alpha_blends() {
    let px: Vec<u8> = [[255u8, 0, 0, 128]; 4].concat();
    let half = ImageRef::from_bytes("a.png", encode_png_rgba(2, 2, &px)).expect("png");
    let img = front(&with_mat(quad(1.0, true), tex_mat(TextureRef::new(half))));
    let c = at(&img, 0.5, 0.5);
    // Half red over the light studio background.
    assert!(c[0] > 200 && c[1] > 80 && c[1] < 200, "{c:?}");
}

fn uv_box() -> PolyMesh {
    let mut m = make_box(2.0, 1.0, 1.0, 1);
    for fi in 0..m.faces.len() {
        let uvs = m.faces[fi].verts.iter().map(|&v| [(m.verts[v].x * 0.4 + 0.5) as f32, (m.verts[v].y * 0.4 + 0.5) as f32]).collect();
        m.faces[fi].uvs = uvs;
    }
    m
}

fn count(img: &RgbaImage, f: impl Fn([u8; 3]) -> bool) -> usize {
    (0..img.height as usize).flat_map(|y| (0..img.width as usize).map(move |x| (x, y))).filter(|&(x, y)| f(px(img, x, y))).count()
}

fn is_overlap(c: [u8; 3]) -> bool {
    c[0] > 200 && c[1] < 120 && c[2] > 150
}

#[test]
fn uv_view_draws_charts_and_overlaps() {
    let m = with_mat(uv_box(), tex_mat(TextureRef::new(checker2())));
    let png = render_view_png_bytes(&m, 256, "uv").expect("uv view");
    let img = decode_png(&png).expect("png");
    assert_eq!((img.width, img.height), (256, 256));
    // Chart outline color for the first part.
    assert!(count(&img, |c| c == [28, 78, 216]) > 100, "outlines");
    // Planar (x, y) UVs: top and bottom faces overlap.
    assert!(count(&img, is_overlap) > 1000, "overlap highlight");
    // Texture shows inside the unit square (2x2 checker: red quadrant top-left).
    let tl = px(&img, 62, 62);
    assert!(tl[0] > 200 && tl[1] < 120, "texture underneath {tl:?}");
    // Deterministic.
    assert_eq!(png, render_view_png_bytes(&m, 256, "uv").expect("again"));

    // A single non-overlapping quad has no highlight.
    let q = render_view_png_bytes(&quad(1.0, true), 256, "UV").expect("quad");
    assert_eq!(count(&decode_png(&q).expect("png"), is_overlap), 0);

    // No UVs (or none in set 1): clear error.
    let e = render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 256, "uv").expect_err("no uvs");
    assert!(e.contains("no UVs in set 0"), "{e}");
    let e = render_view_png_bytes(&m, 256, "uv1").expect_err("no uv1");
    assert!(e.contains("no UVs in set 1"), "{e}");
    let mut m1 = m;
    for f in &mut m1.faces {
        f.uvs1 = std::mem::take(&mut f.uvs);
    }
    assert!(render_view_png_bytes(&m1, 256, "uv1").is_ok());
}

#[test]
fn scene_render_with_two_textured_parts() {
    let mut s = Scene::new();
    let mut t = TextureRef::new(checker2());
    t.filter = Filter::Nearest;
    let a = with_mat(uv_box(), tex_mat(t));
    let mut b = make_box(1.0, 1.0, 1.0, 1);
    for v in &mut b.verts {
        *v += Vec3::new(2.5, 0.0, 0.0);
    }
    let b = with_mat(b, tex_mat(TextureRef::new(solid(BLUE))));
    s.set_part("a", a).expect("a");
    s.set_part("b", b.clone()).expect("b");
    let png = s.render_preview_scene_view_bytes(256, "iso").expect("scene iso");
    let img = decode_png(&png).expect("png");
    assert!(count(&img, |c| c[2] > 120 && c[0] < 40 && c[1] < 40) > 200, "blue part");
    assert!(count(&img, |c| c[0] > 120 && c[1] < 40 && c[2] < 40) > 50, "red texels of part a");
    s.render_preview_scene_view_bytes(256, "quad").expect("scene quad");

    // UV view: part a outlines in the first color; textured part b has no stored UVs and is
    // drawn with the natural UVs an export would write for it.
    let uv = decode_png(&s.render_preview_scene_view_bytes(256, "uv").expect("uv")).expect("png");
    let (first, second) = (count(&uv, |c| c == [28, 78, 216]), count(&uv, |c| c == [220, 38, 38]));
    assert!(first > 30, "first part outlines: {first}");
    assert!(second > 30, "natural UVs of the textured part: {second}");
    let mut b_uv = b;
    for fi in 0..b_uv.faces.len() {
        b_uv.faces[fi].uvs = vec![[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]];
    }
    s.set_part("b", b_uv).expect("b uv");
    let uv = decode_png(&s.render_preview_scene_view_bytes(256, "uv").expect("uv")).expect("png");
    assert!(count(&uv, |c| c == [220, 38, 38]) > 50, "second part color");
    assert!(s.render_preview_scene_view_bytes(256, "uv1").is_err());
}

#[test]
fn layout_api_rejects_empty_and_is_deterministic() {
    assert!(render_uv_layout_png_bytes(&[], 256, 0).is_err());
    let m = uv_box();
    let a = render_uv_layout_png_bytes(&[&m, &m], 300, 0).expect("two");
    assert_eq!(a, render_uv_layout_png_bytes(&[&m, &m], 300, 0).expect("again"));
}

/// The `uv` view shows what export writes: a textured part without stored UVs is drawn with its
/// natural UVs instead of failing, and a recorded projection is re-applied to rebuilt faces.
#[test]
fn uv_view_shows_export_uvs_for_parts_without_stored_uvs() {
    let textured = with_mat(make_box(1.0, 1.0, 1.0, 1), tex_mat(TextureRef::new(checker2())));
    assert!(textured.faces.iter().all(|f| f.uvs.is_empty()));
    let png = render_view_png_bytes(&textured, 256, "uv").expect("textured part has export UVs");
    let ready = forma_core::uv_ready_mesh(&textured).into_owned();
    assert!(ready.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert!(png == render_view_png_bytes(&ready, 256, "uv").expect("ready"), "same picture as the export-ready mesh");
    assert!(png == render_view_png_bytes(&textured, 256, "uv").expect("again"), "deterministic");

    // Untextured and never projected: still nothing to show.
    let err = render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 256, "uv").expect_err("no UVs");
    assert!(err.contains("no UVs in set 0"), "{err}");
    // The material samples set 0 only, so set 1 stays empty.
    assert!(render_view_png_bytes(&textured, 256, "uv1").is_err());
}

/// Scene previews fill UVs per part (like scene export), not on the merged scene: a second
/// part must not change how the first one is mapped.
#[test]
fn scene_preview_maps_each_part_like_its_own_export() {
    let mut t = TextureRef::new(checker2());
    t.filter = Filter::Nearest;
    let mut a = make_box(1.0, 1.0, 1.0, 1);
    for v in &mut a.verts {
        *v += Vec3::new(0.25, 0.0, 0.25);
    }
    let a = with_mat(a, tex_mat(t));
    let mut b = make_box(1.0, 1.0, 1.0, 1);
    for v in &mut b.verts {
        *v += Vec3::new(6.0, 0.0, 0.0);
    }
    let mut s = Scene::new();
    s.set_part("a", a.clone()).expect("a");
    s.set_part("b", b.clone()).expect("b");
    let got = s.render_preview_scene_view_bytes(256, "front").expect("scene");
    let mut merged = forma_core::uv_ready_mesh(&a).into_owned();
    merged.append_mesh(&b);
    assert!(got == render_view_png_bytes(&merged, 256, "front").expect("merged"), "scene preview differs from per-part UV fill");
    // Projecting after the merge stretches one repeat over the 7 unit wide scene instead.
    let mut late = a;
    late.append_mesh(&b);
    assert!(got != render_view_png_bytes(&late, 256, "front").expect("late"), "test scene cannot tell the two apart");
}
