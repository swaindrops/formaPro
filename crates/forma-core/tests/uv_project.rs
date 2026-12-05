//! Phase 2 texture mapping: projection operators, UV transforms, recipe re-apply, natural UVs.
use forma_core::export::write_glb_bytes;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder, make_sphere, make_tube};
use forma_core::uv_project::{face_has_uvs, project_uvs};
use forma_core::{
    apply_uv_op, apply_uv_recipe, uv_ready_mesh, ImageRef, Material, PolyMesh, TextureRef, UvFaces, UvOp,
};

fn uv_at(m: &PolyMesh, fi: usize, p: [f64; 3]) -> [f32; 2] {
    let f = &m.faces[fi];
    let k = f.verts.iter().position(|&vi| (m.verts[vi] - Vec3::from_array(p)).len() < 1e-9).expect("corner");
    f.uvs[k]
}

fn face(m: &PolyMesh, tag: &str) -> usize {
    m.faces.iter().position(|f| f.has_tag(tag)).expect("tag")
}

fn close(a: [f32; 2], b: [f64; 2]) -> bool {
    (a[0] as f64 - b[0]).abs() < 1e-6 && (a[1] as f64 - b[1]).abs() < 1e-6
}

fn boxop(scale: f64, fit: bool, origin: Option<[f64; 3]>) -> UvOp {
    UvOp::Box { scale, fit, origin, set: 0, faces: UvFaces::All }
}

/// Viewer's (right, up) for a face with outward normal `n`: up is +Z for walls, +Y for faces
/// looking along Z; right = view direction x up.
fn viewer_frame(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() > 0.7 { Vec3::Y } else { Vec3::Z };
    let up = (up - n * up.dot(n)).normalized();
    ((-n).cross(up), up)
}

/// u grows to the viewer's right and v grows downward (image top toward `up`), corner pair by pair.
fn assert_upright(m: &PolyMesh, fi: usize, set1: bool) {
    let f = &m.faces[fi];
    let uvs = if set1 { &f.uvs1 } else { &f.uvs };
    assert_eq!(uvs.len(), f.verts.len(), "face {fi} has UVs");
    let (right, up) = viewer_frame(m.face_normal(fi));
    for i in 0..f.verts.len() {
        for j in 0..f.verts.len() {
            let d = m.verts[f.verts[j]] - m.verts[f.verts[i]];
            let (dr, du) = (d.dot(right), d.dot(up));
            let (duv, dvv) = (uvs[j][0] - uvs[i][0], uvs[j][1] - uvs[i][1]);
            if dr.abs() > 1e-6 && du.abs() < 1e-6 {
                assert!(duv * dr as f32 > 0.0, "face {fi}: u must grow to the right (dr={dr} du={duv})");
            }
            if du.abs() > 1e-6 && dr.abs() < 1e-6 {
                assert!(dvv * (du as f32) < 0.0, "face {fi}: v must shrink upward (dup={du} dv={dvv})");
            }
        }
    }
}

#[test]
fn planar_exact_uvs_scale_origin_fit() {
    let mut m = make_box(2.0, 4.0, 1.0, 1);
    let top = face(&m, "top");
    apply_uv_op(&mut m, UvOp::Planar { axis: 'z', scale: 2.0, fit: false, origin: None, set: 0, faces: UvFaces::All })
        .expect("planar");
    assert!(close(uv_at(&m, top, [1.0, 2.0, 0.5]), [0.5, -1.0]));
    assert!(close(uv_at(&m, top, [-1.0, -2.0, 0.5]), [-0.5, 1.0]));

    apply_uv_op(&mut m, UvOp::Planar { axis: 'z', scale: 1.0, fit: false, origin: Some([1.0, 2.0, 0.0]), set: 0, faces: UvFaces::All })
        .expect("origin");
    assert!(close(uv_at(&m, top, [1.0, 2.0, 0.5]), [0.0, 0.0]));

    apply_uv_op(&mut m, UvOp::Planar { axis: 'z', scale: 1.0, fit: true, origin: None, set: 0, faces: UvFaces::All })
        .expect("fit");
    // Generated coords: 0..1 over the bbox, image top-left at (-x, +y).
    assert!(close(uv_at(&m, top, [-1.0, 2.0, 0.5]), [0.0, 0.0]));
    assert!(close(uv_at(&m, top, [1.0, -2.0, 0.5]), [1.0, 1.0]));
    apply_uv_op(&mut m, UvOp::Planar { axis: 'y', scale: 0.5, fit: true, origin: None, set: 0, faces: UvFaces::All })
        .expect("fit scale");
    let front = face(&m, "front");
    assert!(close(uv_at(&m, front, [1.0, -2.0, -0.5]), [2.0, 2.0]), "fit with scale 0.5 gives two repeats");
}

#[test]
fn box_exact_uvs_and_orientation_from_every_side() {
    for op in [boxop(1.0, false, None), boxop(0.5, false, Some([0.3, -0.2, 0.1])), boxop(1.0, true, None)] {
        let mut m = make_box(2.0, 3.0, 4.0, 1);
        apply_uv_op(&mut m, op).expect("box");
        for fi in 0..m.faces.len() {
            assert_upright(&m, fi, false);
        }
    }
    let mut m = make_box(2.0, 2.0, 2.0, 1);
    apply_uv_op(&mut m, boxop(1.0, false, None)).expect("box");
    // front (-Y): u = x, v = -z
    assert!(close(uv_at(&m, face(&m, "front"), [1.0, -1.0, 1.0]), [1.0, -1.0]));
    // back (+Y): u = -x
    assert!(close(uv_at(&m, face(&m, "back"), [1.0, 1.0, 1.0]), [-1.0, -1.0]));
    // right (+X): u = y; left (-X): u = -y
    assert!(close(uv_at(&m, face(&m, "right"), [1.0, 1.0, -1.0]), [1.0, 1.0]));
    assert!(close(uv_at(&m, face(&m, "left"), [-1.0, 1.0, -1.0]), [-1.0, 1.0]));
    // top (+Z): u = x, v = -y; bottom (-Z): u = -x, v = -y
    assert!(close(uv_at(&m, face(&m, "top"), [1.0, 1.0, 1.0]), [1.0, -1.0]));
    assert!(close(uv_at(&m, face(&m, "bottom"), [1.0, 1.0, -1.0]), [-1.0, -1.0]));

    let mut fit = make_box(2.0, 2.0, 2.0, 1);
    apply_uv_op(&mut fit, boxop(1.0, true, None)).expect("fit");
    for f in &fit.faces {
        for uv in &f.uvs {
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]), "fit stays in 0..1: {uv:?}");
        }
    }
    let front = face(&fit, "front");
    assert!(close(uv_at(&fit, front, [-1.0, -1.0, 1.0]), [0.0, 0.0]), "front top-left is the image top-left");
}

#[test]
fn tube_and_sphere_orientation_and_seams() {
    let mut c = make_cylinder(1.0, 2.0, 32, 1);
    apply_uv_op(&mut c, UvOp::Tube { axis: 'z', scale: 2.0, fit: false, origin: None, set: 0, faces: UvFaces::Tag("side".into()) })
        .expect("tube");
    for fi in 0..c.faces.len() {
        if c.faces[fi].has_tag("side") {
            assert_upright(&c, fi, false);
            let us: Vec<f32> = c.faces[fi].uvs.iter().map(|uv| uv[0]).collect();
            let span = us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min);
            assert!(span <= 0.5, "tube face spans {span}");
        } else {
            assert!(c.faces[fi].uvs.is_empty(), "caps untouched by faces=side");
        }
    }
    // Front (-Y) at u = 0.5, v = -z / scale.
    let p = c.verts.iter().position(|v| (v.x).abs() < 1e-9 && v.y < 0.0 && v.z > 0.0);
    if let Some(vi) = p {
        let fi = c.faces.iter().position(|f| f.has_tag("side") && f.verts.contains(&vi)).expect("face");
        let k = c.faces[fi].verts.iter().position(|&x| x == vi).expect("k");
        assert!(close(c.faces[fi].uvs[k], [0.5, -0.5]));
    }

    let mut s = make_sphere(1.0, 24, 12, 1);
    apply_uv_op(&mut s, UvOp::Sphere { axis: 'z', origin: None, set: 0, faces: UvFaces::All }).expect("sphere");
    for (fi, f) in s.faces.iter().enumerate() {
        let us: Vec<f32> = f.uvs.iter().map(|uv| uv[0]).collect();
        let span = us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span <= 0.5, "sphere face {fi} spans {span}");
        for (k, &vi) in f.verts.iter().enumerate() {
            let p = s.verts[vi];
            let expect_v = 0.5 - (p.z / p.len()).asin() / std::f64::consts::PI;
            assert!((f.uvs[k][1] as f64 - expect_v).abs() < 1e-5);
            if p.x.abs() < 1e-9 && p.y.abs() < 1e-9 {
                // Pole: mean u of the other corners.
                let others: Vec<f32> = (0..f.verts.len()).filter(|&j| j != k).map(|j| f.uvs[j][0]).collect();
                let mean = others.iter().sum::<f32>() / others.len() as f32;
                assert!((f.uvs[k][0] - mean).abs() < 1e-5, "pole u = mean");
            }
        }
    }
}

#[test]
fn tube_fit_and_other_axes() {
    let mut c = make_cylinder(1.0, 4.0, 16, 1);
    c.translate(Vec3::new(5.0, 0.0, 10.0));
    apply_uv_op(&mut c, UvOp::Tube { axis: 'z', scale: 1.0, fit: true, origin: None, set: 0, faces: UvFaces::Tag("side".into()) })
        .expect("tube fit");
    for f in c.faces.iter().filter(|f| f.has_tag("side")) {
        for uv in &f.uvs {
            assert!((-0.5..=1.5).contains(&uv[0]) && (0.0..=1.0 + 1e-6).contains(&uv[1]), "{uv:?}");
        }
    }
    let mut x = make_cylinder(1.0, 2.0, 16, 1);
    x.rotate_deg(0.0, 90.0, 0.0);
    apply_uv_op(&mut x, UvOp::Tube { axis: 'x', scale: 1.0, fit: false, origin: None, set: 0, faces: UvFaces::Tag("side".into()) })
        .expect("tube x");
    for f in x.faces.iter().filter(|f| f.has_tag("side")) {
        let us: Vec<f32> = f.uvs.iter().map(|uv| uv[0]).collect();
        let span = us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span <= 0.5);
    }
}

#[test]
fn faces_filter_and_set1() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    apply_uv_op(&mut m, UvOp::Planar { axis: 'z', scale: 1.0, fit: false, origin: None, set: 1, faces: UvFaces::Tag("top".into()) })
        .expect("planar");
    for f in &m.faces {
        assert!(f.uvs.is_empty(), "set=1 never writes set 0");
        assert_eq!(f.uvs1.is_empty(), !f.has_tag("top"));
    }
    let lid = m.faces[face(&m, "front")].lineage;
    apply_uv_op(&mut m, UvOp::Box { scale: 1.0, fit: false, origin: None, set: 0, faces: UvFaces::Lineage(vec![lid]) })
        .expect("box");
    assert_eq!(m.faces.iter().filter(|f| !f.uvs.is_empty()).count(), 1);
    assert_eq!(m.uv_recipe.len(), 2);
}

#[test]
fn transform_scale_rotate_translate() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    for f in &mut m.faces {
        f.uvs = vec![[1.0, 0.0]; f.verts.len()];
    }
    let all: Vec<usize> = (0..m.faces.len()).collect();
    let n = project_uvs(&mut m, &UvOp::Transform { tile: [2.0, 3.0], offset: [0.5, 0.25], rotate: 90.0, set: 0, faces: UvFaces::All }, &all)
        .expect("transform");
    assert_eq!(n, 6);
    // (1,0) * (2,3) = (2,0); rotate 90 with the KHR_texture_transform matrix
    // (u' = c*u + s*v, v' = -s*u + c*v) -> (0,-2); + offset -> (0.5, -1.75)
    for f in &m.faces {
        assert!(close(f.uvs[0], [0.5, -1.75]), "{:?}", f.uvs[0]);
    }
    // Faces without UVs are skipped; set 1 is untouched.
    let mut e = make_box(1.0, 1.0, 1.0, 1);
    assert_eq!(project_uvs(&mut e, &UvOp::Transform { tile: [2.0, 2.0], offset: [0.0; 2], rotate: 0.0, set: 1, faces: UvFaces::All }, &all).expect("t"), 0);
}

#[test]
fn follow_quads_lays_out_strips() {
    let mut c = make_cylinder(1.0, 3.0, 8, 1);
    apply_uv_op(&mut c, UvOp::Quads { set: 0, faces: UvFaces::All }).expect("quads");
    let side_len = 2.0 * (std::f64::consts::PI / 8.0).sin();
    let mut sides = 0;
    for fi in 0..c.faces.len() {
        let f = &c.faces[fi];
        assert_eq!(f.uvs.len(), f.verts.len(), "every face gets UVs (caps fall back to planar)");
        if f.has_tag("side") {
            sides += 1;
            assert_upright(&c, fi, false);
            let w = (f.uvs[1][0] - f.uvs[0][0]).abs() as f64 + (f.uvs[1][1] - f.uvs[0][1]).abs() as f64;
            assert!((w - side_len).abs() < 1e-5 || (w - 3.0).abs() < 1e-5, "edge lengths preserved: {w}");
        }
    }
    assert_eq!(sides, 8);
    // Adjacent side quads share UVs on their shared edge (one continuous strip).
    let side: Vec<usize> = (0..c.faces.len()).filter(|&fi| c.faces[fi].has_tag("side")).collect();
    let mut shared = 0;
    for &a in &side {
        for &b in &side {
            if a >= b {
                continue;
            }
            for (ka, &va) in c.faces[a].verts.iter().enumerate() {
                if let Some(kb) = c.faces[b].verts.iter().position(|&v| v == va) {
                    if c.faces[a].uvs[ka] == c.faces[b].uvs[kb] {
                        shared += 1;
                    }
                }
            }
        }
    }
    assert!(shared >= 2 * 7, "strip is continuous across 7 of 8 seams, got {shared}");

    let pts = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.5), Vec3::new(2.0, 1.0, 1.0)];
    let mut t = make_tube(&pts, 0.1, 8, false, 1).expect("tube");
    apply_uv_op(&mut t, UvOp::Quads { set: 0, faces: UvFaces::Tag("tube".into()) }).expect("tube quads");
    assert!(t.faces.iter().filter(|f| f.has_tag("tube")).all(|f| f.uvs.len() == 4));
}

#[test]
fn degenerate_inputs_error() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    for op in [
        boxop(0.0, false, None),
        boxop(-1.0, false, None),
        boxop(f64::NAN, false, None),
        boxop(1.0, false, Some([f64::INFINITY, 0.0, 0.0])),
        UvOp::Planar { axis: 'w', scale: 1.0, fit: false, origin: None, set: 0, faces: UvFaces::All },
        UvOp::Quads { set: 2, faces: UvFaces::All },
        UvOp::Transform { tile: [0.0, 1.0], offset: [0.0; 2], rotate: 0.0, set: 0, faces: UvFaces::All },
    ] {
        assert!(apply_uv_op(&mut m, op).is_err());
    }
    assert!(m.uv_recipe.is_empty(), "failed ops are not recorded");

    // Zero-size bbox along a projected axis with fit.
    let mut flat = PolyMesh::new();
    let a = flat.add_vert(Vec3::new(0.0, 0.0, 0.0));
    let b = flat.add_vert(Vec3::new(1.0, 0.0, 0.0));
    let c = flat.add_vert(Vec3::new(1.0, 1.0, 0.0));
    flat.add_face(vec![a, b, c], 1, None);
    let err = apply_uv_op(&mut flat, UvOp::Planar { axis: 'y', scale: 1.0, fit: true, origin: None, set: 0, faces: UvFaces::All });
    assert!(err.is_err(), "zero z extent with fit");
    assert!(apply_uv_op(&mut flat, UvOp::Planar { axis: 'z', scale: 1.0, fit: true, origin: None, set: 0, faces: UvFaces::All }).is_ok());

    // Zero-area face.
    let d = flat.add_vert(Vec3::new(2.0, 0.0, 0.0));
    flat.add_face(vec![a, b, d], 1, None);
    let err = apply_uv_op(&mut flat, boxop(1.0, false, None)).expect_err("zero area");
    assert!(err.contains("degenerate"), "{err}");
    assert!(apply_uv_op(&mut flat, UvOp::Quads { set: 0, faces: UvFaces::All }).is_err());
}

#[test]
fn recipe_refills_only_empty_faces() {
    let mut m = make_box(2.0, 2.0, 2.0, 1);
    apply_uv_op(&mut m, boxop(1.0, false, None)).expect("box");
    apply_uv_op(&mut m, UvOp::Planar { axis: 'z', scale: 4.0, fit: false, origin: None, set: 0, faces: UvFaces::Tag("top".into()) })
        .expect("planar");
    let top = face(&m, "top");
    let front = face(&m, "front");
    apply_uv_op(&mut m, UvOp::Transform { tile: [2.0, 2.0], offset: [0.0; 2], rotate: 0.0, set: 0, faces: UvFaces::All })
        .expect("tile");
    let before = m.clone();
    // Simulate a geometry edit that dropped UVs on two faces, and a hand edit on another.
    m.faces[top].uvs.clear();
    m.faces[front].uvs.clear();
    let right = face(&m, "right");
    m.faces[right].uvs = vec![[9.0, 9.0]; 4];
    apply_uv_recipe(&mut m);
    assert_eq!(m.faces[top].uvs, before.faces[top].uvs, "later planar wins on top, then tile");
    assert_eq!(m.faces[front].uvs, before.faces[front].uvs);
    assert_eq!(m.faces[right].uvs, vec![[9.0, 9.0]; 4], "faces with UVs untouched");
}

fn png() -> Vec<u8> {
    forma_core::render::render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 128, "iso").expect("png")
}

fn glb_json(bytes: &[u8]) -> serde_json::Value {
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    serde_json::from_slice(&bytes[20..20 + jlen]).expect("json")
}

#[test]
fn uv_ready_mesh_borrows_when_nothing_to_fill() {
    let plain = make_box(1.0, 1.0, 1.0, 1);
    assert!(matches!(uv_ready_mesh(&plain), std::borrow::Cow::Borrowed(_)));
    let mut projected = plain;
    apply_uv_op(&mut projected, boxop(1.0, false, None)).expect("box");
    assert!(matches!(uv_ready_mesh(&projected), std::borrow::Cow::Borrowed(_)));
    projected.faces[0].uvs.clear();
    let ready = uv_ready_mesh(&projected);
    assert!(matches!(ready, std::borrow::Cow::Owned(_)));
    assert!(ready.faces.iter().all(|f| face_has_uvs(f, 0)));
}

#[test]
fn natural_uvs_for_textured_primitives() {
    let img = ImageRef::from_bytes("a", png()).expect("img");
    let mat = Material { base_color_tex: Some(TextureRef::new(img)), ..Default::default() };
    let mut c = make_cylinder(1.0, 2.0, 32, 1);
    c.assign_material(mat.clone(), None);
    let ready = uv_ready_mesh(&c).into_owned();
    for (fi, f) in ready.faces.iter().enumerate() {
        assert!(face_has_uvs(f, 0));
        if f.has_tag("side") {
            assert_upright(&ready, fi, false);
            for uv in &f.uvs {
                assert!((-0.5..=1.5).contains(&uv[0]), "tube u around the side: {uv:?}");
            }
        }
    }
    assert!(ready.uv_recipe.is_empty(), "natural UVs are not recorded");
    let mut s = make_sphere(1.0, 16, 8, 1);
    s.assign_material(mat, None);
    let ready = uv_ready_mesh(&s).into_owned();
    for f in &ready.faces {
        let us: Vec<f32> = f.uvs.iter().map(|uv| uv[0]).collect();
        let span = us.iter().cloned().fold(f32::MIN, f32::max) - us.iter().cloned().fold(f32::MAX, f32::min);
        assert!(span <= 0.5);
    }
    let g = glb_json(&write_glb_bytes(&ready, true).expect("glb"));
    assert!(g["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some());
}

#[test]
fn glb_texcoord_sets_follow_projections() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    apply_uv_op(&mut m, UvOp::Box { scale: 1.0, fit: false, origin: None, set: 1, faces: UvFaces::All }).expect("box1");
    let g = glb_json(&write_glb_bytes(&m, true).expect("glb"));
    let attrs = &g["meshes"][0]["primitives"][0]["attributes"];
    assert!(attrs.get("TEXCOORD_1").is_some());
    assert!(attrs.get("TEXCOORD_0").is_none());
    apply_uv_op(&mut m, boxop(1.0, false, None)).expect("box0");
    let g = glb_json(&write_glb_bytes(&m, true).expect("glb"));
    assert!(g["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some());
}
