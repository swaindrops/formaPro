//! Phase 2 UV projection ops end to end: language -> mesh UVs/recipe -> export.
use forma_core::math::Vec3;
use forma_core::render::render_view_png_bytes;
use forma_core::{primitives::make_box, uv_ready_mesh, PolyMesh, Scene, UvFaces, UvOp};
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE_GBNF};

fn run(src: &str) -> Scene {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{src}: {e}"));
    s
}

fn err(src: &str) -> String {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).expect_err(src)
}

fn glb_json(bytes: &[u8]) -> String {
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    String::from_utf8(bytes[20..20 + jlen].to_vec()).expect("utf8")
}

/// Box projection the way `uv_box(scale)` defines it (world origin), for checking refills.
fn expected_box_uv(p: Vec3, n: Vec3, scale: f64) -> [f64; 2] {
    let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
    let (r, u) = if az >= ax && az >= ay {
        (if n.z >= 0.0 { Vec3::X } else { -Vec3::X }, Vec3::Y)
    } else if ax >= ay {
        (if n.x >= 0.0 { Vec3::Y } else { -Vec3::Y }, Vec3::Z)
    } else {
        (if n.y >= 0.0 { -Vec3::X } else { Vec3::X }, Vec3::Z)
    };
    [p.dot(r) / scale, -p.dot(u) / scale]
}

fn assert_box_uvs(m: &PolyMesh, scale: f64) {
    for (fi, f) in m.faces.iter().enumerate() {
        assert_eq!(f.uvs.len(), f.verts.len(), "face {fi} has UVs");
        let n = m.face_normal(fi);
        for (k, &vi) in f.verts.iter().enumerate() {
            let e = expected_box_uv(m.verts[vi], n, scale);
            let g = f.uvs[k];
            assert!((g[0] as f64 - e[0]).abs() < 1e-5 && (g[1] as f64 - e[1]).abs() < 1e-5, "face {fi}: {g:?} vs {e:?}");
        }
    }
}

#[test]
fn every_op_runs_and_records() {
    let s = run(
        "a = box(1,1,1) | uv_planar(axis=\"x\", scale=2, faces=top)\n\
         b = cyl(0.5, 2) | uv_tube(z, 1, fit=true, faces=side) | uv_planar(faces=\"top\", origin=(0,0,1))\n\
         c = sphere(1) | uv_sphere(axis=z, origin=(0,0,0))\n\
         d = cyl(0.5, 2) | uv_quads(faces=side, set=1)\n\
         e = box(2,2,2) | uv_box(0.5, fit=false) | uv_transform(tile=(2,1), offset=(0.5,0), rotate=90, faces=front)\n\
         f = box(2,2,2) | uv_box(scale=1, fit=true) | uv_transform(2)",
    );
    let a = s.get_part("a").expect("a");
    assert_eq!(a.faces.iter().filter(|f| !f.uvs.is_empty()).count(), 1);
    let top_lineage = a.faces.iter().find(|f| f.has_tag("top")).expect("top").lineage;
    assert_eq!(a.uv_recipe, vec![UvOp::Planar { axis: 'x', scale: 2.0, fit: false, origin: None, set: 0, faces: UvFaces::Lineage(vec![top_lineage]) }]);
    let t = run("t = box(1,1,1) | uv_box(faces=\"tag:top\")");
    assert_eq!(t.get_part("t").expect("t").uv_recipe[0].faces(), &UvFaces::Tag("top".into()));
    let b = s.get_part("b").expect("b");
    assert_eq!(b.uv_recipe.len(), 2);
    assert!(b.faces.iter().filter(|f| f.has_tag("side")).all(|f| f.uvs.len() == 4));
    let d = s.get_part("d").expect("d");
    assert!(d.faces.iter().all(|f| f.uvs.is_empty()));
    assert!(d.faces.iter().filter(|f| f.has_tag("side")).all(|f| f.uvs1.len() == 4));
    let e = s.get_part("e").expect("e");
    assert_eq!(e.uv_recipe.len(), 2);
    // Geometric selector resolves to lineage ids.
    assert!(matches!(e.uv_recipe[1].faces(), UvFaces::Lineage(ids) if ids.len() == 1));
    let f = s.get_part("f").expect("f");
    for face in &f.faces {
        for uv in &face.uvs {
            assert!((0.0..=2.0).contains(&uv[0]) && (0.0..=2.0).contains(&uv[1]));
        }
    }
    // Functional form.
    let s = run("p = uv_box(box(1,1,1), scale=0.5)");
    assert_eq!(s.get_part("p").expect("p").uv_recipe.len(), 1);
}

#[test]
fn recipe_reapplies_on_boolean_hole_faces() {
    let s = run("p = box(1,1,1) | uv_box(scale=0.5) | cut(cyl(0.2,2))");
    let p = s.get_part("p").expect("p");
    assert_eq!(p.uv_recipe.len(), 1, "cut keeps the recipe");
    assert!(p.faces.iter().any(|f| f.uvs.is_empty()), "boolean rebuilt faces without UVs");
    let ready = uv_ready_mesh(p).into_owned();
    assert_box_uvs(&ready, 0.5);
    // The hole wall faces (normals perpendicular to Z, inside the box) got UVs too.
    let hole = (0..ready.faces.len())
        .filter(|&fi| {
            let c = ready.face_centroid(fi);
            (c.x * c.x + c.y * c.y).sqrt() < 0.25 && ready.face_normal(fi).z.abs() < 0.1
        })
        .count();
    assert!(hole > 4, "hole faces present: {hole}");
    let glb = s.export_mesh_bytes(p, "glb").expect("glb");
    assert!(glb_json(&glb).contains("TEXCOORD_0"));
    let obj = String::from_utf8(s.export_mesh_bytes(p, "obj").expect("obj")).expect("utf8");
    let vts = obj.lines().filter(|l| l.starts_with("vt ")).count();
    let corners: usize = p.faces.iter().map(|f| f.verts.len()).sum();
    assert_eq!(vts, corners, "every OBJ face corner gets a vt after re-apply");

    // Later uv ops refill first, so a transform after a cut covers the new faces too.
    let s = run("p = box(1,1,1) | uv_box(scale=0.5) | cut(cyl(0.2,2)) | uv_transform(tile=2)");
    let p = s.get_part("p").expect("p");
    assert!(p.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert_box_uvs(p, 0.25);
}

#[test]
fn set1_exports_texcoord1() {
    let s = run("p = box(1,1,1) | uv_box(set=1)");
    let p = s.get_part("p").expect("p");
    let j = glb_json(&s.export_mesh_bytes(p, "glb").expect("glb"));
    assert!(j.contains("TEXCOORD_1") && !j.contains("TEXCOORD_0"));
    let s = run("p = box(1,1,1) | uv_box() | uv_planar(set=1)");
    let j = glb_json(&s.export_mesh_bytes(s.get_part("p").expect("p"), "glb").expect("glb"));
    assert!(j.contains("TEXCOORD_0") && j.contains("TEXCOORD_1"));
}

#[test]
fn textured_material_gets_natural_uvs() {
    let dir = std::env::temp_dir().join(format!("forma_uvlang_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let img = dir.join("a.png");
    std::fs::write(&img, render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 128, "iso").expect("png")).expect("write");
    let src = format!("p = cyl(0.5, 2) | mat(\"m\", base={:?})", img.to_string_lossy());
    let s = run(&src);
    let _ = std::fs::remove_dir_all(&dir);
    let p = s.get_part("p").expect("p");
    assert!(p.faces.iter().all(|f| f.uvs.is_empty()), "the part itself is unchanged");
    let ready = uv_ready_mesh(p).into_owned();
    for f in ready.faces.iter().filter(|f| f.has_tag("side")) {
        let span = f.uvs.iter().map(|u| u[0]).fold(f32::MIN, f32::max) - f.uvs.iter().map(|u| u[0]).fold(f32::MAX, f32::min);
        assert!(span > 0.0 && span <= 0.5, "tube-mapped side");
    }
    assert!(glb_json(&s.export_mesh_bytes(p, "glb").expect("glb")).contains("TEXCOORD_0"));
}

#[test]
fn arg_validation() {
    for (src, needle) in [
        ("p = box(1,1,1) | uv_box(scale=0)", "scale"),
        ("p = box(1,1,1) | uv_box(scale=-2)", "scale"),
        ("p = box(1,1,1) | uv_planar(axis=\"w\")", "axis"),
        ("p = box(1,1,1) | uv_box(set=2)", "set"),
        ("p = box(1,1,1) | uv_box(sclae=2)", "did you mean 'scale'"),
        ("p = box(1,1,1) | uv_box(faces=\"nope\")", "matched no faces"),
        ("p = box(1,1,1) | uv_transform(tile=2)", "no selected face has UVs"),
        ("p = box(1,1,1) | uv_box() | uv_transform()", "needs tile="),
        ("p = box(1,1,1) | uv_box() | uv_transform(offset=2)", "offset="),
        ("p = box(1,1,1) | uv_box() | uv_transform(tile=0)", "tile"),
        ("p = box(1,1,1) | uv_sphere(scale=2)", "unknown keyword"),
        ("p = box(1,1,1) | uv_quads(1)", "positional"),
        ("p = box(1,1,1) | uv_box(origin=(1,2))", "3-tuple"),
    ] {
        let e = err(src);
        assert!(e.contains(needle), "{src}: {e}");
    }
    // Fit on a part with zero extent along a projected axis.
    let e = err("p = box(1,1,1) | scale(1,1,0.0000000001) | uv_planar(axis=y, fit=true)");
    assert!(!e.is_empty());
}

#[test]
fn docs_and_grammar_list_the_ops() {
    let uv = spec_topic("uv").expect("uv");
    let tex = spec_topic("texture").expect("texture");
    for op in ["uv_planar", "uv_box", "uv_tube", "uv_sphere", "uv_quads", "uv_transform"] {
        assert!(uv.contains(op), "uv topic documents {op}");
        assert!(SPEC_PIPE_GBNF.contains(&format!("\"{op}\"")), "grammar lists {op}");
    }
    assert!(tex.contains("uv_*"));
}

#[test]
fn untextured_unprojected_output_unchanged_by_recipe_machinery() {
    // A projected part that keeps all its UVs exports exactly its stored UVs (no clone path).
    let s = run("p = box(1,1,1) | uv_box()");
    let p = s.get_part("p").expect("p");
    assert!(matches!(uv_ready_mesh(p), std::borrow::Cow::Borrowed(_)));
}
