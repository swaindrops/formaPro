//! Review regressions for recorded UV recipes.
use forma_core::{uv_ready_mesh, Scene, UvFaces, UvOp};
use forma_lang::{eval_script, Dialect};

fn run(src: &str) -> Scene {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{src}: {e}"));
    s
}

/// Lineage ids are per mesh, so the box's `front` face and one of the cylinder's side faces
/// share an id. The recorded projection must not re-apply to the tool's faces after a boolean.
#[test]
fn lineage_recipe_does_not_leak_onto_boolean_tool_faces() {
    for (sel, axis, sign) in [("front", 1, -1.0), ("back", 1, 1.0), ("left", 0, -1.0), ("right", 0, 1.0), ("top", 2, 1.0)] {
        let s = run(&format!("p = box(2,2,2) | uv_box(faces={sel}) | cut(cyl(0.3,3))"));
        let p = s.get_part("p").expect("p");
        assert!(matches!(p.uv_recipe[0].faces(), UvFaces::Lineage(_)), "{sel}");
        let ready = uv_ready_mesh(p).into_owned();
        let mut on_side = 0;
        for (fi, f) in ready.faces.iter().enumerate() {
            let n = ready.face_normal(fi).to_array();
            let c = ready.face_centroid(fi).to_array();
            let selected_side = n[axis] * sign > 0.999 && c[axis] * sign > 0.99;
            assert_eq!(!f.uvs.is_empty(), selected_side, "{sel}: face {fi} normal {n:?} tags {:?}", f.tags);
            on_side += usize::from(selected_side);
        }
        assert!(on_side > 0, "{sel}");
    }
    // Union: each operand's `faces=` projection stays on its own faces.
    let s = run("t = box(1,1,1) | uv_planar(faces=top) | move(0.5,0.5,1)\np = box(2,2,2) | uv_box(faces=front) | add(t)");
    let p = s.get_part("p").expect("p");
    assert_eq!(p.uv_recipe.len(), 2);
    let ready = uv_ready_mesh(p).into_owned();
    for (fi, f) in ready.faces.iter().enumerate() {
        let n = ready.face_normal(fi);
        let c = ready.face_centroid(fi);
        let want = (n.y < -0.9 && c.y < -0.99) || (n.z > 0.9 && c.z > 1.49);
        assert_eq!(!f.uvs.is_empty(), want, "union: face {fi} n={n:?} c={c:?}");
    }
}
/// `add(tool)` keeps the part's own recorded projections as well as the tool's, each scoped
/// to the faces of the operand it was recorded on.
#[test]
fn union_keeps_both_recipes_scoped_to_their_operand() {
    let s = run("t = box(1,1,1) | uv_planar() | move(0.5,0.5,1)\np = box(2,2,2) | uv_box(scale=0.5) | add(t)");
    let p = s.get_part("p").expect("p");
    assert_eq!(p.uv_recipe.len(), 2, "{:?}", p.uv_recipe);
    assert!(matches!(p.uv_recipe[0], UvOp::Box { .. }) && matches!(p.uv_recipe[1], UvOp::Planar { .. }));
    let ready = uv_ready_mesh(p).into_owned();
    assert!(ready.faces.iter().all(|f| f.uvs.len() == f.verts.len()), "every face is covered by one of the recipes");
    // The part's side faces keep the box projection (2 repeats per unit), not the tool's planar one.
    let fi = (0..ready.faces.len()).find(|&fi| ready.face_normal(fi).y < -0.99 && ready.face_centroid(fi).y < -0.99).expect("front");
    let us: Vec<f32> = ready.faces[fi].uvs.iter().map(|u| u[1]).collect();
    let span = us.iter().copied().fold(f32::MIN, f32::max) - us.iter().copied().fold(f32::MAX, f32::min);
    assert!(span > 0.5, "front face v span {span} comes from the box projection");

    // A tool recipe does not spill onto a part that recorded none.
    let s = run("t = box(1,1,1) | uv_planar() | move(0,0,1)\np = box(2,2,2) | add(t)");
    let ready = uv_ready_mesh(s.get_part("p").expect("p")).into_owned();
    for (fi, f) in ready.faces.iter().enumerate() {
        let c = ready.face_centroid(fi);
        if c.z < 0.99 {
            assert!(f.uvs.is_empty(), "part face {fi} at {c:?} must stay without UVs");
        }
    }
    assert!(ready.faces.iter().any(|f| !f.uvs.is_empty()));
}

fn temp_png(tag: &str) -> (std::path::PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("forma_uv_review_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let img = dir.join("a.png");
    std::fs::write(&img, forma_core::decode::encode_png_rgba(2, 2, &[255u8; 16])).expect("png");
    let quoted = format!("{:?}", img.to_string_lossy());
    (dir, quoted)
}

/// `uv_transform` on a textured part that was never projected works on its natural UVs, and
/// faces rebuilt by a later boolean end up transformed the same way.
#[test]
fn uv_transform_works_on_natural_uvs_and_survives_a_boolean() {
    let (dir, img) = temp_png("xf");
    let plain = run(&format!("p = box(2,2,2) | mat(\"m\", base={img}) | cut(cyl(0.3,3))"));
    let tiled = run(&format!("p = box(2,2,2) | mat(\"m\", base={img}) | uv_transform(tile=2, offset=(0.25,0)) | cut(cyl(0.3,3))"));
    let direct = run(&format!("p = box(2,2,2) | mat(\"m\", base={img}) | uv_transform(tile=2, offset=(0.25,0))"));
    let _ = std::fs::remove_dir_all(&dir);

    let d = direct.get_part("p").expect("p");
    assert!(d.faces.iter().all(|f| f.uvs.len() == f.verts.len()), "natural UVs were materialized and transformed");

    let a = uv_ready_mesh(plain.get_part("p").expect("p")).into_owned();
    let b = uv_ready_mesh(tiled.get_part("p").expect("p")).into_owned();
    assert_eq!(a.faces.len(), b.faces.len());
    for (fi, (fa, fb)) in a.faces.iter().zip(&b.faces).enumerate() {
        assert_eq!(fa.uvs.len(), fa.verts.len());
        assert_eq!(fb.uvs.len(), fb.verts.len(), "face {fi} has UVs");
        for (ua, ub) in fa.uvs.iter().zip(&fb.uvs) {
            let want = [ua[0] * 2.0 + 0.25, ua[1] * 2.0];
            assert!((ub[0] - want[0]).abs() < 1e-4 && (ub[1] - want[1]).abs() < 1e-4, "face {fi} tags {:?}: {ub:?} vs {want:?}", fa.tags);
        }
    }

    // Untextured parts have no natural UVs: still an error.
    let mut s = Scene::new();
    let err = eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | uv_transform(tile=2)").expect_err("untextured");
    assert!(err.contains("no selected face has UVs"), "{err}");
}

#[test]
fn mat_rejects_degenerate_texture_numbers() {
    let (dir, img) = temp_png("num");
    let fail = |args: &str| -> String {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"m\", normal={img}, {args})")).expect_err(args)
    };
    assert!(fail("tile=0").contains("tile must be non-zero"));
    assert!(fail("tile=(2,0)").contains("tile must be non-zero"));
    assert!(fail("normal_scale=1e400").contains("normal_scale must be finite"));
    assert!(fail("tile=1e39").contains("must be finite"));
    let _ = std::fs::remove_dir_all(&dir);
}
