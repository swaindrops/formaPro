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
