//! USD import from scripts: `load()` (merged, textured), `load_scene()` (one part per Mesh),
//! in-memory assets, unit conversion and import notes in the observation.
use forma_core::render::render_view_png_bytes;
use forma_core::{primitives::make_box, Scene};
use forma_lang::{eval_script, Dialect};

fn tmp(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("forma_usdimp_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn script(dir: &std::path::Path) -> String {
    let albedo = dir.join("albedo.png");
    let png = render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 32, "iso").expect("png");
    std::fs::write(&albedo, png).expect("write");
    format!(
        "units(\"mm\")\np = box(10, 20, 30) | mat(\"wood\", base={:?}, tile=(2,2))\nq = cyl(5, 10, at=(40,0,0)) | mat(\"steel\", color=(0.5,0.6,0.7), metallic=0.9)",
        albedo.to_string_lossy()
    )
}

#[test]
fn load_usdz_merges_meshes_with_textures_and_units() {
    let dir = tmp("lang");
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, &script(&dir)).expect("build");
    let out = dir.join("scene.usdz");
    s.export_scene_path(&out).expect("export");

    // Same unit: positions come back exactly.
    let mut t = Scene::new();
    let src = format!("units(\"mm\")\nm = load({:?})", out.to_string_lossy());
    let obs = eval_script(&mut t, Dialect::Pipe, &src).expect("load usdz");
    let m = t.get_part("m").expect("m");
    assert_eq!(m.faces.len(), s.get_part("p").unwrap().faces.len() + s.get_part("q").unwrap().faces.len());
    let wood = m.materials.iter().find(|x| x.name == "wood").expect("wood");
    let tex = wood.base_color_tex.as_ref().expect("texture loaded from the package");
    assert!(tex.transform.is_some());
    assert!(m.materials.iter().any(|x| x.name == "steel" && (x.metallic - 0.9).abs() < 1e-6));
    let bb = m.aabb();
    assert!((bb.max.x - 45.0).abs() < 1e-4 && (bb.min.z + 15.0).abs() < 1e-4, "{bb:?}");
    assert!(!obs.text.contains("usd import:"), "{}", obs.text);

    // Metre scene: coordinates converted from the file's metersPerUnit.
    let mut u = Scene::new();
    eval_script(&mut u, Dialect::Pipe, &format!("m = load({:?})", out.to_string_lossy())).expect("load");
    let bb = u.get_part("m").unwrap().aabb();
    assert!((bb.max.x - 0.045).abs() < 1e-7, "{bb:?}");

    // load_scene keeps one part per Mesh, named after the source parts.
    let mut v = Scene::new();
    eval_script(&mut v, Dialect::Pipe, &format!("units(\"mm\")\nload_scene({:?})", out.to_string_lossy())).expect("load_scene");
    assert_eq!(v.part_names(), vec!["p".to_string(), "q".to_string()]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn load_usda_from_asset_registry_reports_notes() {
    let usda = "#usda 1.0\n(\n metersPerUnit = 1\n upAxis = \"Z\"\n)\ndef Xform \"w\" {\n def Camera \"cam\" {}\n \
                def Mesh \"tri\" {\n  point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]\n  int[] faceVertexCounts = [3]\n  int[] faceVertexIndices = [0, 1, 2]\n }\n}\n";
    let mut s = Scene::new();
    s.allow_fs_import = false;
    s.insert_asset("model.usda", usda.as_bytes().to_vec());
    s.insert_asset("noext", usda.as_bytes().to_vec());
    let obs = eval_script(&mut s, Dialect::Pipe, "a = load(\"model.usda\")\nb = load(\"noext\")").expect("load");
    assert_eq!(s.get_part("a").unwrap().faces.len(), 1);
    assert_eq!(s.get_part("b").unwrap().faces.len(), 1);
    assert!(obs.text.contains("query: usd import: skipped 1 Camera prim(s): /w/cam"), "{}", obs.text);
    // Sandboxed filesystem access is still refused for paths.
    let e = eval_script(&mut s, Dialect::Pipe, "c = load(\"/tmp/x.usda\")").unwrap_err();
    assert!(e.contains("filesystem import disabled"), "{e}");
}

#[test]
fn load_usda_respects_import_root() {
    let dir = tmp("root");
    let inside = dir.join("in");
    std::fs::create_dir_all(&inside).expect("mkdir");
    let usda = "#usda 1.0\n(\n metersPerUnit = 1\n upAxis = \"Z\"\n)\ndef Mesh \"tri\" {\n point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 2]\n}\n";
    std::fs::write(dir.join("outside.usda"), usda).expect("write");
    std::fs::write(inside.join("ok.usda"), usda).expect("write");
    let mut s = Scene::new();
    s.fs_import_root = Some(inside.clone());
    eval_script(&mut s, Dialect::Pipe, &format!("a = load({:?})", inside.join("ok.usda").to_string_lossy())).expect("inside");
    let e = eval_script(&mut s, Dialect::Pipe, &format!("b = load({:?})", dir.join("outside.usda").to_string_lossy())).unwrap_err();
    assert!(e.contains("escapes allowed directory"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
