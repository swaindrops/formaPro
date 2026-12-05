//! USD export from scripts: single part, scene, units, textures, up axis.
use forma_core::render::render_view_png_bytes;
use forma_core::usd::UsdzArchive;
use forma_core::{primitives::make_box, Scene};
use forma_lang::{eval_script, Dialect};

fn build(src: &str) -> Scene {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("script failed: {e}"));
    s
}

fn text(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes).expect("utf8")
}

#[test]
fn single_part_usda_from_script() {
    let s = build("units(\"mm\")\nb = box(10, 20, 30) | mat(\"red\", color=(1,0,0))");
    let mesh = s.merged_mesh(None).expect("mesh");
    let t = text(s.export_mesh_bytes(&mesh, "usda").expect("usda"));
    assert!(t.contains("metersPerUnit = 0.001\n"));
    assert!(t.contains("upAxis = \"Y\""));
    assert!(t.contains("float3[] extent = [(-5, -15, -10), (5, 15, 10)]"));
    assert!(t.contains("color3f inputs:diffuseColor = (1, 0, 0)"));
    let crate_bytes = s.export_mesh_bytes(&mesh, "usdc").expect("usdc");
    assert!(crate_bytes.starts_with(b"PXR-USDC"));
    let layer = forma_core::usd::read_usdc(&crate_bytes).expect("read usdc");
    assert_eq!(forma_core::usd::usda_write::write_usda(&layer).expect("usda"), t);
}

#[test]
fn scene_usdz_with_up_z_and_instances() {
    let mut s = build(
        "a = box(1, 1, 1) | mat(\"red\", color=(1,0,0))\n\
         b = cyl(0.5, 2, at=(3,0,0)) | mat(\"blue\", color=(0,0,1))\n\
         inst(a, at=[(0,4,0)], rot=[(0,0,90)])",
    );
    s.usd_up_z = true;
    let z = s.export_scene_bytes("usdz").expect("usdz");
    let arc = UsdzArchive::open(&z).expect("open");
    arc.check_alignment().expect("aligned");
    arc.verify_crc().expect("crc");
    let crate_layer = forma_core::usd::read_usdc(arc.data(arc.first().expect("first"))).expect("usdc layer");
    let layer = forma_core::usd::usda_write::write_usda(&crate_layer).expect("usda");
    assert!(layer.contains("upAxis = \"Z\""));
    assert_eq!(layer.matches("def Mesh \"mesh\"").count(), 3);
    assert_eq!(layer.matches("def Material ").count(), 2);
    assert!(layer.contains("( (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (0, 4, 0, 1) )"), "{layer}");
}

#[test]
fn textured_scene_usda_file_writes_textures() {
    let dir = std::env::temp_dir().join(format!("forma_usdlang_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let png = render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 64, "iso").expect("png");
    let albedo = dir.join("albedo.png");
    std::fs::write(&albedo, &png).expect("write");
    let s = build(&format!(
        "p = box(1,1,1) | mat(\"wood\", base={:?}, tile=(2,2))\nq = box(1,1,1, at=(2,0,0))",
        albedo.to_string_lossy()
    ));
    let out = dir.join("scene.usda");
    s.export_scene_path(&out).expect("export");
    let t = std::fs::read_to_string(&out).expect("read");
    assert!(t.contains("asset inputs:file = @scene_textures/albedo.png@"));
    assert!(t.contains("texCoord2f[] primvars:st"));
    assert!(t.contains("UsdTransform2d"));
    assert_eq!(std::fs::read(dir.join("scene_textures/albedo.png")).expect("tex"), png);
    // Single-part path export names the root after the part.
    let single = dir.join("one.usdz");
    s.export(&single, Some("p")).expect("export part");
    let z = std::fs::read(&single).expect("read");
    let arc = UsdzArchive::open(&z).expect("open");
    assert_eq!(arc.first().expect("first").name, "one.usdc");
    assert!(arc.get("textures/albedo.png").is_some());
    let crate_layer = forma_core::usd::read_usdc(arc.data(arc.first().expect("first"))).expect("usdc layer");
    let layer = forma_core::usd::usda_write::write_usda(&crate_layer).expect("usda");
    assert!(layer.contains("def Xform \"p\""));
    let _ = std::fs::remove_dir_all(&dir);
}
