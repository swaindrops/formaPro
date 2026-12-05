//! `mat(...)` texture keywords end to end: language -> material -> export.
use forma_core::render::render_view_png_bytes;
use forma_core::{primitives::make_box, Scene, Wrap};
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};

fn png(extra: usize) -> Vec<u8> {
    render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 128 + extra, "iso").expect("png")
}

struct TmpDir(std::path::PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("forma_texlang_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("mkdir");
        Self(d)
    }
    fn file(&self, name: &str, bytes: &[u8]) -> String {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write");
        p.to_string_lossy().into_owned()
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// GLB JSON chunk as text (forma-lang has no serde_json dependency).
fn glb_json(bytes: &[u8]) -> String {
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    String::from_utf8(bytes[20..20 + jlen].to_vec()).expect("utf8")
}

#[test]
fn mat_with_png_maps_exports_textured_glb() {
    let tmp = TmpDir::new("glb");
    let albedo = tmp.file("albedo.png", &png(0));
    let orm = tmp.file("orm.png", &png(8));
    let mut s = Scene::new();
    let src = format!(
        "p = box(1,1,1) | unwrap() | mat(\"wood\", base={albedo:?}, orm={orm:?}, normal={albedo:?}, normal_scale=0.5, \
         ao_strength=0.8, tile=(2,3), offset=(0.5,0), rotate=90, wrap=\"mirror\", filter=\"nearest\")"
    );
    eval_script(&mut s, Dialect::Pipe, &src).expect("eval");
    let mesh = s.get_part("p").expect("part");
    let mat = mesh.materials.last().expect("mat");
    let base = mat.base_color_tex.as_ref().expect("base");
    assert_eq!(base.image.name, "albedo");
    assert_eq!(base.wrap_s, Wrap::Mirror);
    let x = base.transform.expect("transform");
    assert_eq!(x.scale, [2.0, 3.0]);
    assert_eq!(x.offset, [0.5, 0.0]);
    assert!((x.rotation - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    assert_eq!(mat.metallic_roughness_tex, mat.occlusion_tex, "orm= fills both slots");
    assert_eq!(mat.color, [1.0, 1.0, 1.0, 1.0], "base map defaults color to white");
    assert_eq!((mat.metallic, mat.roughness), (1.0, 1.0));
    assert_eq!(mat.normal_scale, 0.5);
    assert!((mat.occlusion_strength - 0.8).abs() < 1e-6);

    let j = glb_json(&s.export_part_glb_bytes(Some("p")).expect("glb"));
    assert_eq!(j.matches("\"mimeType\":\"image/png\"").count(), 2, "{j}");
    assert_eq!(j.matches("\"source\":").count(), 2, "two textures (albedo, orm)");
    assert!(j.contains("\"extensionsUsed\":[\"KHR_texture_transform\"]"), "{j}");
    assert!(j.contains("\"normalTexture\":{") && j.contains("\"occlusionTexture\":{"));
    let scene = glb_json(&s.export_scene_glb_bytes(true).expect("scene glb"));
    assert_eq!(scene.matches("\"mimeType\":\"image/png\"").count(), 2);

    // Observations never include image payloads.
    let obs = eval_script(&mut s, Dialect::Pipe, "q = box(1,1,1)").expect("eval");
    let text = format!("{obs:?}");
    assert!(!text.contains("PNG") && text.len() < 4000);
}

#[test]
fn mat_texture_keywords_validate() {
    let tmp = TmpDir::new("kw");
    let albedo = tmp.file("a.png", &png(0));
    let mut s = Scene::new();
    let err = eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", bse={albedo:?})")).unwrap_err();
    assert!(err.contains("unknown keyword argument 'bse'"), "{err}");
    let err = eval_script(&mut s, Dialect::Pipe, "p = box(1,1,1) | mat(\"w\", tile=2)").unwrap_err();
    assert!(err.contains("needs an image map"), "{err}");
    let err = eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={albedo:?}, wrap=\"tile\")")).unwrap_err();
    assert!(err.contains("repeat|clamp|mirror"), "{err}");
    let err = eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={albedo:?}, uv=2)")).unwrap_err();
    assert!(err.contains("use 0 or 1"), "{err}");
    let txt = tmp.file("notes.txt", b"hello");
    let err = eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={txt:?})")).unwrap_err();
    assert!(err.contains(".png"), "{err}");
    let fake = tmp.file("fake.png", b"not a png");
    let err = eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={fake:?})")).unwrap_err();
    assert!(err.contains("unsupported image format"), "{err}");
    // Single scalar tile and uv=1.
    eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={albedo:?}, tile=4, uv=1)")).expect("ok");
    let m = s.get_part("p").expect("p");
    let t = m.materials.last().and_then(|m| m.base_color_tex.as_ref()).expect("tex");
    assert_eq!((t.tex_coord, t.transform.map(|x| x.scale)), (1, Some([4.0, 4.0])));
}

#[test]
fn mat_image_paths_follow_the_load_guard_and_assets() {
    let allowed = TmpDir::new("allowed");
    let outside = TmpDir::new("outside");
    let inside_png = allowed.file("in.png", &png(0));
    let outside_png = outside.file("out.png", &png(0));

    let mut s = Scene::new();
    s.fs_import_root = Some(allowed.0.clone());
    eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={inside_png:?})")).expect("inside");
    let err = eval_script(&mut s, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={outside_png:?})")).unwrap_err();
    assert!(err.contains("escapes allowed directory"), "{err}");

    // Sandboxed (WASM/server) sessions resolve uploaded assets only.
    let mut sb = Scene::new();
    sb.allow_fs_import = false;
    let err = eval_script(&mut sb, Dialect::Pipe, &format!("p = box(1,1,1) | mat(\"w\", base={inside_png:?})")).unwrap_err();
    assert!(err.contains("filesystem import disabled"), "{err}");
    sb.insert_asset("albedo.png", png(4));
    eval_script(&mut sb, Dialect::Pipe, "p = box(1,1,1) | mat(\"w\", base=\"albedo.png\")").expect("asset");
    let m = sb.get_part("p").expect("p");
    assert!(m.materials.last().is_some_and(|m| m.base_color_tex.is_some()));
}

#[test]
fn texture_topic_is_on_demand_only() {
    let topic = spec_topic("texture").expect("topic");
    assert!(topic.contains("base=") && topic.contains("orm=") && topic.contains("tile="));
    assert!(!SPEC_PIPE.contains("orm="), "base spec must not grow");
    assert!(spec_topic("nope").unwrap_err().contains("texture"));
}
