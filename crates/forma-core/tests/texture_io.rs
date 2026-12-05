//! Phase 1 texture mapping: GLB/OBJ export, GLB import and round trips.
use forma_core::export::{write_glb_bytes, write_obj, write_obj_bytes};
use forma_core::import::{import_mesh, read_glb_bytes, read_glb_parts};
use forma_core::primitives::make_box;
use forma_core::render::render_view_png_bytes;
use forma_core::{Filter, ImageRef, Material, PolyMesh, Scene, TexTransform, TextureRef, UvFaces, UvOp, Wrap};
use serde_json::Value;

fn png(size: usize) -> Vec<u8> {
    render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 128 + size, "iso").expect("png")
}

fn image(name: &str, size: usize) -> ImageRef {
    ImageRef::from_bytes(name, png(size)).expect("image")
}

/// Box with planar UVs (x, y) on every corner.
fn uv_box() -> PolyMesh {
    let mut m = make_box(2.0, 1.0, 1.0, 1);
    for fi in 0..m.faces.len() {
        let uvs = m.faces[fi].verts.iter().map(|&v| [m.verts[v].x as f32, m.verts[v].y as f32]).collect();
        m.faces[fi].uvs = uvs;
    }
    m
}

fn textured_material(a: &ImageRef, b: &ImageRef) -> Material {
    let mut normal = TextureRef::new(a.clone());
    normal.wrap_s = Wrap::Clamp;
    normal.wrap_t = Wrap::Mirror;
    normal.filter = Filter::Nearest;
    Material {
        name: "wood".into(),
        color: [1.0, 1.0, 1.0, 1.0],
        base_color_tex: Some(TextureRef::new(a.clone())),
        metallic_roughness_tex: Some(TextureRef::new(b.clone())),
        occlusion_tex: Some(TextureRef::new(b.clone())),
        occlusion_strength: 0.5,
        normal_tex: Some(normal),
        normal_scale: 0.75,
        ..Default::default()
    }
}

struct Glb {
    json: Value,
    bin: Vec<u8>,
}

fn parse_glb(bytes: &[u8]) -> Glb {
    let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as usize;
    assert_eq!(u32_at(8), bytes.len(), "GLB total length");
    let jlen = u32_at(12);
    assert_eq!(jlen % 4, 0);
    let json: Value = serde_json::from_slice(&bytes[20..20 + jlen]).expect("json");
    let boff = 20 + jlen;
    let blen = u32_at(boff);
    assert_eq!(blen % 4, 0, "BIN chunk aligned");
    assert_eq!(boff + 8 + blen, bytes.len());
    assert_eq!(json["buffers"][0]["byteLength"].as_u64(), Some(blen as u64));
    Glb { json, bin: bytes[boff + 8..].to_vec() }
}

fn check_views(g: &Glb) {
    for bv in g.json["bufferViews"].as_array().expect("views") {
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = bv["byteLength"].as_u64().expect("len") as usize;
        assert_eq!(off % 4, 0, "bufferView offset aligned: {bv}");
        assert!(off + len <= g.bin.len());
    }
}

fn image_bytes(g: &Glb, i: usize) -> Vec<u8> {
    let bv = &g.json["bufferViews"][g.json["images"][i]["bufferView"].as_u64().expect("bv") as usize];
    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = bv["byteLength"].as_u64().expect("len") as usize;
    g.bin[off..off + len].to_vec()
}

#[test]
fn textured_glb_has_images_samplers_textures_and_slots() {
    let a = image("albedo.png", 8);
    let b = image("orm.png", 12);
    let mut m = uv_box();
    m.assign_material(textured_material(&a, &b), None);
    let g = parse_glb(&write_glb_bytes(&m, true).expect("glb"));
    check_views(&g);
    let j = &g.json;

    let images = j["images"].as_array().expect("images");
    assert_eq!(images.len(), 2, "deduped by hash");
    assert_eq!(images[0]["mimeType"], "image/png");
    assert_eq!(images[0]["name"], "albedo");
    assert_eq!(image_bytes(&g, 0), *a.bytes);
    assert_eq!(image_bytes(&g, 1), *b.bytes);
    assert_eq!(j["samplers"].as_array().expect("samplers").len(), 2);
    assert_eq!(j["samplers"][1], serde_json::json!({"magFilter":9728,"minFilter":9728,"wrapS":33071,"wrapT":33648}));
    assert_eq!(j["textures"].as_array().expect("textures").len(), 3);

    let mat = &j["materials"][0];
    let pbr = &mat["pbrMetallicRoughness"];
    assert_eq!(pbr["baseColorTexture"]["index"], 0);
    assert_eq!(pbr["metallicRoughnessTexture"]["index"], 1);
    assert_eq!(mat["occlusionTexture"]["index"], 1);
    assert_eq!(mat["occlusionTexture"]["strength"], 0.5);
    assert_eq!(mat["normalTexture"]["index"], 2);
    assert_eq!(mat["normalTexture"]["scale"], 0.75);
    assert!(pbr["baseColorTexture"].get("texCoord").is_none());
    assert!(j.get("extensionsUsed").is_none(), "no transform -> no KHR_texture_transform");

    let prim = &j["meshes"][0]["primitives"][0];
    let pos = prim["attributes"]["POSITION"].as_u64().expect("pos") as usize;
    let uv = prim["attributes"]["TEXCOORD_0"].as_u64().expect("uv0") as usize;
    assert_eq!(j["accessors"][pos]["count"], j["accessors"][uv]["count"]);
    assert!(prim["attributes"].get("TEXCOORD_1").is_none());
}

#[test]
fn texture_transform_and_uv1_only_when_set() {
    let a = image("a.png", 8);
    let mut tex = TextureRef::new(a);
    tex.transform = Some(TexTransform { offset: [0.25, 0.5], rotation: 0.3, scale: [2.0, 3.0] });
    tex.tex_coord = 1;
    let mut m = uv_box();
    for f in &mut m.faces {
        f.uvs1 = f.uvs.iter().map(|uv| [uv[0] * 0.5, uv[1] * 0.5]).collect();
    }
    m.assign_material(Material { base_color_tex: Some(tex), ..Default::default() }, None);
    for bytes in [
        write_glb_bytes(&m, true).expect("glb"),
        {
            let mut s = Scene::new();
            s.set_part("p", m.clone()).expect("part");
            s.export_scene_glb_bytes(true).expect("scene")
        },
    ] {
        let g = parse_glb(&bytes);
        check_views(&g);
        let j = &g.json;
        assert_eq!(j["extensionsUsed"], serde_json::json!(["KHR_texture_transform"]));
        assert!(j.get("extensionsRequired").is_none());
        let info = &j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"];
        assert_eq!(info["texCoord"], 1);
        let x = &info["extensions"]["KHR_texture_transform"];
        assert_eq!(x["offset"], serde_json::json!([0.25, 0.5]));
        assert_eq!(x["scale"], serde_json::json!([2.0, 3.0]));
        let prim = &j["meshes"][0]["primitives"][0];
        let pos = prim["attributes"]["POSITION"].as_u64().expect("pos") as usize;
        let uv1 = prim["attributes"]["TEXCOORD_1"].as_u64().expect("uv1") as usize;
        assert_eq!(j["accessors"][pos]["count"], j["accessors"][uv1]["count"]);
    }
}

#[test]
fn textured_material_without_uvs_gets_box_projection() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    m.assign_material(Material { base_color_tex: Some(TextureRef::new(image("a.png", 8))), ..Default::default() }, None);
    let g = parse_glb(&write_glb_bytes(&m, true).expect("glb"));
    assert!(g.json["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some());
    let obj = String::from_utf8(write_obj_bytes(&m).expect("obj")).expect("utf8");
    assert!(obj.contains("\nvt "));
}

fn json_without_buffers(j: &Value) -> Value {
    let mut out = serde_json::Map::new();
    for k in ["materials", "images", "samplers", "textures", "extensionsUsed"] {
        if let Some(v) = j.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    let mut v = Value::Object(out);
    if let Some(images) = v.get_mut("images").and_then(Value::as_array_mut) {
        for img in images {
            img.as_object_mut().expect("obj").remove("bufferView");
        }
    }
    v
}

#[test]
fn glb_round_trip_is_lossless() {
    let a = image("albedo.png", 8);
    let b = image("orm.png", 12);
    let mut m = uv_box();
    for f in &mut m.faces {
        f.uvs1 = f.uvs.iter().map(|uv| [uv[1], uv[0]]).collect();
    }
    let mut mat = textured_material(&a, &b);
    if let Some(t) = mat.base_color_tex.as_mut() {
        t.transform = Some(TexTransform { offset: [0.1, 0.2], rotation: 0.7, scale: [3.0, 0.5] });
    }
    mat.emissive = [1.0, 0.5, 0.0];
    mat.emissive_tex = Some(TextureRef { tex_coord: 1, ..TextureRef::new(a.clone()) });
    m.assign_material(mat.clone(), None);

    let e1 = write_glb_bytes(&m, true).expect("e1");
    let m2 = read_glb_bytes(&e1).expect("import");
    assert_eq!(m2.materials.len(), 1);
    let got = &m2.materials[0];
    assert_eq!(got.base_color_tex, mat.base_color_tex);
    assert_eq!(got.normal_tex, mat.normal_tex);
    assert_eq!(got.metallic_roughness_tex, mat.metallic_roughness_tex);
    assert_eq!(got.occlusion_tex, mat.occlusion_tex);
    assert_eq!(got.emissive_tex, mat.emissive_tex);
    assert_eq!(got.normal_scale, mat.normal_scale);
    assert_eq!(got.occlusion_strength, mat.occlusion_strength);
    assert_eq!(got.base_color_tex.as_ref().map(|t| t.image.bytes.as_slice()), Some(a.bytes.as_slice()));
    assert!(m2.faces.iter().all(|f| f.uvs.len() == 3 && f.uvs1.len() == 3));
    // Imported UVs follow the positions they were exported with: u = x (metres), v1 = u0 swapped.
    for f in &m2.faces {
        for (k, &v) in f.verts.iter().enumerate() {
            assert!((f.uvs[k][0] as f64 - m2.verts[v].x).abs() < 1e-5);
            assert_eq!(f.uvs1[k], [f.uvs[k][1], f.uvs[k][0]]);
        }
    }

    let e2 = write_glb_bytes(&m2, true).expect("e2");
    let e3 = write_glb_bytes(&read_glb_bytes(&e2).expect("import 2"), true).expect("e3");
    assert_eq!(e2, e3, "load then export is a fixed point");
    let (g1, g2) = (parse_glb(&e1), parse_glb(&e2));
    assert_eq!(json_without_buffers(&g1.json), json_without_buffers(&g2.json));
    for i in 0..2 {
        assert_eq!(image_bytes(&g1, i), image_bytes(&g2, i));
    }
}

#[test]
fn scene_glb_round_trip_dedups_shared_images() {
    let a = image("shared.png", 8);
    let mut s = Scene::new();
    let mut p1 = uv_box();
    p1.assign_material(Material { name: "a".into(), base_color_tex: Some(TextureRef::new(a.clone())), ..Default::default() }, None);
    let mut p2 = make_box(1.0, 1.0, 1.0, 1);
    p2.translate(forma_core::math::Vec3::new(5.0, 0.0, 0.0));
    p2.assign_material(Material { name: "b".into(), normal_tex: Some(TextureRef::new(a.clone())), ..Default::default() }, None);
    s.set_part("one", p1).expect("p1");
    s.set_part("two", p2).expect("p2");
    let bytes = s.export_scene_glb_bytes(true).expect("scene");
    let g = parse_glb(&bytes);
    check_views(&g);
    assert_eq!(g.json["images"].as_array().expect("images").len(), 1);
    assert_eq!(g.json["materials"].as_array().expect("mats").len(), 2);
    assert_eq!(image_bytes(&g, 0), *a.bytes);

    let parts = read_glb_parts(&bytes, None).expect("parts");
    assert_eq!(parts.len(), 2);
    let one = &parts.iter().find(|(n, _)| n == "one").expect("one").1;
    assert_eq!(one.materials[0].base_color_tex.as_ref().map(|t| t.image.hash), Some(a.hash));
}

fn b64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                s.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// Re-pack a GLB with `images[0]` replaced by `image` (JSON-only change, BIN kept).
fn with_image_entry(glb: &[u8], image: Value) -> Vec<u8> {
    let g = parse_glb(glb);
    let mut j = g.json.clone();
    j["images"][0] = image;
    let mut json = j.to_string().into_bytes();
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + g.bin.len();
    let mut out = Vec::new();
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&(g.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&g.bin);
    out
}

#[test]
fn glb_import_data_uri_and_external_uri() {
    let a = image("tex.png", 8);
    let mut m = uv_box();
    m.assign_material(Material { base_color_tex: Some(TextureRef::new(a.clone())), ..Default::default() }, None);
    let glb = write_glb_bytes(&m, true).expect("glb");

    let data = with_image_entry(&glb, serde_json::json!({"uri": format!("data:image/png;base64,{}", b64(&a.bytes)), "name": "tex"}));
    let got = read_glb_bytes(&data).expect("data uri");
    assert_eq!(got.materials[0].base_color_tex.as_ref().map(|t| t.image.hash), Some(a.hash));

    let dir = std::env::temp_dir().join(format!("forma_tex_uri_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("maps")).expect("mkdir");
    std::fs::write(dir.join("maps").join("my tex.png"), &*a.bytes).expect("png");
    std::fs::write(dir.join("secret.png"), &*a.bytes).expect("png");

    let ext = with_image_entry(&glb, serde_json::json!({"uri": "maps/my%20tex.png"}));
    std::fs::write(dir.join("maps").join("model.glb"), &ext).expect("glb");
    std::fs::write(dir.join("ext.glb"), &ext).expect("glb");
    let from_file = import_mesh(&dir.join("ext.glb")).expect("import");
    assert_eq!(from_file.materials[0].base_color_tex.as_ref().map(|t| t.image.hash), Some(a.hash));
    // Without a base path the external image cannot be resolved: geometry still loads.
    let from_bytes = read_glb_bytes(&ext).expect("bytes import");
    assert!(from_bytes.materials[0].base_color_tex.is_none());
    assert!(!from_bytes.faces.is_empty());

    // Parent-directory escapes are refused.
    let escape = with_image_entry(&glb, serde_json::json!({"uri": "../secret.png"}));
    std::fs::write(dir.join("maps").join("escape.glb"), &escape).expect("glb");
    let esc = import_mesh(&dir.join("maps").join("escape.glb")).expect("import");
    assert!(esc.materials[0].base_color_tex.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn obj_export_writes_vt_mtl_and_images() {
    let a = image("Albedo Map.png", 8);
    let b = image("orm.png", 12);
    let mut m = uv_box();
    let mut mat = textured_material(&a, &b);
    if let Some(t) = mat.base_color_tex.as_mut() {
        t.transform = Some(TexTransform { offset: [0.25, 0.25], rotation: 0.0, scale: [2.0, 2.0] });
    }
    m.assign_material(mat, None);

    let bytes = String::from_utf8(write_obj_bytes(&m).expect("obj")).expect("utf8");
    assert!(!bytes.contains("mtllib"), "byte export has no MTL");
    let first_face = m.faces[0].clone();
    let uv = first_face.uvs[0];
    assert!(bytes.contains(&format!("vt {:.6} {:.6}\n", uv[0], 1.0 - uv[1])), "vt uses 1 - v");
    assert!(bytes.lines().any(|l| l.starts_with("f ") && l.contains('/')));

    let dir = std::env::temp_dir().join(format!("forma_tex_obj_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    write_obj(&m, &dir.join("crate.obj")).expect("write");
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .expect("ls")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert_eq!(files, ["crate.mtl", "crate.obj", "crate_Albedo_Map.png", "crate_orm.png"]);
    let obj = std::fs::read_to_string(dir.join("crate.obj")).expect("obj");
    assert!(obj.contains("mtllib crate.mtl\n"));
    assert!(obj.contains("usemtl wood\n"));
    let mtl = std::fs::read_to_string(dir.join("crate.mtl")).expect("mtl");
    for needle in [
        "newmtl wood",
        "map_Kd -o 0.250000 -1.250000 0 -s 2.000000 2.000000 1 crate_Albedo_Map.png",
        "map_Pr -imfchan g crate_orm.png",
        "map_Pm -imfchan b crate_orm.png",
        "map_Bump -bm 0.750000 -clamp on crate_Albedo_Map.png",
        "map_Ka -imfchan r crate_orm.png",
        "Pr 0.550000",
    ] {
        assert!(mtl.contains(needle), "missing '{needle}' in:\n{mtl}");
    }
    assert_eq!(std::fs::read(dir.join("crate_orm.png")).expect("png"), *b.bytes);

    // Scene OBJ through the Scene path writer.
    let mut s = Scene::new();
    s.set_part("crate", m).expect("part");
    s.set_part("plain", make_box(1.0, 1.0, 1.0, 1)).expect("part");
    s.export_scene_path(&dir.join("scene.obj")).expect("scene obj");
    let sobj = std::fs::read_to_string(dir.join("scene.obj")).expect("obj");
    assert!(sobj.contains("mtllib scene.mtl\n") && sobj.contains("o crate\n") && sobj.contains("usemtl default\n"));
    assert!(dir.join("scene.mtl").exists() && dir.join("scene_orm.png").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn material_serde_never_contains_image_bytes() {
    let mut mat = textured_material(&image("a.png", 64), &image("b.png", 32));
    if let Some(t) = mat.base_color_tex.as_mut() {
        t.transform = Some(TexTransform::default());
    }
    let json = serde_json::to_string(&mat).expect("json");
    assert!(json.len() < 1500, "{json}");
    let back: Material = serde_json::from_str(&json).expect("back");
    assert_eq!(back, mat, "identity by hash survives serde");
    assert!(!back.base_color_tex.as_ref().is_some_and(|t| t.image.has_bytes()));
    // A deserialized (byte-less) image is skipped by export rather than failing.
    let mut m = uv_box();
    m.assign_material(back, None);
    let g = parse_glb(&write_glb_bytes(&m, true).expect("glb"));
    assert!(g.json.get("images").is_none());
    // Untextured materials serialize exactly as before (no new keys besides scalar defaults).
    let plain = serde_json::to_value(Material::default()).expect("json");
    assert!(plain.get("base_color_tex").is_none());
}

#[test]
fn uvs1_and_recipe_survive_mesh_maintenance() {
    let mut m = uv_box();
    for f in &mut m.faces {
        f.uvs1 = f.uvs.iter().map(|uv| [uv[0] + 10.0, uv[1]]).collect();
    }
    m.uv_recipe.push(UvOp::Box { scale: 1.0, fit: false, origin: None, set: 0, faces: UvFaces::All });
    let t = m.triangulated();
    assert!(t.faces.iter().all(|f| f.uvs1.len() == 3 && f.uvs1[0][0] >= 9.0));
    assert_eq!(t.uv_recipe, m.uv_recipe);
    let mut flipped = m.clone();
    flipped.flip_winding();
    assert_eq!(flipped.faces[0].uvs1.first(), m.faces[0].uvs1.last());
    let mut welded = m.clone();
    welded.weld_and_clean(1e-9);
    assert!(welded.faces.iter().all(|f| f.uvs1.len() == f.verts.len()));

    // Merging keeps each recipe scoped to the faces it came from.
    let mut other = make_box(1.0, 1.0, 1.0, 1);
    other.uv_recipe.push(UvOp::Planar { axis: 'z', scale: 2.0, fit: true, origin: Some([0.0; 3]), set: 1, faces: UvFaces::All });
    let n_self = m.faces.len();
    let mut merged = m.clone();
    merged.append_mesh(&other);
    assert_eq!(merged.uv_recipe.len(), 2);
    let (a, b) = (merged.uv_recipe[0].faces(), merged.uv_recipe[1].faces());
    assert!(merged.faces[..n_self].iter().all(|f| a.matches(f) && !b.matches(f)));
    assert!(merged.faces[n_self..].iter().all(|f| b.matches(f) && !a.matches(f)));
}

/// External image URIs may only name files below the GLB's own directory.
#[test]
fn glb_external_uri_cannot_leave_the_source_directory() {
    let a = image("tex.png", 8);
    let mut m = uv_box();
    m.assign_material(Material { base_color_tex: Some(TextureRef::new(a.clone())), ..Default::default() }, None);
    let glb = write_glb_bytes(&m, true).expect("glb");

    let root = std::env::temp_dir().join(format!("forma_tex_uri_guard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("model");
    std::fs::create_dir_all(dir.join("maps")).expect("mkdir");
    std::fs::write(root.join("secret.png"), &*a.bytes).expect("png");
    std::fs::write(dir.join("maps").join("ok.png"), &*a.bytes).expect("png");
    let secret_abs = root.join("secret.png").to_string_lossy().into_owned();

    let load = |uri: &str| -> bool {
        let bytes = with_image_entry(&glb, serde_json::json!({ "uri": uri }));
        let path = dir.join("m.glb");
        std::fs::write(&path, &bytes).expect("glb");
        let mesh = import_mesh(&path).expect("geometry always loads");
        assert!(!mesh.faces.is_empty());
        mesh.materials[0].base_color_tex.is_some()
    };
    assert!(load("maps/ok.png"), "plain relative path below the model");
    assert!(load("./maps/ok.png"));
    for uri in [
        "../secret.png",
        "maps/../../secret.png",
        "%2e%2e/secret.png",
        "%2E%2E%2Fsecret.png",
        "maps/%2e%2e/%2e%2e/secret.png",
        "..%5Csecret.png",
        "..\\secret.png",
        secret_abs.as_str(),
        &format!("file://{secret_abs}"),
        &format!("file:{secret_abs}"),
        "C:\\secret.png",
        "C:/secret.png",
        "//host/share/secret.png",
        "http://example.invalid/secret.png",
        "maps/ok.png%00.txt",
        "maps",
        "",
    ] {
        assert!(!load(uri), "URI {uri:?} must not resolve");
    }

    #[cfg(unix)]
    {
        // Symlinks that point outside the model directory are refused, both as the file
        // itself and as a directory on the way to it.
        std::os::unix::fs::symlink(root.join("secret.png"), dir.join("link.png")).expect("symlink");
        std::os::unix::fs::symlink(&root, dir.join("up")).expect("symlink dir");
        assert!(!load("link.png"), "file symlink escaping the directory");
        assert!(!load("up/secret.png"), "directory symlink escaping the directory");
        // A symlink that stays inside is fine.
        std::os::unix::fs::symlink(dir.join("maps").join("ok.png"), dir.join("inside.png")).expect("symlink");
        assert!(load("inside.png"));
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// A GLB opened by bare file name (`load("model.glb")` from the working directory) has an
/// empty parent path (`Path::new("m.glb").parent() == Some("")`); textures beside it must
/// still resolve. Cargo runs integration tests from the package root, so a fixture path
/// relative to it stands in for "a file below the working directory".
#[test]
fn glb_external_uri_resolves_against_an_empty_base_dir() {
    let jpg = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jpeg/gray_16x16.jpg")).expect("fixture");
    let a = image("tex.png", 8);
    let mut m = uv_box();
    m.assign_material(Material { base_color_tex: Some(TextureRef::new(a)), ..Default::default() }, None);
    let glb = with_image_entry(
        &write_glb_bytes(&m, true).expect("glb"),
        serde_json::json!({ "uri": "tests/fixtures/jpeg/gray_16x16.jpg" }),
    );
    assert_eq!(std::path::Path::new("m.glb").parent(), Some(std::path::Path::new("")));
    for base in ["", "."] {
        let got = forma_core::import::read_glb_bytes_with_base(&glb, None, Some(std::path::Path::new(base))).expect("import");
        let tex = got.materials[0].base_color_tex.as_ref().unwrap_or_else(|| panic!("base dir {base:?} must resolve"));
        assert_eq!(tex.image.hash, forma_core::image::fnv1a64(&jpg));
    }
}

/// OBJ has one UV channel. A material whose maps all sample UV set 1 (a lightmap-style bake)
/// must get that set as `vt`, not set 0 or a box projection.
#[test]
fn obj_writes_the_uv_set_the_material_samples() {
    let mut m = uv_box();
    for f in &mut m.faces {
        f.uvs1 = vec![[0.125, 0.25]; f.verts.len()];
    }
    let mut t = TextureRef::new(image("bake.png", 8));
    t.tex_coord = 1;
    m.assign_material(Material { base_color_tex: Some(t), ..Default::default() }, None);
    let vts = |mesh: &PolyMesh| -> Vec<String> {
        let obj = String::from_utf8(write_obj_bytes(mesh).expect("obj")).expect("utf8");
        obj.lines().filter(|l| l.starts_with("vt ")).map(str::to_owned).collect()
    };
    let got = vts(&m);
    assert_eq!(got.len(), 24);
    assert!(got.iter().all(|l| l == "vt 0.125000 0.750000"), "{got:?}");

    // Only set 1 present at all: still set 1, never a box projection.
    for f in &mut m.faces {
        f.uvs.clear();
    }
    assert!(vts(&m).iter().all(|l| l == "vt 0.125000 0.750000"));

    // A material that samples set 0 (or both) keeps set 0.
    let mut both = uv_box();
    for f in &mut both.faces {
        f.uvs1 = vec![[0.125, 0.25]; f.verts.len()];
    }
    let mut ao = TextureRef::new(image("ao.png", 8));
    ao.tex_coord = 1;
    both.assign_material(
        Material { base_color_tex: Some(TextureRef::new(image("a.png", 8))), occlusion_tex: Some(ao), ..Default::default() },
        None,
    );
    assert!(vts(&both).iter().all(|l| l != "vt 0.125000 0.750000"));
}

/// Non-finite material numbers must never reach the glTF JSON (they would serialize as `null`).
#[test]
fn glb_never_writes_non_finite_texture_numbers() {
    let mut t = TextureRef::new(image("a.png", 8));
    t.transform = Some(TexTransform { offset: [f32::INFINITY, 0.5], rotation: f32::NAN, scale: [f32::NEG_INFINITY, 2.0] });
    let mut m = uv_box();
    m.assign_material(
        Material {
            base_color_tex: Some(t.clone()),
            normal_tex: Some(t.clone()),
            normal_scale: f32::INFINITY,
            occlusion_tex: Some(t),
            occlusion_strength: f32::NAN,
            ..Default::default()
        },
        None,
    );
    let g = parse_glb(&write_glb_bytes(&m, true).expect("glb"));
    let mat = &g.json["materials"][0];
    assert!(!mat.to_string().contains("null"), "{mat}");
    assert_eq!(mat["normalTexture"]["scale"], 1.0);
    assert_eq!(mat["occlusionTexture"]["strength"], 1.0);
    let x = &mat["normalTexture"]["extensions"]["KHR_texture_transform"];
    assert_eq!(x["offset"], serde_json::json!([0.0, 0.5]));
    assert_eq!(x["rotation"], 0.0);
    assert_eq!(x["scale"], serde_json::json!([1.0, 2.0]));
}
