//! USD export (part 1): USDA text structure, materials, textures, scenes, USDZ packaging.
use forma_core::decode::encode_png_rgba;
use forma_core::export::export_mesh_bytes_with_unit;
use forma_core::instancing::Trs;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::usd::{
    export_usd_bytes, export_usd_file, sniff, zip::write_usdz, UsdExportOptions, UsdFormat, UsdzArchive,
};
use forma_core::{ImageRef, Material, PolyMesh, Scene, TexTransform, TextureRef, Unit, Wrap};
use std::collections::BTreeSet;

fn opts(format: UsdFormat) -> UsdExportOptions {
    UsdExportOptions { format, ..Default::default() }
}

fn usda(parts: &[(&str, &PolyMesh, Option<Trs>)], root: &str, o: &UsdExportOptions) -> String {
    let (bytes, _) = export_usd_bytes(parts, root, o).expect("export");
    let text = String::from_utf8(bytes).expect("utf8");
    check_syntax(&text);
    text
}

fn one(mesh: &PolyMesh) -> String {
    usda(&[("part", mesh, None)], "part", &opts(UsdFormat::Usda))
}

/// Text after `<decl> = ` up to the end of the line (attribute value).
fn value_of<'a>(text: &'a str, decl: &str) -> &'a str {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{decl} = ")))
        .unwrap_or_else(|| panic!("no '{decl}' in\n{text}"));
    let v = &line[line.find(" = ").expect("=") + 3..];
    v.trim_end_matches(" (").trim()
}

fn ints(text: &str, decl: &str) -> Vec<i64> {
    let v = value_of(text, decl);
    v.trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().expect("int"))
        .collect()
}

fn tuples(text: &str, decl: &str) -> Vec<Vec<f64>> {
    let v = value_of(text, decl);
    let v = v.trim_start_matches('[').trim_end_matches(']');
    v.split(')')
        .filter_map(|t| {
            let t = t.trim_start_matches([',', ' ', '(']);
            if t.trim().is_empty() {
                None
            } else {
                Some(t.split(',').map(|x| x.trim().parse::<f64>().expect("float")).collect())
            }
        })
        .collect()
}

/// Minimal USDA sanity check: balanced delimiters outside strings / assets / paths, every
/// `def` has a type and a quoted name, and every `.connect` / `rel` target exists.
fn check_syntax(text: &str) {
    assert!(text.starts_with("#usda 1.0\n"));
    let mut stack = Vec::new();
    let mut in_str = false;
    let mut in_asset = false;
    let mut in_path = false;
    let mut esc = false;
    for c in text.chars() {
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        if in_asset {
            in_asset = c != '@';
            continue;
        }
        if in_path {
            in_path = c != '>';
            continue;
        }
        match c {
            '"' => in_str = true,
            '@' => in_asset = true,
            '<' => in_path = true,
            '(' | '[' | '{' => stack.push(c),
            ')' | ']' | '}' => {
                let open = stack.pop().expect("unbalanced close");
                assert_eq!(open, match c { ')' => '(', ']' => '[', _ => '{' }, "mismatched {c}");
            }
            _ => {}
        }
    }
    assert!(stack.is_empty() && !in_str && !in_asset && !in_path, "unbalanced");

    // Walk prims and properties.
    let mut prim_stack: Vec<String> = Vec::new();
    let mut pending: Option<String> = None;
    let mut meta_depth = 0;
    let mut defined: BTreeSet<String> = BTreeSet::new();
    let mut targets: Vec<String> = Vec::new();
    for raw in text.lines().skip(1) {
        let l = raw.trim();
        if meta_depth > 0 {
            if l == ")" {
                meta_depth -= 1;
            }
            continue;
        }
        if l.starts_with("def ") {
            let toks: Vec<&str> = l.splitn(3, ' ').collect();
            assert_eq!(toks.len(), 3, "def needs a type and a name: {l}");
            assert!(toks[1].chars().all(|c| c.is_ascii_alphanumeric()), "type: {l}");
            let name = toks[2].trim_end_matches(" (");
            assert!(name.starts_with('"') && name.ends_with('"') && name.len() > 2, "quoted name: {l}");
            let name = &name[1..name.len() - 1];
            let parent = prim_stack.last().cloned().unwrap_or_default();
            let path = format!("{parent}/{name}");
            assert!(defined.insert(path.clone()), "duplicate prim {path}");
            pending = Some(path);
            if l.ends_with('(') {
                meta_depth += 1;
            }
            continue;
        }
        if l == "(" {
            meta_depth += 1;
            continue;
        }
        if l == "{" {
            prim_stack.push(pending.take().expect("brace without def"));
            continue;
        }
        if l == "}" {
            prim_stack.pop();
            continue;
        }
        if l.is_empty() || prim_stack.is_empty() {
            if l.ends_with('(') {
                meta_depth += 1;
            }
            continue;
        }
        let mut toks: Vec<&str> = l.split_whitespace().collect();
        while matches!(toks.first(), Some(&"custom") | Some(&"uniform") | Some(&"prepend") | Some(&"append") | Some(&"delete")) {
            toks.remove(0);
        }
        let name = toks[1].trim_end_matches(".connect");
        defined.insert(format!("{}.{}", prim_stack.last().expect("prim"), name));
        if let (Some(a), Some(b)) = (l.find("= <"), l.rfind('>')) {
            targets.push(l[a + 3..b].to_string());
        }
        if l.ends_with('(') {
            meta_depth += 1;
        }
    }
    for t in targets {
        assert!(defined.contains(&t), "connection/relationship target {t} is not defined");
    }
}

fn red() -> Material {
    Material { name: "red".into(), color: [1.0, 0.0, 0.0, 1.0], ..Default::default() }
}

fn png_rgba(name: &str) -> ImageRef {
    let seed = name.bytes().fold(0u8, |a, b| a.wrapping_add(b));
    let px: Vec<u8> = (0..16).flat_map(|i| [i as u8 * 10, 100 + seed, 200, 128]).collect();
    ImageRef::from_bytes(name, encode_png_rgba(4, 4, &px)).expect("png")
}

fn jpeg(name: &str) -> ImageRef {
    ImageRef::from_bytes(name, include_bytes!("fixtures/jpeg/420_16x16.jpg").to_vec()).expect("jpeg")
}

#[test]
fn box_structure_units_and_up_axis() {
    let mut m = make_box(1.0, 2.0, 3.0, 1);
    m.materials = vec![red()];
    let t = one(&m);
    assert_eq!(ints(&t, "int[] faceVertexCounts"), vec![4; 6]);
    let idx = ints(&t, "int[] faceVertexIndices");
    assert_eq!(idx.len(), 24);
    let pts = tuples(&t, "point3f[] points");
    assert_eq!(pts.len(), 8);
    // Exact topology: every face's corners map back to the source face (Y-up conversion).
    let mut k = 0;
    for f in &m.faces {
        for &vi in &f.verts {
            let v = m.verts[vi];
            let p = &pts[idx[k] as usize];
            assert_eq!(p, &vec![v.x, v.z, -v.y + 0.0]);
            k += 1;
        }
    }
    assert_eq!(tuples(&t, "float3[] extent"), vec![vec![-0.5, -1.5, -1.0], vec![0.5, 1.5, 1.0]]);
    assert_eq!(value_of(&t, "uniform token subdivisionScheme"), "\"none\"");
    assert!(t.contains("upAxis = \"Y\""));
    assert!(t.contains("metersPerUnit = 1\n"));
    assert!(t.contains("defaultPrim = \"part\""));
    assert!(t.contains("rel material:binding = </part/Looks/red>"));
    assert!(!t.contains("GeomSubset"));
    assert!(t.contains("interpolation = \"uniform\""), "flat box gets uniform normals");

    let o = UsdExportOptions { format: UsdFormat::Usda, up_axis: 'z', unit: Unit::Millimeter };
    let z = usda(&[("part", &m, None)], "part", &o);
    assert!(z.contains("upAxis = \"Z\""));
    assert!(z.contains("metersPerUnit = 0.001\n"));
    assert_eq!(tuples(&z, "float3[] extent"), vec![vec![-0.5, -1.0, -1.5], vec![0.5, 1.0, 1.5]]);

    // Language-facing path: units("mm") via Scene.
    let mut s = Scene::new();
    s.unit = Unit::Millimeter;
    let b = s.export_mesh_bytes(&m, "usda").unwrap();
    assert!(String::from_utf8(b).unwrap().contains("metersPerUnit = 0.001\n"));
    // `.usdc` / `.usd` write crate files (covered in depth by tests/usd_crate.rs).
    assert_eq!(sniff(&export_mesh_bytes_with_unit(&m, "usdc", Unit::Meter).unwrap()), Some(UsdFormat::Usdc));
    assert_eq!(sniff(&export_mesh_bytes_with_unit(&m, ".usd", Unit::Meter).unwrap()), Some(UsdFormat::Usdc));
}

#[test]
fn smooth_cylinder_normals_face_varying() {
    let m = make_cylinder(0.5, 1.0, 16, 1);
    let t = one(&m);
    let line = t.lines().position(|l| l.contains("normal3f[] primvars:normals")).unwrap();
    assert!(t.lines().nth(line + 1).unwrap().contains("interpolation = \"faceVarying\""));
    let n = tuples(&t, "normal3f[] primvars:normals");
    assert_eq!(n.len(), ints(&t, "int[] faceVertexIndices").len());
    for v in &n {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((l - 1.0).abs() < 1e-5);
    }
    // Side corners are smooth: not all corners of a side face are equal.
    let counts = ints(&t, "int[] faceVertexCounts");
    let mut k = 0;
    let mut smooth_faces = 0;
    for c in counts {
        let c = c as usize;
        if n[k..k + c].iter().any(|x| x != &n[k]) {
            smooth_faces += 1;
        }
        k += c;
    }
    assert_eq!(smooth_faces, 16);
}

fn textured() -> PolyMesh {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    for f in &mut m.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.0, 1.0]];
    }
    let mut base = TextureRef::new(jpeg("albedo map"));
    base.wrap_s = Wrap::Clamp;
    base.wrap_t = Wrap::Mirror;
    base.transform = Some(TexTransform { offset: [0.25, 0.5], rotation: 0.5, scale: [2.0, 3.0] });
    let orm = TextureRef::new(png_rgba("orm"));
    m.materials = vec![Material {
        name: "wood".into(),
        color: [1.0, 1.0, 1.0, 1.0],
        metallic: 1.0,
        roughness: 1.0,
        base_color_tex: Some(base),
        metallic_roughness_tex: Some(orm.clone()),
        occlusion_tex: Some(orm),
        occlusion_strength: 1.0,
        normal_tex: Some(TextureRef::new(png_rgba("nrm"))),
        normal_scale: 0.5,
        ..Default::default()
    }];
    m
}

#[test]
fn textured_material_network() {
    let m = textured();
    let t = one(&m);
    // st with v flip.
    let st = tuples(&t, "texCoord2f[] primvars:st");
    assert_eq!(&st[..4], &[vec![0.0, 1.0], vec![1.0, 1.0], vec![1.0, 0.75], vec![0.0, 0.0]]);
    assert!(!t.contains("primvars:st1"));
    // Reader and textures.
    assert!(t.contains("uniform token info:id = \"UsdPrimvarReader_float2\""));
    assert!(t.contains("string inputs:varname = \"st\""));
    assert!(t.contains("asset inputs:file = @part_textures/albedo_map.jpg@"));
    assert!(t.contains("asset inputs:file = @part_textures/orm.png@"));
    assert!(t.contains("asset inputs:file = @part_textures/nrm.png@"));
    let base_block = &t[t.find("def Shader \"baseColorTex\"").unwrap()..];
    let base_block = &base_block[..base_block.find("}\n").unwrap()];
    assert!(base_block.contains("token inputs:sourceColorSpace = \"sRGB\""));
    assert!(base_block.contains("token inputs:wrapS = \"clamp\""));
    assert!(base_block.contains("token inputs:wrapT = \"mirror\""));
    assert!(base_block.contains("float2 inputs:st.connect = </part/Looks/wood/stTransform.outputs:result>"));
    // UsdTransform2d: rotation in degrees, scale, translation converted for the v flip.
    let (s, c) = 0.5f64.sin_cos();
    assert_eq!(value_of(&t, "float inputs:rotation"), format!("{}", 0.5f64.to_degrees() as f32));
    assert_eq!(value_of(&t, "float2 inputs:scale"), "(2, 3)");
    let tr = tuples(&format!("x = [{}]", value_of(&t, "float2 inputs:translation")), "x");
    assert!((tr[0][0] - (0.25 + s * 3.0)).abs() < 1e-6 && (tr[0][1] - (1.0 - 0.5 - c * 3.0)).abs() < 1e-6);
    // The converted transform maps USD st exactly like the glTF transform maps (u, v).
    for (u, v) in [(0.1f64, 0.2f64), (0.7, 0.9), (-0.3, 1.4)] {
        let gu = c * 2.0 * u + s * 3.0 * v + 0.25;
        let gv = -s * 2.0 * u + c * 3.0 * v + 0.5;
        let (su, sv) = (2.0 * u, 3.0 * (1.0 - v));
        let ru = c * su - s * sv + tr[0][0];
        let rv = s * su + c * sv + tr[0][1];
        assert!((ru - gu).abs() < 1e-5 && (rv - (1.0 - gv)).abs() < 1e-5);
    }
    // ORM: one raw texture, occlusion <- r, roughness <- g, metallic <- b.
    assert_eq!(t.matches("def Shader \"ormTex\"").count(), 1);
    assert!(t.contains("float inputs:occlusion.connect = </part/Looks/wood/ormTex.outputs:r>"));
    assert!(t.contains("float inputs:roughness.connect = </part/Looks/wood/ormTex.outputs:g>"));
    assert!(t.contains("float inputs:metallic.connect = </part/Looks/wood/ormTex.outputs:b>"));
    let orm_block = &t[t.find("def Shader \"ormTex\"").unwrap()..];
    assert!(orm_block[..orm_block.find("}\n").unwrap()].contains("\"raw\""));
    // Normal map scale/bias with s = 0.5.
    assert!(t.contains("normal3f inputs:normal.connect = </part/Looks/wood/normalTex.outputs:rgb>"));
    assert!(t.contains("float4 inputs:scale = (1, 1, 2, 1)"));
    assert!(t.contains("float4 inputs:bias = (-0.5, -0.5, -1, 0)"));
    // Opaque JPEG and alpha 1: no opacity.
    assert!(!t.contains("inputs:opacity"));
    assert!(t.contains("color3f inputs:diffuseColor.connect = </part/Looks/wood/baseColorTex.outputs:rgb>"));

    // A base map with alpha drives opacity.
    let mut m2 = m;
    m2.materials[0].base_color_tex = Some(TextureRef::new(png_rgba("leaf")));
    let t2 = one(&m2);
    assert!(t2.contains("float inputs:opacity.connect = </part/Looks/wood/baseColorTex.outputs:a>"));
}

#[test]
fn textured_material_without_uvs_gets_fallback_st() {
    let mut m = textured();
    for f in &mut m.faces {
        f.uvs.clear();
    }
    let t = one(&m);
    assert_eq!(tuples(&t, "texCoord2f[] primvars:st").len(), 24);
}

#[test]
fn st1_and_partial_uvs() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    for f in &mut m.faces {
        f.uvs1 = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    m.faces[0].uvs = vec![[0.5, 0.5]; 4];
    let (bytes, warnings) = export_usd_bytes(&[("p", &m, None)], "p", &opts(UsdFormat::Usda)).unwrap();
    let t = String::from_utf8(bytes).unwrap();
    assert!(t.contains("texCoord2f[] primvars:st1"));
    assert!(!t.contains("texCoord2f[] primvars:st "));
    assert!(warnings.iter().any(|w| w.contains("UV set 0 exists on only 1/6")), "{warnings:?}");
}

#[test]
fn multi_material_subsets_partition_faces() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    let blue = Material { name: "blue".into(), color: [0.0, 0.0, 1.0, 0.5], ..Default::default() };
    m.materials = vec![red(), blue, Material { name: "red".into(), metallic: 1.0, ..Default::default() }];
    for (i, f) in m.faces.iter_mut().enumerate() {
        f.mat_id = (i % 3) as u16;
    }
    let t = one(&m);
    assert!(t.contains("uniform token subsetFamily:materialBind:familyType = \"partition\""));
    assert_eq!(t.matches("def GeomSubset").count(), 3);
    assert!(t.contains("def GeomSubset \"red_2\""));
    let mut all: Vec<i64> = Vec::new();
    for sub in t.split("def GeomSubset").skip(1) {
        assert!(sub.contains("uniform token elementType = \"face\""));
        assert!(sub.contains("uniform token familyName = \"materialBind\""));
        assert!(sub.contains("prepend apiSchemas = [\"MaterialBindingAPI\"]"));
        all.extend(ints(sub, "int[] indices"));
    }
    all.sort();
    assert_eq!(all, (0..6).collect::<Vec<_>>());
    assert!(t.contains("float inputs:opacity = 0.5"));
}

#[test]
fn scene_two_parts_with_transforms() {
    let a = make_box(1.0, 1.0, 1.0, 1);
    let b = make_cylinder(0.5, 1.0, 8, 1);
    let trs = Trs::from_translation_rot_deg_scale(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 90.0), Vec3::new(2.0, 2.0, 2.0));
    let parts = [("2box", &a, Some(Trs::IDENTITY)), ("my part", &b, Some(trs)), ("my part", &a, Some(Trs::IDENTITY))];
    let t = usda(&parts, "my scene", &opts(UsdFormat::Usda));
    assert!(t.contains("defaultPrim = \"my_scene\""));
    assert!(t.contains("def Xform \"my_scene\" (\n    kind = \"assembly\""));
    assert!(t.contains("def Xform \"_2box\""));
    assert!(t.contains("def Xform \"my_part\""));
    assert!(t.contains("def Xform \"my_part_2\""));
    assert_eq!(t.matches("def Mesh \"mesh\"").count(), 3);
    assert_eq!(t.matches("xformOp:transform = ").count(), 1);
    // Y-up: Z rotation 90 becomes a rotation about Y; translation (1,2,3) -> (1,3,-2); scale 2.
    let m = value_of(&t, "matrix4d xformOp:transform");
    assert_eq!(m, "( (0, 0, -2, 0), (0, 2, 0, 0), (2, 0, 0, 0), (1, 3, -2, 1) )");
    assert!(t.contains("uniform token[] xformOpOrder = [\"xformOp:transform\"]"));

    // Same through Scene.
    let mut s = Scene::new();
    s.set_part("a", a.clone()).unwrap();
    s.set_part("b", b.clone()).unwrap();
    let bytes = s.export_scene_bytes("usda").unwrap();
    let st = String::from_utf8(bytes).unwrap();
    check_syntax(&st);
    assert!(st.contains("def Xform \"a\"") && st.contains("def Xform \"b\""));
}

#[test]
fn deterministic_bytes() {
    let m = textured();
    for f in [UsdFormat::Usda, UsdFormat::Usdz] {
        let a = export_usd_bytes(&[("p", &m, None)], "p", &opts(f)).unwrap();
        let b = export_usd_bytes(&[("p", &m, None)], "p", &opts(f)).unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn usdz_layout() {
    let m = textured();
    let (z, _) = export_usd_bytes(&[("p", &m, None)], "thing", &opts(UsdFormat::Usdz)).unwrap();
    assert_eq!(sniff(&z), Some(UsdFormat::Usdz));
    let arc = UsdzArchive::open(&z).unwrap();
    let names: Vec<&str> = arc.entries().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["thing.usdc", "textures/albedo_map.jpg", "textures/orm.png", "textures/nrm.png"]);
    arc.check_alignment().unwrap();
    arc.verify_crc().unwrap();
    for e in arc.entries() {
        assert_eq!(e.offset % 64, 0);
    }
    // STORED: method field 0 in each local header, first local header at offset 0.
    assert_eq!(&z[..4], b"PK\x03\x04");
    assert_eq!(u16::from_le_bytes([z[8], z[9]]), 0);
    // The default layer is a crate file; its content matches the text export of the same layer.
    let data = arc.data(arc.first().unwrap());
    assert_eq!(sniff(data), Some(UsdFormat::Usdc));
    let layer = forma_core::usd::read_usdc(data).unwrap();
    let text = forma_core::usd::usda_write::write_usda(&layer).unwrap();
    assert!(text.contains("@textures/orm.png@"));
    check_syntax(&text);
    assert_eq!(arc.get("textures/albedo_map.jpg").unwrap(), include_bytes!("fixtures/jpeg/420_16x16.jpg"));
    // EOCD is the last 22 bytes, no comment.
    assert_eq!(&z[z.len() - 22..z.len() - 18], b"PK\x05\x06");

    // Python's zipfile (standard library) reads the package we produced.
    let dir = std::env::temp_dir().join(format!("forma_usdz_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("thing.usdz");
    std::fs::write(&path, &z).unwrap();
    let script = "import sys, zipfile\n\
                  z = zipfile.ZipFile(sys.argv[1])\n\
                  assert z.testzip() is None\n\
                  for i in z.infolist():\n\
                  \x20   assert i.compress_type == zipfile.ZIP_STORED\n\
                  \x20   print(i.filename, i.file_size, len(z.read(i)))\n";
    match std::process::Command::new("python3").arg("-I").arg("-c").arg(script).arg(&path).output() {
        Ok(out) => {
            assert!(out.status.success(), "python zipfile: {}", String::from_utf8_lossy(&out.stderr));
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(stdout.starts_with("thing.usdc "), "{stdout}");
            assert_eq!(stdout.lines().count(), 4);
        }
        Err(e) => eprintln!("python3 unavailable, skipping zipfile cross-check: {e}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn usda_file_writes_textures_dir() {
    let m = textured();
    let dir = std::env::temp_dir().join(format!("forma_usda_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("crate box.usda");
    let o = opts(UsdFormat::Usda);
    export_usd_file(&[("p", &m, None)], &path, &o).unwrap();
    let t = std::fs::read_to_string(&path).unwrap();
    assert!(t.contains("@crate_box_textures/orm.png@"));
    assert!(dir.join("crate_box_textures/orm.png").exists());
    assert!(dir.join("crate_box_textures/albedo_map.jpg").exists());
    // Byte-only export warns about the images it could not write.
    let (_, w) = export_usd_bytes(&[("p", &m, None)], "p", &o).unwrap();
    assert!(w.iter().any(|x| x.contains("textures not written")));
    // Scene path export through Scene uses the file stem as root.
    let mut s = Scene::new();
    s.set_part("p", m).unwrap();
    let zpath = dir.join("pack.usdz");
    s.export_scene_path(&zpath).unwrap();
    let z = std::fs::read(&zpath).unwrap();
    let arc = UsdzArchive::open(&z).unwrap();
    assert_eq!(arc.first().unwrap().name, "pack.usdc");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn usdz_reader_rejects_bad_archives_without_panicking() {
    let m = textured();
    let (z, _) = export_usd_bytes(&[("p", &m, None)], "p", &opts(UsdFormat::Usdz)).unwrap();
    for n in 0..z.len() {
        let _ = UsdzArchive::open(&z[..n]);
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..4000 {
        let mut b = z.clone();
        for _ in 0..1 + next() % 4 {
            let i = (next() % b.len() as u64) as usize;
            b[i] ^= 1 << (next() % 8);
        }
        if let Ok(a) = UsdzArchive::open(&b) {
            for e in a.entries() {
                let _ = a.data(e);
            }
            let _ = a.verify_crc();
            let _ = a.check_alignment();
        }
    }
    // Compressed entries are refused.
    let plain = write_usdz(&[("a.usda".into(), b"#usda 1.0\n".as_slice())]).unwrap();
    let mut c = plain.clone();
    c[8] = 8;
    assert!(UsdzArchive::open(&c).unwrap_err().contains("not STORED"));
    let cd = u32::from_le_bytes(plain[plain.len() - 6..plain.len() - 2].try_into().unwrap()) as usize;
    let mut c2 = plain.clone();
    c2[cd + 10] = 8;
    assert!(UsdzArchive::open(&c2).unwrap_err().contains("compressed"));
    let mut e = plain.clone();
    e[cd + 8] |= 1;
    assert!(UsdzArchive::open(&e).unwrap_err().contains("encrypted"));
    let mut z64 = plain;
    let n = z64.len();
    z64[n - 12..n - 8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(UsdzArchive::open(&z64).unwrap_err().contains("zip64"));
}

#[test]
fn empty_mesh_is_an_error() {
    let m = PolyMesh::new();
    assert!(export_usd_bytes(&[("e", &m, None)], "e", &opts(UsdFormat::Usda)).is_err());
}
