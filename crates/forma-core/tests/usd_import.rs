//! USD import part 3: USD -> Forma mapping (transforms, units, primvars, subsets, materials)
//! and full Forma -> USD -> Forma round trips.
use forma_core::instancing::Trs;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::usd::zip::write_usdz;
use forma_core::usd::{
    export_usd_bytes, export_usd_file, read_usd_bytes, read_usd_bytes_with, ReadOptions, UsdExportOptions,
    UsdFormat, UsdImportPart, UsdImportReport,
};
use forma_core::{ImageRef, Material, PolyMesh, TexTransform, TextureRef, Unit, Wrap};

fn z_m() -> ReadOptions {
    ReadOptions { meters_per_unit: 1.0, yup_override: None }
}

fn import(text: &str) -> (Vec<UsdImportPart>, UsdImportReport) {
    read_usd_bytes_with(text.as_bytes(), None, &z_m()).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn header(up: &str, mpu: &str) -> String {
    format!("#usda 1.0\n(\n    upAxis = \"{up}\"\n    metersPerUnit = {mpu}\n)\n")
}

const TRI: &str = "point3f[] points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 2]\n";

fn corners(m: &PolyMesh, f: usize) -> Vec<[f64; 3]> {
    m.faces[f].verts.iter().map(|&v| [m.verts[v].x, m.verts[v].y, m.verts[v].z]).collect()
}

fn assert_pts(got: &[[f64; 3]], want: &[[f64; 3]]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        for k in 0..3 {
            assert!((g[k] - w[k]).abs() < 1e-9, "{got:?} vs {want:?}");
        }
    }
}

#[test]
fn xform_stack_order_reset_and_invert() {
    let src = format!(
        "{}def Xform \"A\" {{\n double3 xformOp:translate = (10, 0, 0)\n float xformOp:rotateZ = 90\n \
         float3 xformOp:scale = (2, 2, 2)\n uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateZ\", \"xformOp:scale\"]\n \
         def Mesh \"tri\" {{ {TRI} }}\n \
         def Xform \"B\" {{\n  double3 xformOp:translate = (0, 0, 5)\n  uniform token[] xformOpOrder = [\"!resetXformStack!\", \"xformOp:translate\"]\n  def Mesh \"reset\" {{ {TRI} }}\n }}\n \
         def Xform \"C\" {{\n  double3 xformOp:translate:pivot = (1, 2, 3)\n  uniform token[] xformOpOrder = [\"xformOp:translate:pivot\", \"!invert!xformOp:translate:pivot\"]\n  def Mesh \"inv\" {{ {TRI} }}\n }}\n \
         def Xform \"D\" {{\n  matrix4d xformOp:transform = ( (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 7, 1) )\n  quatf xformOp:orient = (0.70710677, 0, 0, 0.70710677)\n  uniform token[] xformOpOrder = [\"xformOp:transform\", \"xformOp:orient\"]\n  def Mesh \"mat\" {{ {TRI} }}\n }}\n}}\n",
        header("Z", "1")
    );
    let (parts, rep) = import(&src);
    assert!(rep.is_empty(), "{rep:?}");
    let by = |n: &str| &parts.iter().find(|p| p.name == n).unwrap_or_else(|| panic!("{n}")).mesh;
    // p' = T * Rz(90) * S * p
    let a = [[10.0, 2.0, 0.0], [8.0, 0.0, 0.0], [10.0, 0.0, 2.0]];
    assert_pts(&corners(by("tri"), 0), &a);
    assert_pts(&corners(by("reset"), 0), &[[1.0, 0.0, 5.0], [0.0, 1.0, 5.0], [0.0, 0.0, 6.0]]);
    assert_pts(&corners(by("inv"), 0), &a);
    // D: A * M * Q. Text quat (real, i, j, k) = (0.707, 0, 0, 0.707) is Rz(90):
    // (1,0,0)->(0,1,0), (0,1,0)->(-1,0,0), (0,0,1)->(0,0,1).
    // M (row-vector) maps x -> y, y -> -x, translate z+7: (0,1,0)->(-1,0,7), (-1,0,0)->(0,-1,7), (0,0,1)->(0,0,8).
    // A: (-1,0,7) -> S (-2,0,14) -> Rz (0,-2,14) -> T (10,-2,14); (0,-1,7) -> (12,0,14); (0,0,8) -> (10,0,16).
    assert_pts(&corners(by("mat"), 0), &[[10.0, -2.0, 14.0], [12.0, 0.0, 14.0], [10.0, 0.0, 16.0]]);
}

#[test]
fn up_axis_and_meters_per_unit() {
    let src = format!("{}def Mesh \"m\" {{ {TRI} }}\n", header("Y", "0.01"));
    // Into millimetres: scale 10, (x, y, z) -> (x, -z, y).
    let opts = ReadOptions { meters_per_unit: 0.001, yup_override: None };
    let (parts, _) = read_usd_bytes_with(src.as_bytes(), None, &opts).expect("import");
    assert_pts(&corners(&parts[0].mesh, 0), &[[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [0.0, -10.0, 0.0]]);
    // Override: treat as Z-up.
    let opts = ReadOptions { meters_per_unit: 0.01, yup_override: Some(false) };
    let (parts, _) = read_usd_bytes_with(src.as_bytes(), None, &opts).expect("import");
    assert_pts(&corners(&parts[0].mesh, 0), &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    // Unauthored metersPerUnit uses the USD fallback (cm) and is reported.
    let (parts, rep) = import(&format!("#usda 1.0\n(\n upAxis = \"Z\"\n)\ndef Mesh \"m\" {{ {TRI} }}\n"));
    assert_pts(&corners(&parts[0].mesh, 0), &[[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]]);
    assert!(rep.skipped.iter().any(|s| s.contains("metersPerUnit not authored")), "{rep:?}");
}

#[test]
fn left_handed_and_mirror_flip_winding() {
    let rh = format!("{}def Mesh \"m\" {{ {TRI} }}\n", header("Z", "1"));
    let lh = format!("{}def Mesh \"m\" {{ uniform token orientation = \"leftHanded\"\n {TRI} }}\n", header("Z", "1"));
    let mirror = format!(
        "{}def Xform \"x\" {{ float3 xformOp:scale = (-1, 1, 1)\n uniform token[] xformOpOrder = [\"xformOp:scale\"]\n \
         def Mesh \"m\" {{ uniform token orientation = \"leftHanded\"\n {TRI} }} }}\n",
        header("Z", "1")
    );
    let n = |t: &str| {
        let (p, _) = import(t);
        let m = &p[0].mesh;
        let f = m.face_normal(0);
        [f.x, f.y, f.z]
    };
    let s = 1.0 / 3f64.sqrt();
    assert_pts(&[n(&rh)], &[[s, s, s]]);
    assert_pts(&[n(&lh)], &[[-s, -s, -s]]);
    // Mirror (det < 0) and leftHanded cancel in the winding: the true front normal of the
    // left-handed triangle, (-s,-s,-s), mirrored in x.
    assert_pts(&[n(&mirror)], &[[s, -s, -s]]);
}

/// Two quads sharing an edge: points 0..6, faces [0,1,4,3] and [1,2,5,4].
fn quad_strip(primvar: &str) -> String {
    format!(
        "{}def Mesh \"m\" {{\n point3f[] points = [(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0),(2,1,0)]\n \
         int[] faceVertexCounts = [4, 4]\n int[] faceVertexIndices = [0, 1, 4, 3, 1, 2, 5, 4]\n {primvar}\n}}\n",
        header("Z", "1")
    )
}

#[test]
fn primvar_interpolations_indexed_and_flat() {
    let fv: Vec<[f32; 2]> = (0..8).map(|k| [k as f32 * 0.1, k as f32 * 0.05]).collect();
    let fv_txt: Vec<String> = fv.iter().map(|u| format!("({}, {})", u[0], u[1])).collect();
    let pts = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0f32]];
    let pts_txt: Vec<String> = pts.iter().map(|u| format!("({}, {})", u[0], u[1])).collect();
    let idx = [0usize, 1, 4, 3, 1, 2, 5, 4];
    let flip = |u: [f32; 2]| [u[0], 1.0 - u[1]];
    let want_fv: Vec<[f32; 2]> = fv.iter().copied().map(flip).collect();
    let want_v: Vec<[f32; 2]> = idx.iter().map(|&i| flip(pts[i])).collect();
    let cases: Vec<(String, Vec<[f32; 2]>)> = vec![
        (format!("texCoord2f[] primvars:st = [{}] (interpolation = \"faceVarying\")", fv_txt.join(", ")), want_fv.clone()),
        (
            // Indexed faceVarying: values reversed, indices pick them back.
            format!(
                "texCoord2f[] primvars:st = [{}] (interpolation = \"faceVarying\")\n int[] primvars:st:indices = [7, 6, 5, 4, 3, 2, 1, 0]",
                fv_txt.iter().rev().cloned().collect::<Vec<_>>().join(", ")
            ),
            want_fv,
        ),
        (format!("texCoord2f[] primvars:st = [{}] (interpolation = \"vertex\")", pts_txt.join(", ")), want_v.clone()),
        (
            format!(
                "texCoord2f[] primvars:UVMap = [{}] (interpolation = \"varying\")\n int[] primvars:UVMap:indices = [0, 1, 2, 3, 4, 5]",
                pts_txt.join(", ")
            ),
            want_v.clone(),
        ),
        (
            "texCoord2f[] primvars:st0 = [(0.25, 0.5), (0.75, 0.5)] (interpolation = \"uniform\")".into(),
            vec![[0.25, 0.5]; 4].into_iter().chain(vec![[0.75, 0.5]; 4]).collect(),
        ),
        (
            "texCoord2f[] primvars:st = [(0.25, 0.5), (0.75, 0.25)] (interpolation = \"uniform\")\n int[] primvars:st:indices = [1, 0]".into(),
            vec![[0.75, 0.75]; 4].into_iter().chain(vec![[0.25, 0.5]; 4]).collect(),
        ),
        ("texCoord2f[] primvars:st = [(0.1, 0.2)] (interpolation = \"constant\")".into(), vec![[0.1, 0.8]; 8]),
        // Fallback: first texCoord2f primvar of any name.
        (format!("texCoord2f[] primvars:map1 = [{}] (interpolation = \"vertex\")", pts_txt.join(", ")), want_v),
    ];
    for (decl, want) in cases {
        let (parts, rep) = import(&quad_strip(&decl));
        assert!(rep.is_empty(), "{decl}: {rep:?}");
        let m = &parts[0].mesh;
        let got: Vec<[f32; 2]> = m.faces.iter().flat_map(|f| f.uvs.clone()).collect();
        assert_eq!(got.len(), 8, "{decl}");
        for (g, w) in got.iter().zip(&want) {
            assert!((g[0] - w[0]).abs() < 1e-6 && (g[1] - w[1]).abs() < 1e-6, "{decl}: {got:?} vs {want:?}");
        }
    }
    // st1 goes to set 1; a short primvar is rejected with a note.
    let (parts, _) = import(&quad_strip(
        "texCoord2f[] primvars:st1 = [(0.1, 0.2)] (interpolation = \"constant\")\n texCoord2f[] primvars:st = [(0, 0)] (interpolation = \"vertex\")",
    ));
    assert!(parts[0].mesh.faces[0].uvs.is_empty());
    assert_eq!(parts[0].mesh.faces[1].uvs1, vec![[0.1, 0.8]; 4]);
}

#[test]
fn geom_subsets_and_inherited_bindings() {
    let src = format!(
        "{}def Xform \"root\" {{\n rel material:binding = </root/Looks/Blue>\n \
         def Mesh \"m\" {{\n  point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(2,0,0),(2,1,0),(3,0,0)]\n  \
         int[] faceVertexCounts = [4, 4, 3]\n  int[] faceVertexIndices = [0,1,2,3, 1,4,5,2, 4,6,5]\n  \
         def GeomSubset \"red\" {{\n   uniform token elementType = \"face\"\n   uniform token familyName = \"materialBind\"\n   \
         int[] indices = [0, 2]\n   rel material:binding = </root/Looks/Red>\n  }}\n  \
         def GeomSubset \"other\" {{\n   uniform token familyName = \"physics\"\n   int[] indices = [1]\n   rel material:binding = </root/Looks/Red>\n  }}\n }}\n \
         def Scope \"Looks\" {{\n  def Material \"Red\" {{\n   token outputs:surface.connect = </root/Looks/Red/S.outputs:surface>\n   \
         def Shader \"S\" {{\n    uniform token info:id = \"UsdPreviewSurface\"\n    color3f inputs:diffuseColor = (1, 0, 0)\n    token outputs:surface\n   }}\n  }}\n  \
         def Material \"Blue\" {{\n   token outputs:surface.connect = </root/Looks/Blue/S.outputs:surface>\n   \
         def Shader \"S\" {{\n    uniform token info:id = \"UsdPreviewSurface\"\n    color3f inputs:diffuseColor = (0, 0, 1)\n    float inputs:opacity = 0.5\n    token outputs:surface\n   }}\n  }}\n }}\n}}\n",
        header("Z", "1")
    );
    let (parts, rep) = import(&src);
    assert!(rep.is_empty(), "{rep:?}");
    let m = &parts[0].mesh;
    let names: Vec<&str> = m.faces.iter().map(|f| m.materials[f.mat_id as usize].name.as_str()).collect();
    assert_eq!(names, ["Red", "Blue", "Red"]);
    let blue = m.materials.iter().find(|x| x.name == "Blue").unwrap();
    for (k, w) in [0.0, 0.0, 1.0, 0.5].into_iter().enumerate() {
        assert!((blue.color[k] - w).abs() < 1e-6, "{:?}", blue.color);
    }
    // Unbound faces next to bound ones get a default material slot.
    let src2 = src.replace(" rel material:binding = </root/Looks/Blue>\n", "");
    let (parts, _) = import(&src2);
    let m = &parts[0].mesh;
    assert_eq!(m.materials.len(), 2);
    assert_eq!(m.materials[m.faces[1].mat_id as usize], Material::default());
}

fn png(name: &str, rgba: [u8; 4]) -> ImageRef {
    let data: Vec<u8> = (0..16).flat_map(|_| rgba).collect();
    ImageRef::from_bytes(name, forma_core::decode::encode_png_rgba(4, 4, &data)).expect("png")
}

fn textured_box() -> PolyMesh {
    let mut m = make_box(2.0, 2.0, 2.0, 0);
    forma_core::apply_uv_op(&mut m, forma_core::UvOp::Box { scale: 1.0, fit: false, origin: None, set: 0, faces: forma_core::UvFaces::All })
        .expect("uv");
    forma_core::apply_uv_op(&mut m, forma_core::UvOp::Planar { axis: 'z', scale: 2.0, fit: true, origin: None, set: 1, faces: forma_core::UvFaces::All })
        .expect("uv1");
    let mut base = TextureRef::new(png("albedo", [200, 40, 40, 255]));
    base.wrap_s = Wrap::Mirror;
    base.wrap_t = Wrap::Clamp;
    base.transform = Some(TexTransform { offset: [0.25, 0.5], rotation: 0.3, scale: [2.0, 3.0] });
    let orm = TextureRef::new(png("orm", [255, 128, 20, 255]));
    let mut emis = TextureRef::new(png("glow", [10, 250, 10, 255]));
    emis.tex_coord = 1;
    let red = Material {
        name: "painted".into(),
        color: [0.9, 0.8, 0.7, 0.6],
        metallic: 0.4,
        roughness: 0.6,
        base_color_tex: Some(base),
        metallic_roughness_tex: Some(orm.clone()),
        occlusion_tex: Some(orm),
        occlusion_strength: 0.7,
        normal_tex: Some(TextureRef::new(png("nrm", [128, 128, 255, 255]))),
        normal_scale: 0.5,
        ..Material::default()
    };
    let glow = Material {
        name: "glow".into(),
        color: [0.2, 0.3, 0.4, 1.0],
        emissive: [0.5, 1.0, 0.25],
        emissive_tex: Some(emis),
        ior: 1.33,
        ..Material::default()
    };
    m.assign_material(red, None);
    m.assign_material(glow, Some("top"));
    m
}

fn close(a: f32, b: f32, what: &str) {
    assert!((a - b).abs() < 2e-5, "{what}: {a} vs {b}");
}

fn same_material(a: &Material, b: &Material) {
    let n = &b.name;
    assert_eq!(a.name, b.name);
    for k in 0..4 {
        close(a.color[k], b.color[k], &format!("{n} color"));
    }
    for k in 0..3 {
        close(a.emissive[k], b.emissive[k], &format!("{n} emissive"));
    }
    close(a.metallic, b.metallic, &format!("{n} metallic"));
    close(a.roughness, b.roughness, &format!("{n} roughness"));
    close(a.ior, b.ior, &format!("{n} ior"));
    close(a.normal_scale, b.normal_scale, &format!("{n} normal_scale"));
    close(a.occlusion_strength, b.occlusion_strength, &format!("{n} ao"));
    close(a.emissive_strength, b.emissive_strength, &format!("{n} es"));
    let slots = |m: &Material| [m.base_color_tex.clone(), m.metallic_roughness_tex.clone(), m.normal_tex.clone(), m.occlusion_tex.clone(), m.emissive_tex.clone()];
    for (x, y) in slots(a).iter().zip(slots(b).iter()) {
        match (x, y) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                assert_eq!(x.image.hash, y.image.hash, "{n}");
                assert_eq!(x.image.bytes, y.image.bytes, "{n}: texture bytes");
                assert_eq!((x.wrap_s, x.wrap_t, x.tex_coord), (y.wrap_s, y.wrap_t, y.tex_coord), "{n}");
                match (&x.transform, &y.transform) {
                    (None, None) => {}
                    (Some(p), Some(q)) => {
                        for k in 0..2 {
                            close(p.offset[k], q.offset[k], "offset");
                            close(p.scale[k], q.scale[k], "scale");
                        }
                        close(p.rotation, q.rotation, "rotation");
                    }
                    other => panic!("{n}: transform {other:?}"),
                }
            }
            other => panic!("{n}: slot mismatch {other:?}"),
        }
    }
    // ORM sharing survives.
    assert_eq!(a.metallic_roughness_tex.is_some() && a.metallic_roughness_tex == a.occlusion_tex, b.metallic_roughness_tex.is_some() && b.metallic_roughness_tex == b.occlusion_tex);
}

/// Compare an imported mesh with the source (world-space source mesh), face by face.
fn same_mesh(got: &PolyMesh, src: &PolyMesh) {
    let src = forma_core::uv_ready_mesh(src);
    assert_eq!(got.faces.len(), src.faces.len());
    for (fi, (g, s)) in got.faces.iter().zip(&src.faces).enumerate() {
        assert_eq!(g.verts.len(), s.verts.len(), "face {fi} arity");
        for (gv, sv) in g.verts.iter().zip(&s.verts) {
            let (a, b) = (got.verts[*gv], src.verts[*sv]);
            assert!((a - b).len() < 1e-6, "face {fi}: {a:?} vs {b:?}");
        }
        for (gu, su) in [(&g.uvs, &s.uvs), (&g.uvs1, &s.uvs1)] {
            assert_eq!(gu.len(), su.len(), "face {fi} uv count");
            for (x, y) in gu.iter().zip(su.iter()) {
                assert!((x[0] - y[0]).abs() < 1e-6 && (x[1] - y[1]).abs() < 1e-6, "face {fi} uv {x:?} vs {y:?}");
            }
        }
        if src.materials.is_empty() {
            assert!(got.materials.is_empty());
        } else {
            same_material(&got.materials[g.mat_id as usize], &src.materials[s.mat_id as usize]);
        }
    }
}

#[test]
fn round_trip_usdz_and_usda_textured() {
    let mesh = textured_box();
    for up in ['y', 'z'] {
        let o = UsdExportOptions { format: UsdFormat::Usdz, up_axis: up, unit: Unit::Millimeter };
        let (bytes, _) = export_usd_bytes(&[("tex", &mesh, None)], "tex", &o).expect("usdz");
        let opts = ReadOptions { meters_per_unit: 0.001, yup_override: None };
        let (parts, rep) = read_usd_bytes_with(&bytes, None, &opts).expect("import usdz");
        assert!(rep.is_empty(), "{rep:?}");
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].name, "tex");
        same_mesh(&parts[0].mesh, &mesh);
    }
    // .usda with a textures directory on disk.
    let dir = std::env::temp_dir().join(format!("forma_usdimp_rt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("tex.usda");
    let o = UsdExportOptions { format: UsdFormat::Usda, up_axis: 'y', unit: Unit::Meter };
    export_usd_file(&[("tex", &mesh, None)], &path, &o).expect("usda file");
    let bytes = std::fs::read(&path).expect("read");
    let (parts, rep) = read_usd_bytes(&bytes, Some(&dir)).expect("import usda");
    assert!(rep.is_empty(), "{rep:?}");
    same_mesh(&parts[0].mesh, &mesh);
    // Without a base directory the textures are reported, geometry still loads.
    let (parts, rep) = read_usd_bytes(&bytes, None).expect("import usda");
    assert!(parts[0].mesh.materials.iter().all(|m| m.base_color_tex.is_none()));
    assert!(rep.skipped.iter().any(|s| s.contains("no base directory")), "{rep:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn round_trip_scene_and_untextured() {
    let bx = make_box(1.0, 2.0, 3.0, 0);
    let mut cyl = make_cylinder(0.5, 2.0, 24, 0);
    cyl.assign_material(Material { name: "steel".into(), color: [0.5, 0.6, 0.7, 1.0], metallic: 0.9, roughness: 0.2, ..Material::default() }, None);
    let mut multi = make_box(1.0, 1.0, 1.0, 0);
    multi.assign_material(Material { name: "red".into(), color: [1.0, 0.0, 0.0, 1.0], ..Material::default() }, None);
    multi.assign_material(Material { name: "glass".into(), color: [0.2, 0.4, 1.0, 0.3], ior: 1.45, ..Material::default() }, Some("top"));
    let t = Trs::from_translation_rot_deg_scale(Vec3::new(1.0, 2.0, 3.0), Vec3::new(10.0, 20.0, 30.0), Vec3::new(1.0, 2.0, 1.5));
    let t2 = Trs::from_translation(Vec3::new(0.0, 4.0, 0.0));
    let parts_in: Vec<(&str, &PolyMesh, Option<Trs>)> = vec![("a", &bx, Some(Trs::IDENTITY)), ("b", &cyl, Some(t)), ("c", &multi, Some(t2))];
    for (format, up) in [(UsdFormat::Usda, 'y'), (UsdFormat::Usdz, 'z'), (UsdFormat::Usda, 'z')] {
        let o = UsdExportOptions { format, up_axis: up, unit: Unit::Meter };
        let (bytes, _) = export_usd_bytes(&parts_in, "scene", &o).expect("export");
        let (parts, rep) = read_usd_bytes(&bytes, None).expect("import");
        assert!(rep.is_empty(), "{rep:?}");
        let names: Vec<&str> = parts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        for ((_, mesh, trs), got) in parts_in.iter().zip(&parts) {
            let world = trs.map_or_else(|| (*mesh).clone(), |t| t.transform_mesh(mesh));
            same_mesh(&got.mesh, &world);
        }
        // The smooth cylinder comes back smooth, the box flat.
        assert!(parts[1].mesh.smooth_angle_deg.is_some());
        assert!(parts[0].mesh.smooth_angle_deg.is_none());
    }
}

#[test]
fn material_network_values_interfaces_and_notes() {
    let img = png("tex", [1, 2, 3, 255]);
    let src = format!(
        "{}def Mesh \"m\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {{\n {TRI} texCoord2f[] primvars:uv = [(0,0),(1,0),(0,1)] (interpolation = \"vertex\")\n rel material:binding = </M>\n}}\n\
         def Material \"M\" {{\n string inputs:stName = \"uv\"\n token outputs:surface.connect = </M/S.outputs:surface>\n \
         def Shader \"S\" {{\n  uniform token info:id = \"UsdPreviewSurface\"\n  color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>\n  \
         float inputs:roughness = 0.25\n  float inputs:metallic.connect = </M/T.outputs:r>\n  color3f inputs:emissiveColor = (2, 1, 0)\n  \
         float inputs:clearcoat = 1\n  int inputs:useSpecularWorkflow = 1\n  normal3f inputs:normal.connect = </M/N.outputs:rgb>\n  token outputs:surface\n }}\n \
         def Shader \"R\" {{\n  uniform token info:id = \"UsdPrimvarReader_float2\"\n  string inputs:varname.connect = </M.inputs:stName>\n  float2 outputs:result\n }}\n \
         def Shader \"T\" {{\n  uniform token info:id = \"UsdUVTexture\"\n  asset inputs:file = @tex.png@\n  token inputs:sourceColorSpace = \"raw\"\n  \
         float2 inputs:st.connect = </M/R.outputs:result>\n  float4 inputs:scale = (0.5, 0.5, 0.5, 1)\n  float3 outputs:rgb\n  float outputs:r\n }}\n \
         def Shader \"N\" {{\n  uniform token info:id = \"UsdUVTexture\"\n  asset inputs:file = @tex.png@\n  float3 outputs:rgb\n }}\n}}\n",
        header("Z", "1")
    );
    let layer_bytes = src.into_bytes();
    let pkg = write_usdz(&[("m.usda".into(), &layer_bytes[..]), ("tex.png".into(), &img.bytes[..])]).expect("zip");
    let (parts, rep) = read_usd_bytes(&pkg, None).expect("import");
    let m = &parts[0].mesh.materials[0];
    let all = rep.skipped.join("\n");
    assert_eq!(m.name, "M");
    let base = m.base_color_tex.as_ref().expect("base");
    assert_eq!(base.image.hash, img.hash);
    assert_eq!(base.tex_coord, 0);
    close(m.color[0], forma_core::decode::linear_to_srgb(0.5), "base factor");
    assert_eq!(m.metallic_roughness_tex.as_ref().map(|t| t.image.hash), Some(img.hash));
    close(m.metallic, 0.5, "metallic from r factor");
    close(m.roughness, 0.25, "roughness value");
    close(m.emissive_strength, 2.0, "emissive strength");
    close(m.emissive[0], 1.0, "emissive r");
    close(m.normal_scale, 1.0, "normal scale default");
    // UVs from the fallback primvar name.
    assert_eq!(parts[0].mesh.faces[0].uvs.len(), 3);
    for want in [
        "sourceColorSpace 'raw' on a diffuseColor map",
        "metallic from channel 'r'",
        "specular workflow",
        "input 'clearcoat' ignored",
        "normal map without scale/bias",
        "inputs:st not connected to a primvar reader",
    ] {
        assert!(all.contains(want), "missing '{want}' in\n{all}");
    }
    // Unsupported shader -> default material with a note.
    let src = format!(
        "{}def Mesh \"m\" {{ {TRI} rel material:binding = </M> }}\ndef Material \"M\" {{\n token outputs:mtlx:surface.connect = </M/S.outputs:out>\n def Shader \"S\" {{ uniform token info:id = \"ND_standard_surface_surfaceshader\"\n token outputs:out }}\n}}\n",
        header("Z", "1")
    );
    let (parts, rep) = import(&src);
    assert_eq!(parts[0].mesh.materials[0], Material { name: "M".into(), ..Material::default() });
    assert!(rep.skipped.iter().any(|s| s.contains("only outputs:mtlx:surface")), "{rep:?}");
}

#[test]
fn unsupported_content_is_reported() {
    let src = format!(
        "{}def Xform \"w\" (\n references = @other.usda@\n instanceable = true\n) {{\n \
         def Camera \"cam\" {{}}\n def SphereLight \"l1\" {{}}\n def DistantLight \"l2\" {{}}\n def Sphere \"s\" {{}}\n \
         def BasisCurves \"c\" {{}}\n def PointInstancer \"pi\" {{ def Mesh \"proto\" {{ {TRI} }} }}\n \
         def Mesh \"m\" {{ {TRI} uniform token subdivisionScheme = \"catmullClark\"\n point3f[] points.timeSamples = {{ 1: [(0,0,0)] }} }}\n \
         def Mesh \"inactive\" (active = false) {{ {TRI} }}\n over \"o\" {{}}\n class \"k\" {{}}\n}}\n",
        header("Z", "1")
    );
    let (parts, rep) = import(&src);
    assert_eq!(parts.len(), 1);
    let all = rep.skipped.join("\n");
    for want in [
        "references not composed",
        "instanceable flag ignored",
        "skipped 1 Camera",
        "skipped 1 SphereLight",
        "skipped 1 PointInstancer",
        "skipped 1 BasisCurves",
        "skipped 1 Sphere prim",
        "subdivisionScheme 'catmullClark'",
        "time samples skipped",
        "inactive prim skipped",
        "'over' prim skipped",
        "'class' prim skipped",
    ] {
        assert!(all.contains(want), "missing '{want}' in\n{all}");
    }
    // A file with nothing importable is an error that lists what was skipped.
    let e = read_usd_bytes(format!("{}def Camera \"cam\" {{}}\n", header("Z", "1")).as_bytes(), None).unwrap_err();
    assert!(e.contains("no importable Mesh") && e.contains("Camera"), "{e}");
}

#[test]
fn asset_path_traversal_is_rejected() {
    let img = png("secret", [9, 9, 9, 255]);
    let root = std::env::temp_dir().join(format!("forma_usdimp_trav_{}", std::process::id()));
    let inner = root.join("inner");
    std::fs::create_dir_all(&inner).expect("dir");
    std::fs::write(root.join("secret.png"), &img.bytes[..]).expect("write");
    std::fs::write(inner.join("ok.png"), &img.bytes[..]).expect("write");
    let abs = root.join("secret.png").display().to_string();
    let mat = |file: &str| {
        format!(
            "{}def Mesh \"m\" {{ {TRI} rel material:binding = </M> }}\ndef Material \"M\" {{\n token outputs:surface.connect = </M/S.outputs:surface>\n \
             def Shader \"S\" {{ uniform token info:id = \"UsdPreviewSurface\"\n color3f inputs:diffuseColor.connect = </M/T.outputs:rgb>\n token outputs:surface }}\n \
             def Shader \"T\" {{ uniform token info:id = \"UsdUVTexture\"\n asset inputs:file = @{file}@\n float3 outputs:rgb }}\n}}\n",
            header("Z", "1")
        )
    };
    for bad in ["../secret.png", "./../secret.png", abs.as_str(), "sub/../../secret.png", "file:secret.png", "x.usdz[secret.png]"] {
        let (parts, rep) = read_usd_bytes(mat(bad).as_bytes(), Some(&inner)).expect("geometry still loads");
        assert!(parts[0].mesh.materials[0].base_color_tex.is_none(), "{bad} must not load");
        assert!(rep.skipped.iter().any(|s| s.contains("skipped")), "{bad}: {rep:?}");
    }
    let (parts, _) = read_usd_bytes(mat("./ok.png").as_bytes(), Some(&inner)).expect("ok");
    assert!(parts[0].mesh.materials[0].base_color_tex.is_some());
    // Inside a usdz: climbing above the package root is refused.
    let layer = mat("../secret.png").into_bytes();
    let pkg = write_usdz(&[("m.usda".into(), &layer[..]), ("secret.png".into(), &img.bytes[..])]).expect("zip");
    let (parts, rep) = read_usd_bytes(&pkg, None).expect("import");
    assert!(parts[0].mesh.materials[0].base_color_tex.is_none());
    assert!(rep.skipped.iter().any(|s| s.contains("escapes the package root")), "{rep:?}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dispatch_truncated_usdc_and_bad_inputs() {
    // A crate header with nothing after it is routed to the usdc reader and refused cleanly.
    assert!(read_usd_bytes(b"PXR-USDC\0\0\0\0\0\0\0\0", None).is_err());
    assert!(read_usd_bytes(b"hello", None).unwrap_err().contains("not a USD file"));
    // usdz whose first entry is a png.
    let img = png("a", [0, 0, 0, 255]);
    let pkg = write_usdz(&[("a.png".into(), &img.bytes[..])]).expect("zip");
    assert!(read_usd_bytes(&pkg, None).unwrap_err().contains("not a USD layer"));
    // import_mesh_bytes routes USD extensions and merges meshes.
    let o = UsdExportOptions { format: UsdFormat::Usdz, up_axis: 'y', unit: Unit::Meter };
    let bx = make_box(1.0, 1.0, 1.0, 0);
    let (bytes, _) =
        export_usd_bytes(&[("a", &bx, Some(Trs::IDENTITY)), ("b", &bx, Some(Trs::from_translation(Vec3::new(3.0, 0.0, 0.0))))], "s", &o)
            .expect("export");
    let merged = forma_core::import::import_mesh_bytes(&bytes, "usdz").expect("merged");
    assert_eq!(merged.faces.len(), 12);
}

#[test]
fn fuzz_usdz_import_never_panics() {
    let mesh = textured_box();
    let o = UsdExportOptions { format: UsdFormat::Usdz, up_axis: 'y', unit: Unit::Meter };
    let (bytes, _) = export_usd_bytes(&[("tex", &mesh, None)], "tex", &o).expect("usdz");
    let mut s: u64 = 0x1234_5678_9abc_def1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for cut in (0..bytes.len()).step_by((bytes.len() / 200).max(1)) {
        let _ = read_usd_bytes(&bytes[..cut], None);
    }
    for _ in 0..300 {
        let mut b = bytes.clone();
        for _ in 0..1 + next() % 4 {
            let i = (next() as usize) % b.len();
            b[i] = next() as u8;
        }
        let _ = read_usd_bytes(&b, None);
    }
}

/// Forma -> `.usdc` (binary crate) -> import keeps geometry, UVs and materials, and a `.usdz`
/// (whose default layer is now `.usdc`) imports the same parts.
#[test]
fn usdc_and_usdz_round_trip_through_import() {
    use forma_core::usd::{export_usd_bytes, read_usd_bytes, UsdExportOptions, UsdFormat};
    let mut m = forma_core::primitives::make_box(2.0, 1.0, 0.5, 1);
    forma_core::uv_project::apply_uv_op(
        &mut m,
        forma_core::UvOp::Box { scale: 1.0, fit: false, origin: None, set: 0, faces: forma_core::UvFaces::All },
    )
    .expect("uv");
    for fmt in [UsdFormat::Usdc, UsdFormat::Usdz] {
        let opts = UsdExportOptions { format: fmt, ..UsdExportOptions::default() };
        let (bytes, _) = export_usd_bytes(&[("crate", &m, None)], "crate", &opts).expect("export");
        let (parts, _) = read_usd_bytes(&bytes, None).expect("import");
        assert_eq!(parts.len(), 1);
        let got = &parts[0].mesh;
        assert_eq!(got.faces.len(), m.faces.len(), "{fmt:?}");
        assert_eq!(got.verts.len(), m.verts.len(), "{fmt:?}");
        let (a, b) = (m.aabb(), got.aabb());
        assert!((a.size() - b.size()).len() < 1e-5, "{fmt:?} size {:?} vs {:?}", a.size(), b.size());
        assert!(got.faces.iter().all(|f| f.uvs.len() == f.verts.len()), "{fmt:?} UVs survive");
    }
}

/// A `.usda` opened by bare file name (`load("model.usda")` from the working directory) has an
/// empty parent path; textures beside it must still resolve. Cargo runs integration tests from
/// the package root, so a fixture path relative to it stands in for "below the working directory".
#[test]
fn usda_texture_resolves_against_an_empty_base_dir() {
    let rel = "tests/fixtures/jpeg/gray_16x16.jpg";
    let jpg = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).expect("fixture");
    let layer = format!(
        r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
)
def Mesh "m" (
    prepend apiSchemas = ["MaterialBindingAPI"]
)
{{
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (
        interpolation = "faceVarying"
    )
    rel material:binding = </Mat>
}}
def Material "Mat"
{{
    token outputs:surface.connect = </Mat/PS.outputs:surface>
    def Shader "PS"
    {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </Mat/Tex.outputs:rgb>
        token outputs:surface
    }}
    def Shader "Tex"
    {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @{rel}@
        float3 outputs:rgb
    }}
}}
"#
    );
    for base in ["", "."] {
        let (parts, rep) = forma_core::usd::read_usd_bytes(layer.as_bytes(), Some(std::path::Path::new(base))).expect("import");
        let tex = parts[0].mesh.materials[0]
            .base_color_tex
            .as_ref()
            .unwrap_or_else(|| panic!("base dir {base:?} must resolve: {rep:?}"));
        assert_eq!(tex.image.hash, forma_core::image::fnv1a64(&jpg));
    }
}
