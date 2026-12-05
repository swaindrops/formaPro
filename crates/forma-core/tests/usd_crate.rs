//! USD crate (`.usdc`) codec: reader against the AOUSD compliance assets, writer round trips,
//! file structure, legacy versions, USDZ packaging and fuzzing.
//!
//! Expected fixture values follow `file_formats/tests/test_binary.py` of the AOUSD
//! core-spec-supplemental repository (see `fixtures/usd/NOTICE`).
// The fixture sample values (3.14, 3.1415, 2.7182) are data, not approximations of constants.
#![allow(clippy::approx_constant, reason = "fixture sample values are data")]
use forma_core::decode::encode_png_rgba;
use forma_core::export::export_mesh_bytes_with_unit;
use forma_core::instancing::Trs;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::usd::sdf::half_to_f32;
use forma_core::usd::usdc_read::{crate_info, read_usdc, CrateInfo};
use forma_core::usd::usdc_write::{write_usdc, write_usdc_with_version, WRITE_VERSION};
use forma_core::usd::{
    build_layer, export_usd_bytes, export_usd_file, lz4, sniff, Layer, ListOp, SdfPath, Spec, SpecType, Specifier,
    UsdExportOptions, UsdFormat, UsdzArchive, Value, Variability,
};
use forma_core::{ImageRef, Material, PolyMesh, Scene, TexTransform, TextureRef, Unit, Wrap};

const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/usd");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIXTURE_DIR}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn fixtures() -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(FIXTURE_DIR)
        .expect("fixture dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == "usdc"))
        .map(|p| (p.file_name().expect("name").to_string_lossy().into_owned(), std::fs::read(&p).expect("read")))
        .collect();
    out.sort();
    assert!(out.len() >= 40, "expected the AOUSD fixtures, found {}", out.len());
    out
}

fn gen(name: &str) -> Layer {
    read_usdc(&fixture(&format!("gen_{name}.usdc"))).unwrap_or_else(|e| panic!("gen_{name}: {e}"))
}

fn p(s: &str) -> SdfPath {
    SdfPath::new(s).expect("path")
}

fn field<'a>(layer: &'a Layer, path: &str, name: &str) -> &'a Value {
    layer.field(&p(path), name).unwrap_or_else(|| panic!("no field {name} at {path}"))
}

fn default<'a>(layer: &'a Layer, path: &str) -> &'a Value {
    field(layer, path, "default")
}

fn unsupported(name: &str) -> Value {
    Value::Unsupported(name.into())
}

/// Bit-exact layer comparison: `Debug` output distinguishes `-0.0` from `0.0`, and the layer
/// `PartialEq` would reject NaN; the two together are checked where NaN is absent.
fn assert_same(a: &Layer, b: &Layer, what: &str) {
    let (da, db) = (format!("{a:#?}"), format!("{b:#?}"));
    if da != db {
        for (la, lb) in da.lines().zip(db.lines()) {
            assert_eq!(la, lb, "{what}: first differing line");
        }
        panic!("{what}: layers differ in length");
    }
}

fn strip_value(v: &Value) -> Option<Value> {
    match v {
        Value::Unsupported(_) => None,
        Value::Dictionary(items) => {
            Some(Value::Dictionary(items.iter().filter_map(|(k, v)| strip_value(v).map(|v| (k.clone(), v))).collect()))
        }
        other => Some(other.clone()),
    }
}

/// The layer without the fields the writer omits (`Unsupported` placeholders).
fn strip_unsupported(layer: &Layer) -> Layer {
    let mut out = layer.clone();
    for spec in out.specs.values_mut() {
        spec.fields = spec.fields.iter().filter_map(|(k, v)| strip_value(v).map(|v| (k.clone(), v))).collect();
    }
    out
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 24
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn opts(format: UsdFormat) -> UsdExportOptions {
    UsdExportOptions { format, ..Default::default() }
}

fn png_rgba(name: &str) -> ImageRef {
    let seed = name.bytes().fold(0u8, |a, b| a.wrapping_add(b));
    let px: Vec<u8> = (0..16).flat_map(|i| [i as u8 * 10, 100 + seed, 200, 128]).collect();
    ImageRef::from_bytes(name, encode_png_rgba(4, 4, &px)).expect("png")
}

fn jpeg(name: &str) -> ImageRef {
    ImageRef::from_bytes(name, include_bytes!("fixtures/jpeg/420_16x16.jpg").to_vec()).expect("jpeg")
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

fn multi_material() -> PolyMesh {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    let red = Material { name: "red".into(), color: [1.0, 0.0, 0.0, 1.0], ..Default::default() };
    let blue = Material { name: "blue".into(), color: [0.0, 0.0, 1.0, 0.5], ..Default::default() };
    m.materials = vec![red, blue, Material { name: "red".into(), metallic: 1.0, ..Default::default() }];
    for (i, f) in m.faces.iter_mut().enumerate() {
        f.mat_id = (i % 3) as u16;
    }
    m
}

/// Layers produced by part 1's `build_layer`: box, smooth cylinder, textured part,
/// multi-material part, and a scene with transforms.
fn built_layers() -> Vec<(&'static str, Layer)> {
    let o = opts(UsdFormat::Usdc);
    let boxm = make_box(1.0, 2.0, 3.0, 1);
    let cyl = make_cylinder(0.5, 1.0, 48, 1);
    let tex = textured();
    let multi = multi_material();
    let trs = Trs::from_translation_rot_deg_scale(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 90.0), Vec3::new(2.0, 2.0, 2.0));
    let scene = [("2box", &boxm, Some(Trs::IDENTITY)), ("my part", &cyl, Some(trs)), ("tex", &tex, Some(Trs::IDENTITY))];
    let z = UsdExportOptions { format: UsdFormat::Usdc, up_axis: 'z', unit: Unit::Millimeter };
    vec![
        ("box", build_layer(&[("part", &boxm, None)], "part", &o, "t").expect("box").layer),
        ("box_z_mm", build_layer(&[("part", &boxm, None)], "part", &z, "t").expect("box z").layer),
        ("cylinder", build_layer(&[("cyl", &cyl, None)], "cyl", &o, "t").expect("cyl").layer),
        ("textured", build_layer(&[("p", &tex, None)], "thing", &o, "thing_textures").expect("textured").layer),
        ("multi_material", build_layer(&[("part", &multi, None)], "part", &o, "t").expect("multi").layer),
        ("scene", build_layer(&scene, "my scene", &o, "t").expect("scene").layer),
    ]
}

/// A hand-built layer touching every `Value` variant and the writer's encoding branches.
fn synthetic_layer() -> Layer {
    let mut l = Layer::new();
    l.set_layer_field("defaultPrim", Value::Token("Root".into()));
    l.set_layer_field("metersPerUnit", Value::Double(0.01));
    l.set_layer_field("documentation", Value::String("multi\nline \"quoted\" \u{00e9}\u{4e16}".into()));
    l.set_layer_field(
        "customLayerData",
        Value::Dictionary(vec![
            ("empty".into(), Value::Dictionary(vec![])),
            (
                "nested".into(),
                Value::Dictionary(vec![
                    ("i".into(), Value::Int(-7)),
                    ("d".into(), Value::Double(0.1)),
                    ("arr".into(), Value::IntArray((0..40).collect())),
                    ("deeper".into(), Value::Dictionary(vec![("s".into(), Value::String("x".into()))])),
                    ("v".into(), Value::Vec3f([1.5, 2.0, 3.0])),
                    ("tokens".into(), Value::TokenArray(vec!["a".into(), "b".into()])),
                ]),
            ),
            ("flag".into(), Value::Bool(true)),
            ("emptyString".into(), Value::String(String::new())),
        ]),
    );
    let root = l.add_prim(&SdfPath::root(), "Root", Specifier::Def, "Xform").expect("root");
    let over = l.add_prim(&root, "Over", Specifier::Over, "").expect("over");
    l.add_prim(&root, "Class", Specifier::Class, "Scope").expect("class");
    l.set_field(&root, "apiSchemas", Value::TokenListOp(ListOp::prepend(vec!["MaterialBindingAPI".into()]))).expect("api");
    l.set_field(&root, "kind", Value::Token("component".into())).expect("kind");
    l.set_field(&root, "permission", Value::Permission(1)).expect("permission");
    l.set_field(
        &over,
        "variantSetNames",
        Value::StringListOp(ListOp {
            explicit: None,
            added: vec!["a".into()],
            prepended: vec!["b".into(), "c".into()],
            appended: vec!["d".into()],
            deleted: vec!["e".into()],
            ordered: vec!["f".into(), "g".into()],
        }),
    )
    .expect("listop");
    l.set_field(&over, "emptyExplicit", Value::TokenListOp(ListOp::explicit(vec![]))).expect("explicit");
    l.set_field(&over, "noOp", Value::PathListOp(ListOp::default())).expect("noop");
    l.set_field(&over, "pathVector", Value::PathVector(vec![p("/Root/Class"), p("/Elsewhere/Deep/Target.attr")])).expect("pv");
    l.set_field(&over, "emptyPathVector", Value::PathVector(vec![])).expect("pv");

    let values: Vec<(&str, &str, Value)> = vec![
        ("b0", "bool", Value::Bool(false)),
        ("b1", "bool", Value::Bool(true)),
        ("uc", "uchar", Value::UChar(255)),
        ("i_min", "int", Value::Int(i32::MIN)),
        ("i_max", "int", Value::Int(i32::MAX)),
        ("u_max", "uint", Value::UInt(u32::MAX)),
        ("i64_small", "int64", Value::Int64(-5)),
        ("i64_edge", "int64", Value::Int64(i64::from(i32::MIN))),
        ("i64_big", "int64", Value::Int64(i64::from(i32::MAX) + 1)),
        ("i64_min", "int64", Value::Int64(i64::MIN)),
        ("u64_small", "uint64", Value::UInt64(u64::from(u32::MAX))),
        ("u64_big", "uint64", Value::UInt64(u64::MAX)),
        ("half", "half", Value::Half(0x4248)),
        ("f", "float", Value::Float(3.1415)),
        ("f_negzero", "float", Value::Float(-0.0)),
        ("f_inf", "float", Value::Float(f32::NEG_INFINITY)),
        ("d_inline", "double", Value::Double(0.5)),
        ("d_full", "double", Value::Double(0.1)),
        ("d_negzero", "double", Value::Double(-0.0)),
        ("d_inf", "double", Value::Double(f64::INFINITY)),
        ("d_tiny", "double", Value::Double(f64::MIN_POSITIVE)),
        ("s", "string", Value::String("Hello/World".into())),
        ("s_empty", "string", Value::String(String::new())),
        ("t", "token", Value::Token("faceVarying".into())),
        ("t_empty", "token", Value::Token(String::new())),
        ("a", "asset", Value::Asset("./textures/a b.png".into())),
        ("v2f", "float2", Value::Vec2f([3.14, 4.824])),
        ("v2f_inline", "float2", Value::Vec2f([0.0, 1.0])),
        ("v3f", "float3", Value::Vec3f([0.25, -127.0, 127.0])),
        ("v3f_inline", "float3", Value::Vec3f([-128.0, 0.0, 127.0])),
        ("v3f_negzero", "float3", Value::Vec3f([-0.0, 0.0, 1.0])),
        ("v3f_edge", "float3", Value::Vec3f([128.0, 0.0, 0.0])),
        ("v4f", "float4", Value::Vec4f([1.0, 2.0, 3.0, 4.5])),
        ("v4f_inline", "float4", Value::Vec4f([1.0, 2.0, 3.0, -4.0])),
        ("v2d", "double2", Value::Vec2d([3.14, 4.824])),
        ("v2d_inline", "double2", Value::Vec2d([-1.0, 1.0])),
        ("v3d", "double3", Value::Vec3d([1e300, -1e-300, 0.0])),
        ("v3d_negzero", "double3", Value::Vec3d([0.0, -0.0, 0.0])),
        ("v4d", "double4", Value::Vec4d([0.5, 0.0, 0.0, 0.0])),
        ("v4d_inline", "double4", Value::Vec4d([0.0, 0.0, 0.0, 0.0])),
        ("v2i", "int2", Value::Vec2i([4, 5])),
        ("v3i", "int3", Value::Vec3i([-128, 127, 0])),
        ("v3i_big", "int3", Value::Vec3i([128, 0, 0])),
        ("v4i", "int4", Value::Vec4i([i32::MIN, i32::MAX, 0, -129])),
        ("qf", "quatf", Value::Quatf([4.824, 1.225, 5.247, 3.14])),
        ("qf_identity", "quatf", Value::Quatf([0.0, 0.0, 0.0, 1.0])),
        ("qd", "quatd", Value::Quatd([4.824, 1.225, 5.247, 3.14])),
        (
            "m_identity",
            "matrix4d",
            Value::Matrix4d([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ),
        (
            "m_diag",
            "matrix4d",
            Value::Matrix4d([2.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 127.0]),
        ),
        (
            "m_diag_frac",
            "matrix4d",
            Value::Matrix4d([2.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ),
        (
            "m_negzero",
            "matrix4d",
            Value::Matrix4d([1.0, -0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        ),
        (
            "m_full",
            "matrix4d",
            Value::Matrix4d([1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0, 3.0, 6.0, 9.0, 12.0, 4.0, 8.0, 12.0, 16.0]),
        ),
        ("ba", "bool[]", Value::BoolArray(vec![false, false, true, false, false])),
        ("ba_empty", "bool[]", Value::BoolArray(vec![])),
        ("ia_small", "int[]", Value::IntArray(vec![i32::MIN + 1, 0, 1, 2, 3, 4, i32::MAX])),
        ("ia_15", "int[]", Value::IntArray((0..15).collect())),
        ("ia_16", "int[]", Value::IntArray((0..16).map(|i| i * i * 1000 - 7).collect())),
        ("ia_big", "int[]", Value::IntArray((0..5000).map(|i| (i * 37) % 911 - 400).collect())),
        ("ia_const", "int[]", Value::IntArray(vec![4; 1000])),
        ("ia_extreme", "int[]", Value::IntArray((0..64).map(|i| if i % 2 == 0 { i32::MIN } else { i32::MAX }).collect())),
        ("ia_empty", "int[]", Value::IntArray(vec![])),
        ("fa", "float[]", Value::FloatArray(vec![-3.1415, 2.7182, 1.618, -0.0, f32::MAX])),
        ("fa_long", "float[]", Value::FloatArray((0..100).map(|i| i as f32 * 0.25).collect())),
        ("fa_empty", "float[]", Value::FloatArray(vec![])),
        ("da", "double[]", Value::DoubleArray(vec![-3.1415, 2.7182, 1.618, -0.0, f64::MAX])),
        ("da_long", "double[]", Value::DoubleArray((0..40).map(f64::from).collect())),
        ("ta", "token[]", Value::TokenArray(vec!["xformOp:transform".into(), String::new(), "x".into()])),
        ("ta_empty", "token[]", Value::TokenArray(vec![])),
        ("sa", "string[]", Value::StringArray(vec!["Hello/World".into(), "Good/Bye".into()])),
        ("aa", "asset[]", Value::AssetArray(vec!["a.png".into(), "b.png".into()])),
        ("v2fa", "float2[]", Value::Vec2fArray(vec![[3.14, 4.824], [0.0, 1.0], [3.14, 4.824]])),
        ("v3fa", "float3[]", Value::Vec3fArray((0..33).map(|i| [i as f32, -(i as f32) * 0.5, 1e-20]).collect())),
        ("v4fa", "float4[]", Value::Vec4fArray(vec![[1.0, 2.0, 3.0, 4.0]])),
        ("v2da", "double2[]", Value::Vec2dArray(vec![[3.14, 4.824], [0.0, 1.0]])),
        ("v3da", "double3[]", Value::Vec3dArray(vec![[3.14, 4.824, 1.225], [0.0, 1.0, 2.0]])),
        ("v3da_empty", "double3[]", Value::Vec3dArray(vec![])),
        ("ma", "matrix4d[]", Value::Matrix4dArray(vec![[0.5; 16], [1.0; 16]])),
        ("block", "float", Value::ValueBlock),
    ];
    for (name, type_name, value) in values {
        l.add_attribute(&root, name, type_name, Variability::Varying, Some(value)).expect("attr");
    }
    let uniform = l.add_attribute(&root, "primvars:st", "texCoord2f[]", Variability::Uniform, None).expect("uniform");
    l.set_field(&uniform, "interpolation", Value::Token("faceVarying".into())).expect("interp");
    l.connect(&uniform, vec![p("/Root/Over.outputs:result"), p("/Root")]).expect("connect");
    l.add_relationship(&root, "material:binding", vec![p("/Root/Looks/Mat")]).expect("rel");
    // Forms the model does not interpret, on variant paths (as OpenUSD writes them).
    let mut set = Spec::new(SpecType::Other(11));
    set.set("variantChildren", Value::TokenVector(vec!["eggs".into(), "spam".into()]));
    l.specs.insert(p("/Root{foo=}"), set);
    l.specs.insert(p("/Root{foo=eggs}"), Spec::new(SpecType::Other(10)));
    let mut child = Spec::new(SpecType::Prim);
    child.set("specifier", Value::Specifier(Specifier::Def));
    l.specs.insert(p("/Root{foo=eggs}Child"), child);
    let mut prop = Spec::new(SpecType::Attribute);
    prop.set("typeName", Value::Token("int".into()));
    prop.set("default", Value::Int(3));
    l.specs.insert(p("/Root{foo=eggs}Child.size"), prop);
    l.specs.insert(p("/Root.rel[/Root/Over].attr"), Spec::new(SpecType::Attribute));
    l.specs.insert(p("/Root.rel[/Root/Over]"), Spec::new(SpecType::Other(9)));
    l
}

// ---------------------------------------------------------------------------------------
// Reader: AOUSD fixtures
// ---------------------------------------------------------------------------------------

#[test]
fn every_fixture_parses() {
    for (name, bytes) in fixtures() {
        assert_eq!(sniff(&bytes), Some(UsdFormat::Usdc), "{name}");
        let info = crate_info(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(info.version.0, 0, "{name}");
        assert!((7..=12).contains(&info.version.1), "{name}: {:?}", info.version);
        let layer = read_usdc(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let root = layer.pseudo_root().unwrap_or_else(|| panic!("{name}: no pseudo-root"));
        assert_eq!(root.spec_type, SpecType::PseudoRoot, "{name}");
        // Hierarchy fields agree with the specs that exist.
        for (path, spec) in &layer.specs {
            if path.as_str().contains('{') {
                continue;
            }
            for child in spec.children("primChildren") {
                assert!(layer.specs.contains_key(&path.child(&child)), "{name}: {path} lists missing child {child}");
            }
            for prop in spec.children("properties") {
                assert!(layer.specs.contains_key(&path.property(&prop)), "{name}: {path} lists missing property {prop}");
            }
        }
    }
}

#[test]
fn fixture_versions() {
    assert_eq!(crate_info(&fixture("ball.maya.usdc")).unwrap().version, (0, 7, 0));
    assert_eq!(crate_info(&fixture("gen_int.usdc")).unwrap().version, (0, 10, 0));
    assert_eq!(crate_info(&fixture("gen_relocates.usdc")).unwrap().version, (0, 11, 0));
    assert_eq!(crate_info(&fixture("gen_splines.usdc")).unwrap().version, (0, 12, 0));
}

#[test]
fn fixture_scalars_and_arrays() {
    let l = gen("bool");
    assert!(l.field(&p("/root.unset"), "default").is_none());
    assert!(l.field(&p("/root.array:unset"), "default").is_none());
    assert_eq!(default(&l, "/root.single"), &Value::Bool(true));
    assert_eq!(default(&l, "/root.array"), &Value::BoolArray(vec![false, false, true, false, false]));
    assert_eq!(field(&l, "/root.array", "variability"), &Value::Variability(Variability::Uniform));
    assert_eq!(field(&l, "/root.array", "typeName"), &Value::Token("bool[]".into()));
    assert_eq!(l.spec(&p("/root.array")).unwrap().spec_type, SpecType::Attribute);
    assert_eq!(l.spec(&p("/root")).unwrap().spec_type, SpecType::Prim);
    assert_eq!(field(&l, "/root", "specifier"), &Value::Specifier(Specifier::Def));
    assert_eq!(
        field(&l, "/root", "properties"),
        &Value::TokenVector(vec!["unset".into(), "single".into(), "array:unset".into(), "array".into()])
    );
    assert_eq!(field(&l, "/", "primChildren"), &Value::TokenVector(vec!["root".into()]));

    let l = gen("uchar");
    assert_eq!(default(&l, "/root.single"), &Value::UChar(255));
    assert_eq!(default(&l, "/root.array"), &unsupported("uchar[]"));

    let l = gen("int");
    assert_eq!(default(&l, "/root.single"), &Value::Int(-2_147_483_647));
    assert_eq!(default(&l, "/root.array"), &Value::IntArray(vec![-2_147_483_647, 0, 1, 2, 3, 4, 2_147_483_647]));

    let l = gen("uint");
    assert_eq!(default(&l, "/root.single"), &Value::UInt(4_294_967_295));
    assert_eq!(default(&l, "/root.array"), &unsupported("uint[]"));

    let l = gen("int64");
    assert_eq!(default(&l, "/root.single"), &Value::Int64(-9_223_372_036_854_775_807));
    assert_eq!(default(&l, "/root.array"), &unsupported("int64[]"));

    let l = gen("uint64");
    assert_eq!(default(&l, "/root.single"), &Value::UInt64(18_446_744_073_709_551_615));
    assert_eq!(default(&l, "/root.array"), &unsupported("uint64[]"));
}

#[test]
fn fixture_floats() {
    let l = gen("float");
    assert_eq!(default(&l, "/root.single"), &Value::Float(3.1415));
    // Compressed float arrays: lookup-table and integer encodings.
    assert_eq!(default(&l, "/root.array:lut"), &Value::FloatArray(vec![-3.1415, 2.7182, 1.618]));
    assert_eq!(default(&l, "/root.array:ints"), &Value::FloatArray(vec![-1.0, 0.0, 1.0]));

    let l = gen("double");
    assert_eq!(default(&l, "/root.single"), &Value::Double(3.1415));
    assert_eq!(default(&l, "/root.array:lut"), &Value::DoubleArray(vec![-3.1415, 2.7182, 1.618]));
    assert_eq!(default(&l, "/root.array:ints"), &Value::DoubleArray(vec![-1.0, 0.0, 1.0]));

    let l = gen("half");
    match default(&l, "/root.single") {
        Value::Half(h) => assert!((half_to_f32(*h) - 3.1415).abs() < 0.01, "half {h:#x}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(default(&l, "/root.array:lut"), &unsupported("half[]"));
    assert_eq!(default(&l, "/root.array:ints"), &unsupported("half[]"));
}

#[test]
fn fixture_strings_tokens_assets() {
    let hw = "Hello/World".to_string();
    let both = vec![hw.clone(), "Good/Bye".to_string()];
    let l = gen("string");
    assert_eq!(default(&l, "/root.single"), &Value::String(hw.clone()));
    assert_eq!(default(&l, "/root.array"), &Value::StringArray(both.clone()));
    let l = gen("token");
    assert_eq!(default(&l, "/root.single"), &Value::Token(hw.clone()));
    assert_eq!(default(&l, "/root.array"), &Value::TokenArray(both.clone()));
    let l = gen("assetpath");
    assert_eq!(default(&l, "/root.single"), &Value::Asset(hw));
    assert_eq!(default(&l, "/root.array"), &Value::AssetArray(both));
}

#[test]
fn fixture_matrices() {
    let single: [f64; 16] = std::array::from_fn(|k| ((k / 4 + 1) * (k % 4 + 1)) as f64);
    let identity: [f64; 16] = std::array::from_fn(|k| if k / 4 == k % 4 { 1.0 } else { 0.0 });
    let l = gen("matrix4d");
    assert_eq!(default(&l, "/root.single"), &Value::Matrix4d(single));
    assert_eq!(default(&l, "/root.inlined"), &Value::Matrix4d(identity));
    assert_eq!(default(&l, "/root.array"), &Value::Matrix4dArray(vec![single, single]));
    for (name, ty) in [("matrix2d", "matrix2d"), ("matrix3d", "matrix3d")] {
        let l = gen(name);
        assert_eq!(default(&l, "/root.single"), &unsupported(ty));
        assert_eq!(default(&l, "/root.inlined"), &unsupported(ty));
        assert_eq!(default(&l, "/root.array"), &unsupported(&format!("{ty}[]")));
    }
}

#[test]
fn fixture_vectors_and_quaternions() {
    let s64 = [3.14f64, 4.824, 1.225, 5.247];
    let s32 = [3.14f32, 4.824, 1.225, 5.247];
    let i64v = [0.0f64, 1.0, 2.0, 3.0];
    let i32v = [0.0f32, 1.0, 2.0, 3.0];

    let l = gen("vec2d");
    assert_eq!(default(&l, "/root.single"), &Value::Vec2d([s64[0], s64[1]]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec2d([0.0, 1.0]));
    assert_eq!(default(&l, "/root.array"), &Value::Vec2dArray(vec![[s64[0], s64[1]], [0.0, 1.0], [s64[0], s64[1]]]));
    let l = gen("vec3d");
    let s3 = [s64[0], s64[1], s64[2]];
    assert_eq!(default(&l, "/root.single"), &Value::Vec3d(s3));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec3d([0.0, 1.0, 2.0]));
    assert_eq!(default(&l, "/root.array"), &Value::Vec3dArray(vec![s3, [0.0, 1.0, 2.0], s3]));
    let l = gen("vec4d");
    assert_eq!(default(&l, "/root.single"), &Value::Vec4d(s64));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec4d(i64v));
    assert_eq!(default(&l, "/root.array"), &unsupported("double4[]"));

    let l = gen("vec2f");
    assert_eq!(default(&l, "/root.single"), &Value::Vec2f([s32[0], s32[1]]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec2f([0.0, 1.0]));
    assert_eq!(default(&l, "/root.array"), &Value::Vec2fArray(vec![[s32[0], s32[1]], [0.0, 1.0], [s32[0], s32[1]]]));
    let l = gen("vec3f");
    let f3 = [s32[0], s32[1], s32[2]];
    assert_eq!(default(&l, "/root.single"), &Value::Vec3f(f3));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec3f([0.0, 1.0, 2.0]));
    assert_eq!(default(&l, "/root.array"), &Value::Vec3fArray(vec![f3, [0.0, 1.0, 2.0], f3]));
    let l = gen("vec4f");
    assert_eq!(default(&l, "/root.single"), &Value::Vec4f(s32));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec4f(i32v));
    assert_eq!(default(&l, "/root.array"), &Value::Vec4fArray(vec![s32, i32v, s32]));

    // Integer vectors hold the ceiling of the float sample values.
    let l = gen("vec2i");
    assert_eq!(default(&l, "/root.single"), &Value::Vec2i([4, 5]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec2i([0, 1]));
    assert_eq!(default(&l, "/root.array"), &unsupported("int2[]"));
    let l = gen("vec3i");
    assert_eq!(default(&l, "/root.single"), &Value::Vec3i([4, 5, 2]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec3i([0, 1, 2]));
    let l = gen("vec4i");
    assert_eq!(default(&l, "/root.single"), &Value::Vec4i([4, 5, 2, 6]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Vec4i([0, 1, 2, 3]));

    for (name, ty) in [("vec2h", "half2"), ("vec3h", "half3"), ("vec4h", "half4"), ("quath", "quath")] {
        let l = gen(name);
        assert_eq!(default(&l, "/root.single"), &unsupported(ty), "{name}");
        assert_eq!(default(&l, "/root.inlined"), &unsupported(ty), "{name}");
        assert_eq!(default(&l, "/root.array"), &unsupported(&format!("{ty}[]")), "{name}");
    }

    // Quaternions are stored (i, j, k, real): the sample (3.14, 4.824, 1.225, 5.247) is (w, i, j, k).
    let l = gen("quatd");
    assert_eq!(default(&l, "/root.single"), &Value::Quatd([4.824, 1.225, 5.247, 3.14]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Quatd([1.0, 2.0, 3.0, 0.0]));
    assert_eq!(default(&l, "/root.array"), &unsupported("quatd[]"));
    let l = gen("quatf");
    assert_eq!(default(&l, "/root.single"), &Value::Quatf([4.824, 1.225, 5.247, 3.14]));
    assert_eq!(default(&l, "/root.inlined"), &Value::Quatf([1.0, 2.0, 3.0, 0.0]));
}

#[test]
fn fixture_structural_types() {
    let l = gen("dict");
    assert_eq!(
        field(&l, "/", "customLayerData"),
        &Value::Dictionary(vec![(
            "Apple".into(),
            Value::Dictionary(vec![("preferredIblVersion".into(), Value::Int(2))])
        )])
    );

    let l = gen("permissions");
    assert_eq!(field(&l, "/Specialize", "permission"), &Value::Permission(1));

    let l = gen("variants");
    assert_eq!(field(&l, "/", "primChildren"), &Value::TokenVector(vec!["root".into()]));
    assert_eq!(field(&l, "/root", "specifier"), &Value::Specifier(Specifier::Def));
    assert_eq!(field(&l, "/root", "variantSetNames"), &Value::StringListOp(ListOp::prepend(vec!["foo".into()])));
    assert_eq!(field(&l, "/root", "variantSelection"), &unsupported("VariantSelectionMap"));
    assert_eq!(field(&l, "/root", "variantSetChildren"), &Value::TokenVector(vec!["foo".into()]));
    // Variant set and variant specs keep their crate form codes and path syntax.
    assert_eq!(l.spec(&p("/root{foo=}")).unwrap().spec_type, SpecType::Other(11));
    assert_eq!(field(&l, "/root{foo=}", "variantChildren"), &Value::TokenVector(vec!["eggs".into(), "spam".into()]));
    assert_eq!(l.spec(&p("/root{foo=eggs}")).unwrap().spec_type, SpecType::Other(10));
    assert_eq!(l.spec(&p("/root{foo=spam}")).unwrap().spec_type, SpecType::Other(10));
    assert_eq!(l.specs.len(), 5);

    let l = gen("listops");
    assert_eq!(field(&l, "/root", "apiSchemas"), &Value::TokenListOp(ListOp::explicit(vec!["MaterialBindingAPI".into()])));
    assert_eq!(field(&l, "/root", "references"), &unsupported("ReferenceListOp"));
    assert_eq!(field(&l, "/root", "payload"), &unsupported("PayloadListOp"));
    assert_eq!(l.spec(&p("/root.foo")).unwrap().spec_type, SpecType::Relationship);
    assert_eq!(field(&l, "/root.foo", "targetPaths"), &Value::PathListOp(ListOp::explicit(vec![p("/eggs"), p("/spam")])));

    let l = gen("vectors");
    assert_eq!(field(&l, "/", "subLayers"), &unsupported("StringVector"));
    assert_eq!(field(&l, "/", "subLayerOffsets"), &unsupported("LayerOffsetVector"));
    assert_eq!(field(&l, "/", "primChildren"), &Value::TokenVector(vec![]));
}

#[test]
fn fixture_skipped_types_keep_their_neighbours() {
    let l = gen("timesamples");
    assert_eq!(field(&l, "/root.animated", "timeSamples"), &unsupported("TimeSamples"));
    assert_eq!(field(&l, "/root.animated", "typeName"), &Value::Token("float".into()));

    let l = gen("timecodes");
    assert_eq!(default(&l, "/root.single"), &unsupported("TimeCode"));
    assert_eq!(default(&l, "/root.array"), &unsupported("TimeCode[]"));

    let l = gen("pathexpression");
    assert_eq!(default(&l, "/root.single"), &unsupported("PathExpression"));
    assert_eq!(default(&l, "/root.array"), &unsupported("PathExpression[]"));

    let l = gen("relocates");
    assert_eq!(field(&l, "/", "layerRelocates"), &unsupported("Relocates"));

    // The USDA twin declares `custom double myAttr` with a spline on prim `MyPrim`.
    let twin = String::from_utf8(fixture("gen_splines.usda")).unwrap();
    assert!(twin.contains("def \"MyPrim\"") && twin.contains("custom double myAttr") && twin.contains("myAttr.spline"));
    let l = gen("splines");
    assert_eq!(field(&l, "/", "primChildren"), &Value::TokenVector(vec!["MyPrim".into()]));
    assert_eq!(field(&l, "/MyPrim", "properties"), &Value::TokenVector(vec!["myAttr".into()]));
    assert_eq!(field(&l, "/MyPrim.myAttr", "custom"), &Value::Bool(true));
    assert_eq!(field(&l, "/MyPrim.myAttr", "typeName"), &Value::Token("double".into()));
    assert_eq!(field(&l, "/MyPrim.myAttr", "spline"), &unsupported("Spline"));
}

#[test]
fn real_asset_meshes_are_consistent() {
    let l = read_usdc(&fixture("ball.maya.usdc")).expect("ball");
    let mut meshes = 0;
    let mut total_faces = 0usize;
    for (path, spec) in &l.specs {
        if spec.spec_type != SpecType::Prim || spec.type_name() != Some("Mesh") {
            continue;
        }
        meshes += 1;
        let points = match l.field(&path.property("points"), "default") {
            Some(Value::Vec3fArray(v)) => v,
            other => panic!("{path}.points: {other:?}"),
        };
        let counts = match l.field(&path.property("faceVertexCounts"), "default") {
            Some(Value::IntArray(v)) => v,
            other => panic!("{path}.faceVertexCounts: {other:?}"),
        };
        let indices = match l.field(&path.property("faceVertexIndices"), "default") {
            Some(Value::IntArray(v)) => v,
            other => panic!("{path}.faceVertexIndices: {other:?}"),
        };
        assert!(!points.is_empty() && !counts.is_empty());
        assert!(counts.iter().all(|&c| c >= 3), "{path}: face with fewer than 3 vertices");
        assert_eq!(counts.iter().map(|&c| c as usize).sum::<usize>(), indices.len(), "{path}");
        assert!(indices.iter().all(|&i| i >= 0 && (i as usize) < points.len()), "{path}: index out of range");
        assert!(points.iter().flatten().all(|c| c.is_finite()));
        // Every point is referenced: the mesh has no stray vertices.
        let mut used = vec![false; points.len()];
        for &i in indices {
            used[i as usize] = true;
        }
        assert!(used.iter().all(|&u| u), "{path}: unreferenced points");
        // The authored extent bounds the points.
        if let Some(Value::Vec3fArray(ext)) = l.field(&path.property("extent"), "default") {
            assert_eq!(ext.len(), 2);
            for pt in points {
                for k in 0..3 {
                    assert!(pt[k] >= ext[0][k] - 1e-4 && pt[k] <= ext[1][k] + 1e-4, "{path}: point outside extent");
                }
            }
        }
        assert_eq!(l.spec(&path.property("points")).unwrap().type_name(), Some("point3f[]"));
        total_faces += counts.len();
    }
    assert!(meshes >= 1, "no Mesh prim found; prims: {:?}", l.specs.keys().take(20).collect::<Vec<_>>());
    assert!(total_faces >= 100, "faces {total_faces}");
    assert!(l.pseudo_root().unwrap().get("defaultPrim").is_some() || l.pseudo_root().unwrap().get("primChildren").is_some());
}

// ---------------------------------------------------------------------------------------
// Writer: round trips
// ---------------------------------------------------------------------------------------

#[test]
fn built_layers_round_trip() {
    for (name, layer) in built_layers() {
        let bytes = write_usdc(&layer).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(sniff(&bytes), Some(UsdFormat::Usdc));
        let back = read_usdc(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_same(&back, &layer, name);
        assert!(back == layer, "{name}");
        // Second generation is byte-identical: the writer is a fixed point of read/write.
        assert_eq!(write_usdc(&back).unwrap(), bytes, "{name}: rewrite differs");
    }
}

#[test]
fn synthetic_layer_round_trips_bit_exactly() {
    let layer = synthetic_layer();
    let bytes = write_usdc(&layer).expect("write");
    let back = read_usdc(&bytes).expect("read");
    assert_same(&back, &layer, "synthetic");
    assert!(back == layer);
    // Field order within each spec is preserved.
    for (path, spec) in &layer.specs {
        let names: Vec<&String> = spec.fields.iter().map(|(k, _)| k).collect();
        let got: Vec<&String> = back.specs[path].fields.iter().map(|(k, _)| k).collect();
        assert_eq!(names, got, "{path}");
    }
}

#[test]
fn nan_payloads_survive() {
    let weird32 = f32::from_bits(0x7fc1_2345);
    let weird64 = f64::from_bits(0xfff8_0000_dead_beef);
    let mut l = Layer::new();
    let root = l.add_prim(&SdfPath::root(), "N", Specifier::Def, "").unwrap();
    l.add_attribute(&root, "f", "float", Variability::Varying, Some(Value::Float(weird32))).unwrap();
    l.add_attribute(&root, "d", "double", Variability::Varying, Some(Value::Double(weird64))).unwrap();
    l.add_attribute(&root, "dn", "double", Variability::Varying, Some(Value::Double(f64::NAN))).unwrap();
    l.add_attribute(&root, "v", "float3", Variability::Varying, Some(Value::Vec3f([weird32, 0.0, 1.0]))).unwrap();
    l.add_attribute(&root, "a", "double[]", Variability::Varying, Some(Value::DoubleArray(vec![weird64, 1.0]))).unwrap();
    let back = read_usdc(&write_usdc(&l).unwrap()).unwrap();
    match default(&back, "/N.f") {
        Value::Float(x) => assert_eq!(x.to_bits(), weird32.to_bits()),
        other => panic!("{other:?}"),
    }
    match default(&back, "/N.d") {
        Value::Double(x) => assert_eq!(x.to_bits(), weird64.to_bits()),
        other => panic!("{other:?}"),
    }
    match default(&back, "/N.dn") {
        Value::Double(x) => assert_eq!(x.to_bits(), f64::NAN.to_bits()),
        other => panic!("{other:?}"),
    }
    match default(&back, "/N.v") {
        Value::Vec3f(v) => assert_eq!(v[0].to_bits(), weird32.to_bits()),
        other => panic!("{other:?}"),
    }
    match default(&back, "/N.a") {
        Value::DoubleArray(v) => assert_eq!(v[0].to_bits(), weird64.to_bits()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn fixtures_round_trip() {
    for (name, bytes) in fixtures() {
        let first = read_usdc(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let written = write_usdc(&first).unwrap_or_else(|e| panic!("{name}: write: {e}"));
        let second = read_usdc(&written).unwrap_or_else(|e| panic!("{name}: reread: {e}"));
        let expect = strip_unsupported(&first);
        assert_same(&second, &expect, &name);
        assert!(second == expect, "{name}");
        assert_eq!(crate_info(&written).unwrap().version, WRITE_VERSION);
    }
}

#[test]
fn unsupported_values_are_omitted_on_write() {
    let mut l = Layer::new();
    let root = l.add_prim(&SdfPath::root(), "A", Specifier::Def, "").unwrap();
    l.set_field(&root, "timeSamples", Value::Unsupported("TimeSamples".into())).unwrap();
    l.set_field(&root, "kind", Value::Token("group".into())).unwrap();
    l.set_layer_field(
        "customLayerData",
        Value::Dictionary(vec![("x".into(), Value::Unsupported("Spline".into())), ("y".into(), Value::Int(1))]),
    );
    let back = read_usdc(&write_usdc(&l).unwrap()).unwrap();
    assert_same(&back, &strip_unsupported(&l), "omitted");
    assert!(back.field(&root, "timeSamples").is_none());
    assert_eq!(back.field(&root, "kind"), Some(&Value::Token("group".into())));
    assert_eq!(field(&back, "/", "customLayerData"), &Value::Dictionary(vec![("y".into(), Value::Int(1))]));
}

#[test]
fn writer_rejects_what_it_cannot_encode() {
    let mut l = Layer::new();
    l.set_layer_field("bad", Value::Token("nul\0inside".into()));
    assert!(write_usdc(&l).is_err());
    let mut l = Layer::new();
    l.specs.insert(p("/A//B"), Spec::new(SpecType::Prim));
    assert!(write_usdc(&l).is_err());
    let mut l = Layer::new();
    l.specs.insert(p("/A{unclosed"), Spec::new(SpecType::Prim));
    assert!(write_usdc(&l).is_err());
    assert!(write_usdc_with_version(&Layer::new(), (0, 3, 0)).is_err());
    assert!(write_usdc_with_version(&Layer::new(), (0, 9, 0)).is_err());
    assert!(write_usdc_with_version(&Layer::new(), (1, 8, 0)).is_err());
    // Deep nesting is refused rather than overflowing the stack.
    let mut v = Value::Int(1);
    for _ in 0..200 {
        v = Value::Dictionary(vec![("k".into(), v)]);
    }
    let mut l = Layer::new();
    l.set_layer_field("deep", v);
    assert!(write_usdc(&l).is_err());
}

#[test]
fn empty_and_minimal_layers() {
    let l = Layer::new();
    let bytes = write_usdc(&l).unwrap();
    assert_same(&read_usdc(&bytes).unwrap(), &l, "empty");
    // No specs at all.
    let none = Layer { specs: Default::default() };
    let back = read_usdc(&write_usdc(&none).unwrap()).unwrap();
    assert!(back.specs.is_empty());
}

#[test]
fn legacy_versions_round_trip() {
    let mut layers = built_layers();
    layers.push(("synthetic", synthetic_layer()));
    for minor in 4..=8u8 {
        for (name, layer) in &layers {
            let bytes = write_usdc_with_version(layer, (0, minor, 0)).unwrap_or_else(|e| panic!("{name} 0.{minor}: {e}"));
            assert_eq!(crate_info(&bytes).unwrap().version, (0, minor, 0));
            let back = read_usdc(&bytes).unwrap_or_else(|e| panic!("{name} 0.{minor}: {e}"));
            assert_same(&back, layer, &format!("{name} 0.{minor}"));
        }
    }
    // The layouts really differ: rank word (< 0.5), 32-bit counts (< 0.7), compression (>= 0.5).
    let l = &layers.last().unwrap().1;
    let sizes: Vec<usize> = (4..=8u8).map(|m| write_usdc_with_version(l, (0, m, 0)).unwrap().len()).collect();
    assert!(sizes[0] > sizes[1], "0.4 has no integer compression: {sizes:?}");
    assert_eq!(sizes[1], sizes[2]);
    assert!(sizes[3] > sizes[2], "0.7 widens array counts: {sizes:?}");
    assert_eq!(sizes[3], sizes[4]);
}

#[test]
fn version_gate() {
    let good = write_usdc(&synthetic_layer()).unwrap();
    for (version, ok) in [
        ((0u8, 3u8, 0u8), false),
        ((0, 4, 0), true),
        ((0, 12, 0), true),
        ((0, 13, 0), true),
        ((0, 14, 0), false),
        ((1, 0, 0), false),
    ] {
        let mut b = good.clone();
        b[8] = version.0;
        b[9] = version.1;
        b[10] = version.2;
        // Only the gate is under test: versions that pass it may still fail to decode, since
        // the array layout of this 0.8.0 file is not what 0.4.0 to 0.6.0 declare.
        let r = read_usdc(&b);
        if ok {
            assert!(!matches!(&r, Err(e) if e.contains("unsupported crate version")), "{version:?}");
        } else {
            assert!(r.unwrap_err().contains("unsupported crate version"), "{version:?}");
        }
    }
    assert!(read_usdc(b"PXR-USDA").is_err());
    assert!(read_usdc(b"").is_err());
    assert!(read_usdc(b"#usda 1.0\n").unwrap_err().contains("not a crate file"));
}

// ---------------------------------------------------------------------------------------
// Writer: file structure
// ---------------------------------------------------------------------------------------

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Value representations of the `FIELDS` section.
fn field_reps(bytes: &[u8], info: &CrateInfo) -> Vec<u64> {
    let s = info.sections.iter().find(|s| s.name == "FIELDS").expect("FIELDS");
    let start = s.start as usize;
    let n = u64_at(bytes, start) as usize;
    let names = u64_at(bytes, start + 8) as usize;
    let reps_at = start + 16 + names;
    let size = u64_at(bytes, reps_at) as usize;
    assert_eq!(reps_at + 8 + size, start + s.size as usize, "FIELDS section size");
    if n == 0 {
        return Vec::new();
    }
    let raw = lz4::decompress(&bytes[reps_at + 8..reps_at + 8 + size], n * 8).expect("reps");
    assert_eq!(raw.len(), n * 8);
    raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes"))).collect()
}

fn check_structure(name: &str, bytes: &[u8]) {
    assert_eq!(&bytes[..8], b"PXR-USDC", "{name}");
    assert_eq!(&bytes[8..16], &[0, 8, 0, 0, 0, 0, 0, 0], "{name}: version bytes");
    assert!(bytes[24..88].iter().all(|&b| b == 0), "{name}: reserved bootstrap bytes");
    let info = crate_info(bytes).expect("info");
    assert_eq!(info.version, WRITE_VERSION);
    let names: Vec<&str> = info.sections.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["TOKENS", "STRINGS", "FIELDS", "FIELDSETS", "PATHS", "SPECS"], "{name}");
    // Sections: after the bootstrap, in order, contiguous, non-overlapping, ending at the TOC.
    let mut prev_end = 88u64;
    for s in &info.sections {
        assert!(s.size > 0, "{name}: empty section {}", s.name);
        assert!(s.start >= prev_end, "{name}: section {} overlaps", s.name);
        prev_end = s.start + s.size;
        assert!(prev_end <= info.toc_offset, "{name}: section {} runs into the TOC", s.name);
    }
    assert_eq!(prev_end, info.toc_offset, "{name}: gap before the TOC");
    for w in info.sections.windows(2) {
        assert_eq!(w[0].start + w[0].size, w[1].start, "{name}: sections are contiguous");
    }
    // The TOC is the last thing in the file.
    assert_eq!(info.toc_offset as usize + 8 + 32 * info.sections.len(), bytes.len(), "{name}");
    // Value data lives between the bootstrap and the first section; arrays are 8-byte aligned.
    let first = info.sections[0].start;
    let mut arrays = 0;
    for rep in field_reps(bytes, &info) {
        let payload = rep & ((1 << 48) - 1);
        let (array, inlined, compressed) = (rep >> 63 & 1 == 1, rep >> 62 & 1 == 1, rep >> 61 & 1 == 1);
        assert!(!(array && inlined), "{name}: inlined array");
        assert!(!compressed || array, "{name}: compressed scalar");
        if inlined {
            assert_eq!(payload >> 32, 0, "{name}: inlined payload uses more than 4 bytes");
        } else if array {
            if payload != 0 {
                arrays += 1;
                assert_eq!(payload % 8, 0, "{name}: array at {payload} is not 8-byte aligned");
                assert!(payload >= 88 && payload + 8 <= first, "{name}: array outside the value area");
                assert!(u64_at(bytes, payload as usize) > 0, "{name}: stored array with zero elements");
            }
        } else {
            assert!(payload >= 88 && payload < first, "{name}: value offset {payload} outside the value area");
        }
    }
    assert!(arrays > 0 || name == "empty", "{name}: no arrays checked");
}

#[test]
fn written_files_are_well_formed() {
    for (name, layer) in built_layers() {
        check_structure(name, &write_usdc(&layer).unwrap());
    }
    check_structure("synthetic", &write_usdc(&synthetic_layer()).unwrap());
    check_structure("empty", &write_usdc(&Layer::new()).unwrap());
    for (name, bytes) in fixtures() {
        if name == "ball.maya.usdc" {
            let l = read_usdc(&bytes).unwrap();
            check_structure(&name, &write_usdc(&l).unwrap());
        }
    }
}

#[test]
fn writer_is_deterministic_and_compact() {
    for (name, layer) in built_layers() {
        let a = write_usdc(&layer).unwrap();
        let b = write_usdc(&layer.clone()).unwrap();
        assert_eq!(a, b, "{name}");
    }
    // Identical arrays are stored once, and large integer arrays are compressed.
    let mut l = Layer::new();
    let root = l.add_prim(&SdfPath::root(), "A", Specifier::Def, "").unwrap();
    let pts: Vec<[f32; 3]> = (0..1000).map(|i| [i as f32 * 0.37, 1.0, -(i as f32)]).collect();
    l.add_attribute(&root, "p0", "point3f[]", Variability::Varying, Some(Value::Vec3fArray(pts.clone()))).unwrap();
    let one = write_usdc(&l).unwrap().len();
    l.add_attribute(&root, "p1", "point3f[]", Variability::Varying, Some(Value::Vec3fArray(pts))).unwrap();
    let two = write_usdc(&l).unwrap().len();
    assert!(two < one + 200, "duplicate array not shared: {one} -> {two}");
    let mut l = Layer::new();
    let root = l.add_prim(&SdfPath::root(), "A", Specifier::Def, "").unwrap();
    l.add_attribute(&root, "c", "int[]", Variability::Varying, Some(Value::IntArray(vec![4; 100_000]))).unwrap();
    let bytes = write_usdc(&l).unwrap();
    assert!(bytes.len() < 2000, "constant int array should compress: {}", bytes.len());
    assert_eq!(default(&read_usdc(&bytes).unwrap(), "/A.c"), &Value::IntArray(vec![4; 100_000]));
    // The crate form is smaller than the text form for a mesh.
    let cyl = make_cylinder(0.5, 1.0, 96, 8);
    let (text, _) = export_usd_bytes(&[("c", &cyl, None)], "c", &opts(UsdFormat::Usda)).unwrap();
    let (bin, _) = export_usd_bytes(&[("c", &cyl, None)], "c", &opts(UsdFormat::Usdc)).unwrap();
    assert!(bin.len() < text.len(), "usdc {} vs usda {}", bin.len(), text.len());
}

// ---------------------------------------------------------------------------------------
// Export API and USDZ
// ---------------------------------------------------------------------------------------

#[test]
fn export_api_writes_crate_files() {
    let m = make_box(1.0, 2.0, 3.0, 1);
    let (bytes, warnings) = export_usd_bytes(&[("part", &m, None)], "part", &opts(UsdFormat::Usdc)).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(sniff(&bytes), Some(UsdFormat::Usdc));
    let layer = read_usdc(&bytes).unwrap();
    let direct = build_layer(&[("part", &m, None)], "part", &opts(UsdFormat::Usdc), "part_textures").unwrap().layer;
    assert_same(&layer, &direct, "export");
    assert_eq!(field(&layer, "/", "defaultPrim"), &Value::Token("part".into()));
    assert_eq!(field(&layer, "/", "upAxis"), &Value::Token("Y".into()));
    assert_eq!(layer.spec(&p("/part/mesh")).unwrap().type_name(), Some("Mesh"));
    match default(&layer, "/part/mesh.faceVertexCounts") {
        Value::IntArray(c) => assert_eq!(c, &vec![4; 6]),
        other => panic!("{other:?}"),
    }
    // `.usd` and `.usdc` both produce crate files through the extension dispatch.
    for ext in ["usdc", "usd", ".USD"] {
        let b = export_mesh_bytes_with_unit(&m, ext, Unit::Millimeter).unwrap_or_else(|e| panic!("{ext}: {e}"));
        assert_eq!(sniff(&b), Some(UsdFormat::Usdc), "{ext}");
        let l = read_usdc(&b).unwrap();
        assert_eq!(field(&l, "/", "metersPerUnit"), &Value::Double(0.001));
    }
    // The crate and text exports describe the same layer.
    let mut s = Scene::new();
    s.set_part("a", m).unwrap();
    s.set_part("b", make_cylinder(0.5, 1.0, 12, 1)).unwrap();
    let scene = read_usdc(&s.export_scene_bytes("usdc").unwrap()).unwrap();
    assert_eq!(scene.spec(&p("/scene/a/mesh")).unwrap().type_name(), Some("Mesh"));
    assert_eq!(scene.spec(&p("/scene/b/mesh")).unwrap().type_name(), Some("Mesh"));
}

#[test]
fn usdc_file_export_writes_textures_dir() {
    let m = textured();
    let dir = std::env::temp_dir().join(format!("forma_usdc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["crate box.usdc", "plain.usd"] {
        let path = dir.join(file);
        export_usd_file(&[("p", &m, None)], &path, &opts(UsdFormat::Usdc)).unwrap();
        let layer = read_usdc(&std::fs::read(&path).unwrap()).unwrap();
        let stem = if file.starts_with("crate") { "crate_box" } else { "plain" };
        let want = format!("{stem}_textures/orm.png");
        let assets: Vec<&str> = layer
            .specs
            .values()
            .filter_map(|s| match s.get("default") {
                Some(Value::Asset(a)) => Some(a.as_str()),
                _ => None,
            })
            .collect();
        assert!(assets.contains(&want.as_str()), "{assets:?}");
        assert!(dir.join(&want).exists());
        assert!(dir.join(format!("{stem}_textures/albedo_map.jpg")).exists());
    }
    let (_, w) = export_usd_bytes(&[("p", &m, None)], "p", &opts(UsdFormat::Usdc)).unwrap();
    assert!(w.iter().any(|x| x.contains("textures not written (byte-only .usdc export)")), "{w:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn usdz_default_layer_is_an_aligned_crate_file() {
    let m = textured();
    let (z, _) = export_usd_bytes(&[("p", &m, None)], "thing", &opts(UsdFormat::Usdz)).unwrap();
    assert_eq!(sniff(&z), Some(UsdFormat::Usdz));
    let arc = UsdzArchive::open(&z).unwrap();
    let names: Vec<&str> = arc.entries().iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, vec!["thing.usdc", "textures/albedo_map.jpg", "textures/orm.png", "textures/nrm.png"]);
    assert_eq!(names.iter().filter(|n| n.ends_with(".usdc") || n.ends_with(".usda") || n.ends_with(".usd")).count(), 1);
    arc.check_alignment().unwrap();
    arc.verify_crc().unwrap();
    let first = arc.first().unwrap();
    assert_eq!(first.offset % 64, 0);
    assert_eq!(&z[first.offset..first.offset + 8], b"PXR-USDC");
    let data = arc.data(first);
    assert_eq!(sniff(data), Some(UsdFormat::Usdc));
    let layer = read_usdc(data).unwrap();
    let expect = build_layer(&[("p", &m, None)], "thing", &opts(UsdFormat::Usdz), "textures").unwrap().layer;
    assert_same(&layer, &expect, "usdz layer");
    // Every texture the layer references is in the package.
    let mut assets = 0;
    for spec in layer.specs.values() {
        if let Some(Value::Asset(a)) = spec.get("default") {
            assert!(arc.get(a).is_some(), "missing {a}");
            assets += 1;
        }
    }
    assert!(assets >= 3);
    // Deterministic.
    let (z2, _) = export_usd_bytes(&[("p", &m, None)], "thing", &opts(UsdFormat::Usdz)).unwrap();
    assert_eq!(z, z2);
}

// ---------------------------------------------------------------------------------------
// Robustness
// ---------------------------------------------------------------------------------------

/// Files to fuzz: every fixture and files this writer produced.
fn fuzz_corpus() -> Vec<(String, Vec<u8>)> {
    let mut corpus = fixtures();
    for (name, layer) in built_layers() {
        corpus.push((format!("written_{name}"), write_usdc(&layer).expect("write")));
    }
    corpus.push(("written_synthetic".into(), write_usdc(&synthetic_layer()).expect("write")));
    corpus.push(("written_synthetic_0.4".into(), write_usdc_with_version(&synthetic_layer(), (0, 4, 0)).expect("write")));
    corpus.push(("written_synthetic_0.6".into(), write_usdc_with_version(&synthetic_layer(), (0, 6, 0)).expect("write")));
    corpus
}

#[test]
fn truncation_never_panics() {
    for (name, bytes) in fuzz_corpus() {
        let step = (bytes.len() / 1500).max(1);
        let mut failures = 0usize;
        let mut cuts = 0usize;
        for cut in (0..bytes.len()).step_by(step) {
            cuts += 1;
            if read_usdc(&bytes[..cut]).is_err() {
                failures += 1;
            }
            let _ = crate_info(&bytes[..cut]);
        }
        // The TOC is at the end, so every proper prefix is an error.
        assert_eq!(failures, cuts, "{name}: a truncated file was accepted");
    }
}

#[test]
fn byte_flips_never_panic() {
    let mut rng = Lcg(0x5EED_CAFE);
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for (name, bytes) in fuzz_corpus() {
        let rounds = if bytes.len() < 4000 { 500 } else { 1500 };
        for round in 0..rounds {
            let mut bad = bytes.clone();
            match round % 4 {
                // Single bit flip.
                0 => {
                    let at = rng.below(bad.len());
                    bad[at] ^= 1 << rng.below(8);
                }
                // Random byte.
                1 => {
                    let at = rng.below(bad.len());
                    bad[at] = rng.next() as u8;
                }
                // A burst of random bytes.
                2 => {
                    let at = rng.below(bad.len());
                    let len = 1 + rng.below(16);
                    for b in bad.iter_mut().skip(at).take(len) {
                        *b = rng.next() as u8;
                    }
                }
                // An 8-byte field forced to an extreme value (counts, offsets, sizes).
                _ => {
                    let at = rng.below(bad.len().saturating_sub(8).max(1));
                    let v: u64 = match rng.below(4) {
                        0 => u64::MAX,
                        1 => 1 << 40,
                        2 => 0,
                        _ => rng.next() << 8,
                    };
                    let end = (at + 8).min(bad.len());
                    bad[at..end].copy_from_slice(&v.to_le_bytes()[..end - at]);
                }
            }
            match read_usdc(&bad) {
                Ok(layer) => {
                    accepted += 1;
                    // Whatever was accepted must be writable or cleanly refused.
                    let _ = write_usdc(&layer);
                }
                Err(e) => {
                    rejected += 1;
                    assert!(!e.is_empty(), "{name}");
                }
            }
            let _ = crate_info(&bad);
        }
    }
    assert!(rejected > 1000, "corruption was almost never detected: {rejected} rejected, {accepted} accepted");
}

#[test]
fn section_table_corruption_never_panics() {
    // Rewrite each TOC entry's offset and size to hostile values.
    for (name, bytes) in fuzz_corpus().into_iter().filter(|(n, _)| n.starts_with("written_") || n == "gen_listops.usdc") {
        let info = crate_info(&bytes).unwrap();
        let toc = info.toc_offset as usize;
        for (i, _) in info.sections.iter().enumerate() {
            let entry = toc + 8 + i * 32;
            for v in [0u64, 1, 87, 88, bytes.len() as u64 - 1, bytes.len() as u64, u64::MAX, u64::MAX - 7, 1 << 47] {
                for field_at in [entry + 16, entry + 24] {
                    let mut bad = bytes.clone();
                    bad[field_at..field_at + 8].copy_from_slice(&v.to_le_bytes());
                    let _ = read_usdc(&bad);
                }
            }
        }
        // Hostile TOC offset and section count.
        for v in [0u64, 8, 16, 87, bytes.len() as u64, u64::MAX, bytes.len() as u64 - 8] {
            let mut bad = bytes.clone();
            bad[16..24].copy_from_slice(&v.to_le_bytes());
            assert!(read_usdc(&bad).is_err() || v == info.toc_offset, "{name}");
            let mut bad = bytes.clone();
            bad[toc..toc + 8].copy_from_slice(&v.to_le_bytes());
            let _ = read_usdc(&bad);
        }
    }
}

#[test]
fn oversized_counts_are_refused_quickly() {
    // An int array whose element count is inflated must be refused without a huge allocation.
    let mut l = Layer::new();
    let root = l.add_prim(&SdfPath::root(), "A", Specifier::Def, "").unwrap();
    l.add_attribute(&root, "c", "int[]", Variability::Varying, Some(Value::IntArray((0..64).collect()))).unwrap();
    l.add_attribute(&root, "f", "float[]", Variability::Varying, Some(Value::FloatArray(vec![1.5; 64]))).unwrap();
    let bytes = write_usdc(&l).unwrap();
    let info = crate_info(&bytes).unwrap();
    let started = std::time::Instant::now();
    let mut tried = 0;
    for rep in field_reps(&bytes, &info) {
        let payload = (rep & ((1 << 48) - 1)) as usize;
        if rep >> 63 & 1 == 1 && payload != 0 {
            for count in [1u64 << 20, 1 << 32, 1 << 40, u64::MAX / 8, u64::MAX] {
                let mut bad = bytes.clone();
                bad[payload..payload + 8].copy_from_slice(&count.to_le_bytes());
                assert!(read_usdc(&bad).is_err(), "count {count} accepted");
                tried += 1;
            }
        }
    }
    assert_eq!(tried, 10);
    // Inflated section counts (tokens, fields, field sets, paths, specs).
    for s in &info.sections {
        for count in [1u64 << 24, 1 << 36, u64::MAX] {
            let mut bad = bytes.clone();
            let at = s.start as usize;
            bad[at..at + 8].copy_from_slice(&count.to_le_bytes());
            assert!(read_usdc(&bad).is_err(), "{}: count {count} accepted", s.name);
        }
    }
    assert!(started.elapsed().as_secs() < 20, "refusal took {:?}", started.elapsed());
}
