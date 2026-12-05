//! USD import part 3: USDA reader against the AOUSD compliance assets, writer round trips, fuzzing.
use forma_core::usd::sdf::{Layer, SdfPath, SpecType, Value, Variability};
use forma_core::usd::usda_read::{read_usda, read_usda_with_notes, MAX_DEPTH};
use serde_json::Value as Json;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/usd/text")
}

fn fixtures() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let dir = fixture_dir().join("usda");
    let mut names: Vec<_> = std::fs::read_dir(&dir).expect("fixture dir").flatten().map(|e| e.path()).collect();
    names.sort();
    for p in names {
        if p.extension().and_then(|e| e.to_str()) == Some("usda") {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
            out.push((stem, std::fs::read_to_string(&p).expect("read fixture")));
        }
    }
    assert_eq!(out.len(), 10, "expected the 10 compliance usda files");
    out
}

fn value_json(v: &Value) -> Option<Json> {
    use serde_json::json;
    let f = |x: f64| json!(x);
    Some(match v {
        Value::Bool(b) => json!(b),
        Value::Int(x) => json!(x),
        Value::Int64(x) => json!(x),
        Value::Float(x) => f(f64::from(*x)),
        Value::Double(x) => f(*x),
        Value::String(s) | Value::Token(s) | Value::Asset(s) => json!(s),
        Value::Vec3f(a) => json!(a.iter().map(|x| f64::from(*x)).collect::<Vec<_>>()),
        Value::Vec3d(a) => json!(a),
        Value::IntArray(a) => json!(a),
        Value::FloatArray(a) => json!(a.iter().map(|x| f64::from(*x)).collect::<Vec<_>>()),
        Value::DoubleArray(a) => json!(a),
        Value::Vec3fArray(a) => json!(a.iter().map(|t| t.iter().map(|x| f64::from(*x)).collect::<Vec<_>>()).collect::<Vec<_>>()),
        Value::Vec3dArray(a) => json!(a),
        Value::Matrix4d(m) => json!(m.chunks(4).map(<[f64]>::to_vec).collect::<Vec<_>>()),
        Value::ValueBlock => Json::Null,
        _ => return None,
    })
}

fn json_close(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Number(x), Json::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
            (x - y).abs() <= 1e-6 * x.abs().max(1.0)
        }
        (Json::Array(x), Json::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| json_close(p, q)),
        _ => a == b,
    }
}

/// Compare the subset of baseline fields the Layer model keeps: prim/property structure,
/// specifier, typeName, custom, variability and representable default values.
fn compare_baseline(name: &str, layer: &Layer, base: &Json) -> usize {
    let mut checked = 0;
    let obj = base.as_object().expect("baseline object");
    for (path, fields) in obj {
        if path.contains('{') {
            continue; // variant specs are skipped by design
        }
        let sp = SdfPath::new(path.clone()).expect("path");
        let spec = layer.spec(&sp).unwrap_or_else(|| panic!("{name}: missing spec {path}"));
        let fields = fields.as_object().expect("fields");
        if let Some(s) = fields.get("specifier") {
            let ours = match spec.get("specifier") {
                Some(Value::Specifier(s)) => s.keyword(),
                _ => "",
            };
            assert_eq!(ours, s.as_str().unwrap_or_default(), "{name}: {path} specifier");
            checked += 1;
        }
        if let Some(t) = fields.get("typeName") {
            assert_eq!(spec.type_name(), t.as_str(), "{name}: {path} typeName");
            checked += 1;
        }
        if let Some(Json::Array(kids)) = fields.get("primChildren") {
            let want: Vec<&str> = kids.iter().filter_map(Json::as_str).collect();
            assert_eq!(spec.children("primChildren"), want, "{name}: {path} primChildren");
            checked += 1;
        }
        if let Some(Json::Array(kids)) = fields.get("propertyChildren") {
            let mut want: Vec<&str> = kids.iter().filter_map(Json::as_str).collect();
            let mut ours = spec.children("properties");
            want.sort_unstable();
            ours.sort_unstable();
            assert_eq!(ours, want, "{name}: {path} properties");
            checked += 1;
        }
        if spec.spec_type == SpecType::Attribute || spec.spec_type == SpecType::Relationship {
            let custom = fields.get("custom").and_then(Json::as_bool).unwrap_or(false);
            assert_eq!(spec.get("custom"), Some(&Value::Bool(custom)), "{name}: {path} custom");
            checked += 1;
        }
        if spec.spec_type == SpecType::Attribute {
            let uniform = fields.get("variability").and_then(Json::as_str) == Some("uniform");
            let want = if uniform { Variability::Uniform } else { Variability::Varying };
            assert_eq!(spec.get("variability"), Some(&Value::Variability(want)), "{name}: {path} variability");
            checked += 1;
        }
        if let Some(d) = fields.get("default") {
            let ours = spec.get("default").unwrap_or_else(|| panic!("{name}: {path} missing default"));
            if let Some(j) = value_json(ours) {
                assert!(json_close(&j, d), "{name}: {path} default {j} vs baseline {d}");
                checked += 1;
            }
        }
        if path == "/" {
            for key in ["framesPerSecond", "framePrecision", "startFrame", "endFrame", "unknownMetadata"] {
                if let Some(want) = fields.get(key) {
                    let ours = spec.get(key).and_then(Value::as_f64);
                    assert_eq!(ours, want.as_f64(), "{name}: layer {key}");
                    checked += 1;
                }
            }
        }
    }
    checked
}

#[test]
fn compliance_assets_parse_and_match_baselines() {
    let mut total = 0;
    for (name, text) in fixtures() {
        let (layer, _notes) = read_usda_with_notes(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        let base_path = fixture_dir().join("baseline").join(format!("{name}.json"));
        let base: Json = serde_json::from_str(&std::fs::read_to_string(base_path).expect("baseline")).expect("json");
        total += compare_baseline(&name, &layer, &base);
    }
    assert!(total > 150, "only {total} baseline fields checked");
}

#[test]
fn compliance_specific_values() {
    let all: std::collections::BTreeMap<String, String> = fixtures().into_iter().collect();
    let p = |s: &str| SdfPath::new(s).unwrap();

    let (l, notes) = read_usda_with_notes(&all["layermetadata"]).unwrap();
    assert_eq!(
        l.field(&SdfPath::root(), "subLayers"),
        Some(&Value::AssetArray(vec!["foo.usda".into(), "bar.usda".into(), "baz.usda".into()]))
    );
    assert_eq!(l.field(&SdfPath::root(), "comment"), Some(&Value::String("My multiline\ncomment".into())));
    assert_eq!(l.field(&SdfPath::root(), "foo"), Some(&Value::Token("bar".into())));
    assert_eq!(l.field(&SdfPath::root(), "baz"), Some(&Value::ValueBlock));
    assert!(notes.iter().any(|n| n.contains("subLayers recorded but not composed")), "{notes:?}");

    let l = read_usda(&all["relations"]).unwrap();
    let t = l.field(&p("/foo/otherFoo.foo:bar2"), "targetPaths").and_then(|v| match v {
        Value::PathListOp(op) => Some(op.clone()),
        _ => None,
    });
    let op = t.expect("listop");
    assert_eq!(op.explicit, Some(vec![p("/foo/otherFoo")]));
    assert_eq!(op.appended, vec![p("/foo/that/path"), p("/all/of/the/paths")]);
    let op = match l.field(&p("/foo/otherFoo.everything:in:one"), "targetPaths") {
        Some(Value::PathListOp(op)) => op.clone(),
        other => panic!("{other:?}"),
    };
    assert_eq!(op.prepended, vec![p("/foo/otherFoo.foo:bar3")]);

    let l = read_usda(&all["primmetadata"]).unwrap();
    assert_eq!(l.field(&p("/baz"), "active"), Some(&Value::Bool(false)));
    assert_eq!(l.field(&p("/baz"), "kind"), Some(&Value::Token("component".into())));
    assert_eq!(l.field(&p("/baz"), "comment"), Some(&Value::String("this will be the comment".into())));

    let l = read_usda(&all["dictionaries"]).unwrap();
    let Some(Value::Dictionary(d)) = l.field(&p("/root.testStringWithDictionaryMetadata"), "customData") else {
        panic!("customData")
    };
    assert_eq!(d[0], ("testBool1".into(), Value::Bool(false)));
    assert_eq!(d[4], ("colorTest1".into(), Value::Vec3fArray(vec![[0.4, 0.6, 0.1234]])));
    let Value::Dictionary(top) = &d[5].1 else { panic!("nested") };
    assert_eq!(top[2], ("testFloat1".into(), Value::Float(0.65e45_f64 as f32)));

    let l = read_usda(&all["attributes"]).unwrap();
    let a = l.spec(&p("/foo.anotherConnection_")).unwrap();
    assert!(matches!(a.get("connectionPaths"), Some(Value::PathListOp(op)) if op.deleted.is_empty() && op.explicit.as_ref().map(Vec::len) == Some(2)));
    assert_eq!(l.field(&p("/foo.my:attribute"), "timeSamples"), Some(&Value::Unsupported("timeSamples".into())));
    assert_eq!(l.field(&p("/foo.baz"), "typeName"), Some(&Value::Token("double3d[]".into())));

    let (l, notes) = read_usda_with_notes(&all["variants"]).unwrap();
    assert!(l.spec(&p("/MultipleVariants/root")).is_none());
    assert!(notes.iter().any(|n| n.contains("variantSet 'present' skipped")), "{notes:?}");

    let (l, notes) = read_usda_with_notes(&all["splines"]).unwrap();
    assert_eq!(l.field(&p("/foo/baz.mySpline"), "spline"), Some(&Value::Unsupported("spline".into())));
    assert!(notes.iter().any(|n| n.contains("spline skipped")));

    let l = read_usda(&all["geometryattributes"]).unwrap();
    let pts = l.field(&p("/prim1/prim2/prim1/prim2/prim1/prim2/prim1.points"), "default");
    assert!(matches!(pts, Some(Value::Vec3dArray(v)) if v.len() > 50));
}

/// Deterministic xorshift for the fuzzers.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn fuzz_inputs() -> Vec<String> {
    let mut v: Vec<String> = fixtures().into_iter().map(|(_, t)| t).collect();
    v.extend(forma_written_layers().into_iter().map(|(_, t)| t));
    v
}

#[test]
fn fuzz_truncation_never_panics() {
    for text in fuzz_inputs() {
        let b = text.as_bytes();
        let step = (b.len() / 400).max(1);
        let mut at = 0;
        while at < b.len() {
            let s = String::from_utf8_lossy(&b[..at]);
            let _ = read_usda(&s);
            at += step;
        }
    }
}

#[test]
fn fuzz_byte_flips_never_panic() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let specials = b"{}[]()<>@\"'#/\\=.,;:-e0 \n";
    for text in fuzz_inputs() {
        for _ in 0..150 {
            let mut b = text.as_bytes().to_vec();
            for _ in 0..1 + rng.next() % 6 {
                let i = (rng.next() as usize) % b.len().max(1);
                if let Some(slot) = b.get_mut(i) {
                    *slot = if rng.next() % 2 == 0 {
                        specials[(rng.next() as usize) % specials.len()]
                    } else {
                        rng.next() as u8
                    };
                }
            }
            let _ = read_usda(&String::from_utf8_lossy(&b));
        }
    }
}

#[test]
fn deeply_nested_input_hits_depth_cap() {
    for (open, close) in [("def \"a\" {\n", "}\n"), ("", "")] {
        let mut s = String::from("#usda 1.0\n");
        if open.is_empty() {
            s.push_str("(\n customData = {\n");
            for k in 0..MAX_DEPTH * 2 {
                s.push_str(&format!("dictionary d{k} = {{\n"));
            }
        } else {
            for _ in 0..MAX_DEPTH * 2 {
                s.push_str(open);
            }
            for _ in 0..MAX_DEPTH * 2 {
                s.push_str(close);
            }
        }
        let e = read_usda(&s).unwrap_err();
        assert!(e.contains("nesting deeper than"), "{e}");
    }
    // A skipped variant block nested past the cap is refused too.
    let mut s = String::from("#usda 1.0\ndef \"a\" {\n variantSet \"v\" = ");
    s.push_str(&"{".repeat(MAX_DEPTH * 3));
    let e = read_usda(&s).unwrap_err();
    assert!(e.contains("nesting deeper than"), "{e}");
}

// ---------------------------------------------------------------- writer round trip

use forma_core::instancing::Trs;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::usd::{export_usd_bytes, UsdExportOptions, UsdFormat};
use forma_core::{ImageRef, Material, PolyMesh, TexTransform, TextureRef, Unit, Wrap};

pub fn png(name: &str, rgba: [u8; 4]) -> ImageRef {
    let data: Vec<u8> = (0..16).flat_map(|_| rgba).collect();
    let bytes = forma_core::decode::encode_png_rgba(4, 4, &data);
    ImageRef::from_bytes(name, bytes).expect("png")
}

fn textured_box() -> PolyMesh {
    let mut m = make_box(2.0, 2.0, 2.0, 0);
    forma_core::apply_uv_op(&mut m, forma_core::UvOp::Box { scale: 1.0, fit: false, origin: None, set: 0, faces: forma_core::UvFaces::All })
        .expect("uv");
    let mut base = TextureRef::new(png("albedo", [200, 40, 40, 255]));
    base.wrap_s = Wrap::Mirror;
    base.transform = Some(TexTransform { offset: [0.25, 0.5], rotation: 0.3, scale: [2.0, 3.0] });
    let orm = TextureRef::new(png("orm", [255, 128, 20, 255]));
    let mat = Material {
        name: "painted".into(),
        color: [0.9, 0.8, 0.7, 1.0],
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
    m.assign_material(mat, None);
    m
}

fn multi_material_box() -> PolyMesh {
    let mut m = make_box(1.0, 1.0, 1.0, 0);
    m.assign_material(Material { name: "red".into(), color: [1.0, 0.0, 0.0, 1.0], ..Material::default() }, None);
    m.assign_material(Material { name: "glass".into(), color: [0.2, 0.4, 1.0, 0.3], ior: 1.45, ..Material::default() }, Some("top"));
    m
}

/// `(label, usda text)` for the part-1 writer's box, textured, multi-material and scene outputs.
pub fn forma_written_layers() -> Vec<(&'static str, String)> {
    let o = UsdExportOptions { format: UsdFormat::Usda, up_axis: 'y', unit: Unit::Millimeter };
    let usda = |parts: &[(&str, &PolyMesh, Option<Trs>)], root: &str| {
        String::from_utf8(export_usd_bytes(parts, root, &o).expect("export").0).expect("utf8")
    };
    let bx = make_box(1.0, 2.0, 3.0, 0);
    let tex = textured_box();
    let multi = multi_material_box();
    let cyl = make_cylinder(0.5, 2.0, 24, 0);
    let t = Trs::from_translation_rot_deg_scale(Vec3::new(1.0, 2.0, 3.0), Vec3::new(10.0, 20.0, 30.0), Vec3::new(1.0, 2.0, 1.5));
    vec![
        ("box", usda(&[("box", &bx, None)], "box")),
        ("textured", usda(&[("tex", &tex, None)], "tex")),
        ("multi", usda(&[("multi", &multi, None)], "multi")),
        ("scene", usda(&[("a", &bx, Some(Trs::IDENTITY)), ("b", &cyl, Some(t)), ("c", &multi, Some(Trs::from_translation(Vec3::new(0.0, 4.0, 0.0))))], "scene")),
    ]
}

/// Layer with each spec's fields sorted by name (USDA prints properties before child prims,
/// so the order in which `properties` / `primChildren` were first authored is not kept).
fn normalized(l: &Layer) -> Layer {
    let mut out = l.clone();
    for spec in out.specs.values_mut() {
        spec.fields.sort_by(|a, b| a.0.cmp(&b.0));
    }
    out
}

#[test]
fn forma_writer_output_round_trips_to_equal_layer() {
    for (label, text) in forma_written_layers() {
        let (layer, notes) = read_usda_with_notes(&text).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(notes.is_empty(), "{label}: {notes:?}");
        let rewritten = forma_core::usd::usda_write::write_usda(&layer).expect("write");
        assert_eq!(rewritten, text, "{label}: text round trip");
        let again = read_usda(&rewritten).expect("reparse");
        assert_eq!(normalized(&again), normalized(&layer), "{label}");
    }
}

#[test]
fn forma_writer_layers_equal_reader_layers() {
    let tex = textured_box();
    let multi = multi_material_box();
    let bx = make_box(1.0, 2.0, 3.0, 0);
    for (name, mesh) in [("box", &bx), ("tex", &tex), ("multi", &multi)] {
        let opts = UsdExportOptions { format: UsdFormat::Usda, up_axis: 'y', unit: Unit::Meter };
        let mapped = forma_core::usd::build_layer(&[(name, mesh, None)], name, &opts, "t").expect("map");
        let text = forma_core::usd::usda_write::write_usda(&mapped.layer).expect("write");
        let read = read_usda(&text).expect("read");
        assert_eq!(normalized(&read), normalized(&mapped.layer), "{name}");
    }
}
