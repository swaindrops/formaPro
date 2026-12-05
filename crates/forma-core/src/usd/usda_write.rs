//! Layer -> USDA text (USD Core Specification v1.1.0, "## Text").
//!
//! Output is deterministic: layer metadata, prims and properties follow the layer's
//! `primChildren` / `properties` order and each spec's field order. Numbers use the shortest
//! representation that parses back to the same value (spec "Double-Precision Floating Point
//! Representation"; `float` values use the shortest `f32` repr), so text round-trips exactly.

use super::sdf::{half_to_f32, Layer, ListOp, SdfPath, Spec, SpecType, Value, Variability};
use std::fmt::Write as _;

/// Format an `f64` per the core spec: shortest round-trip digits, scientific notation when
/// the decimal exponent is `< -6` or `>= 15`, `inf` / `-inf` / `nan` for specials.
pub fn fmt_f64(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{v:e}");
    let exp = sci.rsplit('e').next().and_then(|e| e.parse::<i32>().ok()).unwrap_or(0);
    if !(-6..15).contains(&exp) {
        sci
    } else {
        format!("{v}")
    }
}

/// Format an `f32` with the same rules, using the shortest digits that round-trip as `f32`.
pub fn fmt_f32(v: f32) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{v:e}");
    let exp = sci.rsplit('e').next().and_then(|e| e.parse::<i32>().ok()).unwrap_or(0);
    if !(-6..15).contains(&exp) {
        sci
    } else {
        format!("{v}")
    }
}

/// Double-quoted single-line string literal. Escapes `\`, `"`, and control characters
/// (`\n`, `\r`, `\t`, others as `\xHH`).
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Asset reference literal: `@path@`, or `@@@path@@@` (with inner `@@@` escaped) when the path
/// contains `@`. Line breaks cannot be represented and are dropped.
pub fn asset(s: &str) -> String {
    let clean: String = s.chars().filter(|c| *c != '\n' && *c != '\r').collect();
    if clean.contains('@') {
        format!("@@@{}@@@", clean.replace("@@@", "\\@@@"))
    } else {
        format!("@{clean}@")
    }
}

fn path_ref(p: &SdfPath) -> String {
    format!("<{p}>")
}

fn tuple<T>(xs: &[T], f: impl Fn(&T) -> String) -> String {
    let parts: Vec<String> = xs.iter().map(f).collect();
    format!("({})", parts.join(", "))
}

fn list<T>(xs: &[T], f: impl Fn(&T) -> String) -> String {
    let parts: Vec<String> = xs.iter().map(f).collect();
    format!("[{}]", parts.join(", "))
}

fn matrix(m: &[f64; 16]) -> String {
    let rows: Vec<String> = m.chunks(4).map(|r| tuple(r, |x| fmt_f64(*x))).collect();
    format!("( {} )", rows.join(", "))
}

/// USDA text of a value in an attribute-value / typed-metadata position. Returns `None` for
/// values that cannot be written as a plain value (list ops, specifier, unsupported).
pub fn value_text(v: &Value, indent: usize) -> Option<String> {
    Some(match v {
        Value::Bool(b) => if *b { "1".into() } else { "0".into() },
        Value::UChar(x) => x.to_string(),
        Value::Int(x) => x.to_string(),
        Value::UInt(x) => x.to_string(),
        Value::Int64(x) => x.to_string(),
        Value::UInt64(x) => x.to_string(),
        Value::Half(h) => fmt_f32(half_to_f32(*h)),
        Value::Float(x) => fmt_f32(*x),
        Value::Double(x) => fmt_f64(*x),
        Value::String(s) | Value::Token(s) => quote(s),
        Value::Asset(s) => asset(s),
        Value::Vec2f(a) => tuple(a, |x| fmt_f32(*x)),
        Value::Vec3f(a) => tuple(a, |x| fmt_f32(*x)),
        Value::Vec4f(a) => tuple(a, |x| fmt_f32(*x)),
        Value::Vec2d(a) => tuple(a, |x| fmt_f64(*x)),
        Value::Vec3d(a) => tuple(a, |x| fmt_f64(*x)),
        Value::Vec4d(a) => tuple(a, |x| fmt_f64(*x)),
        Value::Vec2i(a) => tuple(a, |x| x.to_string()),
        Value::Vec3i(a) => tuple(a, |x| x.to_string()),
        Value::Vec4i(a) => tuple(a, |x| x.to_string()),
        Value::Quatf([i, j, k, w]) => tuple(&[*w, *i, *j, *k], |x| fmt_f32(*x)),
        Value::Quatd([i, j, k, w]) => tuple(&[*w, *i, *j, *k], |x| fmt_f64(*x)),
        Value::Matrix4d(m) => matrix(m),
        Value::BoolArray(a) => list(a, |b| if *b { "1".into() } else { "0".into() }),
        Value::IntArray(a) => list(a, |x| x.to_string()),
        Value::FloatArray(a) => list(a, |x| fmt_f32(*x)),
        Value::DoubleArray(a) => list(a, |x| fmt_f64(*x)),
        Value::TokenArray(a) | Value::StringArray(a) | Value::TokenVector(a) => list(a, |s| quote(s)),
        Value::AssetArray(a) => list(a, |s| asset(s)),
        Value::Vec2fArray(a) => list(a, |t| tuple(t, |x| fmt_f32(*x))),
        Value::Vec3fArray(a) => list(a, |t| tuple(t, |x| fmt_f32(*x))),
        Value::Vec4fArray(a) => list(a, |t| tuple(t, |x| fmt_f32(*x))),
        Value::Vec2dArray(a) => list(a, |t| tuple(t, |x| fmt_f64(*x))),
        Value::Vec3dArray(a) => list(a, |t| tuple(t, |x| fmt_f64(*x))),
        Value::Matrix4dArray(a) => list(a, matrix),
        Value::PathVector(a) => list(a, path_ref),
        Value::Dictionary(items) => dictionary(items, indent),
        Value::ValueBlock => "None".into(),
        Value::Permission(p) => if *p == 0 { "\"public\"".into() } else { "\"private\"".into() },
        Value::Variability(var) => match var {
            Variability::Varying => "\"varying\"".into(),
            Variability::Uniform => "\"uniform\"".into(),
        },
        Value::Specifier(s) => quote(s.keyword()),
        Value::TokenListOp(_) | Value::PathListOp(_) | Value::StringListOp(_) | Value::Unsupported(_) => {
            return None
        }
    })
}

fn pad(indent: usize) -> String {
    "    ".repeat(indent)
}

fn dictionary(items: &[(String, Value)], indent: usize) -> String {
    if items.is_empty() {
        return format!("{{\n{}}}", pad(indent));
    }
    let mut out = String::from("{\n");
    for (k, v) in items {
        let key = if is_identifier(k) { k.clone() } else { quote(k) };
        match v {
            Value::Dictionary(inner) => {
                let _ = writeln!(out, "{}dictionary {key} = {}", pad(indent + 1), dictionary(inner, indent + 1));
            }
            _ => {
                if let (Some(t), Some(text)) = (v.type_name(), value_text(v, indent + 1)) {
                    let _ = writeln!(out, "{}{t} {key} = {text}", pad(indent + 1));
                }
            }
        }
    }
    out.push_str(&pad(indent));
    out.push('}');
    out
}

/// `[A-Za-z_][A-Za-z0-9_]*` and not a USDA keyword.
fn is_identifier(s: &str) -> bool {
    let mut cs = s.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !KEYWORDS.contains(&s)
}

const KEYWORDS: &[&str] = &[
    "append", "bezier", "class", "connect", "curve", "custom", "customData", "def", "delete", "dictionary", "doc",
    "held", "hermite", "inherits", "kind", "linear", "loop", "nameChildren", "None", "none", "offset", "oscillate",
    "over", "payload", "post", "pre", "prepend", "properties", "references", "relocates", "rel", "reorder", "repeat",
    "reset", "rootPrims", "scale", "sloped", "subLayers", "specializes", "spline", "timeSamples", "uniform",
    "variantSet", "variantSets", "variants", "varying",
];

/// Lines `[op ]name = [items]` for each non-empty list of a list op.
fn listop_lines<T>(name: &str, op: &ListOp<T>, item: impl Fn(&T) -> String) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(e) = &op.explicit {
        lines.push(format!("{name} = {}", list(e, &item)));
    }
    for (kw, xs) in [
        ("delete", &op.deleted),
        ("add", &op.added),
        ("prepend", &op.prepended),
        ("append", &op.appended),
        ("reorder", &op.ordered),
    ] {
        if !xs.is_empty() {
            lines.push(format!("{kw} {name} = {}", list(xs, &item)));
        }
    }
    lines
}

/// Metadata lines for generic fields (everything not handled structurally).
fn metadata_lines(fields: &[(String, Value)], skip: &[&str], indent: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for (name, v) in fields {
        if skip.contains(&name.as_str()) {
            continue;
        }
        match (name.as_str(), v) {
            ("documentation", Value::String(s)) => lines.push(format!("doc = {}", quote(s))),
            ("comment", Value::String(s)) => lines.push(quote(s)),
            (_, Value::TokenListOp(op)) | (_, Value::StringListOp(op)) => {
                lines.extend(listop_lines(name, op, |s| quote(s)));
            }
            (_, Value::PathListOp(op)) => lines.extend(listop_lines(name, op, path_ref)),
            (_, Value::Bool(b)) => lines.push(format!("{name} = {b}")),
            _ => {
                if let Some(text) = value_text(v, indent) {
                    lines.push(format!("{name} = {text}"));
                }
            }
        }
    }
    lines
}

fn write_metadata_block(out: &mut String, lines: &[String], indent: usize) {
    out.push_str("(\n");
    for l in lines {
        let _ = writeln!(out, "{}{l}", pad(indent + 1));
    }
    out.push_str(&pad(indent));
    out.push(')');
}

const PRIM_STRUCTURAL: &[&str] = &["specifier", "typeName", "primChildren", "properties"];
const ATTR_STRUCTURAL: &[&str] = &["typeName", "variability", "custom", "default", "connectionPaths", "timeSamples"];
const REL_STRUCTURAL: &[&str] = &["custom", "targetPaths", "variability"];

/// Serialize a layer to USDA 1.0 text.
pub fn write_usda(layer: &Layer) -> Result<String, String> {
    let mut out = String::from("#usda 1.0\n");
    let root = layer.pseudo_root().ok_or("layer has no pseudo-root spec")?;
    let lines = metadata_lines(&root.fields, &["primChildren"], 0);
    if !lines.is_empty() {
        write_metadata_block(&mut out, &lines, 0);
        out.push('\n');
    }
    for child in layer.prim_children(&SdfPath::root()) {
        out.push('\n');
        write_prim(layer, &child, 0, &mut out)?;
    }
    Ok(out)
}

fn write_prim(layer: &Layer, path: &SdfPath, indent: usize, out: &mut String) -> Result<(), String> {
    let spec = layer.spec(path).ok_or_else(|| format!("missing prim spec {path}"))?;
    if spec.spec_type != SpecType::Prim {
        return Err(format!("{path} is not a prim spec"));
    }
    let specifier = match spec.get("specifier") {
        Some(Value::Specifier(s)) => s.keyword(),
        _ => "def",
    };
    out.push_str(&pad(indent));
    out.push_str(specifier);
    if let Some(t) = spec.type_name() {
        out.push(' ');
        out.push_str(t);
    }
    out.push(' ');
    out.push_str(&quote(path.name()));
    let lines = metadata_lines(&spec.fields, PRIM_STRUCTURAL, indent);
    if !lines.is_empty() {
        out.push(' ');
        write_metadata_block(out, &lines, indent);
    }
    out.push('\n');
    out.push_str(&pad(indent));
    out.push_str("{\n");
    for prop in layer.properties(path) {
        write_property(layer, &prop, indent + 1, out)?;
    }
    let children = layer.prim_children(path);
    for (i, child) in children.iter().enumerate() {
        if i > 0 || !layer.properties(path).is_empty() {
            out.push('\n');
        }
        write_prim(layer, child, indent + 1, out)?;
    }
    out.push_str(&pad(indent));
    out.push_str("}\n");
    Ok(())
}

fn custom_kw(spec: &Spec) -> &'static str {
    match spec.get("custom") {
        Some(Value::Bool(true)) => "custom ",
        _ => "",
    }
}

fn write_property(layer: &Layer, path: &SdfPath, indent: usize, out: &mut String) -> Result<(), String> {
    let spec = layer.spec(path).ok_or_else(|| format!("missing property spec {path}"))?;
    let name = path.name();
    let p = pad(indent);
    match spec.spec_type {
        SpecType::Attribute => {
            let type_name = spec.type_name().ok_or_else(|| format!("attribute {path} has no typeName"))?;
            let uniform = matches!(spec.get("variability"), Some(Value::Variability(Variability::Uniform)));
            let decl = format!(
                "{}{}{type_name} {name}",
                custom_kw(spec),
                if uniform { "uniform " } else { "" }
            );
            let meta = metadata_lines(&spec.fields, ATTR_STRUCTURAL, indent);
            let default = spec.get("default").and_then(|v| value_text(v, indent));
            let conn = match spec.get("connectionPaths") {
                Some(Value::PathListOp(op)) if !op.is_empty() => Some(op),
                _ => None,
            };
            if default.is_some() || conn.is_none() || !meta.is_empty() {
                out.push_str(&p);
                out.push_str(&decl);
                if let Some(d) = &default {
                    out.push_str(" = ");
                    out.push_str(d);
                }
                if !meta.is_empty() {
                    out.push(' ');
                    write_metadata_block(out, &meta, indent);
                }
                out.push('\n');
            }
            if let Some(op) = conn {
                let one = |xs: &Vec<SdfPath>| {
                    if xs.len() == 1 {
                        path_ref(&xs[0])
                    } else {
                        list(xs, path_ref)
                    }
                };
                if let Some(e) = &op.explicit {
                    let _ = writeln!(out, "{p}{decl}.connect = {}", one(e));
                }
                for (kw, xs) in [("delete", &op.deleted), ("prepend", &op.prepended), ("append", &op.appended)] {
                    if !xs.is_empty() {
                        let _ = writeln!(out, "{p}{kw} {decl}.connect = {}", one(xs));
                    }
                }
            }
        }
        SpecType::Relationship => {
            let decl = format!("{}rel {name}", custom_kw(spec));
            let meta = metadata_lines(&spec.fields, REL_STRUCTURAL, indent);
            let targets = match spec.get("targetPaths") {
                Some(Value::PathListOp(op)) => Some(op),
                _ => None,
            };
            let one = |xs: &Vec<SdfPath>| {
                if xs.len() == 1 {
                    path_ref(&xs[0])
                } else {
                    list(xs, path_ref)
                }
            };
            let explicit = targets.and_then(|op| op.explicit.as_ref());
            out.push_str(&p);
            out.push_str(&decl);
            if let Some(e) = explicit {
                out.push_str(" = ");
                out.push_str(&one(e));
            }
            if !meta.is_empty() {
                out.push(' ');
                write_metadata_block(out, &meta, indent);
            }
            out.push('\n');
            if let Some(op) = targets {
                for (kw, xs) in [("delete", &op.deleted), ("prepend", &op.prepended), ("append", &op.appended)] {
                    if !xs.is_empty() {
                        let _ = writeln!(out, "{p}{kw} {decl} = {}", one(xs));
                    }
                }
            }
        }
        _ => return Err(format!("{path} is not a property spec")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_formatting_follows_spec_examples() {
        assert_eq!(fmt_f64(0.000001), "0.000001");
        assert_eq!(fmt_f64(0.0000001), "1e-7");
        assert_eq!(fmt_f64(1e16), "1e16");
        assert_eq!(fmt_f64(1000.0), "1000");
        assert_eq!(fmt_f64(0.0), "0");
        assert_eq!(fmt_f64(1e15), "1e15");
        assert_eq!(fmt_f64(123456789012345.0), "123456789012345");
        assert_eq!(fmt_f64(-2.5e-9), "-2.5e-9");
        assert_eq!(fmt_f64(f64::NEG_INFINITY), "-inf");
        assert_eq!(fmt_f32(0.1), "0.1");
        assert_eq!(fmt_f32(1.0 / 3.0), "0.33333334");
        for &x in &[0.1f64, 1.0 / 3.0, 2.0f64.sqrt() * 1e-9, 6.02214076e23, -1.5e300, 5e-324] {
            assert_eq!(fmt_f64(x).parse::<f64>().unwrap().to_bits(), x.to_bits());
        }
        for &x in &[0.1f32, 1.0 / 3.0, 1e-8, 3.4e38, -7.25e-12] {
            assert_eq!(fmt_f32(x).parse::<f32>().unwrap().to_bits(), x.to_bits());
        }
    }

    #[test]
    fn escaping() {
        assert_eq!(quote("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\x01\"");
        assert_eq!(asset("textures/a.png"), "@textures/a.png@");
        assert_eq!(asset("x@y"), "@@@x@y@@@");
    }
}
