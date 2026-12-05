//! USDA text -> [`Layer`] (USD Core Specification v1.1.0, "## Text").
//!
//! A hand-written recursive-descent parser. Newlines are treated as ordinary whitespace
//! (statement boundaries are recovered from the token structure), which accepts every file
//! the grammar accepts plus a few lenient forms seen in the compliance assets.
//!
//! Kept in the layer: layer metadata (dictionaries, `subLayers` asset paths, which are recorded
//! but never composed), prim specs (`def` / `over` / `class`, typed or untyped) with their
//! metadata and list ops, attributes (all scalar / vector / matrix / array types of the
//! foundational type table and their role aliases, `uniform` / `custom`, `None` blocks,
//! `.connect` list ops, metadata such as `interpolation` and `elementSize`), relationships
//! with target list ops, and `reorder` statements (`primOrder` / `propertyOrder`).
//!
//! Parsed and skipped (each recorded as a note): `variantSet` blocks, `.timeSamples` and
//! `.spline` values (the attribute keeps a `Value::Unsupported("timeSamples" | "spline")`
//! marker), `references` / `payload` (kept as `Value::Unsupported`), `relocates`, values of
//! types without a [`Value`] variant (kept as `Value::Unsupported(type)`), relationship
//! `.default` / `.timeSamples`. `inherits` / `specializes` are kept as path list ops but
//! never composed.
//!
//! Widening: `half2/3/4` (and their role aliases and arrays) are stored as the `float`
//! vector variants, `half[]` as `FloatArray`, `quath` as `Quatf`, `timecode` as `Double`.
//!
//! Safety: no panics; input is capped at [`MAX_USDA_BYTES`]; nesting (prims, dictionaries,
//! values, skipped blocks) is capped at [`MAX_DEPTH`]; errors carry `line:column`.

use super::sdf::{Layer, ListOp, SdfPath, Spec, SpecType, Specifier, Value, Variability};

/// Largest accepted USDA text.
pub const MAX_USDA_BYTES: usize = 256 * 1024 * 1024;
/// Deepest accepted nesting of prims, dictionaries, values and skipped blocks.
pub const MAX_DEPTH: usize = 128;
const MAX_NOTES: usize = 64;

/// Parse USDA text into a layer.
pub fn read_usda(text: &str) -> Result<Layer, String> {
    read_usda_with_notes(text).map(|(l, _)| l)
}

/// Parse USDA text into a layer plus notes about constructs that were parsed and skipped.
pub fn read_usda_with_notes(text: &str) -> Result<(Layer, Vec<String>), String> {
    if text.len() > MAX_USDA_BYTES {
        return Err(format!("usda: input exceeds {MAX_USDA_BYTES} bytes"));
    }
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut p = Parser { src: text, b: text.as_bytes(), i: 0, depth: 0, layer: Layer::new(), notes: Vec::new(), dropped: 0 };
    p.layer_spec()?;
    let mut notes = p.notes;
    if p.dropped > 0 {
        notes.push(format!("... and {} more note(s)", p.dropped));
    }
    Ok((p.layer, notes))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListKind {
    Delete,
    Add,
    Prepend,
    Append,
    Reorder,
}

impl ListKind {
    fn from_kw(s: &str) -> Option<Self> {
        Some(match s {
            "delete" => Self::Delete,
            "add" => Self::Add,
            "prepend" => Self::Prepend,
            "append" => Self::Append,
            "reorder" => Self::Reorder,
            _ => return None,
        })
    }
}

fn set_listop<T>(op: &mut ListOp<T>, kind: Option<ListKind>, items: Vec<T>) {
    match kind {
        None => op.explicit = Some(items),
        Some(ListKind::Delete) => op.deleted = items,
        Some(ListKind::Add) => op.added = items,
        Some(ListKind::Prepend) => op.prepended = items,
        Some(ListKind::Append) => op.appended = items,
        Some(ListKind::Reorder) => op.ordered = items,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetaCtx {
    Layer,
    Prim,
    Attr,
    Rel,
}

/// Element type of a typed value (after role aliases are resolved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Elem {
    Bool,
    UChar,
    Int,
    UInt,
    Int64,
    UInt64,
    Half,
    Float,
    Double,
    Str,
    Token,
    Asset,
    F2,
    F3,
    F4,
    D2,
    D3,
    D4,
    I2,
    I3,
    I4,
    Quatf,
    Quatd,
    M4,
}

/// Resolve a USD value type name (`point3f`, `texCoord2f[]`, `matrix4d`, ...) to its element
/// type and array flag. `None` for types without a [`Value`] representation.
fn parse_type(ty: &str) -> Option<(Elem, bool)> {
    let (base, array) = match ty.strip_suffix("[]") {
        Some(b) => (b.trim_end(), true),
        None => (ty, false),
    };
    let elem = match base {
        "bool" => Elem::Bool,
        "uchar" => Elem::UChar,
        "int" => Elem::Int,
        "uint" => Elem::UInt,
        "int64" => Elem::Int64,
        "uint64" => Elem::UInt64,
        "half" => Elem::Half,
        "float" => Elem::Float,
        "double" | "timecode" => Elem::Double,
        "string" => Elem::Str,
        "token" => Elem::Token,
        "asset" => Elem::Asset,
        "float2" | "half2" | "texCoord2f" | "texCoord2h" => Elem::F2,
        "float3" | "half3" | "point3f" | "point3h" | "normal3f" | "normal3h" | "vector3f" | "vector3h" | "color3f"
        | "color3h" | "texCoord3f" | "texCoord3h" => Elem::F3,
        "float4" | "half4" | "color4f" | "color4h" => Elem::F4,
        "double2" | "texCoord2d" => Elem::D2,
        "double3" | "point3d" | "normal3d" | "vector3d" | "color3d" | "texCoord3d" => Elem::D3,
        "double4" | "color4d" => Elem::D4,
        "int2" => Elem::I2,
        "int3" => Elem::I3,
        "int4" => Elem::I4,
        "quatf" | "quath" => Elem::Quatf,
        "quatd" => Elem::Quatd,
        "matrix4d" | "frame4d" => Elem::M4,
        _ => return None,
    };
    if array {
        // Array element types that have a Value variant.
        let ok = matches!(
            elem,
            Elem::Bool
                | Elem::Int
                | Elem::Half
                | Elem::Float
                | Elem::Double
                | Elem::Str
                | Elem::Token
                | Elem::Asset
                | Elem::F2
                | Elem::F3
                | Elem::F4
                | Elem::D2
                | Elem::D3
                | Elem::M4
        );
        if !ok {
            return None;
        }
    }
    Some((elem, array))
}

/// Known metadata fields and their value types (untyped in the text).
fn known_meta_type(key: &str) -> Option<&'static str> {
    Some(match key {
        "defaultPrim" | "upAxis" | "kind" | "interpolation" | "connectability" | "colorSpace" | "renderType"
        | "symmetryFunction" | "permission" | "purpose" => "token",
        "metersPerUnit" | "kilogramsPerUnit" | "framesPerSecond" | "timeCodesPerSecond" | "startTimeCode"
        | "endTimeCode" | "startFrame" | "endFrame" => "double",
        "framePrecision" | "elementSize" => "int",
        "active" | "hidden" | "instanceable" => "bool",
        "displayName" | "displayGroup" | "owner" | "sessionOwner" | "comment" | "documentation" | "prefix"
        | "suffix" => "string",
        "allowedTokens" => "token[]",
        _ => return None,
    })
}

/// Generic (untyped) value tree, used for untyped metadata and skipped values.
#[derive(Debug, Clone)]
enum Node {
    Num(String),
    Ident(String),
    Str(String),
    Asset(String),
    Path(String),
    Tuple(Vec<Node>),
    List(Vec<Node>),
    Dict(Vec<(String, Value)>),
    Block,
}

fn is_int_literal(s: &str) -> bool {
    let d = s.strip_prefix(['-', '+']).unwrap_or(s);
    !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit())
}

fn parse_f64_lit(s: &str) -> Option<f64> {
    match s {
        "inf" | "+inf" => return Some(f64::INFINITY),
        "-inf" => return Some(f64::NEG_INFINITY),
        "nan" | "-nan" | "+nan" => return Some(f64::NAN),
        _ => {}
    }
    s.strip_prefix('+').unwrap_or(s).parse::<f64>().ok()
}

fn parse_f32_lit(s: &str) -> Option<f32> {
    match s {
        "inf" | "+inf" => return Some(f32::INFINITY),
        "-inf" => return Some(f32::NEG_INFINITY),
        "nan" | "-nan" | "+nan" => return Some(f32::NAN),
        _ => {}
    }
    s.strip_prefix('+').unwrap_or(s).parse::<f32>().ok()
}

fn parse_i64_lit(s: &str) -> Option<i64> {
    if is_int_literal(s) {
        return s.strip_prefix('+').unwrap_or(s).parse::<i64>().ok();
    }
    // Coerce an integral float literal (`4.0`, `1e3`).
    let f = parse_f64_lit(s)?;
    if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.2e18 {
        Some(f as i64)
    } else {
        None
    }
}

/// `f32` -> IEEE 754 binary16 bits, round to nearest even.
pub fn f32_to_half(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 112;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut r = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

fn node_kind(n: &Node) -> &'static str {
    match n {
        Node::Num(_) => "number",
        Node::Ident(_) => "identifier",
        Node::Str(_) => "string",
        Node::Asset(_) => "asset",
        Node::Path(_) => "path",
        Node::Tuple(_) => "tuple",
        Node::List(_) => "list",
        Node::Dict(_) => "dictionary",
        Node::Block => "None",
    }
}

/// Best-effort value for an untyped node.
fn infer(n: Node, anchor: &SdfPath) -> Value {
    match n {
        Node::Block => Value::ValueBlock,
        Node::Str(s) => Value::String(s),
        Node::Asset(s) => Value::Asset(s),
        Node::Path(p) => Value::PathVector(resolve_path(&p, anchor).into_iter().collect()),
        Node::Dict(d) => Value::Dictionary(d),
        Node::Ident(s) => match s.as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            "inf" => Value::Double(f64::INFINITY),
            "nan" => Value::Double(f64::NAN),
            _ => Value::Token(s),
        },
        Node::Num(s) => {
            if is_int_literal(&s) {
                if let Ok(v) = s.strip_prefix('+').unwrap_or(&s).parse::<i32>() {
                    return Value::Int(v);
                }
                if let Ok(v) = s.strip_prefix('+').unwrap_or(&s).parse::<i64>() {
                    return Value::Int64(v);
                }
            }
            parse_f64_lit(&s).map_or(Value::Unsupported("number".into()), Value::Double)
        }
        Node::Tuple(items) => {
            let nums: Option<Vec<f64>> =
                items.iter().map(|x| if let Node::Num(s) = x { parse_f64_lit(s) } else { None }).collect();
            match nums.as_deref() {
                Some([a, b]) => Value::Vec2d([*a, *b]),
                Some([a, b, c]) => Value::Vec3d([*a, *b, *c]),
                Some([a, b, c, d]) => Value::Vec4d([*a, *b, *c, *d]),
                _ => Value::Unsupported("tuple".into()),
            }
        }
        Node::List(items) => infer_list(items, anchor),
    }
}

fn infer_list(items: Vec<Node>, anchor: &SdfPath) -> Value {
    if items.is_empty() {
        return Value::TokenArray(Vec::new());
    }
    let all = |f: fn(&Node) -> bool| items.iter().all(f);
    if all(|n| matches!(n, Node::Str(_))) {
        return Value::StringArray(items.into_iter().filter_map(|n| if let Node::Str(s) = n { Some(s) } else { None }).collect());
    }
    if all(|n| matches!(n, Node::Ident(_))) {
        return Value::TokenArray(items.into_iter().filter_map(|n| if let Node::Ident(s) = n { Some(s) } else { None }).collect());
    }
    if all(|n| matches!(n, Node::Asset(_))) {
        return Value::AssetArray(items.into_iter().filter_map(|n| if let Node::Asset(s) = n { Some(s) } else { None }).collect());
    }
    if all(|n| matches!(n, Node::Path(_))) {
        return Value::PathVector(
            items.iter().filter_map(|n| if let Node::Path(p) = n { resolve_path(p, anchor) } else { None }).collect(),
        );
    }
    if all(|n| matches!(n, Node::Num(s) if is_int_literal(s))) {
        let v: Option<Vec<i32>> =
            items.iter().map(|n| if let Node::Num(s) = n { s.strip_prefix('+').unwrap_or(s).parse().ok() } else { None }).collect();
        if let Some(v) = v {
            return Value::IntArray(v);
        }
    }
    if all(|n| matches!(n, Node::Num(_))) {
        let v: Option<Vec<f64>> = items.iter().map(|n| if let Node::Num(s) = n { parse_f64_lit(s) } else { None }).collect();
        if let Some(v) = v {
            return Value::DoubleArray(v);
        }
    }
    Value::Unsupported("list".into())
}

/// Resolve a path reference against `anchor` (a prim path). Empty references yield `None`.
fn resolve_path(raw: &str, anchor: &SdfPath) -> Option<SdfPath> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.starts_with('/') {
        let s = if raw.len() > 1 { raw.trim_end_matches('/') } else { raw };
        return SdfPath::new(s).ok();
    }
    let base = anchor.prim_path();
    let mut segs: Vec<String> =
        base.as_str().split('/').filter(|s| !s.is_empty()).map(str::to_string).collect();
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop()?;
            }
            s if s.starts_with('.') => {
                // Property of the current prim (`.prop`).
                segs.last_mut()?.push_str(s);
            }
            s => segs.push(s.to_string()),
        }
    }
    SdfPath::new(format!("/{}", segs.join("/"))).ok()
}

struct Parser<'a> {
    src: &'a str,
    b: &'a [u8],
    i: usize,
    depth: usize,
    layer: Layer,
    notes: Vec<String>,
    dropped: usize,
}

fn is_id_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c >= 0x80
}

fn is_id_cont(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80
}

impl<'a> Parser<'a> {
    // ---------------------------------------------------------------- diagnostics

    fn pos(&self, at: usize) -> (usize, usize) {
        let at = at.min(self.b.len());
        let before = &self.b[..at];
        let line = before.iter().filter(|&&c| c == b'\n').count() + 1;
        let line_start = before.iter().rposition(|&c| c == b'\n').map_or(0, |p| p + 1);
        let col = String::from_utf8_lossy(&self.b[line_start..at]).chars().count() + 1;
        (line, col)
    }

    fn error_at(&self, at: usize, msg: impl AsRef<str>) -> String {
        let (l, c) = self.pos(at);
        format!("usda {l}:{c}: {}", msg.as_ref())
    }

    fn fail<T>(&self, msg: impl AsRef<str>) -> Result<T, String> {
        Err(self.error_at(self.i, msg))
    }

    fn note(&mut self, msg: String) {
        if self.notes.contains(&msg) {
            return;
        }
        if self.notes.len() >= MAX_NOTES {
            self.dropped += 1;
        } else {
            self.notes.push(msg);
        }
    }

    fn enter(&mut self) -> Result<(), String> {
        if self.depth >= MAX_DEPTH {
            return self.fail(format!("nesting deeper than {MAX_DEPTH} levels"));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    // ---------------------------------------------------------------- lexing

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn peek_at(&self, k: usize) -> Option<u8> {
        self.b.get(self.i + k).copied()
    }

    fn starts(&self, s: &[u8]) -> bool {
        self.b.get(self.i..).is_some_and(|r| r.starts_with(s))
    }

    /// Skip whitespace (including newlines) and comments.
    fn ws(&mut self) -> Result<(), String> {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n' | b'\x0c') => self.i += 1,
                Some(b'#') => self.skip_line(),
                Some(b'/') if self.peek_at(1) == Some(b'/') => self.skip_line(),
                Some(b'/') if self.peek_at(1) == Some(b'*') => {
                    let start = self.i;
                    match self.b[self.i + 2..].windows(2).position(|w| w == b"*/") {
                        Some(p) => self.i += p + 4,
                        None => return Err(self.error_at(start, "unterminated /* comment")),
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn skip_line(&mut self) {
        while let Some(c) = self.peek() {
            if c == b'\n' || c == b'\r' {
                break;
            }
            self.i += 1;
        }
    }

    /// After whitespace, consume `c` if it is next.
    fn eat(&mut self, c: u8) -> Result<bool, String> {
        self.ws()?;
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.eat(c)? {
            Ok(())
        } else {
            let found = self.describe_here();
            self.fail(format!("expected '{}', found {found}", c as char))
        }
    }

    fn describe_here(&self) -> String {
        match self.peek() {
            None => "end of file".into(),
            Some(_) => {
                let rest = self.src.get(self.i..).unwrap_or("");
                let tok: String = rest.chars().take_while(|c| !c.is_whitespace()).take(16).collect();
                format!("'{tok}'")
            }
        }
    }

    fn ident(&mut self) -> Option<&'a str> {
        let start = self.i;
        if !self.peek().is_some_and(is_id_start) {
            return None;
        }
        while self.peek().is_some_and(is_id_cont) {
            self.i += 1;
        }
        self.src.get(start..self.i)
    }

    fn peek_ident(&mut self) -> Result<Option<&'a str>, String> {
        self.ws()?;
        let save = self.i;
        let id = self.ident();
        self.i = save;
        Ok(id)
    }

    /// Consume keyword `k` if it is the next identifier.
    fn kw(&mut self, k: &str) -> Result<bool, String> {
        if self.peek_ident()? == Some(k) {
            self.i += k.len();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// `BaseIdentifier (':' BaseIdentifier)*`.
    fn namespaced(&mut self) -> Result<Option<&'a str>, String> {
        self.ws()?;
        let start = self.i;
        if self.ident().is_none() {
            return Ok(None);
        }
        while self.peek() == Some(b':') && self.peek_at(1).is_some_and(is_id_start) {
            self.i += 1;
            self.ident();
        }
        Ok(self.src.get(start..self.i))
    }

    fn string(&mut self) -> Result<String, String> {
        self.ws()?;
        let start = self.i;
        let q = match self.peek() {
            Some(c @ (b'"' | b'\'')) => c,
            _ => {
                let found = self.describe_here();
                return self.fail(format!("expected a string, found {found}"));
            }
        };
        let triple = self.starts(&[q, q, q]);
        self.i += if triple { 3 } else { 1 };
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(self.error_at(start, "unterminated string"));
            };
            if triple {
                if self.starts(&[q, q, q]) {
                    self.i += 3;
                    break;
                }
            } else if c == q {
                self.i += 1;
                break;
            } else if c == b'\n' || c == b'\r' {
                return Err(self.error_at(start, "unterminated string (newline in single-line string)"));
            }
            if c == b'\\' {
                self.i += 1;
                self.escape(&mut out)?;
            } else {
                out.push(c);
                self.i += 1;
            }
        }
        Ok(String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    fn escape(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
        let Some(e) = self.peek() else {
            return self.fail("unterminated escape");
        };
        self.i += 1;
        match e {
            b'a' => out.push(7),
            b'b' => out.push(8),
            b'f' => out.push(12),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'v' => out.push(11),
            b'x' => {
                let mut v: u32 = 0;
                let mut n = 0;
                while n < 2 {
                    match self.peek().and_then(|c| (c as char).to_digit(16)) {
                        Some(d) => {
                            v = v * 16 + d;
                            self.i += 1;
                            n += 1;
                        }
                        None => break,
                    }
                }
                if n == 0 {
                    return self.fail("\\x escape needs a hex digit");
                }
                out.push(v as u8);
            }
            b'0'..=b'7' => {
                let mut v: u32 = u32::from(e - b'0');
                let mut n = 1;
                while n < 3 {
                    match self.peek() {
                        Some(c @ b'0'..=b'7') => {
                            v = v * 8 + u32::from(c - b'0');
                            self.i += 1;
                            n += 1;
                        }
                        _ => break,
                    }
                }
                out.push((v & 0xff) as u8);
            }
            other => out.push(other),
        }
        Ok(())
    }

    fn asset(&mut self) -> Result<String, String> {
        self.ws()?;
        let start = self.i;
        if self.starts(b"@@@") {
            self.i += 3;
            let mut out: Vec<u8> = Vec::new();
            loop {
                let Some(c) = self.peek() else {
                    return Err(self.error_at(start, "unterminated @@@ asset path"));
                };
                if self.starts(b"\\@@@") {
                    out.extend_from_slice(b"@@@");
                    self.i += 4;
                } else if self.starts(b"@@@") {
                    // A run of n >= 3 '@' ends the path; the first n - 3 belong to it.
                    let mut n = 0;
                    while self.peek_at(n) == Some(b'@') {
                        n += 1;
                    }
                    out.extend(std::iter::repeat_n(b'@', n - 3));
                    self.i += n;
                    break;
                } else if c == b'\n' || c == b'\r' {
                    return Err(self.error_at(start, "newline in asset path"));
                } else {
                    out.push(c);
                    self.i += 1;
                }
            }
            return Ok(String::from_utf8_lossy(&out).into_owned());
        }
        if self.peek() != Some(b'@') {
            return self.fail("expected an asset path '@...@'");
        }
        self.i += 1;
        let s0 = self.i;
        loop {
            match self.peek() {
                None | Some(b'\n' | b'\r') => return Err(self.error_at(start, "unterminated asset path")),
                Some(b'@') => break,
                Some(_) => self.i += 1,
            }
        }
        let s = String::from_utf8_lossy(&self.b[s0..self.i]).into_owned();
        self.i += 1;
        Ok(s)
    }

    /// `<...>` raw contents.
    fn path_ref(&mut self) -> Result<String, String> {
        self.ws()?;
        let start = self.i;
        if self.peek() != Some(b'<') {
            return self.fail("expected a path '<...>'");
        }
        self.i += 1;
        let s0 = self.i;
        loop {
            match self.peek() {
                None | Some(b'\n' | b'\r') => return Err(self.error_at(start, "unterminated path reference")),
                Some(b'>') => break,
                Some(_) => self.i += 1,
            }
        }
        let s = String::from_utf8_lossy(&self.b[s0..self.i]).into_owned();
        self.i += 1;
        Ok(s)
    }

    /// Number token text (`-1.5e3`, `.5`, `inf`, `-inf`, `nan`), or `None` (nothing consumed).
    fn number(&mut self) -> Result<Option<&'a str>, String> {
        self.ws()?;
        let start = self.i;
        if matches!(self.peek(), Some(b'-' | b'+')) {
            self.i += 1;
        }
        let save = self.i;
        if let Some(id) = self.ident() {
            if id == "inf" || id == "nan" {
                return Ok(self.src.get(start..self.i));
            }
            self.i = start;
            return Ok(None);
        }
        self.i = save;
        let mut digits = 0;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
            digits += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            self.i = start;
            return Ok(None);
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let mut k = 1;
            if matches!(self.peek_at(1), Some(b'-' | b'+')) {
                k = 2;
            }
            if self.peek_at(k).is_some_and(|c| c.is_ascii_digit()) {
                self.i += k;
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.i += 1;
                }
            }
        }
        Ok(self.src.get(start..self.i))
    }

    fn num_text(&mut self) -> Result<&'a str, String> {
        match self.number()? {
            Some(s) => Ok(s),
            None => {
                let found = self.describe_here();
                self.fail(format!("expected a number, found {found}"))
            }
        }
    }

    fn f64v(&mut self) -> Result<f64, String> {
        let at = self.i;
        let s = self.num_text()?;
        parse_f64_lit(s).ok_or_else(|| self.error_at(at, format!("bad number '{s}'")))
    }

    fn f32v(&mut self) -> Result<f32, String> {
        let at = self.i;
        let s = self.num_text()?;
        parse_f32_lit(s).ok_or_else(|| self.error_at(at, format!("bad number '{s}'")))
    }

    fn intv(&mut self, lo: i64, hi: i64) -> Result<i64, String> {
        self.ws()?;
        let at = self.i;
        let s = self.num_text()?;
        match parse_i64_lit(s) {
            Some(v) if (lo..=hi).contains(&v) => Ok(v),
            _ => Err(self.error_at(at, format!("expected an integer in {lo}..={hi}, found '{s}'"))),
        }
    }

    fn u64v(&mut self) -> Result<u64, String> {
        self.ws()?;
        let at = self.i;
        let s = self.num_text()?;
        s.strip_prefix('+')
            .unwrap_or(s)
            .parse::<u64>()
            .ok()
            .or_else(|| parse_i64_lit(s).and_then(|v| u64::try_from(v).ok()))
            .ok_or_else(|| self.error_at(at, format!("expected an unsigned integer, found '{s}'")))
    }

    fn boolv(&mut self) -> Result<bool, String> {
        self.ws()?;
        if self.kw("true")? {
            return Ok(true);
        }
        if self.kw("false")? {
            return Ok(false);
        }
        let at = self.i;
        let s = self.num_text()?;
        parse_f64_lit(s).map(|v| v != 0.0).ok_or_else(|| self.error_at(at, format!("expected a bool, found '{s}'")))
    }

    // ---------------------------------------------------------------- composite values

    /// `[ item, item, ... ]` with optional trailing comma.
    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        loop {
            if self.eat(b']')? {
                break;
            }
            out.push(item(self)?);
            if self.eat(b',')? {
                continue;
            }
            self.expect(b']')?;
            break;
        }
        Ok(out)
    }

    /// `( x, y, ... )` with exactly `N` items.
    fn tuple<T: Copy + Default, const N: usize>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<[T; N], String> {
        self.expect(b'(')?;
        let mut out = [T::default(); N];
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = item(self)?;
            if k + 1 < N {
                self.expect(b',')?;
            }
        }
        self.eat(b',')?;
        if !self.eat(b')')? {
            return self.fail(format!("expected ')' closing a {N}-tuple"));
        }
        Ok(out)
    }

    fn matrix4(&mut self) -> Result<[f64; 16], String> {
        let rows: [[f64; 4]; 4] = self.tuple(|p| p.tuple(|q| q.f64v()))?;
        let mut m = [0.0; 16];
        for (r, row) in rows.iter().enumerate() {
            m[r * 4..r * 4 + 4].copy_from_slice(row);
        }
        Ok(m)
    }

    fn quat<T: Copy + Default>(&mut self, f: impl FnMut(&mut Self) -> Result<T, String>) -> Result<[T; 4], String> {
        // Text is (real, i, j, k); stored as [i, j, k, real].
        let [w, i, j, k]: [T; 4] = self.tuple(f)?;
        Ok([i, j, k, w])
    }

    fn token_or_string(&mut self) -> Result<String, String> {
        self.string()
    }

    fn scalar(&mut self, e: Elem) -> Result<Value, String> {
        Ok(match e {
            Elem::Bool => Value::Bool(self.boolv()?),
            Elem::UChar => Value::UChar(self.intv(0, 255)? as u8),
            Elem::Int => Value::Int(self.intv(i64::from(i32::MIN), i64::from(i32::MAX))? as i32),
            Elem::UInt => Value::UInt(self.intv(0, i64::from(u32::MAX))? as u32),
            Elem::Int64 => Value::Int64(self.intv(i64::MIN, i64::MAX)?),
            Elem::UInt64 => Value::UInt64(self.u64v()?),
            Elem::Half => Value::Half(f32_to_half(self.f32v()?)),
            Elem::Float => Value::Float(self.f32v()?),
            Elem::Double => Value::Double(self.f64v()?),
            Elem::Str => Value::String(self.string()?),
            Elem::Token => Value::Token(self.token_or_string()?),
            Elem::Asset => {
                self.ws()?;
                if matches!(self.peek(), Some(b'"' | b'\'')) {
                    Value::Asset(self.string()?)
                } else {
                    Value::Asset(self.asset()?)
                }
            }
            Elem::F2 => Value::Vec2f(self.tuple(|p| p.f32v())?),
            Elem::F3 => Value::Vec3f(self.tuple(|p| p.f32v())?),
            Elem::F4 => Value::Vec4f(self.tuple(|p| p.f32v())?),
            Elem::D2 => Value::Vec2d(self.tuple(|p| p.f64v())?),
            Elem::D3 => Value::Vec3d(self.tuple(|p| p.f64v())?),
            Elem::D4 => Value::Vec4d(self.tuple(|p| p.f64v())?),
            Elem::I2 => Value::Vec2i(self.tuple(|p| p.intv(i64::from(i32::MIN), i64::from(i32::MAX)).map(|v| v as i32))?),
            Elem::I3 => Value::Vec3i(self.tuple(|p| p.intv(i64::from(i32::MIN), i64::from(i32::MAX)).map(|v| v as i32))?),
            Elem::I4 => Value::Vec4i(self.tuple(|p| p.intv(i64::from(i32::MIN), i64::from(i32::MAX)).map(|v| v as i32))?),
            Elem::Quatf => Value::Quatf(self.quat(|p| p.f32v())?),
            Elem::Quatd => Value::Quatd(self.quat(|p| p.f64v())?),
            Elem::M4 => Value::Matrix4d(self.matrix4()?),
        })
    }

    fn array(&mut self, e: Elem) -> Result<Value, String> {
        let i32r = (i64::from(i32::MIN), i64::from(i32::MAX));
        Ok(match e {
            Elem::Bool => Value::BoolArray(self.list(|p| p.boolv())?),
            Elem::Int => Value::IntArray(self.list(|p| p.intv(i32r.0, i32r.1).map(|v| v as i32))?),
            Elem::Half | Elem::Float => Value::FloatArray(self.list(|p| p.f32v())?),
            Elem::Double => Value::DoubleArray(self.list(|p| p.f64v())?),
            Elem::Str => Value::StringArray(self.list(|p| p.string())?),
            Elem::Token => Value::TokenArray(self.list(|p| p.string())?),
            Elem::Asset => Value::AssetArray(self.list(|p| {
                p.ws()?;
                if matches!(p.peek(), Some(b'"' | b'\'')) { p.string() } else { p.asset() }
            })?),
            Elem::F2 => Value::Vec2fArray(self.list(|p| p.tuple(|q| q.f32v()))?),
            Elem::F3 => Value::Vec3fArray(self.list(|p| p.tuple(|q| q.f32v()))?),
            Elem::F4 => Value::Vec4fArray(self.list(|p| p.tuple(|q| q.f32v()))?),
            Elem::D2 => Value::Vec2dArray(self.list(|p| p.tuple(|q| q.f64v()))?),
            Elem::D3 => Value::Vec3dArray(self.list(|p| p.tuple(|q| q.f64v()))?),
            Elem::M4 => Value::Matrix4dArray(self.list(|p| p.matrix4())?),
            other => return self.fail(format!("no array representation for {other:?}")),
        })
    }

    /// A value of declared type `ty` (`None` -> value block). Values of types without a
    /// `Value` variant are parsed generically and replaced by `Value::Unsupported(ty)`.
    fn typed_value(&mut self, ty: &str, owner: &SdfPath) -> Result<Value, String> {
        if self.kw("None")? {
            return Ok(Value::ValueBlock);
        }
        match parse_type(ty) {
            Some((e, true)) => self.array(e),
            Some((e, false)) => self.scalar(e),
            None => {
                self.node(owner)?;
                self.note(format!("{owner}: value of unsupported type '{ty}' skipped"));
                Ok(Value::Unsupported(ty.to_string()))
            }
        }
    }

    /// Generic value (untyped metadata, skipped values).
    fn node(&mut self, anchor: &SdfPath) -> Result<Node, String> {
        self.ws()?;
        self.enter()?;
        let r = self.node_inner(anchor);
        self.leave();
        r
    }

    fn node_inner(&mut self, anchor: &SdfPath) -> Result<Node, String> {
        Ok(match self.peek() {
            Some(b'"' | b'\'') => Node::Str(self.string()?),
            Some(b'@') => Node::Asset(self.asset()?),
            Some(b'<') => Node::Path(self.path_ref()?),
            Some(b'(') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    if self.eat(b')')? {
                        break;
                    }
                    items.push(self.node(anchor)?);
                    if !self.eat(b',')? {
                        self.expect(b')')?;
                        break;
                    }
                }
                Node::Tuple(items)
            }
            Some(b'[') => Node::List(self.list(|p| p.node(anchor))?),
            Some(b'{') => Node::Dict(self.dictionary(anchor)?),
            _ => {
                if let Some(n) = self.number()? {
                    Node::Num(n.to_string())
                } else if let Some(id) = self.ident() {
                    if id == "None" { Node::Block } else { Node::Ident(id.to_string()) }
                } else {
                    let found = self.describe_here();
                    return self.fail(format!("expected a value, found {found}"));
                }
            }
        })
    }

    /// `{ type key = value ... }` typed dictionary.
    fn dictionary(&mut self, anchor: &SdfPath) -> Result<Vec<(String, Value)>, String> {
        self.expect(b'{')?;
        self.enter()?;
        let mut out: Vec<(String, Value)> = Vec::new();
        loop {
            self.ws()?;
            if self.eat(b';')? {
                continue;
            }
            if self.eat(b'}')? {
                break;
            }
            if self.peek().is_none() {
                return self.fail("unterminated dictionary");
            }
            let (key, value) = if self.kw("dictionary")? {
                let key = self.dict_key()?;
                self.expect(b'=')?;
                (key, Value::Dictionary(self.dictionary(anchor)?))
            } else {
                let Some(ty) = self.namespaced()? else {
                    let found = self.describe_here();
                    return self.fail(format!("expected a dictionary entry type, found {found}"));
                };
                let mut ty = ty.to_string();
                if self.eat(b'[')? {
                    self.expect(b']')?;
                    ty.push_str("[]");
                }
                let key = self.dict_key()?;
                self.expect(b'=')?;
                (key, self.typed_value(&ty, anchor)?)
            };
            match out.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => out.push((key, value)),
            }
        }
        self.leave();
        Ok(out)
    }

    fn dict_key(&mut self) -> Result<String, String> {
        self.ws()?;
        if matches!(self.peek(), Some(b'"' | b'\'')) {
            return self.string();
        }
        match self.namespaced()? {
            Some(k) => Ok(k.to_string()),
            None => {
                let found = self.describe_here();
                self.fail(format!("expected a dictionary key, found {found}"))
            }
        }
    }

    /// Skip a balanced `{...}`, `(...)` or `[...]` block, honouring strings, assets, paths
    /// and comments.
    fn skip_balanced(&mut self) -> Result<(), String> {
        self.ws()?;
        let start = self.i;
        let mut stack: Vec<u8> = Vec::new();
        loop {
            self.ws()?;
            let Some(c) = self.peek() else {
                return Err(self.error_at(start, "unterminated block"));
            };
            match c {
                b'{' | b'(' | b'[' => {
                    if stack.len() >= MAX_DEPTH {
                        return self.fail(format!("nesting deeper than {MAX_DEPTH} levels"));
                    }
                    stack.push(match c {
                        b'{' => b'}',
                        b'(' => b')',
                        _ => b']',
                    });
                    self.i += 1;
                }
                b'}' | b')' | b']' => {
                    if stack.pop() != Some(c) {
                        return self.fail(format!("mismatched '{}'", c as char));
                    }
                    self.i += 1;
                    if stack.is_empty() {
                        return Ok(());
                    }
                }
                b'"' | b'\'' => {
                    self.string()?;
                }
                b'@' => {
                    self.asset()?;
                }
                b'<' => {
                    self.path_ref()?;
                }
                _ => {
                    if stack.is_empty() {
                        return self.fail("expected '{', '(' or '['");
                    }
                    self.i += 1;
                }
            }
        }
    }

    // ---------------------------------------------------------------- layer structure

    fn layer_spec(&mut self) -> Result<(), String> {
        if !self.starts(b"#usda") {
            return Err(self.error_at(0, "missing '#usda' header (not a USDA file)"));
        }
        self.i = 5;
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.i += 1;
        }
        let vstart = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'.') {
            self.i += 1;
        }
        let version = self.src.get(vstart..self.i).unwrap_or("");
        let parts: Vec<&str> = version.split('.').collect();
        if parts.len() < 2 || parts.len() > 3 || parts.iter().any(|p| p.is_empty()) {
            return Err(self.error_at(vstart, format!("malformed usda version '{version}'")));
        }
        if parts[0] != "1" {
            return Err(self.error_at(vstart, format!("unsupported usda version '{version}' (expected 1.x)")));
        }
        self.skip_line();
        let root = SdfPath::root();
        self.ws()?;
        if self.peek() == Some(b'(') {
            self.metadata_block(&root, MetaCtx::Layer)?;
        }
        loop {
            self.ws()?;
            if self.peek().is_none() {
                break;
            }
            if self.eat(b';')? {
                continue;
            }
            let at = self.i;
            let Some(id) = self.ident() else {
                let found = self.describe_here();
                return self.fail(format!("expected 'def', 'over', 'class' or 'reorder', found {found}"));
            };
            match id {
                "def" => self.prim(&root, Specifier::Def)?,
                "over" => self.prim(&root, Specifier::Over)?,
                "class" => self.prim(&root, Specifier::Class)?,
                "reorder" => {
                    if !self.kw("rootPrims")? {
                        return self.fail("expected 'rootPrims' after 'reorder'");
                    }
                    self.expect(b'=')?;
                    let names = self.name_list()?;
                    self.layer.set_layer_field("primOrder", Value::TokenVector(names));
                }
                other => {
                    return Err(self.error_at(at, format!("expected 'def', 'over', 'class' or 'reorder', found '{other}'")));
                }
            }
        }
        Ok(())
    }

    /// `"name"` or `["a", "b"]`.
    fn name_list(&mut self) -> Result<Vec<String>, String> {
        self.ws()?;
        if self.peek() == Some(b'[') {
            self.list(|p| p.string())
        } else {
            Ok(vec![self.string()?])
        }
    }

    fn add_child_name(&mut self, parent: &SdfPath, field: &str, name: &str) -> Result<(), String> {
        let spec = self.layer.specs.get_mut(parent).ok_or_else(|| format!("usda: no spec at {parent}"))?;
        match spec.get_mut(field) {
            Some(Value::TokenVector(v)) => {
                if !v.iter().any(|n| n == name) {
                    v.push(name.to_string());
                }
            }
            _ => spec.set(field, Value::TokenVector(vec![name.to_string()])),
        }
        Ok(())
    }

    fn prim(&mut self, parent: &SdfPath, specifier: Specifier) -> Result<(), String> {
        self.enter()?;
        self.ws()?;
        let type_name = if self.peek().is_some_and(is_id_start) { self.namespaced()? } else { None };
        self.ws()?;
        let name_at = self.i;
        let name = self.string()?;
        let bad = name.is_empty()
            || name.chars().any(|c| c.is_whitespace() || c.is_control() || "/.<>[]{}@\"'".contains(c));
        if bad {
            return Err(self.error_at(name_at, format!("invalid prim name '{name}'")));
        }
        let path = parent.child(&name);
        if self.layer.specs.contains_key(&path) {
            return Err(self.error_at(name_at, format!("duplicate prim spec {path}")));
        }
        self.add_child_name(parent, "primChildren", &name)?;
        let mut spec = Spec::new(SpecType::Prim);
        spec.set("specifier", Value::Specifier(specifier));
        if let Some(t) = type_name {
            spec.set("typeName", Value::Token(t.to_string()));
        }
        self.layer.specs.insert(path.clone(), spec);
        self.ws()?;
        if self.peek() == Some(b'(') {
            self.metadata_block(&path, MetaCtx::Prim)?;
        }
        self.expect(b'{')?;
        self.prim_contents(&path)?;
        self.leave();
        Ok(())
    }

    fn prim_contents(&mut self, path: &SdfPath) -> Result<(), String> {
        loop {
            self.ws()?;
            if self.eat(b';')? {
                continue;
            }
            if self.eat(b'}')? {
                return Ok(());
            }
            if self.peek().is_none() {
                return self.fail(format!("unexpected end of file inside prim {path}"));
            }
            let save = self.i;
            let Some(id) = self.ident() else {
                let found = self.describe_here();
                return self.fail(format!("expected a property, prim or '}}' in {path}, found {found}"));
            };
            match id {
                "def" => self.prim(path, Specifier::Def)?,
                "over" => self.prim(path, Specifier::Over)?,
                "class" => self.prim(path, Specifier::Class)?,
                "variantSet" => {
                    let name = self.string()?;
                    self.expect(b'=')?;
                    self.skip_balanced()?;
                    self.note(format!("{path}: variantSet '{name}' skipped (variants are not composed)"));
                }
                "reorder" => match self.peek_ident()? {
                    Some(k @ ("nameChildren" | "properties")) => {
                        self.i += k.len();
                        self.expect(b'=')?;
                        let names = self.name_list()?;
                        let field = if k == "nameChildren" { "primOrder" } else { "propertyOrder" };
                        if let Some(spec) = self.layer.specs.get_mut(path) {
                            spec.set(field, Value::TokenVector(names));
                        }
                    }
                    _ => self.property(path, Some(ListKind::Reorder))?,
                },
                kw if ListKind::from_kw(kw).is_some() => self.property(path, ListKind::from_kw(kw))?,
                _ => {
                    self.i = save;
                    self.property(path, None)?;
                }
            }
        }
    }

    fn ensure_property(
        &mut self,
        prim: &SdfPath,
        name: &str,
        spec_type: SpecType,
        at: usize,
    ) -> Result<SdfPath, String> {
        let path = prim.property(name);
        if let Some(existing) = self.layer.specs.get(&path) {
            if existing.spec_type != spec_type {
                return Err(self.error_at(at, format!("{path} redeclared as a different property kind")));
            }
            return Ok(path);
        }
        self.add_child_name(prim, "properties", name)?;
        self.layer.specs.insert(path.clone(), Spec::new(spec_type));
        Ok(path)
    }

    fn property(&mut self, prim: &SdfPath, listop: Option<ListKind>) -> Result<(), String> {
        let custom = self.kw("custom")?;
        let mut variability = Variability::Varying;
        if self.kw("uniform")? || self.kw("config")? {
            variability = Variability::Uniform;
        } else {
            self.kw("varying")?;
        }
        if self.kw("rel")? {
            return self.relationship(prim, custom, listop);
        }
        self.ws()?;
        let Some(ty) = self.namespaced()? else {
            let found = self.describe_here();
            return self.fail(format!("expected an attribute type or 'rel', found {found}"));
        };
        let mut ty = ty.to_string();
        if self.eat(b'[')? {
            self.expect(b']')?;
            ty.push_str("[]");
        }
        self.ws()?;
        let name_at = self.i;
        let Some(name) = self.namespaced()? else {
            let found = self.describe_here();
            return self.fail(format!("expected an attribute name after type '{ty}', found {found}"));
        };
        let path = self.ensure_property(prim, name, SpecType::Attribute, name_at)?;
        {
            let spec = self.layer.specs.get_mut(&path).ok_or("usda: attribute spec vanished")?;
            if spec.get("custom").is_none() || custom {
                spec.set("custom", Value::Bool(custom));
            }
            spec.set("typeName", Value::Token(ty.clone()));
            spec.set("variability", Value::Variability(variability));
        }
        if self.eat(b'.')? {
            self.ws()?;
            let kat = self.i;
            let k = self.ident().unwrap_or("");
            match k {
                "connect" => {
                    self.expect(b'=')?;
                    let targets = self.path_targets(prim)?;
                    self.merge_path_listop(&path, "connectionPaths", listop, targets)?;
                }
                "timeSamples" | "spline" => {
                    if listop.is_some() {
                        return Err(self.error_at(kat, format!("list op is not allowed on .{k}")));
                    }
                    self.expect(b'=')?;
                    self.skip_balanced()?;
                    if let Some(spec) = self.layer.specs.get_mut(&path) {
                        spec.set(k, Value::Unsupported(k.to_string()));
                    }
                    let what = if k == "spline" { "spline" } else { "time samples" };
                    self.note(format!("{path}: {what} skipped (default values only)"));
                }
                other => return Err(self.error_at(kat, format!("unknown attribute field '.{other}'"))),
            }
            return Ok(());
        }
        if let Some(kind) = listop {
            return self.fail(format!("list op '{kind:?}' on attribute {path} needs '.connect'"));
        }
        if self.eat(b'=')? {
            let v = self.typed_value(&ty, prim)?;
            if let Some(spec) = self.layer.specs.get_mut(&path) {
                spec.set("default", v);
            }
        }
        self.ws()?;
        if self.peek() == Some(b'(') {
            self.metadata_block(&path, MetaCtx::Attr)?;
        }
        Ok(())
    }

    /// `None` | `<path>` | `[<path>, ...]` resolved against `anchor`.
    fn path_targets(&mut self, anchor: &SdfPath) -> Result<Vec<SdfPath>, String> {
        if self.kw("None")? {
            return Ok(Vec::new());
        }
        self.ws()?;
        let raw = if self.peek() == Some(b'[') { self.list(|p| p.path_ref())? } else { vec![self.path_ref()?] };
        Ok(raw.iter().filter_map(|r| resolve_path(r, anchor)).collect())
    }

    fn merge_path_listop(
        &mut self,
        path: &SdfPath,
        field: &str,
        kind: Option<ListKind>,
        items: Vec<SdfPath>,
    ) -> Result<(), String> {
        let spec = self.layer.specs.get_mut(path).ok_or_else(|| format!("usda: no spec at {path}"))?;
        let mut op = match spec.get(field) {
            Some(Value::PathListOp(op)) => op.clone(),
            _ => ListOp::default(),
        };
        set_listop(&mut op, kind, items);
        spec.set(field, Value::PathListOp(op));
        Ok(())
    }

    fn relationship(&mut self, prim: &SdfPath, custom: bool, listop: Option<ListKind>) -> Result<(), String> {
        self.ws()?;
        let name_at = self.i;
        let Some(name) = self.namespaced()? else {
            let found = self.describe_here();
            return self.fail(format!("expected a relationship name, found {found}"));
        };
        let path = self.ensure_property(prim, name, SpecType::Relationship, name_at)?;
        {
            let spec = self.layer.specs.get_mut(&path).ok_or("usda: relationship spec vanished")?;
            if spec.get("custom").is_none() || custom {
                spec.set("custom", Value::Bool(custom));
            }
        }
        if self.eat(b'.')? {
            self.ws()?;
            let k = self.ident().unwrap_or("").to_string();
            self.expect(b'=')?;
            self.ws()?;
            if matches!(self.peek(), Some(b'{' | b'(' | b'[')) {
                self.skip_balanced()?;
            } else {
                self.node(prim)?;
            }
            self.note(format!("{path}: relationship .{k} skipped"));
            return Ok(());
        }
        if self.eat(b'=')? {
            let targets = self.path_targets(prim)?;
            self.merge_path_listop(&path, "targetPaths", listop, targets)?;
        } else {
            self.ws()?;
            if self.peek() == Some(b'[') {
                // Legacy `rel name [<path>]` form.
                let raw = self.list(|p| p.path_ref())?;
                let targets = raw.iter().filter_map(|r| resolve_path(r, prim)).collect();
                self.merge_path_listop(&path, "targetPaths", listop, targets)?;
            }
        }
        self.ws()?;
        if self.peek() == Some(b'(') {
            self.metadata_block(&path, MetaCtx::Rel)?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------- metadata

    fn metadata_block(&mut self, path: &SdfPath, ctx: MetaCtx) -> Result<(), String> {
        self.expect(b'(')?;
        self.enter()?;
        loop {
            self.ws()?;
            if self.eat(b';')? || self.eat(b',')? {
                continue;
            }
            if self.eat(b')')? {
                break;
            }
            match self.peek() {
                None => return self.fail("unterminated metadata block"),
                Some(b'"' | b'\'') => {
                    let s = self.string()?;
                    self.set_field(path, "comment", Value::String(s))?;
                }
                _ => {
                    let at = self.i;
                    let Some(first) = self.namespaced()? else {
                        let found = self.describe_here();
                        return self.fail(format!("expected a metadata entry, found {found}"));
                    };
                    let (kind, key) = match ListKind::from_kw(first) {
                        Some(k) => match self.namespaced()? {
                            Some(key) => (Some(k), key),
                            None => return Err(self.error_at(at, format!("expected a field name after '{first}'"))),
                        },
                        None => (None, first),
                    };
                    self.expect(b'=')?;
                    if key == "doc" && kind.is_none() {
                        let s = self.string()?;
                        self.set_field(path, "documentation", Value::String(s))?;
                    } else {
                        self.meta_value(path, ctx, key, kind)?;
                    }
                }
            }
        }
        self.leave();
        Ok(())
    }

    fn set_field(&mut self, path: &SdfPath, name: &str, v: Value) -> Result<(), String> {
        self.layer.specs.get_mut(path).ok_or_else(|| format!("usda: no spec at {path}"))?.set(name, v);
        Ok(())
    }

    /// Parse `None | item | [items]` where `item` is parsed by `item`.
    fn one_or_list<T>(&mut self, mut item: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        if self.kw("None")? {
            return Ok(Vec::new());
        }
        self.ws()?;
        if self.peek() == Some(b'[') {
            self.list(item)
        } else {
            Ok(vec![item(self)?])
        }
    }

    /// Reference / payload list item: `@asset@ <path> (params)` or `<path> (params)`.
    fn reference_item(&mut self) -> Result<String, String> {
        self.ws()?;
        let mut label = String::new();
        if self.peek() == Some(b'@') {
            label = self.asset()?;
            self.ws()?;
            if self.peek() == Some(b'<') {
                label.push_str(&format!("<{}>", self.path_ref()?));
            }
        } else {
            label.push_str(&format!("<{}>", self.path_ref()?));
        }
        self.ws()?;
        if self.peek() == Some(b'(') {
            self.skip_balanced()?;
        }
        Ok(label)
    }

    fn meta_value(&mut self, path: &SdfPath, ctx: MetaCtx, key: &str, kind: Option<ListKind>) -> Result<(), String> {
        let anchor = path.prim_path();
        match key {
            "subLayers" if ctx == MetaCtx::Layer => {
                let items = self.one_or_list(|p| {
                    let a = p.asset()?;
                    p.ws()?;
                    if p.peek() == Some(b'(') {
                        p.skip_balanced()?;
                    }
                    Ok(a)
                })?;
                if !items.is_empty() {
                    self.note(format!("subLayers recorded but not composed: {}", items.join(", ")));
                }
                self.set_field(path, "subLayers", Value::AssetArray(items))
            }
            "relocates" => {
                self.ws()?;
                if self.peek() == Some(b'{') {
                    self.skip_balanced()?;
                } else {
                    self.node(&anchor)?;
                }
                self.note(format!("{path}: relocates skipped"));
                Ok(())
            }
            "references" | "payload" => {
                let items = self.one_or_list(|p| p.reference_item())?;
                if !items.is_empty() {
                    let what = if key == "payload" { "payloads" } else { "references" };
                    self.note(format!("{path}: {what} not composed ({})", items.join(", ")));
                }
                self.set_field(path, key, Value::Unsupported(key.to_string()))
            }
            "inherits" | "specializes" => {
                let raw = self.one_or_list(|p| p.path_ref())?;
                let items: Vec<SdfPath> = raw.iter().filter_map(|r| resolve_path(r, &anchor)).collect();
                if !items.is_empty() {
                    self.note(format!("{path}: {key} not composed"));
                }
                let field = if key == "inherits" { "inheritPaths" } else { "specializes" };
                self.merge_path_listop(path, field, kind, items)
            }
            "variantSets" => {
                let names = if self.kw("None")? { Vec::new() } else { self.name_list()? };
                self.merge_string_listop(path, "variantSetNames", kind, names, false)
            }
            "variants" => {
                self.ws()?;
                let v = if self.kw("None")? { Value::ValueBlock } else { Value::Dictionary(self.dictionary(&anchor)?) };
                self.set_field(path, "variantSelection", v)
            }
            "apiSchemas" => {
                let names = self.one_or_list(|p| p.string())?;
                self.merge_string_listop(path, key, kind, names, true)
            }
            _ if kind.is_some() => {
                let save = self.i;
                let items = match self.one_or_list(|p| p.node(&anchor)) {
                    Ok(v) => v,
                    Err(_) => {
                        self.i = save;
                        vec![self.node(&anchor)?]
                    }
                };
                self.generic_listop(path, key, kind, items)
            }
            _ => {
                self.ws()?;
                let v = if self.kw("None")? {
                    Value::ValueBlock
                } else if let Some(ty) = known_meta_type(key) {
                    let save = self.i;
                    match self.typed_value(ty, &anchor) {
                        Ok(v) => v,
                        Err(_) => {
                            self.i = save;
                            let n = self.node(&anchor)?;
                            infer(n, &anchor)
                        }
                    }
                } else {
                    let n = self.node(&anchor)?;
                    infer(n, &anchor)
                };
                self.set_field(path, key, v)
            }
        }
    }

    fn merge_string_listop(
        &mut self,
        path: &SdfPath,
        field: &str,
        kind: Option<ListKind>,
        items: Vec<String>,
        token: bool,
    ) -> Result<(), String> {
        let spec = self.layer.specs.get_mut(path).ok_or_else(|| format!("usda: no spec at {path}"))?;
        let mut op = match spec.get(field) {
            Some(Value::TokenListOp(op) | Value::StringListOp(op)) => op.clone(),
            _ => ListOp::default(),
        };
        set_listop(&mut op, kind, items);
        spec.set(field, if token { Value::TokenListOp(op) } else { Value::StringListOp(op) });
        Ok(())
    }

    fn generic_listop(&mut self, path: &SdfPath, key: &str, kind: Option<ListKind>, items: Vec<Node>) -> Result<(), String> {
        let anchor = path.prim_path();
        if items.iter().all(|n| matches!(n, Node::Str(_))) {
            let v = items.into_iter().filter_map(|n| if let Node::Str(s) = n { Some(s) } else { None }).collect();
            return self.merge_string_listop(path, key, kind, v, false);
        }
        if items.iter().all(|n| matches!(n, Node::Path(_))) {
            let v = items.iter().filter_map(|n| if let Node::Path(p) = n { resolve_path(p, &anchor) } else { None }).collect();
            return self.merge_path_listop(path, key, kind, v);
        }
        let kinds: Vec<&str> = items.iter().map(node_kind).collect();
        let label = format!("listOp<{}>", kinds.first().copied().unwrap_or("empty"));
        self.set_field(path, key, Value::Unsupported(label))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> SdfPath {
        SdfPath::new(s).unwrap()
    }

    #[test]
    fn half_conversion_round_trips() {
        use super::super::sdf::half_to_f32;
        for &x in &[0.0f32, 1.0, -2.0, 0.5, 65504.0, 6.1035156e-5, 5.9604645e-8, 0.333_251_95] {
            assert_eq!(half_to_f32(f32_to_half(x)), x, "{x}");
        }
        assert_eq!(f32_to_half(1e6), 0x7c00);
        assert!(half_to_f32(f32_to_half(f32::NAN)).is_nan());
    }

    #[test]
    fn relative_paths() {
        let a = p("/foo/otherFoo.rel");
        assert_eq!(resolve_path("../that/path", &a).unwrap().as_str(), "/foo/that/path");
        assert_eq!(resolve_path("child.attr", &a).unwrap().as_str(), "/foo/otherFoo/child.attr");
        assert_eq!(resolve_path(".attr", &a).unwrap().as_str(), "/foo/otherFoo.attr");
        assert!(resolve_path("", &a).is_none());
        assert!(resolve_path("../../../x", &a).is_none());
    }

    #[test]
    fn minimal_layer() {
        let src = "#usda 1.0\n(\n  defaultPrim = \"A\"\n  metersPerUnit = 0.01\n  upAxis = \"Z\"\n)\n\
                   def Xform \"A\" (kind = \"component\")\n{\n  double3 xformOp:translate = (1, 2, 3)\n  \
                   uniform token[] xformOpOrder = [\"xformOp:translate\"]\n  def Mesh \"m\" {\n    \
                   point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]\n    int[] faceVertexCounts = [3]\n    \
                   int[] faceVertexIndices = [0, 1, 2]\n    texCoord2f[] primvars:st = [(0,0),(1,0),(0,1)] (\n      \
                   interpolation = \"vertex\"\n    )\n    rel material:binding = </A/Looks/M>\n  }\n}\n";
        let (l, notes) = read_usda_with_notes(src).unwrap();
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(l.field(&SdfPath::root(), "metersPerUnit"), Some(&Value::Double(0.01)));
        assert_eq!(l.field(&p("/A"), "kind"), Some(&Value::Token("component".into())));
        assert_eq!(l.field(&p("/A.xformOp:translate"), "default"), Some(&Value::Vec3d([1.0, 2.0, 3.0])));
        assert_eq!(
            l.field(&p("/A/m.primvars:st"), "interpolation"),
            Some(&Value::Token("vertex".into()))
        );
        assert_eq!(
            l.field(&p("/A/m.material:binding"), "targetPaths"),
            Some(&Value::PathListOp(ListOp::explicit(vec![p("/A/Looks/M")])))
        );
    }

    #[test]
    fn errors_have_positions() {
        let e = read_usda("#usda 1.0\ndef \"a\" {\n  int x = \n}\n").unwrap_err();
        assert!(e.starts_with("usda 4:1:"), "{e}");
        let e = read_usda("hello").unwrap_err();
        assert!(e.contains("#usda"), "{e}");
        let e = read_usda("#usda 2.0\n").unwrap_err();
        assert!(e.contains("unsupported usda version"), "{e}");
        let e = read_usda("#usda 1.0\ndef \"a\" {}\ndef \"a\" {}\n").unwrap_err();
        assert!(e.contains("duplicate prim spec /a"), "{e}");
    }

    #[test]
    fn strings_numbers_assets() {
        let src = "#usda 1.0\ndef \"a\" {\n string s = 'it\\'s\\x41\\101\\n'\n string t = \"\"\"two\nlines\"\"\"\n \
                   float f = -.5e1\n double d = inf\n double n = -inf\n float q = nan\n \
                   asset a = @@@x@y\\@@@z@@@\n asset b = @c d.png@\n int i = -2147483648\n half h = 1.5\n}\n";
        let l = read_usda(src).unwrap();
        let d = |n: &str| l.field(&p(&format!("/a.{n}")), "default").cloned().unwrap();
        assert_eq!(d("s"), Value::String("it'sAA\n".into()));
        assert_eq!(d("t"), Value::String("two\nlines".into()));
        assert_eq!(d("f"), Value::Float(-5.0));
        assert_eq!(d("d"), Value::Double(f64::INFINITY));
        assert_eq!(d("n"), Value::Double(f64::NEG_INFINITY));
        assert!(matches!(d("q"), Value::Float(x) if x.is_nan()));
        assert_eq!(d("a"), Value::Asset("x@y@@@z".into()));
        assert_eq!(d("b"), Value::Asset("c d.png".into()));
        assert_eq!(d("i"), Value::Int(i32::MIN));
        assert_eq!(d("h"), Value::Half(0x3e00));
    }

    #[test]
    fn skipped_constructs_are_noted() {
        let src = "#usda 1.0\ndef \"a\" (\n references = @x.usda@</B>\n variantSets = \"v\"\n) {\n \
                   variantSet \"v\" = { \"one\" { def \"c\" {} } }\n \
                   float x.timeSamples = { 1: 2, 3: 4 }\n double y.spline = { bezier, 1: 2 }\n \
                   matrix3d m = ( (1,0,0), (0,1,0), (0,0,1) )\n}\n";
        let (l, notes) = read_usda_with_notes(src).unwrap();
        assert!(l.spec(&p("/a/c")).is_none());
        assert_eq!(l.field(&p("/a.x"), "timeSamples"), Some(&Value::Unsupported("timeSamples".into())));
        assert_eq!(l.field(&p("/a.m"), "default"), Some(&Value::Unsupported("matrix3d".into())));
        let all = notes.join("\n");
        for want in ["references not composed", "variantSet 'v' skipped", "time samples skipped", "spline skipped", "'matrix3d'"] {
            assert!(all.contains(want), "missing '{want}' in {all}");
        }
    }

    #[test]
    fn depth_cap() {
        let mut s = String::from("#usda 1.0\n");
        for k in 0..(MAX_DEPTH + 5) {
            s.push_str(&format!("def \"p{k}\" {{\n"));
        }
        for _ in 0..(MAX_DEPTH + 5) {
            s.push_str("}\n");
        }
        let e = read_usda(&s).unwrap_err();
        assert!(e.contains("nesting deeper"), "{e}");
        let mut d = String::from("#usda 1.0\n(\n customLayerData = ");
        for _ in 0..10_000 {
            d.push('[');
        }
        let e = read_usda(&d).unwrap_err();
        assert!(e.contains("nesting deeper"), "{e}");
    }
}
