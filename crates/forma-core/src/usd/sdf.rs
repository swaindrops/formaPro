//! USD layer data model (USD Core Specification v1.1.0, "Document Data Model").
//!
//! A [`Layer`] is a flat map from [`SdfPath`] to [`Spec`]; each spec holds named metadata
//! fields in insertion order. Field names follow the core spec exactly (`specifier`,
//! `typeName`, `primChildren`, `properties`, `default`, `variability`, `connectionPaths`,
//! `targetPaths`, `custom`, `defaultPrim`, `upAxis`, `metersPerUnit`, `documentation`, ...).
//!
//! Every codec (USDA/USDC read and write) converts to and from this model, so it must be able
//! to represent everything Forma writes and everything the readers keep. Values a reader cannot
//! decode are kept as [`Value::Unsupported`] with their type name.
//!
//! Conventions:
//! - Role types (`point3f`, `normal3f`, `color3f`, `texCoord2f`, ...) use the `Value` variant of
//!   their base type; the role lives in the attribute's `typeName` field.
//! - Quaternions are stored as `[i, j, k, real]` (the crate-file memory order and Forma's
//!   `Trs::rotation` order). USDA text writes them as `(real, i, j, k)`.
//! - `Matrix4d` is row-major (`m[row * 4 + col]`), row-vector convention: the translation is
//!   elements 12, 13, 14.
//! - `Half` holds the raw IEEE 754 binary16 bits.

use std::collections::BTreeMap;
use std::fmt;

/// Absolute path of a spec inside a layer: `/` (the layer / pseudo-root spec), a prim path
/// such as `/Root/Mesh`, or a property path such as `/Root/Mesh.points`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SdfPath(String);

impl SdfPath {
    /// The pseudo-root path `/`.
    pub fn root() -> Self {
        Self("/".into())
    }

    /// Wrap a path string. Accepts absolute paths (`/A/B`, `/A/B.prop:name`) only.
    pub fn new(s: impl Into<String>) -> Result<Self, String> {
        let s = s.into();
        if !s.starts_with('/') {
            return Err(format!("SdfPath must be absolute: '{s}'"));
        }
        if s.len() > 1 && s.ends_with('/') {
            return Err(format!("SdfPath has a trailing '/': '{s}'"));
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// True for the pseudo-root `/`.
    pub fn is_root(&self) -> bool {
        self.0 == "/"
    }

    /// True for a property path (`/Prim.prop`).
    pub fn is_property(&self) -> bool {
        self.property_name().is_some()
    }

    /// Property name for a property path (`points` for `/A/Mesh.points`).
    pub fn property_name(&self) -> Option<&str> {
        let last = self.0.rsplit('/').next().unwrap_or("");
        last.find('.').map(|i| &last[i + 1..])
    }

    /// The prim part of this path (`/A/Mesh` for `/A/Mesh.points`, itself for a prim path).
    pub fn prim_path(&self) -> SdfPath {
        match self.property_name() {
            Some(p) => SdfPath(self.0[..self.0.len() - p.len() - 1].to_string()),
            None => self.clone(),
        }
    }

    /// Last element name: prim name, or property name for a property path; empty for `/`.
    pub fn name(&self) -> &str {
        if let Some(p) = self.property_name() {
            return p;
        }
        self.0.rsplit('/').next().unwrap_or("")
    }

    /// Parent path: the owning prim for a property, the parent prim (or `/`) for a prim,
    /// `None` for the pseudo-root.
    pub fn parent(&self) -> Option<SdfPath> {
        if self.is_root() {
            return None;
        }
        if self.is_property() {
            return Some(self.prim_path());
        }
        match self.0.rfind('/') {
            Some(0) => Some(Self::root()),
            Some(i) => Some(SdfPath(self.0[..i].to_string())),
            None => None,
        }
    }

    /// Child prim path `<self>/<name>` (self must be a prim path or `/`).
    pub fn child(&self, name: &str) -> SdfPath {
        if self.is_root() {
            SdfPath(format!("/{name}"))
        } else {
            SdfPath(format!("{}/{name}", self.0))
        }
    }

    /// Property path `<self>.<name>` (self must be a prim path).
    pub fn property(&self, name: &str) -> SdfPath {
        SdfPath(format!("{}.{name}", self.0))
    }
}

impl fmt::Display for SdfPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Spec form (core spec "Forms"). Variant set and variant specs are `Other` (not modeled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecType {
    PseudoRoot,
    Prim,
    Attribute,
    Relationship,
    /// Crate spec type code for forms Forma does not model (variant sets, variants, ...).
    Other(u32),
}

/// Prim specifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Specifier {
    Def,
    Over,
    Class,
}

impl Specifier {
    /// USDA keyword.
    pub fn keyword(self) -> &'static str {
        match self {
            Self::Def => "def",
            Self::Over => "over",
            Self::Class => "class",
        }
    }
}

/// Attribute variability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Variability {
    Varying,
    Uniform,
}

/// List operation (core spec "List Operations"). `explicit = Some(..)` makes the list op
/// explicit; the other lists are ignored by consumers in that case. `added` and `ordered`
/// are the deprecated `add` / `reorder` forms, kept so readers can round-trip them.
#[derive(Debug, Clone, PartialEq)]
pub struct ListOp<T> {
    pub explicit: Option<Vec<T>>,
    pub added: Vec<T>,
    pub prepended: Vec<T>,
    pub appended: Vec<T>,
    pub deleted: Vec<T>,
    pub ordered: Vec<T>,
}

impl<T> Default for ListOp<T> {
    fn default() -> Self {
        Self {
            explicit: None,
            added: Vec::new(),
            prepended: Vec::new(),
            appended: Vec::new(),
            deleted: Vec::new(),
            ordered: Vec::new(),
        }
    }
}

impl<T> ListOp<T> {
    /// Explicit list op holding `items`.
    pub fn explicit(items: Vec<T>) -> Self {
        Self { explicit: Some(items), ..Self::default() }
    }

    /// Prepend list op holding `items`.
    pub fn prepend(items: Vec<T>) -> Self {
        Self { prepended: items, ..Self::default() }
    }

    /// True when no list carries any item and the op is not explicit.
    pub fn is_empty(&self) -> bool {
        self.explicit.is_none()
            && self.added.is_empty()
            && self.prepended.is_empty()
            && self.appended.is_empty()
            && self.deleted.is_empty()
            && self.ordered.is_empty()
    }
}

impl<T: Clone + PartialEq> ListOp<T> {
    /// Items this list op yields when applied to an empty list (explicit items, or
    /// prepended + added + appended minus deleted).
    pub fn applied(&self) -> Vec<T> {
        if let Some(e) = &self.explicit {
            return e.clone();
        }
        let mut out: Vec<T> = Vec::new();
        for x in self.prepended.iter().chain(&self.added).chain(&self.appended) {
            if !out.contains(x) && !self.deleted.contains(x) {
                out.push(x.clone());
            }
        }
        out
    }
}

/// A metadata field value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    UChar(u8),
    Int(i32),
    UInt(u32),
    Int64(i64),
    UInt64(u64),
    /// Raw binary16 bits.
    Half(u16),
    Float(f32),
    Double(f64),
    String(String),
    Token(String),
    Asset(String),
    Vec2f([f32; 2]),
    Vec3f([f32; 3]),
    Vec4f([f32; 4]),
    Vec2d([f64; 2]),
    Vec3d([f64; 3]),
    Vec4d([f64; 4]),
    Vec2i([i32; 2]),
    Vec3i([i32; 3]),
    Vec4i([i32; 4]),
    /// `[i, j, k, real]`.
    Quatf([f32; 4]),
    /// `[i, j, k, real]`.
    Quatd([f64; 4]),
    /// Row-major, row-vector convention.
    Matrix4d([f64; 16]),
    BoolArray(Vec<bool>),
    IntArray(Vec<i32>),
    FloatArray(Vec<f32>),
    DoubleArray(Vec<f64>),
    TokenArray(Vec<String>),
    StringArray(Vec<String>),
    AssetArray(Vec<String>),
    Vec2fArray(Vec<[f32; 2]>),
    Vec3fArray(Vec<[f32; 3]>),
    Vec4fArray(Vec<[f32; 4]>),
    Vec2dArray(Vec<[f64; 2]>),
    Vec3dArray(Vec<[f64; 3]>),
    Matrix4dArray(Vec<[f64; 16]>),
    /// Hierarchy fields: `primChildren`, `properties`.
    TokenVector(Vec<String>),
    PathVector(Vec<SdfPath>),
    TokenListOp(ListOp<String>),
    PathListOp(ListOp<SdfPath>),
    StringListOp(ListOp<String>),
    /// Ordered key/value pairs.
    Dictionary(Vec<(String, Value)>),
    Specifier(Specifier),
    Variability(Variability),
    Permission(u8),
    ValueBlock,
    /// Reader placeholder: the value's type name; the value itself was skipped.
    Unsupported(String),
}

impl Value {
    /// Scalar USD value type name used in typed contexts such as dictionaries
    /// (`int`, `float3`, `token[]`, ...). `None` for structural values (list ops, specifier,
    /// dictionaries, blocks, unsupported).
    pub fn type_name(&self) -> Option<&'static str> {
        Some(match self {
            Self::Bool(_) => "bool",
            Self::UChar(_) => "uchar",
            Self::Int(_) => "int",
            Self::UInt(_) => "uint",
            Self::Int64(_) => "int64",
            Self::UInt64(_) => "uint64",
            Self::Half(_) => "half",
            Self::Float(_) => "float",
            Self::Double(_) => "double",
            Self::String(_) => "string",
            Self::Token(_) => "token",
            Self::Asset(_) => "asset",
            Self::Vec2f(_) => "float2",
            Self::Vec3f(_) => "float3",
            Self::Vec4f(_) => "float4",
            Self::Vec2d(_) => "double2",
            Self::Vec3d(_) => "double3",
            Self::Vec4d(_) => "double4",
            Self::Vec2i(_) => "int2",
            Self::Vec3i(_) => "int3",
            Self::Vec4i(_) => "int4",
            Self::Quatf(_) => "quatf",
            Self::Quatd(_) => "quatd",
            Self::Matrix4d(_) => "matrix4d",
            Self::BoolArray(_) => "bool[]",
            Self::IntArray(_) => "int[]",
            Self::FloatArray(_) => "float[]",
            Self::DoubleArray(_) => "double[]",
            Self::TokenArray(_) | Self::TokenVector(_) => "token[]",
            Self::StringArray(_) => "string[]",
            Self::AssetArray(_) => "asset[]",
            Self::Vec2fArray(_) => "float2[]",
            Self::Vec3fArray(_) => "float3[]",
            Self::Vec4fArray(_) => "float4[]",
            Self::Vec2dArray(_) => "double2[]",
            Self::Vec3dArray(_) => "double3[]",
            Self::Matrix4dArray(_) => "matrix4d[]",
            _ => return None,
        })
    }

    /// Token or string payload.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Token(s) | Self::String(s) | Self::Asset(s) => Some(s),
            _ => None,
        }
    }

    /// Token list (`TokenVector`, `TokenArray`, or the applied items of a token list op).
    pub fn as_tokens(&self) -> Option<Vec<String>> {
        match self {
            Self::TokenVector(v) | Self::TokenArray(v) => Some(v.clone()),
            Self::TokenListOp(op) => Some(op.applied()),
            _ => None,
        }
    }

    /// Paths of a path list op (applied) or path vector.
    pub fn as_paths(&self) -> Option<Vec<SdfPath>> {
        match self {
            Self::PathListOp(op) => Some(op.applied()),
            Self::PathVector(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// Numeric scalar as `f64` (bool, integers, half, float, double).
    pub fn as_f64(&self) -> Option<f64> {
        Some(match *self {
            Self::Bool(b) => f64::from(u8::from(b)),
            Self::UChar(x) => f64::from(x),
            Self::Int(x) => f64::from(x),
            Self::UInt(x) => f64::from(x),
            Self::Int64(x) => x as f64,
            Self::UInt64(x) => x as f64,
            Self::Half(h) => f64::from(half_to_f32(h)),
            Self::Float(x) => f64::from(x),
            Self::Double(x) => x,
            _ => return None,
        })
    }
}

/// Convert IEEE 754 binary16 bits to `f32` (exact).
pub fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: value = man * 2^-24.
            let v = man as f32 * (1.0 / 16_777_216.0);
            return if sign != 0 { -v } else { v };
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// A spec: its form and its fields in insertion order.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub spec_type: SpecType,
    pub fields: Vec<(String, Value)>,
}

impl Spec {
    pub fn new(spec_type: SpecType) -> Self {
        Self { spec_type, fields: Vec::new() }
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.fields.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut Value> {
        self.fields.iter_mut().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    /// Set a field, replacing an existing value in place (keeping its position) or appending.
    pub fn set(&mut self, name: &str, value: Value) {
        match self.get_mut(name) {
            Some(v) => *v = value,
            None => self.fields.push((name.to_string(), value)),
        }
    }

    /// Remove a field, returning its value.
    pub fn remove(&mut self, name: &str) -> Option<Value> {
        let i = self.fields.iter().position(|(k, _)| k == name)?;
        Some(self.fields.remove(i).1)
    }

    /// `typeName` token, if any.
    pub fn type_name(&self) -> Option<&str> {
        self.get("typeName").and_then(Value::as_str)
    }

    /// Names listed in a `TokenVector` hierarchy field (`primChildren`, `properties`).
    pub fn children(&self, field: &str) -> Vec<String> {
        self.get(field).and_then(Value::as_tokens).unwrap_or_default()
    }
}

/// A USD layer: every spec keyed by its path, including the pseudo-root at `/`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub specs: BTreeMap<SdfPath, Spec>,
}

impl Default for Layer {
    fn default() -> Self {
        Self::new()
    }
}

impl Layer {
    /// Empty layer holding only the pseudo-root spec.
    pub fn new() -> Self {
        let mut specs = BTreeMap::new();
        specs.insert(SdfPath::root(), Spec::new(SpecType::PseudoRoot));
        Self { specs }
    }

    pub fn spec(&self, path: &SdfPath) -> Option<&Spec> {
        self.specs.get(path)
    }

    pub fn spec_mut(&mut self, path: &SdfPath) -> Option<&mut Spec> {
        self.specs.get_mut(path)
    }

    /// The pseudo-root (layer) spec.
    pub fn pseudo_root(&self) -> Option<&Spec> {
        self.specs.get(&SdfPath::root())
    }

    /// Field value on the spec at `path`.
    pub fn field(&self, path: &SdfPath, name: &str) -> Option<&Value> {
        self.specs.get(path).and_then(|s| s.get(name))
    }

    /// Set a layer metadata field on the pseudo-root.
    pub fn set_layer_field(&mut self, name: &str, value: Value) {
        self.specs
            .entry(SdfPath::root())
            .or_insert_with(|| Spec::new(SpecType::PseudoRoot))
            .set(name, value);
    }

    /// Append `name` to the `TokenVector` hierarchy field `field` of the spec at `path`.
    fn push_child_name(&mut self, path: &SdfPath, field: &str, name: &str) -> Result<(), String> {
        let spec = self
            .specs
            .get_mut(path)
            .ok_or_else(|| format!("no spec at {path}"))?;
        match spec.get_mut(field) {
            Some(Value::TokenVector(v)) => {
                if v.iter().any(|n| n == name) {
                    return Err(format!("duplicate child '{name}' under {path}"));
                }
                v.push(name.to_string());
            }
            Some(_) => return Err(format!("{path}.{field} is not a token vector")),
            None => spec.fields.push((field.to_string(), Value::TokenVector(vec![name.to_string()]))),
        }
        Ok(())
    }

    /// Define a prim `name` under `parent` (`/` for a root prim) and register it in the
    /// parent's `primChildren`. `type_name` may be empty (typeless prim).
    pub fn add_prim(
        &mut self,
        parent: &SdfPath,
        name: &str,
        specifier: Specifier,
        type_name: &str,
    ) -> Result<SdfPath, String> {
        if parent.is_property() {
            return Err(format!("cannot add a prim under property {parent}"));
        }
        let path = parent.child(name);
        if self.specs.contains_key(&path) {
            return Err(format!("duplicate spec {path}"));
        }
        self.push_child_name(parent, "primChildren", name)?;
        let mut spec = Spec::new(SpecType::Prim);
        spec.set("specifier", Value::Specifier(specifier));
        if !type_name.is_empty() {
            spec.set("typeName", Value::Token(type_name.to_string()));
        }
        self.specs.insert(path.clone(), spec);
        Ok(path)
    }

    /// Define attribute `name` on `prim` with `typeName = type_name`, `variability`,
    /// `custom = false`, and an optional `default` value.
    pub fn add_attribute(
        &mut self,
        prim: &SdfPath,
        name: &str,
        type_name: &str,
        variability: Variability,
        default: Option<Value>,
    ) -> Result<SdfPath, String> {
        let path = self.add_property(prim, name, SpecType::Attribute)?;
        let spec = self.specs.get_mut(&path).ok_or("attribute spec vanished")?;
        spec.set("typeName", Value::Token(type_name.to_string()));
        spec.set("variability", Value::Variability(variability));
        if let Some(v) = default {
            spec.set("default", v);
        }
        Ok(path)
    }

    /// Define relationship `name` on `prim` with explicit `targetPaths`.
    pub fn add_relationship(&mut self, prim: &SdfPath, name: &str, targets: Vec<SdfPath>) -> Result<SdfPath, String> {
        let path = self.add_property(prim, name, SpecType::Relationship)?;
        let spec = self.specs.get_mut(&path).ok_or("relationship spec vanished")?;
        spec.set("targetPaths", Value::PathListOp(ListOp::explicit(targets)));
        Ok(path)
    }

    fn add_property(&mut self, prim: &SdfPath, name: &str, spec_type: SpecType) -> Result<SdfPath, String> {
        if prim.is_root() || prim.is_property() {
            return Err(format!("properties need a prim owner, got {prim}"));
        }
        let path = prim.property(name);
        if self.specs.contains_key(&path) {
            return Err(format!("duplicate spec {path}"));
        }
        self.push_child_name(prim, "properties", name)?;
        let mut spec = Spec::new(spec_type);
        spec.set("custom", Value::Bool(false));
        self.specs.insert(path.clone(), spec);
        Ok(path)
    }

    /// Set a field on an existing spec.
    pub fn set_field(&mut self, path: &SdfPath, name: &str, value: Value) -> Result<(), String> {
        self.specs
            .get_mut(path)
            .ok_or_else(|| format!("no spec at {path}"))?
            .set(name, value);
        Ok(())
    }

    /// Set the explicit `connectionPaths` of an attribute.
    pub fn connect(&mut self, attr: &SdfPath, sources: Vec<SdfPath>) -> Result<(), String> {
        self.set_field(attr, "connectionPaths", Value::PathListOp(ListOp::explicit(sources)))
    }

    /// Child prim paths of `path` in `primChildren` order.
    pub fn prim_children(&self, path: &SdfPath) -> Vec<SdfPath> {
        self.specs
            .get(path)
            .map(|s| s.children("primChildren").iter().map(|n| path.child(n)).collect())
            .unwrap_or_default()
    }

    /// Property paths of prim `path` in `properties` order.
    pub fn properties(&self, path: &SdfPath) -> Vec<SdfPath> {
        self.specs
            .get(path)
            .map(|s| s.children("properties").iter().map(|n| path.property(n)).collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths() {
        let p = SdfPath::new("/A/Mesh.primvars:st").unwrap();
        assert!(p.is_property());
        assert_eq!(p.name(), "primvars:st");
        assert_eq!(p.prim_path().as_str(), "/A/Mesh");
        assert_eq!(p.parent().unwrap().as_str(), "/A/Mesh");
        assert_eq!(SdfPath::new("/A").unwrap().parent().unwrap(), SdfPath::root());
        assert_eq!(SdfPath::root().child("X").as_str(), "/X");
        assert!(SdfPath::new("rel").is_err());
    }

    #[test]
    fn build_layer() {
        let mut l = Layer::new();
        let root = l.add_prim(&SdfPath::root(), "Root", Specifier::Def, "Xform").unwrap();
        let a = l
            .add_attribute(&root, "points", "point3f[]", Variability::Varying, Some(Value::Vec3fArray(vec![[0.0; 3]])))
            .unwrap();
        assert_eq!(l.properties(&root), vec![a]);
        assert!(l.add_prim(&SdfPath::root(), "Root", Specifier::Def, "").is_err());
        assert_eq!(l.prim_children(&SdfPath::root()), vec![root]);
    }

    #[test]
    fn half_bits() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0001), 5.960_464_5e-8);
        assert!(half_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn listop_apply() {
        let op = ListOp { prepended: vec![1, 2], appended: vec![3], deleted: vec![2], ..ListOp::default() };
        assert_eq!(op.applied(), vec![1, 3]);
    }
}
