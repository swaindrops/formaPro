//! USD [`Layer`] -> Forma parts (see `docs/usd-design.md`, "USD -> Forma mapping").
//!
//! - Walks `def` prims from the pseudo-root; `over` / `class` prims, inactive prims and the
//!   subtrees of unsupported prim types are skipped and reported.
//! - Local transforms come from `xformOpOrder` (`translate`, `scale`, `rotateX/Y/Z`, the six
//!   `rotateABC` orders, `orient`, `transform`, `!invert!` ops, `!resetXformStack!`). Each
//!   Mesh is baked into world space.
//! - Axes: `upAxis = "Y"` (also the USD fallback) converts `(x, y, z) -> (x, -z, y)`, the
//!   inverse of the exporter; `"Z"` keeps coordinates.
//! - Units: coordinates are scaled by `metersPerUnit / ReadOptions::meters_per_unit`, so the
//!   parts come out in the importing scene's unit. An unauthored `metersPerUnit` uses the USD
//!   fallback `0.01` (centimetres) and is reported.
//! - Meshes keep polygon arity; `orientation = "leftHanded"` and mirroring transforms flip
//!   winding. UV set 0 comes from `primvars:st` / `st0` / `UVMap` or else the first
//!   `texCoord2*[]` primvar, set 1 from `primvars:st1`; all interpolations and `:indices` are
//!   supported and `v` is flipped back (`v = 1 - t`). Authored normals only drive a smoothing
//!   heuristic (flat normals -> `smooth_angle_deg = None`, otherwise an angle estimated from
//!   the deviation between authored and face normals).
//! - Materials: `material:binding` (then `:preview`, `:full`) on the mesh, its GeomSubsets
//!   (`familyName = "materialBind"`) or the nearest ancestor; UsdPreviewSurface inputs as
//!   values or through UsdUVTexture / UsdTransform2d / UsdPrimvarReader_float2 (the inverse
//!   of `write_map`). Images are PNG/JPEG only.
//! - Each Mesh becomes one [`UsdImportPart`] named after its prim (the parent's name when the
//!   prim is called `mesh`, Forma's own layout), sanitized and de-duplicated.

use super::sdf::{Layer, SdfPath, Spec, Specifier, Value};
use super::write_map::sanitize_name;
use crate::export::linear_to_srgb;
use crate::math::Vec3;
use crate::mesh::{ImageRef, Material, PolyMesh, TexTransform, TextureRef, Wrap};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Most faces accepted across all meshes of one file.
pub const MAX_USD_IMPORT_FACES: usize = 1_000_000;
/// Deepest prim nesting walked.
const MAX_PRIM_DEPTH: usize = 256;
/// Connection hops followed when resolving a shader input.
const MAX_HOPS: usize = 16;

/// Import options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadOptions {
    /// Unit of the produced coordinates, in metres per unit (1.0 = metres).
    pub meters_per_unit: f64,
    /// `Some(true)`: treat the file as Y-up, `Some(false)`: as Z-up; `None`: use `upAxis`.
    pub yup_override: Option<bool>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self { meters_per_unit: 1.0, yup_override: None }
    }
}

/// One imported Mesh prim, baked into world space.
#[derive(Debug, Clone)]
pub struct UsdImportPart {
    /// Sanitized, unique part name.
    pub name: String,
    /// The Mesh prim's path in the layer.
    pub prim_path: String,
    pub mesh: PolyMesh,
}

/// Everything that was skipped or approximated during import.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsdImportReport {
    pub skipped: Vec<String>,
}

impl UsdImportReport {
    pub fn is_empty(&self) -> bool {
        self.skipped.is_empty()
    }

    fn push(&mut self, s: String) {
        if !self.skipped.contains(&s) {
            self.skipped.push(s);
        }
    }
}

/// Reads an external asset (texture) by its asset path as written in the layer.
pub type AssetReader<'a> = dyn FnMut(&str) -> Result<Vec<u8>, String> + 'a;

type M4 = [[f64; 4]; 4];

const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// Column-vector matrix product `a * b`.
pub(crate) fn mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn apply(m: &M4, p: [f64; 3]) -> [f64; 3] {
    let mut o = [0.0; 3];
    for (i, x) in o.iter_mut().enumerate() {
        *x = m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3];
    }
    o
}

fn det3(m: &M4) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// General 4x4 inverse (cofactor expansion); `None` when singular.
pub(crate) fn invert(m: &M4) -> Option<M4> {
    let a: Vec<f64> = m.iter().flatten().copied().collect();
    let mut inv = [0.0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let mut r = [[0.0; 4]; 4];
    for (k, x) in inv.iter().enumerate() {
        r[k / 4][k % 4] = x / det;
    }
    Some(r)
}

fn translate(v: [f64; 3]) -> M4 {
    let mut m = IDENTITY;
    m[0][3] = v[0];
    m[1][3] = v[1];
    m[2][3] = v[2];
    m
}

fn scale(v: [f64; 3]) -> M4 {
    let mut m = IDENTITY;
    m[0][0] = v[0];
    m[1][1] = v[1];
    m[2][2] = v[2];
    m
}

/// Right-handed rotation by `deg` degrees about axis 0 / 1 / 2.
fn rot_axis(axis: usize, deg: f64) -> M4 {
    let (s, c) = deg.to_radians().sin_cos();
    let mut m = IDENTITY;
    let (a, b) = match axis {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };
    m[a][a] = c;
    m[a][b] = -s;
    m[b][a] = s;
    m[b][b] = c;
    m
}

/// Unit quaternion `[i, j, k, w]` -> rotation matrix.
fn quat(q: [f64; 4]) -> Option<M4> {
    let n = (q.iter().map(|x| x * x).sum::<f64>()).sqrt();
    if !n.is_finite() || n < 1e-12 {
        return None;
    }
    let [x, y, z, w] = q.map(|c| c / n);
    let mut m = IDENTITY;
    m[0][0] = 1.0 - 2.0 * (y * y + z * z);
    m[0][1] = 2.0 * (x * y - z * w);
    m[0][2] = 2.0 * (x * z + y * w);
    m[1][0] = 2.0 * (x * y + z * w);
    m[1][1] = 1.0 - 2.0 * (x * x + z * z);
    m[1][2] = 2.0 * (y * z - x * w);
    m[2][0] = 2.0 * (x * z - y * w);
    m[2][1] = 2.0 * (y * z + x * w);
    m[2][2] = 1.0 - 2.0 * (x * x + y * y);
    Some(m)
}

fn vec3_of(v: &Value) -> Option<[f64; 3]> {
    match v {
        Value::Vec3f(a) => Some(a.map(f64::from)),
        Value::Vec3d(a) => Some(*a),
        Value::Vec3i(a) => Some(a.map(f64::from)),
        _ => v.as_f64().map(|s| [s, s, s]),
    }
}

/// Matrix of one xformOp (`op` is the type part of `xformOp:<type>[:suffix]`).
/// USD matrices are row-vector, so `transform` values are transposed.
pub(crate) fn op_matrix(op: &str, v: &Value) -> Option<M4> {
    match op {
        "translate" => Some(translate(vec3_of(v)?)),
        "scale" => Some(scale(vec3_of(v)?)),
        "rotateX" => Some(rot_axis(0, v.as_f64()?)),
        "rotateY" => Some(rot_axis(1, v.as_f64()?)),
        "rotateZ" => Some(rot_axis(2, v.as_f64()?)),
        "orient" => match v {
            Value::Quatf(q) => quat(q.map(f64::from)),
            Value::Quatd(q) => quat(*q),
            _ => None,
        },
        "transform" => match v {
            Value::Matrix4d(m) => {
                let mut r = [[0.0; 4]; 4];
                for (i, row) in r.iter_mut().enumerate() {
                    for (j, x) in row.iter_mut().enumerate() {
                        *x = m[j * 4 + i];
                    }
                }
                Some(r)
            }
            _ => None,
        },
        _ => {
            // rotateXYZ, rotateZYX, ...: rotate about the first axis first.
            let order = op.strip_prefix("rotate").filter(|o| o.len() == 3)?;
            let angles = vec3_of(v)?;
            let mut m = IDENTITY;
            for c in order.chars() {
                let axis = match c {
                    'X' => 0,
                    'Y' => 1,
                    'Z' => 2,
                    _ => return None,
                };
                m = mul(&rot_axis(axis, angles[axis]), &m);
            }
            let set: BTreeSet<char> = order.chars().collect();
            if set.len() != 3 {
                return None;
            }
            Some(m)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interp {
    Constant,
    Uniform,
    Vertex,
    FaceVarying,
}

struct Uv {
    values: Vec<[f32; 2]>,
    indices: Option<Vec<i32>>,
    interp: Interp,
}

impl Uv {
    fn get(&self, face: usize, corner: usize, vert: usize) -> Option<[f32; 2]> {
        let elem = match self.interp {
            Interp::Constant => 0,
            Interp::Uniform => face,
            Interp::Vertex => vert,
            Interp::FaceVarying => corner,
        };
        let k = match &self.indices {
            Some(ix) => usize::try_from(*ix.get(elem)?).ok()?,
            None => elem,
        };
        let [u, t] = *self.values.get(k)?;
        Some([u, 1.0 - t])
    }
}

/// A shader input after following connections.
#[derive(Debug, Clone)]
enum Input {
    Value(Value),
    /// UsdUVTexture node path and output channel (`rgb`, `r`, `g`, `b`, `a`).
    Tex(SdfPath, String),
    Other(String),
}

#[derive(Clone)]
struct TexNode {
    tex: TextureRef,
    scale: [f32; 4],
    scale_authored: bool,
    bias_authored: bool,
}

struct Ctx<'l, 'r> {
    layer: &'l Layer,
    report: UsdImportReport,
    skipped_types: BTreeMap<String, Vec<String>>,
    read_asset: &'r mut (dyn FnMut(&str) -> Result<Vec<u8>, String> + 'r),
    images: HashMap<String, Option<ImageRef>>,
    tex_nodes: HashMap<SdfPath, Option<TexNode>>,
    materials: HashMap<SdfPath, Material>,
    conv: M4,
    faces: usize,
    parts: Vec<UsdImportPart>,
    names: BTreeSet<String>,
}

fn attr<'a>(layer: &'a Layer, prim: &SdfPath, name: &str) -> Option<&'a Spec> {
    layer.spec(&prim.property(name))
}

fn default_of<'a>(layer: &'a Layer, prim: &SdfPath, name: &str) -> Option<&'a Value> {
    attr(layer, prim, name).and_then(|s| s.get("default")).filter(|v| !matches!(v, Value::ValueBlock))
}

fn token_of(layer: &Layer, prim: &SdfPath, name: &str) -> Option<String> {
    default_of(layer, prim, name).and_then(Value::as_str).map(str::to_string)
}

fn first_target(spec: &Spec, field: &str) -> Option<SdfPath> {
    spec.get(field).and_then(Value::as_paths).and_then(|v| v.into_iter().next())
}

const SKIP_TYPES: &[&str] = &[
    "Camera", "Skeleton", "SkelAnimation", "BlendShape", "BasisCurves", "NurbsCurves", "HermiteCurves", "Points",
    "NurbsPatch", "TetMesh", "Cube", "Sphere", "Cylinder", "Cylinder_1", "Cone", "Capsule", "Capsule_1", "Plane",
    "PointInstancer", "Volume", "OpenVDBAsset", "Field3DAsset", "RenderSettings", "RenderProduct", "RenderVar",
    "RenderPass", "PhysicsScene", "GeomSubset",
];

impl Ctx<'_, '_> {
    fn note(&mut self, s: String) {
        self.report.push(s);
    }

    fn skip_type(&mut self, ty: &str, path: &SdfPath) {
        self.skipped_types.entry(ty.to_string()).or_default().push(path.to_string());
    }

    fn walk(&mut self, path: &SdfPath, parent: &M4, depth: usize) -> Result<(), String> {
        if depth > MAX_PRIM_DEPTH {
            self.note(format!("{path}: prim nesting deeper than {MAX_PRIM_DEPTH}; subtree skipped"));
            return Ok(());
        }
        let Some(spec) = self.layer.spec(path) else { return Ok(()) };
        match spec.get("specifier") {
            Some(Value::Specifier(Specifier::Def)) | None => {}
            Some(Value::Specifier(Specifier::Over)) => {
                self.note(format!("{path}: 'over' prim skipped (no composition)"));
                return Ok(());
            }
            Some(Value::Specifier(Specifier::Class)) => {
                self.note(format!("{path}: 'class' prim skipped"));
                return Ok(());
            }
            Some(_) => {}
        }
        if matches!(spec.get("active"), Some(Value::Bool(false))) {
            self.note(format!("{path}: inactive prim skipped"));
            return Ok(());
        }
        for (field, what) in [
            ("references", "references"),
            ("payload", "payloads"),
            ("inheritPaths", "inherits"),
            ("specializes", "specializes"),
            ("variantSetNames", "variant sets"),
        ] {
            let present = match spec.get(field) {
                Some(Value::PathListOp(op)) => !op.applied().is_empty(),
                Some(Value::StringListOp(op) | Value::TokenListOp(op)) => !op.applied().is_empty(),
                Some(Value::Unsupported(_)) => true,
                _ => false,
            };
            if present {
                self.note(format!("{path}: {what} not composed"));
            }
        }
        if matches!(spec.get("instanceable"), Some(Value::Bool(true))) {
            self.note(format!("{path}: instanceable flag ignored (prim imported in place)"));
        }
        let ty = spec.type_name().unwrap_or("").to_string();
        let (local, reset) = self.local_xform(path);
        let world = if reset { local } else { mul(parent, &local) };
        match ty.as_str() {
            "Mesh" => self.mesh(path, &world)?,
            "Material" | "Shader" | "NodeGraph" => return Ok(()),
            t if SKIP_TYPES.contains(&t) || t.ends_with("Light") || t.ends_with("LightFilter") => {
                if t != "GeomSubset" {
                    self.skip_type(t, path);
                }
                return Ok(());
            }
            "Xform" | "Scope" | "" | "SkelRoot" => {
                if ty == "SkelRoot" {
                    self.note(format!("{path}: skinning ignored (rest pose imported)"));
                }
            }
            other => self.skip_type(&format!("{other} (children traversed)"), path),
        }
        for child in self.layer.prim_children(path) {
            self.walk(&child, &world, depth + 1)?;
        }
        Ok(())
    }

    /// Local transform of a prim and whether it resets the parent stack.
    fn local_xform(&mut self, path: &SdfPath) -> (M4, bool) {
        let Some(order) = default_of(self.layer, path, "xformOpOrder").and_then(Value::as_tokens) else {
            return (IDENTITY, false);
        };
        let mut m = IDENTITY;
        let mut reset = false;
        for tok in order {
            if tok == "!resetXformStack!" {
                m = IDENTITY;
                reset = true;
                continue;
            }
            let (inv, name) = match tok.strip_prefix("!invert!") {
                Some(n) => (true, n),
                None => (false, tok.as_str()),
            };
            let Some(op) = name.strip_prefix("xformOp:").map(|r| r.split(':').next().unwrap_or("")) else {
                self.note(format!("{path}: '{tok}' in xformOpOrder is not an xformOp; ignored"));
                continue;
            };
            let Some(v) = default_of(self.layer, path, name).cloned() else {
                let animated = attr(self.layer, path, name).is_some_and(|s| s.get("timeSamples").is_some());
                let why = if animated { "is only time-sampled" } else { "has no value" };
                self.note(format!("{path}: {name} {why}; treated as identity"));
                continue;
            };
            let Some(mut om) = op_matrix(op, &v) else {
                self.note(format!("{path}: unsupported xformOp '{name}' ignored"));
                continue;
            };
            if inv {
                match invert(&om) {
                    Some(i) => om = i,
                    None => {
                        self.note(format!("{path}: singular !invert!{name} ignored"));
                        continue;
                    }
                }
            }
            m = mul(&m, &om);
        }
        (m, reset)
    }

    fn uv_primvar(&mut self, path: &SdfPath, name: &str, counts: (usize, usize, usize)) -> Option<Uv> {
        let spec = attr(self.layer, path, name)?;
        let values: Vec<[f32; 2]> = match spec.get("default")? {
            Value::Vec2fArray(v) => v.clone(),
            Value::Vec2dArray(v) => v.iter().map(|p| [p[0] as f32, p[1] as f32]).collect(),
            _ => {
                self.note(format!("{path}: {name} has no float2 array value; ignored"));
                return None;
            }
        };
        let interp = match spec.get("interpolation").and_then(Value::as_str).unwrap_or("constant") {
            "faceVarying" => Interp::FaceVarying,
            "vertex" | "varying" => Interp::Vertex,
            "uniform" => Interp::Uniform,
            "constant" => Interp::Constant,
            other => {
                self.note(format!("{path}: {name} interpolation '{other}' unsupported; ignored"));
                return None;
            }
        };
        if spec.get("elementSize").and_then(Value::as_f64).is_some_and(|e| e != 1.0) {
            self.note(format!("{path}: {name} elementSize != 1 unsupported; ignored"));
            return None;
        }
        let (n_points, n_faces, n_corners) = counts;
        let expected = match interp {
            Interp::Constant => 1,
            Interp::Uniform => n_faces,
            Interp::Vertex => n_points,
            Interp::FaceVarying => n_corners,
        };
        let indices = match default_of(self.layer, path, &format!("{name}:indices")) {
            Some(Value::IntArray(ix)) => Some(ix.clone()),
            _ => None,
        };
        let ok = match &indices {
            Some(ix) => ix.len() >= expected && ix.iter().all(|&i| i >= 0 && (i as usize) < values.len()),
            None => values.len() >= expected,
        };
        if !ok {
            self.note(format!("{path}: {name} has too few or out-of-range values for {interp:?} interpolation; ignored"));
            return None;
        }
        Some(Uv { values, indices, interp })
    }

    /// Material bound to `prim` directly (`material:binding`, then `:preview`, `:full`).
    fn direct_binding(&self, prim: &SdfPath) -> Option<SdfPath> {
        ["material:binding", "material:binding:preview", "material:binding:full"]
            .iter()
            .find_map(|rel| attr(self.layer, prim, rel).and_then(|s| first_target(s, "targetPaths")))
    }

    fn inherited_binding(&self, prim: &SdfPath) -> Option<SdfPath> {
        let mut p = Some(prim.clone());
        while let Some(cur) = p {
            if cur.is_root() {
                break;
            }
            if let Some(b) = self.direct_binding(&cur) {
                return Some(b);
            }
            p = cur.parent();
        }
        None
    }

    fn mesh(&mut self, path: &SdfPath, world: &M4) -> Result<(), String> {
        let layer = self.layer;
        let points: Vec<[f64; 3]> = match default_of(layer, path, "points") {
            Some(Value::Vec3fArray(v)) => v.iter().map(|p| p.map(f64::from)).collect(),
            Some(Value::Vec3dArray(v)) => v.clone(),
            _ => {
                let animated = attr(layer, path, "points").is_some_and(|s| s.get("timeSamples").is_some());
                let why = if animated { "points are only time-sampled" } else { "no points" };
                self.note(format!("{path}: Mesh skipped ({why})"));
                return Ok(());
            }
        };
        let (Some(Value::IntArray(counts)), Some(Value::IntArray(indices))) =
            (default_of(layer, path, "faceVertexCounts"), default_of(layer, path, "faceVertexIndices"))
        else {
            self.note(format!("{path}: Mesh skipped (missing faceVertexCounts / faceVertexIndices)"));
            return Ok(());
        };
        let total: i64 = counts.iter().map(|&c| i64::from(c.max(0))).sum();
        if counts.iter().any(|&c| c < 0) || total != indices.len() as i64 {
            self.note(format!("{path}: Mesh skipped (faceVertexCounts do not sum to faceVertexIndices length)"));
            return Ok(());
        }
        if indices.iter().any(|&i| i < 0 || i as usize >= points.len()) {
            self.note(format!("{path}: Mesh skipped (faceVertexIndices out of range)"));
            return Ok(());
        }
        if points.iter().any(|p| p.iter().any(|c| !c.is_finite())) {
            self.note(format!("{path}: Mesh skipped (non-finite points)"));
            return Ok(());
        }
        if let Some(s) = token_of(layer, path, "subdivisionScheme").filter(|s| s != "none") {
            self.note(format!("{path}: subdivisionScheme '{s}' imported as its control cage"));
        }
        if default_of(layer, path, "holeIndices").is_some_and(|v| matches!(v, Value::IntArray(a) if !a.is_empty())) {
            self.note(format!("{path}: holeIndices ignored"));
        }
        let left = token_of(layer, path, "orientation").as_deref() == Some("leftHanded");
        let full = mul(&self.conv, world);
        let flip = (det3(&full) < 0.0) ^ left;

        let n_faces = counts.len();
        let dims = (points.len(), n_faces, indices.len());
        let pv = |n: &str| format!("primvars:{n}");
        let mut set0 = None;
        for n in ["st", "st0", "UVMap"] {
            if attr(layer, path, &pv(n)).is_some() {
                set0 = self.uv_primvar(path, &pv(n), dims);
                if set0.is_some() {
                    break;
                }
            }
        }
        if set0.is_none() {
            let fallback = layer.properties(path).into_iter().find(|p| {
                let n = p.name();
                n.starts_with("primvars:")
                    && !n.ends_with(":indices")
                    && !matches!(n, "primvars:st" | "primvars:st0" | "primvars:UVMap" | "primvars:st1")
                    && layer.spec(p).and_then(Spec::type_name).is_some_and(|t| t.starts_with("texCoord2") && t.ends_with("[]"))
            });
            if let Some(p) = fallback {
                let n = p.name().to_string();
                set0 = self.uv_primvar(path, &n, dims);
            }
        }
        let set1 = if attr(layer, path, "primvars:st1").is_some() { self.uv_primvar(path, "primvars:st1", dims) } else { None };

        // Materials per face (None = unbound).
        let mesh_mat = self.inherited_binding(path);
        let mut face_mat: Vec<Option<SdfPath>> = vec![mesh_mat; n_faces];
        for child in layer.prim_children(path) {
            let Some(cs) = layer.spec(&child) else { continue };
            if cs.type_name() != Some("GeomSubset") {
                continue;
            }
            let family = token_of(layer, &child, "familyName");
            if family.as_deref().is_some_and(|f| f != "materialBind") {
                continue;
            }
            let Some(b) = self.direct_binding(&child) else { continue };
            if token_of(layer, &child, "elementType").as_deref().is_some_and(|e| e != "face") {
                self.note(format!("{child}: GeomSubset elementType is not 'face'; ignored"));
                continue;
            }
            let Some(Value::IntArray(ix)) = default_of(layer, &child, "indices") else { continue };
            let mut bad = 0;
            for &i in ix {
                match usize::try_from(i).ok().and_then(|i| face_mat.get_mut(i)) {
                    Some(slot) => *slot = Some(b.clone()),
                    None => bad += 1,
                }
            }
            if bad > 0 {
                self.note(format!("{child}: {bad} out-of-range face index(es) ignored"));
            }
        }
        let double_sided = matches!(default_of(layer, path, "doubleSided"), Some(Value::Bool(true)));
        let mut slots: Vec<Option<SdfPath>> = Vec::new();
        for m in &face_mat {
            if !slots.contains(m) {
                slots.push(m.clone());
            }
        }
        let mut out = PolyMesh::new();
        let any_bound = slots.iter().any(Option::is_some);
        if any_bound {
            for s in &slots {
                let mut m = match s {
                    Some(p) => self.material(p),
                    None => Material::default(),
                };
                if double_sided {
                    m.double_sided = true;
                }
                out.materials.push(m);
            }
        }

        // Geometry.
        for p in &points {
            let q = apply(&full, *p);
            out.add_vert(Vec3::new(q[0] + 0.0, q[1] + 0.0, q[2] + 0.0));
        }
        let mut corner0 = 0usize;
        let mut degenerate = 0usize;
        for (fi, &c) in counts.iter().enumerate() {
            let n = c as usize;
            let mut ring: Vec<(usize, usize)> = (0..n).map(|k| (indices[corner0 + k] as usize, corner0 + k)).collect();
            ring.dedup_by(|a, b| a.0 == b.0);
            while ring.len() > 1 && ring.first().map(|x| x.0) == ring.last().map(|x| x.0) {
                ring.pop();
            }
            let distinct: BTreeSet<usize> = ring.iter().map(|x| x.0).collect();
            if distinct.len() < 3 {
                degenerate += 1;
                corner0 += n;
                continue;
            }
            if flip {
                ring.reverse();
            }
            self.faces += 1;
            if self.faces > MAX_USD_IMPORT_FACES {
                return Err(format!("USD import exceeds {MAX_USD_IMPORT_FACES} faces"));
            }
            let verts: SmallVec<[usize; 4]> = ring.iter().map(|x| x.0).collect();
            let ofi = out.add_face(verts, 0, Some("imported"));
            let face = &mut out.faces[ofi];
            if any_bound {
                face.mat_id = slots.iter().position(|s| *s == face_mat[fi]).unwrap_or(0) as u16;
            }
            for (set, uv) in [(0, &set0), (1, &set1)] {
                if let Some(uv) = uv {
                    let vals: Option<Vec<[f32; 2]>> = ring.iter().map(|&(v, cc)| uv.get(fi, cc, v)).collect();
                    if let Some(vals) = vals {
                        if set == 0 {
                            face.uvs = vals;
                        } else {
                            face.uvs1 = vals;
                        }
                    }
                }
            }
            corner0 += n;
        }
        if degenerate > 0 {
            self.note(format!("{path}: {degenerate} degenerate face(s) skipped"));
        }
        if out.faces.is_empty() {
            self.note(format!("{path}: Mesh has no usable faces; skipped"));
            return Ok(());
        }
        self.smoothing(path, &points, counts, indices, &mut out);
        let label = {
            let own = path.name();
            let base = if own == "mesh" { path.parent().map(|p| p.name().to_string()).filter(|n| !n.is_empty()) } else { None };
            sanitize_name(&base.unwrap_or_else(|| own.to_string()))
        };
        let mut name = label.clone();
        let mut k = 2;
        while self.names.contains(&name) {
            name = format!("{label}_{k}");
            k += 1;
        }
        self.names.insert(name.clone());
        self.parts.push(UsdImportPart { name, prim_path: path.to_string(), mesh: out });
        Ok(())
    }

    /// Smoothing heuristic from authored normals (file space).
    fn smoothing(&mut self, path: &SdfPath, points: &[[f64; 3]], counts: &[i32], indices: &[i32], out: &mut PolyMesh) {
        let layer = self.layer;
        let (spec, default_interp, indexed) = match attr(layer, path, "primvars:normals") {
            Some(s) => (s, "constant", true),
            None => match attr(layer, path, "normals") {
                Some(s) => (s, "vertex", false),
                None => return,
            },
        };
        let Some(Value::Vec3fArray(normals)) = spec.get("default") else { return };
        let interp = spec.get("interpolation").and_then(Value::as_str).unwrap_or(default_interp);
        if matches!(interp, "constant" | "uniform") {
            out.smooth_angle_deg = None;
            return;
        }
        let nidx = match default_of(layer, path, "primvars:normals:indices") {
            Some(Value::IntArray(ix)) if indexed => Some(ix.clone()),
            _ => None,
        };
        let mut max_dev: f64 = 0.0;
        let mut c0 = 0usize;
        for &c in counts {
            let n = c.max(0) as usize;
            let ring = &indices[c0..c0 + n];
            // Newell normal.
            let mut fnrm = [0.0f64; 3];
            for k in 0..n {
                let a = points[ring[k] as usize];
                let b = points[ring[(k + 1) % n] as usize];
                fnrm[0] += (a[1] - b[1]) * (a[2] + b[2]);
                fnrm[1] += (a[2] - b[2]) * (a[0] + b[0]);
                fnrm[2] += (a[0] - b[0]) * (a[1] + b[1]);
            }
            let fl = (fnrm[0] * fnrm[0] + fnrm[1] * fnrm[1] + fnrm[2] * fnrm[2]).sqrt();
            if fl > 1e-12 {
                for (k, &rv) in ring.iter().enumerate() {
                    let elem = if interp == "faceVarying" { c0 + k } else { rv as usize };
                    let e = match &nidx {
                        Some(ix) => ix.get(elem).and_then(|&i| usize::try_from(i).ok()),
                        None => Some(elem),
                    };
                    let Some(nv) = e.and_then(|e| normals.get(e)) else { continue };
                    let nl = (nv.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>()).sqrt();
                    if nl < 1e-12 {
                        continue;
                    }
                    let dot = (0..3).map(|j| f64::from(nv[j]) * fnrm[j]).sum::<f64>() / (nl * fl);
                    max_dev = max_dev.max(dot.abs().clamp(0.0, 1.0).acos());
                }
            }
            c0 += n;
        }
        let deg = max_dev.to_degrees();
        out.smooth_angle_deg = if deg < 0.05 { None } else { Some((2.0 * deg + 1.0).clamp(1.0, 180.0)) };
    }

    // ------------------------------------------------------------ materials

    fn material(&mut self, path: &SdfPath) -> Material {
        if let Some(m) = self.materials.get(path) {
            return m.clone();
        }
        let m = self.build_material(path);
        self.materials.insert(path.clone(), m.clone());
        m
    }

    fn build_material(&mut self, path: &SdfPath) -> Material {
        let layer = self.layer;
        let mut mat = Material { name: path.name().to_string(), ..Material::default() };
        match layer.spec(path).and_then(Spec::type_name) {
            Some("Material") => {}
            other => {
                self.note(format!("{path}: binding target is not a Material ({}); default material used", other.unwrap_or("missing")));
                return mat;
            }
        }
        // Follow outputs:surface to a shader.
        let mut out = path.property("outputs:surface");
        let mut shader = None;
        for _ in 0..MAX_HOPS {
            let Some(src) = layer.spec(&out).and_then(|s| first_target(s, "connectionPaths")) else { break };
            let prim = src.prim_path();
            match layer.spec(&prim).and_then(Spec::type_name) {
                Some("Shader") => {
                    shader = Some(prim);
                    break;
                }
                _ => out = src,
            }
        }
        let Some(shader) = shader else {
            let others: Vec<String> = layer
                .properties(path)
                .into_iter()
                .map(|p| p.name().to_string())
                .filter(|n| n.starts_with("outputs:") && n.ends_with(":surface"))
                .collect();
            let why = if others.is_empty() { "no outputs:surface".to_string() } else { format!("only {}", others.join(", ")) };
            self.note(format!("{path}: no UsdPreviewSurface ({why}); default material used"));
            return mat;
        };
        let id = token_of(layer, &shader, "info:id").unwrap_or_default();
        if id != "UsdPreviewSurface" {
            let id = if id.is_empty() { "unknown".into() } else { id };
            self.note(format!("{path}: shader '{id}' not supported; default material used"));
            return mat;
        }
        let input = |s: &mut Self, name: &str| s.input(&shader, name);
        let lin3 = |v: [f32; 3]| v.map(linear_to_srgb);

        // UsdPreviewSurface fallbacks.
        let d = srgb_from_linear_default();
        mat.color = [d, d, d, 1.0];
        mat.roughness = 0.5;
        mat.metallic = 0.0;

        let mut base_node: Option<SdfPath> = None;
        match input(self, "diffuseColor") {
            Some(Input::Value(v)) => {
                if let Some(c) = vec3_of(&v) {
                    let c = lin3(c.map(|x| x as f32));
                    mat.color[..3].copy_from_slice(&c);
                }
            }
            Some(Input::Tex(node, ch)) => {
                if let Some(t) = self.tex_node(&node, true, "diffuseColor") {
                    if ch != "rgb" {
                        self.note(format!("{path}: diffuseColor from channel '{ch}' read as rgb"));
                    }
                    let c = lin3([t.scale[0], t.scale[1], t.scale[2]]);
                    mat.color[..3].copy_from_slice(&c);
                    mat.base_color_tex = Some(t.tex);
                    base_node = Some(node);
                }
            }
            Some(Input::Other(w)) => self.note(format!("{path}: diffuseColor {w}; ignored")),
            None => {}
        }
        match input(self, "opacity") {
            Some(Input::Value(v)) => mat.color[3] = v.as_f64().unwrap_or(1.0).clamp(0.0, 1.0) as f32,
            Some(Input::Tex(node, ch)) => {
                if let Some(t) = self.tex_node(&node, true, "opacity") {
                    mat.color[3] = t.scale[3].clamp(0.0, 1.0);
                    if base_node.as_ref() != Some(&node) || ch != "a" {
                        self.note(format!("{path}: opacity map separate from the base color alpha; only its factor kept"));
                    }
                }
            }
            Some(Input::Other(w)) => self.note(format!("{path}: opacity {w}; ignored")),
            None => {}
        }

        let mut mr_node: Option<(SdfPath, TexNode)> = None;
        for (name, ch_want, idx) in [("metallic", "b", 2usize), ("roughness", "g", 1usize)] {
            match input(self, name) {
                Some(Input::Value(v)) => {
                    let x = v.as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
                    if name == "metallic" { mat.metallic = x } else { mat.roughness = x }
                }
                Some(Input::Tex(node, ch)) => {
                    let Some(t) = self.tex_node(&node, false, name) else { continue };
                    if ch != ch_want {
                        self.note(format!("{path}: {name} from channel '{ch}' (glTF expects {ch_want}); image used as is"));
                    }
                    let ci = match ch.as_str() {
                        "r" => 0,
                        "g" => 1,
                        "b" => 2,
                        "a" => 3,
                        _ => idx,
                    };
                    let x = t.scale[ci].clamp(0.0, 1.0);
                    if name == "metallic" { mat.metallic = x } else { mat.roughness = x }
                    match &mr_node {
                        None => {
                            mat.metallic_roughness_tex = Some(t.tex.clone());
                            mr_node = Some((node, t));
                        }
                        Some((n, other)) if *n != node && other.tex.image != t.tex.image => {
                            self.note(format!("{path}: metallic and roughness use different images; {name} map dropped"));
                        }
                        Some(_) => {}
                    }
                }
                Some(Input::Other(w)) => self.note(format!("{path}: {name} {w}; ignored")),
                None => {}
            }
        }
        match input(self, "occlusion") {
            Some(Input::Tex(node, ch)) => {
                if let Some(t) = self.tex_node(&node, false, "occlusion") {
                    if ch != "r" {
                        self.note(format!("{path}: occlusion from channel '{ch}' (glTF expects r)"));
                    }
                    mat.occlusion_strength = t.scale[0].clamp(0.0, 1.0);
                    // ORM: the same node (or image) as metallic/roughness shares one TextureRef.
                    let shared = mr_node.as_ref().is_some_and(|(n, m)| *n == node || m.tex == t.tex);
                    mat.occlusion_tex = Some(if shared { mr_node.as_ref().map_or(t.tex, |(_, m)| m.tex.clone()) } else { t.tex });
                }
            }
            Some(Input::Value(_)) | None => {}
            Some(Input::Other(w)) => self.note(format!("{path}: occlusion {w}; ignored")),
        }
        match input(self, "normal") {
            Some(Input::Tex(node, _)) => {
                if let Some(t) = self.tex_node(&node, false, "normal") {
                    if t.scale_authored {
                        mat.normal_scale = t.scale[0] / 2.0;
                        if (t.scale[0] - t.scale[1]).abs() > 1e-6 {
                            self.note(format!("{path}: normal map scale differs in x/y; x used"));
                        }
                    } else {
                        mat.normal_scale = 1.0;
                    }
                    if !t.bias_authored {
                        self.note(format!("{path}: normal map without scale/bias; read as a standard [0,1] -> [-1,1] map"));
                    }
                    mat.normal_tex = Some(t.tex);
                }
            }
            Some(Input::Value(_)) | None => {}
            Some(Input::Other(w)) => self.note(format!("{path}: normal {w}; ignored")),
        }
        let emissive = |m: &mut Material, c: [f32; 3]| {
            let mx = c.iter().copied().fold(0.0f32, f32::max);
            let (c, s) = if mx > 1.0 { (c.map(|x| x / mx), mx) } else { (c, 1.0) };
            m.emissive = c.map(|x| linear_to_srgb(x.max(0.0)));
            m.emissive_strength = s;
        };
        match input(self, "emissiveColor") {
            Some(Input::Value(v)) => {
                if let Some(c) = vec3_of(&v) {
                    emissive(&mut mat, c.map(|x| x as f32));
                }
            }
            Some(Input::Tex(node, _)) => {
                if let Some(t) = self.tex_node(&node, true, "emissiveColor") {
                    emissive(&mut mat, [t.scale[0], t.scale[1], t.scale[2]]);
                    mat.emissive_tex = Some(t.tex);
                }
            }
            Some(Input::Other(w)) => self.note(format!("{path}: emissiveColor {w}; ignored")),
            None => {}
        }
        if let Some(Input::Value(v)) = input(self, "ior") {
            if let Some(x) = v.as_f64() {
                mat.ior = (x as f32).clamp(1.0, 3.0);
            }
        }
        if let Some(Input::Value(v)) = input(self, "useSpecularWorkflow") {
            if v.as_f64().unwrap_or(0.0) != 0.0 {
                self.note(format!("{path}: specular workflow approximated as metallic/roughness"));
            }
        }
        for (name, default) in [("clearcoat", 0.0), ("displacement", 0.0), ("opacityThreshold", 0.0)] {
            match input(self, name) {
                Some(Input::Value(v)) if v.as_f64().is_some_and(|x| x != default) => {
                    self.note(format!("{path}: input '{name}' ignored"));
                }
                Some(Input::Tex(..)) => self.note(format!("{path}: input '{name}' ignored")),
                _ => {}
            }
        }
        mat
    }

    /// Resolve `inputs:<name>` of `shader`: its value, or the UsdUVTexture it is connected to
    /// (following Material / NodeGraph interface inputs).
    fn input(&self, shader: &SdfPath, name: &str) -> Option<Input> {
        let layer = self.layer;
        let mut cur = shader.property(&format!("inputs:{name}"));
        for _ in 0..MAX_HOPS {
            let spec = layer.spec(&cur)?;
            match first_target(spec, "connectionPaths") {
                Some(src) => {
                    let prim = src.prim_path();
                    let pspec = layer.spec(&prim);
                    let ty = pspec.and_then(Spec::type_name);
                    let id = token_of(layer, &prim, "info:id");
                    let prop = src.name().to_string();
                    if ty == Some("Shader") {
                        return match (id.as_deref(), prop.strip_prefix("outputs:")) {
                            (Some("UsdUVTexture"), Some(ch)) => Some(Input::Tex(prim, ch.to_string())),
                            (id, _) => Some(Input::Other(format!("connected to unsupported shader '{}'", id.unwrap_or("unknown")))),
                        };
                    }
                    // Interface input or NodeGraph output: keep following.
                    cur = src;
                }
                None => {
                    return spec.get("default").filter(|v| !matches!(v, Value::ValueBlock)).cloned().map(Input::Value);
                }
            }
        }
        Some(Input::Other("connection chain too long".into()))
    }

    fn image(&mut self, asset: &str, node: &SdfPath) -> Option<ImageRef> {
        if let Some(hit) = self.images.get(asset) {
            return hit.clone();
        }
        let r = (self.read_asset)(asset).and_then(|bytes| {
            let file = asset.rsplit(['/', '\\']).next().unwrap_or(asset);
            let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
            ImageRef::from_bytes(stem, bytes).map_err(|e| format!("{e} (PNG/JPEG only)"))
        });
        let img = match r {
            Ok(i) => Some(i),
            Err(e) => {
                self.note(format!("{node}: texture '{asset}' skipped: {e}"));
                None
            }
        };
        self.images.insert(asset.to_string(), img.clone());
        img
    }

    fn tex_node(&mut self, node: &SdfPath, srgb: bool, slot: &str) -> Option<TexNode> {
        if let Some(hit) = self.tex_nodes.get(node) {
            return hit.clone();
        }
        let r = self.build_tex_node(node, srgb, slot);
        self.tex_nodes.insert(node.clone(), r.clone());
        r
    }

    fn input_value(&self, shader: &SdfPath, name: &str) -> Option<Value> {
        match self.input(shader, name)? {
            Input::Value(v) => Some(v),
            _ => None,
        }
    }

    fn build_tex_node(&mut self, node: &SdfPath, srgb: bool, slot: &str) -> Option<TexNode> {
        let file = match self.input_value(node, "file") {
            Some(Value::Asset(a) | Value::String(a)) if !a.is_empty() => a,
            _ => {
                self.note(format!("{node}: UsdUVTexture without inputs:file; {slot} map skipped"));
                return None;
            }
        };
        let image = self.image(&file, node)?;
        let mut t = TextureRef::new(image);
        let wrap = |s: &mut Self, name: &str| -> Wrap {
            match s.input_value(node, name).as_ref().and_then(Value::as_str) {
                Some("clamp") => Wrap::Clamp,
                Some("mirror") => Wrap::Mirror,
                Some("black") => {
                    s.note(format!("{node}: wrap 'black' read as clamp"));
                    Wrap::Clamp
                }
                _ => Wrap::Repeat,
            }
        };
        t.wrap_s = wrap(self, "wrapS");
        t.wrap_t = wrap(self, "wrapT");
        if let Some(cs) = self.input_value(node, "sourceColorSpace").as_ref().and_then(Value::as_str) {
            let ok = match cs {
                "sRGB" => srgb,
                "raw" => !srgb,
                _ => true,
            };
            if !ok {
                self.note(format!("{node}: sourceColorSpace '{cs}' on a {slot} map; Forma's slot color space used"));
            }
        }
        let v4 = |v: Option<Value>| match v {
            Some(Value::Vec4f(a)) => Some(a),
            Some(Value::Vec4d(a)) => Some(a.map(|x| x as f32)),
            _ => None,
        };
        let sc = v4(self.input_value(node, "scale"));
        let bi = v4(self.input_value(node, "bias"));
        // st: primvar reader, optionally through a UsdTransform2d.
        let layer = self.layer;
        let mut st = layer.spec(&node.property("inputs:st")).and_then(|s| first_target(s, "connectionPaths"));
        let mut hops = 0;
        let mut reader_found = false;
        while let Some(src) = st.take() {
            hops += 1;
            if hops > MAX_HOPS {
                break;
            }
            let prim = src.prim_path();
            match token_of(layer, &prim, "info:id").as_deref() {
                Some("UsdTransform2d") => {
                    if t.transform.is_none() {
                        let rot = self.input_value(&prim, "rotation").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let v2 = |v: Option<Value>, d: [f64; 2]| match v {
                            Some(Value::Vec2f(a)) => a.map(f64::from),
                            Some(Value::Vec2d(a)) => a,
                            _ => d,
                        };
                        let [sx, sy] = v2(self.input_value(&prim, "scale"), [1.0, 1.0]);
                        let [tx, ty] = v2(self.input_value(&prim, "translation"), [0.0, 0.0]);
                        // Inverse of write_map: T = (ox + sin(r) sy, 1 - oy - cos(r) sy).
                        let r = rot.to_radians();
                        let (s, c) = r.sin_cos();
                        t.transform = Some(TexTransform {
                            offset: [(tx - s * sy) as f32 + 0.0, (1.0 - ty - c * sy) as f32 + 0.0],
                            rotation: r as f32,
                            scale: [sx as f32, sy as f32],
                        });
                    } else {
                        self.note(format!("{node}: chained UsdTransform2d nodes; only the last is used"));
                    }
                    st = layer.spec(&prim.property("inputs:in")).and_then(|s| first_target(s, "connectionPaths"));
                }
                Some(id) if id.starts_with("UsdPrimvarReader") => {
                    reader_found = true;
                    let var = self.input_value(&prim, "varname").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                    t.tex_coord = u8::from(var == "st1");
                }
                _ => {
                    // Interface input on the material: keep following.
                    st = layer.spec(&src).and_then(|s| first_target(s, "connectionPaths"));
                    if st.is_none() {
                        break;
                    }
                }
            }
        }
        if !reader_found {
            self.note(format!("{node}: inputs:st not connected to a primvar reader; UV set 0 used"));
        }
        Some(TexNode {
            tex: t,
            scale: sc.unwrap_or([1.0; 4]),
            scale_authored: sc.is_some(),
            bias_authored: bi.is_some(),
        })
    }
}

/// sRGB display value of UsdPreviewSurface's default diffuse (0.18 linear).
fn srgb_from_linear_default() -> f32 {
    linear_to_srgb(0.18)
}

/// Map a layer to Forma parts. `read_asset` loads texture bytes by asset path.
pub fn read_layer(
    layer: &Layer,
    opts: &ReadOptions,
    read_asset: &mut AssetReader<'_>,
) -> Result<(Vec<UsdImportPart>, UsdImportReport), String> {
    let mut report = UsdImportReport::default();
    let root = layer.pseudo_root();
    let up = root.and_then(|r| r.get("upAxis")).and_then(Value::as_str).map(str::to_string);
    let yup = match opts.yup_override {
        Some(y) => y,
        None => match up.as_deref() {
            Some("Z" | "z") => false,
            Some("Y" | "y") | None => true,
            Some(other) => {
                report.push(format!("upAxis '{other}' unsupported; Y assumed"));
                true
            }
        },
    };
    let mpu = match root.and_then(|r| r.get("metersPerUnit")).and_then(Value::as_f64) {
        Some(x) if x.is_finite() && x > 0.0 => x,
        Some(_) => {
            report.push("invalid metersPerUnit; 0.01 (USD fallback) used".into());
            0.01
        }
        None => {
            report.push("metersPerUnit not authored; USD fallback 0.01 (centimetres) used".into());
            0.01
        }
    };
    let target = if opts.meters_per_unit.is_finite() && opts.meters_per_unit > 0.0 { opts.meters_per_unit } else { 1.0 };
    let k = mpu / target;
    let axes: M4 = if yup {
        // (x, y, z) -> (x, -z, y)
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    } else {
        IDENTITY
    };
    let conv = mul(&scale([k, k, k]), &axes);
    let mut ctx = Ctx {
        layer,
        report,
        skipped_types: BTreeMap::new(),
        read_asset,
        images: HashMap::new(),
        tex_nodes: HashMap::new(),
        materials: HashMap::new(),
        conv,
        faces: 0,
        parts: Vec::new(),
        names: BTreeSet::new(),
    };
    for child in layer.prim_children(&SdfPath::root()) {
        ctx.walk(&child, &IDENTITY, 0)?;
    }
    let mut report = ctx.report;
    for (ty, paths) in ctx.skipped_types {
        let shown: Vec<&str> = paths.iter().take(3).map(String::as_str).collect();
        let more = if paths.len() > 3 { format!(", +{} more", paths.len() - 3) } else { String::new() };
        report.push(format!("skipped {} {ty} prim(s): {}{more}", paths.len(), shown.join(", ")));
    }
    Ok((ctx.parts, report))
}

/// Merge parts into one mesh (materials and UVs kept), as `load()` does for multi-node GLB.
pub fn merge_parts(parts: Vec<UsdImportPart>) -> Option<PolyMesh> {
    let mut it = parts.into_iter();
    let mut out = it.next()?.mesh;
    for p in it {
        out.append_mesh(&p.mesh);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &M4, b: &M4) -> bool {
        a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn single_ops_match_hand_computed_matrices() {
        let t = op_matrix("translate", &Value::Vec3d([1.0, 2.0, 3.0])).unwrap();
        assert!(close(&t, &[[1., 0., 0., 1.], [0., 1., 0., 2.], [0., 0., 1., 3.], [0., 0., 0., 1.]]));
        let s = op_matrix("scale", &Value::Vec3f([2.0, 3.0, 4.0])).unwrap();
        assert!(close(&s, &[[2., 0., 0., 0.], [0., 3., 0., 0.], [0., 0., 4., 0.], [0., 0., 0., 1.]]));
        // 90 degrees: X maps y -> z, Y maps z -> x, Z maps x -> y.
        let rx = op_matrix("rotateX", &Value::Float(90.0)).unwrap();
        assert!(close(&rx, &[[1., 0., 0., 0.], [0., 0., -1., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]]));
        let ry = op_matrix("rotateY", &Value::Double(90.0)).unwrap();
        assert!(close(&ry, &[[0., 0., 1., 0.], [0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 0., 1.]]));
        let rz = op_matrix("rotateZ", &Value::Float(90.0)).unwrap();
        assert!(close(&rz, &[[0., -1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]));
        // orient: 90 degrees about Z, stored [i, j, k, w].
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let q = op_matrix("orient", &Value::Quatd([0.0, 0.0, h, h])).unwrap();
        assert!(close(&q, &rz));
        // transform: USD row-vector matrix with translation in the last row.
        let mut m = [0.0; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[12] = 5.0;
        m[13] = 6.0;
        m[14] = 7.0;
        let tm = op_matrix("transform", &Value::Matrix4d(m)).unwrap();
        assert!(close(&tm, &translate([5.0, 6.0, 7.0])));
        assert!(op_matrix("rotateXXY", &Value::Vec3f([0.0; 3])).is_none());
        assert!(op_matrix("shear", &Value::Vec3f([0.0; 3])).is_none());
    }

    #[test]
    fn rotate_orders_apply_first_axis_first() {
        let v = Value::Vec3f([30.0, 45.0, 60.0]);
        let (x, y, z) = (rot_axis(0, 30.0), rot_axis(1, 45.0), rot_axis(2, 60.0));
        let cases: [(&str, M4); 6] = [
            ("rotateXYZ", mul(&z, &mul(&y, &x))),
            ("rotateXZY", mul(&y, &mul(&z, &x))),
            ("rotateYXZ", mul(&z, &mul(&x, &y))),
            ("rotateYZX", mul(&x, &mul(&z, &y))),
            ("rotateZXY", mul(&y, &mul(&x, &z))),
            ("rotateZYX", mul(&x, &mul(&y, &z))),
        ];
        for (op, want) in cases {
            assert!(close(&op_matrix(op, &v).unwrap(), &want), "{op}");
        }
        // Hand check of rotateXYZ (30, 0, 90) on +y: X takes it to (0, cos30, sin30), Z to (-cos30, 0, sin30).
        let m = op_matrix("rotateXYZ", &Value::Vec3d([30.0, 0.0, 90.0])).unwrap();
        let p = apply(&m, [0.0, 1.0, 0.0]);
        let c = 30f64.to_radians().cos();
        assert!((p[0] + c).abs() < 1e-12 && p[1].abs() < 1e-12 && (p[2] - 0.5).abs() < 1e-12, "{p:?}");
    }

    #[test]
    fn invert_is_exact_for_affine_ops() {
        let m = mul(&translate([1.0, -2.0, 3.0]), &mul(&rot_axis(1, 33.0), &scale([2.0, 0.5, 4.0])));
        let i = invert(&m).unwrap();
        assert!(close(&mul(&m, &i), &IDENTITY));
        assert!(invert(&scale([0.0, 1.0, 1.0])).is_none());
    }
}
