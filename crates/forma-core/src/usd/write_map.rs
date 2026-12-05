//! Forma parts -> USD [`Layer`] (see `docs/usd-design.md`, "Forma -> USD mapping").
//!
//! Layout:
//! - one part without a placement: `/<Part>` Xform (kind `component`) holding Mesh `mesh` and,
//!   when materials exist, `/<Part>/Looks/<Material>`;
//! - a scene (every part carries a placement): `/<root>` Xform (kind `assembly`) with one Xform
//!   per part (kind `component`, `xformOp:transform` when the placement is not identity), each
//!   holding Mesh `mesh`, and materials under `/<root>/Looks`.
//!
//! Positions stay in model units (`metersPerUnit` declares the unit). Y-up converts
//! `(x, y, z) -> (x, z, -y)` like the GLB exporter; Z-up writes coordinates unchanged.
//! Polygons keep their arity. Faces with fewer than 3 distinct, valid vertex indices are
//! skipped in every array.

use super::sdf::{Layer, ListOp, SdfPath, Specifier, Value, Variability};
use crate::export::{srgb_to_linear, triplanar_uv};
use crate::instancing::Trs;
use crate::math::Vec3;
use crate::mesh::{ImageMime, ImageRef, Material, PolyMesh, TextureRef, Wrap, Filter};
use crate::units::Unit;
use std::collections::{BTreeMap, BTreeSet};

/// Options for [`build_layer`].
#[derive(Debug, Clone)]
pub struct MapOptions {
    /// `false`: Y-up (converted like GLB); `true`: Z-up (Forma's native axes).
    pub up_z: bool,
    pub unit: Unit,
    /// Directory prefix used in texture asset paths (`<stem>_textures` or `textures`).
    pub texture_dir: String,
}

/// Result of [`build_layer`].
#[derive(Debug, Clone)]
pub struct Mapped {
    pub layer: Layer,
    /// `(relative asset path, encoded bytes)` for every referenced image, in first-use order.
    pub textures: Vec<(String, ImageRef)>,
    /// Lossy-conversion notes (never errors).
    pub warnings: Vec<String>,
}

/// Turn any string into a USD prim identifier `[A-Za-z_][A-Za-z0-9_]*`.
pub fn sanitize_name(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if out.is_empty() {
        out.push('_');
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

/// Deterministic de-duplication of sanitized names (`a`, `a_2`, `a_3`, ...).
#[derive(Debug, Default)]
struct NameSet(BTreeSet<String>);

impl NameSet {
    fn unique(&mut self, raw: &str) -> String {
        let base = sanitize_name(raw);
        let mut name = base.clone();
        let mut k = 2;
        while self.0.contains(&name) {
            name = format!("{base}_{k}");
            k += 1;
        }
        self.0.insert(name.clone());
        name
    }
}

fn file_stem_name(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    if out.is_empty() { "image".into() } else { out }
}

/// True when a PNG has an alpha channel (colour type 4/6) or a `tRNS` chunk.
fn png_has_alpha(bytes: &[u8]) -> bool {
    if bytes.len() < 33 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return false;
    }
    if matches!(bytes[25], 4 | 6) {
        return true;
    }
    let mut at = 8usize;
    while at + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let kind = &bytes[at + 4..at + 8];
        if kind == b"tRNS" {
            return true;
        }
        if kind == b"IDAT" || kind == b"IEND" {
            return false;
        }
        at = match at.checked_add(12).and_then(|x| x.checked_add(len)) {
            Some(x) => x,
            None => return false,
        };
    }
    false
}

fn image_has_alpha(img: &ImageRef) -> bool {
    img.mime == ImageMime::Png && png_has_alpha(&img.bytes)
}

fn wrap_token(w: Wrap) -> &'static str {
    match w {
        Wrap::Repeat => "repeat",
        Wrap::Clamp => "clamp",
        Wrap::Mirror => "mirror",
    }
}

struct MatEntry {
    key: String,
    prim_name: String,
    mat: Material,
}

struct Ctx {
    layer: Layer,
    opts: MapOptions,
    mats: Vec<MatEntry>,
    mat_names: NameSet,
    images: BTreeMap<u64, String>,
    image_names: NameSet,
    textures: Vec<(String, ImageRef)>,
    warnings: Vec<String>,
}

impl Ctx {
    fn warn(&mut self, w: String) {
        if !self.warnings.contains(&w) {
            self.warnings.push(w);
        }
    }

    /// Register a material and return its prim name under `Looks`.
    fn material_name(&mut self, m: &Material) -> String {
        let key = format!("{m:?}");
        if let Some(e) = self.mats.iter().find(|e| e.key == key) {
            return e.prim_name.clone();
        }
        let prim_name = self.mat_names.unique(&m.name);
        self.mats.push(MatEntry { key, prim_name: prim_name.clone(), mat: m.clone() });
        prim_name
    }

    /// Relative asset path for an image (written once per content hash).
    fn image_path(&mut self, img: &ImageRef) -> String {
        if let Some(p) = self.images.get(&img.hash) {
            return p.clone();
        }
        let stem = self.image_names.unique(&file_stem_name(&img.name));
        let path = if self.opts.texture_dir.is_empty() {
            format!("{stem}.{}", img.mime.ext())
        } else {
            format!("{}/{stem}.{}", self.opts.texture_dir, img.mime.ext())
        };
        self.images.insert(img.hash, path.clone());
        self.textures.push((path.clone(), img.clone()));
        path
    }

    fn conv(&self, v: Vec3) -> [f32; 3] {
        // `+ 0.0` folds -0.0 into 0.0 so text output never shows "-0".
        if self.opts.up_z {
            [v.x as f32 + 0.0, v.y as f32 + 0.0, v.z as f32 + 0.0]
        } else {
            [v.x as f32 + 0.0, v.z as f32 + 0.0, (-v.y) as f32 + 0.0]
        }
    }
}

fn unit_f32(n: [f64; 3]) -> Option<[f64; 3]> {
    if !n.iter().all(|c| c.is_finite()) {
        return None;
    }
    let l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if l2 <= 1e-24 {
        return None;
    }
    let inv = 1.0 / l2.sqrt();
    Some([n[0] * inv, n[1] * inv, n[2] * inv])
}

struct MeshData {
    points: Vec<[f32; 3]>,
    counts: Vec<i32>,
    indices: Vec<i32>,
    extent: [[f32; 3]; 2],
    /// `(interpolation, values)`.
    normals: (&'static str, Vec<[f32; 3]>),
    st: [Option<Vec<[f32; 2]>>; 2],
    /// Material index (into `PolyMesh::materials`) per emitted face, when the mesh has materials.
    face_mats: Option<Vec<usize>>,
    double_sided: bool,
}

fn build_mesh_data(ctx: &mut Ctx, label: &str, mesh: &PolyMesh) -> Option<MeshData> {
    let prepared = crate::uv_project::uv_ready_mesh(mesh);
    let m: &PolyMesh = &prepared;
    let nv = m.verts.len();
    let valid: Vec<usize> = (0..m.faces.len())
        .filter(|&fi| {
            let f = &m.faces[fi];
            if f.verts.len() < 3 || f.verts.iter().any(|&v| v >= nv || !m.verts[v].is_finite()) {
                return false;
            }
            let distinct: BTreeSet<usize> = f.verts.iter().copied().collect();
            distinct.len() >= 3
        })
        .collect();
    if valid.len() < m.faces.len() {
        ctx.warn(format!("{label}: skipped {} degenerate face(s)", m.faces.len() - valid.len()));
    }
    if valid.is_empty() {
        return None;
    }

    let mut vmap: Vec<Option<i32>> = vec![None; nv];
    let mut points = Vec::new();
    let mut counts = Vec::with_capacity(valid.len());
    let mut indices = Vec::new();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &fi in &valid {
        let f = &m.faces[fi];
        counts.push(f.verts.len() as i32);
        for &vi in &f.verts {
            let id = match vmap[vi] {
                Some(id) => id,
                None => {
                    let id = points.len() as i32;
                    let p = ctx.conv(m.verts[vi]);
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                    points.push(p);
                    vmap[vi] = Some(id);
                    id
                }
            };
            indices.push(id);
        }
    }

    // Normals: the same corner normals as GLB export; `uniform` when every face is flat.
    let corner = m.compute_corner_normals();
    let up = if ctx.opts.up_z { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    let mut fv: Vec<[f32; 3]> = Vec::new();
    let mut per_face: Vec<[f32; 3]> = Vec::with_capacity(valid.len());
    let mut flat = true;
    for &fi in &valid {
        let fnrm = m.face_normal(fi);
        let fallback = unit_f32([fnrm.x, fnrm.y, fnrm.z]);
        let first = fv.len();
        for ci in 0..m.faces[fi].verts.len() {
            let c = corner.get(fi).and_then(|v| v.get(ci)).copied().unwrap_or(fnrm);
            let n = unit_f32([c.x, c.y, c.z]).or(fallback);
            let n = match n {
                Some(n) => ctx.conv(Vec3::new(n[0], n[1], n[2])),
                None => up,
            };
            fv.push(n);
        }
        let n0 = fv[first];
        if fv[first..].iter().any(|n| (0..3).any(|k| (n[k] - n0[k]).abs() > 1e-6)) {
            flat = false;
        }
        per_face.push(n0);
    }
    let normals = if flat { ("uniform", per_face) } else { ("faceVarying", fv) };

    // Materials per face.
    let face_mats = if m.materials.is_empty() {
        None
    } else {
        let last = m.materials.len() - 1;
        Some(valid.iter().map(|&fi| (m.faces[fi].mat_id as usize).min(last)).collect::<Vec<_>>())
    };
    let used: BTreeSet<usize> = face_mats.iter().flatten().copied().collect();
    let double_sided = used.iter().next().is_some_and(|&i| m.materials[i].double_sided);

    // UV sets.
    let scale = ctx.opts.unit.meters_per_unit();
    let mut st: [Option<Vec<[f32; 2]>>; 2] = [None, None];
    for set in 0..2u8 {
        let face_uvs = |fi: usize| {
            let f = &m.faces[fi];
            let uvs = if set == 0 { &f.uvs } else { &f.uvs1 };
            if uvs.len() == f.verts.len() { Some(uvs) } else { None }
        };
        let with = valid.iter().filter(|&&fi| face_uvs(fi).is_some()).count();
        let textured = used.iter().any(|&i| m.materials[i].uses_uv_set(set));
        let name = if set == 0 { "st" } else { "st1" };
        if with < valid.len() && !textured {
            if with > 0 {
                ctx.warn(format!("{label}: UV set {set} exists on only {with}/{} faces; primvars:{name} omitted", valid.len()));
            }
            continue;
        }
        if with < valid.len() {
            ctx.warn(format!(
                "{label}: UV set {set} missing on {} face(s); box projection fallback in primvars:{name}",
                valid.len() - with
            ));
        }
        let mut out = Vec::with_capacity(indices.len());
        for &fi in &valid {
            let f = &m.faces[fi];
            match face_uvs(fi) {
                Some(uvs) => {
                    for uv in uvs {
                        let u = if uv[0].is_finite() { uv[0] } else { 0.0 };
                        let v = if uv[1].is_finite() { uv[1] } else { 0.0 };
                        out.push([u, 1.0 - v]);
                    }
                }
                None => {
                    let n = m.face_normal(fi);
                    let n = if n.len_sq() > 1e-18 { n } else { Vec3::new(0.0, 0.0, 1.0) };
                    for &vi in &f.verts {
                        let uv = triplanar_uv(m.verts[vi] * scale, n);
                        out.push([uv[0], 1.0 - uv[1]]);
                    }
                }
            }
        }
        st[set as usize] = Some(out);
    }

    Some(MeshData {
        points,
        counts,
        indices,
        extent: [lo, hi],
        normals,
        st,
        face_mats,
        double_sided,
    })
}

fn attr(ctx: &mut Ctx, prim: &SdfPath, name: &str, ty: &str, var: Variability, v: Option<Value>) -> Result<SdfPath, String> {
    ctx.layer.add_attribute(prim, name, ty, var, v)
}

fn emit_mesh(ctx: &mut Ctx, parent: &SdfPath, looks: &SdfPath, data: MeshData, materials: &[Material]) -> Result<(), String> {
    let mesh = ctx.layer.add_prim(parent, "mesh", Specifier::Def, "Mesh")?;
    let used: Vec<usize> = data
        .face_mats
        .as_ref()
        .map(|fm| fm.iter().copied().collect::<BTreeSet<_>>().into_iter().collect())
        .unwrap_or_default();
    if !used.is_empty() {
        ctx.layer.set_field(
            &mesh,
            "apiSchemas",
            Value::TokenListOp(ListOp::prepend(vec!["MaterialBindingAPI".into()])),
        )?;
    }
    let v = Variability::Varying;
    let u = Variability::Uniform;
    attr(ctx, &mesh, "extent", "float3[]", v, Some(Value::Vec3fArray(data.extent.to_vec())))?;
    attr(ctx, &mesh, "faceVertexCounts", "int[]", v, Some(Value::IntArray(data.counts)))?;
    attr(ctx, &mesh, "faceVertexIndices", "int[]", v, Some(Value::IntArray(data.indices)))?;
    attr(ctx, &mesh, "points", "point3f[]", v, Some(Value::Vec3fArray(data.points)))?;
    let (interp, normals) = data.normals;
    let n = attr(ctx, &mesh, "primvars:normals", "normal3f[]", v, Some(Value::Vec3fArray(normals)))?;
    ctx.layer.set_field(&n, "interpolation", Value::Token(interp.into()))?;
    for (set, uvs) in data.st.into_iter().enumerate() {
        if let Some(uvs) = uvs {
            let name = if set == 0 { "primvars:st" } else { "primvars:st1" };
            let p = attr(ctx, &mesh, name, "texCoord2f[]", v, Some(Value::Vec2fArray(uvs)))?;
            ctx.layer.set_field(&p, "interpolation", Value::Token("faceVarying".into()))?;
        }
    }
    attr(ctx, &mesh, "subdivisionScheme", "token", u, Some(Value::Token("none".into())))?;
    if data.double_sided {
        attr(ctx, &mesh, "doubleSided", "bool", u, Some(Value::Bool(true)))?;
    }
    if used.len() == 1 {
        let name = ctx.material_name(&materials[used[0]]);
        ctx.layer.add_relationship(&mesh, "material:binding", vec![looks.child(&name)])?;
    } else if used.len() > 1 {
        attr(
            ctx,
            &mesh,
            "subsetFamily:materialBind:familyType",
            "token",
            u,
            Some(Value::Token("partition".into())),
        )?;
        let fm = data.face_mats.unwrap_or_default();
        for &mi in &used {
            let name = ctx.material_name(&materials[mi]);
            let subset = ctx.layer.add_prim(&mesh, &name, Specifier::Def, "GeomSubset")?;
            ctx.layer.set_field(
                &subset,
                "apiSchemas",
                Value::TokenListOp(ListOp::prepend(vec!["MaterialBindingAPI".into()])),
            )?;
            let idx: Vec<i32> = fm.iter().enumerate().filter(|(_, &m)| m == mi).map(|(i, _)| i as i32).collect();
            attr(ctx, &subset, "elementType", "token", u, Some(Value::Token("face".into())))?;
            attr(ctx, &subset, "familyName", "token", u, Some(Value::Token("materialBind".into())))?;
            attr(ctx, &subset, "indices", "int[]", v, Some(Value::IntArray(idx)))?;
            ctx.layer.add_relationship(&subset, "material:binding", vec![looks.child(&name)])?;
        }
    }
    Ok(())
}

struct TexNode {
    path: SdfPath,
}

/// Per-material shared nodes: one primvar reader per UV set, one UsdTransform2d per
/// distinct (set, transform).
#[derive(Default)]
struct Net {
    readers: [Option<SdfPath>; 2],
    xforms: Vec<(String, SdfPath)>,
}

fn shader(ctx: &mut Ctx, parent: &SdfPath, name: &str, id: &str) -> Result<SdfPath, String> {
    let p = ctx.layer.add_prim(parent, name, Specifier::Def, "Shader")?;
    attr(ctx, &p, "info:id", "token", Variability::Uniform, Some(Value::Token(id.into())))?;
    Ok(p)
}

fn is_ones(v: [f32; 4]) -> bool {
    v.iter().all(|&x| x == 1.0)
}

/// Build one UsdUVTexture (plus its primvar reader and optional UsdTransform2d) and declare
/// the listed `outputs`.
#[expect(clippy::too_many_arguments, reason = "one call site per texture slot; a struct adds noise")]
fn texture_node(
    ctx: &mut Ctx,
    mat: &SdfPath,
    net: &mut Net,
    name: &str,
    t: &TextureRef,
    srgb: bool,
    scale: [f32; 4],
    bias: [f32; 4],
    outputs: &[(&str, &str)],
) -> Result<TexNode, String> {
    let set = usize::from(t.tex_coord.min(1));
    let reader = match &net.readers[set] {
        Some(r) => r.clone(),
        None => {
            let rname = if set == 0 { "stReader" } else { "st1Reader" };
            let r = shader(ctx, mat, rname, "UsdPrimvarReader_float2")?;
            let var = if set == 0 { "st" } else { "st1" };
            attr(ctx, &r, "inputs:varname", "string", Variability::Varying, Some(Value::String(var.into())))?;
            attr(ctx, &r, "outputs:result", "float2", Variability::Varying, None)?;
            net.readers[set] = Some(r.clone());
            r
        }
    };
    let mut st_src = reader.property("outputs:result");
    if let Some(x) = &t.transform {
        let key = format!("{set}:{x:?}");
        let tp = match net.xforms.iter().find(|(k, _)| *k == key) {
            Some((_, p)) => p.clone(),
            None => {
                // glTF: uv' = T R S uv with v down. USD st = (u, 1 - v); UsdTransform2d computes
                // R(rot) * (S * st) + T, so S and R carry over and only T changes:
                // T = (ox + sin(r) * sy, 1 - oy - cos(r) * sy).
                let (s, c) = (f64::from(x.rotation)).sin_cos();
                let [sx, sy] = x.scale;
                let tr = [
                    (f64::from(x.offset[0]) + s * f64::from(sy)) as f32 + 0.0,
                    (1.0 - f64::from(x.offset[1]) - c * f64::from(sy)) as f32 + 0.0,
                ];
                let base = if set == 0 { "stTransform" } else { "st1Transform" };
                let n = net.xforms.iter().filter(|(k, _)| k.starts_with(&format!("{set}:"))).count();
                let tname = if n == 0 { base.to_string() } else { format!("{base}_{}", n + 1) };
                let tp = shader(ctx, mat, &tname, "UsdTransform2d")?;
                let inp = attr(ctx, &tp, "inputs:in", "float2", Variability::Varying, None)?;
                ctx.layer.connect(&inp, vec![st_src.clone()])?;
                let deg = f64::from(x.rotation).to_degrees() as f32;
                attr(ctx, &tp, "inputs:rotation", "float", Variability::Varying, Some(Value::Float(deg)))?;
                attr(ctx, &tp, "inputs:scale", "float2", Variability::Varying, Some(Value::Vec2f([sx, sy])))?;
                attr(ctx, &tp, "inputs:translation", "float2", Variability::Varying, Some(Value::Vec2f(tr)))?;
                attr(ctx, &tp, "outputs:result", "float2", Variability::Varying, None)?;
                net.xforms.push((key, tp.clone()));
                tp
            }
        };
        st_src = tp.property("outputs:result");
    }
    if t.filter == Filter::Nearest {
        ctx.warn(format!("texture '{}': nearest filtering is not representable in UsdUVTexture", t.image.name));
    }
    let file = ctx.image_path(&t.image);
    let p = shader(ctx, mat, name, "UsdUVTexture")?;
    let vary = Variability::Varying;
    attr(ctx, &p, "inputs:file", "asset", vary, Some(Value::Asset(file)))?;
    let cs = if srgb { "sRGB" } else { "raw" };
    attr(ctx, &p, "inputs:sourceColorSpace", "token", vary, Some(Value::Token(cs.into())))?;
    let st = attr(ctx, &p, "inputs:st", "float2", vary, None)?;
    ctx.layer.connect(&st, vec![st_src])?;
    attr(ctx, &p, "inputs:wrapS", "token", vary, Some(Value::Token(wrap_token(t.wrap_s).into())))?;
    attr(ctx, &p, "inputs:wrapT", "token", vary, Some(Value::Token(wrap_token(t.wrap_t).into())))?;
    if !is_ones(scale) {
        attr(ctx, &p, "inputs:scale", "float4", vary, Some(Value::Vec4f(scale)))?;
    }
    if bias.iter().any(|&b| b != 0.0) {
        attr(ctx, &p, "inputs:bias", "float4", vary, Some(Value::Vec4f(bias)))?;
    }
    for (out, ty) in outputs {
        attr(ctx, &p, &format!("outputs:{out}"), ty, vary, None)?;
    }
    Ok(TexNode { path: p })
}

fn connect_input(ctx: &mut Ctx, surf: &SdfPath, input: &str, ty: &str, src: SdfPath) -> Result<(), String> {
    let a = attr(ctx, surf, input, ty, Variability::Varying, None)?;
    ctx.layer.connect(&a, vec![src])
}

fn emit_material(ctx: &mut Ctx, looks: &SdfPath, name: &str, m: &Material) -> Result<(), String> {
    let mat = ctx.layer.add_prim(looks, name, Specifier::Def, "Material")?;
    let surf = shader(ctx, &mat, "PreviewSurface", "UsdPreviewSurface")?;
    let vary = Variability::Varying;
    let mut net = Net::default();
    let usable = |t: &Option<TextureRef>| t.as_ref().filter(|t| t.image.has_bytes()).cloned();
    for (slot, t) in [
        ("base", &m.base_color_tex),
        ("mr", &m.metallic_roughness_tex),
        ("normal", &m.normal_tex),
        ("occlusion", &m.occlusion_tex),
        ("emissive", &m.emissive_tex),
    ] {
        if let Some(t) = t {
            if !t.image.has_bytes() {
                ctx.warn(format!("material '{}': {slot} image '{}' has no bytes; slot skipped", m.name, t.image.name));
            }
        }
    }
    let lin = |c: f32| srgb_to_linear(c);
    let alpha = m.color[3].clamp(0.0, 1.0);

    // Base color.
    let base = usable(&m.base_color_tex);
    let base_has_alpha = base.as_ref().is_some_and(|t| image_has_alpha(&t.image));
    let base_node = match &base {
        Some(t) => {
            let mut outs = vec![("rgb", "float3")];
            if alpha < 1.0 - 1e-4 || base_has_alpha {
                outs.push(("a", "float"));
            }
            let scale = [lin(m.color[0]), lin(m.color[1]), lin(m.color[2]), alpha];
            Some(texture_node(ctx, &mat, &mut net, "baseColorTex", t, true, scale, [0.0; 4], &outs)?)
        }
        None => None,
    };

    // Metallic-roughness and occlusion (shared ORM node when both use the same texture).
    let mr = usable(&m.metallic_roughness_tex);
    let occ = usable(&m.occlusion_tex);
    let os = m.occlusion_strength.clamp(0.0, 1.0);
    let shared = matches!((&mr, &occ), (Some(a), Some(b)) if a == b);
    let (mr_node, occ_node) = if let (Some(t), true) = (mr.as_ref(), shared) {
        let n = texture_node(
            ctx,
            &mat,
            &mut net,
            "ormTex",
            t,
            false,
            [os, m.roughness.clamp(0.0, 1.0), m.metallic.clamp(0.0, 1.0), 1.0],
            [1.0 - os, 0.0, 0.0, 0.0],
            &[("r", "float"), ("g", "float"), ("b", "float")],
        )?;
        (Some(n.path.clone()), Some(n.path))
    } else {
        let mrn = match &mr {
            Some(t) => Some(
                texture_node(
                    ctx,
                    &mat,
                    &mut net,
                    "metallicRoughnessTex",
                    t,
                    false,
                    [1.0, m.roughness.clamp(0.0, 1.0), m.metallic.clamp(0.0, 1.0), 1.0],
                    [0.0; 4],
                    &[("g", "float"), ("b", "float")],
                )?
                .path,
            ),
            None => None,
        };
        let on = match &occ {
            Some(t) => Some(
                texture_node(
                    ctx,
                    &mat,
                    &mut net,
                    "occlusionTex",
                    t,
                    false,
                    [os, os, os, 1.0],
                    [1.0 - os, 1.0 - os, 1.0 - os, 0.0],
                    &[("r", "float")],
                )?
                .path,
            ),
            None => None,
        };
        (mrn, on)
    };

    // Normal map: tangent-space [0,1] -> [-1,1] with x/y scaled by normal_scale.
    let normal_node = match usable(&m.normal_tex) {
        Some(t) => {
            let s = m.normal_scale;
            Some(
                texture_node(
                    ctx,
                    &mat,
                    &mut net,
                    "normalTex",
                    &t,
                    false,
                    [2.0 * s, 2.0 * s, 2.0, 1.0],
                    [-s, -s, -1.0, 0.0],
                    &[("rgb", "float3")],
                )?
                .path,
            )
        }
        None => None,
    };

    // Emissive.
    let es = m.emissive_strength.max(0.0);
    let em = [lin(m.emissive[0]) * es, lin(m.emissive[1]) * es, lin(m.emissive[2]) * es];
    let em_node = match usable(&m.emissive_tex) {
        Some(t) => Some(
            texture_node(ctx, &mat, &mut net, "emissiveTex", &t, true, [em[0], em[1], em[2], 1.0], [0.0; 4], &[("rgb", "float3")])?
                .path,
        ),
        None => None,
    };
    if (m.has_emissive() || em_node.is_some()) && (es - 1.0).abs() > 1e-4 {
        ctx.warn(format!("material '{}': emissive_strength folded into emissiveColor", m.name));
    }
    if m.transmission > 1e-4 {
        ctx.warn(format!("material '{}': transmission is not representable in UsdPreviewSurface; dropped", m.name));
    }

    // Surface inputs.
    match &base_node {
        Some(n) => connect_input(ctx, &surf, "inputs:diffuseColor", "color3f", n.path.property("outputs:rgb"))?,
        None => {
            let c = [lin(m.color[0]), lin(m.color[1]), lin(m.color[2])];
            attr(ctx, &surf, "inputs:diffuseColor", "color3f", vary, Some(Value::Vec3f(c)))?;
        }
    }
    if em_node.is_some() || m.has_emissive() {
        match &em_node {
            Some(p) => connect_input(ctx, &surf, "inputs:emissiveColor", "color3f", p.property("outputs:rgb"))?,
            None => {
                attr(ctx, &surf, "inputs:emissiveColor", "color3f", vary, Some(Value::Vec3f(em)))?;
            }
        }
    }
    attr(ctx, &surf, "inputs:ior", "float", vary, Some(Value::Float(m.ior.clamp(1.0, 3.0))))?;
    match &mr_node {
        Some(p) => {
            connect_input(ctx, &surf, "inputs:metallic", "float", p.property("outputs:b"))?;
        }
        None => {
            attr(ctx, &surf, "inputs:metallic", "float", vary, Some(Value::Float(m.metallic.clamp(0.0, 1.0))))?;
        }
    }
    if let Some(p) = &normal_node {
        connect_input(ctx, &surf, "inputs:normal", "normal3f", p.property("outputs:rgb"))?;
    }
    if let Some(p) = &occ_node {
        connect_input(ctx, &surf, "inputs:occlusion", "float", p.property("outputs:r"))?;
    }
    match (&base_node, alpha < 1.0 - 1e-4 || base_has_alpha) {
        (Some(n), true) => connect_input(ctx, &surf, "inputs:opacity", "float", n.path.property("outputs:a"))?,
        (None, true) => {
            attr(ctx, &surf, "inputs:opacity", "float", vary, Some(Value::Float(alpha)))?;
        }
        _ => {}
    }
    match &mr_node {
        Some(p) => connect_input(ctx, &surf, "inputs:roughness", "float", p.property("outputs:g"))?,
        None => {
            attr(ctx, &surf, "inputs:roughness", "float", vary, Some(Value::Float(m.roughness.clamp(0.0, 1.0))))?;
        }
    }
    attr(ctx, &surf, "inputs:useSpecularWorkflow", "int", vary, Some(Value::Int(0)))?;
    attr(ctx, &surf, "outputs:surface", "token", vary, None)?;
    let out = attr(ctx, &mat, "outputs:surface", "token", vary, None)?;
    ctx.layer.connect(&out, vec![surf.property("outputs:surface")])?;
    Ok(())
}

/// Row-major, row-vector USD matrix for a placement, in the export's axes.
fn trs_matrix(trs: &Trs, up_z: bool) -> [f64; 16] {
    let mut l = trs.linear_mat3();
    let mut t = trs.translation;
    if !up_z {
        // C = (x, y, z) -> (x, z, -y); L' = C L C^T, t' = C t.
        let c = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];
        let mul = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| {
            let mut r = [[0.0; 3]; 3];
            for (i, row) in r.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            r
        };
        let ct = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
        l = mul(&mul(&c, &l), &ct);
        t = [t[0], t[2], -t[1]];
    }
    let mut m = [0.0; 16];
    for i in 0..3 {
        for j in 0..3 {
            let x = l[j][i];
            m[i * 4 + j] = if x.abs() < 1e-14 { 0.0 } else { x };
        }
    }
    m[12] = t[0] + 0.0;
    m[13] = t[1] + 0.0;
    m[14] = t[2] + 0.0;
    m[15] = 1.0;
    m
}

/// Map parts to a layer. A single part without a placement uses the single-part layout;
/// otherwise `root_name` names the scene root Xform.
pub fn build_layer(parts: &[(&str, &PolyMesh, Option<Trs>)], root_name: &str, opts: &MapOptions) -> Result<Mapped, String> {
    let mut ctx = Ctx {
        layer: Layer::new(),
        opts: opts.clone(),
        mats: Vec::new(),
        mat_names: NameSet::default(),
        images: BTreeMap::new(),
        image_names: NameSet::default(),
        textures: Vec::new(),
        warnings: Vec::new(),
    };
    let single = parts.len() == 1 && parts[0].2.is_none();
    let root_label = if single { parts[0].0 } else { root_name };
    let root_prim = sanitize_name(root_label);
    let root_path = SdfPath::root().child(&root_prim);
    let looks = root_path.child("Looks");

    // Build mesh data first so empty exports fail before anything is defined.
    let mut built = Vec::new();
    for (name, mesh, trs) in parts {
        match build_mesh_data(&mut ctx, name, mesh) {
            Some(d) => built.push((*name, *mesh, *trs, d)),
            None => ctx.warn(format!("{name}: no exportable faces; skipped")),
        }
    }
    if built.is_empty() {
        return Err("cannot export empty mesh to USD".into());
    }

    let doc = format!("Generated by Forma {}", env!("CARGO_PKG_VERSION"));
    ctx.layer.set_layer_field("defaultPrim", Value::Token(root_prim.clone()));
    ctx.layer.set_layer_field("documentation", Value::String(doc));
    ctx.layer.set_layer_field("metersPerUnit", Value::Double(opts.unit.meters_per_unit()));
    ctx.layer.set_layer_field("upAxis", Value::Token(if opts.up_z { "Z" } else { "Y" }.into()));

    let root = ctx.layer.add_prim(&SdfPath::root(), &root_prim, Specifier::Def, "Xform")?;
    ctx.layer.set_field(&root, "kind", Value::Token(if single { "component" } else { "assembly" }.into()))?;

    if single {
        let (_, mesh, _, data) = built.pop().ok_or("no part")?;
        emit_mesh(&mut ctx, &root, &looks, data, &mesh.materials)?;
    } else {
        let mut names = NameSet::default();
        names.0.insert("Looks".into());
        for (name, mesh, trs, data) in built {
            let pname = names.unique(name);
            let xf = ctx.layer.add_prim(&root, &pname, Specifier::Def, "Xform")?;
            ctx.layer.set_field(&xf, "kind", Value::Token("component".into()))?;
            if let Some(trs) = trs.filter(|t| !t.is_identity()) {
                let m = trs_matrix(&trs, opts.up_z);
                attr(&mut ctx, &xf, "xformOp:transform", "matrix4d", Variability::Varying, Some(Value::Matrix4d(m)))?;
                attr(
                    &mut ctx,
                    &xf,
                    "xformOpOrder",
                    "token[]",
                    Variability::Uniform,
                    Some(Value::TokenArray(vec!["xformOp:transform".into()])),
                )?;
            }
            emit_mesh(&mut ctx, &xf, &looks, data, &mesh.materials)?;
        }
    }

    if !ctx.mats.is_empty() {
        ctx.layer.add_prim(&root, "Looks", Specifier::Def, "Scope")?;
        let mats: Vec<(String, Material)> = ctx.mats.iter().map(|e| (e.prim_name.clone(), e.mat.clone())).collect();
        for (name, m) in &mats {
            emit_material(&mut ctx, &looks, name, m)?;
        }
    }

    Ok(Mapped { layer: ctx.layer, textures: ctx.textures, warnings: ctx.warnings })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(sanitize_name("2box"), "_2box");
        assert_eq!(sanitize_name("my part"), "my_part");
        assert_eq!(sanitize_name(""), "_");
        let mut n = NameSet::default();
        assert_eq!(n.unique("a"), "a");
        assert_eq!(n.unique("a"), "a_2");
        assert_eq!(n.unique("a_2"), "a_2_2");
    }

    #[test]
    fn y_up_matrix_matches_point_conversion() {
        let trs = Trs::from_translation_rot_deg_scale(Vec3::new(1.0, 2.0, 3.0), Vec3::new(10.0, 20.0, 30.0), Vec3::new(1.0, 2.0, 3.0));
        let p = Vec3::new(0.3, -0.7, 1.1);
        let w = trs.apply_point(p);
        let m = trs_matrix(&trs, false);
        let q = [p.x, p.z, -p.y];
        let r: Vec<f64> = (0..3).map(|j| q[0] * m[j] + q[1] * m[4 + j] + q[2] * m[8 + j] + m[12 + j]).collect();
        let want = [w.x, w.z, -w.y];
        for k in 0..3 {
            assert!((r[k] - want[k]).abs() < 1e-9, "{r:?} vs {want:?}");
        }
    }
}
