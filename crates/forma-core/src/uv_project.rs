//! UV projection operators and 2D UV transforms (texture mapping Phase 2).
//!
//! Every [`UvOp`] variant is implemented here on a [`PolyMesh`] for one UV set
//! (`0` -> [`Face::uvs`], `1` -> [`Face::uvs1`]) and a face filter ([`UvFaces`]).
//!
//! # UV convention
//! UVs are stored in glTF convention (u right, v down, origin top-left). Projections place
//! images upright and unmirrored when the surface is viewed from outside the part: `u`
//! increases to the viewer's right and the image top points toward `+Z` (toward `+Y` for
//! faces looking along `Z`), so `v = -(up coordinate) / scale`.
//!
//! # Frames
//! - World axes. `scale` is model units per UV repeat.
//! - `origin=Some(p)` centers the projection on `p` (Blender "Object" coordinates with an empty);
//!   the default center is the world origin.
//! - `fit=true` normalizes to the part bounding box (Blender "Generated"): `0..1` over the box
//!   along the projected axes, divided by `scale` (so `scale=0.5` gives two repeats).
//!   `origin` is ignored when `fit=true`.
//!
//! | op | mapping |
//! |---|---|
//! | `Planar` | `z`: seen from `+Z` (u=x, v=-y); `y`: seen from `-Y` (u=x, v=-z); `x`: seen from `+X` (u=y, v=-z) |
//! | `Box` | per face, dominant normal axis, each side seen from outside (e.g. `-Y`: u=x, `+Y`: u=-x, `-Z`: u=-x, v=-y) |
//! | `Tube` | `u = angle/2pi`, seam at `+axis2` (the back for `z`), front (`-Y` for `z`) at `u=0.5`; `v = -height/scale` |
//! | `Sphere` | `u` as tube, `v = 0.5 - latitude/pi` (north pole at the image top) |
//! | `Quads` | Follow Active Quads: connected quad strips laid out by edge length, averaged per edge loop |
//! | `Transform` | in place on existing UVs about the UV origin: scale by `tile`, rotate by `rotate` degrees, then add `offset`; the same matrix as `KHR_texture_transform` (`u' = c*u + s*v`, `v' = -s*u + c*v`) |
//!
//! Tube/sphere seams: per face, each corner's `u` is unwrapped to within 0.5 of the face's first
//! (non-pole) corner; pole corners (on the axis) take the mean `u` of the face's other corners.
//!
//! # Recipe
//! [`apply_uv_op`] / [`apply_uv_op_on`] record the op on [`PolyMesh::uv_recipe`]. Geometry edits
//! (booleans, bevels) rebuild faces without UVs; [`apply_uv_recipe`] refills exactly those faces
//! by replaying the recipe on them. Exporters and renderers call [`uv_ready_mesh`], which also
//! gives textured faces that still lack UVs their natural projection ([`natural_uv_fill`]).

use crate::math::{Aabb, Vec3};
use crate::mesh::{edge_key, Face, Material, PolyMesh, UvFaces, UvOp};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::f64::consts::{PI, TAU};

/// Per-face corner UVs produced by a projection: `(face index, uv per corner)`.
type FaceUvs = Vec<(usize, Vec<[f64; 2]>)>;

/// True when face `f` has a full UV array (one per corner) in `set`.
pub fn face_has_uvs(f: &Face, set: u8) -> bool {
    let uvs = if set == 0 { &f.uvs } else { &f.uvs1 };
    !uvs.is_empty() && uvs.len() == f.verts.len()
}

fn uv_slot(f: &mut Face, set: u8) -> &mut Vec<[f32; 2]> {
    if set == 0 { &mut f.uvs } else { &mut f.uvs1 }
}

/// Indices of the faces matched by `filter`, ascending.
pub fn select_faces(mesh: &PolyMesh, filter: &UvFaces) -> Vec<usize> {
    (0..mesh.faces.len()).filter(|&fi| filter.matches(&mesh.faces[fi])).collect()
}

/// Project `op` onto the faces matched by its filter and record it in `mesh.uv_recipe`.
/// Returns the number of faces written.
pub fn apply_uv_op(mesh: &mut PolyMesh, op: UvOp) -> Result<usize, String> {
    let faces = select_faces(mesh, op.faces());
    apply_uv_op_on(mesh, op, &faces)
}

/// Project `op` onto the explicit face indices `faces` (resolved by the caller from a selector)
/// and record `op` (whose `faces()` filter should describe the same faces) in `mesh.uv_recipe`.
pub fn apply_uv_op_on(mesh: &mut PolyMesh, op: UvOp, faces: &[usize]) -> Result<usize, String> {
    let n = project_faces(mesh, &op, faces, true)?;
    mesh.uv_recipe.push(op);
    Ok(n)
}

/// Run `op` on `faces` without recording it. `Transform` rewrites the faces that already have
/// UVs in its set; projections overwrite. Returns the number of faces written.
pub fn project_uvs(mesh: &mut PolyMesh, op: &UvOp, faces: &[usize]) -> Result<usize, String> {
    project_faces(mesh, op, faces, true)
}

/// Replay `mesh.uv_recipe` on the faces whose UVs in a recorded set are empty (lost to later
/// geometry edits), in recipe order: projections overwrite those faces, transforms rewrite them,
/// so each refilled face ends up exactly as if the recipe had run on it originally. Faces that
/// still carry UVs are never touched. Degenerate faces are skipped instead of failing.
pub fn apply_uv_recipe(mesh: &mut PolyMesh) {
    if mesh.uv_recipe.is_empty() {
        return;
    }
    let recipe = mesh.uv_recipe.clone();
    for set in 0..=1u8 {
        if !recipe.iter().any(|op| op.set() == set) {
            continue;
        }
        let refill: Vec<usize> = (0..mesh.faces.len()).filter(|&fi| !face_has_uvs(&mesh.faces[fi], set)).collect();
        if refill.is_empty() {
            continue;
        }
        // A `uv_transform` recorded on natural UVs (textured part, never projected): rebuilt
        // faces that only a transform covers get their natural UVs first, so the replayed
        // transform lands on them like it did on the faces that kept their UVs.
        if mesh.materials.iter().any(Material::is_textured) {
            let mut mask = vec![false; mesh.faces.len()];
            let mut any = false;
            for &fi in &refill {
                let f = &mesh.faces[fi];
                let (mut projected, mut transformed) = (false, false);
                for op in recipe.iter().filter(|op| op.set() == set && op.faces().matches(f)) {
                    if matches!(op, UvOp::Transform { .. }) {
                        transformed = true;
                    } else {
                        projected = true;
                    }
                }
                if transformed && !projected {
                    mask[fi] = true;
                    any = true;
                }
            }
            if any {
                let size = mesh.aabb().size();
                let extent = size.x.max(size.y).max(size.z);
                let box_scale = if extent.is_finite() && extent > 0.0 { extent } else { 1.0 };
                natural_fill_set(mesh, set, Some(&mask), size.len(), box_scale);
            }
        }
        for op in recipe.iter().filter(|op| op.set() == set) {
            let targets: Vec<usize> = refill.iter().copied().filter(|&fi| op.faces().matches(&mesh.faces[fi])).collect();
            if !targets.is_empty() {
                // A recorded op that no longer validates (cannot happen for ops recorded through
                // `apply_uv_op`) simply leaves its faces to the next entry / the export fallback.
                let _ = project_faces(mesh, op, &targets, false);
            }
        }
    }
}

/// The mesh exporters and renderers should read UVs from: `mesh` itself (borrowed, so output
/// stays byte-identical) unless it has recipe faces to refill or textured faces without UVs;
/// then a clone with [`apply_uv_recipe`] and [`natural_uv_fill`] applied.
pub fn uv_ready_mesh(mesh: &PolyMesh) -> Cow<'_, PolyMesh> {
    let recipe_gap = !mesh.uv_recipe.is_empty()
        && mesh.uv_recipe.iter().any(|op| {
            let set = op.set();
            mesh.faces.iter().any(|f| !face_has_uvs(f, set) && op.faces().matches(f))
        });
    if !recipe_gap && !needs_natural_uvs(mesh) {
        return Cow::Borrowed(mesh);
    }
    let mut m = mesh.clone();
    apply_uv_recipe(&mut m);
    natural_uv_fill(&mut m);
    Cow::Owned(m)
}

fn face_material<'a>(mesh: &'a PolyMesh, f: &Face) -> Option<&'a Material> {
    mesh.materials.get(f.mat_id as usize).or_else(|| mesh.materials.last())
}

fn needs_natural_uvs(mesh: &PolyMesh) -> bool {
    if !mesh.materials.iter().any(Material::is_textured) {
        return false;
    }
    mesh.faces.iter().any(|f| {
        face_material(mesh, f).is_some_and(|m| (0..=1u8).any(|s| m.uses_uv_set(s) && !face_has_uvs(f, s)))
    })
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NaturalKind {
    Tube,
    Sphere,
    Quads,
    Box,
}

fn natural_kind(f: &Face) -> NaturalKind {
    const TUBE: [&str; 5] = ["side", "bore", "profile", "loft", "thread"];
    if f.tags.iter().any(|t| TUBE.contains(&t.as_str())) {
        NaturalKind::Tube
    } else if f.has_tag("surface") {
        NaturalKind::Sphere
    } else if f.has_tag("tube") || f.has_tag("sweep") {
        NaturalKind::Quads
    } else {
        NaturalKind::Box
    }
}

/// Give textured faces that have no UVs in a set their material samples a natural projection,
/// chosen by face tag (the tags primitives and generators assign):
///
/// - `side`, `bore`, `profile`, `loft`, `thread` -> tube about the dominant axis of the
///   connected patch (the world axis its normals are most perpendicular to), centered on the
///   patch, one repeat around, square texels (`scale = 2 pi r`);
/// - `surface` (sphere, torus) -> sphere about `Z` centered on the patch;
/// - `tube`, `sweep` (tube/sweep walls) -> follow-quads strips;
/// - everything else (caps, `top`/`bottom`, box sides, untagged) -> box projection with one
///   repeat across the part's largest bounding-box dimension, so the default looks the same in
///   any unit (a 100 mm part and a 0.1 m part get identical UVs).
///
/// Nothing is recorded in the recipe. Untextured faces are never touched.
pub fn natural_uv_fill(mesh: &mut PolyMesh) {
    if !mesh.materials.iter().any(Material::is_textured) {
        return;
    }
    let size = mesh.aabb().size();
    let diag = size.len();
    let extent = size.x.max(size.y).max(size.z);
    let box_scale = if extent.is_finite() && extent > 0.0 { extent } else { 1.0 };
    for set in 0..=1u8 {
        natural_fill_set(mesh, set, None, diag, box_scale);
    }
}

/// [`natural_uv_fill`] for one UV set, optionally limited to the faces flagged in `only`.
fn natural_fill_set(mesh: &mut PolyMesh, set: u8, only: Option<&[bool]>, diag: f64, box_scale: f64) {
    {
        let todo: Vec<usize> = (0..mesh.faces.len())
            .filter(|&fi| {
                let f = &mesh.faces[fi];
                only.is_none_or(|mask| mask.get(fi).copied().unwrap_or(false))
                    && !face_has_uvs(f, set)
                    && face_material(mesh, f).is_some_and(|m| m.uses_uv_set(set))
            })
            .collect();
        if todo.is_empty() {
            return;
        }
        for kind in [NaturalKind::Tube, NaturalKind::Sphere, NaturalKind::Quads, NaturalKind::Box] {
            let group: Vec<usize> = todo.iter().copied().filter(|&fi| natural_kind(&mesh.faces[fi]) == kind).collect();
            if group.is_empty() {
                continue;
            }
            if kind == NaturalKind::Box {
                let op = UvOp::Box { scale: box_scale, fit: false, origin: None, set, faces: UvFaces::All };
                let _ = project_faces(mesh, &op, &group, false);
                continue;
            }
            for comp in connected_patches(mesh, &group) {
                let op = natural_patch_op(mesh, &comp, kind, set, diag, box_scale);
                let _ = project_faces(mesh, &op, &comp, false);
            }
        }
        // Anything a natural projection could not handle falls back to box projection.
        let rest: Vec<usize> = todo.into_iter().filter(|&fi| !face_has_uvs(&mesh.faces[fi], set)).collect();
        if !rest.is_empty() {
            let op = UvOp::Box { scale: box_scale, fit: false, origin: None, set, faces: UvFaces::All };
            let _ = project_faces(mesh, &op, &rest, false);
        }
    }
}

fn natural_patch_op(mesh: &PolyMesh, comp: &[usize], kind: NaturalKind, set: u8, diag: f64, box_scale: f64) -> UvOp {
    let mut bb = Aabb::empty();
    for &fi in comp {
        for &vi in &mesh.faces[fi].verts {
            bb.include(mesh.verts[vi]);
        }
    }
    let center = bb.center();
    let origin = Some(center.to_array());
    match kind {
        NaturalKind::Sphere => UvOp::Sphere { axis: 'z', origin, set, faces: UvFaces::All },
        NaturalKind::Quads => UvOp::Quads { set, faces: UvFaces::All },
        NaturalKind::Tube | NaturalKind::Box => {
            let mut w = [0.0f64; 3];
            for &fi in comp {
                let n = mesh.face_normal(fi) * mesh.face_area(fi);
                w[0] += n.x.abs();
                w[1] += n.y.abs();
                w[2] += n.z.abs();
            }
            // Axis = least normal weight; ties prefer z, then x.
            let axis = if w[2] <= w[0] && w[2] <= w[1] {
                'z'
            } else if w[0] <= w[1] {
                'x'
            } else {
                'y'
            };
            let (_, _, c) = axis_frame(axis);
            let mut r = 0.0f64;
            for &fi in comp {
                for &vi in &mesh.faces[fi].verts {
                    let q = mesh.verts[vi] - center;
                    r = r.max((q - c * q.dot(c)).len());
                }
            }
            if r <= 1e-9 * diag.max(1e-300) {
                UvOp::Box { scale: box_scale, fit: false, origin: None, set, faces: UvFaces::All }
            } else {
                UvOp::Tube { axis, scale: TAU * r, fit: false, origin, set, faces: UvFaces::All }
            }
        }
    }
}

/// Split `faces` into vertex-connected patches (each sorted, ordered by first face).
fn connected_patches(mesh: &PolyMesh, faces: &[usize]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..faces.len()).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut owner: HashMap<usize, usize> = HashMap::new();
    for (k, &fi) in faces.iter().enumerate() {
        for &vi in &mesh.faces[fi].verts {
            if let Some(&j) = owner.get(&vi) {
                let (a, b) = (find(&mut parent, k), find(&mut parent, j));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            } else {
                owner.insert(vi, k);
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut root_slot: HashMap<usize, usize> = HashMap::new();
    for (k, &fi) in faces.iter().enumerate() {
        let r = find(&mut parent, k);
        let slot = *root_slot.entry(r).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[slot].push(fi);
    }
    groups
}

// ---------------------------------------------------------------------------------------------
// Projection core
// ---------------------------------------------------------------------------------------------

fn axis_index(axis: char) -> Result<usize, String> {
    match axis.to_ascii_lowercase() {
        'x' => Ok(0),
        'y' => Ok(1),
        'z' => Ok(2),
        other => Err(format!("axis must be x, y or z (got '{other}')")),
    }
}

/// Right-handed frame `(e1, e2, c)` with `e1 x e2 = c` for a tube/sphere axis `c`.
fn axis_frame(axis: char) -> (Vec3, Vec3, Vec3) {
    match axis.to_ascii_lowercase() {
        'x' => (Vec3::Y, Vec3::Z, Vec3::X),
        'y' => (Vec3::Z, Vec3::X, Vec3::Y),
        _ => (Vec3::X, Vec3::Y, Vec3::Z),
    }
}

/// `(right, up)` of a planar projection along `axis` (viewed from +Z, -Y, +X respectively).
fn planar_frame(axis: char) -> (Vec3, Vec3) {
    match axis.to_ascii_lowercase() {
        'x' => (Vec3::Y, Vec3::Z),
        'y' => (Vec3::X, Vec3::Z),
        _ => (Vec3::X, Vec3::Y),
    }
}

/// `(right, up)` for a box-projected face with normal `n`: dominant axis, seen from outside.
fn box_frame(n: Vec3) -> (Vec3, Vec3) {
    let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
    if az >= ax && az >= ay {
        if n.z >= 0.0 { (Vec3::X, Vec3::Y) } else { (-Vec3::X, Vec3::Y) }
    } else if ax >= ay {
        if n.x >= 0.0 { (Vec3::Y, Vec3::Z) } else { (-Vec3::Y, Vec3::Z) }
    } else if n.y >= 0.0 {
        (-Vec3::X, Vec3::Z)
    } else {
        (Vec3::X, Vec3::Z)
    }
}

fn check_scale(scale: f64) -> Result<(), String> {
    if scale.is_finite() && scale > 0.0 {
        Ok(())
    } else {
        Err(format!("scale must be a positive finite number (got {scale})"))
    }
}

fn check_origin(origin: Option<[f64; 3]>) -> Result<Vec3, String> {
    match origin {
        Some(o) if o.iter().all(|c| c.is_finite()) => Ok(Vec3::from_array(o)),
        Some(o) => Err(format!("origin must be finite (got {o:?})")),
        None => Ok(Vec3::ZERO),
    }
}

/// Bounding-box range of `dir` (a signed world axis): `(min of p.dir, extent)`.
fn bbox_range(bb: &Aabb, dir: Vec3) -> (f64, f64) {
    let a = bb.min.dot(dir);
    let b = bb.max.dot(dir);
    (a.min(b), (a - b).abs())
}

/// Planar mapping of `p` onto `(right, up)`.
struct PlanarMap {
    fit: Option<Aabb>,
    origin: Vec3,
    scale: f64,
    eps: f64,
}

impl PlanarMap {
    fn uv(&self, p: Vec3, right: Vec3, up: Vec3) -> Result<[f64; 2], String> {
        if let Some(bb) = &self.fit {
            let (u0, du) = bbox_range(bb, right);
            let (v0, dv) = bbox_range(bb, up);
            if du <= self.eps || dv <= self.eps {
                return Err("fit=true needs a part with non-zero size along the projected axes".into());
            }
            let vmax = v0 + dv;
            Ok([(p.dot(right) - u0) / du / self.scale, (vmax - p.dot(up)) / dv / self.scale])
        } else {
            let q = p - self.origin;
            Ok([q.dot(right) / self.scale, -q.dot(up) / self.scale])
        }
    }
}

fn op_name(op: &UvOp) -> &'static str {
    match op {
        UvOp::Planar { .. } => "uv_planar",
        UvOp::Box { .. } => "uv_box",
        UvOp::Tube { .. } => "uv_tube",
        UvOp::Sphere { .. } => "uv_sphere",
        UvOp::Quads { .. } => "uv_quads",
        UvOp::Transform { .. } => "uv_transform",
    }
}

/// Validate and run `op` on `faces`. With `strict`, any degenerate selected face (fewer than 3
/// corners or zero area) is an error; otherwise such faces are skipped.
fn project_faces(mesh: &mut PolyMesh, op: &UvOp, faces: &[usize], strict: bool) -> Result<usize, String> {
    let name = op_name(op);
    let set = op.set();
    if set > 1 {
        return Err(format!("{name}: set must be 0 or 1 (got {set})"));
    }
    if let Some(&bad) = faces.iter().find(|&&fi| fi >= mesh.faces.len()) {
        return Err(format!("{name}: face index {bad} out of range"));
    }
    let bb = mesh.aabb();
    let diag = if bb.is_valid() { bb.size().len() } else { 0.0 };
    let eps = 1e-12 * diag.max(1e-300);
    let area_eps = 1e-12 * (diag * diag).max(1e-300);

    if let UvOp::Transform { tile, offset, rotate, .. } = op {
        if !tile.iter().all(|t| t.is_finite() && t.abs() > 1e-12) {
            return Err(format!("{name}: tile must be finite and non-zero (got {tile:?})"));
        }
        if !offset.iter().all(|o| o.is_finite()) || !rotate.is_finite() {
            return Err(format!("{name}: offset and rotate must be finite"));
        }
        return Ok(transform_faces(mesh, faces, set, *tile, *offset, *rotate));
    }

    // Validate parameters before looking at faces so bad input errors even on empty selections.
    match op {
        UvOp::Planar { axis, scale, origin, .. } | UvOp::Tube { axis, scale, origin, .. } => {
            axis_index(*axis).map_err(|e| format!("{name}: {e}"))?;
            check_scale(*scale).map_err(|e| format!("{name}: {e}"))?;
            check_origin(*origin).map_err(|e| format!("{name}: {e}"))?;
        }
        UvOp::Box { scale, origin, .. } => {
            check_scale(*scale).map_err(|e| format!("{name}: {e}"))?;
            check_origin(*origin).map_err(|e| format!("{name}: {e}"))?;
        }
        UvOp::Sphere { axis, origin, .. } => {
            axis_index(*axis).map_err(|e| format!("{name}: {e}"))?;
            check_origin(*origin).map_err(|e| format!("{name}: {e}"))?;
        }
        UvOp::Quads { .. } | UvOp::Transform { .. } => {}
    }
    let fit = matches!(op, UvOp::Planar { fit: true, .. } | UvOp::Box { fit: true, .. } | UvOp::Tube { fit: true, .. });
    if fit && (!bb.is_valid() || bb.size().len() <= 1e-300) {
        return Err(format!("{name}: fit=true needs a part with a non-zero bounding box"));
    }

    let mut live: Vec<usize> = Vec::with_capacity(faces.len());
    for &fi in faces {
        if mesh.faces[fi].verts.len() >= 3 && mesh.face_area(fi) > area_eps {
            live.push(fi);
        } else if strict {
            return Err(format!("{name}: face {fi} is degenerate (zero area); clean the mesh or narrow faces="));
        }
    }

    let results: FaceUvs = match op {
        UvOp::Planar { axis, scale, fit, origin, .. } => {
            let map = PlanarMap { fit: fit.then_some(bb), origin: check_origin(*origin)?, scale: *scale, eps };
            let (right, up) = planar_frame(*axis);
            per_face(mesh, &live, strict, |p, _| map.uv(p, right, up)).map_err(|e| format!("{name}: {e}"))?
        }
        UvOp::Box { scale, fit, origin, .. } => {
            let map = PlanarMap { fit: fit.then_some(bb), origin: check_origin(*origin)?, scale: *scale, eps };
            per_face(mesh, &live, strict, |p, n| {
                let (right, up) = box_frame(n);
                map.uv(p, right, up)
            })
            .map_err(|e| format!("{name}: {e}"))?
        }
        UvOp::Tube { axis, scale, fit, origin, .. } => {
            let (e1, e2, c) = axis_frame(*axis);
            let center = if *fit { bb.center() } else { check_origin(*origin)? };
            let vfit = if *fit {
                let (c0, dc) = bbox_range(&bb, c);
                if dc <= eps {
                    return Err(format!("{name}: fit=true needs a part with non-zero size along {axis}"));
                }
                Some((c0 + dc, dc))
            } else {
                None
            };
            let frame = AngularFrame { e1, e2, c, center, eps: 1e-9 * diag.max(1e-300) };
            let mut out = Vec::with_capacity(live.len());
            for &fi in &live {
                let pts: Vec<Vec3> = mesh.faces[fi].verts.iter().map(|&vi| mesh.verts[vi]).collect();
                let us = frame.seam_unwrapped_u(&pts);
                let uvs = pts
                    .iter()
                    .zip(us)
                    .map(|(&p, u)| {
                        let v = match vfit {
                            Some((cmax, dc)) => (cmax - p.dot(c)) / dc / scale,
                            None => -(p - center).dot(c) / scale,
                        };
                        [u, v]
                    })
                    .collect();
                out.push((fi, uvs));
            }
            out
        }
        UvOp::Sphere { axis, origin, .. } => {
            let (e1, e2, c) = axis_frame(*axis);
            let center = check_origin(*origin)?;
            let frame = AngularFrame { e1, e2, c, center, eps: 1e-9 * diag.max(1e-300) };
            let mut out = Vec::with_capacity(live.len());
            for &fi in &live {
                let pts: Vec<Vec3> = mesh.faces[fi].verts.iter().map(|&vi| mesh.verts[vi]).collect();
                let us = frame.seam_unwrapped_u(&pts);
                let uvs = pts
                    .iter()
                    .zip(us)
                    .map(|(&p, u)| {
                        let q = p - center;
                        let r = q.len();
                        let v = if r <= frame.eps { 0.5 } else { 0.5 - (q.dot(c) / r).clamp(-1.0, 1.0).asin() / PI };
                        [u, v]
                    })
                    .collect();
                out.push((fi, uvs));
            }
            out
        }
        UvOp::Quads { .. } => follow_quads(mesh, &live, strict).map_err(|e| format!("{name}: {e}"))?,
        UvOp::Transform { .. } => Vec::new(),
    };

    let n = results.len();
    for (fi, uvs) in results {
        let slot = uv_slot(&mut mesh.faces[fi], set);
        *slot = uvs.into_iter().map(|[u, v]| [u as f32, v as f32]).collect();
    }
    Ok(n)
}

/// Map every corner of every face in `faces` with `f(position, face normal)`.
fn per_face(
    mesh: &PolyMesh,
    faces: &[usize],
    strict: bool,
    f: impl Fn(Vec3, Vec3) -> Result<[f64; 2], String>,
) -> Result<FaceUvs, String> {
    let mut out = Vec::with_capacity(faces.len());
    for &fi in faces {
        let n = mesh.face_normal(fi);
        let uvs: Result<Vec<[f64; 2]>, String> = mesh.faces[fi].verts.iter().map(|&vi| f(mesh.verts[vi], n)).collect();
        match uvs {
            Ok(uvs) => out.push((fi, uvs)),
            Err(e) if strict => return Err(e),
            Err(_) => {}
        }
    }
    Ok(out)
}

struct AngularFrame {
    e1: Vec3,
    e2: Vec3,
    c: Vec3,
    center: Vec3,
    eps: f64,
}

impl AngularFrame {
    /// `Some(u)` in `[0, 1]` for a point off the axis, `None` on the axis (a pole).
    fn raw_u(&self, p: Vec3) -> Option<f64> {
        let q = p - self.center;
        let perp = q - self.c * q.dot(self.c);
        if perp.len() <= self.eps {
            return None;
        }
        Some(q.dot(self.e1).atan2(-q.dot(self.e2)) / TAU + 0.5)
    }

    /// Per-face seam handling: unwrap each corner's `u` to within 0.5 of the first non-pole
    /// corner; pole corners take the mean of the unwrapped non-pole corners.
    fn seam_unwrapped_u(&self, pts: &[Vec3]) -> Vec<f64> {
        let raw: Vec<Option<f64>> = pts.iter().map(|&p| self.raw_u(p)).collect();
        let Some(reference) = raw.iter().flatten().copied().next() else {
            return vec![0.5; pts.len()];
        };
        let unwrapped: Vec<Option<f64>> = raw
            .iter()
            .map(|u| {
                u.map(|mut u| {
                    if u - reference > 0.5 {
                        u -= 1.0;
                    } else if reference - u > 0.5 {
                        u += 1.0;
                    }
                    u
                })
            })
            .collect();
        let (sum, cnt) = unwrapped.iter().flatten().fold((0.0, 0usize), |(s, c), u| (s + u, c + 1));
        let mean = sum / cnt.max(1) as f64;
        unwrapped.into_iter().map(|u| u.unwrap_or(mean)).collect()
    }
}

fn transform_faces(mesh: &mut PolyMesh, faces: &[usize], set: u8, tile: [f64; 2], offset: [f64; 2], rotate_deg: f64) -> usize {
    let (s, c) = rotate_deg.to_radians().sin_cos();
    let mut n = 0;
    for &fi in faces {
        if !face_has_uvs(&mesh.faces[fi], set) {
            continue;
        }
        for uv in uv_slot(&mut mesh.faces[fi], set).iter_mut() {
            let (u, v) = (uv[0] as f64 * tile[0], uv[1] as f64 * tile[1]);
            // Same matrix as KHR_texture_transform (`R = [[cos, sin], [-sin, cos]]`), so
            // `uv_transform(...)` and `mat(tile=, offset=, rotate=)` give the same picture.
            let (ru, rv) = (u * c + v * s, v * c - u * s);
            *uv = [(ru + offset[0]) as f32, (rv + offset[1]) as f32];
        }
        n += 1;
    }
    n
}

// ---------------------------------------------------------------------------------------------
// Follow Active Quads
// ---------------------------------------------------------------------------------------------

/// Planar projection along the face's own normal, `up` = world Z projected into the face plane
/// (world Y for faces looking along Z), 1 repeat per model unit.
fn own_normal_uvs(mesh: &PolyMesh, fi: usize) -> Vec<[f64; 2]> {
    let n = mesh.face_normal(fi);
    let world_up = if n.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
    let up = (world_up - n * world_up.dot(n)).normalized();
    let right = (-n).cross(up);
    mesh.faces[fi]
        .verts
        .iter()
        .map(|&vi| {
            let p = mesh.verts[vi];
            [p.dot(right), -p.dot(up)]
        })
        .collect()
}

fn follow_quads(mesh: &PolyMesh, faces: &[usize], strict: bool) -> Result<FaceUvs, String> {
    let mut out: FaceUvs = Vec::with_capacity(faces.len());
    let quads: Vec<usize> = faces.iter().copied().filter(|&fi| mesh.faces[fi].verts.len() == 4).collect();
    for &fi in faces {
        if mesh.faces[fi].verts.len() != 4 {
            out.push((fi, own_normal_uvs(mesh, fi)));
        }
    }
    if quads.is_empty() {
        return Ok(out);
    }

    // Edge ids and edge rings (opposite quad edges belong to one loop of parallel edges).
    let mut edge_id: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edge_len: Vec<f64> = Vec::new();
    let mut edge_quads: Vec<Vec<usize>> = Vec::new();
    let mut quad_edges: Vec<[usize; 4]> = Vec::with_capacity(quads.len());
    for (qi, &fi) in quads.iter().enumerate() {
        let v = &mesh.faces[fi].verts;
        let mut ids = [0usize; 4];
        for k in 0..4 {
            let (a, b) = (v[k], v[(k + 1) % 4]);
            let key = edge_key(a, b);
            let id = *edge_id.entry(key).or_insert_with(|| {
                edge_len.push((mesh.verts[a] - mesh.verts[b]).len());
                edge_quads.push(Vec::new());
                edge_len.len() - 1
            });
            edge_quads[id].push(qi);
            ids[k] = id;
        }
        quad_edges.push(ids);
    }
    let mut parent: Vec<usize> = (0..edge_len.len()).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for ids in &quad_edges {
        for (a, b) in [(ids[0], ids[2]), (ids[1], ids[3])] {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut ring_sum = vec![0.0f64; edge_len.len()];
    let mut ring_cnt = vec![0usize; edge_len.len()];
    for (e, &len) in edge_len.iter().enumerate() {
        let r = find(&mut parent, e);
        ring_sum[r] += len;
        ring_cnt[r] += 1;
    }
    let ring_len: Vec<f64> = (0..edge_len.len())
        .map(|e| {
            let r = find(&mut parent, e);
            ring_sum[r] / ring_cnt[r].max(1) as f64
        })
        .collect();
    let min_len = 1e-12 * mesh.aabb().size().len().max(1e-300);

    let mut uv: Vec<Option<[[f64; 2]; 4]>> = vec![None; quads.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for seed in 0..quads.len() {
        if uv[seed].is_some() {
            continue;
        }
        let fi = quads[seed];
        let v = &mesh.faces[fi].verts;
        // Start corner: edge k0->k0+1 most horizontal (least world-Z change), preferring the
        // corner whose next edge rises so the strip reads upright.
        let mut best = (i64::MAX, 1u8, 0usize);
        for k in 0..4 {
            let d = mesh.verts[v[(k + 1) % 4]] - mesh.verts[v[k]];
            let up_next = (mesh.verts[v[(k + 2) % 4]] - mesh.verts[v[(k + 1) % 4]]).z;
            let tilt = (d.z.abs() / d.len().max(1e-300) * 1e6).round() as i64;
            let key = (tilt, u8::from(up_next < 0.0), k);
            if key < best {
                best = key;
            }
        }
        let k0 = best.2;
        let lu = ring_len[quad_edges[seed][k0]];
        let lv = ring_len[quad_edges[seed][(k0 + 1) % 4]];
        if lu <= min_len || lv <= min_len {
            if strict {
                return Err(format!("face {fi} has a zero-length edge"));
            }
            continue;
        }
        let mut c = [[0.0; 2]; 4];
        c[k0] = [0.0, 0.0];
        c[(k0 + 1) % 4] = [lu, 0.0];
        c[(k0 + 2) % 4] = [lu, -lv];
        c[(k0 + 3) % 4] = [0.0, -lv];
        uv[seed] = Some(c);
        let mut component = vec![seed];
        queue.push_back(seed);
        while let Some(qi) = queue.pop_front() {
            let Some(cu) = uv[qi] else { continue };
            let fv = &mesh.faces[quads[qi]].verts;
            for k in 0..4 {
                let (a, b) = (fv[k], fv[(k + 1) % 4]);
                let inc = &edge_quads[quad_edges[qi][k]];
                if inc.len() != 2 {
                    continue;
                }
                let Some(&gi) = inc.iter().find(|&&g| g != qi) else { continue };
                if uv[gi].is_some() {
                    continue;
                }
                let gv = &mesh.faces[quads[gi]].verts;
                // Neighbour must run the shared edge the other way (consistent winding).
                let Some(m) = (0..4).find(|&m| gv[m] == b && gv[(m + 1) % 4] == a) else { continue };
                let (ua, ub) = (cu[k], cu[(k + 1) % 4]);
                let (up_, uq) = (cu[(k + 2) % 4], cu[(k + 3) % 4]);
                let across = ring_len[quad_edges[gi][(m + 1) % 4]];
                let dir = |from: [f64; 2], to: [f64; 2]| -> Option<[f64; 2]> {
                    let d = [to[0] - from[0], to[1] - from[1]];
                    let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
                    (l > min_len).then(|| [d[0] / l, d[1] / l])
                };
                let (Some(da), Some(db)) = (dir(uq, ua), dir(up_, ub)) else { continue };
                if across <= min_len {
                    continue;
                }
                let mut g = [[0.0; 2]; 4];
                g[m] = ub;
                g[(m + 1) % 4] = ua;
                g[(m + 2) % 4] = [ua[0] + da[0] * across, ua[1] + da[1] * across];
                g[(m + 3) % 4] = [ub[0] + db[0] * across, ub[1] + db[1] * across];
                uv[gi] = Some(g);
                component.push(gi);
                queue.push_back(gi);
            }
        }
        // Shift each strip so its UVs start at (0, 0).
        let (mut mu, mut mv) = (f64::INFINITY, f64::INFINITY);
        for &qi in &component {
            if let Some(c) = &uv[qi] {
                for p in c {
                    mu = mu.min(p[0]);
                    mv = mv.min(p[1]);
                }
            }
        }
        for &qi in &component {
            if let Some(c) = &mut uv[qi] {
                for p in c.iter_mut() {
                    p[0] -= mu;
                    p[1] -= mv;
                }
            }
        }
    }
    for (qi, c) in uv.into_iter().enumerate() {
        if let Some(c) = c {
            out.push((quads[qi], c.to_vec()));
        }
    }
    out.sort_by_key(|(fi, _)| *fi);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::{make_box, make_cylinder, make_sphere};

    fn face_by_tag(m: &PolyMesh, tag: &str) -> usize {
        m.faces.iter().position(|f| f.has_tag(tag)).expect("tag")
    }

    fn uv_at(m: &PolyMesh, fi: usize, p: [f64; 3]) -> [f32; 2] {
        let f = &m.faces[fi];
        let k = f
            .verts
            .iter()
            .position(|&vi| (m.verts[vi] - Vec3::from_array(p)).len() < 1e-9)
            .expect("corner");
        f.uvs[k]
    }

    #[test]
    fn box_projection_exact_on_known_faces() {
        let mut m = make_box(2.0, 2.0, 2.0, 1);
        apply_uv_op(&mut m, UvOp::Box { scale: 1.0, fit: false, origin: None, set: 0, faces: UvFaces::All }).expect("box");
        let top = face_by_tag(&m, "top");
        assert_eq!(uv_at(&m, top, [1.0, 1.0, 1.0]), [1.0, -1.0]);
        let front = face_by_tag(&m, "front");
        assert_eq!(uv_at(&m, front, [1.0, -1.0, 1.0]), [1.0, -1.0]);
        assert_eq!(m.uv_recipe.len(), 1);
    }

    #[test]
    fn seam_unwrap_and_poles() {
        let mut c = make_cylinder(1.0, 2.0, 32, 1);
        apply_uv_op(&mut c, UvOp::Tube { axis: 'z', scale: 1.0, fit: false, origin: None, set: 0, faces: UvFaces::Tag("side".into()) }).expect("tube");
        let mut s = make_sphere(1.0, 24, 12, 1);
        apply_uv_op(&mut s, UvOp::Sphere { axis: 'z', origin: None, set: 0, faces: UvFaces::All }).expect("sphere");
        for m in [&c, &s] {
            for f in m.faces.iter().filter(|f| !f.uvs.is_empty()) {
                let (lo, hi) = f.uvs.iter().fold((f32::MAX, f32::MIN), |(a, b), uv| (a.min(uv[0]), b.max(uv[0])));
                assert!(hi - lo <= 0.5, "face spans {lo}..{hi}");
            }
        }
    }
}
