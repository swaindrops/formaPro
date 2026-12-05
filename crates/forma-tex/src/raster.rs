//! UV-space rasterizer: turns a mesh and one of its UV sets into a per-texel G-buffer.
//!
//! Texels are sampled at their centers. Polygonal faces are split with the mesh's own
//! triangulation. When UV charts overlap, the lowest face index wins and the overlap is
//! counted. Shading normals follow the exporter (`smooth_angle_deg`, weighted corner
//! normals). UVs use the glTF convention: `u` right, `v` down, origin at the image top-left.

use crate::core_bridge::face_uvs;
use forma_core::math::Vec3;
use forma_core::PolyMesh;
use std::collections::HashMap;

/// Largest supported texture edge in texels.
pub const MAX_RESOLUTION: u32 = 16384;

/// One texel of the G-buffer. Only meaningful when `covered` is true.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Texel {
    pub covered: bool,
    /// Index into `mesh.faces`.
    pub face: u32,
    /// Corner indices (into the face's `verts`) of the triangle that covers the texel.
    pub corners: [u16; 3],
    /// Barycentric weights of the three `corners`, summing to 1.
    pub bary: [f32; 3],
    /// Object-space surface position.
    pub position: Vec3,
    /// Unit shading normal (smooth or flat as the exporter would write it).
    pub normal: [f32; 3],
    /// Unit tangent along +U, orthogonal to `normal`, with handedness in `w` (+1 or -1).
    /// The bitangent is `cross(normal, tangent.xyz) * w` and points up the image (-V), which
    /// matches glTF's normal texture convention (+Y up).
    pub tangent: [f32; 4],
}

impl Texel {
    const EMPTY: Self = Self {
        covered: false,
        face: 0,
        corners: [0; 3],
        bary: [0.0; 3],
        position: Vec3::ZERO,
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };

    #[inline]
    pub fn normal_vec(&self) -> Vec3 {
        Vec3::new(f64::from(self.normal[0]), f64::from(self.normal[1]), f64::from(self.normal[2]))
    }

    #[inline]
    pub fn tangent_vec(&self) -> Vec3 {
        Vec3::new(f64::from(self.tangent[0]), f64::from(self.tangent[1]), f64::from(self.tangent[2]))
    }

    #[inline]
    pub fn bitangent_vec(&self) -> Vec3 {
        self.normal_vec().cross(self.tangent_vec()) * f64::from(self.tangent[3])
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RasterStats {
    /// Texels covered by at least one triangle.
    pub covered: usize,
    /// Texels claimed by more than one face (overlapping UV charts). Shared chart edges do
    /// not count.
    pub overlap_texels: usize,
    pub faces_rasterized: usize,
    /// Faces without one UV per corner in the chosen set.
    pub faces_without_uvs: usize,
    /// Faces skipped for invalid data: fewer than three corners, non-finite positions or
    /// UVs, or more than 65535 corners.
    pub faces_invalid: usize,
    /// Triangles with zero area in UV space.
    pub degenerate_uv_tris: usize,
}

/// Per-texel surface attributes of a mesh over one UV set.
#[derive(Debug, Clone)]
pub struct GBuffer {
    pub width: u32,
    pub height: u32,
    pub uv_set: u8,
    /// Row-major from the top-left, `width * height` entries.
    pub texels: Vec<Texel>,
    /// Unit geometric normal per mesh face (zero for degenerate faces).
    pub face_normals: Vec<Vec3>,
    pub stats: RasterStats,
}

impl GBuffer {
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> Option<&Texel> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.texels.get(y as usize * self.width as usize + x as usize)
    }

    /// One flag per texel, true where a triangle covers the texel center.
    pub fn coverage(&self) -> Vec<bool> {
        self.texels.iter().map(|t| t.covered).collect()
    }

    /// Geometric normal of the face under `texel`, falling back to its shading normal.
    #[inline]
    pub fn geometric_normal(&self, texel: &Texel) -> Vec3 {
        match self.face_normals.get(texel.face as usize) {
            Some(n) if n.len_sq() > 0.25 => *n,
            _ => texel.normal_vec(),
        }
    }
}

#[inline]
fn to_f32(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// Any unit vector perpendicular to `n`.
pub(crate) fn any_perpendicular(n: Vec3) -> Vec3 {
    let axis = if n.x.abs() <= n.y.abs() && n.x.abs() <= n.z.abs() {
        Vec3::X
    } else if n.y.abs() <= n.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let t = axis - n * n.dot(axis);
    if t.len_sq() > 1e-18 {
        t.normalized()
    } else {
        Vec3::X
    }
}

/// Per-corner tangents `[x, y, z, w]` for every face, MikkTSpace-style: triangle tangents
/// are accumulated (angle-weighted) over corners that share vertex, shading normal and UV,
/// then Gram-Schmidt orthogonalized against the corner normal.
///
/// Faces without UVs in `uv_set` get an arbitrary frame. When `forma-core` gains
/// `tangent.rs` (Phase 4) this should delegate to it so bake and export agree exactly.
pub fn corner_tangents(mesh: &PolyMesh, uv_set: u8, corner_normals: &[Vec<Vec3>]) -> Vec<Vec<[f64; 4]>> {
    type Key = (usize, [i32; 3], [u32; 2]);
    let nv = mesh.verts.len();
    let mut groups: HashMap<Key, usize> = HashMap::new();
    let mut acc: Vec<(Vec3, Vec3)> = Vec::new();
    let mut corner_group: Vec<Vec<Option<usize>>> = Vec::with_capacity(mesh.faces.len());

    for (fi, face) in mesh.faces.iter().enumerate() {
        let k = face.verts.len();
        let mut slots = vec![None; k];
        let uvs = face_uvs(face, uv_set);
        let cn = corner_normals.get(fi);
        let valid = face.verts.iter().all(|&v| v < nv);
        if let (Some(uvs), Some(cn), true) = (uvs, cn, valid) {
            if cn.len() == k {
                for (ci, slot) in slots.iter_mut().enumerate() {
                    let n = cn[ci];
                    let q = |x: f64| (x * 10_000.0).round() as i32;
                    let key: Key = (
                        face.verts[ci],
                        [q(n.x), q(n.y), q(n.z)],
                        [uvs[ci][0].to_bits(), uvs[ci][1].to_bits()],
                    );
                    let next = acc.len();
                    let gi = *groups.entry(key).or_insert(next);
                    if gi == next {
                        acc.push((Vec3::ZERO, Vec3::ZERO));
                    }
                    *slot = Some(gi);
                }
                for tri in mesh.triangulate_face_corners(fi) {
                    let p = [mesh.verts[face.verts[tri[0]]], mesh.verts[face.verts[tri[1]]], mesh.verts[face.verts[tri[2]]]];
                    let uv = [uvs[tri[0]], uvs[tri[1]], uvs[tri[2]]];
                    let dp1 = p[1] - p[0];
                    let dp2 = p[2] - p[0];
                    let du1 = f64::from(uv[1][0]) - f64::from(uv[0][0]);
                    let du2 = f64::from(uv[2][0]) - f64::from(uv[0][0]);
                    // Image-up is -v, so the bitangent follows v' = 1 - v.
                    let dv1 = f64::from(uv[0][1]) - f64::from(uv[1][1]);
                    let dv2 = f64::from(uv[0][1]) - f64::from(uv[2][1]);
                    let det = du1 * dv2 - du2 * dv1;
                    if !det.is_finite() || det.abs() < 1e-20 {
                        continue;
                    }
                    let t = (dp1 * dv2 - dp2 * dv1) / det;
                    let b = (dp2 * du1 - dp1 * du2) / det;
                    if !t.is_finite() || !b.is_finite() || t.len_sq() < 1e-30 || b.len_sq() < 1e-30 {
                        continue;
                    }
                    let (t, b) = (t.normalized(), b.normalized());
                    for c in 0..3 {
                        let e1 = (p[(c + 1) % 3] - p[c]).normalized();
                        let e2 = (p[(c + 2) % 3] - p[c]).normalized();
                        let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                        if let Some(gi) = slots[tri[c]] {
                            acc[gi].0 += t * angle;
                            acc[gi].1 += b * angle;
                        }
                    }
                }
            }
        }
        corner_group.push(slots);
    }

    mesh.faces
        .iter()
        .enumerate()
        .map(|(fi, face)| {
            (0..face.verts.len())
                .map(|ci| {
                    let n = corner_normals
                        .get(fi)
                        .and_then(|cn| cn.get(ci))
                        .copied()
                        .filter(|n| n.is_finite() && n.len_sq() > 1e-18)
                        .map_or(Vec3::Z, Vec3::normalized);
                    let (t_acc, b_acc) = corner_group[fi][ci].map_or((Vec3::ZERO, Vec3::ZERO), |gi| acc[gi]);
                    let t = t_acc - n * n.dot(t_acc);
                    let t = if t.is_finite() && t.len_sq() > 1e-18 {
                        t.normalized()
                    } else {
                        any_perpendicular(n)
                    };
                    let w = if n.cross(t).dot(b_acc) < 0.0 { -1.0 } else { 1.0 };
                    [t.x, t.y, t.z, w]
                })
                .collect()
        })
        .collect()
}

/// Rasterize `mesh` into a `width` x `height` G-buffer over UV set `uv_set` (0 or 1).
///
/// Faces without UVs in that set are skipped and counted. UVs outside `0..=1` are clipped
/// (only the base tile is baked). Never panics on degenerate triangles or zero-area UVs.
///
/// A mesh whose faces reference vertices that do not exist is rejected with an error.
pub fn rasterize(mesh: &PolyMesh, uv_set: u8, width: u32, height: u32) -> Result<GBuffer, String> {
    if uv_set > 1 {
        return Err(format!("uv set must be 0 or 1, got {uv_set}"));
    }
    if width == 0 || height == 0 || width > MAX_RESOLUTION || height > MAX_RESOLUTION {
        return Err(format!(
            "texture size must be between 1 and {MAX_RESOLUTION}, got {width}x{height}"
        ));
    }
    let nv = mesh.verts.len();
    if let Some(fi) = mesh.faces.iter().position(|f| f.verts.iter().any(|&v| v >= nv)) {
        return Err(format!("invalid mesh: face {fi} references a vertex that does not exist"));
    }
    let (w, h) = (width as usize, height as usize);
    let mut texels = vec![Texel::EMPTY; w * h];
    let mut stats = RasterStats::default();
    // Texel center lies strictly inside its triangle (not on a shared chart edge).
    let mut interior = vec![false; w * h];
    let mut overlapped = vec![false; w * h];
    const INTERIOR: f64 = 1e-4;

    let corner_normals = mesh.compute_corner_normals();
    let tangents = corner_tangents(mesh, uv_set, &corner_normals);
    let face_normals: Vec<Vec3> = mesh
        .faces
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            if f.verts.len() >= 3 && f.verts.iter().all(|&v| v < nv) {
                let n = mesh.face_normal(fi);
                if n.is_finite() { n } else { Vec3::ZERO }
            } else {
                Vec3::ZERO
            }
        })
        .collect();

    for (fi, face) in mesh.faces.iter().enumerate() {
        let Some(uvs) = face_uvs(face, uv_set) else {
            stats.faces_without_uvs += 1;
            continue;
        };
        let k = face.verts.len();
        if k < 3
            || k > usize::from(u16::MAX)
            || face.verts.iter().any(|&v| v >= nv || !mesh.verts[v].is_finite())
            || uvs.iter().any(|uv| !uv[0].is_finite() || !uv[1].is_finite())
        {
            stats.faces_invalid += 1;
            continue;
        }
        stats.faces_rasterized += 1;
        let cn = &corner_normals[fi];
        let ct = &tangents[fi];
        let flat = face_normals[fi];

        for tri in mesh.triangulate_face_corners(fi) {
            if tri.iter().any(|&c| c >= k) {
                continue;
            }
            // Texel-space corner coordinates.
            let px = tri.map(|c| f64::from(uvs[c][0]) * f64::from(width));
            let py = tri.map(|c| f64::from(uvs[c][1]) * f64::from(height));
            let area = (px[1] - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (py[1] - py[0]);
            if !area.is_finite() || area.abs() < 1e-12 {
                stats.degenerate_uv_tris += 1;
                continue;
            }
            let min_x = px[0].min(px[1]).min(px[2]);
            let max_x = px[0].max(px[1]).max(px[2]);
            let min_y = py[0].min(py[1]).min(py[2]);
            let max_y = py[0].max(py[1]).max(py[2]);
            if max_x < 0.0 || max_y < 0.0 || min_x > f64::from(width) || min_y > f64::from(height) {
                continue;
            }
            // Texel centers are at integer + 0.5.
            let x0 = (min_x - 0.5).ceil().clamp(0.0, f64::from(width - 1)) as usize;
            let x1 = (max_x - 0.5).floor().clamp(-1.0, f64::from(width - 1));
            let y0 = (min_y - 0.5).ceil().clamp(0.0, f64::from(height - 1)) as usize;
            let y1 = (max_y - 0.5).floor().clamp(-1.0, f64::from(height - 1));
            if x1 < 0.0 || y1 < 0.0 {
                continue;
            }
            let (x1, y1) = (x1 as usize, y1 as usize);

            let pos = tri.map(|c| mesh.verts[face.verts[c]]);
            let nrm = tri.map(|c| cn.get(c).copied().unwrap_or(flat));
            let tan = tri.map(|c| ct.get(c).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]));
            let inv_area = 1.0 / area;

            for y in y0..=y1 {
                let cy = y as f64 + 0.5;
                for x in x0..=x1 {
                    let cx = x as f64 + 0.5;
                    let b0 = ((px[1] - cx) * (py[2] - cy) - (px[2] - cx) * (py[1] - cy)) * inv_area;
                    let b1 = ((px[2] - cx) * (py[0] - cy) - (px[0] - cx) * (py[2] - cy)) * inv_area;
                    let b2 = 1.0 - b0 - b1;
                    const EDGE_EPS: f64 = 1e-9;
                    if b0 < -EDGE_EPS || b1 < -EDGE_EPS || b2 < -EDGE_EPS {
                        continue;
                    }
                    let texel = &mut texels[y * w + x];
                    if texel.covered {
                        // Lowest face index wins: faces are visited in increasing order.
                        if texel.face as usize != fi
                            && b0.min(b1).min(b2) > INTERIOR
                            && interior[y * w + x]
                            && !overlapped[y * w + x]
                        {
                            overlapped[y * w + x] = true;
                            stats.overlap_texels += 1;
                        }
                        continue;
                    }
                    interior[y * w + x] = b0.min(b1).min(b2) > INTERIOR;
                    let b = normalize_bary([b0, b1, b2]);
                    let position = pos[0] * b[0] + pos[1] * b[1] + pos[2] * b[2];
                    let n_acc = nrm[0] * b[0] + nrm[1] * b[1] + nrm[2] * b[2];
                    let n = if n_acc.is_finite() && n_acc.len_sq() > 1e-18 {
                        n_acc.normalized()
                    } else if flat.len_sq() > 0.25 {
                        flat
                    } else {
                        Vec3::Z
                    };
                    let t_acc = Vec3::new(
                        tan[0][0] * b[0] + tan[1][0] * b[1] + tan[2][0] * b[2],
                        tan[0][1] * b[0] + tan[1][1] * b[1] + tan[2][1] * b[2],
                        tan[0][2] * b[0] + tan[1][2] * b[1] + tan[2][2] * b[2],
                    );
                    let t = t_acc - n * n.dot(t_acc);
                    let t = if t.is_finite() && t.len_sq() > 1e-18 {
                        t.normalized()
                    } else {
                        any_perpendicular(n)
                    };
                    let sign = if tan[0][3] + tan[1][3] + tan[2][3] < 0.0 { -1.0 } else { 1.0 };
                    *texel = Texel {
                        covered: true,
                        face: fi as u32,
                        corners: [tri[0] as u16, tri[1] as u16, tri[2] as u16],
                        bary: [b[0] as f32, b[1] as f32, b[2] as f32],
                        position,
                        normal: to_f32(n),
                        tangent: [t.x as f32, t.y as f32, t.z as f32, sign],
                    };
                    stats.covered += 1;
                }
            }
        }
    }

    Ok(GBuffer {
        width,
        height,
        uv_set,
        texels,
        face_normals,
        stats,
    })
}

#[inline]
fn normalize_bary(b: [f64; 3]) -> [f64; 3] {
    let c = [b[0].max(0.0), b[1].max(0.0), b[2].max(0.0)];
    let s = c[0] + c[1] + c[2];
    if s > 0.0 {
        [c[0] / s, c[1] / s, c[2] / s]
    } else {
        [1.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::primitives::{make_box, make_sphere};

    /// Unit quad in the XY plane facing +Z whose UVs fill `[u0, u1] x [0, 1]`, image-upright
    /// (+Y maps to the image top).
    fn quad(u0: f32, u1: f32) -> PolyMesh {
        let mut m = PolyMesh::new();
        let v: Vec<usize> = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .iter()
            .map(|&(x, y)| m.add_vert(Vec3::new(x, y, 0.0)))
            .collect();
        let f = m.add_face(v, 0, None);
        m.faces[f].uvs = vec![[u0, 1.0], [u1, 1.0], [u1, 0.0], [u0, 0.0]];
        m
    }

    #[test]
    fn unit_quad_covers_every_texel_exactly() {
        for (w, h) in [(16u32, 16u32), (13, 7), (1, 1), (64, 3)] {
            let gb = rasterize(&quad(0.0, 1.0), 0, w, h).expect("raster");
            assert_eq!(gb.stats.covered, (w * h) as usize, "{w}x{h}");
            assert!(gb.texels.iter().all(|t| t.covered));
            assert_eq!(gb.stats.overlap_texels, 0);
            assert_eq!(gb.stats.faces_rasterized, 1);
            assert_eq!(gb.coverage().len(), (w * h) as usize);
        }
        // Half the atlas: exactly half the texels.
        let gb = rasterize(&quad(0.0, 0.5), 0, 16, 16).expect("raster");
        assert_eq!(gb.stats.covered, 128);
        assert!(gb.get(7, 3).is_some_and(|t| t.covered));
        assert!(gb.get(8, 3).is_some_and(|t| !t.covered));
        assert!(gb.get(16, 0).is_none());
    }

    #[test]
    fn positions_barycentrics_normals_and_tangents_are_correct() {
        let mesh = quad(0.0, 1.0);
        let (w, h) = (8u32, 4u32);
        let gb = rasterize(&mesh, 0, w, h).expect("raster");
        for y in 0..h {
            for x in 0..w {
                let t = gb.get(x, y).expect("texel");
                let u = (f64::from(x) + 0.5) / f64::from(w);
                let v = (f64::from(y) + 0.5) / f64::from(h);
                // u runs along +X, image-down (v) along -Y.
                assert!((t.position.x - u).abs() < 1e-9, "x at {x},{y}");
                assert!((t.position.y - (1.0 - v)).abs() < 1e-9, "y at {x},{y}");
                assert!(t.position.z.abs() < 1e-12);
                let bsum: f32 = t.bary.iter().sum();
                assert!((bsum - 1.0).abs() < 1e-6 && t.bary.iter().all(|b| (0.0..=1.0).contains(b)));
                // Rebuild the position from the stored corners and weights.
                let face = &mesh.faces[t.face as usize];
                let mut p = Vec3::ZERO;
                for k in 0..3 {
                    p += mesh.verts[face.verts[usize::from(t.corners[k])]] * f64::from(t.bary[k]);
                }
                assert!((p - t.position).len() < 1e-6);
                assert_eq!(t.normal, [0.0, 0.0, 1.0]);
                assert!((t.tangent_vec() - Vec3::X).len() < 1e-6, "tangent {:?}", t.tangent);
                assert!((t.bitangent_vec() - Vec3::Y).len() < 1e-6, "bitangent");
                assert_eq!(t.tangent[3], 1.0);
                assert!((gb.geometric_normal(t) - Vec3::Z).len() < 1e-12);
            }
        }
    }

    #[test]
    fn mirrored_uvs_flip_the_tangent_handedness() {
        let mut mesh = quad(0.0, 1.0);
        for uv in &mut mesh.faces[0].uvs {
            uv[0] = 1.0 - uv[0];
        }
        let gb = rasterize(&mesh, 0, 8, 8).expect("raster");
        let t = gb.get(3, 3).expect("texel");
        assert!((t.tangent_vec() + Vec3::X).len() < 1e-6);
        assert_eq!(t.tangent[3], -1.0);
        // The bitangent still points up the image, which is still +Y here.
        assert!((t.bitangent_vec() - Vec3::Y).len() < 1e-6);
    }

    #[test]
    fn overlapping_charts_resolve_to_the_lowest_face_and_are_counted() {
        let mut mesh = quad(0.0, 1.0);
        // A second quad one unit higher with the same UVs.
        let v: Vec<usize> = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .iter()
            .map(|&(x, y)| mesh.add_vert(Vec3::new(x, y, 1.0)))
            .collect();
        let f = mesh.add_face(v, 0, None);
        mesh.faces[f].uvs = mesh.faces[0].uvs.clone();
        let gb = rasterize(&mesh, 0, 16, 16).expect("raster");
        assert_eq!(gb.stats.covered, 256);
        assert!(gb.texels.iter().all(|t| t.face == 0 && t.position.z == 0.0));
        // Texel centers on the quad's diagonal sit on a triangle edge and are not counted.
        assert!(gb.stats.overlap_texels >= 240 && gb.stats.overlap_texels <= 256, "{}", gb.stats.overlap_texels);
        // Two triangles of one face never count as an overlap.
        assert_eq!(rasterize(&quad(0.0, 1.0), 0, 16, 16).expect("raster").stats.overlap_texels, 0);
    }

    #[test]
    fn degenerate_input_is_skipped_without_panicking() {
        let mut mesh = quad(0.0, 1.0);
        let a = mesh.add_vert(Vec3::new(2.0, 0.0, 0.0));
        let b = mesh.add_vert(Vec3::new(3.0, 0.0, 0.0));
        let c = mesh.add_vert(Vec3::new(4.0, 0.0, 0.0));
        let d = mesh.add_vert(Vec3::new(f64::NAN, 0.0, 0.0));
        // Zero-area UVs.
        let f = mesh.add_face(vec![a, b, 0], 0, None);
        mesh.faces[f].uvs = vec![[0.5, 0.5]; 3];
        // Collinear in UV space.
        let f = mesh.add_face(vec![a, b, 1], 0, None);
        mesh.faces[f].uvs = vec![[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]];
        // Zero-area 3D triangle with valid UVs (outside the quad's texels is not required).
        let f = mesh.add_face(vec![a, b, c], 0, None);
        mesh.faces[f].uvs = vec![[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]];
        // NaN UV, NaN position, wrong UV count, two-vertex face, no UVs.
        let f = mesh.add_face(vec![a, b, 2], 0, None);
        mesh.faces[f].uvs = vec![[f32::NAN, 0.0], [0.2, 0.0], [0.0, 0.2]];
        let f = mesh.add_face(vec![a, b, d], 0, None);
        mesh.faces[f].uvs = vec![[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]];
        let f = mesh.add_face(vec![a, b, 3], 0, None);
        mesh.faces[f].uvs = vec![[0.0, 0.0]];
        let f = mesh.add_face(vec![a, b], 0, None);
        mesh.faces[f].uvs = vec![[0.0, 0.0], [1.0, 1.0]];
        mesh.add_face(vec![a, b, 3], 0, None);
        // Far outside the unit square and absurdly large.
        let f = mesh.add_face(vec![a, b, 3], 0, None);
        mesh.faces[f].uvs = vec![[5.0, 5.0], [6.0, 5.0], [5.0, 6.0]];
        let f = mesh.add_face(vec![a, b, 3], 0, None);
        mesh.faces[f].uvs = vec![[-1e30, -1e30], [1e30, -1e30], [0.0, 1e30]];

        let gb = rasterize(&mesh, 0, 16, 16).expect("raster");
        assert_eq!(gb.stats.covered, 256);
        assert!(gb.stats.degenerate_uv_tris >= 2);
        assert_eq!(gb.stats.faces_invalid, 3);
        assert_eq!(gb.stats.faces_without_uvs, 2);
        for t in &gb.texels {
            assert!(t.position.is_finite());
            assert!(t.normal.iter().chain(t.tangent.iter()).all(|c| c.is_finite()));
            assert!((t.normal_vec().len() - 1.0).abs() < 1e-5);
            assert!((t.tangent_vec().len() - 1.0).abs() < 1e-5);
        }
        let empty = rasterize(&PolyMesh::new(), 0, 4, 4).expect("empty");
        assert_eq!(empty.stats.covered, 0);

        // A face that references a missing vertex is an error, not a panic.
        let f = mesh.add_face(vec![a, b, 999], 0, None);
        mesh.faces[f].uvs = vec![[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]];
        assert!(rasterize(&mesh, 0, 16, 16).is_err());
    }

    #[test]
    fn rejects_bad_sizes_and_uv_sets() {
        let mesh = quad(0.0, 1.0);
        assert!(rasterize(&mesh, 0, 0, 4).is_err());
        assert!(rasterize(&mesh, 0, 4, 0).is_err());
        assert!(rasterize(&mesh, 0, MAX_RESOLUTION + 1, 4).is_err());
        assert!(rasterize(&mesh, 2, 4, 4).is_err());
        // Set 1 is empty until the mesh has `uvs1`; then it rasterizes independently of set 0.
        assert_eq!(rasterize(&mesh, 1, 4, 4).expect("set 1").stats.covered, 0);
        let mut two = quad(0.0, 1.0);
        two.faces[0].uvs1 = vec![[0.0, 1.0], [0.5, 1.0], [0.5, 0.0], [0.0, 0.0]];
        assert_eq!(rasterize(&two, 0, 8, 8).expect("set 0").stats.covered, 64);
        let gb = rasterize(&two, 1, 8, 8).expect("set 1");
        assert_eq!((gb.uv_set, gb.stats.covered), (1, 32));
        // Half-width chart: x spans the quad over 4 texels, and the tangent still follows +U.
        let t = gb.get(1, 0).expect("texel");
        assert!((t.position.x - 0.375).abs() < 1e-9);
        assert!((t.tangent_vec() - Vec3::X).len() < 1e-6);
    }

    #[test]
    fn shading_normals_follow_smooth_and_flat_settings() {
        let mut sphere = make_sphere(1.0, 24, 12, 0);
        forma_core::uv::unwrap_lscm(&mut sphere, 45.0, 0.01).expect("unwrap");
        let smooth = rasterize(&sphere, 0, 64, 64).expect("raster");
        assert!(smooth.stats.covered > 500);
        // Smooth shading: the normal tracks the radial direction closely.
        let worst = smooth
            .texels
            .iter()
            .filter(|t| t.covered)
            .map(|t| t.normal_vec().dot(t.position.normalized()))
            .fold(1.0f64, f64::min);
        assert!(worst > 0.995, "smooth normals deviate: {worst}");

        sphere.smooth_angle_deg = None;
        let flat = rasterize(&sphere, 0, 64, 64).expect("raster");
        for t in flat.texels.iter().filter(|t| t.covered) {
            assert!((t.normal_vec() - flat.geometric_normal(t)).len() < 1e-5);
        }

        // A box keeps hard edges under the default smoothing angle.
        let mut cube = make_box(1.0, 1.0, 1.0, 0);
        forma_core::uv::unwrap_lscm(&mut cube, 45.0, 0.01).expect("unwrap");
        let gb = rasterize(&cube, 0, 64, 64).expect("raster");
        assert_eq!(gb.stats.overlap_texels, 0);
        for t in gb.texels.iter().filter(|t| t.covered) {
            let n = t.normal_vec();
            assert!(n.x.abs().max(n.y.abs()).max(n.z.abs()) > 0.999, "box normal {n:?}");
            // Orthonormal frame.
            assert!(n.dot(t.tangent_vec()).abs() < 1e-5);
            assert!((t.bitangent_vec().len() - 1.0).abs() < 1e-5);
        }
    }
}
