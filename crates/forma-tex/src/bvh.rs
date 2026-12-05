//! Triangle AABB BVH with Möller–Trumbore ray casting, adapted from `forma-print`'s BVH.
//!
//! Differences from the original: it can be built over several meshes at once (the baked
//! part plus other scene parts as occluders), every triangle carries its three shading
//! normals so a hit can return the interpolated high-poly normal, and there is an any-hit
//! `occluded` query for ambient occlusion.

use forma_core::math::{Aabb, Vec3};
use forma_core::PolyMesh;

#[derive(Debug, Clone, Copy)]
pub struct BvhTri {
    /// Index of the source mesh in the slice passed to [`TriBvh::build`].
    pub mesh_idx: u32,
    pub face_idx: u32,
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    /// Unit geometric normal.
    pub normal: Vec3,
    /// Shading normals at `v0`, `v1`, `v2`.
    pub n: [Vec3; 3],
    aabb: Aabb,
    centroid: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    pub t: f64,
    pub point: Vec3,
    pub mesh_idx: u32,
    pub face_idx: u32,
    /// Unit geometric normal of the hit triangle.
    pub normal: Vec3,
    /// Unit shading normal interpolated from the triangle's corner normals.
    pub shading_normal: Vec3,
}

pub struct TriBvh {
    tris: Vec<BvhTri>,
    nodes: Vec<BvhNode>,
    indices: Vec<u32>,
    root_aabb: Aabb,
}

impl TriBvh {
    /// Build over every non-degenerate triangle of `meshes`.
    ///
    /// A mesh with out-of-range vertex indices is not a valid kernel mesh and contributes no
    /// triangles.
    pub fn build(meshes: &[&PolyMesh]) -> Self {
        let mut tris = Vec::new();
        let mut root_aabb = Aabb::empty();

        for (mi, mesh) in meshes.iter().enumerate() {
            let nv = mesh.verts.len();
            if mesh.faces.iter().any(|f| f.verts.iter().any(|&v| v >= nv)) {
                continue;
            }
            let corner_normals = mesh.compute_corner_normals();
            for (fi, face) in mesh.faces.iter().enumerate() {
                if face.verts.len() < 3 || face.verts.iter().any(|&v| v >= nv) {
                    continue;
                }
                let cn = &corner_normals[fi];
                for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                    let (Some(&ia), Some(&ib), Some(&ic)) =
                        (face.verts.get(ca), face.verts.get(cb), face.verts.get(cc))
                    else {
                        continue;
                    };
                    let v0 = mesh.verts[ia];
                    let v1 = mesh.verts[ib];
                    let v2 = mesh.verts[ic];
                    if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                        continue;
                    }
                    let cross = (v1 - v0).cross(v2 - v0);
                    let len = cross.len();
                    if !len.is_finite() || len < 1e-12 {
                        continue;
                    }
                    let normal = cross / len;
                    let pick = |c: usize| -> Vec3 {
                        match cn.get(c) {
                            Some(n) if n.is_finite() && n.len_sq() > 1e-18 => *n,
                            _ => normal,
                        }
                    };
                    let aabb = Aabb {
                        min: v0.min(v1).min(v2),
                        max: v0.max(v1).max(v2),
                    };
                    root_aabb.include(aabb.min);
                    root_aabb.include(aabb.max);
                    tris.push(BvhTri {
                        mesh_idx: mi as u32,
                        face_idx: fi as u32,
                        v0,
                        v1,
                        v2,
                        normal,
                        n: [pick(ca), pick(cb), pick(cc)],
                        aabb,
                        centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                    });
                }
            }
        }

        if tris.is_empty() {
            return Self {
                tris,
                nodes: Vec::new(),
                indices: Vec::new(),
                root_aabb,
            };
        }

        let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        build_rec(&tris, &mut indices, &mut nodes, 0, tris.len(), 0);
        Self {
            tris,
            nodes,
            indices,
            root_aabb,
        }
    }

    #[inline]
    pub fn tris(&self) -> &[BvhTri] {
        &self.tris
    }

    #[inline]
    pub fn root_aabb(&self) -> Aabb {
        self.root_aabb
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// Closest hit with `min_t < t < max_t` along the (normalized) direction.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, min_t: f64, max_t: f64) -> Option<RayHit> {
        let (d, min_t) = self.prepare(origin, dir, min_t)?;
        let mut best_t = if max_t.is_finite() && max_t > 0.0 { max_t } else { f64::INFINITY };
        let mut best: Option<(usize, f64, f64)> = None;
        self.traverse(origin, d, &mut best_t, |ti, tri, best_t| {
            if let Some((t, u, v)) = ray_tri_mt(origin, d, tri, min_t, *best_t) {
                *best_t = t;
                best = Some((ti, u, v));
            }
            false
        });
        let (ti, u, v) = best?;
        let tri = &self.tris[ti];
        let sn = tri.n[0] * (1.0 - u - v) + tri.n[1] * u + tri.n[2] * v;
        let shading_normal = if sn.len_sq() > 1e-18 { sn.normalized() } else { tri.normal };
        Some(RayHit {
            t: best_t,
            point: origin + d * best_t,
            mesh_idx: tri.mesh_idx,
            face_idx: tri.face_idx,
            normal: tri.normal,
            shading_normal,
        })
    }

    /// True when anything is hit with `min_t < t < max_t` (early exit, for occlusion rays).
    pub fn occluded(&self, origin: Vec3, dir: Vec3, min_t: f64, max_t: f64) -> bool {
        let Some((d, min_t)) = self.prepare(origin, dir, min_t) else {
            return false;
        };
        let mut limit = if max_t.is_finite() && max_t > 0.0 { max_t } else { f64::INFINITY };
        let mut hit = false;
        self.traverse(origin, d, &mut limit, |_, tri, limit| {
            if ray_tri_mt(origin, d, tri, min_t, *limit).is_some() {
                hit = true;
                return true;
            }
            false
        });
        hit
    }

    fn prepare(&self, origin: Vec3, dir: Vec3, min_t: f64) -> Option<(Vec3, f64)> {
        if self.nodes.is_empty() || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let len_sq = dir.len_sq();
        if !len_sq.is_finite() || len_sq < 1e-24 {
            return None;
        }
        let min_t = if min_t.is_finite() && min_t > 0.0 { min_t } else { 1e-9 };
        Some((dir / len_sq.sqrt(), min_t))
    }

    /// Front-to-back traversal. `visit` returns `true` to stop early and may shrink `best_t`.
    fn traverse(
        &self,
        origin: Vec3,
        d: Vec3,
        best_t: &mut f64,
        mut visit: impl FnMut(usize, &BvhTri, &mut f64) -> bool,
    ) {
        const PAD: f64 = 1e-7;
        if ray_aabb_tmin(origin, d, &self.nodes[0].aabb, *best_t, PAD).is_none() {
            return;
        }
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if ray_aabb_tmin(origin, d, &node.aabb, *best_t, PAD).is_none() {
                continue;
            }
            if node.count > 0 {
                let start = node.left as usize;
                let end = start + node.count as usize;
                for &ti in &self.indices[start..end] {
                    if visit(ti as usize, &self.tris[ti as usize], best_t) {
                        return;
                    }
                }
            } else {
                let l = node.left;
                let r = node.right;
                let tl = ray_aabb_tmin(origin, d, &self.nodes[l as usize].aabb, *best_t, PAD);
                let tr = ray_aabb_tmin(origin, d, &self.nodes[r as usize].aabb, *best_t, PAD);
                match (tl, tr) {
                    (Some(dl), Some(dr)) => {
                        let (far, near) = if dl < dr { (r, l) } else { (l, r) };
                        stack.push(far);
                        stack.push(near);
                    }
                    (Some(_), None) => stack.push(l),
                    (None, Some(_)) => stack.push(r),
                    (None, None) => {}
                }
            }
        }
    }
}

fn build_rec(
    tris: &[BvhTri],
    indices: &mut [u32],
    nodes: &mut Vec<BvhNode>,
    start: usize,
    end: usize,
    depth: u32,
) -> u32 {
    let mut aabb = Aabb::empty();
    let mut cmin = Vec3::splat(f64::INFINITY);
    let mut cmax = Vec3::splat(f64::NEG_INFINITY);
    for &idx in &indices[start..end] {
        let t = &tris[idx as usize];
        aabb.include(t.aabb.min);
        aabb.include(t.aabb.max);
        cmin = cmin.min(t.centroid);
        cmax = cmax.max(t.centroid);
    }

    let count = end - start;
    let node_idx = nodes.len() as u32;
    // The depth cap bounds recursion on pathological input (many coincident centroids).
    if count <= 4 || depth >= 96 {
        nodes.push(BvhNode {
            aabb,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        return node_idx;
    }

    let ext = cmax - cmin;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    let comp = |v: Vec3| match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    };
    let split = 0.5 * (comp(cmin) + comp(cmax));

    let mut i = start;
    let mut j = end;
    while i < j {
        if comp(tris[indices[i] as usize].centroid) < split {
            i += 1;
        } else {
            j -= 1;
            indices.swap(i, j);
        }
    }
    let mid = if i == start || i == end { start + count / 2 } else { i };

    nodes.push(BvhNode {
        aabb,
        left: 0,
        right: 0,
        count: 0,
    });
    let left_idx = build_rec(tris, indices, nodes, start, mid, depth + 1);
    let right_idx = build_rec(tris, indices, nodes, mid, end, depth + 1);
    nodes[node_idx as usize].left = left_idx;
    nodes[node_idx as usize].right = right_idx;
    node_idx
}

#[inline]
fn ray_aabb_tmin(origin: Vec3, dir: Vec3, bb: &Aabb, best_t: f64, pad: f64) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = best_t;
    let pairs = [
        (origin.x, dir.x, bb.min.x, bb.max.x),
        (origin.y, dir.y, bb.min.y, bb.max.y),
        (origin.z, dir.z, bb.min.z, bb.max.z),
    ];
    for (o, d, bmin, bmax) in pairs {
        if d.abs() < 1e-15 {
            if o < bmin - pad || o > bmax + pad {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (bmin - pad - o) * inv;
            let mut t1 = (bmax + pad - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

#[inline]
fn ray_tri_mt(origin: Vec3, dir: Vec3, tri: &BvhTri, min_t: f64, best_t: f64) -> Option<(f64, f64, f64)> {
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-14 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - tri.v0;
    let u = f * s.dot(h);
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > min_t && t < best_t {
        let u = u.clamp(0.0, 1.0);
        Some((t, u, v.clamp(0.0, 1.0 - u)))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::primitives::make_box;

    #[test]
    fn raycast_hits_box_faces_and_respects_limits() {
        let mesh = make_box(2.0, 2.0, 2.0, 0);
        let bvh = TriBvh::build(&[&mesh]);
        assert_eq!(bvh.len(), 12);
        let bb = bvh.root_aabb();
        let top = bb.max.z;
        let c = bb.center();
        let o = Vec3::new(c.x, c.y, top + 3.0);
        let hit = bvh.raycast(o, Vec3::new(0.0, 0.0, -1.0), 0.0, f64::INFINITY).expect("hit");
        assert!((hit.t - 3.0).abs() < 1e-9);
        assert!(hit.normal.z > 0.999 && hit.shading_normal.z > 0.999);
        assert!(bvh.raycast(o, Vec3::new(0.0, 0.0, -1.0), 0.0, 2.5).is_none());
        assert!(bvh.occluded(o, Vec3::new(0.0, 0.0, -1.0), 0.0, 3.5));
        assert!(!bvh.occluded(o, Vec3::new(0.0, 0.0, -1.0), 0.0, 2.5));
        assert!(!bvh.occluded(o, Vec3::new(0.0, 0.0, 1.0), 0.0, f64::INFINITY));
        assert!(!bvh.occluded(o, Vec3::ZERO, 0.0, 1.0));
    }

    #[test]
    fn empty_and_degenerate_meshes_do_not_panic() {
        let empty = PolyMesh::new();
        let bvh = TriBvh::build(&[&empty]);
        assert!(bvh.is_empty());
        assert!(bvh.raycast(Vec3::ZERO, Vec3::Z, 0.0, 1.0).is_none());

        let mut degen = PolyMesh::new();
        let a = degen.add_vert(Vec3::ZERO);
        let b = degen.add_vert(Vec3::X);
        let c = degen.add_vert(Vec3::X * 2.0);
        degen.add_face(vec![a, b, c], 0, None);
        degen.add_face(vec![a, b], 0, None);
        assert!(TriBvh::build(&[&degen]).is_empty());
        // Out-of-range indices: the whole mesh is ignored, valid meshes beside it are kept.
        let mut broken = make_box(1.0, 1.0, 1.0, 0);
        broken.add_face(vec![a, b, 99], 0, None);
        let good = make_box(1.0, 1.0, 1.0, 0);
        assert!(TriBvh::build(&[&broken]).is_empty());
        let both = TriBvh::build(&[&broken, &good]);
        assert_eq!(both.len(), 12);
        assert!(both.tris().iter().all(|t| t.mesh_idx == 1));
    }
}
