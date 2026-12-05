//! MikkTSpace-style tangent generation for one UV set (std-only).
//!
//! Tangents are built the way `mikktspace.c` builds them: a tangent/bitangent pair per triangle
//! from positions and UVs, accumulated angle-weighted into the vertices that share
//! `(position, normal, uv)`, then Gram-Schmidt orthonormalized against the vertex normal with
//! the handedness stored in `w` so that `bitangent = cross(normal, tangent.xyz) * w`.
//!
//! Differences from the MikkTSpace reference (results agree on ordinary meshes to within
//! interpolation noise but are not byte-identical):
//! - Input is the exporter's welded index buffer, so "group" means "welded vertex"; the
//!   reference re-welds by itself and walks triangle neighbours to form groups. A vertex also
//!   shared across UV set 1 differences is welded more finely than the reference would.
//! - Quads are whatever triangles the mesh triangulation produced; the reference picks the
//!   shorter diagonal itself.
//! - The per-triangle tangent is accumulated first and projected onto the normal plane once per
//!   vertex; the reference projects every contribution before summing.
//! - Triangles with degenerate UVs or zero area contribute nothing and inherit the tangent of
//!   whichever good triangles share their vertices. A vertex with no usable triangle at all gets
//!   a deterministic axis-derived tangent with `w = +1` (the reference borrows a neighbour).
//! - Mirrored and unmirrored triangles never share a vertex: the mirrored side gets a duplicated
//!   vertex, as in the reference, but duplicates are appended instead of re-indexed.
//! - No `m_fMagS/m_fMagT` magnitudes and no "preserve relative magnitude" mode.

use crate::mesh::PolyMesh;

/// Tangents for an indexed triangle list. `tangents.len() == vertex_count + source.len()`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexedTangents {
    /// `[x, y, z, w]` per vertex: unit tangent and handedness `w` in `{+1, -1}`.
    pub tangents: Vec<[f32; 4]>,
    /// Triangle indices, rewritten where a vertex had to be split by UV orientation.
    pub indices: Vec<u32>,
    /// For every vertex appended after the input ones: the input vertex it duplicates.
    pub source: Vec<u32>,
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn add_scaled(acc: &mut V3, a: V3, s: f64) {
    acc[0] += a[0] * s;
    acc[1] += a[1] * s;
    acc[2] += a[2] * s;
}
fn normalized(a: V3) -> Option<V3> {
    let l2 = dot(a, a);
    if l2.is_finite() && l2 > 1e-24 {
        Some(scale(a, 1.0 / l2.sqrt()))
    } else {
        None
    }
}
fn f64v(a: [f32; 3]) -> V3 {
    [a[0] as f64, a[1] as f64, a[2] as f64]
}

/// Deterministic unit vector perpendicular to `n`, built from the world axis least aligned with it.
fn fallback_tangent(n: V3) -> V3 {
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    let axis = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    normalized(sub(axis, scale(n, dot(n, axis)))).unwrap_or([1.0, 0.0, 0.0])
}

/// Generate tangents for welded vertices (`positions`, `normals`, `uvs` are parallel arrays).
///
/// `v_down` selects the texture convention: `true` for glTF (v grows downward, so the bitangent
/// follows decreasing v), `false` for OpenGL/Blender style v-up UVs.
/// Out-of-range indices and trailing partial triangles are ignored.
pub fn generate_indexed(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    v_down: bool,
) -> IndexedTangents {
    let nv = positions.len().min(normals.len()).min(uvs.len());
    #[derive(Clone, Copy, Default)]
    struct Acc {
        t: V3,
        b: V3,
        used: bool,
    }
    // Slot 0: orientation-preserving triangles, slot 1: mirrored triangles.
    let mut acc = vec![[Acc::default(); 2]; nv];
    let ntri = indices.len() / 3;
    // Per triangle: orientation slot (0/1) or 2 for "no usable tangent".
    let mut tri_slot = vec![2u8; ntri];
    let vsign = if v_down { -1.0 } else { 1.0 };
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let p = [f64v(positions[i0]), f64v(positions[i1]), f64v(positions[i2])];
        let e1 = sub(p[1], p[0]);
        let e2 = sub(p[2], p[0]);
        let du1 = (uvs[i1][0] - uvs[i0][0]) as f64;
        let dv1 = (uvs[i1][1] - uvs[i0][1]) as f64 * vsign;
        let du2 = (uvs[i2][0] - uvs[i0][0]) as f64;
        let dv2 = (uvs[i2][1] - uvs[i0][1]) as f64 * vsign;
        let det = du1 * dv2 - du2 * dv1;
        let uv_scale = (du1 * du1 + dv1 * dv1) * (du2 * du2 + dv2 * dv2);
        if !det.is_finite() || det * det <= 1e-12 * uv_scale || uv_scale <= 1e-36 {
            continue;
        }
        let Some(t) = normalized(sub(scale(e1, dv2), scale(e2, dv1))) else { continue };
        let Some(b) = normalized(sub(scale(e2, du1), scale(e1, du2))) else { continue };
        let (t, b) = if det < 0.0 { (scale(t, -1.0), scale(b, -1.0)) } else { (t, b) };
        let slot = usize::from(det < 0.0);
        tri_slot[ti] = slot as u8;
        let idx = [i0, i1, i2];
        for k in 0..3 {
            let a = sub(p[(k + 1) % 3], p[k]);
            let c = sub(p[(k + 2) % 3], p[k]);
            let (Some(a), Some(c)) = (normalized(a), normalized(c)) else { continue };
            let angle = dot(a, c).clamp(-1.0, 1.0).acos();
            let g = &mut acc[idx[k]][slot];
            add_scaled(&mut g.t, t, angle);
            add_scaled(&mut g.b, b, angle);
            g.used = true;
        }
    }

    // Vertices used by both orientations are split: the mirrored side gets an appended copy.
    let mut mirror_idx = vec![u32::MAX; nv];
    let mut source = Vec::new();
    for (vi, a) in acc.iter().enumerate() {
        if a[0].used && a[1].used {
            mirror_idx[vi] = (nv + source.len()) as u32;
            source.push(vi as u32);
        }
    }
    let finish = |vi: usize, slot: Option<usize>| -> [f32; 4] {
        let n = normalized(f64v(normals[vi])).unwrap_or([0.0, 0.0, 1.0]);
        let (raw_t, raw_b) = match slot {
            Some(s) => (acc[vi][s].t, acc[vi][s].b),
            None => ([0.0; 3], [0.0; 3]),
        };
        let t = normalized(sub(raw_t, scale(n, dot(n, raw_t)))).unwrap_or_else(|| fallback_tangent(n));
        let w = if dot(cross(n, t), raw_b) < 0.0 { -1.0 } else { 1.0 };
        [t[0] as f32, t[1] as f32, t[2] as f32, w]
    };
    let mut tangents = Vec::with_capacity(nv + source.len());
    for (vi, a) in acc.iter().enumerate() {
        let slot = if a[0].used {
            Some(0)
        } else if a[1].used {
            Some(1)
        } else {
            None
        };
        tangents.push(finish(vi, slot));
    }
    for &vi in &source {
        tangents.push(finish(vi as usize, Some(1)));
    }

    let mut out_indices = Vec::with_capacity(ntri * 3);
    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        for &ix in tri {
            let v = ix as usize;
            if tri_slot[ti] == 1 && v < nv && mirror_idx[v] != u32::MAX {
                out_indices.push(mirror_idx[v]);
            } else {
                out_indices.push(ix);
            }
        }
    }
    IndexedTangents { tangents, indices: out_indices, source }
}

/// Per-face-corner tangents for UV set `set` (0 or 1) in model space, glTF v-down convention.
///
/// Corners are welded by `(vertex, shading normal, uv)` like the GLB exporter welds them, then
/// passed through [`generate_indexed`]. Faces without UVs in that set get the deterministic
/// fallback tangent of their normal. The result is parallel to `mesh.faces[fi].verts`.
pub fn mesh_corner_tangents(mesh: &PolyMesh, set: u8) -> Vec<Vec<[f32; 4]>> {
    use std::collections::HashMap;
    let corner_normals = mesh.compute_corner_normals();
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    type Key = (usize, [i64; 3], [u32; 2]);
    let mut cache: HashMap<Key, u32> = HashMap::new();
    // (face, corner) -> welded vertex, and the first triangle position that used it
    let mut corner_vert: Vec<Vec<u32>> = Vec::with_capacity(mesh.faces.len());
    let mut corner_first_use: Vec<Vec<usize>> = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fuv = if set == 0 { &f.uvs } else { &f.uvs1 };
        let has_uv = fuv.len() == f.verts.len();
        let mut cv = Vec::with_capacity(f.verts.len());
        for (ci, &vi) in f.verts.iter().enumerate() {
            let n = corner_normals[fi][ci];
            let uv = if has_uv { fuv[ci] } else { [0.0, 0.0] };
            let key = (
                vi,
                [(n.x * 1e4).round() as i64, (n.y * 1e4).round() as i64, (n.z * 1e4).round() as i64],
                [(uv[0] + 0.0).to_bits(), (uv[1] + 0.0).to_bits()],
            );
            let id = *cache.entry(key).or_insert_with(|| {
                positions.push(mesh.verts[vi].to_f32_array());
                normals.push(n.to_f32_array());
                uvs.push(uv);
                (positions.len() - 1) as u32
            });
            cv.push(id);
        }
        let mut first = vec![usize::MAX; f.verts.len()];
        if has_uv {
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                for c in [ca, cb, cc] {
                    if first[c] == usize::MAX {
                        first[c] = indices.len();
                    }
                    indices.push(cv[c]);
                }
            }
        }
        corner_vert.push(cv);
        corner_first_use.push(first);
    }
    let gen = generate_indexed(&positions, &normals, &uvs, &indices, true);
    corner_vert
        .iter()
        .zip(&corner_first_use)
        .map(|(cv, first)| {
            cv.iter()
                .zip(first)
                .map(|(&v, &at)| {
                    let idx = if at == usize::MAX { v } else { gen.indices[at] };
                    gen.tangents[idx as usize]
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(uvs: [[f32; 2]; 4]) -> IndexedTangents {
        // Unit quad in the XY plane, normal +Z, counter-clockwise.
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let normals = [[0.0, 0.0, 1.0]; 4];
        generate_indexed(&positions, &normals, &uvs, &[0, 1, 2, 0, 2, 3], true)
    }

    #[test]
    fn upright_gltf_quad_has_plus_x_tangent_and_positive_w() {
        // glTF convention: v grows downward, so the top of the image (v=0) sits at +Y.
        let t = quad([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
        assert!(t.source.is_empty());
        for tan in &t.tangents {
            assert!((tan[0] - 1.0).abs() < 1e-6 && tan[1].abs() < 1e-6 && tan[2].abs() < 1e-6, "{tan:?}");
            assert_eq!(tan[3], 1.0);
        }
    }

    #[test]
    fn mirrored_uvs_flip_w() {
        let t = quad([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]);
        for tan in &t.tangents {
            assert!((tan[0] + 1.0).abs() < 1e-6, "{tan:?}");
            assert_eq!(tan[3], -1.0);
        }
    }

    #[test]
    fn degenerate_uvs_fall_back_to_unit_tangent() {
        let t = quad([[0.5, 0.5]; 4]);
        for tan in &t.tangents {
            let len = (tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-6);
            assert!(tan[2].abs() < 1e-6, "tangent must be perpendicular to the normal");
            assert_eq!(tan[3], 1.0);
        }
    }

    #[test]
    fn vertices_on_a_mirror_seam_are_split() {
        // Two triangles sharing edge 1-2 with identical UVs there, one mirrored.
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]];
        let normals = [[0.0, 0.0, 1.0]; 4];
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]];
        let t = generate_indexed(&positions, &normals, &uvs, &[0, 1, 2, 1, 3, 2], true);
        assert_eq!(t.source, vec![1, 2]);
        assert_eq!(t.tangents.len(), 6);
        assert_eq!(&t.indices[..3], &[0, 1, 2]);
        assert_eq!(&t.indices[3..], &[4, 3, 5]);
        assert_eq!(t.tangents[1][3], 1.0);
        assert_eq!(t.tangents[4][3], -1.0);
    }
}
