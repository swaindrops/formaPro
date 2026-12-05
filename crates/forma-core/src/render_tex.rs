//! Textured shading and UV layout views for the software preview renderer.
//!
//! Only the base color and emissive textures are shown in the preview. Normal, metallic-roughness
//! and occlusion maps are exported but ignored here (the preview has no tangent frames or PBR
//! lighting). Texel values are display sRGB and multiply `Material.color`, which the renderer
//! also shades as display sRGB, so no color conversion is applied.

use super::{encode_png_rgb, Framebuffer};
use crate::decode::{self, RgbaImage, WrapMode};
use crate::math::Vec3;
use crate::mesh::{Filter, PolyMesh, TexTransform, TextureRef, Wrap};
use std::collections::HashMap;

/// `RenderTri::tex` value for untextured triangles.
pub(super) const NO_TEX: u32 = u32::MAX;

/// Gray checker used for undecodable or missing images: 8x8 tiles over UV 0..1.
fn checker_image() -> RgbaImage {
    let mut data = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8 {
        for x in 0..8 {
            let g = if (x + y) % 2 == 0 { 205 } else { 140 };
            data.extend_from_slice(&[g, g, g, 255]);
        }
    }
    RgbaImage { width: 8, height: 8, data }
}

fn wrap_mode(w: Wrap) -> WrapMode {
    match w {
        Wrap::Repeat => WrapMode::Repeat,
        Wrap::Clamp => WrapMode::Clamp,
        Wrap::Mirror => WrapMode::Mirror,
    }
}

/// KHR_texture_transform as an affine 2x3 matrix: `uv' = T * R * S * uv` with
/// `R = [[cos, sin], [-sin, cos]]` (counter-clockwise in the v-down UV frame).
fn transform_matrix(t: Option<&TexTransform>) -> [f32; 6] {
    match t {
        None => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        Some(t) => {
            let (s, c) = t.rotation.sin_cos();
            let [sx, sy] = t.scale;
            [c * sx, s * sy, t.offset[0], -s * sx, c * sy, t.offset[1]]
        }
    }
}

/// One texture slot resolved against the per-render image cache.
#[derive(Clone, Copy)]
pub(super) struct Sampler {
    img: usize,
    wrap_s: WrapMode,
    wrap_t: WrapMode,
    nearest: bool,
    xf: [f32; 6],
    set: u8,
}

impl Sampler {
    #[inline]
    fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        let x = &self.xf;
        [x[0] * uv[0] + x[1] * uv[1] + x[2], x[3] * uv[0] + x[4] * uv[1] + x[5]]
    }

    #[inline]
    fn sample(&self, images: &[RgbaImage], u: f32, v: f32) -> [f32; 4] {
        match images.get(self.img) {
            Some(img) if self.nearest => img.sample_nearest(u, v, self.wrap_s, self.wrap_t),
            Some(img) => img.sample_bilinear(u, v, self.wrap_s, self.wrap_t),
            None => [1.0; 4],
        }
    }
}

struct MatTex {
    base: Option<Sampler>,
    emis: Option<Sampler>,
    /// Base texture has texels with alpha below 1: route through the translucent pass.
    has_alpha: bool,
}

/// Per-triangle texture data: transformed corner UVs for each shown slot.
pub(super) struct TriTex {
    base: Option<(Sampler, [[f32; 2]; 3])>,
    emis: Option<(Sampler, [[f32; 2]; 3])>,
    /// Material alpha (factor and transmission) multiplied by the texel alpha per pixel.
    alpha: f32,
}

/// Corner UVs of one face for the slots its material shows.
pub(super) struct FaceTex {
    mat: usize,
    base_uv: Option<Vec<[f32; 2]>>,
    emis_uv: Option<Vec<[f32; 2]>>,
}

/// Decoded images (each distinct image once per render, keyed by `ImageRef.hash`) and
/// per-material samplers.
pub(super) struct TexCtx {
    images: Vec<RgbaImage>,
    /// `images[i]` is the gray checker stand-in for an undecodable or missing image.
    checker: Vec<bool>,
    mats: Vec<Option<MatTex>>,
    pub(super) tris: Vec<TriTex>,
}

/// Same world box projection as the GLB exporter's fallback (positions in metres).
fn box_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    crate::export::triplanar_uv(p, n)
}

fn face_uvs(mesh: &PolyMesh, fi: usize, set: u8, n: Vec3, uv_scale: f64) -> Vec<[f32; 2]> {
    let f = &mesh.faces[fi];
    let stored = if set == 0 { &f.uvs } else { &f.uvs1 };
    if !stored.is_empty() && stored.len() == f.verts.len() {
        stored
            .iter()
            .map(|u| [
                if u[0].is_finite() { u[0] } else { 0.0 },
                if u[1].is_finite() { u[1] } else { 0.0 },
            ])
            .collect()
    } else {
        f.verts.iter().map(|&vi| box_uv(mesh.verts[vi] * uv_scale, n)).collect()
    }
}

impl TexCtx {
    /// `None` when no material shows a base color or emissive texture (the untextured path).
    pub(super) fn build(mesh: &PolyMesh) -> Option<TexCtx> {
        if !mesh.materials.iter().any(|m| m.base_color_tex.is_some() || m.emissive_tex.is_some()) {
            return None;
        }
        let mut ctx = TexCtx { images: Vec::new(), checker: Vec::new(), mats: Vec::with_capacity(mesh.materials.len()), tris: Vec::new() };
        let mut by_hash: HashMap<(u64, bool), usize> = HashMap::new();
        let mut alpha_of: Vec<bool> = Vec::new();
        for m in &mesh.materials {
            let base = m.base_color_tex.as_ref().map(|t| ctx.sampler(t, &mut by_hash, &mut alpha_of));
            let emits = m.emissive_strength > 0.0 && m.emissive.iter().any(|&c| c > 0.0);
            let emis = if emits {
                m.emissive_tex.as_ref().map(|t| ctx.sampler(t, &mut by_hash, &mut alpha_of))
            } else {
                None
            };
            let has_alpha = base.is_some_and(|s| alpha_of.get(s.img).copied().unwrap_or(false));
            ctx.mats.push(if base.is_none() && emis.is_none() { None } else { Some(MatTex { base, emis, has_alpha }) });
        }
        if ctx.mats.iter().all(Option::is_none) {
            return None;
        }
        Some(ctx)
    }

    fn sampler(
        &mut self,
        t: &TextureRef,
        by_hash: &mut HashMap<(u64, bool), usize>,
        alpha_of: &mut Vec<bool>,
    ) -> Sampler {
        let has_bytes = t.image.has_bytes();
        let key = (t.image.hash, has_bytes);
        let img = match by_hash.get(&key) {
            Some(&i) => i,
            None => {
                let decoded = if has_bytes {
                    decode::decode(&t.image.bytes)
                        .ok()
                        .filter(|i| i.width > 0 && i.height > 0 && i.data.len() >= i.width as usize * i.height as usize * 4)
                } else {
                    None
                };
                self.checker.push(decoded.is_none());
                let img = decoded.unwrap_or_else(checker_image);
                let i = self.images.len();
                alpha_of.push(img.data.chunks_exact(4).any(|p| p[3] < 255));
                self.images.push(img);
                by_hash.insert(key, i);
                i
            }
        };
        Sampler {
            img,
            wrap_s: wrap_mode(t.wrap_s),
            wrap_t: wrap_mode(t.wrap_t),
            nearest: t.filter == Filter::Nearest || self.checker.get(img).copied().unwrap_or(true),
            xf: transform_matrix(t.transform.as_ref()),
            set: t.tex_coord.min(1),
        }
    }

    /// Corner UVs for face `fi` (stored set, or the export box projection), `None` when its
    /// material shows no texture.
    pub(super) fn face(&self, mesh: &PolyMesh, fi: usize, n: Vec3, uv_scale: f64) -> Option<FaceTex> {
        let mat = mesh.faces[fi].mat_id as usize;
        let mt = self.mats.get(mat)?.as_ref()?;
        let base_uv = mt.base.map(|s| face_uvs(mesh, fi, s.set, n, uv_scale));
        let emis_uv = match (mt.emis, mt.base) {
            (Some(e), Some(b)) if e.set == b.set => base_uv.clone(),
            (Some(e), _) => Some(face_uvs(mesh, fi, e.set, n, uv_scale)),
            (None, _) => None,
        };
        Some(FaceTex { mat, base_uv, emis_uv })
    }

    /// Base texture of the face's material has alpha (render it in the translucent pass).
    pub(super) fn face_has_alpha(&self, ft: &FaceTex) -> bool {
        self.mats.get(ft.mat).and_then(Option::as_ref).is_some_and(|m| m.has_alpha)
    }

    pub(super) fn push_tri(&mut self, ft: &FaceTex, corners: [usize; 3], alpha: f32) -> u32 {
        let Some(Some(mt)) = self.mats.get(ft.mat) else {
            return NO_TEX;
        };
        let pick = |s: Option<Sampler>, uvs: &Option<Vec<[f32; 2]>>| -> Option<(Sampler, [[f32; 2]; 3])> {
            let s = s?;
            let uvs = uvs.as_ref()?;
            let g = |c: usize| s.apply(uvs.get(c).copied().unwrap_or([0.0, 0.0]));
            Some((s, [g(corners[0]), g(corners[1]), g(corners[2])]))
        };
        let tt = TriTex { base: pick(mt.base, &ft.base_uv), emis: pick(mt.emis, &ft.emis_uv), alpha };
        let idx = self.tris.len() as u32;
        self.tris.push(tt);
        idx
    }

    /// Shade one pixel: texture * base * lum + emissive * emissive texture, plus texel alpha.
    #[inline]
    fn shade(&self, tt: &TriTex, b: [f32; 3], lum: f32, base: [f32; 3], emissive: [f32; 3]) -> ([f32; 3], f32) {
        let lerp = |uv: &[[f32; 2]; 3], k: usize| uv[0][k] * b[0] + uv[1][k] * b[1] + uv[2][k] * b[2];
        let tex = match &tt.base {
            Some((s, uv)) => s.sample(&self.images, lerp(uv, 0), lerp(uv, 1)),
            None => [1.0; 4],
        };
        let em = match &tt.emis {
            Some((s, uv)) => s.sample(&self.images, lerp(uv, 0), lerp(uv, 1)),
            None => [1.0; 4],
        };
        (
            [
                ((tex[0] * base[0] * lum + emissive[0] * em[0]) * 255.0).clamp(0.0, 255.0),
                ((tex[1] * base[1] * lum + emissive[1] * em[1]) * 255.0).clamp(0.0, 255.0),
                ((tex[2] * base[2] * lum + emissive[2] * em[2]) * 255.0).clamp(0.0, 255.0),
            ],
            tex[3] * tt.alpha,
        )
    }
}

/// Inputs for one textured triangle raster call.
pub(super) struct TexTri<'a> {
    pub(super) p: [[f32; 3]; 3],
    pub(super) lum: [f32; 3],
    pub(super) base: [f32; 3],
    pub(super) emissive: [f32; 3],
    pub(super) tt: &'a TriTex,
    /// `false`: opaque (depth write); `true`: alpha blend tested against the opaque depth.
    pub(super) blend: bool,
}

impl Framebuffer {
    /// Textured triangle: screen-space barycentric UV interpolation (exact for the ortho camera).
    pub(super) fn raster_tri_tex(&mut self, ctx: &TexCtx, t: &TexTri<'_>, vp: (i32, i32, i32, i32)) {
        let [p0, p1, p2] = t.p;
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }
        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;
        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;
        let e0_dx = (p1[1] - p2[1]) * sign;
        let e0_dy = (p2[0] - p1[0]) * sign;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;
        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        for y in y0..=y1 {
            let row = y as usize * self.w;
            let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
            let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut entered = false;
            for (dx, zslot) in z_slice.iter_mut().enumerate() {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    if z < *zslot {
                        let b1 = (w1 * inv_area_s).clamp(0.0, 1.0);
                        let b2 = (w2 * inv_area_s).clamp(0.0, 1.0 - b1);
                        let b = [1.0 - b1 - b2, b1, b2];
                        let lum = t.lum[0] * b[0] + t.lum[1] * b[1] + t.lum[2] * b[2];
                        let (c, a) = ctx.shade(t.tt, b, lum, t.base, t.emissive);
                        let ci = dx * 3;
                        if t.blend {
                            let a = a.clamp(0.0, 1.0);
                            if a > 1e-4 {
                                let ia = 1.0 - a;
                                for k in 0..3 {
                                    let d = rgb_slice[ci + k] as f32;
                                    rgb_slice[ci + k] = (c[k] * a + d * ia).clamp(0.0, 255.0) as u8;
                                }
                            }
                        } else {
                            *zslot = z;
                            rgb_slice[ci] = c[0] as u8;
                            rgb_slice[ci + 1] = c[1] as u8;
                            rgb_slice[ci + 2] = c[2] as u8;
                        }
                    }
                } else if entered {
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// UV layout view
// ---------------------------------------------------------------------------------------------

const PART_COLORS: [[u8; 3]; 8] = [
    [28, 78, 216],
    [220, 38, 38],
    [5, 150, 105],
    [217, 119, 6],
    [124, 58, 237],
    [8, 145, 178],
    [190, 24, 93],
    [77, 124, 15],
];
const OVERLAP: [u8; 3] = [255, 40, 170];
const BG: [u8; 3] = [236, 238, 242];

fn stored_uvs(f: &crate::mesh::Face, set: u8) -> Option<&[[f32; 2]]> {
    let uvs = if set == 0 { &f.uvs } else { &f.uvs1 };
    (uvs.len() >= 3 && uvs.len() == f.verts.len() && uvs.iter().all(|u| u[0].is_finite() && u[1].is_finite()))
        .then_some(uvs.as_slice())
}

/// Canonical edge function: identical magnitude for both triangles sharing an edge, so the
/// tie rule below assigns every pixel center on a shared edge to exactly one side.
#[inline]
fn edge_fn(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    let (s, e) = if (a[0], a[1]) <= (b[0], b[1]) { (a, b) } else { (b, a) };
    (e[0] - s[0]) * (p[1] - s[1]) - (e[1] - s[1]) * (p[0] - s[0])
}

/// Add 1 to `count` for each pixel center covered by triangle `t` (pixel coordinates).
fn cover_tri(count: &mut [u8], w: usize, h: usize, t: [[f64; 2]; 3]) {
    let edges = [(t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])];
    let opp: [f64; 3] = [edge_fn(t[0], t[1], t[2]), edge_fn(t[1], t[2], t[0]), edge_fn(t[2], t[0], t[1])];
    if opp.iter().any(|&o| o == 0.0 || !o.is_finite()) {
        return;
    }
    let min_x = t.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min).floor().max(0.0);
    let max_x = t.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max).ceil().min(w as f64 - 1.0);
    let min_y = t.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min).floor().max(0.0);
    let max_y = t.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max).ceil().min(h as f64 - 1.0);
    if min_x > max_x || min_y > max_y {
        return;
    }
    for y in min_y as usize..=max_y as usize {
        for x in min_x as usize..=max_x as usize {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let inside = edges.iter().zip(opp).all(|(&(a, b, _), o)| {
                let e = edge_fn(a, b, p);
                if e == 0.0 {
                    o > 0.0
                } else {
                    (e > 0.0) == (o > 0.0)
                }
            });
            if inside {
                let c = &mut count[y * w + x];
                *c = c.saturating_add(1);
            }
        }
    }
}

fn blend(px: &mut [u8], c: [u8; 3], a: f32) {
    for k in 0..3 {
        px[k] = (px[k] as f32 * (1.0 - a) + c[k] as f32 * a).round().clamp(0.0, 255.0) as u8;
    }
}

fn draw_line(rgb: &mut [u8], w: usize, h: usize, a: [f64; 2], b: [f64; 2], c: [u8; 3]) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let steps = dx.abs().max(dy.abs()).ceil();
    if !steps.is_finite() || steps > 1e5 {
        return;
    }
    let n = steps.max(1.0) as usize;
    for s in 0..=n {
        let t = s as f64 / n as f64;
        let x = (a[0] + dx * t).floor();
        let y = (a[1] + dy * t).floor();
        if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
            continue;
        }
        let i = (y as usize * w + x as usize) * 3;
        rgb[i..i + 3].copy_from_slice(&c);
    }
}

/// Render the UV layout of `parts` in UV set `set` (0 or 1): the unit square with a light grid,
/// the first part's base color texture for that set (or a checker) underneath, every face's UV
/// outline (one color per part) and overlapping UV coverage in magenta. Parts are read through
/// [`crate::uv_project::uv_ready_mesh`], so the view shows the UVs an export would write.
pub fn render_uv_layout_png_bytes(parts: &[&PolyMesh], size: usize, set: u8) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let set = set.min(1);
    let view = if set == 0 { "uv" } else { "uv1" };
    // Show the UVs export writes: recorded projections re-applied and natural UVs for textured
    // faces (borrowed, so parts that need neither are drawn as stored).
    let prepared: Vec<std::borrow::Cow<'_, PolyMesh>> = parts.iter().map(|m| crate::uv_project::uv_ready_mesh(m)).collect();
    let parts: Vec<&PolyMesh> = prepared.iter().map(|m| &**m).collect();
    let parts = parts.as_slice();

    // UV bounds (always include the unit square).
    let (mut u0, mut v0, mut u1, mut v1) = (0.0f64, 0.0f64, 1.0f64, 1.0f64);
    let mut any = false;
    for m in parts {
        for f in &m.faces {
            if let Some(uvs) = stored_uvs(f, set) {
                any = true;
                for u in uvs {
                    u0 = u0.min(u[0] as f64);
                    u1 = u1.max(u[0] as f64);
                    v0 = v0.min(u[1] as f64);
                    v1 = v1.max(u[1] as f64);
                }
            }
        }
    }
    if !any {
        return Err(format!(
            "no UVs in set {set} to show in the '{view}' view (add UVs with unwrap() or import a mesh with UVs)"
        ));
    }
    let span = (u1 - u0).max(v1 - v0).max(1e-6);
    let (uc, vc) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
    let (u0, v0) = (uc - 0.5 * span, vc - 0.5 * span);
    let margin = (size as f64 * 0.06).max(18.0);
    let side = size as f64 - 2.0 * margin;
    let to_px = |u: f64, v: f64| -> [f64; 2] { [margin + (u - u0) / span * side, margin + (v - v0) / span * side] };

    // Texture underneath: first material (in part order) with a base color texture on this set.
    let tex = parts.iter().flat_map(|m| m.materials.iter()).find_map(|m| {
        m.base_color_tex.as_ref().filter(|t| t.tex_coord.min(1) == set)
    });
    let mut ctx = TexCtx { images: Vec::new(), checker: Vec::new(), mats: Vec::new(), tris: Vec::new() };
    let sampler = match tex {
        Some(t) => ctx.sampler(t, &mut HashMap::new(), &mut Vec::new()),
        None => {
            ctx.images.push(checker_image());
            ctx.checker.push(true);
            Sampler { img: 0, wrap_s: WrapMode::Repeat, wrap_t: WrapMode::Repeat, nearest: true, xf: transform_matrix(None), set }
        }
    };

    let (w, h) = (size, size);
    let mut rgb = vec![0u8; w * h * 3];
    let inv_side = span / side;
    for y in 0..h {
        let v = v0 + (y as f64 + 0.5 - margin) * inv_side;
        for x in 0..w {
            let u = u0 + (x as f64 + 0.5 - margin) * inv_side;
            let i = (y * w + x) * 3;
            let px = &mut rgb[i..i + 3];
            px.copy_from_slice(&BG);
            let inside = (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v);
            let st = sampler.apply([u as f32, v as f32]);
            let s = sampler.sample(&ctx.images, st[0], st[1]);
            let c = [(s[0] * 255.0) as u8, (s[1] * 255.0) as u8, (s[2] * 255.0) as u8];
            blend(px, c, if inside { 0.8 * s[3] } else { 0.25 * s[3] });
        }
    }

    // Grid: eighths inside the unit square, integer tile lines across the view.
    let grid = |rgb: &mut [u8], k: f64, strong: bool| {
        let a = to_px(k, 0.0);
        let b = to_px(k, 1.0);
        let c = to_px(0.0, k);
        let d = to_px(1.0, k);
        let col = if strong { [90, 98, 112] } else { [250, 251, 253] };
        draw_line(rgb, w, h, a, b, col);
        draw_line(rgb, w, h, c, d, col);
    };
    for i in 1..8 {
        grid(&mut rgb, i as f64 / 8.0, false);
    }
    if span <= 64.0 {
        let (lo, hi) = (u0.min(v0).floor() as i64, (u0.max(v0) + span).ceil() as i64);
        for k in lo..=hi {
            let col = [200, 204, 212];
            draw_line(&mut rgb, w, h, to_px(k as f64, v0), to_px(k as f64, v0 + span), col);
            draw_line(&mut rgb, w, h, to_px(u0, k as f64), to_px(u0 + span, k as f64), col);
        }
    }
    grid(&mut rgb, 0.0, true);
    grid(&mut rgb, 1.0, true);

    // Overlap highlight: per-part coverage count raster.
    let mut count = vec![0u8; w * h];
    let mut overlap = vec![false; w * h];
    for m in parts {
        count.fill(0);
        for (fi, f) in m.faces.iter().enumerate() {
            let Some(uvs) = stored_uvs(f, set) else { continue };
            for [a, b, c] in m.triangulate_face_corners(fi) {
                let p = |k: usize| {
                    let uv = uvs.get(k).copied().unwrap_or([0.0, 0.0]);
                    to_px(uv[0] as f64, uv[1] as f64)
                };
                cover_tri(&mut count, w, h, [p(a), p(b), p(c)]);
            }
        }
        for (o, &c) in overlap.iter_mut().zip(&count) {
            *o |= c >= 2;
        }
    }
    for (i, &o) in overlap.iter().enumerate() {
        if o {
            blend(&mut rgb[i * 3..i * 3 + 3], OVERLAP, 0.6);
        }
    }

    // Chart outlines (face polygons, not triangulation diagonals).
    for (pi, m) in parts.iter().enumerate() {
        let col = PART_COLORS[pi % PART_COLORS.len()];
        for f in &m.faces {
            let Some(uvs) = stored_uvs(f, set) else { continue };
            for k in 0..uvs.len() {
                let a = uvs[k];
                let b = uvs[(k + 1) % uvs.len()];
                draw_line(&mut rgb, w, h, to_px(a[0] as f64, a[1] as f64), to_px(b[0] as f64, b[1] as f64), col);
            }
        }
    }

    let mut fb = Framebuffer { w, h, rgb, zbuf: Vec::new() };
    fb.draw_label(6, 4, if set == 0 { "UV0" } else { "UV1" });
    Ok(encode_png_rgb(w as u32, h as u32, &fb.rgb))
}
