//! Bake targets. Each one reads a [`GBuffer`] and writes an RGBA8 [`RgbaMap`] whose chart
//! borders are extended by the island margin.
//!
//! Per-texel work runs on all available cores. Every texel is computed independently, so
//! the output does not depend on the thread count.

use crate::bvh::TriBvh;
use crate::core_bridge::{encode_png, sample_repeat, Image};
use crate::detmath::{self, to_u8};
use crate::dilate::dilate;
use crate::procedural::Procedural;
use crate::raster::{any_perpendicular, GBuffer, Texel};
use forma_core::math::{Aabb, Vec3};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// 8-bit RGBA image, row-major from the top-left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaMap {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaMap {
    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        self.data.get(i..i + 4).map(|p| [p[0], p[1], p[2], p[3]])
    }

    /// Encode as a PNG file.
    pub fn to_png(&self) -> Result<Vec<u8>, String> {
        encode_png(self.width, self.height, &self.data)
    }
}

/// Flat tangent-space normal `(0.5, 0.5, 1)`.
pub const FLAT_NORMAL: [u8; 4] = [128, 128, 255, 255];

/// Run `f` over every texel on all available cores. Results are in texel order and do not
/// depend on how the work is split.
fn par_texels<T, F>(gb: &GBuffer, f: F) -> Vec<T>
where
    T: Send + Default + Clone,
    F: Fn(usize, &Texel) -> T + Sync,
{
    const CHUNK: usize = 4096;
    let n = gb.texels.len();
    let mut out = vec![T::default(); n];
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 32);
    if threads == 1 || n <= CHUNK {
        for (i, (slot, texel)) in out.iter_mut().zip(&gb.texels).enumerate() {
            *slot = f(i, texel);
        }
        return out;
    }
    // Workers pull fixed-size chunks from a shared counter, so uneven charts stay balanced.
    let jobs: Vec<Mutex<(&mut [T], &[Texel])>> = out
        .chunks_mut(CHUNK)
        .zip(gb.texels.chunks(CHUNK))
        .map(Mutex::new)
        .collect();
    let next = AtomicUsize::new(0);
    let (f, jobs_ref, next_ref) = (&f, &jobs, &next);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(move || loop {
                let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs_ref.get(ci) else {
                    break;
                };
                // Each chunk is taken by exactly one worker; a poisoned lock only means
                // another worker panicked, and the data behind it is still ours to fill.
                let mut guard = job.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let (slots, texels) = &mut *guard;
                for (j, (slot, texel)) in slots.iter_mut().zip(texels.iter()).enumerate() {
                    *slot = f(ci * CHUNK + j, texel);
                }
            });
        }
    });
    drop(jobs);
    out
}

/// Write per-texel pixels into a map: covered texels take their pixel, everything else the
/// background, then chart borders are extended by `margin` texels.
fn build_map(gb: &GBuffer, pixels: &[[u8; 4]], background: [u8; 4], margin: u32) -> Result<RgbaMap, String> {
    if pixels.len() != gb.texels.len() {
        return Err("bake: pixel count does not match the G-buffer".into());
    }
    let mut data = Vec::with_capacity(pixels.len() * 4);
    for (px, texel) in pixels.iter().zip(&gb.texels) {
        data.extend_from_slice(if texel.covered { px } else { &background });
    }
    let covered = gb.coverage();
    dilate(&mut data, 4, &covered, gb.width as usize, gb.height as usize, margin)?;
    Ok(RgbaMap { width: gb.width, height: gb.height, data })
}

fn check_layer(gb: &GBuffer, name: &str, layer: Option<&[f32]>) -> Result<(), String> {
    match layer {
        Some(l) if l.len() != gb.texels.len() => Err(format!(
            "bake: {name} layer has {} values, expected {}",
            l.len(),
            gb.texels.len()
        )),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------
// Procedurals
// ---------------------------------------------------------------------------------------

/// Bake a procedural's color (sRGB) at every covered texel's object-space position.
pub fn bake_procedural_color(gb: &GBuffer, procedural: &Procedural, margin: u32) -> Result<RgbaMap, String> {
    let pixels = par_texels(gb, |_, t| {
        if !t.covered {
            return [0u8; 4];
        }
        let c = procedural.color(t.position);
        [to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), 255]
    });
    build_map(gb, &pixels, [0, 0, 0, 255], margin)
}

/// Evaluate a procedural's scalar output per texel (0 where uncovered), e.g. for roughness
/// or metallic. Feed the result to [`pack_orm`] or [`scalar_to_map`].
pub fn bake_procedural_scalar(gb: &GBuffer, procedural: &Procedural) -> Vec<f32> {
    par_texels(gb, |_, t| if t.covered { procedural.value(t.position) as f32 } else { 0.0 })
}

/// Pack scalar layers into a glTF ORM image: R = occlusion, G = roughness, B = metallic.
/// A missing layer is written as 1.0 so the material's factor passes through unchanged.
pub fn pack_orm(
    gb: &GBuffer,
    occlusion: Option<&[f32]>,
    roughness: Option<&[f32]>,
    metallic: Option<&[f32]>,
    margin: u32,
) -> Result<RgbaMap, String> {
    check_layer(gb, "occlusion", occlusion)?;
    check_layer(gb, "roughness", roughness)?;
    check_layer(gb, "metallic", metallic)?;
    let channel = |layer: Option<&[f32]>, i: usize| layer.map_or(255, |l| to_u8(f64::from(l[i])));
    let pixels: Vec<[u8; 4]> = (0..gb.texels.len())
        .map(|i| [channel(occlusion, i), channel(roughness, i), channel(metallic, i), 255])
        .collect();
    build_map(gb, &pixels, [255, 255, 255, 255], margin)
}

/// Write one scalar layer as a grey image.
pub fn scalar_to_map(gb: &GBuffer, layer: &[f32], margin: u32) -> Result<RgbaMap, String> {
    check_layer(gb, "scalar", Some(layer))?;
    let pixels: Vec<[u8; 4]> = layer
        .iter()
        .map(|&v| {
            let g = to_u8(f64::from(v));
            [g, g, g, 255]
        })
        .collect();
    build_map(gb, &pixels, [255, 255, 255, 255], margin)
}

// ---------------------------------------------------------------------------------------
// Blended box projection
// ---------------------------------------------------------------------------------------

/// Box projection settings, like Blender's Image Texture node set to Box with Blend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxProjection {
    /// Model units per image repeat.
    pub scale: f64,
    /// 0 gives hard seams between the three projections, 1 the widest cross-fade.
    pub blend: f64,
}

impl Default for BoxProjection {
    fn default() -> Self {
        Self { scale: 1.0, blend: 0.2 }
    }
}

/// Per-axis blend weights (summing to 1) for a unit normal.
pub fn box_weights(normal: Vec3, blend: f64) -> [f64; 3] {
    let a = [normal.x.abs(), normal.y.abs(), normal.z.abs()];
    let blend = if blend.is_finite() { blend.clamp(0.0, 1.0) } else { 0.0 };
    let dominant = || {
        let mut best = 0;
        for i in 1..3 {
            if a[i] > a[best] {
                best = i;
            }
        }
        let mut w = [0.0; 3];
        w[best] = 1.0;
        w
    };
    if blend < 1.0 / 64.0 {
        return dominant();
    }
    let sharpness = 1.0 / blend;
    let w = [
        detmath::pow_q16(a[0], sharpness),
        detmath::pow_q16(a[1], sharpness),
        detmath::pow_q16(a[2], sharpness),
    ];
    let sum = w[0] + w[1] + w[2];
    if sum > 1e-300 && sum.is_finite() {
        [w[0] / sum, w[1] / sum, w[2] / sum]
    } else {
        dominant()
    }
}

/// Image UVs of the three axis projections of `p`, each upright and unmirrored when its
/// face is viewed from outside (Z up for the side faces, +Y up for top and bottom).
pub fn box_uvs(p: Vec3, normal: Vec3, scale: f64) -> [[f64; 2]; 3] {
    let s = if scale.is_finite() && scale.abs() > 1e-12 { 1.0 / scale } else { 1.0 };
    let sx = if normal.x < 0.0 { -1.0 } else { 1.0 };
    let sy = if normal.y < 0.0 { -1.0 } else { 1.0 };
    let sz = if normal.z < 0.0 { -1.0 } else { 1.0 };
    [
        [sx * p.y * s, -p.z * s],
        [-sy * p.x * s, -p.z * s],
        [sz * p.x * s, -p.y * s],
    ]
}

/// Bake a blended box projection of `image` (treated as sRGB color) into a base color map.
pub fn bake_box_projection(
    gb: &GBuffer,
    image: &Image,
    projection: BoxProjection,
    margin: u32,
) -> Result<RgbaMap, String> {
    if !projection.scale.is_finite() || projection.scale <= 0.0 {
        return Err("box projection scale must be greater than 0".into());
    }
    if image.width == 0 || image.height == 0 || image.data.len() < image.width as usize * image.height as usize * 4 {
        return Err("box projection image is empty or malformed".into());
    }
    let pixels = par_texels(gb, |_, t| {
        if !t.covered {
            return [0u8; 4];
        }
        let n = t.normal_vec();
        let w = box_weights(n, projection.blend);
        let uvs = box_uvs(t.position, n, projection.scale);
        let mut c = [0.0f64; 3];
        for axis in 0..3 {
            if w[axis] > 0.0 {
                let s = sample_repeat(image, uvs[axis][0], uvs[axis][1]);
                for (ch, acc) in c.iter_mut().enumerate() {
                    *acc += s[ch] * w[axis];
                }
            }
        }
        [to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), 255]
    });
    build_map(gb, &pixels, [0, 0, 0, 255], margin)
}

// ---------------------------------------------------------------------------------------
// Ambient occlusion
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AoSettings {
    /// Cosine-weighted hemisphere rays per texel.
    pub samples: u32,
    /// Rays stop after this distance. `0` or less means unlimited.
    pub max_distance: f64,
    /// Ray origins are lifted off the surface by this much. `0` or less picks
    /// `1e-4 x` the scene's bounding-box diagonal.
    pub offset: f64,
}

impl Default for AoSettings {
    fn default() -> Self {
        Self { samples: 32, max_distance: 0.5, offset: 0.0 }
    }
}

#[inline]
fn radical_inverse_2(i: u32) -> f64 {
    f64::from(i.reverse_bits() >> 8) / 16_777_216.0
}

#[inline]
fn texel_hash(i: usize, salt: u32) -> f64 {
    let mut h = (i as u64 as u32) ^ ((i as u64 >> 32) as u32) ^ salt;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    f64::from(h >> 8) / 16_777_216.0
}

/// Ambient occlusion per texel: 1 = fully open, 0 = fully occluded (1 where uncovered).
/// `scene` holds the occluders, normally the baked mesh itself plus any other parts.
pub fn bake_ao(gb: &GBuffer, scene: &TriBvh, settings: &AoSettings) -> Result<Vec<f32>, String> {
    if settings.samples == 0 || settings.samples > 4096 {
        return Err(format!("ao samples must be between 1 and 4096, got {}", settings.samples));
    }
    let n = settings.samples;
    let max_t = if settings.max_distance.is_finite() && settings.max_distance > 0.0 {
        settings.max_distance
    } else {
        f64::INFINITY
    };
    let offset = if settings.offset.is_finite() && settings.offset > 0.0 {
        settings.offset
    } else {
        let bb = scene.root_aabb();
        let diag = if bb.is_valid() { bb.size().len() } else { 1.0 };
        (diag * 1e-4).max(1e-9)
    };
    Ok(par_texels(gb, |i, t| {
        if !t.covered {
            return 1.0f32;
        }
        let normal = t.normal_vec();
        let geo = {
            let g = gb.geometric_normal(t);
            if g.dot(normal) < 0.0 { -g } else { g }
        };
        let tangent = any_perpendicular(normal);
        let bitangent = normal.cross(tangent);
        let origin = t.position + geo * offset;
        // Per-texel Cranley-Patterson rotation decorrelates neighbouring texels.
        let (r1, r2) = (texel_hash(i, 0x68E3_1DA4), texel_hash(i, 0xB529_7A4D));
        let mut blocked = 0u32;
        for s in 0..n {
            let mut u1 = (f64::from(s) + r1) / f64::from(n);
            if u1 >= 1.0 {
                u1 -= 1.0;
            }
            let mut u2 = radical_inverse_2(s) + r2;
            if u2 >= 1.0 {
                u2 -= 1.0;
            }
            let r = u1.sqrt();
            let phi = detmath::TAU * u2;
            let local_z = (1.0 - u1).max(0.0).sqrt();
            let mut dir = tangent * (r * detmath::cos(phi)) + bitangent * (r * detmath::sin(phi)) + normal * local_z;
            // Keep rays above the real surface when the shading normal leans away from it.
            let below = dir.dot(geo);
            if below < 0.0 {
                dir = dir - geo * (2.0 * below);
            }
            if scene.occluded(origin, dir, 0.0, max_t) {
                blocked += 1;
            }
        }
        1.0 - blocked as f32 / n as f32
    }))
}

// ---------------------------------------------------------------------------------------
// Normals and positions
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalSpace {
    /// Tangent space of the low mesh, +Y up (glTF `normalTexture`).
    Tangent,
    /// Object space, `rgb = normal * 0.5 + 0.5`.
    Object,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalBakeSettings {
    /// Cage extrusion: rays start this far outside the low surface along its normal and
    /// travel inward, like Blender's "Selected to Active" bake.
    pub cage: f64,
    /// How far below the low surface a ray may travel. `None` means the cage distance.
    pub depth: Option<f64>,
    pub space: NormalSpace,
}

impl Default for NormalBakeSettings {
    fn default() -> Self {
        Self { cage: 0.02, depth: None, space: NormalSpace::Tangent }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NormalBakeStats {
    pub hits: usize,
    /// Covered texels whose ray found no front-facing high-poly surface (written flat).
    pub misses: usize,
}

#[inline]
fn encode_unit(v: Vec3) -> [u8; 4] {
    [to_u8(v.x * 0.5 + 0.5), to_u8(v.y * 0.5 + 0.5), to_u8(v.z * 0.5 + 0.5), 255]
}

/// Bake the normals of a high-resolution mesh (`high`) onto the low mesh behind `gb`.
/// Texels whose ray misses get a flat normal (tangent space) or the low mesh's own normal
/// (object space).
pub fn bake_normal_from_high(
    gb: &GBuffer,
    high: &TriBvh,
    settings: &NormalBakeSettings,
    margin: u32,
) -> Result<(RgbaMap, NormalBakeStats), String> {
    if !settings.cage.is_finite() || settings.cage < 0.0 {
        return Err("normal bake cage distance must be 0 or greater".into());
    }
    let depth = match settings.depth {
        Some(d) if d.is_finite() && d >= 0.0 => d,
        Some(_) => return Err("normal bake depth must be 0 or greater".into()),
        None => settings.cage,
    };
    let reach = settings.cage + depth;
    if reach <= 0.0 {
        return Err("normal bake needs a cage or depth greater than 0".into());
    }
    let space = settings.space;
    let results = par_texels(gb, |_, t| {
        if !t.covered {
            return ([0u8; 4], false);
        }
        let n = t.normal_vec();
        let origin = t.position + n * settings.cage;
        let dir = -n;
        // First front-facing surface along the ray; skip back faces a few times.
        let mut start = 0.0;
        let mut found = None;
        for _ in 0..8 {
            let Some(hit) = high.raycast(origin, dir, start, reach + 1e-9 * reach.max(1.0)) else {
                break;
            };
            if hit.normal.dot(n) > 0.0 {
                found = Some(hit.shading_normal);
                break;
            }
            start = hit.t + 1e-9 * hit.t.abs().max(1.0);
        }
        match (found, space) {
            (Some(hn), NormalSpace::Object) => (encode_unit(hn), true),
            (Some(hn), NormalSpace::Tangent) => {
                let v = Vec3::new(hn.dot(t.tangent_vec()), hn.dot(t.bitangent_vec()), hn.dot(n));
                if v.len_sq() > 1e-18 {
                    (encode_unit(v.normalized()), true)
                } else {
                    (FLAT_NORMAL, true)
                }
            }
            (None, NormalSpace::Object) => (encode_unit(n), false),
            (None, NormalSpace::Tangent) => (FLAT_NORMAL, false),
        }
    });
    let mut stats = NormalBakeStats::default();
    let mut pixels = Vec::with_capacity(results.len());
    for ((px, hit), texel) in results.into_iter().zip(&gb.texels) {
        if texel.covered {
            if hit {
                stats.hits += 1;
            } else {
                stats.misses += 1;
            }
        }
        pixels.push(px);
    }
    let background = match space {
        NormalSpace::Tangent => FLAT_NORMAL,
        NormalSpace::Object => [128, 128, 128, 255],
    };
    Ok((build_map(gb, &pixels, background, margin)?, stats))
}

/// Object-space shading normals of the mesh itself, `rgb = normal * 0.5 + 0.5`.
pub fn bake_object_normals(gb: &GBuffer, margin: u32) -> Result<RgbaMap, String> {
    let pixels: Vec<[u8; 4]> = gb.texels.iter().map(|t| encode_unit(t.normal_vec())).collect();
    build_map(gb, &pixels, [128, 128, 128, 255], margin)
}

/// Bounding box of the covered texels' positions.
pub fn covered_bounds(gb: &GBuffer) -> Aabb {
    let mut bb = Aabb::empty();
    for t in gb.texels.iter().filter(|t| t.covered) {
        bb.include(t.position);
    }
    bb
}

/// Object-space positions normalized to the returned bounding box:
/// `rgb = (position - min) / (max - min)` per axis.
pub fn bake_positions(gb: &GBuffer, margin: u32) -> Result<(RgbaMap, Aabb), String> {
    let bb = covered_bounds(gb);
    let (min, size) = if bb.is_valid() { (bb.min, bb.size()) } else { (Vec3::ZERO, Vec3::ZERO) };
    let norm = |v: f64, lo: f64, span: f64| if span > 1e-300 { (v - lo) / span } else { 0.5 };
    let pixels: Vec<[u8; 4]> = gb
        .texels
        .iter()
        .map(|t| {
            let p = t.position;
            [
                to_u8(norm(p.x, min.x, size.x)),
                to_u8(norm(p.y, min.y, size.y)),
                to_u8(norm(p.z, min.z, size.z)),
                255,
            ]
        })
        .collect();
    Ok((build_map(gb, &pixels, [0, 0, 0, 255], margin)?, bb))
}
