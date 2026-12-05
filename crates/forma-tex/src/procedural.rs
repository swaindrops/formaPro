//! Procedural textures evaluated at 3D object-space points.
//!
//! Every pattern returns a scalar `fac` in `0..=1` and an sRGB color. All randomness comes
//! from seeded integer hashing, and the arithmetic is limited to operations that are
//! bit-identical on every platform (see [`crate::detmath`]), so bakes are reproducible.
//!
//! Colors are display sRGB triples and are interpolated in sRGB space. Scalar targets
//! (roughness, metallic) use `fac` after the modifier chain.

use crate::detmath;
use forma_core::math::Vec3;

pub type Rgb = [f64; 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    #[inline]
    fn coord(self, p: Vec3) -> f64 {
        match self {
            Axis::X => p.x,
            Axis::Y => p.y,
            Axis::Z => p.z,
        }
    }
}

/// Result of evaluating a pattern or a whole [`Procedural`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub fac: f64,
    pub color: Rgb,
}

impl Sample {
    #[inline]
    fn grey(fac: f64) -> Self {
        let f = clamp01(fac);
        Self { fac: f, color: [f, f, f] }
    }
}

#[inline]
fn clamp01(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: Rgb, b: Rgb, t: f64) -> Rgb {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

// ---------------------------------------------------------------------------------------
// Hashing and gradient noise
// ---------------------------------------------------------------------------------------

/// Seeded integer hash of a lattice cell.
#[inline]
pub fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = seed ^ 0x9E37_79B9;
    for v in [x, y, z] {
        h ^= v as u32;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
    }
    h
}

/// Hash to a float in `[0, 1)`.
#[inline]
fn hash_unit(x: i32, y: i32, z: i32, seed: u32) -> f64 {
    f64::from(hash3(x, y, z, seed) >> 8) / 16_777_216.0
}

/// Lattice cell and fractional offset of a coordinate. Huge coordinates wrap.
#[inline]
fn cell(v: f64) -> (i32, f64) {
    let f = v.floor();
    (f as i64 as i32, v - f)
}

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn grad(h: u32, x: f64, y: f64, z: f64) -> f64 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

/// Seeded 3D Perlin gradient noise in roughly `-1..=1`. Zero at lattice points.
pub fn perlin3(p: Vec3, seed: u32) -> f64 {
    if !p.is_finite() {
        return 0.0;
    }
    let (ix, fx) = cell(p.x);
    let (iy, fy) = cell(p.y);
    let (iz, fz) = cell(p.z);
    let (u, v, w) = (fade(fx), fade(fy), fade(fz));
    let g = |dx: i32, dy: i32, dz: i32| {
        grad(
            hash3(ix.wrapping_add(dx), iy.wrapping_add(dy), iz.wrapping_add(dz), seed),
            fx - f64::from(dx),
            fy - f64::from(dy),
            fz - f64::from(dz),
        )
    };
    let x00 = lerp(g(0, 0, 0), g(1, 0, 0), u);
    let x10 = lerp(g(0, 1, 0), g(1, 1, 0), u);
    let x01 = lerp(g(0, 0, 1), g(1, 0, 1), u);
    let x11 = lerp(g(0, 1, 1), g(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w).clamp(-1.0, 1.0)
}

/// Fractal Brownian motion over [`perlin3`], normalized to `0..=1`.
///
/// `detail` is the (fractional) number of extra octaves, `roughness` the per-octave gain and
/// `lacunarity` the per-octave frequency factor, as in Blender's Noise Texture.
pub fn fbm(p: Vec3, detail: f64, roughness: f64, lacunarity: f64, seed: u32) -> f64 {
    let detail = if detail.is_finite() { detail.clamp(0.0, 15.0) } else { 0.0 };
    let roughness = if roughness.is_finite() { roughness.clamp(0.0, 1.0) } else { 0.5 };
    let lacunarity = if lacunarity.is_finite() { lacunarity.clamp(0.01, 16.0) } else { 2.0 };
    let whole = detail.floor();
    let mut freq = 1.0;
    let mut amp = 1.0;
    let mut max_amp = 0.0;
    let mut sum = 0.0;
    for octave in 0..=(whole as u32) {
        sum += perlin3(p * freq, seed.wrapping_add(octave)) * amp;
        max_amp += amp;
        amp *= roughness;
        freq *= lacunarity;
    }
    let base = 0.5 * sum / max_amp + 0.5;
    let rem = detail - whole;
    let out = if rem > 0.0 {
        let sum2 = sum + perlin3(p * freq, seed.wrapping_add(whole as u32 + 1)) * amp;
        lerp(base, 0.5 * sum2 / (max_amp + amp) + 0.5, rem)
    } else {
        base
    };
    clamp01(out)
}

/// Displace `p` by three decorrelated noise lookups.
fn distort(p: Vec3, amount: f64, seed: u32) -> Vec3 {
    if amount == 0.0 || !amount.is_finite() {
        return p;
    }
    let d = Vec3::new(
        perlin3(p + Vec3::new(13.5, 13.5, 13.5), seed ^ 0x51ED_270B),
        perlin3(p, seed ^ 0x2545_F491),
        perlin3(p - Vec3::new(13.5, 13.5, 13.5), seed ^ 0x7F4A_7C15),
    );
    p + d * amount
}

// ---------------------------------------------------------------------------------------
// Patterns
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise {
    pub scale: f64,
    pub detail: f64,
    pub roughness: f64,
    pub lacunarity: f64,
    pub distortion: f64,
    pub seed: u32,
}

impl Default for Noise {
    fn default() -> Self {
        Self { scale: 5.0, detail: 2.0, roughness: 0.5, lacunarity: 2.0, distortion: 0.0, seed: 0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoronoiOutput {
    /// `fac` is the distance to the nearest feature point (F1), color is grey.
    Distance,
    /// Color is a random color per cell, `fac` a random value per cell.
    Cell,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Voronoi {
    pub scale: f64,
    /// 0 gives a regular grid of cells, 1 fully random feature points.
    pub randomness: f64,
    pub output: VoronoiOutput,
    pub seed: u32,
}

impl Default for Voronoi {
    fn default() -> Self {
        Self { scale: 5.0, randomness: 1.0, output: VoronoiOutput::Distance, seed: 0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Checker {
    pub scale: f64,
    pub a: Rgb,
    pub b: Rgb,
}

impl Default for Checker {
    fn default() -> Self {
        Self { scale: 5.0, a: [0.8, 0.8, 0.8], b: [0.2, 0.2, 0.2] }
    }
}

/// Solid 3D brick: courses stack along Z, alternate courses shift by `offset` brick lengths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Brick {
    /// Bricks per model unit along the course.
    pub scale: f64,
    /// Mortar joint width as a fraction of the brick length.
    pub mortar: f64,
    /// Shift of every other course, in brick lengths (0.5 = running bond).
    pub offset: f64,
    /// Brick height and depth as fractions of the brick length.
    pub height: f64,
    pub depth: f64,
    /// Each brick takes a random mix of `a` and `b`.
    pub a: Rgb,
    pub b: Rgb,
    pub mortar_color: Rgb,
    pub seed: u32,
}

impl Default for Brick {
    fn default() -> Self {
        Self {
            scale: 5.0,
            mortar: 0.04,
            offset: 0.5,
            height: 0.5,
            depth: 0.5,
            a: [0.61, 0.29, 0.21],
            b: [0.72, 0.40, 0.29],
            mortar_color: [0.78, 0.76, 0.72],
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradientKind {
    Linear,
    Quadratic,
    Spherical,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gradient {
    pub kind: GradientKind,
    pub axis: Axis,
    pub scale: f64,
    /// Added after scaling, so `scale=1, offset=0.5` spans a unit object centered on the origin.
    pub offset: f64,
}

impl Default for Gradient {
    fn default() -> Self {
        Self { kind: GradientKind::Linear, axis: Axis::Z, scale: 1.0, offset: 0.5 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveKind {
    /// Parallel bands perpendicular to the axis.
    Bands,
    /// Concentric rings around the axis.
    Rings,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wave {
    pub kind: WaveKind,
    pub axis: Axis,
    /// Waves per model unit.
    pub scale: f64,
    pub distortion: f64,
    pub detail: f64,
    pub detail_scale: f64,
    pub roughness: f64,
    /// Phase offset in waves.
    pub phase: f64,
    pub seed: u32,
}

impl Default for Wave {
    fn default() -> Self {
        Self {
            kind: WaveKind::Bands,
            axis: Axis::X,
            scale: 5.0,
            distortion: 0.0,
            detail: 2.0,
            detail_scale: 1.0,
            roughness: 0.5,
            phase: 0.0,
            seed: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    Constant(Rgb),
    Noise(Noise),
    Voronoi(Voronoi),
    Checker(Checker),
    Brick(Brick),
    Gradient(Gradient),
    Wave(Wave),
}

impl Pattern {
    pub fn sample(&self, p: Vec3) -> Sample {
        if !p.is_finite() {
            return Sample::grey(0.0);
        }
        match self {
            Pattern::Constant(c) => Sample { fac: (c[0] + c[1] + c[2]) / 3.0, color: *c },
            Pattern::Noise(n) => {
                let q = distort(p * n.scale, n.distortion, n.seed);
                Sample::grey(fbm(q, n.detail, n.roughness, n.lacunarity, n.seed))
            }
            Pattern::Voronoi(v) => sample_voronoi(v, p),
            Pattern::Checker(c) => {
                // The small bias keeps faces lying exactly on a lattice plane stable.
                let q = p * c.scale + Vec3::splat(1e-6);
                let parity = cell(q.x).0.wrapping_add(cell(q.y).0).wrapping_add(cell(q.z).0) & 1;
                if parity == 0 {
                    Sample { fac: 1.0, color: c.a }
                } else {
                    Sample { fac: 0.0, color: c.b }
                }
            }
            Pattern::Brick(b) => sample_brick(b, p),
            Pattern::Gradient(g) => {
                let fac = match g.kind {
                    GradientKind::Linear => clamp01(g.axis.coord(p) * g.scale + g.offset),
                    GradientKind::Quadratic => {
                        let t = clamp01(g.axis.coord(p) * g.scale + g.offset);
                        t * t
                    }
                    GradientKind::Spherical => clamp01(1.0 - p.len() * g.scale),
                };
                Sample::grey(fac)
            }
            Pattern::Wave(w) => {
                let coord = match w.kind {
                    WaveKind::Bands => w.axis.coord(p),
                    WaveKind::Rings => {
                        let a = w.axis.coord(p);
                        (p.len_sq() - a * a).max(0.0).sqrt()
                    }
                };
                let mut n = coord * w.scale + w.phase;
                if w.distortion != 0.0 {
                    let f = fbm(p * w.detail_scale, w.detail, w.roughness, 2.0, w.seed);
                    n += w.distortion * (f * 2.0 - 1.0);
                }
                Sample::grey(0.5 - 0.5 * detmath::cos(n * detmath::TAU))
            }
        }
    }
}

fn sample_voronoi(v: &Voronoi, p: Vec3) -> Sample {
    let q = p * v.scale;
    if !q.is_finite() {
        return Sample::grey(0.0);
    }
    let randomness = clamp01(v.randomness);
    let (ix, fx) = cell(q.x);
    let (iy, fy) = cell(q.y);
    let (iz, fz) = cell(q.z);
    let mut best = f64::INFINITY;
    let mut best_cell = (ix, iy, iz);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (cx, cy, cz) = (ix.wrapping_add(dx), iy.wrapping_add(dy), iz.wrapping_add(dz));
                let jitter = |salt: u32| 0.5 + (hash_unit(cx, cy, cz, v.seed ^ salt) - 0.5) * randomness;
                let d = Vec3::new(
                    f64::from(dx) + jitter(0xA511_E9B3) - fx,
                    f64::from(dy) + jitter(0x63D8_3595) - fy,
                    f64::from(dz) + jitter(0x1B87_3593) - fz,
                );
                let dist = d.len_sq();
                // Strict `<` with a fixed scan order keeps ties deterministic.
                if dist < best {
                    best = dist;
                    best_cell = (cx, cy, cz);
                }
            }
        }
    }
    match v.output {
        VoronoiOutput::Distance => Sample::grey(best.sqrt()),
        VoronoiOutput::Cell => {
            let (cx, cy, cz) = best_cell;
            let color = [
                hash_unit(cx, cy, cz, v.seed ^ 0x0BAD_C0DE),
                hash_unit(cx, cy, cz, v.seed ^ 0x1234_ABCD),
                hash_unit(cx, cy, cz, v.seed ^ 0x7E57_F00D),
            ];
            Sample { fac: color[0], color }
        }
    }
}

fn sample_brick(b: &Brick, p: Vec3) -> Sample {
    let height = if b.height.is_finite() && b.height > 1e-6 { b.height } else { 0.5 };
    let depth = if b.depth.is_finite() && b.depth > 1e-6 { b.depth } else { 0.5 };
    // Brick-length units. The quarter-cell phase on every axis keeps joints off axis-aligned
    // faces that sit at round coordinates.
    let q = p * b.scale;
    let (row, fz) = cell(q.z / height + 0.25);
    let shift = if row & 1 != 0 { b.offset } else { 0.0 };
    let (bx, fx) = cell(q.x + 0.25 + shift);
    let (by, fy) = cell((q.y + 0.25 * depth) / depth + shift);
    let half = 0.5 * clamp01(b.mortar);
    let edge = |f: f64, size: f64| f.min(1.0 - f) * size;
    let joint = edge(fx, 1.0).min(edge(fy, depth)).min(edge(fz, height));
    if joint < half {
        return Sample { fac: 0.0, color: b.mortar_color };
    }
    let tint = hash_unit(bx, by, row, b.seed ^ 0xB81C_4B1D);
    Sample { fac: 0.5 + 0.5 * tint, color: lerp_rgb(b.a, b.b, tint) }
}

// ---------------------------------------------------------------------------------------
// Color ramp and modifier chain
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RampMode {
    Linear,
    Constant,
}

/// Color ramp with any number of stops, like Blender's ColorRamp node.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorRamp {
    stops: Vec<(f64, Rgb)>,
    pub mode: RampMode,
}

impl ColorRamp {
    /// Build a ramp from `(position, color)` stops. Positions are clamped to `0..=1` and the
    /// stops are sorted by position (stable, so equal positions keep their given order).
    pub fn new(stops: Vec<(f64, Rgb)>, mode: RampMode) -> Result<Self, String> {
        if stops.is_empty() {
            return Err("ramp needs at least one stop".into());
        }
        if stops.iter().any(|(t, c)| !t.is_finite() || c.iter().any(|v| !v.is_finite())) {
            return Err("ramp stops must be finite".into());
        }
        let mut stops: Vec<(f64, Rgb)> = stops.into_iter().map(|(t, c)| (clamp01(t), c)).collect();
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(Self { stops, mode })
    }

    /// Evenly spaced stops from the first color at 0 to the last at 1.
    pub fn evenly(colors: &[Rgb], mode: RampMode) -> Result<Self, String> {
        let n = colors.len();
        let stops = colors
            .iter()
            .enumerate()
            .map(|(i, c)| (if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 }, *c))
            .collect();
        Self::new(stops, mode)
    }

    pub fn stops(&self) -> &[(f64, Rgb)] {
        &self.stops
    }

    pub fn eval(&self, t: f64) -> Rgb {
        let t = clamp01(t);
        let Some(first) = self.stops.first() else {
            return [0.0; 3];
        };
        if t <= first.0 {
            return first.1;
        }
        for pair in self.stops.windows(2) {
            let (t0, c0) = pair[0];
            let (t1, c1) = pair[1];
            if t < t1 {
                return match self.mode {
                    RampMode::Constant => c0,
                    RampMode::Linear => {
                        let span = t1 - t0;
                        if span > 1e-12 {
                            lerp_rgb(c0, c1, (t - t0) / span)
                        } else {
                            c1
                        }
                    }
                };
            }
        }
        self.stops.last().map_or([0.0; 3], |s| s.1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Modifier {
    /// Map `fac` through a color ramp; `fac` becomes the mean of the resulting color.
    Ramp(ColorRamp),
    /// `1 - x` on `fac` and every color channel.
    Invert,
}

/// A pattern followed by a chain of modifiers. Parse one from text with
/// [`Procedural::parse`](crate::expr) or build it directly.
#[derive(Debug, Clone, PartialEq)]
pub struct Procedural {
    pub pattern: Pattern,
    pub modifiers: Vec<Modifier>,
}

impl Procedural {
    pub fn new(pattern: Pattern) -> Self {
        Self { pattern, modifiers: Vec::new() }
    }

    pub fn with(mut self, modifier: Modifier) -> Self {
        self.modifiers.push(modifier);
        self
    }

    /// Evaluate at an object-space point. `fac` and the color channels are in `0..=1`.
    pub fn sample(&self, p: Vec3) -> Sample {
        let mut s = self.pattern.sample(p);
        for m in &self.modifiers {
            match m {
                Modifier::Ramp(ramp) => {
                    s.color = ramp.eval(s.fac);
                    s.fac = (s.color[0] + s.color[1] + s.color[2]) / 3.0;
                }
                Modifier::Invert => {
                    s.fac = 1.0 - s.fac;
                    s.color = [1.0 - s.color[0], 1.0 - s.color[1], 1.0 - s.color[2]];
                }
            }
        }
        Sample {
            fac: clamp01(s.fac),
            color: [clamp01(s.color[0]), clamp01(s.color[1]), clamp01(s.color[2])],
        }
    }

    #[inline]
    pub fn color(&self, p: Vec3) -> Rgb {
        self.sample(p).color
    }

    #[inline]
    pub fn value(&self, p: Vec3) -> f64 {
        self.sample(p).fac
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detmath::to_u8;

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3))
    }

    /// 8-bit color and fac over a fixed 12x12x12 lattice of off-grid points.
    fn render(p: &Procedural) -> Vec<u8> {
        let mut out = Vec::new();
        for iz in 0..12 {
            for iy in 0..12 {
                for ix in 0..12 {
                    let q = Vec3::new(
                        f64::from(ix) * 0.173 - 0.91,
                        f64::from(iy) * 0.197 - 1.07,
                        f64::from(iz) * 0.211 - 0.83,
                    );
                    let s = p.sample(q);
                    assert!((0.0..=1.0).contains(&s.fac), "fac out of range: {}", s.fac);
                    assert!(s.color.iter().all(|c| (0.0..=1.0).contains(c)), "color out of range");
                    out.extend_from_slice(&[to_u8(s.color[0]), to_u8(s.color[1]), to_u8(s.color[2]), to_u8(s.fac)]);
                }
            }
        }
        out
    }

    fn all_patterns() -> Vec<(&'static str, Procedural)> {
        let ramp = ColorRamp::evenly(&[[0.17, 0.11, 0.05], [0.77, 0.6, 0.42]], RampMode::Linear).expect("ramp");
        vec![
            ("noise", Procedural::new(Pattern::Noise(Noise { scale: 3.0, detail: 3.5, distortion: 0.4, seed: 7, ..Noise::default() }))),
            ("noise_ramp", Procedural::new(Pattern::Noise(Noise::default())).with(Modifier::Ramp(ramp))),
            ("voronoi_f1", Procedural::new(Pattern::Voronoi(Voronoi { scale: 3.0, ..Voronoi::default() }))),
            ("voronoi_cell", Procedural::new(Pattern::Voronoi(Voronoi { scale: 3.0, randomness: 0.6, output: VoronoiOutput::Cell, seed: 3 }))),
            ("checker", Procedural::new(Pattern::Checker(Checker::default()))),
            ("brick", Procedural::new(Pattern::Brick(Brick { scale: 3.0, ..Brick::default() }))),
            ("gradient", Procedural::new(Pattern::Gradient(Gradient { kind: GradientKind::Quadratic, ..Gradient::default() }))),
            ("spherical", Procedural::new(Pattern::Gradient(Gradient { kind: GradientKind::Spherical, scale: 0.7, ..Gradient::default() }))),
            ("wave_bands", Procedural::new(Pattern::Wave(Wave { distortion: 0.8, ..Wave::default() }))),
            ("wave_rings", Procedural::new(Pattern::Wave(Wave { kind: WaveKind::Rings, axis: Axis::Z, scale: 2.0, ..Wave::default() })).with(Modifier::Invert)),
            ("constant", Procedural::new(Pattern::Constant([0.2, 0.4, 0.6]))),
        ]
    }

    #[test]
    fn outputs_match_golden_hashes() {
        // Golden FNV-1a hashes of the 8-bit output. A change here means baked textures change.
        let golden: [(&str, u64); 11] = GOLDEN;
        let got: Vec<(&str, u64)> = all_patterns().iter().map(|(n, p)| (*n, fnv1a(&render(p)))).collect();
        assert_eq!(got, golden.to_vec());
    }

    const GOLDEN: [(&str, u64); 11] = [
        ("noise", 0x44F9_160A_F52C_15C1),
        ("noise_ramp", 0xF955_772E_EE3F_4491),
        ("voronoi_f1", 0x1E5F_E3F5_1143_7DF9),
        ("voronoi_cell", 0xACB3_52A1_DEC5_39BC),
        ("checker", 0x130F_F806_0369_7C25),
        ("brick", 0x0DCA_1EE2_6BE7_267C),
        ("gradient", 0x1B8B_0ADA_8A01_81A5),
        ("spherical", 0xC5CE_CD7E_67EB_9C1D),
        ("wave_bands", 0xC8D9_CF6B_4E3C_220D),
        ("wave_rings", 0x7A7A_BF81_1001_5CC5),
        ("constant", 0xF9CB_AEA9_7F04_AE25),
    ];

    #[test]
    fn evaluation_is_repeatable_and_patterns_vary() {
        for (name, p) in all_patterns() {
            let a = render(&p);
            assert_eq!(a, render(&p), "{name} is not repeatable");
            if name != "constant" {
                let distinct: std::collections::BTreeSet<&[u8]> = a.chunks(4).collect();
                assert!(distinct.len() > 1, "{name} is constant over the lattice");
            }
        }
    }

    #[test]
    fn seeds_change_noise_and_non_finite_points_are_safe() {
        let a = Procedural::new(Pattern::Noise(Noise { seed: 1, ..Noise::default() }));
        let b = Procedural::new(Pattern::Noise(Noise { seed: 2, ..Noise::default() }));
        assert_ne!(render(&a), render(&b));
        for (_, p) in all_patterns() {
            for q in [Vec3::new(f64::NAN, 0.0, 0.0), Vec3::new(f64::INFINITY, 1.0, 2.0), Vec3::new(1e300, -1e300, 1e18)] {
                let s = p.sample(q);
                assert!(s.fac.is_finite() && s.color.iter().all(|c| c.is_finite()));
                assert!((0.0..=1.0).contains(&s.fac));
            }
        }
    }

    #[test]
    fn perlin_is_zero_on_the_lattice_bounded_and_continuous() {
        for i in -3..4 {
            assert_eq!(perlin3(Vec3::new(f64::from(i), f64::from(i * 2), 5.0), 9), 0.0);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..4000 {
            let t = f64::from(i);
            let p = Vec3::new(t * 0.0371, t * 0.0533 + 0.3, t * 0.0297 - 2.0);
            let v = perlin3(p, 0);
            lo = lo.min(v);
            hi = hi.max(v);
            let near = perlin3(p + Vec3::splat(1e-6), 0);
            assert!((v - near).abs() < 1e-4, "discontinuity at {p:?}");
        }
        assert!(lo < -0.5 && hi > 0.5, "range too narrow: {lo}..{hi}");
        assert!(lo >= -1.0 && hi <= 1.0);
    }

    #[test]
    fn fbm_detail_adds_fine_structure_and_stays_normalized() {
        let mut rough = 0.0;
        let mut smooth = 0.0;
        for i in 0..2000 {
            let p = Vec3::new(f64::from(i) * 0.01, 0.37, 0.71);
            let q = p + Vec3::new(0.01, 0.0, 0.0);
            rough += (fbm(p, 6.0, 0.7, 2.0, 0) - fbm(q, 6.0, 0.7, 2.0, 0)).abs();
            smooth += (fbm(p, 0.0, 0.7, 2.0, 0) - fbm(q, 0.0, 0.7, 2.0, 0)).abs();
            assert!((0.0..=1.0).contains(&fbm(p, 2.5, 0.5, 2.0, 4)));
        }
        assert!(rough > smooth * 1.5, "detail has no effect: {rough} vs {smooth}");
        // Fractional detail blends between the neighbouring whole octave counts.
        let p = Vec3::new(0.31, 0.62, 0.93);
        let (a, b, mid) = (fbm(p, 2.0, 0.5, 2.0, 0), fbm(p, 3.0, 0.5, 2.0, 0), fbm(p, 2.5, 0.5, 2.0, 0));
        assert!((mid - 0.5 * (a + b)).abs() < 1e-12);
        // Hostile parameters are clamped.
        assert!(fbm(p, f64::NAN, f64::NAN, f64::NAN, 0).is_finite());
        assert!(fbm(p, 1e9, -5.0, 0.0, 0).is_finite());
    }

    #[test]
    fn checker_alternates_between_its_two_colors() {
        let c = Checker { scale: 1.0, a: [1.0, 0.0, 0.0], b: [0.0, 0.0, 1.0] };
        let p = Procedural::new(Pattern::Checker(c));
        assert_eq!(p.color(Vec3::new(0.5, 0.5, 0.5)), c.a);
        assert_eq!(p.color(Vec3::new(1.5, 0.5, 0.5)), c.b);
        assert_eq!(p.color(Vec3::new(1.5, 1.5, 0.5)), c.a);
        assert_eq!(p.color(Vec3::new(-0.5, 0.5, 0.5)), c.b);
        assert_eq!(p.color(Vec3::new(1.5, 1.5, 1.5)), c.b);
        // A face lying exactly on a lattice plane is stable.
        assert_eq!(p.color(Vec3::new(0.5, 0.5, 1.0)), p.color(Vec3::new(0.7, 0.2, 1.0)));
    }

    #[test]
    fn brick_has_mortar_joints_tinted_bricks_and_a_running_bond() {
        let b = Brick { scale: 1.0, mortar: 0.1, ..Brick::default() };
        let p = Procedural::new(Pattern::Brick(b));
        // Cells are phased by a quarter: bricks span x in -0.25..0.75, courses z in -0.125..0.375.
        let center = p.sample(Vec3::new(0.25, 0.0, 0.125));
        assert!(center.fac >= 0.5);
        assert_ne!(center.color, b.mortar_color);
        // Horizontal joint between courses at z = 0.375.
        assert_eq!(p.sample(Vec3::new(0.25, 0.0, 0.375)).color, b.mortar_color);
        assert_eq!(p.sample(Vec3::new(0.25, 0.0, 0.375)).fac, 0.0);
        // Vertical joint at x = 0.75 in the even course, shifted by half a brick in the odd one.
        assert_eq!(p.sample(Vec3::new(0.75, 0.0, 0.125)).color, b.mortar_color);
        assert_ne!(p.sample(Vec3::new(0.75, 0.0, 0.625)).color, b.mortar_color);
        assert_eq!(p.sample(Vec3::new(0.25, 0.0, 0.625)).color, b.mortar_color);
        // No mortar when the joint width is zero.
        let solid = Procedural::new(Pattern::Brick(Brick { mortar: 0.0, ..b }));
        assert!(render(&solid).chunks(4).all(|px| px[3] >= 127));
        // Axis-aligned faces at round coordinates are not swallowed by a joint.
        let wall = Procedural::new(Pattern::Brick(Brick { scale: 4.0, ..Brick::default() }));
        for face in [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)] {
            for plane in [-0.75, -0.5, 0.5, 0.75, 1.0] {
                let on_face = (0..200)
                    .filter(|i| {
                        let (a, b) = (f64::from(*i) * 0.0071 - 0.7, f64::from(*i) * 0.0043 - 0.4);
                        let q = Vec3::new(
                            if face.x > 0.0 { plane } else { a },
                            if face.y > 0.0 { plane } else if face.x > 0.0 { a } else { b },
                            if face.z > 0.0 { plane } else { b },
                        );
                        wall.sample(q).fac > 0.0
                    })
                    .count();
                assert!(on_face > 120, "only {on_face} of 200 samples are brick on {face:?} = {plane}");
            }
        }
    }

    #[test]
    fn gradients_and_waves_have_the_documented_shape() {
        let lin = Procedural::new(Pattern::Gradient(Gradient { axis: Axis::X, ..Gradient::default() }));
        assert_eq!(lin.value(Vec3::new(-0.5, 9.0, 9.0)), 0.0);
        assert_eq!(lin.value(Vec3::new(0.0, 9.0, 9.0)), 0.5);
        assert_eq!(lin.value(Vec3::new(0.5, 9.0, 9.0)), 1.0);
        assert_eq!(lin.value(Vec3::new(7.0, 0.0, 0.0)), 1.0);
        let quad = Procedural::new(Pattern::Gradient(Gradient { kind: GradientKind::Quadratic, axis: Axis::Y, ..Gradient::default() }));
        assert_eq!(quad.value(Vec3::new(0.0, 0.0, 0.0)), 0.25);
        let sph = Procedural::new(Pattern::Gradient(Gradient { kind: GradientKind::Spherical, ..Gradient::default() }));
        assert_eq!(sph.value(Vec3::ZERO), 1.0);
        assert!((sph.value(Vec3::new(0.3, 0.0, 0.4)) - 0.5).abs() < 1e-12);
        assert_eq!(sph.value(Vec3::new(2.0, 0.0, 0.0)), 0.0);

        let bands = Procedural::new(Pattern::Wave(Wave { scale: 2.0, ..Wave::default() }));
        assert!(bands.value(Vec3::ZERO) < 1e-9);
        assert!((bands.value(Vec3::new(0.25, 3.0, -2.0)) - 1.0).abs() < 1e-9);
        assert!((bands.value(Vec3::new(0.1, 0.0, 0.0)) - bands.value(Vec3::new(0.6, 5.0, 5.0))).abs() < 1e-9);
        let rings = Procedural::new(Pattern::Wave(Wave { kind: WaveKind::Rings, axis: Axis::Z, scale: 1.0, ..Wave::default() }));
        let r = |x: f64, y: f64, z: f64| rings.value(Vec3::new(x, y, z));
        assert!((r(0.3, 0.4, 0.0) - r(0.5, 0.0, 9.0)).abs() < 1e-9);
        assert!((r(0.5, 0.0, 0.0) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn voronoi_distance_and_cells_behave() {
        // No randomness: feature points sit at cell centers.
        let grid = Procedural::new(Pattern::Voronoi(Voronoi { scale: 1.0, randomness: 0.0, ..Voronoi::default() }));
        assert!(grid.value(Vec3::new(0.5, 0.5, 0.5)) < 1e-12);
        assert!((grid.value(Vec3::new(0.5, 0.5, 0.9)) - 0.4).abs() < 1e-12);
        assert!((grid.value(Vec3::new(-0.5, 2.5, 0.75)) - 0.25).abs() < 1e-12);
        // Cell output is constant inside a cell and differs between cells.
        let cells = Procedural::new(Pattern::Voronoi(Voronoi { scale: 1.0, randomness: 0.0, output: VoronoiOutput::Cell, seed: 5 }));
        assert_eq!(cells.color(Vec3::new(0.3, 0.4, 0.6)), cells.color(Vec3::new(0.7, 0.6, 0.4)));
        assert_ne!(cells.color(Vec3::new(0.5, 0.5, 0.5)), cells.color(Vec3::new(1.5, 0.5, 0.5)));
        // F1 is continuous across cell borders with full randomness.
        let f1 = Procedural::new(Pattern::Voronoi(Voronoi { scale: 1.0, ..Voronoi::default() }));
        for i in 0..500 {
            let p = Vec3::new(f64::from(i) * 0.013, 0.4, 0.6);
            assert!((f1.value(p) - f1.value(p + Vec3::new(1e-6, 0.0, 0.0))).abs() < 1e-5);
        }
    }

    #[test]
    fn color_ramp_interpolates_sorts_and_validates() {
        let ramp = ColorRamp::new(vec![(1.0, [1.0, 1.0, 1.0]), (0.0, [0.0, 0.0, 0.0]), (0.5, [1.0, 0.0, 0.0])], RampMode::Linear).expect("ramp");
        assert_eq!(ramp.stops()[1].0, 0.5);
        assert_eq!(ramp.eval(0.0), [0.0; 3]);
        assert_eq!(ramp.eval(0.25), [0.5, 0.0, 0.0]);
        assert_eq!(ramp.eval(0.5), [1.0, 0.0, 0.0]);
        assert_eq!(ramp.eval(0.75), [1.0, 0.5, 0.5]);
        assert_eq!(ramp.eval(1.0), [1.0; 3]);
        assert_eq!(ramp.eval(-4.0), [0.0; 3]);
        assert_eq!(ramp.eval(9.0), [1.0; 3]);
        assert_eq!(ramp.eval(f64::NAN), [0.0; 3]);
        let stepped = ColorRamp { mode: RampMode::Constant, ..ramp };
        assert_eq!(stepped.eval(0.49), [0.0; 3]);
        assert_eq!(stepped.eval(0.5), [1.0, 0.0, 0.0]);
        assert_eq!(stepped.eval(0.99), [1.0, 0.0, 0.0]);
        assert_eq!(stepped.eval(1.0), [1.0; 3]);
        // Stops that do not reach the ends hold their color outside.
        let inner = ColorRamp::new(vec![(0.4, [0.2; 3]), (0.6, [0.8; 3])], RampMode::Linear).expect("ramp");
        assert_eq!(inner.eval(0.1), [0.2; 3]);
        assert_eq!(inner.eval(0.9), [0.8; 3]);
        assert_eq!(ColorRamp::evenly(&[[0.3; 3]], RampMode::Linear).expect("one").eval(0.7), [0.3; 3]);
        assert!(ColorRamp::new(Vec::new(), RampMode::Linear).is_err());
        assert!(ColorRamp::new(vec![(f64::NAN, [0.0; 3])], RampMode::Linear).is_err());
        // Ramp output drives the scalar value; invert flips it.
        let p = Procedural::new(Pattern::Constant([0.5; 3]))
            .with(Modifier::Ramp(ColorRamp::evenly(&[[0.2; 3], [0.6; 3]], RampMode::Linear).expect("ramp")));
        assert!((p.value(Vec3::ZERO) - 0.4).abs() < 1e-12);
        assert!((p.with(Modifier::Invert).value(Vec3::ZERO) - 0.6).abs() < 1e-12);
    }
}
