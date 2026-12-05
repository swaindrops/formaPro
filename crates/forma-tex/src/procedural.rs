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
    // Brick-length units. The quarter-brick phase keeps joints off axis-aligned faces that
    // sit at round coordinates.
    let q = p * b.scale;
    let (row, fz) = cell(q.z / height);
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
