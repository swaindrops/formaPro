//! Platform-independent math helpers.
//!
//! `sin`, `cos` and `powf` come from the platform's libm and are not guaranteed to be
//! bit-identical across targets. Baked textures must be byte-identical everywhere, so the
//! baker uses these versions built only from IEEE-exact operations (`+ - * /`, `floor`,
//! `sqrt`). Rust never contracts them into fused multiply-adds.

pub const TAU: f64 = std::f64::consts::TAU;

/// Sine with ~1e-9 absolute accuracy, deterministic on every platform.
pub fn sin(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    // Reduce to turns in [-0.5, 0.5), then fold onto [-0.25, 0.25].
    let t = x / TAU;
    let mut t = t - (t + 0.5).floor();
    if t > 0.25 {
        t = 0.5 - t;
    } else if t < -0.25 {
        t = -0.5 - t;
    }
    let a = t * TAU;
    let a2 = a * a;
    // Taylor series to a^15; |a| <= pi/2 keeps the truncation error below 1e-11.
    a * (1.0
        + a2 * (-1.0 / 6.0
            + a2 * (1.0 / 120.0
                + a2 * (-1.0 / 5040.0
                    + a2 * (1.0 / 362_880.0
                        + a2 * (-1.0 / 39_916_800.0
                            + a2 * (1.0 / 6_227_020_800.0 + a2 * (-1.0 / 1_307_674_368_000.0))))))))
}

/// Cosine, deterministic on every platform.
#[inline]
pub fn cos(x: f64) -> f64 {
    sin(x + TAU * 0.25)
}

/// `x^k` for `x >= 0`, with `k` clamped to `0..=64` and quantized to 1/16 steps.
/// Built from squarings and square roots only.
pub fn pow_q16(x: f64, k: f64) -> f64 {
    if x.is_nan() || x <= 0.0 || x.is_infinite() {
        return 0.0;
    }
    let k = if k.is_finite() { k.clamp(0.0, 64.0) } else { 1.0 };
    let steps = (k * 16.0 + 0.5).floor() as u32;
    let mut int_part = steps / 16;
    let frac = steps % 16;
    let mut result = 1.0;
    let mut base = x;
    while int_part > 0 {
        if int_part & 1 == 1 {
            result *= base;
        }
        base *= base;
        int_part >>= 1;
    }
    let mut root = x;
    for bit in [8u32, 4, 2, 1] {
        root = root.sqrt();
        if frac & bit != 0 {
            result *= root;
        }
    }
    result
}

/// Quantize a unit-range value to 8 bits with rounding. NaN maps to 0.
#[inline]
pub fn to_u8(v: f64) -> u8 {
    if v.is_nan() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_cos_match_libm_closely() {
        for i in -2000..2000 {
            let x = f64::from(i) * 0.0137;
            assert!((sin(x) - x.sin()).abs() < 1e-9, "sin({x})");
            assert!((cos(x) - x.cos()).abs() < 1e-9, "cos({x})");
        }
        assert_eq!(sin(f64::NAN), 0.0);
        assert_eq!(sin(f64::INFINITY), 0.0);
    }

    #[test]
    fn pow_matches_powf_on_quantized_exponents() {
        for xi in 1..=20 {
            let x = f64::from(xi) / 20.0;
            for ki in 0..=160 {
                let k = f64::from(ki) / 16.0;
                assert!((pow_q16(x, k) - x.powf(k)).abs() < 1e-12, "{x}^{k}");
            }
        }
        assert_eq!(pow_q16(0.0, 2.0), 0.0);
        assert_eq!(pow_q16(-1.0, 2.0), 0.0);
        assert_eq!(pow_q16(f64::NAN, 2.0), 0.0);
    }

    #[test]
    fn to_u8_rounds_and_clamps() {
        assert_eq!(to_u8(0.5), 128);
        assert_eq!(to_u8(-3.0), 0);
        assert_eq!(to_u8(7.0), 255);
        assert_eq!(to_u8(f64::NAN), 0);
    }
}
