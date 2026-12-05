//! Text syntax for procedural textures, used by the `forma-tex` command line.
//!
//! ```text
//! expr     := source ( '|' modifier )*
//! source   := pattern '(' args ')' | color
//! pattern  := noise | voronoi | checker | brick | gradient | wave
//! modifier := ramp '(' stops [, mode=linear|constant] ')' | invert
//! stops    := stop ( ',' stop )*          stop := [ position ':' ] color
//! color    := '#rgb' | '#rrggbb' | number (grey, 0..1) | '(' r ',' g ',' b ')'
//! args     := name '=' value, comma separated; a leading bare number is `scale`
//! ```
//!
//! Examples: `noise(scale=8, detail=4, roughness=0.5) | ramp(#2b1d0e, #c49a6c)`,
//! `brick(scale=4)`, `voronoi(scale=6, output=cell)`, `wave(scale=3, type=rings, axis=z)`,
//! `noise(12) | ramp(0.35, 0.8)` (a scalar range for roughness), `0.25` (a constant).

use crate::procedural::{
    Axis, Brick, Checker, ColorRamp, Gradient, GradientKind, Modifier, Noise, Pattern, Procedural,
    RampMode, Rgb, Voronoi, VoronoiOutput, Wave, WaveKind,
};

/// One-screen syntax reference shown by `forma-tex --help` and in parse errors.
pub const SYNTAX_HELP: &str = "\
Procedural expressions:  <source> [| <modifier> ...]
  Sources (a leading bare number is scale; every pattern takes seed=0):
    noise(scale=5, detail=2, roughness=0.5, lacunarity=2, distortion=0)
    voronoi(scale=5, randomness=1, output=distance|cell)
    checker(scale=5, a=#cccccc, b=#333333)
    brick(scale=5, mortar=0.04, offset=0.5, height=0.5, depth=0.5, a=#9c4a36, b=#b8664a, mortar_color=#c7c2b8)
    gradient(type=linear|quadratic|spherical, axis=x|y|z, scale=1, offset=0.5)
    wave(type=bands|rings, axis=x|y|z, scale=5, distortion=0, detail=2, detail_scale=1, roughness=0.5, phase=0)
    <color>                      constant
  Modifiers:
    ramp(<stop>, <stop>, ..., mode=linear|constant)   stop = <color> or <pos>:<color>, pos in 0..1
    invert
  Colors: #rgb, #rrggbb, a number 0..1 (grey), or (r, g, b) with channels 0..1. Colors are sRGB.
  Examples:
    noise(scale=8, detail=4, roughness=0.5) | ramp(#2b1d0e, #c49a6c)
    brick(scale=4, mortar=0.05)
    noise(12) | ramp(0.35, 0.8)          scalar range, e.g. for --roughness";

impl Procedural {
    /// Parse a procedural expression. See the [module docs](crate::expr) for the syntax.
    pub fn parse(src: &str) -> Result<Self, String> {
        parse(src)
    }
}

/// Parse a procedural expression.
pub fn parse(src: &str) -> Result<Procedural, String> {
    let stages = split_top(src, '|')?;
    let mut iter = stages.iter().map(|s| s.trim());
    let first = iter.next().unwrap_or("");
    if first.is_empty() {
        return Err("empty procedural expression".into());
    }
    let mut out = Procedural::new(parse_source(first)?);
    for stage in iter {
        if stage.is_empty() {
            return Err("empty stage after '|'".into());
        }
        out.modifiers.push(parse_modifier(stage)?);
    }
    Ok(out)
}

/// Split on `sep` outside parentheses.
fn split_top(src: &str, sep: char) -> Result<Vec<&str>, String> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, ch) in src.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| format!("unbalanced ')' in '{}'", src.trim()))?;
            }
            c if c == sep && depth == 0 => {
                parts.push(&src[start..i]);
                start = i + ch.len_utf8();
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(format!("missing ')' in '{}'", src.trim()));
    }
    parts.push(&src[start..]);
    Ok(parts)
}

/// Split `name(args)` into its name and argument text. A bare `name` has no arguments.
fn split_call(stage: &str) -> Result<Option<(&str, &str)>, String> {
    let Some(open) = stage.find('(') else {
        let is_ident = !stage.is_empty()
            && stage.chars().all(|c| c.is_ascii_alphabetic() || c == '_');
        return Ok(is_ident.then_some((stage, "")));
    };
    let name = stage[..open].trim();
    if name.is_empty() {
        return Ok(None); // "(r, g, b)" color tuple
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("bad name '{name}'"));
    }
    let rest = stage[open + 1..].trim_end();
    let Some(inner) = rest.strip_suffix(')') else {
        return Err(format!("expected ')' at the end of '{stage}'"));
    };
    Ok(Some((name, inner)))
}

struct Args<'a> {
    call: &'a str,
    positional: Vec<&'a str>,
    named: Vec<(&'a str, &'a str, bool)>,
}

impl<'a> Args<'a> {
    fn parse(call: &'a str, inner: &'a str) -> Result<Self, String> {
        let mut positional = Vec::new();
        let mut named = Vec::new();
        if !inner.trim().is_empty() {
            for item in split_top(inner, ',')? {
                let item = item.trim();
                if item.is_empty() {
                    return Err(format!("{call}: empty argument"));
                }
                match split_top(item, '=')?.as_slice() {
                    [value] => {
                        if !named.is_empty() {
                            return Err(format!("{call}: positional argument '{value}' after a named one"));
                        }
                        positional.push(value.trim());
                    }
                    [key, value] => named.push((key.trim(), value.trim(), false)),
                    _ => return Err(format!("{call}: bad argument '{item}'")),
                }
            }
        }
        Ok(Self { call, positional, named })
    }

    fn take(&mut self, key: &str) -> Option<&'a str> {
        let mut found = None;
        for entry in &mut self.named {
            if entry.0 == key {
                entry.2 = true;
                found = Some(entry.1);
            }
        }
        found
    }

    fn number(&mut self, key: &str, default: f64) -> Result<f64, String> {
        match self.take(key) {
            None => Ok(default),
            Some(v) => parse_number(v).ok_or_else(|| format!("{}: {key}= expects a number, got '{v}'", self.call)),
        }
    }

    /// `scale`, also accepted as the single leading positional argument.
    fn scale(&mut self, default: f64) -> Result<f64, String> {
        let positional = match self.positional.as_slice() {
            [] => None,
            [v] => Some(
                parse_number(v)
                    .ok_or_else(|| format!("{}: scale expects a number, got '{v}'", self.call))?,
            ),
            _ => return Err(format!("{}: only scale may be given without a name", self.call)),
        };
        let named = self.take("scale");
        match (positional, named) {
            (Some(_), Some(_)) => Err(format!("{}: scale given twice", self.call)),
            (Some(v), None) => Ok(v),
            (None, Some(v)) => parse_number(v)
                .ok_or_else(|| format!("{}: scale= expects a number, got '{v}'", self.call)),
            (None, None) => Ok(default),
        }
    }

    fn seed(&mut self) -> Result<u32, String> {
        let v = self.number("seed", 0.0)?;
        if v < 0.0 || v > f64::from(u32::MAX) || v.fract() != 0.0 {
            return Err(format!("{}: seed= expects a non-negative integer", self.call));
        }
        Ok(v as u32)
    }

    fn color(&mut self, key: &str, default: Rgb) -> Result<Rgb, String> {
        match self.take(key) {
            None => Ok(default),
            Some(v) => parse_color(v).map_err(|e| format!("{}: {key}= {e}", self.call)),
        }
    }

    fn axis(&mut self, default: Axis) -> Result<Axis, String> {
        match self.take("axis").map(str::to_ascii_lowercase).as_deref() {
            None => Ok(default),
            Some("x") => Ok(Axis::X),
            Some("y") => Ok(Axis::Y),
            Some("z") => Ok(Axis::Z),
            Some(other) => Err(format!("{}: axis= expects x, y or z, got '{other}'", self.call)),
        }
    }

    fn choice<T: Copy>(&mut self, key: &str, default: T, options: &[(&str, T)]) -> Result<T, String> {
        let Some(v) = self.take(key) else {
            return Ok(default);
        };
        let lower = v.trim_matches('"').to_ascii_lowercase();
        options
            .iter()
            .find(|(name, _)| *name == lower)
            .map(|(_, value)| *value)
            .ok_or_else(|| {
                let names: Vec<&str> = options.iter().map(|(n, _)| *n).collect();
                format!("{}: {key}= expects one of {}, got '{v}'", self.call, names.join(", "))
            })
    }

    /// Fail on arguments nobody consumed.
    fn finish(self) -> Result<(), String> {
        match self.named.iter().find(|(_, _, used)| !used) {
            Some((key, _, _)) => Err(format!("{}: unknown argument '{key}'", self.call)),
            None => Ok(()),
        }
    }
}

fn parse_number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse `#rgb`, `#rrggbb`, a grey level `0..1`, or `(r, g, b)`.
pub fn parse_color(s: &str) -> Result<Rgb, String> {
    let s = s.trim().trim_matches('"');
    if let Some(hex) = s.strip_prefix('#') {
        let digits: Option<Vec<u32>> = hex.chars().map(|c| c.to_digit(16)).collect();
        return match digits.as_deref() {
            Some([r, g, b]) => Ok([f64::from(*r) / 15.0, f64::from(*g) / 15.0, f64::from(*b) / 15.0]),
            Some([r1, r0, g1, g0, b1, b0]) => Ok([
                f64::from(r1 * 16 + r0) / 255.0,
                f64::from(g1 * 16 + g0) / 255.0,
                f64::from(b1 * 16 + b0) / 255.0,
            ]),
            _ => Err(format!("bad hex color '{s}' (use #rgb or #rrggbb)")),
        };
    }
    if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let parts: Option<Vec<f64>> = inner.split(',').map(parse_number).collect();
        return match parts.as_deref() {
            Some([r, g, b]) if [r, g, b].iter().all(|v| (0.0..=1.0).contains(*v)) => Ok([*r, *g, *b]),
            _ => Err(format!("bad color '{s}' (use (r, g, b) with channels in 0..1)")),
        };
    }
    match parse_number(s) {
        Some(v) if (0.0..=1.0).contains(&v) => Ok([v, v, v]),
        Some(_) => Err(format!("grey level '{s}' must be in 0..1")),
        None => Err(format!("bad color '{s}' (use #rgb, #rrggbb, a number 0..1, or (r, g, b))")),
    }
}

fn positive(call: &str, key: &str, v: f64) -> Result<f64, String> {
    if v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{call}: {key} must be greater than 0"))
    }
}

fn parse_source(stage: &str) -> Result<Pattern, String> {
    let Some((name, inner)) = split_call(stage)? else {
        return parse_color(stage).map(Pattern::Constant);
    };
    let lower = name.to_ascii_lowercase();
    let mut a = Args::parse(name, inner)?;
    let pattern = match lower.as_str() {
        "noise" => {
            let d = Noise::default();
            Pattern::Noise(Noise {
                scale: a.scale(d.scale)?,
                detail: a.number("detail", d.detail)?.clamp(0.0, 15.0),
                roughness: a.number("roughness", d.roughness)?.clamp(0.0, 1.0),
                lacunarity: positive(name, "lacunarity", a.number("lacunarity", d.lacunarity)?)?,
                distortion: a.number("distortion", d.distortion)?,
                seed: a.seed()?,
            })
        }
        "voronoi" => {
            let d = Voronoi::default();
            Pattern::Voronoi(Voronoi {
                scale: a.scale(d.scale)?,
                randomness: a.number("randomness", d.randomness)?.clamp(0.0, 1.0),
                output: a.choice(
                    "output",
                    d.output,
                    &[("distance", VoronoiOutput::Distance), ("f1", VoronoiOutput::Distance), ("cell", VoronoiOutput::Cell), ("color", VoronoiOutput::Cell)],
                )?,
                seed: a.seed()?,
            })
        }
        "checker" => {
            let d = Checker::default();
            Pattern::Checker(Checker {
                scale: a.scale(d.scale)?,
                a: a.color("a", d.a)?,
                b: a.color("b", d.b)?,
            })
        }
        "brick" => {
            let d = Brick::default();
            Pattern::Brick(Brick {
                scale: a.scale(d.scale)?,
                mortar: a.number("mortar", d.mortar)?.clamp(0.0, 1.0),
                offset: a.number("offset", d.offset)?,
                height: positive(name, "height", a.number("height", d.height)?)?,
                depth: positive(name, "depth", a.number("depth", d.depth)?)?,
                a: a.color("a", d.a)?,
                b: a.color("b", d.b)?,
                mortar_color: a.color("mortar_color", d.mortar_color)?,
                seed: a.seed()?,
            })
        }
        "gradient" => {
            let d = Gradient::default();
            Pattern::Gradient(Gradient {
                kind: a.choice(
                    "type",
                    d.kind,
                    &[("linear", GradientKind::Linear), ("quadratic", GradientKind::Quadratic), ("spherical", GradientKind::Spherical)],
                )?,
                axis: a.axis(d.axis)?,
                scale: a.scale(d.scale)?,
                offset: a.number("offset", d.offset)?,
            })
        }
        "wave" => {
            let d = Wave::default();
            Pattern::Wave(Wave {
                kind: a.choice("type", d.kind, &[("bands", WaveKind::Bands), ("rings", WaveKind::Rings)])?,
                axis: a.axis(d.axis)?,
                scale: a.scale(d.scale)?,
                distortion: a.number("distortion", d.distortion)?,
                detail: a.number("detail", d.detail)?.clamp(0.0, 15.0),
                detail_scale: a.number("detail_scale", d.detail_scale)?,
                roughness: a.number("roughness", d.roughness)?.clamp(0.0, 1.0),
                phase: a.number("phase", d.phase)?,
                seed: a.seed()?,
            })
        }
        "ramp" | "invert" => {
            return Err(format!("'{name}' is a modifier; start with a pattern or a color, e.g. noise(8) | {stage}"));
        }
        _ => {
            return Err(format!(
                "unknown pattern '{name}' (expected noise, voronoi, checker, brick, gradient, wave or a color)"
            ));
        }
    };
    a.finish()?;
    Ok(pattern)
}

fn parse_modifier(stage: &str) -> Result<Modifier, String> {
    let Some((name, inner)) = split_call(stage)? else {
        return Err(format!("expected a modifier (ramp, invert), got '{stage}'"));
    };
    match name.to_ascii_lowercase().as_str() {
        "invert" => {
            if inner.trim().is_empty() {
                Ok(Modifier::Invert)
            } else {
                Err("invert takes no arguments".into())
            }
        }
        "ramp" => {
            let mut a = Args::parse(name, inner)?;
            let mode = a.choice("mode", RampMode::Linear, &[("linear", RampMode::Linear), ("constant", RampMode::Constant)])?;
            if a.positional.is_empty() {
                return Err("ramp needs at least one color stop".into());
            }
            let mut explicit = Vec::new();
            let mut plain = Vec::new();
            for stop in &a.positional {
                match stop.split_once(':') {
                    Some((pos, color)) => {
                        let t = parse_number(pos)
                            .filter(|t| (0.0..=1.0).contains(t))
                            .ok_or_else(|| format!("ramp: stop position '{}' must be a number in 0..1", pos.trim()))?;
                        explicit.push((t, parse_color(color).map_err(|e| format!("ramp: {e}"))?));
                    }
                    None => plain.push(parse_color(stop).map_err(|e| format!("ramp: {e}"))?),
                }
            }
            let ramp = match (explicit.is_empty(), plain.is_empty()) {
                (true, _) => ColorRamp::evenly(&plain, mode)?,
                (false, true) => ColorRamp::new(explicit, mode)?,
                (false, false) => {
                    return Err("ramp: give positions for all stops or for none".into());
                }
            };
            a.finish()?;
            Ok(Modifier::Ramp(ramp))
        }
        other => Err(format!("unknown modifier '{other}' (expected ramp or invert)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::math::Vec3;

    #[test]
    fn parses_the_documented_examples() {
        let p = parse("noise(scale=8, detail=4, roughness=0.5) | ramp(#2b1d0e, #c49a6c)").expect("parse");
        match &p.pattern {
            Pattern::Noise(n) => {
                assert_eq!((n.scale, n.detail, n.roughness), (8.0, 4.0, 0.5));
            }
            other => panic!("unexpected {other:?}"),
        }
        match p.modifiers.as_slice() {
            [Modifier::Ramp(r)] => {
                assert_eq!(r.stops().len(), 2);
                assert_eq!(r.stops()[0].0, 0.0);
                assert_eq!(r.stops()[1].0, 1.0);
                assert!((r.stops()[0].1[0] - f64::from(0x2bu8) / 255.0).abs() < 1e-12);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(parse("brick(scale=4) ").expect("brick").pattern, Pattern::Brick(b) if b.scale == 4.0));
        assert!(matches!(parse("noise(12) | ramp(0.35, 0.8)").expect("p").pattern, Pattern::Noise(n) if n.scale == 12.0));
        assert!(matches!(parse("voronoi(scale=6, output=cell)").expect("v").pattern, Pattern::Voronoi(v) if v.output == VoronoiOutput::Cell));
        assert!(matches!(parse("wave(scale=3, type=rings, axis=z)").expect("w").pattern, Pattern::Wave(w) if w.kind == WaveKind::Rings && w.axis == Axis::Z));
        assert!(matches!(parse("gradient(type=spherical)").expect("g").pattern, Pattern::Gradient(g) if g.kind == GradientKind::Spherical));
        assert!(matches!(parse("checker(3, a=#fff, b=(0, 0.5, 1)) | invert").expect("c").pattern, Pattern::Checker(c) if c.a == [1.0; 3] && c.b == [0.0, 0.5, 1.0]));
    }

    #[test]
    fn constants_and_ramp_positions() {
        assert_eq!(parse("0.25").expect("const").value(Vec3::ZERO), 0.25);
        assert_eq!(parse("#ff0000").expect("const").color(Vec3::ZERO), [1.0, 0.0, 0.0]);
        assert_eq!(parse("(0.1, 0.2, 0.3)").expect("const").color(Vec3::X), [0.1, 0.2, 0.3]);
        let p = parse("gradient(axis=x, scale=1, offset=0) | ramp(0:#000, 0.5:#fff, 1:#000, mode=constant)").expect("p");
        assert_eq!(p.color(Vec3::new(0.25, 0.0, 0.0)), [0.0; 3]);
        assert_eq!(p.color(Vec3::new(0.75, 0.0, 0.0)), [1.0; 3]);
    }

    #[test]
    fn rejects_malformed_input_with_messages() {
        for bad in [
            "",
            "   ",
            "noise(",
            "noise)",
            "noise(scale=)",
            "noise(scale=abc)",
            "noise(8, 9)",
            "noise(8, scale=9)",
            "noise(frequency=3)",
            "noise(seed=-1)",
            "noise(seed=1.5)",
            "noise(lacunarity=0)",
            "marble(3)",
            "ramp(#000, #fff)",
            "noise(8) |",
            "noise(8) | blur(2)",
            "noise(8) | ramp()",
            "noise(8) | ramp(#12345)",
            "noise(8) | ramp(0:#000, #fff)",
            "noise(8) | ramp(2:#000, 3:#fff)",
            "noise(8) | ramp(#000, mode=cubic)",
            "noise(8) | invert(1)",
            "noise(8) | #fff",
            "1.5",
            "(1, 2)",
            "wave(axis=w)",
            "voronoi(output=f9)",
            "brick(height=0)",
            "noise(scale=1=2)",
        ] {
            let err = parse(bad);
            assert!(err.is_err(), "'{bad}' should be rejected, got {err:?}");
            assert!(!err.err().unwrap_or_default().is_empty());
        }
    }
}
