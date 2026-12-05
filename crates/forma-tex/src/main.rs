//! forma-tex: command-line texture baker for Forma scripts.

use forma_core::{PolyMesh, Scene};
use forma_lang::{eval_script, Dialect};
use forma_tex::bake::{AoSettings, BoxProjection, NormalBakeSettings, NormalSpace};
use forma_tex::core_bridge::{self, decode_image};
use forma_tex::expr::SYNTAX_HELP;
use forma_tex::job::{assign_to_material, bake, ensure_uvs, BakeJob, BaseColor};
use forma_tex::procedural::Procedural;
use forma_tex::raster::MAX_RESOLUTION;
use std::path::{Path, PathBuf};
use std::process;

const EXIT_RUNTIME: i32 = 1;
const EXIT_USAGE: i32 = 2;

enum CliErr {
    Usage(String),
    Runtime(String),
}

fn usage(msg: impl Into<String>) -> CliErr {
    CliErr::Usage(msg.into())
}

fn runtime(msg: impl Into<String>) -> CliErr {
    CliErr::Runtime(msg.into())
}

fn help_text() -> String {
    format!(
        "forma-tex {} - texture baker for Forma: procedurals, box projection, AO, high-to-low normals

USAGE:
  forma-tex bake <script.forma|-> --part <name> [options]
  forma-tex --help | --version

OPTIONS:
  --part <name>             Part to bake (required)
  --uv-set 0|1              UV set to bake into (default 0; a part without UVs is unwrapped into set 0)
  --size <n> | <w>x<h>      Texture size in texels (default 1024)
  --margin <px>             Island margin, extends chart borders (default 8)
  --base \"<expr>\"           Procedural base color (sRGB)
  --roughness \"<expr>\"      Procedural roughness  -> ORM green
  --metallic \"<expr>\"       Procedural metallic   -> ORM blue
  --box-image <file>        Base color from a blended box projection of an image
  --box-scale <units>       Model units per image repeat (default 1)
  --box-blend <0..1>        Cross-fade between the three projections (default 0.2)
  --ao [k=v,...]            Ambient occlusion -> ORM red. Keys: samples=32, dist=0.5 (0 = unlimited),
                            offset=0 (0 = auto), scene=0|1 (1: other parts also occlude)
  --normal-from <part>      Bake a tangent-space normal map from this high-resolution part
  --cage <dist>             Cage extrusion for --normal-from (default 0.02)
  --object-normal           Also write the part's object-space normals
  --position                Also write a position map normalized to the part's bounds
  --out <model.glb>         Write the part as GLB with the baked textures assigned
  --images-dir <dir>        Write <part>_basecolor.png, _orm.png, _normal.png, ...
  At least one of --out and --images-dir is required.

{SYNTAX_HELP}

EXAMPLE:
  forma-tex bake rock.forma --part rock --base \"noise(scale=8, detail=4) | ramp(#2b1d0e, #c49a6c)\" \\
      --roughness \"noise(12) | ramp(0.35, 0.8)\" --ao samples=64,dist=0.5 --out rock.glb --images-dir tex",
        env!("CARGO_PKG_VERSION")
    )
}

#[derive(Default)]
struct BakeArgs {
    script: Option<String>,
    part: Option<String>,
    uv_set: u8,
    size: Option<(u32, u32)>,
    margin: Option<u32>,
    base: Option<String>,
    roughness: Option<String>,
    metallic: Option<String>,
    box_image: Option<String>,
    box_scale: Option<f64>,
    box_blend: Option<f64>,
    ao: Option<(AoSettings, bool)>,
    normal_from: Option<String>,
    cage: Option<f64>,
    object_normal: bool,
    position: bool,
    out: Option<String>,
    images_dir: Option<String>,
}

fn parse_f64(flag: &str, v: &str) -> Result<f64, CliErr> {
    v.trim()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| usage(format!("{flag} expects a number, got '{v}'")))
}

fn parse_size(v: &str) -> Result<(u32, u32), CliErr> {
    let bad = || usage(format!("--size expects <n> or <w>x<h> with values in 1..={MAX_RESOLUTION}, got '{v}'"));
    let one = |s: &str| s.trim().parse::<u32>().ok().filter(|n| (1..=MAX_RESOLUTION).contains(n));
    match v.split_once(['x', 'X']) {
        Some((w, h)) => Ok((one(w).ok_or_else(bad)?, one(h).ok_or_else(bad)?)),
        None => {
            let n = one(v).ok_or_else(bad)?;
            Ok((n, n))
        }
    }
}

fn parse_ao(spec: &str) -> Result<(AoSettings, bool), CliErr> {
    let mut settings = AoSettings::default();
    let mut scene = false;
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (key, value) = item
            .split_once('=')
            .ok_or_else(|| usage(format!("--ao expects key=value pairs, got '{item}'")))?;
        match key.trim() {
            "samples" => {
                settings.samples = value
                    .trim()
                    .parse::<u32>()
                    .ok()
                    .filter(|n| (1..=4096).contains(n))
                    .ok_or_else(|| usage(format!("--ao samples must be an integer in 1..=4096, got '{value}'")))?;
            }
            "dist" | "distance" => {
                settings.max_distance = parse_f64("--ao dist", value)?;
                if settings.max_distance < 0.0 {
                    return Err(usage("--ao dist must be 0 or greater"));
                }
            }
            "offset" => {
                settings.offset = parse_f64("--ao offset", value)?;
                if settings.offset < 0.0 {
                    return Err(usage("--ao offset must be 0 or greater"));
                }
            }
            "scene" => {
                scene = match value.trim() {
                    "1" | "true" | "yes" => true,
                    "0" | "false" | "no" => false,
                    other => return Err(usage(format!("--ao scene expects 0 or 1, got '{other}'"))),
                };
            }
            other => {
                return Err(usage(format!("--ao: unknown key '{other}' (expected samples, dist, offset, scene)")));
            }
        }
    }
    Ok((settings, scene))
}

fn parse_bake_args(args: &[String]) -> Result<BakeArgs, CliErr> {
    let mut out = BakeArgs::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        i += 1;
        let mut value = |flag: &str| -> Result<String, CliErr> {
            let v = args.get(i).cloned().ok_or_else(|| usage(format!("{flag} expects a value")))?;
            i += 1;
            Ok(v)
        };
        match arg {
            "--part" => out.part = Some(value(arg)?),
            "--uv-set" => {
                out.uv_set = match value(arg)?.trim() {
                    "0" => 0,
                    "1" => 1,
                    other => return Err(usage(format!("--uv-set expects 0 or 1, got '{other}'"))),
                };
            }
            "--size" => out.size = Some(parse_size(&value(arg)?)?),
            "--margin" => {
                let v = value(arg)?;
                out.margin = Some(
                    v.trim()
                        .parse::<u32>()
                        .ok()
                        .filter(|m| *m <= 1024)
                        .ok_or_else(|| usage(format!("--margin expects an integer in 0..=1024, got '{v}'")))?,
                );
            }
            "--base" => out.base = Some(value(arg)?),
            "--roughness" => out.roughness = Some(value(arg)?),
            "--metallic" => out.metallic = Some(value(arg)?),
            "--box-image" => out.box_image = Some(value(arg)?),
            "--box-scale" => out.box_scale = Some(parse_f64(arg, &value(arg)?)?),
            "--box-blend" => out.box_blend = Some(parse_f64(arg, &value(arg)?)?),
            "--ao" => {
                // The settings are optional: `--ao` alone uses the defaults.
                let spec = match args.get(i) {
                    Some(next) if !next.starts_with("--") && next.contains('=') => {
                        i += 1;
                        next.as_str()
                    }
                    _ => "",
                };
                out.ao = Some(parse_ao(spec)?);
            }
            "--normal-from" => out.normal_from = Some(value(arg)?),
            "--cage" => out.cage = Some(parse_f64(arg, &value(arg)?)?),
            "--object-normal" => out.object_normal = true,
            "--position" => out.position = true,
            "--out" => out.out = Some(value(arg)?),
            "--images-dir" => out.images_dir = Some(value(arg)?),
            flag if flag.starts_with("--") => return Err(usage(format!("unknown option '{flag}'"))),
            positional => {
                if out.script.is_some() {
                    return Err(usage(format!("unexpected argument '{positional}'")));
                }
                out.script = Some(positional.to_string());
            }
        }
    }
    Ok(out)
}

fn parse_expr(flag: &str, src: &str) -> Result<Procedural, CliErr> {
    Procedural::parse(src).map_err(|e| usage(format!("{flag}: {e}\n(run forma-tex --help for the expression syntax)")))
}

/// File-name-safe version of a part name.
fn file_stem(part: &str) -> String {
    let stem: String = part
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if stem.is_empty() { "part".into() } else { stem }
}

fn read_script(path: &str) -> Result<String, CliErr> {
    if path == "-" {
        let mut buf = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
            .map_err(|e| runtime(format!("cannot read script from stdin: {e}")))?;
        return Ok(buf);
    }
    std::fs::read_to_string(path).map_err(|e| runtime(format!("cannot read script '{path}': {e}")))
}

fn get_part(scene: &Scene, name: &str) -> Result<PolyMesh, CliErr> {
    scene
        .get_part(name)
        .map(|mesh| PolyMesh::clone(mesh))
        .map_err(|e| runtime(e.to_string()))
}

fn run_bake(raw: &[String]) -> Result<(), CliErr> {
    let args = parse_bake_args(raw)?;
    let script_path = args.script.as_deref().ok_or_else(|| usage("bake expects a script path (or - for stdin)"))?;
    let part_name = args.part.as_deref().ok_or_else(|| usage("bake requires --part <name>"))?;
    if args.out.is_none() && args.images_dir.is_none() {
        return Err(usage("nothing to write: pass --out <model.glb> and/or --images-dir <dir>"));
    }
    if args.base.is_some() && args.box_image.is_some() {
        return Err(usage("--base and --box-image both write the base color; pass only one"));
    }
    if args.box_image.is_none() && (args.box_scale.is_some() || args.box_blend.is_some()) {
        return Err(usage("--box-scale and --box-blend need --box-image"));
    }
    if args.normal_from.is_none() && args.cage.is_some() {
        return Err(usage("--cage needs --normal-from"));
    }
    if let Some(out) = &args.out {
        let is_glb = Path::new(out).extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glb"));
        if !is_glb {
            return Err(usage(format!("--out must end in .glb, got '{out}'")));
        }
    }
    let (width, height) = args.size.unwrap_or((1024, 1024));
    let margin = args.margin.unwrap_or(8);

    // Parse every expression and option before doing any heavy work.
    let base_expr = args.base.as_deref().map(|s| parse_expr("--base", s)).transpose()?;
    let roughness = args.roughness.as_deref().map(|s| parse_expr("--roughness", s)).transpose()?;
    let metallic = args.metallic.as_deref().map(|s| parse_expr("--metallic", s)).transpose()?;
    let projection = BoxProjection {
        scale: args.box_scale.unwrap_or(1.0),
        blend: args.box_blend.unwrap_or(0.2),
    };
    if projection.scale <= 0.0 {
        return Err(usage("--box-scale must be greater than 0"));
    }
    if !(0.0..=1.0).contains(&projection.blend) {
        return Err(usage("--box-blend must be in 0..1"));
    }
    let cage = args.cage.unwrap_or(0.02);
    if cage <= 0.0 {
        return Err(usage("--cage must be greater than 0"));
    }

    let base_color = match (&args.box_image, base_expr) {
        (Some(path), _) => {
            let bytes = std::fs::read(path).map_err(|e| runtime(format!("cannot read image '{path}': {e}")))?;
            let image = decode_image(&bytes).map_err(|e| runtime(format!("--box-image '{path}': {e}")))?;
            Some(BaseColor::BoxImage { image, projection })
        }
        (None, Some(p)) => Some(BaseColor::Procedural(p)),
        (None, None) => None,
    };

    let src = read_script(script_path)?;
    let mut scene = Scene::new();
    scene.strict_manifold = false;
    eval_script(&mut scene, Dialect::Pipe, &src).map_err(|e| runtime(format!("script error: {e}")))?;

    let mut mesh = get_part(&scene, part_name)?;
    let high = args.normal_from.as_deref().map(|name| get_part(&scene, name)).transpose()?;
    let occluders: Vec<PolyMesh> = match args.ao {
        Some((_, true)) => scene
            .placed_nodes()
            .filter(|node| node.name != part_name)
            .map(|node| node.world_mesh().into_owned())
            .collect(),
        _ => Vec::new(),
    };

    let unwrapped = ensure_uvs(&mut mesh, args.uv_set, margin, width.min(height)).map_err(runtime)?;

    let job = BakeJob {
        uv_set: args.uv_set,
        width,
        height,
        margin,
        base_color,
        roughness,
        metallic,
        ao: args.ao.map(|(settings, _)| settings),
        occluders: occluders.iter().collect(),
        normal_from: high
            .as_ref()
            .map(|h| (h, NormalBakeSettings { cage, depth: None, space: NormalSpace::Tangent })),
        object_normal: args.object_normal,
        position: args.position,
    };
    let output = bake(&mesh, &job).map_err(|e| {
        if e.starts_with("nothing to bake") {
            usage("nothing to bake: pass --base, --box-image, --roughness, --metallic, --ao, --normal-from, --object-normal or --position")
        } else {
            runtime(e)
        }
    })?;

    let stats = output.raster;
    let total = width as usize * height as usize;
    println!(
        "baked '{part_name}' uv_set={} {width}x{height} margin={margin} covered={} ({:.1}%) faces={}{}",
        args.uv_set,
        stats.covered,
        100.0 * stats.covered as f64 / total as f64,
        stats.faces_rasterized,
        if unwrapped { " (auto-unwrapped)" } else { "" },
    );
    if stats.overlap_texels > 0 {
        eprintln!(
            "warning: {} texels are covered by overlapping UV charts (lowest face index wins)",
            stats.overlap_texels
        );
    }
    if stats.faces_without_uvs > 0 || stats.faces_invalid > 0 || stats.degenerate_uv_tris > 0 {
        eprintln!(
            "warning: skipped {} faces without UVs, {} invalid faces, {} zero-area UV triangles",
            stats.faces_without_uvs, stats.faces_invalid, stats.degenerate_uv_tris
        );
    }
    if let Some(mean) = output.ao_mean {
        println!("ao: mean={mean:.3}");
    }
    if let Some(ns) = output.normal_stats {
        println!("normal: hits={} misses={}", ns.hits, ns.misses);
    }
    if let Some((_, bb)) = &output.position {
        println!(
            "position: bounds=[{:.6},{:.6},{:.6}]..[{:.6},{:.6},{:.6}]",
            bb.min.x, bb.min.y, bb.min.z, bb.max.x, bb.max.y, bb.max.z
        );
    }

    let stem = file_stem(part_name);
    if let Some(dir) = &args.images_dir {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir).map_err(|e| runtime(format!("cannot create '{}': {e}", dir.display())))?;
        for (suffix, map) in output.maps() {
            let path = dir.join(format!("{stem}_{suffix}.png"));
            let png = map.to_png().map_err(runtime)?;
            std::fs::write(&path, &png).map_err(|e| runtime(format!("cannot write '{}': {e}", path.display())))?;
            println!("wrote {} ({} bytes)", path.display(), png.len());
        }
    }

    if let Some(out) = &args.out {
        let has_material_maps = output.base_color.is_some() || output.orm.is_some() || output.normal.is_some();
        let mut textured = false;
        if has_material_maps {
            if core_bridge::TEXTURE_SLOTS_AVAILABLE {
                assign_to_material(&mut mesh, &stem, &output).map_err(runtime)?;
                textured = true;
            } else {
                eprintln!(
                    "warning: this build cannot embed textures in the GLB yet (forma-core texture slots are pending); \
                     '{out}' carries the geometry and UVs only. Use --images-dir to get the PNGs."
                );
            }
        }
        let path = Path::new(out);
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| runtime(format!("cannot create '{}': {e}", parent.display())))?;
        }
        forma_core::export::write_glb_with_unit(&mesh, path, true, scene.unit).map_err(runtime)?;
        println!("wrote {out}{}", if textured { " (textured)" } else { "" });
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None | Some("--help" | "-h" | "help") => {
            println!("{}", help_text());
            Ok(())
        }
        Some("--version" | "-V") => {
            println!("forma-tex {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("bake") => {
            if args[1..].iter().any(|a| a == "--help" || a == "-h") {
                println!("{}", help_text());
                Ok(())
            } else {
                run_bake(&args[1..])
            }
        }
        Some(other) => Err(usage(format!("unknown command '{other}'"))),
    };
    match result {
        Ok(()) => {}
        Err(CliErr::Usage(msg)) => {
            eprintln!("error: {msg}\n(run forma-tex --help for usage)");
            process::exit(EXIT_USAGE);
        }
        Err(CliErr::Runtime(msg)) => {
            eprintln!("error: {msg}");
            process::exit(EXIT_RUNTIME);
        }
    }
}
