//! End-to-end tests of the `forma-tex` binary.

use forma_tex::core_bridge::{self, decode_image};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{prefix}_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn write(&self, name: &str, contents: &[u8]) -> String {
        let p = self.join(name);
        std::fs::write(&p, contents).expect("write temp file");
        p.to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forma-tex"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run forma-tex")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

const SCRIPT: &str = "hi = sphere(1) | subsurf(1)\nlo = sphere(1) | decimate(ratio=0.3)\nfloor = box(4, 4, 0.2) | move(0, 0, -1.1)\n";

#[test]
fn bake_writes_pngs_and_glb_end_to_end() {
    let tmp = TempDir::new("bake_e2e");
    let script = tmp.write("scene.forma", SCRIPT.as_bytes());
    let images = tmp.join("tex");
    let glb = tmp.join("out/model.glb");
    let out = run(&[
        "bake",
        &script,
        "--part",
        "lo",
        "--size",
        "64",
        "--margin",
        "3",
        "--base",
        "noise(scale=8, detail=4, roughness=0.5) | ramp(#2b1d0e, #c49a6c)",
        "--roughness",
        "noise(12) | ramp(0.35, 0.8)",
        "--metallic",
        "0.1",
        "--ao",
        "samples=8,dist=2,scene=1",
        "--normal-from",
        "hi",
        "--cage",
        "0.1",
        "--object-normal",
        "--position",
        "--images-dir",
        &images.to_string_lossy(),
        "--out",
        &glb.to_string_lossy(),
    ]);
    let stdout = text(&out.stdout);
    assert!(out.status.success(), "stderr: {}\nstdout: {stdout}", text(&out.stderr));
    assert!(stdout.contains("baked 'lo' uv_set=0 64x64 margin=3"), "{stdout}");
    assert!(stdout.contains("(auto-unwrapped)"), "{stdout}");
    assert!(stdout.contains("ao: mean=") && stdout.contains("normal: hits=") && stdout.contains("position: bounds="), "{stdout}");

    for suffix in ["basecolor", "orm", "normal", "normal_object", "position"] {
        let path = images.join(format!("lo_{suffix}.png"));
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let img = decode_image(&bytes).expect("decode baked png");
        assert_eq!((img.width, img.height), (64, 64), "{suffix}");
        assert!(img.data.chunks_exact(4).all(|px| px[3] == 255), "{suffix} alpha");
        let distinct: std::collections::BTreeSet<&[u8]> = img.data.chunks_exact(4).collect();
        assert!(distinct.len() > 8, "{suffix} looks empty ({} colors)", distinct.len());
    }
    // ORM: blue is the constant metallic 0.1 wherever the chart or its margin reaches.
    let orm = decode_image(&std::fs::read(images.join("lo_orm.png")).expect("orm")).expect("decode");
    assert!(orm.data.chunks_exact(4).filter(|px| px[2] == 26).count() > 500);
    // The floor under the sphere occludes it, so some AO is below 1.
    assert!(orm.data.chunks_exact(4).any(|px| px[0] < 200));
    // Normal map: high and low are both spheres, so it is mostly flat.
    let normal = decode_image(&std::fs::read(images.join("lo_normal.png")).expect("normal")).expect("decode");
    let flat = normal.data.chunks_exact(4).filter(|px| px[2] > 215).count();
    assert!(flat * 10 > 64 * 64 * 8, "only {flat} flat-ish texels");

    assert!(stdout.contains("(textured)"), "{stdout}");
    let glb_bytes = std::fs::read(&glb).expect("glb");
    assert_eq!(&glb_bytes[..4], b"glTF");
    let back = forma_core::import::read_glb_bytes(&glb_bytes).expect("re-import baked glb");
    let m = &back.materials[0];
    let read = |suffix: &str| std::fs::read(images.join(format!("lo_{suffix}.png"))).expect("png");
    assert_eq!(m.base_color_tex.as_ref().expect("base").image.bytes.as_slice(), read("basecolor").as_slice());
    assert_eq!(m.metallic_roughness_tex.as_ref().expect("mr").image.bytes.as_slice(), read("orm").as_slice());
    assert_eq!(m.occlusion_tex.as_ref().expect("ao").image.bytes.as_slice(), read("orm").as_slice());
    assert_eq!(m.normal_tex.as_ref().expect("normal").image.bytes.as_slice(), read("normal").as_slice());
    assert!(m.color[..3].iter().all(|c| (c - 1.0).abs() < 1e-4));
    assert!((m.roughness - 1.0).abs() < 1e-6 && (m.metallic - 1.0).abs() < 1e-6);
    assert!(back.faces.iter().all(|f| f.uvs.len() == f.verts.len()), "GLB should carry the baked UV set");

    // Same inputs, same bytes.
    let images2 = tmp.join("tex2");
    let again = run(&[
        "bake", &script, "--part", "lo", "--size", "64", "--margin", "3",
        "--base", "noise(scale=8, detail=4, roughness=0.5) | ramp(#2b1d0e, #c49a6c)",
        "--ao", "samples=8,dist=2,scene=1",
        "--images-dir", &images2.to_string_lossy(),
    ]);
    assert!(again.status.success(), "{}", text(&again.stderr));
    assert_eq!(
        std::fs::read(images.join("lo_basecolor.png")).expect("a"),
        std::fs::read(images2.join("lo_basecolor.png")).expect("b")
    );
}

#[test]
fn box_image_projection_reads_a_png() {
    let tmp = TempDir::new("bake_box");
    let script = tmp.write("cube.forma", b"cube = box(1, 1, 1)\n");
    // 2x2 checker: red / green over blue / white.
    let pixels = [255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
    let image = tmp.write("tile.png", &core_bridge::encode_png(2, 2, &pixels).expect("png"));
    let images = tmp.join("tex");
    let out = run(&[
        "bake", &script, "--part", "cube", "--size", "48x32", "--box-image", &image,
        "--box-scale", "0.5", "--box-blend", "0.3", "--images-dir", &images.to_string_lossy(),
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let img = decode_image(&std::fs::read(images.join("cube_basecolor.png")).expect("png")).expect("decode");
    assert_eq!((img.width, img.height), (48, 32));
    let reddish = img.data.chunks_exact(4).filter(|px| px[0] > 180 && px[1] < 80 && px[2] < 80).count();
    let bluish = img.data.chunks_exact(4).filter(|px| px[2] > 180 && px[0] < 80 && px[1] < 80).count();
    assert!(reddish > 20 && bluish > 20, "red {reddish}, blue {bluish}");

    let missing = run(&["bake", &script, "--part", "cube", "--box-image", "/nonexistent/x.png", "--images-dir", &images.to_string_lossy()]);
    assert_eq!(missing.status.code(), Some(1));
    let garbage = tmp.write("bad.png", b"not a png");
    let bad = run(&["bake", &script, "--part", "cube", "--box-image", &garbage, "--images-dir", &images.to_string_lossy()]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(text(&bad.stderr).contains("--box-image"), "{}", text(&bad.stderr));
}

#[test]
fn help_version_and_usage_errors() {
    let help = run(&["--help"]);
    assert!(help.status.success());
    let h = text(&help.stdout);
    for needle in ["forma-tex bake", "--normal-from", "--box-blend", "noise(scale=5", "ramp(", "brick(", "voronoi(", "wave(", "gradient(", "checker("] {
        assert!(h.contains(needle), "help is missing '{needle}'");
    }
    assert!(run(&[]).status.success());
    assert!(text(&run(&["bake", "--help"]).stdout).contains("Procedural expressions"));
    assert!(text(&run(&["--version"]).stdout).starts_with("forma-tex "));

    let tmp = TempDir::new("bake_usage");
    let script = tmp.write("cube.forma", b"cube = box(1, 1, 1)\n");
    let dir = tmp.join("tex").to_string_lossy().into_owned();
    let cases: Vec<(Vec<&str>, i32, &str)> = vec![
        (vec!["frobnicate"], 2, "unknown command"),
        (vec!["bake"], 2, "script path"),
        (vec!["bake", &script], 2, "--part"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5"], 2, "--out"),
        (vec!["bake", &script, "--part", "cube", "--images-dir", &dir], 2, "nothing to bake"),
        (vec!["bake", &script, "--part", "cube", "--base", "marble(3)", "--images-dir", &dir], 2, "unknown pattern"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--box-image", "x.png", "--images-dir", &dir], 2, "only one"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--size", "0", "--images-dir", &dir], 2, "--size"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--size", "99999", "--images-dir", &dir], 2, "--size"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--uv-set", "3", "--images-dir", &dir], 2, "--uv-set"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--margin", "-1", "--images-dir", &dir], 2, "--margin"),
        (vec!["bake", &script, "--part", "cube", "--ao", "rays=4", "--images-dir", &dir], 2, "unknown key"),
        (vec!["bake", &script, "--part", "cube", "--ao", "samples=0", "--images-dir", &dir], 2, "samples"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--cage", "0.1", "--images-dir", &dir], 2, "--normal-from"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--box-blend", "0.1", "--images-dir", &dir], 2, "--box-image"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--out", "model.obj"], 2, ".glb"),
        (vec!["bake", &script, "--part", "cube", "--base", "0.5", "--bogus", "--images-dir", &dir], 2, "unknown option"),
        (vec!["bake", &script, "--part", "cube", "--base"], 2, "expects a value"),
        (vec!["bake", &script, "extra", "--part", "cube"], 2, "unexpected argument"),
        (vec!["bake", &script, "--part", "nope", "--base", "0.5", "--images-dir", &dir], 1, "unknown part"),
        (vec!["bake", &script, "--part", "cube", "--normal-from", "nope", "--images-dir", &dir], 1, "unknown part"),
        (vec!["bake", "/nonexistent/x.forma", "--part", "cube", "--base", "0.5", "--images-dir", &dir], 1, "cannot read script"),
    ];
    for (args, code, needle) in cases {
        let out = run(&args);
        let err = text(&out.stderr);
        assert_eq!(out.status.code(), Some(code), "{args:?}: {err}");
        assert!(err.contains(needle), "{args:?}: expected '{needle}' in: {err}");
    }

    let broken = tmp.write("broken.forma", b"cube = box(1, 1\n");
    let out = run(&["bake", &broken, "--part", "cube", "--base", "0.5", "--images-dir", &dir]);
    assert_eq!(out.status.code(), Some(1));
    assert!(text(&out.stderr).contains("script error"));

    assert!(!tmp.join("tex").exists(), "failed runs must not write output");

    // A part without a second UV set gets a lightmap unwrap when baking into set 1.
    let out = run(&["bake", &script, "--part", "cube", "--size", "64", "--base", "0.5", "--uv-set", "1", "--images-dir", &dir]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(tmp.join("tex").join("cube_basecolor.png").exists());
}

#[test]
fn ao_flag_without_settings_and_script_from_stdin() {
    let tmp = TempDir::new("bake_stdin");
    let dir = tmp.join("tex");
    let mut child = Command::new(env!("CARGO_BIN_EXE_forma-tex"))
        .args(["bake", "-", "--part", "cube", "--size", "32", "--ao", "--images-dir", &dir.to_string_lossy()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(b"cube = box(1, 1, 1)\n").expect("write script");
    }
    let out = child.wait_with_output().expect("wait");
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("ao: mean=1.000"), "{}", text(&out.stdout));
    let orm = decode_image(&std::fs::read(dir.join("cube_orm.png")).expect("orm")).expect("decode");
    assert!(orm.data.iter().all(|&b| b == 255), "a convex cube has no occlusion");
}
