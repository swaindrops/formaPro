//! CLI `--view uv|uv1` and textured `--render` (Phase 3 texture preview).
use std::io::Write;
use std::process::{Command, Stdio};

fn run(dir: &std::path::Path, args: &[&str], script: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_forma"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma");
    child.stdin.as_mut().expect("stdin").write_all(script.as_bytes()).expect("write");
    child.wait_with_output().expect("wait")
}

#[test]
fn render_textured_part_and_uv_views() {
    let dir = std::env::temp_dir().join(format!("forma_tex_views_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let px: Vec<u8> = [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]].concat();
    let tex = dir.join("c2.png");
    std::fs::write(&tex, forma_core::decode::encode_png_rgba(2, 2, &px)).expect("tex");
    let script = format!(
        "a = box(1,1,1) | unwrap() | mat(\"t\", base={:?})\nb = box(1,1,1, at=(2,0,0)) | unwrap() | mat(\"u\", base={:?})\n",
        tex.to_string_lossy(),
        tex.to_string_lossy()
    );
    for (view, scene) in [("quad", false), ("uv", false), ("uv", true), ("iso", true)] {
        let png = dir.join(format!("{view}_{scene}.png"));
        let mut args = vec!["render", "--view", view, "--size", "256", "--out", png.to_str().expect("utf8")];
        if scene {
            args.push("--scene");
        }
        let out = run(&dir, &args, &script);
        assert!(out.status.success(), "{view}: {}", String::from_utf8_lossy(&out.stderr));
        let img = forma_core::decode::decode_png(&std::fs::read(&png).expect("png")).expect("decode");
        assert_eq!((img.width, img.height), (256, 256));
    }
    // No UVs in set 1: error message, non-zero exit.
    let out = run(&dir, &["render", "--view", "uv1", "--out", dir.join("x.png").to_str().expect("utf8")], &script);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no UVs in set 1"), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&dir);
}
