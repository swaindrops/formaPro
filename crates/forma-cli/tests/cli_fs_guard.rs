use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn cli_no_fs_and_allow_import_dir_guard_load() {
    let tmp = std::env::temp_dir().join(format!("forma_cli_fs_guard_{}", std::process::id()));
    let proj = tmp.join("project");
    let elsewhere = tmp.join("elsewhere");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&proj).unwrap();
    std::fs::create_dir_all(&elsewhere).unwrap();

    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    let inside_obj = proj.join("inside.obj");
    let outside_obj = elsewhere.join("outside.obj");
    std::fs::write(&inside_obj, obj).unwrap();
    std::fs::write(&outside_obj, obj).unwrap();

    let bin = env!("CARGO_BIN_EXE_forma");
    let run_eval = |args: &[&str], script: &str| {
        let mut child = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn forma");
        child.stdin.as_mut().unwrap().write_all(script.as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    };

    // 1. --no-fs blocks all filesystem imports
    let script_inside = format!("a = load({:?})\n", inside_obj.to_string_lossy());
    let out_no_fs = run_eval(&["eval", "--strict", "--no-fs", "-"], &script_inside);
    assert!(!out_no_fs.status.success(), "--no-fs must fail load()");
    let err_no_fs = String::from_utf8_lossy(&out_no_fs.stderr);
    assert!(
        err_no_fs.contains("filesystem import disabled"),
        "expected disabled message, got: {err_no_fs}"
    );

    // 2. --allow-import-dir allows files inside the root directory
    let allow_str = proj.to_string_lossy().to_string();
    let out_inside = run_eval(
        &["eval", "--strict", "--allow-import-dir", &allow_str, "-"],
        &script_inside,
    );
    assert!(
        out_inside.status.success(),
        "inside import should succeed: {}",
        String::from_utf8_lossy(&out_inside.stderr)
    );

    // 3. --allow-import-dir blocks paths outside the root directory
    let script_outside = format!("a = load({:?})\n", outside_obj.to_string_lossy());
    let out_outside = run_eval(
        &["eval", "--strict", "--allow-import-dir", &allow_str, "-"],
        &script_outside,
    );
    assert!(!out_outside.status.success(), "escaping import must fail");
    let err_outside = String::from_utf8_lossy(&out_outside.stderr);
    assert!(
        err_outside.contains("escapes allowed directory"),
        "expected escape message, got: {err_outside}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cli_fs_guard_applies_to_mat_image_paths() {
    let tmp = std::env::temp_dir().join(format!("forma_cli_tex_guard_{}", std::process::id()));
    let proj = tmp.join("project");
    let elsewhere = tmp.join("elsewhere");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&proj).unwrap();
    std::fs::create_dir_all(&elsewhere).unwrap();
    let png = forma_core::render::render_view_png_bytes(&forma_core::primitives::make_box(1.0, 1.0, 1.0, 1), 128, "iso")
        .unwrap();
    let inside = proj.join("albedo.png");
    let outside = elsewhere.join("albedo.png");
    std::fs::write(&inside, &png).unwrap();
    std::fs::write(&outside, &png).unwrap();

    let bin = env!("CARGO_BIN_EXE_forma");
    let run_eval = |args: &[&str], script: &str| {
        let mut child = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn forma");
        child.stdin.as_mut().unwrap().write_all(script.as_bytes()).unwrap();
        child.wait_with_output().unwrap()
    };
    let script = |p: &std::path::Path| format!("p = box(1,1,1) | mat(\"wood\", base={:?})\n", p.to_string_lossy());
    let allow = proj.to_string_lossy().to_string();

    let no_fs = run_eval(&["eval", "--no-fs", "-"], &script(&inside));
    assert!(!no_fs.status.success());
    assert!(String::from_utf8_lossy(&no_fs.stderr).contains("filesystem import disabled"));

    let escape = run_eval(&["eval", "--allow-import-dir", &allow, "-"], &script(&outside));
    assert!(!escape.status.success(), "escaping image path must fail");
    assert!(String::from_utf8_lossy(&escape.stderr).contains("escapes allowed directory"));

    let out_obj = proj.join("crate.obj");
    let ok = run_eval(
        &["eval", "--allow-import-dir", &allow, "--out", &out_obj.to_string_lossy(), "-"],
        &script(&inside),
    );
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    let mtl = std::fs::read_to_string(proj.join("crate.mtl")).unwrap();
    assert!(mtl.contains("map_Kd crate_albedo.png"), "{mtl}");
    assert_eq!(std::fs::read(proj.join("crate_albedo.png")).unwrap(), png);

    let _ = std::fs::remove_dir_all(&tmp);
}
