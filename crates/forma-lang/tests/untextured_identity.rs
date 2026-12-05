//! Byte-identity guard for untextured output.
//!
//! Texture mapping must not change a single byte of what untextured scripts export. The
//! hashes below were captured on the code *before* texture support landed. Run with
//! `FORMA_PRINT_HASHES=1 cargo test -p forma-lang --test untextured_identity -- --nocapture`
//! to print the current table.

use forma_core::Scene;
use forma_lang::{eval_script, Dialect};

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const SCRIPTS: &[(&str, &str)] = &[
    (
        "flange",
        r#"flange = box(4, 2, 0.4)
  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])"#,
    ),
    (
        "glass",
        r#"cup = cyl(1, 2) | shell(0.1) | mat("glass", color=(0.8,0.9,1.0,0.4), transmission=0.9, ior=1.45, emissive=(0.2,0.1,0.0), emissive_strength=3, double_sided=true)"#,
    ),
    (
        "bevel_subsurf",
        r#"units("mm")
b = box(20, 10, 5) | bevel(vertical, 1, segs=2) | subsurf(1, crease=true) | smooth(40)"#,
    ),
    (
        "unwrap",
        r#"s = sphere(1) | mat("paint", color=(0.9,0.2,0.1)) | unwrap(angle=45)"#,
    ),
    (
        "scene_groups",
        r#"base = box(4, 4, 0.5) | mat("wood", color=(0.6,0.4,0.2))
post = cyl(0.2, 3, z0=0.25) | mat("steel", color=(0.7,0.7,0.75), metallic=1) | group("frame/posts")
top = torus(1, 0.2, at=(0,0,3)) | color(0.1, 0.5, 0.9)
inst(post, at=[(1.5,1.5,0), (-1.5,1.5,0), (1.5,-1.5,0)], group="frame/posts")"#,
    ),
    (
        "scene_plain",
        r#"a = box(1, 1, 1)
b = sphere(0.5, at=(2,0,0))
c = cone(0.5, 0.1, 1, at=(-2,0,0)) | rot(0, 0, 30)"#,
    ),
];

fn build(src: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = false;
    eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("script failed: {e}"));
    s
}

fn single_outputs(s: &Scene) -> Vec<(&'static str, Vec<u8>)> {
    let mesh = s.merged_mesh(None).expect("mesh");
    let mut out = vec![("glb", s.export_part_glb_bytes(None).expect("glb"))];
    for ext in ["obj", "stl", "3mf", "step"] {
        out.push((ext, s.export_mesh_bytes(&mesh, ext).expect(ext)));
    }
    out.push(("png", s.render_preview_view_bytes(None, 128, "iso").expect("png")));
    out
}

fn scene_outputs(s: &Scene) -> Vec<(&'static str, Vec<u8>)> {
    let mut out = Vec::new();
    for ext in ["glb", "obj", "stl", "3mf", "step"] {
        out.push((ext, s.export_scene_bytes(ext).expect(ext)));
    }
    out.push(("png", s.render_preview_scene_view_bytes(128, "iso").expect("png")));
    out
}

/// Path-based exports must also write exactly one file (no MTL/images for untextured meshes).
fn path_outputs(s: &Scene, name: &str, scene: bool) -> Vec<(&'static str, Vec<u8>)> {
    let dir = std::env::temp_dir().join(format!("forma_untex_{name}_{scene}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let mut out = Vec::new();
    for ext in ["glb", "obj"] {
        let p = dir.join(format!("out.{ext}"));
        if scene {
            s.export_scene_path(&p).expect("scene export");
        } else {
            s.export(&p, None).expect("export");
        }
        out.push((ext, std::fs::read(&p).expect("read")));
    }
    let count = std::fs::read_dir(&dir).expect("readdir").count();
    assert_eq!(count, 2, "{name}: untextured path export wrote extra files");
    let _ = std::fs::remove_dir_all(&dir);
    out
}

fn table() -> Vec<String> {
    let mut rows = Vec::new();
    for (name, src) in SCRIPTS {
        let s = build(src);
        for (ext, bytes) in single_outputs(&s) {
            rows.push(format!("{name}/single.{ext}={:016x}", fnv(&bytes)));
        }
        for (ext, bytes) in scene_outputs(&s) {
            rows.push(format!("{name}/scene.{ext}={:016x}", fnv(&bytes)));
        }
        for (ext, bytes) in path_outputs(&s, name, false) {
            rows.push(format!("{name}/path.{ext}={:016x}", fnv(&bytes)));
        }
        for (ext, bytes) in path_outputs(&s, name, true) {
            rows.push(format!("{name}/scenepath.{ext}={:016x}", fnv(&bytes)));
        }
    }
    rows
}

/// Hashes captured before texture support. The only intended change is the `unwrap`
/// script's OBJ, which now carries its LSCM UVs as `vt` records (`unwrap()` is a UV op).
/// `unwrap_obj_without_vt_matches_pre_texture_bytes` proves nothing else in it changed.
const EXPECTED: &[&str] = &[
    "flange/single.glb=3618b5ab6b736999",
    "flange/single.obj=8ce26a9cc6e09364",
    "flange/single.stl=e4fc2d57c0bcba92",
    "flange/single.3mf=ed386ac0dfba582e",
    "flange/single.step=a419b2856ea7f3b7",
    "flange/single.png=138043354a5579a1",
    "flange/scene.glb=d8800b2907e9bf87",
    "flange/scene.obj=8c2bb0819381440e",
    "flange/scene.stl=e4fc2d57c0bcba92",
    "flange/scene.3mf=94dadd7a01329ac1",
    "flange/scene.step=4bfa99234051718d",
    "flange/scene.png=138043354a5579a1",
    "flange/path.glb=3618b5ab6b736999",
    "flange/path.obj=8ce26a9cc6e09364",
    "flange/scenepath.glb=d8800b2907e9bf87",
    "flange/scenepath.obj=8c2bb0819381440e",
    "glass/single.glb=708e3b50391557e6",
    "glass/single.obj=0756b7e0681024c8",
    "glass/single.stl=19c86fe8efbb3743",
    "glass/single.3mf=c7d016e179062674",
    "glass/single.step=b79405256e71c233",
    "glass/single.png=8f3d242c0a6cee13",
    "glass/scene.glb=39d3171985eba126",
    "glass/scene.obj=2939a84e1b07c593",
    "glass/scene.stl=19c86fe8efbb3743",
    "glass/scene.3mf=af9e2a03f5ddaf6b",
    "glass/scene.step=b92fdef3198e2aa4",
    "glass/scene.png=8f3d242c0a6cee13",
    "glass/path.glb=708e3b50391557e6",
    "glass/path.obj=0756b7e0681024c8",
    "glass/scenepath.glb=39d3171985eba126",
    "glass/scenepath.obj=2939a84e1b07c593",
    "bevel_subsurf/single.glb=dad79d8494525846",
    "bevel_subsurf/single.obj=ff352c316e875c63",
    "bevel_subsurf/single.stl=119c5a7adf921020",
    "bevel_subsurf/single.3mf=a47779a9aeea4434",
    "bevel_subsurf/single.step=4c0921e1c6832ca8",
    "bevel_subsurf/single.png=5d96845e2dc6a152",
    "bevel_subsurf/scene.glb=73ed8b924605c396",
    "bevel_subsurf/scene.obj=89842da6999dfffa",
    "bevel_subsurf/scene.stl=119c5a7adf921020",
    "bevel_subsurf/scene.3mf=d1bac39c4c77e295",
    "bevel_subsurf/scene.step=c9e9d358d7751f6d",
    "bevel_subsurf/scene.png=5d96845e2dc6a152",
    "bevel_subsurf/path.glb=dad79d8494525846",
    "bevel_subsurf/path.obj=ff352c316e875c63",
    "bevel_subsurf/scenepath.glb=73ed8b924605c396",
    "bevel_subsurf/scenepath.obj=89842da6999dfffa",
    "unwrap/single.glb=56e23733b531fe8a",
    "unwrap/single.obj=653a25ab9f06d0ac",
    "unwrap/single.stl=9d83484929e389ec",
    "unwrap/single.3mf=33e7046d4a392d91",
    "unwrap/single.step=3591a7079167325a",
    "unwrap/single.png=1a5b180e21258410",
    "unwrap/scene.glb=cc2bda24a0672f18",
    "unwrap/scene.obj=d3caa2ecbda3f7fe",
    "unwrap/scene.stl=9d83484929e389ec",
    "unwrap/scene.3mf=5975f92e7dbe21ad",
    "unwrap/scene.step=9c7ee29d90b621fa",
    "unwrap/scene.png=1a5b180e21258410",
    "unwrap/path.glb=56e23733b531fe8a",
    "unwrap/path.obj=653a25ab9f06d0ac",
    "unwrap/scenepath.glb=cc2bda24a0672f18",
    "unwrap/scenepath.obj=d3caa2ecbda3f7fe",
    "scene_groups/single.glb=510e76f21e2263e1",
    "scene_groups/single.obj=4939bcc91a520b2f",
    "scene_groups/single.stl=923c0666842c0f68",
    "scene_groups/single.3mf=11babd2cd8842b7d",
    "scene_groups/single.step=b045b01f45ea3524",
    "scene_groups/single.png=4ccc2756c81487b1",
    "scene_groups/scene.glb=6b361e63fb7ae903",
    "scene_groups/scene.obj=9b620540f0e80af3",
    "scene_groups/scene.stl=49b3339863eaa041",
    "scene_groups/scene.3mf=7d8c4b2889b04fed",
    "scene_groups/scene.step=42ecdb966f30bdc0",
    "scene_groups/scene.png=97afef3fcaadb7b0",
    "scene_groups/path.glb=510e76f21e2263e1",
    "scene_groups/path.obj=4939bcc91a520b2f",
    "scene_groups/scenepath.glb=6b361e63fb7ae903",
    "scene_groups/scenepath.obj=9b620540f0e80af3",
    "scene_plain/single.glb=780c5f82e22d0c3f",
    "scene_plain/single.obj=a6c89dfc3c440174",
    "scene_plain/single.stl=dadc0e6a8f29feb2",
    "scene_plain/single.3mf=4d13be4557fc909f",
    "scene_plain/single.step=3a884660e0525fd6",
    "scene_plain/single.png=08e6bb3eeb85a798",
    "scene_plain/scene.glb=20bb1b138347907d",
    "scene_plain/scene.obj=fd480b7f14236847",
    "scene_plain/scene.stl=733799b0eb350375",
    "scene_plain/scene.3mf=932eb8f61e320f4b",
    "scene_plain/scene.step=53a579b04861d1ca",
    "scene_plain/scene.png=447cb6c6f013fd0b",
    "scene_plain/path.glb=780c5f82e22d0c3f",
    "scene_plain/path.obj=a6c89dfc3c440174",
    "scene_plain/scenepath.glb=20bb1b138347907d",
    "scene_plain/scenepath.obj=fd480b7f14236847",
];

#[test]
fn untextured_exports_are_byte_identical() {
    let rows = table();
    if std::env::var_os("FORMA_PRINT_HASHES").is_some() {
        for r in &rows {
            println!("    \"{r}\",");
        }
        return;
    }
    assert_eq!(rows.len(), EXPECTED.len(), "row count changed");
    let mut bad = Vec::new();
    for (got, want) in rows.iter().zip(EXPECTED) {
        if got != want {
            bad.push(format!("got {got} want {want}"));
        }
    }
    assert!(bad.is_empty(), "untextured output changed:\n{}", bad.join("\n"));
}

/// Strip `vt` records and `/vt` face references from OBJ text.
fn strip_vt(obj: &[u8]) -> Vec<u8> {
    let text = std::str::from_utf8(obj).expect("utf8");
    let mut out = String::new();
    for line in text.lines() {
        if line.starts_with("vt ") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("f ") {
            let idx: Vec<&str> = rest.split(' ').map(|t| t.split('/').next().unwrap_or(t)).collect();
            out.push_str("f ");
            out.push_str(&idx.join(" "));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out.into_bytes()
}

#[test]
fn unwrap_obj_without_vt_matches_pre_texture_bytes() {
    let (_, src) = SCRIPTS.iter().find(|(n, _)| *n == "unwrap").expect("unwrap script");
    let s = build(src);
    let mesh = s.merged_mesh(None).expect("mesh");
    let single = s.export_mesh_bytes(&mesh, "obj").expect("obj");
    assert!(std::str::from_utf8(&single).expect("utf8").contains("\nvt "));
    assert_eq!(format!("{:016x}", fnv(&strip_vt(&single))), "1fccec93270a9265");
    let scene = s.export_scene_bytes("obj").expect("obj");
    assert_eq!(format!("{:016x}", fnv(&strip_vt(&scene))), "291ae6554883fb8f");
}
