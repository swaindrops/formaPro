//! Phase 4 language surface: unwrap(set/seams/res/pad/texels), lightmap(), atlas(), TANGENT export.
use forma_core::render::render_view_png_bytes;
use forma_core::uv::{count_uv_overlaps, uv_islands};
use forma_core::{primitives::make_box, PolyMesh, Scene};
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE, SPEC_PIPE_GBNF};

fn run(src: &str) -> (Scene, String) {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, src).unwrap_or_else(|e| panic!("{src}\n-> {e}"));
    (s, obs.text)
}

fn err(src: &str) -> String {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).expect_err(src)
}

fn in_unit_square(mesh: &PolyMesh, set: u8) -> bool {
    mesh.faces.iter().all(|f| {
        let uvs = if set == 0 { &f.uvs } else { &f.uvs1 };
        uvs.len() == f.verts.len() && uvs.iter().all(|uv| (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]))
    })
}

fn uv_per_unit(mesh: &PolyMesh, set: u8) -> f64 {
    let (mut uv_area, mut area) = (0.0f64, 0.0f64);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let uvs = if set == 0 { &f.uvs } else { &f.uvs1 };
        for [a, b, c] in mesh.triangulate_face_corners(fi) {
            let (ua, ub, uc) = (uvs[a], uvs[b], uvs[c]);
            uv_area += 0.5
                * ((ub[0] - ua[0]) as f64 * (uc[1] - ua[1]) as f64 - (uc[0] - ua[0]) as f64 * (ub[1] - ua[1]) as f64)
                    .abs();
        }
        area += mesh.face_area(fi);
    }
    (uv_area / area).sqrt()
}

#[test]
fn plain_unwrap_is_unchanged_and_new_keywords_are_validated() {
    let (a, text) = run("p = box(2,1,0.5) | unwrap()");
    assert!(text.contains("uv: charts=6 util="), "{text}");
    assert!(!text.contains("set="), "legacy note format must not change: {text}");
    let (b, _) = run("p = box(2,1,0.5) | unwrap(45, 0.01)");
    let (c, _) = run("p = box(2,1,0.5) | unwrap(set=0)");
    let uvs = |s: &Scene| s.get_part("p").expect("p").faces.iter().map(|f| f.uvs.clone()).collect::<Vec<_>>();
    assert_eq!(uvs(&a), uvs(&b));
    assert_eq!(uvs(&a), uvs(&c), "set=0 alone is the same unwrap");

    assert!(err("p = box(1,1,1) | unwrap(set=2)").contains("set must be 0 or 1"));
    assert!(err("p = box(1,1,1) | unwrap(seams=diagonal)").contains("unknown identifier"));
    assert!(err("p = box(1,1,1) | unwrap(seams=\"diagonal\")").contains("unknown edge selector"));
    assert!(err("p = box(1,1,1) | unwrap(res=3)").contains("res must be"));
    assert!(err("p = box(1,1,1) | unwrap(texels=0)").contains("texels must be"));
    assert!(err("p = box(1,1,1) | unwrap(pad=-1)").contains("pad must be"));
    assert!(err("p = box(1,1,1) | unwrap(padding=4)").contains("padding"));
    assert!(err("p = box(1,1,1) | lightmap(margin=0.1)").contains("margin"));
    assert!(err("a = box(1,1,1)\natlas(parts=[a], size=512)").contains("size"));
}

#[test]
fn unwrap_set_seams_res_pad_texels() {
    let (s, text) = run(
        "p = cyl(1, 2, 16) | unwrap() | unwrap(80, set=1, seams=vertical, res=512, pad=4, texels=32)",
    );
    assert!(text.contains("uv: set=1 charts="), "{text}");
    assert!(text.contains("res=512 pad=4.00px texels=32.00px/unit"), "{text}");
    assert!(text.contains("seams=vertical(16)"), "{text}");
    let p = s.get_part("p").expect("p");
    assert!(in_unit_square(p, 0) && in_unit_square(p, 1));
    let d = uv_per_unit(p, 1) * 512.0;
    assert!((d - 32.0).abs() / 32.0 < 0.05, "{d}");
    assert!(uv_islands(p, 1).len() >= 18, "16 side faces + 2 caps: {}", uv_islands(p, 1).len());

    // set=1 leaves set 0 exactly as the first unwrap wrote it.
    let (only0, _) = run("p = cyl(1, 2, 16) | unwrap()");
    let q = only0.get_part("p").expect("p");
    assert!(p.faces.iter().zip(&q.faces).all(|(a, b)| a.uvs == b.uvs));

    // A density that cannot fit is scaled down and says so; a selector that matches nothing warns.
    let (_, text) = run("p = box(2,1,0.5) | unwrap(res=256, texels=5000)");
    assert!(text.contains("(target 5000.00 does not fit, scaled down)"), "{text}");
    let (_, text) = run("p = sphere(1) | unwrap(seams=boundary)");
    assert!(text.contains("seams=boundary matched no edges"), "{text}");
    // Functional form.
    let (s, _) = run("b = box(1,1,1)\np = unwrap(b, set=1, pad=2)");
    assert!(in_unit_square(s.get_part("p").expect("p"), 1));
}

#[test]
fn lightmap_writes_overlap_free_set_1() {
    let (s, text) = run("p = box(2,2,1) | cut(cyl(0.5, 3)) | bevel(top_rim, 0.1) | lightmap(res=512, pad=2)");
    assert!(text.contains("lightmap: set=1 charts="), "{text}");
    assert!(text.contains("res=512 pad=2.00px") && text.contains("overlaps=0"), "{text}");
    let p = s.get_part("p").expect("p");
    assert!(in_unit_square(p, 1));
    assert_eq!(count_uv_overlaps(&[p], 1), 0);
    assert!(p.faces.iter().all(|f| f.uvs.is_empty()), "set 0 untouched");
    let (s, _) = run("p = torus(1, 0.3) | lightmap()");
    let p = s.get_part("p").expect("p");
    assert!(in_unit_square(p, 1));
    assert_eq!(count_uv_overlaps(&[p], 1), 0);
}

#[test]
fn atlas_packs_named_parts_into_one_shared_set() {
    let src = "a = box(2,1,0.5) | group(\"kit/body\")\nb = cyl(0.25, 0.5) | move(3,0,0)\n_c = sphere(0.3)\n\
               d = atlas(parts=[a, b, _c], res=1024, pad=4)\nq = _c | move(0,3,0)";
    let (s, text) = run(src);
    assert!(text.contains("atlas: set=1 parts=3 charts="), "{text}");
    assert!(text.contains("overlaps=0") && text.contains("res=1024 pad=4.00px"), "{text}");
    let (a, b, q) = (s.get_part("a").expect("a"), s.get_part("b").expect("b"), s.get_part("q").expect("q"));
    assert_eq!(s.part_group("a"), Some("kit/body"), "atlas keeps the part's group");
    assert!(s.get_part("_c").is_err(), "private parts stay private");
    for m in [a, b, q] {
        assert!(in_unit_square(m, 1));
        assert!(m.faces.iter().all(|f| f.uvs.is_empty()));
    }
    assert_eq!(count_uv_overlaps(&[a, b, q], 1), 0);
    let (da, db, dq) = (uv_per_unit(a, 1), uv_per_unit(b, 1), uv_per_unit(q, 1));
    assert!((da - db).abs() / da < 0.05 && (da - dq).abs() / da < 0.05, "{da} {db} {dq}");
    let density = s.get_scalar("d").expect("atlas returns px/unit");
    assert!((density - da * 1024.0).abs() / density < 0.05, "{density} vs {}", da * 1024.0);

    // String names, positional list, explicit set and density; reuse reported on a second pass.
    let (s, text) = run(
        "a = box(1,1,1)\nb = box(2,2,2) | move(4,0,0)\natlas([\"a\", \"b\"], set=0, res=2048, texels=100)\natlas(parts=[a, b], set=0, res=2048, texels=100)",
    );
    assert!(text.contains("a=6(reused) b=6(reused)"), "{text}");
    for n in ["a", "b"] {
        let d = uv_per_unit(s.get_part(n).expect(n), 0) * 2048.0;
        assert!((d - 100.0).abs() < 5.0, "{n}: {d}");
    }

    assert!(err("a = box(1,1,1)\natlas(parts=[a, a])").contains("listed twice"));
    assert!(err("atlas(parts=[box(1,1,1)])").contains("must name existing parts"));
    assert!(err("atlas(parts=[\"nope\"])").contains("nope"));
    assert!(err("atlas()").contains("missing part list"));
    assert!(err("a = box(1,1,1)\natlas(a)").contains("parts must be a list"));
}

fn glb_json(bytes: &[u8]) -> String {
    let jlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    String::from_utf8(bytes[20..20 + jlen].to_vec()).expect("utf8")
}

#[test]
fn glb_has_tangent_only_with_a_normal_map() {
    let dir = std::env::temp_dir().join(format!("forma_uvp4_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let png = dir.join("n.png");
    std::fs::write(&png, render_view_png_bytes(&make_box(1.0, 1.0, 1.0, 1), 64, "iso").expect("png")).expect("write");
    let png = png.to_string_lossy().into_owned();
    let src = format!(
        "plain = box(1,1,1) | unwrap()\nalbedo = box(1,1,1) | unwrap() | mat(\"a\", base={png:?}) | move(2,0,0)\n\
         bumpy = sphere(0.5) | smooth() | unwrap() | lightmap() | mat(\"n\", normal={png:?}, uv=1) | move(4,0,0)"
    );
    let (s, _) = run(&src);
    let _ = std::fs::remove_dir_all(&dir);
    for (part, want) in [("plain", 0), ("albedo", 0), ("bumpy", 1)] {
        let j = glb_json(&s.export_part_glb_bytes(Some(part)).expect("glb"));
        assert_eq!(j.matches("\"TANGENT\"").count(), want, "{part}: {j}");
    }
    let scene = glb_json(&s.export_scene_glb_bytes(true).expect("scene glb"));
    assert_eq!(scene.matches("\"TANGENT\"").count(), 1, "{scene}");
    assert_eq!(scene.matches("\"type\":\"VEC4\"").count(), 1);
}

#[test]
fn ops_are_documented_in_the_uv_topic_not_the_base_spec() {
    let uv = spec_topic("uv").expect("uv topic");
    for needle in ["set=0|1", "seams=", "res=1024", "pad=4", "texels=", "lightmap(", "atlas(parts=", "TANGENT"] {
        assert!(uv.contains(needle), "uv topic lacks {needle}");
    }
    for op in ["lightmap", "atlas", "texels", "seams"] {
        assert!(!SPEC_PIPE.contains(op), "base spec must not grow: {op}");
    }
    assert!(SPEC_PIPE_GBNF.contains("\"lightmap\""));
    let e = err("p = box(1,1,1) | lightmap(1,2,3)");
    assert!(e.contains("(usage: lightmap(res=1024, pad=4))"), "{e}");
}
