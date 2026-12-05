//! Library-level tests of the bake targets and the one-call pipeline.

use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_sphere};
use forma_core::{PolyMesh, Scene};
use forma_lang::{eval_script, Dialect};
use forma_tex::bake::{
    bake_ao, bake_box_projection, bake_normal_from_high, bake_object_normals, bake_positions,
    bake_procedural_color, bake_procedural_scalar, box_uvs, box_weights, pack_orm, scalar_to_map,
    AoSettings, BoxProjection, NormalBakeSettings, NormalSpace, FLAT_NORMAL,
};
use forma_tex::core_bridge::{self, image_from_rgba};
use forma_tex::detmath::to_u8;
use forma_tex::job::{assign_to_material, bake, ensure_uvs, BakeJob, BaseColor};
use forma_tex::procedural::Procedural;
use forma_tex::raster::rasterize;
use forma_tex::TriBvh;

/// Add a quad with image-upright UVs filling `[u0, u1] x [0, 1]`; corners are given
/// bottom-left, bottom-right, top-right, top-left as seen from the front.
fn add_quad(mesh: &mut PolyMesh, corners: [Vec3; 4], u0: f32, u1: f32) {
    let v: Vec<usize> = corners.iter().map(|&p| mesh.add_vert(p)).collect();
    let f = mesh.add_face(v, 0, None);
    mesh.faces[f].uvs = vec![[u0, 1.0], [u1, 1.0], [u1, 0.0], [u0, 0.0]];
}

/// Unit quad in the XY plane facing +Z.
fn plane(u0: f32, u1: f32) -> PolyMesh {
    let mut m = PolyMesh::new();
    add_quad(
        &mut m,
        [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
        u0,
        u1,
    );
    m
}

/// Floor (z = 0, facing +Z) in the left half of the atlas and a wall (x = 0, facing +X) in
/// the right half, meeting along the Y axis.
fn l_shape() -> PolyMesh {
    let mut m = plane(0.0, 0.5);
    add_quad(
        &mut m,
        [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 1.0), Vec3::new(0.0, 0.0, 1.0)],
        0.5,
        1.0,
    );
    m
}

fn script_parts(src: &str, names: &[&str]) -> Vec<PolyMesh> {
    let mut scene = Scene::new();
    scene.strict_manifold = false;
    eval_script(&mut scene, Dialect::Pipe, src).expect("script");
    names
        .iter()
        .map(|n| PolyMesh::clone(scene.get_part(n).expect("part")))
        .collect()
}

#[test]
fn ao_of_a_flat_plane_is_fully_open() {
    let mesh = plane(0.0, 1.0);
    let gb = rasterize(&mesh, 0, 16, 16).expect("raster");
    let bvh = TriBvh::build(&[&mesh]);
    let ao = bake_ao(&gb, &bvh, &AoSettings { samples: 64, max_distance: 0.0, offset: 0.0 }).expect("ao");
    assert_eq!(ao.len(), 256);
    assert!(ao.iter().all(|&v| v == 1.0), "plane AO min {:?}", ao.iter().cloned().fold(1.0f32, f32::min));
    assert!(bake_ao(&gb, &bvh, &AoSettings { samples: 0, ..AoSettings::default() }).is_err());
}

#[test]
fn ao_darkens_the_inside_corner_of_an_l_shape() {
    let mesh = l_shape();
    let (w, h) = (64u32, 32u32);
    let gb = rasterize(&mesh, 0, w, h).expect("raster");
    assert_eq!(gb.stats.covered, (w * h) as usize);
    let bvh = TriBvh::build(&[&mesh]);
    let ao = bake_ao(&gb, &bvh, &AoSettings { samples: 128, max_distance: 0.0, offset: 0.0 }).expect("ao");
    let at = |x: u32, y: u32| ao[(y * w + x) as usize];
    // Floor occupies atlas columns 0..32 with x = u * 2; column 0 touches the wall.
    let near = at(0, 16);
    let far = at(31, 16);
    assert!(near < 0.75, "corner texel should be occluded, got {near}");
    assert!(far > near + 0.15, "AO should open up away from the corner: near {near}, far {far}");
    assert!(far < 1.0, "an infinite-range ray still sees the wall from the far edge");
    // The wall (columns 32..64, z up the image) is darkest at its base, next to the floor.
    let wall_base = at(48, 31);
    let wall_top = at(48, 0);
    assert!(wall_base < 0.75 && wall_top > wall_base + 0.15, "wall base {wall_base}, top {wall_top}");
    assert!(ao.iter().all(|v| (0.0..=1.0).contains(v)));

    // A short ray distance confines the darkening to the corner.
    let short = bake_ao(&gb, &bvh, &AoSettings { samples: 128, max_distance: 0.1, offset: 0.0 }).expect("ao");
    assert!(short[(16 * w) as usize] < 0.9);
    assert_eq!(short[(16 * w + 31) as usize], 1.0);

    // Extra scene parts occlude too: a lid over the floor.
    let mut lid = PolyMesh::new();
    add_quad(
        &mut lid,
        [Vec3::new(0.0, 0.0, 0.2), Vec3::new(0.0, 1.0, 0.2), Vec3::new(1.0, 1.0, 0.2), Vec3::new(1.0, 0.0, 0.2)],
        0.0,
        1.0,
    );
    let with_lid = bake_ao(&gb, &TriBvh::build(&[&mesh, &lid]), &AoSettings { samples: 128, max_distance: 0.0, offset: 0.0 }).expect("ao");
    assert!(with_lid[(16 * w + 16) as usize] < 0.3);
}

#[test]
fn normal_bake_of_a_mesh_onto_itself_is_flat() {
    for mut mesh in [make_box(1.0, 1.5, 0.75, 0), make_sphere(1.0, 24, 12, 0)] {
        forma_core::uv::unwrap_lscm(&mut mesh, 45.0, 0.02).expect("unwrap");
        let gb = rasterize(&mesh, 0, 96, 96).expect("raster");
        let high = TriBvh::build(&[&mesh]);
        let (map, stats) = bake_normal_from_high(&gb, &high, &NormalBakeSettings::default(), 4).expect("bake");
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.hits, gb.stats.covered);
        assert!(stats.hits > 1000);
        for px in map.data.chunks_exact(4) {
            assert!(px[0].abs_diff(128) <= 1 && px[1].abs_diff(128) <= 1 && px[2] >= 254 && px[3] == 255, "not flat: {px:?}");
        }
    }
}

#[test]
fn smooth_sphere_onto_decimated_sphere_is_mostly_flat() {
    let parts = script_parts(
        "hi = sphere(1) | subsurf(1)\nlo = sphere(1) | decimate(ratio=0.25) | unwrap()",
        &["hi", "lo"],
    );
    let (hi, lo) = (&parts[0], &parts[1]);
    assert!(lo.faces.len() < hi.faces.len() / 2, "lo {} hi {}", lo.faces.len(), hi.faces.len());
    let gb = rasterize(lo, 0, 128, 128).expect("raster");
    let settings = NormalBakeSettings { cage: 0.1, depth: None, space: NormalSpace::Tangent };
    let (map, stats) = bake_normal_from_high(&gb, &TriBvh::build(&[hi]), &settings, 4).expect("bake");
    assert!(stats.hits * 100 >= gb.stats.covered * 99, "hits {} of {}", stats.hits, gb.stats.covered);
    let mut flat = 0usize;
    let mut covered = 0usize;
    for (px, texel) in map.data.chunks_exact(4).zip(&gb.texels) {
        if texel.covered {
            covered += 1;
            if px[0].abs_diff(128) <= 40 && px[1].abs_diff(128) <= 40 && px[2] >= 225 {
                flat += 1;
            }
        }
    }
    assert!(flat * 100 >= covered * 90, "only {flat} of {covered} texels are near-flat");

    // The same surfaces in object space reproduce the radial direction.
    let object = NormalBakeSettings { space: NormalSpace::Object, ..settings };
    let (omap, _) = bake_normal_from_high(&gb, &TriBvh::build(&[hi]), &object, 0).expect("bake");
    let mut close = 0usize;
    for (px, texel) in omap.data.chunks_exact(4).zip(&gb.texels) {
        if texel.covered {
            let n = Vec3::new(f64::from(px[0]), f64::from(px[1]), f64::from(px[2])) * (2.0 / 255.0) - Vec3::splat(1.0);
            if n.normalized().dot(texel.position.normalized()) > 0.97 {
                close += 1;
            }
        }
    }
    assert!(close * 100 >= covered * 95, "object normals: {close} of {covered}");
}

#[test]
fn normal_bake_encodes_a_tilted_high_surface_and_falls_back_to_flat() {
    let low = plane(0.0, 1.0);
    let gb = rasterize(&low, 0, 16, 16).expect("raster");
    // High surface: a plane tilted about Y so its normal leans toward +X, just above the low.
    let tilt = 0.3f64;
    let mut high = PolyMesh::new();
    let z = |x: f64| 0.01 - tilt * (x - 0.5);
    add_quad(
        &mut high,
        [Vec3::new(-1.0, -1.0, z(-1.0)), Vec3::new(2.0, -1.0, z(2.0)), Vec3::new(2.0, 2.0, z(2.0)), Vec3::new(-1.0, 2.0, z(-1.0))],
        0.0,
        1.0,
    );
    let expected = Vec3::new(tilt, 0.0, 1.0).normalized();
    let settings = NormalBakeSettings { cage: 0.5, depth: None, space: NormalSpace::Tangent };
    let (map, stats) = bake_normal_from_high(&gb, &TriBvh::build(&[&high]), &settings, 0).expect("bake");
    assert_eq!((stats.hits, stats.misses), (256, 0));
    // Tangent is +X, bitangent +Y (image up), so the lean shows in red only.
    let want = [to_u8(expected.x * 0.5 + 0.5), 128, to_u8(expected.z * 0.5 + 0.5), 255];
    assert!(want[0] > 150);
    for px in map.data.chunks_exact(4) {
        assert!(px[0].abs_diff(want[0]) <= 1 && px[1].abs_diff(want[1]) <= 1 && px[2].abs_diff(want[2]) <= 1, "{px:?} vs {want:?}");
    }

    // Out of reach: every texel misses and is written flat.
    let tight = NormalBakeSettings { cage: 0.001, depth: Some(0.001), space: NormalSpace::Tangent };
    let mut far = high.clone();
    far.translate(Vec3::new(0.0, 0.0, 5.0));
    let (map, stats) = bake_normal_from_high(&gb, &TriBvh::build(&[&far]), &tight, 0).expect("bake");
    assert_eq!((stats.hits, stats.misses), (0, 256));
    assert!(map.data.chunks_exact(4).all(|px| px == FLAT_NORMAL));

    // A back-facing high surface is skipped rather than baked inside out.
    let mut flipped = high.clone();
    flipped.flip_winding();
    let (_, stats) = bake_normal_from_high(&gb, &TriBvh::build(&[&flipped]), &settings, 0).expect("bake");
    assert_eq!(stats.hits, 0);

    assert!(bake_normal_from_high(&gb, &TriBvh::build(&[&high]), &NormalBakeSettings { cage: -1.0, ..settings }, 0).is_err());
    assert!(bake_normal_from_high(&gb, &TriBvh::build(&[&high]), &NormalBakeSettings { cage: 0.0, depth: Some(0.0), ..settings }, 0).is_err());
}

#[test]
fn procedural_color_and_scalar_bakes_match_direct_evaluation() {
    let mesh = plane(0.0, 0.5);
    let gb = rasterize(&mesh, 0, 32, 16).expect("raster");
    let color = Procedural::parse("noise(scale=6, detail=3) | ramp(#2b1d0e, #c49a6c)").expect("expr");
    let rough = Procedural::parse("gradient(axis=x, offset=0) | ramp(0.25, 0.75)").expect("expr");
    let metal = Procedural::parse("checker(4, a=1, b=0)").expect("expr");

    let base = bake_procedural_color(&gb, &color, 0).expect("bake");
    let r = bake_procedural_scalar(&gb, &rough);
    let m = bake_procedural_scalar(&gb, &metal);
    let ao: Vec<f32> = gb.texels.iter().map(|t| if t.covered { 0.5 } else { 1.0 }).collect();
    let orm = pack_orm(&gb, Some(&ao), Some(&r), Some(&m), 0).expect("orm");
    let partial = pack_orm(&gb, None, Some(&r), None, 0).expect("orm");

    for (i, texel) in gb.texels.iter().enumerate() {
        let px = &base.data[i * 4..i * 4 + 4];
        if texel.covered {
            let c = color.color(texel.position);
            assert_eq!(px, [to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), 255]);
            let want_r = to_u8(rough.value(texel.position));
            let want_m = to_u8(metal.value(texel.position));
            assert!(want_m == 0 || want_m == 255);
            assert_eq!(&orm.data[i * 4..i * 4 + 4], [128, want_r, want_m, 255]);
            assert_eq!(&partial.data[i * 4..i * 4 + 4], [255, want_r, 255, 255]);
        } else {
            assert_eq!(px, [0, 0, 0, 255]);
            assert_eq!(&orm.data[i * 4..i * 4 + 4], [255, 255, 255, 255]);
        }
    }
    // Roughness follows x across the quad: 0.25 at x = 0 rising to 0.75 at x = 1.
    assert!(orm.pixel(0, 8).expect("px")[1] < orm.pixel(15, 8).expect("px")[1]);
    assert!(pack_orm(&gb, Some(&ao[..3]), None, None, 0).is_err());
    assert!(scalar_to_map(&gb, &r[..5], 0).is_err());
    let grey = scalar_to_map(&gb, &r, 0).expect("grey");
    assert_eq!(grey.pixel(3, 3).map(|p| p[0]), orm.pixel(3, 3).map(|p| p[1]));
    assert!(grey.pixel(32, 0).is_none());
}

#[test]
fn margin_extends_charts_without_touching_covered_texels() {
    let mesh = plane(0.0, 0.5);
    let gb = rasterize(&mesh, 0, 32, 16).expect("raster");
    let p = Procedural::parse("noise(scale=9)").expect("expr");
    let bare = bake_procedural_color(&gb, &p, 0).expect("bake");
    let grown = bake_procedural_color(&gb, &p, 5).expect("bake");
    for y in 0..16u32 {
        for x in 0..32u32 {
            let (a, b) = (bare.pixel(x, y).expect("px"), grown.pixel(x, y).expect("px"));
            if x < 16 {
                assert_eq!(a, b, "covered texel changed at {x},{y}");
            } else if x < 21 {
                assert_ne!(b, [0, 0, 0, 255], "margin missing at {x},{y}");
                assert_eq!(b[3], 255);
            } else {
                assert_eq!(b, [0, 0, 0, 255], "margin too wide at {x},{y}");
            }
        }
    }
    // The first margin column repeats the chart's edge colors (average of 2-3 neighbours).
    let edge = grown.pixel(15, 8).expect("px");
    let first = grown.pixel(16, 8).expect("px");
    assert!(first[0].abs_diff(edge[0]) < 40);
}

#[test]
fn box_projection_blends_three_upright_projections() {
    // One-hot weights without blending, normalized weights with it.
    assert_eq!(box_weights(Vec3::new(0.2, -0.9, 0.3).normalized(), 0.0), [0.0, 1.0, 0.0]);
    assert_eq!(box_weights(Vec3::Z, 0.5), [0.0, 0.0, 1.0]);
    let w = box_weights(Vec3::new(1.0, 1.0, 0.0).normalized(), 0.2);
    assert!((w[0] - 0.5).abs() < 1e-12 && (w[1] - 0.5).abs() < 1e-12 && w[2] == 0.0);
    let soft = box_weights(Vec3::new(0.8, 0.6, 0.0), 1.0);
    let sharp = box_weights(Vec3::new(0.8, 0.6, 0.0), 0.1);
    assert!((soft[0] + soft[1] + soft[2] - 1.0).abs() < 1e-12);
    assert!(sharp[0] > soft[0] && soft[0] > 0.5);
    assert!(box_weights(Vec3::ZERO, 0.3).iter().sum::<f64>() == 1.0);

    // Upright and unmirrored when each face is viewed from outside.
    let p = Vec3::new(0.2, 0.3, 0.4);
    assert_eq!(box_uvs(p, Vec3::X, 1.0)[0], [0.3, -0.4]);
    assert_eq!(box_uvs(p, -Vec3::X, 1.0)[0], [-0.3, -0.4]);
    assert_eq!(box_uvs(p, Vec3::Y, 1.0)[1], [-0.2, -0.4]);
    assert_eq!(box_uvs(p, -Vec3::Y, 1.0)[1], [0.2, -0.4]);
    assert_eq!(box_uvs(p, Vec3::Z, 1.0)[2], [0.2, -0.3]);
    assert_eq!(box_uvs(p, -Vec3::Z, 1.0)[2], [-0.2, -0.3]);
    assert_eq!(box_uvs(p, Vec3::Z, 2.0)[2], [0.1, -0.15]);

    // A solid image comes out solid whatever the blend.
    let mut cube = make_box(1.0, 1.0, 1.0, 0);
    forma_core::uv::unwrap_lscm(&mut cube, 45.0, 0.02).expect("unwrap");
    let gb = rasterize(&cube, 0, 64, 64).expect("raster");
    let solid = image_from_rgba(2, 2, [10u8, 200, 90, 255].repeat(4)).expect("image");
    let map = bake_box_projection(&gb, &solid, BoxProjection { scale: 0.37, blend: 0.6 }, 2).expect("bake");
    for (px, texel) in map.data.chunks_exact(4).zip(&gb.texels) {
        if texel.covered {
            assert_eq!(px, [10, 200, 90, 255]);
        }
    }

    // Left half red, right half blue, one repeat per unit: on the +Z quad u = x, so the
    // image's left half lands on x < 0.5.
    let halves = image_from_rgba(2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255]).expect("image");
    let quad = plane(0.0, 1.0);
    let qgb = rasterize(&quad, 0, 16, 16).expect("raster");
    let map = bake_box_projection(&qgb, &halves, BoxProjection { scale: 1.0, blend: 0.0 }, 0).expect("bake");
    let left = map.pixel(3, 8).expect("px");
    let right = map.pixel(12, 8).expect("px");
    assert!(left[0] > 200 && left[2] < 60, "left {left:?}");
    assert!(right[2] > 200 && right[0] < 60, "right {right:?}");

    assert!(bake_box_projection(&qgb, &halves, BoxProjection { scale: 0.0, blend: 0.2 }, 0).is_err());
    let broken = forma_tex::Image { width: 4, height: 4, data: vec![0; 5] };
    assert!(bake_box_projection(&qgb, &broken, BoxProjection::default(), 0).is_err());
}

#[test]
fn object_normal_and_position_maps() {
    let mesh = plane(0.0, 1.0);
    let gb = rasterize(&mesh, 0, 8, 8).expect("raster");
    let normals = bake_object_normals(&gb, 0).expect("normals");
    assert!(normals.data.chunks_exact(4).all(|px| px == [128, 128, 255, 255]));
    let (pos, bounds) = bake_positions(&gb, 0).expect("positions");
    assert!((bounds.min.x - 0.0625).abs() < 1e-9 && (bounds.max.x - 0.9375).abs() < 1e-9);
    // Red rises with x (left to right), green with y (bottom to top); the flat axis is 0.5.
    assert_eq!(pos.pixel(0, 7).expect("px"), [0, 0, 128, 255]);
    assert_eq!(pos.pixel(7, 0).expect("px"), [255, 255, 128, 255]);
    assert_eq!(pos.pixel(7, 7).expect("px"), [255, 0, 128, 255]);
}

#[test]
fn pipeline_bakes_every_target_deterministically() {
    let parts = script_parts("lo = box(2, 1, 1)\nhi = box(1.96, 0.96, 0.96)\nprop = box(0.5, 0.5, 2) | move(1.4, 0, 0)", &["lo", "hi", "prop"]);
    let mut lo = parts[0].clone();
    assert!(ensure_uvs(&mut lo, 0, 4, 64).expect("uvs"), "box should be auto-unwrapped");
    assert!(!ensure_uvs(&mut lo, 0, 4, 64).expect("uvs"), "second call keeps the existing UVs");
    let job = BakeJob {
        width: 64,
        height: 48,
        margin: 3,
        base_color: Some(BaseColor::Procedural(Procedural::parse("brick(scale=4)").expect("expr"))),
        roughness: Some(Procedural::parse("noise(12) | ramp(0.35, 0.8)").expect("expr")),
        metallic: None,
        ao: Some(AoSettings { samples: 16, max_distance: 1.0, offset: 0.0 }),
        occluders: vec![&parts[2]],
        normal_from: Some((&parts[1], NormalBakeSettings { cage: 0.3, depth: None, space: NormalSpace::Tangent })),
        object_normal: true,
        position: true,
        ..BakeJob::default()
    };
    let a = bake(&lo, &job).expect("bake");
    let b = bake(&lo, &job).expect("bake");
    let names: Vec<&str> = a.maps().iter().map(|(n, _)| *n).collect();
    assert_eq!(names, ["basecolor", "orm", "normal", "normal_object", "position"]);
    for ((name, ma), (_, mb)) in a.maps().into_iter().zip(b.maps()) {
        assert_eq!((ma.width, ma.height), (64, 48));
        assert_eq!(ma.data, mb.data, "{name} is not deterministic");
        assert!(ma.data.chunks_exact(4).all(|px| px[3] == 255), "{name} alpha");
        let png = ma.to_png().expect("png");
        let back = core_bridge::decode_image(&png).expect("decode");
        assert_eq!(back.data, ma.data, "{name} PNG round trip");
    }
    assert!(a.orm_has_occlusion && a.orm_has_roughness && !a.orm_has_metallic);
    assert!(a.raster.covered > 500 && a.raster.overlap_texels == 0);
    let mean = a.ao_mean.expect("ao");
    assert!(mean > 0.5 && mean < 1.0, "prop should occlude part of the box: {mean}");
    let ns = a.normal_stats.expect("normal stats");
    assert!(ns.hits > ns.misses * 20, "hits {} misses {}", ns.hits, ns.misses);
    // Unbaked metallic channel stays at 1 so the material factor passes through.
    assert!(a.orm.as_ref().expect("orm").data.chunks_exact(4).all(|px| px[2] == 255));
    // Without the prop the box is unoccluded.
    let open = bake(&lo, &BakeJob { occluders: Vec::new(), ..job.clone() }).expect("bake");
    assert_eq!(open.ao_mean, Some(1.0));

}

#[test]
fn baked_glb_round_trips_slots_and_image_bytes() {
    let parts = script_parts(
        "lo = box(2, 1, 1) | mat(\"paint\", color=(0.9, 0.2, 0.1, 0.8), metallic=0.3, roughness=0.4)\nhi = box(1.96, 0.96, 0.96)",
        &["lo", "hi"],
    );
    let mut lo = parts[0].clone();
    ensure_uvs(&mut lo, 0, 2, 32).expect("uvs");
    let job = BakeJob {
        width: 32,
        height: 32,
        margin: 2,
        base_color: Some(BaseColor::Procedural(Procedural::parse("checker(4, a=#d04020, b=#f0e0c0)").expect("expr"))),
        roughness: Some(Procedural::parse("noise(6) | ramp(0.3, 0.9)").expect("expr")),
        ao: Some(AoSettings { samples: 8, max_distance: 1.0, offset: 0.0 }),
        normal_from: Some((&parts[1], NormalBakeSettings { cage: 0.1, depth: None, space: NormalSpace::Tangent })),
        ..BakeJob::default()
    };
    let out = bake(&lo, &job).expect("bake");
    assign_to_material(&mut lo, "lo", &out).expect("assign");

    let base_png = out.base_color.as_ref().expect("base").to_png().expect("png");
    let orm_png = out.orm.as_ref().expect("orm").to_png().expect("png");
    let normal_png = out.normal.as_ref().expect("normal").to_png().expect("png");

    let glb = forma_core::export::write_glb_bytes(&lo, true).expect("glb");
    let back = forma_core::import::read_glb_bytes(&glb).expect("import");
    assert_eq!(back.materials.len(), 1);
    let m = &back.materials[0];

    let base = m.base_color_tex.as_ref().expect("base slot");
    assert_eq!(base.image.bytes.as_slice(), base_png.as_slice());
    assert_eq!((base.image.width, base.image.height, base.tex_coord), (32, 32, 0));
    assert_eq!(base.image.name, "lo_basecolor");
    let mr = m.metallic_roughness_tex.as_ref().expect("metallic-roughness slot");
    let ao = m.occlusion_tex.as_ref().expect("occlusion slot");
    assert_eq!(mr.image.bytes.as_slice(), orm_png.as_slice());
    assert_eq!(ao.image.hash, mr.image.hash, "ORM image is shared by both slots");
    assert_eq!(ao.image.name, "lo_orm");
    let normal = m.normal_tex.as_ref().expect("normal slot");
    assert_eq!(normal.image.bytes.as_slice(), normal_png.as_slice());
    assert!(m.emissive_tex.is_none());

    // Factors of baked channels are 1; the rest keep the script's values.
    assert!(m.color[..3].iter().all(|c| (c - 1.0).abs() < 1e-4), "base color factor {:?}", m.color);
    assert!((m.color[3] - 0.8).abs() < 1e-4, "alpha kept: {}", m.color[3]);
    assert!((m.roughness - 1.0).abs() < 1e-6);
    assert!((m.metallic - 0.3).abs() < 1e-6, "unbaked metallic keeps its factor: {}", m.metallic);
    assert!((m.normal_scale - 1.0).abs() < 1e-6 && (m.occlusion_strength - 1.0).abs() < 1e-6);

    // The embedded images decode back to the baked pixels, and the UVs survive.
    let decoded = core_bridge::decode_image(&base.image.bytes).expect("decode");
    assert_eq!(decoded.data, out.base_color.as_ref().expect("base").data);
    assert!(back.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    // A second export is byte-identical.
    assert_eq!(glb, forma_core::export::write_glb_bytes(&lo, true).expect("glb"));
}

#[test]
fn second_uv_set_bakes_and_exports_with_tex_coord_1() {
    let mut cube = make_box(1.0, 1.0, 1.0, 0);
    // A missing set 1 is created with the kernel's lightmap unwrap; set 0 is left alone.
    let mut auto = cube.clone();
    assert!(ensure_uvs(&mut auto, 1, 2, 64).expect("lightmap unwrap"));
    assert!(auto.faces.iter().all(|f| f.uvs1.len() == f.verts.len() && f.uvs.is_empty()));
    assert!(auto.faces.iter().flat_map(|f| &f.uvs1).all(|uv| (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1])));
    let auto_job = BakeJob { uv_set: 1, width: 64, height: 64, margin: 2, object_normal: true, ..BakeJob::default() };
    let auto_out = bake(&auto, &auto_job).expect("bake into the new set 1");
    assert_eq!(auto_out.raster.overlap_texels, 0, "lightmap charts do not overlap");
    assert!(auto_out.raster.covered > 1000);
    ensure_uvs(&mut cube, 0, 2, 32).expect("uvs");
    // Use the unwrap as the lightmap set and give set 0 a different, overlapping layout.
    for f in &mut cube.faces {
        f.uvs1 = f.uvs.clone();
        f.uvs = vec![[0.0, 0.0]; f.verts.len()];
    }
    assert!(!ensure_uvs(&mut cube, 1, 2, 32).expect("set 1 exists"));
    let job = BakeJob {
        uv_set: 1,
        width: 32,
        height: 32,
        margin: 2,
        ao: Some(AoSettings { samples: 4, max_distance: 0.5, offset: 0.0 }),
        ..BakeJob::default()
    };
    let out = bake(&cube, &job).expect("bake");
    assert_eq!(out.uv_set, 1);
    assert!(out.raster.covered > 300);
    assign_to_material(&mut cube, "cube", &out).expect("assign");
    let glb = forma_core::export::write_glb_bytes(&cube, true).expect("glb");
    let back = forma_core::import::read_glb_bytes(&glb).expect("import");
    let m = &back.materials[0];
    let ao = m.occlusion_tex.as_ref().expect("occlusion slot");
    assert_eq!(ao.tex_coord, 1);
    assert!(m.metallic_roughness_tex.is_none() && m.base_color_tex.is_none());
    assert!(back.faces.iter().all(|f| f.uvs1.len() == f.verts.len()), "TEXCOORD_1 survives");
}

#[test]
fn pipeline_reports_clear_errors() {
    let cube = make_box(1.0, 1.0, 1.0, 0);
    let base = || Some(BaseColor::Procedural(Procedural::parse("0.5").expect("expr")));
    // Nothing requested.
    assert!(bake(&cube, &BakeJob::default()).expect_err("empty job").contains("nothing to bake"));
    // No UVs.
    let err = bake(&cube, &BakeJob { base_color: base(), width: 16, height: 16, ..BakeJob::default() }).expect_err("no uvs");
    assert!(err.contains("no usable UVs"), "{err}");
    // Bad sizes and UV sets.
    assert!(bake(&cube, &BakeJob { base_color: base(), width: 0, ..BakeJob::default() }).is_err());
    assert!(bake(&cube, &BakeJob { base_color: base(), uv_set: 2, ..BakeJob::default() }).is_err());
    let mut copy = cube.clone();
    assert!(ensure_uvs(&mut copy, 2, 4, 64).is_err());
    assert!(ensure_uvs(&mut PolyMesh::new(), 1, 4, 64).is_err());
    assert!(ensure_uvs(&mut PolyMesh::new(), 0, 4, 64).is_err());
    // Empty high mesh.
    let mut lo = cube;
    ensure_uvs(&mut lo, 0, 2, 32).expect("uvs");
    let empty = PolyMesh::new();
    let err = bake(&lo, &BakeJob { width: 32, height: 32, normal_from: Some((&empty, NormalBakeSettings::default())), ..BakeJob::default() }).expect_err("empty high");
    assert!(err.contains("high-resolution"), "{err}");
}
