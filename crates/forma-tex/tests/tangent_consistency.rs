//! A baked tangent-space normal map must decode to the right world normal when a viewer
//! combines it with the tangents the GLB exporter writes (`forma_core::tangent`).

use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_sphere};
use forma_core::tangent::mesh_corner_tangents;
use forma_tex::bake::{bake_normal_from_high, NormalBakeSettings, NormalSpace};
use forma_tex::job::ensure_uvs;
use forma_tex::raster::rasterize;
use forma_tex::TriBvh;

const SPHERE_R: f64 = 3.0;
const CAGE: f64 = 4.0;

/// Where a ray from `origin` along unit `dir` first meets the sphere of radius `SPHERE_R`.
fn sphere_hit(origin: Vec3, dir: Vec3) -> Vec3 {
    let b = origin.dot(dir);
    let c = origin.dot(origin) - SPHERE_R * SPHERE_R;
    let t = -b - (b * b - c).max(0.0).sqrt();
    origin + dir * t
}

fn check(uv_set: u8) -> (usize, usize) {
    let mut low = make_box(2.0, 2.0, 2.0, 1);
    assert!(ensure_uvs(&mut low, uv_set, 4, 128).expect("uvs"), "set {uv_set} is created on demand");
    let mut high = make_sphere(SPHERE_R, 96, 64, 1);
    high.smooth_angle_deg = Some(180.0);

    let gb = rasterize(&low, uv_set, 128, 128).expect("raster");
    let settings = NormalBakeSettings { cage: CAGE, depth: None, space: NormalSpace::Tangent };
    let (map, stats) = bake_normal_from_high(&gb, &TriBvh::build(&[&high]), &settings, 0).expect("bake");
    assert!(stats.hits > 2000 && stats.misses == 0, "{stats:?}");

    // The frame a glTF viewer builds: exported TANGENT.xyz, B = cross(N, T) * w.
    let exported = mesh_corner_tangents(&low, uv_set);
    let (mut plus, mut minus, mut checked) = (0usize, 0usize, 0usize);
    for (texel, px) in gb.texels.iter().zip(map.data.chunks_exact(4)) {
        if !texel.covered || texel.bary.iter().any(|&b| b < 0.02) {
            continue;
        }
        let corners = texel.corners.map(|c| exported[texel.face as usize][usize::from(c)]);
        let w = f64::from(corners[0][3]);
        assert!(corners.iter().all(|c| f64::from(c[3]) == w), "one handedness per triangle");
        let n = texel.normal_vec();
        let mut t = Vec3::ZERO;
        for (c, &b) in corners.iter().zip(&texel.bary) {
            t += Vec3::new(f64::from(c[0]), f64::from(c[1]), f64::from(c[2])) * f64::from(b);
        }
        let t = (t - n * n.dot(t)).normalized();
        let b = n.cross(t) * w;
        let d = |k: usize| f64::from(px[k]) / 255.0 * 2.0 - 1.0;
        let world = (t * d(0) + b * d(1) + n * d(2)).normalized();
        let want = sphere_hit(texel.position + n * CAGE, -n).normalized();
        let cos = world.dot(want);
        assert!(cos > 0.998, "set {uv_set} face {} w={w}: decoded {world:?}, high surface {want:?} (cos {cos})", texel.face);
        // The bake must lean: a flat map would also pass near face centers only.
        if w > 0.0 { plus += 1 } else { minus += 1 }
        checked += 1;
    }
    assert!(checked > 1500, "checked {checked}");
    (plus, minus)
}

#[test]
fn baked_normal_map_decodes_with_exported_tangents() {
    let (plus, minus) = check(0);
    assert!(plus + minus > 0);
}

#[test]
fn baked_normal_map_decodes_with_exported_tangents_in_set_1() {
    check(1);
}

/// The lean is real: with the bitangent flipped the same texels decode to the wrong normal,
/// so the test above does pin the handedness convention.
#[test]
fn flipped_handedness_would_be_detected() {
    let mut low = make_box(2.0, 2.0, 2.0, 1);
    ensure_uvs(&mut low, 0, 4, 128).expect("uvs");
    let mut high = make_sphere(SPHERE_R, 96, 64, 1);
    high.smooth_angle_deg = Some(180.0);
    let gb = rasterize(&low, 0, 128, 128).expect("raster");
    let settings = NormalBakeSettings { cage: CAGE, depth: None, space: NormalSpace::Tangent };
    let (map, _) = bake_normal_from_high(&gb, &TriBvh::build(&[&high]), &settings, 0).expect("bake");
    let mut wrong = 0;
    for (texel, px) in gb.texels.iter().zip(map.data.chunks_exact(4)) {
        if !texel.covered {
            continue;
        }
        let n = texel.normal_vec();
        let (t, b) = (texel.tangent_vec(), texel.bitangent_vec() * -1.0);
        let d = |k: usize| f64::from(px[k]) / 255.0 * 2.0 - 1.0;
        let world = (t * d(0) + b * d(1) + n * d(2)).normalized();
        let want = sphere_hit(texel.position + n * CAGE, -n).normalized();
        if world.dot(want) < 0.99 {
            wrong += 1;
        }
    }
    assert!(wrong > 1000, "only {wrong} texels notice a flipped bitangent");
}
