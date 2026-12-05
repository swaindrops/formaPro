//! Phase 4: second UV set, seams, pixel padding, texel density, lightmaps, shared atlases, tangents.
use forma_core::decode::encode_png_rgba;
use forma_core::export::{write_glb_bytes, write_scene_glb_bytes};
use forma_core::mesh::edge_key;
use forma_core::primitives::{make_box, make_cylinder, make_sphere, make_torus};
use forma_core::selector::EdgeSelector;
use forma_core::tangent::mesh_corner_tangents;
use forma_core::uv::{
    atlas_pack, count_uv_overlaps, lightmap_unwrap, unwrap_lscm, unwrap_with_options, uv_islands, AtlasOptions,
    AtlasPx, UnwrapOptions,
};
use forma_core::{ImageRef, Material, PolyMesh, TextureRef};
use std::sync::Arc;

fn set_uvs(mesh: &PolyMesh, fi: usize, set: u8) -> &[[f32; 2]] {
    if set == 0 { &mesh.faces[fi].uvs } else { &mesh.faces[fi].uvs1 }
}

fn all_in_unit_square(mesh: &PolyMesh, set: u8) -> bool {
    (0..mesh.faces.len()).all(|fi| {
        let uvs = set_uvs(mesh, fi, set);
        uvs.len() == mesh.faces[fi].verts.len()
            && uvs.iter().all(|uv| (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]))
    })
}

/// Smallest Chebyshev gap between the bounding boxes of any two UV islands, in UV units.
fn min_island_gap(meshes: &[&PolyMesh], set: u8) -> f64 {
    let mut boxes: Vec<[f64; 4]> = Vec::new();
    for mesh in meshes {
        for island in uv_islands(mesh, set) {
            let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for fi in island {
                for uv in set_uvs(mesh, fi, set) {
                    b[0] = b[0].min(uv[0] as f64);
                    b[1] = b[1].min(uv[1] as f64);
                    b[2] = b[2].max(uv[0] as f64);
                    b[3] = b[3].max(uv[1] as f64);
                }
            }
            boxes.push(b);
        }
    }
    let mut best = f64::INFINITY;
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let (a, b) = (boxes[i], boxes[j]);
            let dx = (a[0] - b[2]).max(b[0] - a[2]);
            let dy = (a[1] - b[3]).max(b[1] - a[3]);
            best = best.min(dx.max(dy));
        }
    }
    best
}

/// Area-weighted mean of sqrt(uv area / 3D area): UV units per model unit.
fn uv_per_unit(mesh: &PolyMesh, set: u8) -> f64 {
    let (mut uv_area, mut area) = (0.0f64, 0.0f64);
    for fi in 0..mesh.faces.len() {
        let uvs = set_uvs(mesh, fi, set);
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
fn default_options_match_legacy_unwrap_bit_for_bit() {
    for mesh in [make_box(2.0, 1.0, 0.5, 1), make_cylinder(0.5, 2.0, 24, 1), make_sphere(1.0, 16, 12, 1)] {
        let mut a = mesh.clone();
        let mut b = mesh.clone();
        unwrap_lscm(&mut a, 45.0, 0.01).expect("legacy");
        unwrap_with_options(&mut b, &UnwrapOptions::default()).expect("options");
        for (fa, fb) in a.faces.iter().zip(&b.faces) {
            assert_eq!(fa.uvs, fb.uvs);
            assert!(fb.uvs1.is_empty());
        }
    }
}

#[test]
fn set_1_leaves_set_0_untouched() {
    let mut m = make_cylinder(0.5, 2.0, 24, 1);
    unwrap_lscm(&mut m, 45.0, 0.01).expect("set 0");
    let before: Vec<_> = m.faces.iter().map(|f| f.uvs.clone()).collect();
    let rep = unwrap_with_options(&mut m, &UnwrapOptions { set: 1, angle_deg: 66.0, ..Default::default() }).expect("set 1");
    assert_eq!(rep.set, 1);
    for (f, old) in m.faces.iter().zip(&before) {
        assert_eq!(&f.uvs, old, "set 0 must not change");
        assert_eq!(f.uvs1.len(), f.verts.len());
    }
    assert!(all_in_unit_square(&m, 1));
    assert!(unwrap_with_options(&mut m, &UnwrapOptions { set: 2, ..Default::default() }).is_err());
}

#[test]
fn seams_cut_charts_on_the_selected_edges() {
    // 16-sided prism: 22.5 degree dihedrals, so `vertical` selects the 16 side edges and an
    // 80 degree chart angle would otherwise merge neighbouring side faces.
    let base = make_cylinder(1.0, 2.0, 16, 1);
    let seams = EdgeSelector::Vertical.select(&base);
    assert_eq!(seams.len(), 16);

    let mut plain = base.clone();
    unwrap_with_options(&mut plain, &UnwrapOptions { angle_deg: 80.0, ..Default::default() }).expect("plain");
    let mut seamed = base;
    let rep = unwrap_with_options(&mut seamed, &UnwrapOptions { angle_deg: 80.0, seams: seams.clone(), ..Default::default() })
        .expect("seamed");
    assert_eq!(rep.stats.inverted_tris, 0);
    assert!(all_in_unit_square(&seamed, 0));
    assert_eq!(count_uv_overlaps(&[&seamed], 0), 0);

    // An edge is a chart boundary when its two faces disagree on the UV of a shared endpoint.
    let split_edges = |mesh: &PolyMesh| -> usize {
        let adj = mesh.build_adjacency();
        seams
            .iter()
            .filter(|&&(a, b)| {
                let faces = &adj.edge_faces[&edge_key(a, b)];
                let uv_of = |fi: usize, v: usize| {
                    let f = &mesh.faces[fi];
                    f.uvs[f.verts.iter().position(|&x| x == v).expect("vertex on face")]
                };
                uv_of(faces[0], a) != uv_of(faces[1], a) || uv_of(faces[0], b) != uv_of(faces[1], b)
            })
            .count()
    };
    assert_eq!(split_edges(&seamed), 16, "every seam edge must be a chart boundary");
    assert!(split_edges(&plain) < 16, "without seams some side faces share a chart");
    assert!(uv_islands(&seamed, 0).len() > uv_islands(&plain, 0).len());
}

#[test]
fn single_seam_edge_is_never_welded() {
    // One seam edge on a 12-sided wall whose neighbouring faces would otherwise share a chart.
    let mut m = make_cylinder(1.0, 1.0, 12, 1);
    let adj = m.build_adjacency();
    let seam = EdgeSelector::Vertical.select(&m)[0];
    let faces = adj.edge_faces[&edge_key(seam.0, seam.1)].clone();
    let rep = unwrap_with_options(&mut m, &UnwrapOptions { angle_deg: 60.0, seams: vec![seam], ..Default::default() })
        .expect("unwrap");
    assert_eq!(rep.stats.inverted_tris, 0);
    let uv_of = |fi: usize, v: usize| {
        let f = &m.faces[fi];
        f.uvs[f.verts.iter().position(|&x| x == v).expect("vertex on face")]
    };
    assert!(
        uv_of(faces[0], seam.0) != uv_of(faces[1], seam.0) || uv_of(faces[0], seam.1) != uv_of(faces[1], seam.1),
        "seam edge must not be welded in UV space"
    );
    assert_eq!(count_uv_overlaps(&[&m], 0), 0);
}

#[test]
fn res_and_pad_keep_pixel_gaps_between_charts() {
    for (res, pad) in [(256u32, 4.0f64), (1024, 8.0), (512, 2.0)] {
        let mut m = make_box(2.0, 1.0, 0.5, 1);
        let opts = UnwrapOptions { atlas: Some(AtlasPx { res, pad_px: pad, texels: None }), ..Default::default() };
        let rep = unwrap_with_options(&mut m, &opts).expect("unwrap");
        let px = rep.px.expect("px report");
        assert!((px.pad_px - pad).abs() < 1e-9);
        assert_eq!(uv_islands(&m, 0).len(), 6);
        let gap_px = min_island_gap(&[&m], 0) * res as f64;
        assert!(gap_px >= pad - 1e-3, "res={res} pad={pad}: gap {gap_px}px");
        // Half the padding is kept free along the atlas border.
        let border = m.faces.iter().flat_map(|f| f.uvs.iter()).fold(f64::INFINITY, |acc, uv| {
            acc.min(uv[0] as f64).min(uv[1] as f64).min(1.0 - uv[0] as f64).min(1.0 - uv[1] as f64)
        });
        assert!(border * res as f64 >= pad * 0.5 - 1e-3, "border {border}");
        assert!(all_in_unit_square(&m, 0));
    }
}

#[test]
fn texels_target_is_met_when_it_fits_and_scaled_down_when_not() {
    // Box surface area 7 units^2: 64 px/unit at 1024 px needs ~0.03 of the atlas.
    let mut m = make_box(2.0, 1.0, 0.5, 1);
    let opts = UnwrapOptions { atlas: Some(AtlasPx { res: 1024, pad_px: 4.0, texels: Some(64.0) }), ..Default::default() };
    let rep = unwrap_with_options(&mut m, &opts).expect("unwrap");
    let px = rep.px.expect("px");
    assert!(px.target_met);
    let measured = uv_per_unit(&m, 0) * 1024.0;
    assert!((measured - 64.0).abs() / 64.0 < 0.05, "measured {measured} px/unit");
    assert!((px.texels - 64.0).abs() < 1e-6);
    assert!(min_island_gap(&[&m], 0) * 1024.0 >= 4.0 - 1e-3);

    // 4096 px/unit cannot fit: scaled down, still inside the unit square, density reported.
    let mut big = make_box(2.0, 1.0, 0.5, 1);
    let opts = UnwrapOptions { atlas: Some(AtlasPx { res: 1024, pad_px: 4.0, texels: Some(4096.0) }), ..Default::default() };
    let rep = unwrap_with_options(&mut big, &opts).expect("unwrap");
    let px = rep.px.expect("px");
    assert!(!px.target_met);
    assert!(px.texels < 4096.0 && px.texels > 100.0, "{}", px.texels);
    assert!(all_in_unit_square(&big, 0));
    let measured = uv_per_unit(&big, 0) * 1024.0;
    assert!((measured - px.texels).abs() / px.texels < 0.05, "reported {} measured {measured}", px.texels);
}

#[test]
fn overlap_counter_detects_real_overlaps_only() {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    unwrap_lscm(&mut m, 45.0, 0.01).expect("unwrap");
    assert_eq!(count_uv_overlaps(&[&m], 0), 0);
    // Stack every face on the same square: all pairs of faces overlap.
    for f in &mut m.faces {
        f.uvs = vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
    }
    assert!(count_uv_overlaps(&[&m], 0) >= 15);
}

#[test]
fn lightmap_has_no_overlaps_and_stays_in_range() {
    let mut cut = make_box(2.0, 2.0, 1.0, 1);
    let tool = make_cylinder(0.5, 3.0, 24, 2);
    cut = forma_core::boolean::boolean_op(&cut, &tool, forma_core::boolean::BoolOp::Difference, None, 3).expect("cut");
    for mut m in [make_sphere(1.0, 24, 16, 1), make_torus(1.0, 0.3, 32, 16, 1), make_cylinder(0.5, 2.0, 32, 1), cut] {
        let before: Vec<_> = m.faces.iter().map(|f| f.uvs.clone()).collect();
        let rep = lightmap_unwrap(&mut m, 1024, 4.0).expect("lightmap");
        assert_eq!(rep.set, 1);
        assert_eq!(rep.stats.inverted_tris, 0);
        assert!(all_in_unit_square(&m, 1));
        assert_eq!(count_uv_overlaps(&[&m], 1), 0);
        assert!(min_island_gap(&[&m], 1) * 1024.0 >= 4.0 - 1e-3);
        for (f, old) in m.faces.iter().zip(&before) {
            assert_eq!(&f.uvs, old);
        }
    }
}

#[test]
fn atlas_shares_one_density_without_overlaps_between_parts() {
    let mut a = make_box(2.0, 1.0, 0.5, 1);
    let mut b = make_cylinder(0.25, 0.5, 24, 2);
    let (va, vb) = (a.verts.clone(), b.verts.clone());
    let rep = atlas_pack(&mut [&mut a, &mut b], &AtlasOptions::default()).expect("atlas");
    assert_eq!(rep.parts.len(), 2);
    assert!(rep.parts.iter().all(|&(charts, reused)| charts > 0 && !reused));
    assert_eq!((a.verts == va, b.verts == vb), (true, true), "geometry untouched");
    assert!(a.faces.iter().chain(&b.faces).all(|f| f.uvs.is_empty()), "set 0 untouched");
    assert!(all_in_unit_square(&a, 1) && all_in_unit_square(&b, 1));
    assert_eq!(count_uv_overlaps(&[&a, &b], 1), 0);
    assert!(min_island_gap(&[&a, &b], 1) * 1024.0 >= 4.0 - 1e-3);
    let (da, db) = (uv_per_unit(&a, 1), uv_per_unit(&b, 1));
    assert!((da - db).abs() / da < 0.05, "density a={da} b={db}");
    assert!((da * 1024.0 - rep.px.texels).abs() / rep.px.texels < 0.05);

    // Second run reuses the charts already on set 1 and keeps the same guarantees.
    let rep2 = atlas_pack(&mut [&mut a, &mut b], &AtlasOptions::default()).expect("atlas again");
    assert!(rep2.parts.iter().all(|&(_, reused)| reused));
    assert_eq!(rep2.stats.charts, rep.stats.charts);
    assert_eq!(count_uv_overlaps(&[&a, &b], 1), 0);
    let (da, db) = (uv_per_unit(&a, 1), uv_per_unit(&b, 1));
    assert!((da - db).abs() / da < 0.05);

    // Fixed density across three parts.
    let mut c = make_sphere(0.4, 16, 12, 3);
    let opts = AtlasOptions { px: AtlasPx { res: 2048, pad_px: 4.0, texels: Some(128.0) }, reuse: false, ..Default::default() };
    let rep3 = atlas_pack(&mut [&mut a, &mut b, &mut c], &opts).expect("atlas 3");
    assert!(rep3.px.target_met);
    for m in [&a, &b, &c] {
        let d = uv_per_unit(m, 1) * 2048.0;
        assert!((d - 128.0).abs() / 128.0 < 0.05, "{d}");
    }
    assert_eq!(count_uv_overlaps(&[&a, &b, &c], 1), 0);
}

fn tiny_png() -> Vec<u8> {
    encode_png_rgba(2, 2, &[128, 128, 255, 255].repeat(4))
}

fn with_material(mut mesh: PolyMesh, normal_set: Option<u8>) -> PolyMesh {
    let mut mat = Material { name: "m".into(), ..Material::default() };
    let image = ImageRef::from_bytes("n", tiny_png()).expect("image");
    match normal_set {
        Some(set) => {
            let mut t = TextureRef::new(image);
            t.tex_coord = set;
            mat.normal_tex = Some(t);
        }
        None => mat.base_color_tex = Some(TextureRef::new(image)),
    }
    let id = mesh.add_material(mat);
    for f in &mut mesh.faces {
        f.mat_id = id;
    }
    mesh
}

struct Glb {
    json: serde_json::Value,
    bin: Vec<u8>,
}

fn parse_glb(bytes: &[u8]) -> Glb {
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().expect("len")) as usize;
    let json = serde_json::from_slice(&bytes[20..20 + jlen]).expect("json");
    let bin = bytes[20 + jlen + 8..].to_vec();
    Glb { json, bin }
}

impl Glb {
    fn floats(&self, accessor: u64, comps: usize) -> Vec<Vec<f32>> {
        let acc = &self.json["accessors"][accessor as usize];
        let bv = &self.json["bufferViews"][acc["bufferView"].as_u64().expect("bv") as usize];
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
        let count = acc["count"].as_u64().expect("count") as usize;
        (0..count)
            .map(|i| {
                (0..comps)
                    .map(|c| {
                        let at = off + (i * comps + c) * 4;
                        f32::from_le_bytes(self.bin[at..at + 4].try_into().expect("f32"))
                    })
                    .collect()
            })
            .collect()
    }
    fn prims(&self) -> Vec<&serde_json::Value> {
        self.json["meshes"]
            .as_array()
            .expect("meshes")
            .iter()
            .flat_map(|m| m["primitives"].as_array().expect("prims").iter())
            .collect()
    }
}

fn check_tangents(glb: &Glb) -> (usize, usize) {
    let (mut plus, mut minus) = (0, 0);
    for prim in glb.prims() {
        let attrs = &prim["attributes"];
        let tan_acc = attrs["TANGENT"].as_u64().expect("TANGENT");
        assert_eq!(glb.json["accessors"][tan_acc as usize]["type"], "VEC4");
        assert_eq!(glb.json["accessors"][tan_acc as usize]["componentType"], 5126);
        let tangents = glb.floats(tan_acc, 4);
        let normals = glb.floats(attrs["NORMAL"].as_u64().expect("NORMAL"), 3);
        let positions = glb.floats(attrs["POSITION"].as_u64().expect("POSITION"), 3);
        assert_eq!(tangents.len(), normals.len());
        assert_eq!(tangents.len(), positions.len());
        for (t, n) in tangents.iter().zip(&normals) {
            let len = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-3, "tangent length {len}");
            assert!(t[3] == 1.0 || t[3] == -1.0, "w = {}", t[3]);
            let d = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
            assert!(d.abs() < 1e-3, "tangent not perpendicular to normal: {d}");
            if t[3] > 0.0 { plus += 1 } else { minus += 1 }
        }
    }
    (plus, minus)
}

#[test]
fn glb_writes_tangent_only_with_a_normal_map() {
    let mut base = make_sphere(1.0, 16, 12, 1);
    base.smooth_angle_deg = Some(60.0);
    unwrap_lscm(&mut base, 45.0, 0.01).expect("unwrap");

    let plain = write_glb_bytes(&base, true).expect("glb");
    assert!(!String::from_utf8_lossy(&plain).contains("TANGENT"));
    let albedo_only = write_glb_bytes(&with_material(base.clone(), None), true).expect("glb");
    assert!(!String::from_utf8_lossy(&albedo_only).contains("TANGENT"));

    let mapped = with_material(base.clone(), Some(0));
    let glb = parse_glb(&write_glb_bytes(&mapped, true).expect("glb"));
    let (plus, minus) = check_tangents(&glb);
    assert!(plus + minus > 0);

    let scene = parse_glb(&write_scene_glb_bytes(&[("a", &Arc::new(mapped), [0.0; 3]), ("b", &Arc::new(base.clone()), [3.0, 0.0, 0.0])], true).expect("scene glb"));
    let prims = scene.prims();
    assert_eq!(prims.len(), 2);
    assert_eq!(prims.iter().filter(|p| p["attributes"].get("TANGENT").is_some()).count(), 1);
    let only_mapped = Glb { json: serde_json::json!({ "meshes": [{ "primitives": [prims[0].clone()] }], "accessors": scene.json["accessors"].clone(), "bufferViews": scene.json["bufferViews"].clone() }), bin: scene.bin.clone() };
    check_tangents(&only_mapped);
}

#[test]
fn tangents_follow_the_normal_maps_uv_set_and_mirroring_flips_w() {
    // One quad facing +Z; set 0 upright in glTF convention, set 1 mirrored in u.
    let mut quad = PolyMesh::new();
    for p in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
        quad.verts.push(forma_core::math::Vec3::new(p.0, p.1, 0.0));
    }
    let mut f = forma_core::Face::new(vec![0usize, 1, 2, 3], forma_core::LineageId::default(), 1);
    f.uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    f.uvs1 = vec![[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 0.0]];
    quad.faces.push(f);

    for (set, want_w, want_x) in [(0u8, 1.0f32, 1.0f32), (1, -1.0, -1.0)] {
        let glb = parse_glb(&write_glb_bytes(&with_material(quad.clone(), Some(set)), false).expect("glb"));
        let prim = glb.prims()[0].clone();
        let tangents = glb.floats(prim["attributes"]["TANGENT"].as_u64().expect("TANGENT"), 4);
        assert_eq!(tangents.len(), 4);
        for t in &tangents {
            assert_eq!(t[3], want_w, "set {set}");
            assert!((t[0] - want_x).abs() < 1e-5 && t[1].abs() < 1e-5 && t[2].abs() < 1e-5, "{t:?}");
        }
        let corner = mesh_corner_tangents(&quad, set);
        assert_eq!(corner.len(), 1);
        assert!(corner[0].iter().all(|t| t[3] == want_w && (t[0] - want_x).abs() < 1e-5));
    }
}
