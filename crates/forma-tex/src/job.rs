//! One-call bake pipeline: rasterize a part's UV set, run the requested targets, and hand
//! back the maps. The `forma-tex` binary is a thin wrapper around [`bake`].

use crate::bake::{
    bake_ao, bake_box_projection, bake_normal_from_high, bake_object_normals, bake_positions,
    bake_procedural_color, bake_procedural_scalar, pack_orm, AoSettings, BoxProjection,
    NormalBakeSettings, NormalBakeStats, RgbaMap,
};
use crate::bvh::TriBvh;
use crate::core_bridge::{self, Image, TextureAssignment};
use crate::procedural::Procedural;
use crate::raster::{rasterize, RasterStats};
use forma_core::math::Aabb;
use forma_core::PolyMesh;

/// Where the base color comes from.
#[derive(Debug, Clone)]
pub enum BaseColor {
    Procedural(Procedural),
    BoxImage { image: Image, projection: BoxProjection },
}

/// Everything one bake should produce for one part.
#[derive(Debug, Clone)]
pub struct BakeJob<'a> {
    /// UV set to bake into (0 or 1).
    pub uv_set: u8,
    pub width: u32,
    pub height: u32,
    /// Island margin in texels.
    pub margin: u32,
    pub base_color: Option<BaseColor>,
    pub roughness: Option<Procedural>,
    pub metallic: Option<Procedural>,
    pub ao: Option<AoSettings>,
    /// Extra meshes that cast occlusion onto the part (already in the part's space).
    pub occluders: Vec<&'a PolyMesh>,
    /// High-resolution mesh for the tangent-space normal map.
    pub normal_from: Option<(&'a PolyMesh, NormalBakeSettings)>,
    /// Also write the part's own object-space normals.
    pub object_normal: bool,
    /// Also write a position map normalized to the part's bounds.
    pub position: bool,
}

impl Default for BakeJob<'_> {
    fn default() -> Self {
        Self {
            uv_set: 0,
            width: 1024,
            height: 1024,
            margin: 8,
            base_color: None,
            roughness: None,
            metallic: None,
            ao: None,
            occluders: Vec::new(),
            normal_from: None,
            object_normal: false,
            position: false,
        }
    }
}

/// Maps produced by [`bake`]. Unrequested targets are `None`.
#[derive(Debug, Clone)]
pub struct BakeOutput {
    pub uv_set: u8,
    /// sRGB base color.
    pub base_color: Option<RgbaMap>,
    /// glTF ORM: R = occlusion, G = roughness, B = metallic. Channels that were not baked
    /// are 255, see the `orm_has_*` flags.
    pub orm: Option<RgbaMap>,
    pub orm_has_occlusion: bool,
    pub orm_has_roughness: bool,
    pub orm_has_metallic: bool,
    /// Tangent-space normal map (+Y up) baked from the high-resolution mesh.
    pub normal: Option<RgbaMap>,
    pub object_normal: Option<RgbaMap>,
    /// Position map and the bounds it is normalized to.
    pub position: Option<(RgbaMap, Aabb)>,
    pub raster: RasterStats,
    pub normal_stats: Option<NormalBakeStats>,
    /// Mean ambient occlusion over covered texels (1 = fully open).
    pub ao_mean: Option<f32>,
}

impl BakeOutput {
    /// `(suffix, map)` for every produced map, in a fixed order. Suffixes are the file name
    /// endings the CLI uses: `basecolor`, `orm`, `normal`, `normal_object`, `position`.
    pub fn maps(&self) -> Vec<(&'static str, &RgbaMap)> {
        let mut out = Vec::new();
        if let Some(m) = &self.base_color {
            out.push(("basecolor", m));
        }
        if let Some(m) = &self.orm {
            out.push(("orm", m));
        }
        if let Some(m) = &self.normal {
            out.push(("normal", m));
        }
        if let Some(m) = &self.object_normal {
            out.push(("normal_object", m));
        }
        if let Some((m, _)) = &self.position {
            out.push(("position", m));
        }
        out
    }
}

/// Make sure `mesh` has UVs in `uv_set`, unwrapping when it has none: an LSCM unwrap for
/// set 0, a non-overlapping lightmap unwrap (`forma_core::uv::lightmap_unwrap`, which leaves
/// set 0 alone) for set 1. Returns `true` when an unwrap ran. `margin` and `size` (texels)
/// set the chart spacing.
pub fn ensure_uvs(mesh: &mut PolyMesh, uv_set: u8, margin: u32, size: u32) -> Result<bool, String> {
    if uv_set > 1 {
        return Err(format!("uv set must be 0 or 1, got {uv_set}"));
    }
    if core_bridge::faces_with_uvs(mesh, uv_set) > 0 {
        return Ok(false);
    }
    if uv_set == 1 {
        // Dilation grows each chart by `margin` texels, so keep twice that between charts.
        let pad_px = f64::from(margin.max(1)) * 2.0;
        forma_core::uv::lightmap_unwrap(mesh, size.max(1), pad_px).map_err(|e| format!("lightmap unwrap failed: {e}"))?;
    } else {
        // Leave room between charts for the island margin on both sides.
        let chart_margin = (margin as f32 / size.max(1) as f32).clamp(0.002, 0.05);
        forma_core::uv::unwrap_lscm(mesh, 45.0, chart_margin).map_err(|e| format!("unwrap failed: {e}"))?;
    }
    if core_bridge::faces_with_uvs(mesh, uv_set) == 0 {
        return Err(format!("unwrap produced no UVs in set {uv_set} for this part"));
    }
    Ok(true)
}

/// Rasterize `mesh` over the job's UV set and bake every requested target.
///
/// The mesh must already have UVs in that set (see [`ensure_uvs`]).
pub fn bake(mesh: &PolyMesh, job: &BakeJob<'_>) -> Result<BakeOutput, String> {
    let wants_orm = job.roughness.is_some() || job.metallic.is_some() || job.ao.is_some();
    if job.base_color.is_none() && !wants_orm && job.normal_from.is_none() && !job.object_normal && !job.position {
        return Err("nothing to bake: request at least one target".into());
    }
    let gb = rasterize(mesh, job.uv_set, job.width, job.height)?;
    if gb.stats.covered == 0 {
        return Err(format!(
            "no texel is covered: the part has no usable UVs in set {} ({} of {} faces have UVs)",
            job.uv_set,
            gb.stats.faces_rasterized,
            mesh.faces.len()
        ));
    }

    let base_color = match &job.base_color {
        None => None,
        Some(BaseColor::Procedural(p)) => Some(bake_procedural_color(&gb, p, job.margin)?),
        Some(BaseColor::BoxImage { image, projection }) => {
            Some(bake_box_projection(&gb, image, *projection, job.margin)?)
        }
    };

    let roughness = job.roughness.as_ref().map(|p| bake_procedural_scalar(&gb, p));
    let metallic = job.metallic.as_ref().map(|p| bake_procedural_scalar(&gb, p));
    let ao = match &job.ao {
        None => None,
        Some(settings) => {
            let mut meshes: Vec<&PolyMesh> = Vec::with_capacity(1 + job.occluders.len());
            meshes.push(mesh);
            meshes.extend(job.occluders.iter().copied());
            Some(bake_ao(&gb, &TriBvh::build(&meshes), settings)?)
        }
    };
    let ao_mean = ao.as_ref().map(|layer| {
        let (sum, count) = layer
            .iter()
            .zip(&gb.texels)
            .filter(|(_, t)| t.covered)
            .fold((0.0f64, 0usize), |(s, c), (v, _)| (s + f64::from(*v), c + 1));
        if count > 0 { (sum / count as f64) as f32 } else { 1.0 }
    });
    let orm = if wants_orm {
        Some(pack_orm(&gb, ao.as_deref(), roughness.as_deref(), metallic.as_deref(), job.margin)?)
    } else {
        None
    };

    let (normal, normal_stats) = match &job.normal_from {
        None => (None, None),
        Some((high, settings)) => {
            let bvh = TriBvh::build(&[*high]);
            if bvh.is_empty() {
                return Err("the high-resolution mesh has no usable triangles".into());
            }
            let (map, stats) = bake_normal_from_high(&gb, &bvh, settings, job.margin)?;
            (Some(map), Some(stats))
        }
    };

    let object_normal = if job.object_normal { Some(bake_object_normals(&gb, job.margin)?) } else { None };
    let position = if job.position { Some(bake_positions(&gb, job.margin)?) } else { None };

    Ok(BakeOutput {
        uv_set: job.uv_set,
        base_color,
        orm,
        orm_has_occlusion: ao.is_some(),
        orm_has_roughness: roughness.is_some(),
        orm_has_metallic: metallic.is_some(),
        normal,
        object_normal,
        position,
        raster: gb.stats,
        normal_stats,
        ao_mean,
    })
}

/// Attach the baked base color, ORM and tangent-space normal maps to the part's material
/// slots, with `tex_coord` set to the baked UV set. `name` becomes the image name stem.
/// Material factors of baked channels are set to 1 (see [`core_bridge::assign_textures`]).
pub fn assign_to_material(mesh: &mut PolyMesh, name: &str, output: &BakeOutput) -> Result<(), String> {
    let encode = |map: &Option<RgbaMap>| map.as_ref().map(RgbaMap::to_png).transpose();
    let base = encode(&output.base_color)?;
    let orm = encode(&output.orm)?;
    let normal = encode(&output.normal)?;
    core_bridge::assign_textures(
        mesh,
        &TextureAssignment {
            name,
            uv_set: output.uv_set,
            base_color_png: base.as_deref(),
            orm_png: orm.as_deref(),
            orm_has_roughness: output.orm_has_roughness,
            orm_has_metallic: output.orm_has_metallic,
            orm_has_occlusion: output.orm_has_occlusion,
            normal_png: normal.as_deref(),
        },
    )
}
