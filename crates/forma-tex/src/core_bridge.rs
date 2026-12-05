//! The single seam between the baker and `forma-core`'s texture APIs: image decoding,
//! sampling and PNG encoding (`forma_core::decode`), the two UV sets on `Face`, and the
//! `Material` texture slots (`ImageRef`, `TextureRef`).
//!
//! Everything else in the crate reaches those through the functions here.

use forma_core::decode::{self, WrapMode};
use forma_core::{Face, ImageRef, Material, PolyMesh, TextureRef, Wrap};

/// Materials carry texture slots and [`assign_textures`] is live.
pub const TEXTURE_SLOTS_AVAILABLE: bool = true;
/// The second UV set (`Face::uvs1`) can be baked into.
pub const UV_SET_1_AVAILABLE: bool = true;

/// Decoded 8-bit RGBA image, row-major from the top-left (glTF UV convention).
pub use forma_core::decode::RgbaImage as Image;

/// Wrap raw RGBA8 pixels. Fails when the buffer length does not match the dimensions.
pub fn image_from_rgba(width: u32, height: u32, data: Vec<u8>) -> Result<Image, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    if width == 0 || height == 0 {
        return Err("image has zero size".into());
    }
    if data.len() != expected {
        return Err(format!(
            "image buffer is {} bytes, expected {expected} for {width}x{height} RGBA",
            data.len()
        ));
    }
    Ok(Image { width, height, data })
}

/// Bilinear sample with repeat wrapping; `u` runs right and `v` down from the top-left.
/// Returns raw stored channels in `0..=1`.
///
/// The coordinates are reduced to one tile in `f64` first, so points far from the origin
/// keep full precision before the `f32` sampler sees them.
pub fn sample_repeat(image: &Image, u: f64, v: f64) -> [f64; 4] {
    if !u.is_finite() || !v.is_finite() {
        return [0.0; 4];
    }
    let s = image.sample_bilinear(
        (u - u.floor()) as f32,
        (v - v.floor()) as f32,
        WrapMode::Repeat,
        WrapMode::Repeat,
    );
    s.map(f64::from)
}

/// Decode a PNG or baseline JPEG file.
pub fn decode_image(bytes: &[u8]) -> Result<Image, String> {
    decode::decode(bytes)
}

/// Encode 8-bit RGBA pixels as a PNG file.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "png: size overflow".to_string())?;
    if width == 0 || height == 0 {
        return Err("png: image has zero size".into());
    }
    if rgba.len() != expected {
        return Err(format!(
            "png: buffer is {} bytes, expected {expected} for {width}x{height} RGBA",
            rgba.len()
        ));
    }
    Ok(decode::encode_png_rgba(width, height, rgba))
}

/// UVs of `face` in UV set `set`, when the face has one UV per corner in that set.
pub fn face_uvs(face: &Face, set: u8) -> Option<&[[f32; 2]]> {
    match set {
        0 if !face.uvs.is_empty() && face.uvs.len() == face.verts.len() => Some(&face.uvs),
        1 if !face.uvs1.is_empty() && face.uvs1.len() == face.verts.len() => Some(&face.uvs1),
        _ => None,
    }
}

/// Number of faces that carry UVs in `set`.
pub fn faces_with_uvs(mesh: &PolyMesh, set: u8) -> usize {
    mesh.faces.iter().filter(|f| face_uvs(f, set).is_some()).count()
}

/// Encoded PNGs to attach to a part's material. `None` leaves a slot unchanged.
#[derive(Debug, Clone, Default)]
pub struct TextureAssignment<'a> {
    /// Stem used for image names, normally the part name.
    pub name: &'a str,
    pub uv_set: u8,
    pub base_color_png: Option<&'a [u8]>,
    /// ORM image: R = occlusion, G = roughness, B = metallic.
    pub orm_png: Option<&'a [u8]>,
    /// The ORM image's G/B channels hold baked roughness/metallic.
    pub orm_has_roughness: bool,
    pub orm_has_metallic: bool,
    /// The ORM image's R channel holds baked ambient occlusion.
    pub orm_has_occlusion: bool,
    pub normal_png: Option<&'a [u8]>,
}

/// Attach baked images to every material of `mesh` (a default material is added when the
/// mesh has none), with `tex_coord` set to the baked UV set and clamped wrapping.
///
/// glTF multiplies each texture by its material factor, so a factor whose channel was baked
/// is set to 1: white base color (alpha kept), roughness 1, metallic 1, normal scale 1,
/// occlusion strength 1. Factors of channels that were not baked are left alone; the ORM
/// image holds 1.0 there. One ORM image feeds both the metallic-roughness and occlusion slots.
pub fn assign_textures(mesh: &mut PolyMesh, textures: &TextureAssignment<'_>) -> Result<(), String> {
    if textures.uv_set > 1 {
        return Err(format!("uv set must be 0 or 1, got {}", textures.uv_set));
    }
    let slot = |suffix: &str, png: Option<&[u8]>| -> Result<Option<TextureRef>, String> {
        let Some(bytes) = png else {
            return Ok(None);
        };
        let image = ImageRef::from_bytes(&format!("{}_{suffix}", textures.name), bytes.to_vec())?;
        let mut tex = TextureRef::new(image);
        tex.tex_coord = textures.uv_set;
        tex.wrap_s = Wrap::Clamp;
        tex.wrap_t = Wrap::Clamp;
        Ok(Some(tex))
    };
    let base = slot("basecolor", textures.base_color_png)?;
    let orm = slot("orm", textures.orm_png)?;
    let normal = slot("normal", textures.normal_png)?;
    if textures.orm_png.is_some()
        && !(textures.orm_has_occlusion || textures.orm_has_roughness || textures.orm_has_metallic)
    {
        return Err("ORM image given without any baked channel".into());
    }

    if mesh.materials.is_empty() {
        mesh.materials.push(Material::default());
    }
    for mat in &mut mesh.materials {
        if let Some(tex) = &base {
            mat.base_color_tex = Some(tex.clone());
            mat.color = [1.0, 1.0, 1.0, mat.color[3]];
        }
        if let Some(tex) = &orm {
            if textures.orm_has_roughness || textures.orm_has_metallic {
                mat.metallic_roughness_tex = Some(tex.clone());
                if textures.orm_has_roughness {
                    mat.roughness = 1.0;
                }
                if textures.orm_has_metallic {
                    mat.metallic = 1.0;
                }
            }
            if textures.orm_has_occlusion {
                mat.occlusion_tex = Some(tex.clone());
                mat.occlusion_strength = 1.0;
            }
        }
        if let Some(tex) = &normal {
            mat.normal_tex = Some(tex.clone());
            mat.normal_scale = 1.0;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trips_through_the_core_decoder() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let flat = vec![200u8; 64 * 48 * 4];
        let noisy: Vec<u8> = (0..33 * 17 * 4).map(|_| next()).collect();
        for (w, h, px) in [(64u32, 48u32, flat), (33, 17, noisy), (1, 1, vec![1, 2, 3, 4])] {
            let png = encode_png(w, h, &px).expect("encode");
            let back = decode_image(&png).expect("decode");
            assert_eq!((back.width, back.height), (w, h));
            assert_eq!(back.data, px);
        }
        assert!(encode_png(0, 4, &[]).is_err());
        assert!(encode_png(2, 2, &[0; 15]).is_err());
        assert!(decode_image(b"not an image").is_err());
    }

    #[test]
    fn sampling_uses_texel_centers_and_repeats() {
        // 2x1 image: black, white.
        let img = image_from_rgba(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).expect("image");
        assert!(sample_repeat(&img, 0.25, 0.5)[0].abs() < 1e-6);
        assert!((sample_repeat(&img, 0.75, 0.5)[0] - 1.0).abs() < 1e-6);
        assert!((sample_repeat(&img, 0.5, 0.5)[0] - 0.5).abs() < 1e-6);
        // Wraps: u = 0 sits halfway between the last and first texel.
        assert!((sample_repeat(&img, 0.0, 0.5)[0] - 0.5).abs() < 1e-6);
        assert!((sample_repeat(&img, -3.25, 7.5)[0] - 1.0).abs() < 1e-6);
        // Far from the origin the tile reduction keeps the fraction exact.
        assert!((sample_repeat(&img, 1.0e9 + 0.75, 0.5)[0] - 1.0).abs() < 1e-6);
        assert_eq!(sample_repeat(&img, f64::NAN, 0.0), [0.0; 4]);
        assert!(image_from_rgba(2, 2, vec![0; 3]).is_err());
        assert!(image_from_rgba(0, 2, Vec::new()).is_err());
    }

    #[test]
    fn assign_sets_slots_factors_and_uv_set() {
        let png = encode_png(2, 2, &[9u8; 16]).expect("png");
        let mut mesh = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
        assert!(mesh.materials.is_empty());
        assert_eq!(faces_with_uvs(&mesh, 0), 0);
        mesh.faces[0].uvs1 = vec![[0.0, 0.0]; mesh.faces[0].verts.len()];
        assert_eq!(faces_with_uvs(&mesh, 1), 1);
        assert!(face_uvs(&mesh.faces[0], 2).is_none());

        let all = TextureAssignment {
            name: "my part",
            uv_set: 1,
            base_color_png: Some(&png),
            orm_png: Some(&png),
            orm_has_roughness: true,
            orm_has_metallic: false,
            orm_has_occlusion: true,
            normal_png: Some(&png),
        };
        assign_textures(&mut mesh, &all).expect("assign");
        let m = &mesh.materials[0];
        let base = m.base_color_tex.as_ref().expect("base");
        assert_eq!((base.image.name.as_str(), base.tex_coord), ("my_part_basecolor", 1));
        assert_eq!(base.image.bytes.as_slice(), png.as_slice());
        assert_eq!(m.color, [1.0, 1.0, 1.0, Material::default().color[3]]);
        assert_eq!(m.metallic_roughness_tex, m.occlusion_tex);
        assert_eq!(m.roughness, 1.0);
        assert_eq!(m.metallic, Material::default().metallic, "unbaked metallic keeps its factor");
        assert!(m.normal_tex.is_some() && m.emissive_tex.is_none());

        // AO only: the occlusion slot is set, metallic-roughness is not.
        let mut ao_only = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
        let job = TextureAssignment { name: "p", orm_png: Some(&png), orm_has_occlusion: true, ..TextureAssignment::default() };
        assign_textures(&mut ao_only, &job).expect("assign");
        let m = &ao_only.materials[0];
        assert!(m.occlusion_tex.is_some() && m.metallic_roughness_tex.is_none() && m.base_color_tex.is_none());
        assert_eq!(m.roughness, Material::default().roughness);

        // Bad input leaves the mesh untouched.
        let mut clean = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
        assert!(assign_textures(&mut clean, &TextureAssignment { base_color_png: Some(b"junk"), ..TextureAssignment::default() }).is_err());
        assert!(assign_textures(&mut clean, &TextureAssignment { uv_set: 2, ..TextureAssignment::default() }).is_err());
        assert!(assign_textures(&mut clean, &TextureAssignment { orm_png: Some(&png), ..TextureAssignment::default() }).is_err());
        assert!(clean.materials.is_empty());
    }
}
