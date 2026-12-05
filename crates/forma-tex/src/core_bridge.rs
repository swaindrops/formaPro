//! The single seam between the baker and `forma-core`'s texture APIs.
//!
//! Live: image decoding, sampling and PNG encoding (`forma_core::decode`).
//!
//! Pending (texture-mapping Phase 1, not on this branch yet): `ImageRef`, `TextureRef`,
//! the `Material` texture slots and `Face::uvs1`. Everything else in the crate reaches those
//! through the functions here, so switching to the real APIs is a change to this file only:
//!
//! | Function here | Becomes |
//! |---|---|
//! | [`face_uvs`] for set 1 | `Face::uvs1` |
//! | [`assign_textures`] | `ImageRef::from_bytes` + `Material::*_tex` slots |
//!
//! [`TEXTURE_SLOTS_AVAILABLE`] and [`UV_SET_1_AVAILABLE`] tell callers which parts work.

use forma_core::decode::{self, WrapMode};
use forma_core::{Face, PolyMesh};

/// True once `forma-core` materials carry texture slots and [`assign_textures`] is live.
pub const TEXTURE_SLOTS_AVAILABLE: bool = false;
/// True once the second UV set (`Face::uvs1`) exists.
pub const UV_SET_1_AVAILABLE: bool = false;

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
        // Pending: set 1 reads `face.uvs1` once Phase 1 adds it.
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

/// Attach baked images to every material of `mesh`.
///
/// Pending: needs `ImageRef::from_bytes`, `TextureRef` and the `Material` texture slots from
/// Phase 1. Until then this fails and leaves `mesh` untouched.
pub fn assign_textures(_mesh: &mut PolyMesh, _textures: &TextureAssignment<'_>) -> Result<(), String> {
    Err("material texture slots are not available yet: they need forma-core's Phase 1 \
         texture API, which this build does not include"
        .into())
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
    fn pending_apis_fail_cleanly() {
        let mut mesh = forma_core::primitives::make_box(1.0, 1.0, 1.0, 0);
        assert!(assign_textures(&mut mesh, &TextureAssignment::default()).is_err());
        assert_eq!(faces_with_uvs(&mesh, 0), 0);
        assert_eq!(faces_with_uvs(&mesh, 1), 0);
    }
}
