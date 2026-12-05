//! Encoded image metadata: format/size probing and content hashing.
//!
//! No pixel decoding happens here (see the decoder module); `probe` only reads the PNG
//! `IHDR` chunk or the JPEG `SOFn` frame header.

use crate::mesh::{ImageMime, ImageRef};
use std::sync::Arc;

/// Largest image accepted for texture slots (encoded bytes).
pub const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;

/// Format and pixel size of an encoded image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInfo {
    pub mime: ImageMime,
    pub width: u32,
    pub height: u32,
}

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// FNV-1a 64-bit hash of `bytes` (used for image identity and dedup).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Identify a PNG or JPEG and read its pixel size without decoding.
pub fn probe(bytes: &[u8]) -> Result<ImageInfo, String> {
    if bytes.starts_with(&PNG_MAGIC) {
        return probe_png(bytes);
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return probe_jpeg(bytes);
    }
    Err("unsupported image format (expected PNG or JPEG)".into())
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn probe_png(bytes: &[u8]) -> Result<ImageInfo, String> {
    // 8 magic + 4 length + "IHDR" + 13 data
    let ihdr = bytes.get(8..33).ok_or("PNG too short for IHDR")?;
    if be_u32(&ihdr[0..4]) != 13 || &ihdr[4..8] != b"IHDR" {
        return Err("PNG missing IHDR chunk".into());
    }
    let width = be_u32(&ihdr[8..12]);
    let height = be_u32(&ihdr[12..16]);
    if width == 0 || height == 0 {
        return Err("PNG has zero width or height".into());
    }
    Ok(ImageInfo { mime: ImageMime::Png, width, height })
}

fn probe_jpeg(bytes: &[u8]) -> Result<ImageInfo, String> {
    let mut i = 2usize;
    loop {
        // Skip fill bytes before a marker.
        while bytes.get(i) == Some(&0xFF) && bytes.get(i + 1) == Some(&0xFF) {
            i += 1;
        }
        let (Some(&ff), Some(&marker)) = (bytes.get(i), bytes.get(i + 1)) else {
            return Err("JPEG ended before a frame header".into());
        };
        if ff != 0xFF {
            return Err("JPEG marker expected".into());
        }
        i += 2;
        match marker {
            // Standalone markers without a length.
            0x01 | 0xD0..=0xD7 => continue,
            0xD9 | 0xDA => return Err("JPEG has no frame header before scan data".into()),
            _ => {}
        }
        let len_b = bytes.get(i..i + 2).ok_or("JPEG segment length truncated")?;
        let len = usize::from(u16::from_be_bytes([len_b[0], len_b[1]]));
        if len < 2 {
            return Err("JPEG segment length invalid".into());
        }
        let is_sof = (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC);
        if is_sof {
            // len(2) precision(1) height(2) width(2)
            let seg = bytes.get(i..i + 7).ok_or("JPEG frame header truncated")?;
            let height = u32::from(u16::from_be_bytes([seg[3], seg[4]]));
            let width = u32::from(u16::from_be_bytes([seg[5], seg[6]]));
            if width == 0 || height == 0 {
                return Err("JPEG has zero width or height".into());
            }
            return Ok(ImageInfo { mime: ImageMime::Jpeg, width, height });
        }
        i += len;
    }
}

/// Turn a file name or path into a safe image stem (`[A-Za-z0-9_-]`, no extension).
pub(crate) fn sanitize_stem(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = match base.rfind('.') {
        Some(dot) if dot > 0 => &base[..dot],
        _ => base,
    };
    let out: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if out.is_empty() { "image".into() } else { out }
}

impl ImageRef {
    /// Wrap encoded PNG/JPEG bytes. `name` may be a file name or path; its stem is kept.
    pub fn from_bytes(name: &str, bytes: Vec<u8>) -> Result<ImageRef, String> {
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(format!("image '{name}' exceeds max size ({MAX_IMAGE_BYTES} bytes)"));
        }
        let info = probe(&bytes).map_err(|e| format!("image '{name}': {e}"))?;
        Ok(ImageRef {
            name: sanitize_stem(name),
            mime: info.mime,
            width: info.width,
            height: info.height,
            hash: fnv1a64(&bytes),
            bytes: Arc::new(bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_header(w: u32, h: u32) -> Vec<u8> {
        let mut v = PNG_MAGIC.to_vec();
        v.extend_from_slice(&13u32.to_be_bytes());
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&[8, 6, 0, 0, 0]);
        v.extend_from_slice(&[0, 0, 0, 0]);
        v
    }

    #[test]
    fn probe_png_size() {
        let info = probe(&png_header(7, 3)).expect("png");
        assert_eq!(info, ImageInfo { mime: ImageMime::Png, width: 7, height: 3 });
        assert!(probe(&png_header(0, 3)).is_err());
        assert!(probe(&PNG_MAGIC).is_err());
    }

    #[test]
    fn probe_jpeg_skips_segments_and_dht() {
        let mut j = vec![0xFF, 0xD8];
        // APP0 with 4 payload bytes
        j.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x06, 1, 2, 3, 4]);
        // DHT (C4) must not be taken as SOF
        j.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x04, 0, 0]);
        // SOF2 progressive: len 11, precision 8, h=0x0102, w=0x0304
        j.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 8, 0x01, 0x02, 0x03, 0x04, 1, 1, 0x11, 0]);
        let info = probe(&j).expect("jpeg");
        assert_eq!(info, ImageInfo { mime: ImageMime::Jpeg, width: 0x0304, height: 0x0102 });
        assert!(probe(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());
        assert!(probe(b"GIF89a").is_err());
    }

    #[test]
    fn fnv_known_values() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn from_bytes_sets_identity() {
        let bytes = png_header(2, 2);
        let a = ImageRef::from_bytes("dir/My Wood.png", bytes.clone()).expect("img");
        assert_eq!(a.name, "My_Wood");
        assert_eq!(a.hash, fnv1a64(&bytes));
        assert_eq!((a.width, a.height), (2, 2));
        let json = serde_json::to_string(&a).expect("json");
        assert!(!json.contains("bytes"), "{json}");
        assert!(format!("{a:?}").len() < 200);
    }
}
