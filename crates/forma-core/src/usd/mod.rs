//! OpenUSD export and import: `.usda` (text), `.usdc` / `.usd` (binary crate) and `.usdz` (package).
//!
//! One data model ([`sdf::Layer`]). Export: built from Forma parts by [`write_map`], serialized by
//! [`usda_write`] or [`usdc_write`], packaged by [`zip`]. Import ([`read_usd_bytes`]): parsed by
//! [`usda_read`] or [`usdc_read`] and mapped to Forma parts by [`read_map`]. See `docs/usd-design.md`.
//!
//! Layout rule: a single part passed without a placement (`[(name, mesh, None)]`) becomes
//! `/<name>`; anything else is a scene rooted at `/<root_name>`.

pub mod intcomp;
pub mod lz4;
pub mod read_map;
pub mod sdf;
pub mod usda_read;
pub mod usda_write;
pub mod usdc_read;
pub mod usdc_write;
pub mod write_map;
pub mod zip;

use crate::instancing::Trs;
use crate::mesh::PolyMesh;
use crate::units::Unit;
use std::path::Path;

pub use read_map::{merge_parts, ReadOptions, UsdImportPart, UsdImportReport};
pub use sdf::{Layer, ListOp, SdfPath, Spec, SpecType, Specifier, Value, Variability};
pub use usdc_read::read_usdc;
pub use usdc_write::write_usdc;
pub use zip::{UsdzArchive, UsdzEntry};

/// USD file flavour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsdFormat {
    Usda,
    Usdc,
    Usdz,
}

impl UsdFormat {
    /// Format for a file extension (`usda`, `usdc`, `usd` (= crate), `usdz`), case-insensitive.
    pub fn from_ext(ext: &str) -> Option<Self> {
        match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "usda" => Some(Self::Usda),
            "usdc" | "usd" => Some(Self::Usdc),
            "usdz" => Some(Self::Usdz),
            _ => None,
        }
    }
}

/// Export options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UsdExportOptions {
    pub format: UsdFormat,
    /// `'y'` (default; positions converted like GLB) or `'z'` (Forma's native axes).
    pub up_axis: char,
    /// Model unit, declared as `metersPerUnit` (coordinates are not scaled).
    pub unit: Unit,
}

impl Default for UsdExportOptions {
    fn default() -> Self {
        Self { format: UsdFormat::Usda, up_axis: 'y', unit: Unit::Meter }
    }
}

/// Parse an up-axis name (`y` / `z`, case-insensitive).
pub fn parse_up_axis(s: &str) -> Result<char, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "y" => Ok('y'),
        "z" => Ok('z'),
        other => Err(format!("unknown up axis '{other}' (valid: y, z)")),
    }
}

fn up_z(opts: &UsdExportOptions) -> Result<bool, String> {
    match opts.up_axis {
        'y' | 'Y' => Ok(false),
        'z' | 'Z' => Ok(true),
        c => Err(format!("unknown up axis '{c}' (valid: y, z)")),
    }
}

/// One exported part: name, mesh, and its placement (`None` only for single-part layout).
pub type UsdPart<'a> = (&'a str, &'a PolyMesh, Option<Trs>);

/// File-name-safe stem.
fn stem_name(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '_' || c == '-' || c == '.' { c } else { '_' })
        .collect();
    let out = out.trim_matches('.').to_string();
    if out.is_empty() { "scene".into() } else { out }
}

/// Build the layer for `parts` (see the module docs for the layout rule).
pub fn build_layer(
    parts: &[(&str, &PolyMesh, Option<Trs>)],
    root_name: &str,
    opts: &UsdExportOptions,
    texture_dir: &str,
) -> Result<write_map::Mapped, String> {
    let map_opts = write_map::MapOptions { up_z: up_z(opts)?, unit: opts.unit, texture_dir: texture_dir.to_string() };
    write_map::build_layer(parts, root_name, &map_opts)
}

/// Export to in-memory bytes. `.usda` / `.usdc` reference textures at
/// `<root_name>_textures/...` (not written: a warning lists them); `.usdz` embeds them at
/// `textures/...` with the layer as `<root_name>.usdc`. Returns `(bytes, warnings)`.
pub fn export_usd_bytes(
    parts: &[(&str, &PolyMesh, Option<Trs>)],
    root_name: &str,
    opts: &UsdExportOptions,
) -> Result<(Vec<u8>, Vec<String>), String> {
    let stem = stem_name(root_name);
    match opts.format {
        UsdFormat::Usda | UsdFormat::Usdc => {
            let mapped = build_layer(parts, root_name, opts, &format!("{stem}_textures"))?;
            let (bytes, ext) = layer_bytes(&mapped.layer, opts.format)?;
            let mut warnings = mapped.warnings;
            if !mapped.textures.is_empty() {
                let list: Vec<&str> = mapped.textures.iter().map(|(p, _)| p.as_str()).collect();
                warnings.push(format!("textures not written (byte-only .{ext} export): {}", list.join(", ")));
            }
            Ok((bytes, warnings))
        }
        UsdFormat::Usdz => {
            let mapped = build_layer(parts, root_name, opts, "textures")?;
            let layer = usdc_write::write_usdc(&mapped.layer)?;
            let mut entries: Vec<(String, &[u8])> = vec![(format!("{stem}.usdc"), layer.as_slice())];
            for (p, bytes) in &mapped.textures {
                entries.push((p.clone(), bytes.bytes.as_slice()));
            }
            Ok((zip::write_usdz(&entries)?, mapped.warnings))
        }
    }
}

/// Serialize a layer as text (`Usda`) or crate (`Usdc`); returns the bytes and extension.
fn layer_bytes(layer: &Layer, format: UsdFormat) -> Result<(Vec<u8>, &'static str), String> {
    match format {
        UsdFormat::Usdc => Ok((usdc_write::write_usdc(layer)?, "usdc")),
        _ => Ok((usda_write::write_usda(layer)?.into_bytes(), "usda")),
    }
}

/// Export to `path` (format from `opts.format`). The scene root is named after the file
/// stem. `.usda` / `.usdc` write referenced images to `<stem>_textures/` beside the file.
pub fn export_usd_file(
    parts: &[(&str, &PolyMesh, Option<Trs>)],
    path: &Path,
    opts: &UsdExportOptions,
) -> Result<Vec<String>, String> {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("scene").to_string();
    match opts.format {
        UsdFormat::Usdz => {
            let (bytes, warnings) = export_usd_bytes(parts, &stem, opts)?;
            std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
            Ok(warnings)
        }
        UsdFormat::Usda | UsdFormat::Usdc => {
            let dir_name = format!("{}_textures", stem_name(&stem));
            let mapped = build_layer(parts, &stem, opts, &dir_name)?;
            let (text, _) = layer_bytes(&mapped.layer, opts.format)?;
            std::fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
            if !mapped.textures.is_empty() {
                let base = path.parent().unwrap_or_else(|| Path::new(""));
                std::fs::create_dir_all(base.join(&dir_name))
                    .map_err(|e| format!("create {}: {e}", base.join(&dir_name).display()))?;
                for (rel, bytes) in &mapped.textures {
                    let p = base.join(rel);
                    std::fs::write(&p, bytes.bytes.as_slice()).map_err(|e| format!("write {}: {e}", p.display()))?;
                }
            }
            Ok(mapped.warnings)
        }
    }
}

/// Detect a USD file by content: `PXR-USDC` (crate), `#usda` (text), or a zip (`PK\x03\x04`).
pub fn sniff(bytes: &[u8]) -> Option<UsdFormat> {
    if bytes.starts_with(b"PXR-USDC") {
        Some(UsdFormat::Usdc)
    } else if bytes.starts_with(b"#usda") {
        Some(UsdFormat::Usda)
    } else if bytes.starts_with(b"PK\x03\x04") {
        Some(UsdFormat::Usdz)
    } else {
        None
    }
}

/// True for an extension handled by this module.
pub fn is_usd_ext(ext: &str) -> bool {
    UsdFormat::from_ext(ext).is_some()
}

/// Single-mesh export by extension (used by `export_mesh_bytes_with_unit` and `Scene`).
pub fn export_mesh_usd_bytes(mesh: &PolyMesh, name: &str, ext: &str, unit: Unit, up_axis: char) -> Result<Vec<u8>, String> {
    let format = UsdFormat::from_ext(ext).ok_or_else(|| format!("not a USD extension: '{ext}'"))?;
    let opts = UsdExportOptions { format, up_axis, unit };
    export_usd_bytes(&[(name, mesh, None)], name, &opts).map(|(b, _)| b)
}

/// Single-mesh export to a path (format from the extension).
pub fn export_mesh_usd_file(mesh: &PolyMesh, name: &str, path: &Path, unit: Unit, up_axis: char) -> Result<Vec<String>, String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or_default();
    let format = UsdFormat::from_ext(ext).ok_or_else(|| format!("not a USD extension: '{ext}'"))?;
    let opts = UsdExportOptions { format, up_axis, unit };
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or(name).to_string();
    match format {
        UsdFormat::Usdz => {
            let (bytes, warnings) = export_usd_bytes(&[(name, mesh, None)], &stem, &opts)?;
            std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
            Ok(warnings)
        }
        UsdFormat::Usda | UsdFormat::Usdc => export_usd_file(&[(name, mesh, None)], path, &opts),
    }
}

// ------------------------------------------------------------------------------- import

/// Largest USD input accepted by [`read_usd_bytes`].
pub const MAX_USD_IMPORT_BYTES: usize = 256 * 1024 * 1024;

/// Split a relative asset path into clean segments below `dir` (both `/`-separated).
/// Rejects absolute paths, URLs / drive letters, package-relative `a.usdz[b]` paths and
/// anything that climbs above the root.
fn asset_segments(dir: &[String], asset: &str) -> Result<Vec<String>, String> {
    if asset.contains('[') {
        return Err("package-relative asset paths are not supported".into());
    }
    if asset.starts_with(['/', '\\']) || asset.contains(':') {
        return Err("absolute or URL asset paths are not allowed".into());
    }
    let mut out: Vec<String> = dir.to_vec();
    for seg in asset.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                if out.pop().is_none() {
                    return Err("asset path escapes the package root".into());
                }
            }
            s => out.push(s.to_string()),
        }
    }
    if out.is_empty() {
        return Err("empty asset path".into());
    }
    Ok(out)
}

/// Read an external asset next to a `.usda` file: plain relative paths below `base_dir` only
/// (same guard as GLB external images: no `..`, no absolute paths, symlinks must stay inside).
fn read_dir_asset(base_dir: Option<&Path>, asset: &str) -> Result<Vec<u8>, String> {
    let rel = Path::new(asset);
    let safe = !asset.contains(':')
        && !asset.contains('[')
        && !asset.is_empty()
        && rel.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir));
    if !safe {
        return Err("only plain relative paths below the file's directory are allowed".into());
    }
    let base = base_dir.ok_or("no base directory to resolve external files (use .usdz to embed textures)")?;
    // `Path::new("model.usda").parent()` is the empty path: that is the working directory.
    let base = if base.as_os_str().is_empty() { std::path::Path::new(".") } else { base };
    let base = std::fs::canonicalize(base).map_err(|e| format!("base directory: {e}"))?;
    let full = std::fs::canonicalize(base.join(rel)).map_err(|e| format!("not found ({e})"))?;
    if !full.starts_with(&base) {
        return Err("path escapes the file's directory".into());
    }
    let meta = std::fs::metadata(&full).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > crate::image::MAX_IMAGE_BYTES as u64 {
        return Err("not a file or too large".into());
    }
    std::fs::read(&full).map_err(|e| e.to_string())
}

fn layer_from(bytes: &[u8], what: &str) -> Result<(Layer, Vec<String>), String> {
    match sniff(bytes) {
        Some(UsdFormat::Usda) => {
            let text = std::str::from_utf8(bytes).map_err(|e| format!("{what}: USDA is not valid UTF-8: {e}"))?;
            usda_read::read_usda_with_notes(text)
        }
        Some(UsdFormat::Usdc) => read_usdc(bytes).map(|l| (l, Vec::new())),
        Some(UsdFormat::Usdz) => Err(format!("{what}: nested USDZ packages are not supported")),
        None => Err(format!("{what}: not a USD layer (expected '#usda' or 'PXR-USDC')")),
    }
}

fn finish(
    layer: &Layer,
    notes: Vec<String>,
    opts: &ReadOptions,
    reader: &mut read_map::AssetReader<'_>,
) -> Result<(Vec<UsdImportPart>, UsdImportReport), String> {
    let (parts, mut report) = read_map::read_layer(layer, opts, reader)?;
    let mut all = notes;
    all.append(&mut report.skipped);
    report.skipped = all;
    if parts.is_empty() {
        let why = if report.skipped.is_empty() { String::new() } else { format!(" ({})", report.skipped.join("; ")) };
        return Err(format!("USD file contains no importable Mesh prims{why}"));
    }
    Ok((parts, report))
}

/// Import a `.usda`, `.usdc` or `.usdz` file from bytes (format by
/// content). Coordinates come out in metres, Forma Z-up. External textures of a `.usda`
/// resolve below `base_dir`; `.usdz` textures resolve inside the package. Errors when the file
/// holds no importable Mesh.
pub fn read_usd_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<(Vec<UsdImportPart>, UsdImportReport), String> {
    read_usd_bytes_with(bytes, base_dir, &ReadOptions::default())
}

/// [`read_usd_bytes`] with explicit options (target unit, up-axis override).
pub fn read_usd_bytes_with(
    bytes: &[u8],
    base_dir: Option<&Path>,
    opts: &ReadOptions,
) -> Result<(Vec<UsdImportPart>, UsdImportReport), String> {
    if bytes.len() > MAX_USD_IMPORT_BYTES {
        return Err(format!("USD file exceeds {MAX_USD_IMPORT_BYTES} bytes"));
    }
    match sniff(bytes) {
        Some(UsdFormat::Usdz) => {
            let arc = UsdzArchive::open(bytes)?;
            let first = arc.first().ok_or("usdz: empty package")?.clone();
            let lower = first.name.to_ascii_lowercase();
            if !(lower.ends_with(".usda") || lower.ends_with(".usdc") || lower.ends_with(".usd")) {
                return Err(format!("usdz: first entry '{}' is not a USD layer", first.name));
            }
            let (layer, notes) = layer_from(arc.data(&first), &first.name)?;
            let dir: Vec<String> = match first.name.rsplit_once('/') {
                Some((d, _)) => d.split('/').filter(|s| !s.is_empty()).map(str::to_string).collect(),
                None => Vec::new(),
            };
            let mut reader = |asset: &str| -> Result<Vec<u8>, String> {
                let segs = asset_segments(&dir, asset)?;
                let name = segs.join("/");
                arc.get(&name).map(<[u8]>::to_vec).ok_or_else(|| format!("'{name}' is not in the package"))
            };
            finish(&layer, notes, opts, &mut reader)
        }
        Some(_) => {
            let (layer, notes) = layer_from(bytes, "input")?;
            let mut reader = |asset: &str| read_dir_asset(base_dir, asset);
            finish(&layer, notes, opts, &mut reader)
        }
        None => Err("not a USD file (expected '#usda', 'PXR-USDC' or a USDZ zip)".into()),
    }
}

/// Import a USD file as one merged mesh (in metres), as `load()` does for multi-node GLB.
pub fn import_usd_mesh(bytes: &[u8], base_dir: Option<&Path>, yup: Option<bool>) -> Result<(PolyMesh, UsdImportReport), String> {
    let opts = ReadOptions { yup_override: yup, ..ReadOptions::default() };
    let (parts, report) = read_usd_bytes_with(bytes, base_dir, &opts)?;
    let mesh = merge_parts(parts).ok_or("USD file contains no importable Mesh prims")?;
    Ok((mesh, report))
}
