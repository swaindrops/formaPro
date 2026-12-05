# USD Support: Design Spec

Status: implemented on branch `usd-support` (export and import of .usda, .usdc/.usd, .usdz). `.usdz` packages a `.usdc` default layer. Shared contract for every USD
change. Research summary: "FORMA USD research and plan" PDF.

## Goals

Read and write OpenUSD `.usda`, `.usdc`, `.usd` and `.usdz` for the subset Forma can represent: meshes (n-gons),
transforms, normals, UV sets `st`/`st1`, per-face materials as GeomSubsets, and UsdPreviewSurface materials with
image textures, units and up axis. Pure std Rust, no new crates.

Out of scope: composition arcs (references, payloads, sublayers, variants, inherits, specializes), time samples
beyond default values, skeletons, blend shapes, cameras, lights, curves, points, volumes, implicit shape prims,
MaterialX/MDL, native instancing. Readers must skip all of these safely and report what they skipped.

## Normative references (read the relevant parts)

- USD Core Specification v1.1.0, local copy: `/home/claude/usdref/spec/core/1.1.0/core_spec.md`
  - Document data model (specs, fields, list ops): search headings "Document Data Model", "Fields".
  - USDA grammar: "## Text" (line ~9569) to "## Binary".
  - USDC crate format: "## Binary" (line ~11532) to "## Package", incl. LZ4 (TfFastCompression), compressed
    integer arrays, table of contents sections, value representations, type table.
  - USDZ: "## Package" (line ~12911) and "### ZIP file format" (line ~1023).
- AOUSD compliance suite (Apache-2.0), local copy:
  `/home/claude/usdref/openusd-rs/vendor/core-spec-supplemental-release_dec2025/` with
  `file_formats/tests/assets/binary/*.usdc` (43 files incl. `ball.maya.usdc`, `fender_stratocaster.usdc`,
  `toy_biplane_idle.usdc`) and `file_formats/tests/assets/text/{usda,baseline}`. The Python sample parser in
  `file_formats/parsers/` may be READ as a reference but must NOT be executed. Fixture files may be copied into the
  repo (keep total small, add `crates/forma-core/tests/fixtures/usd/NOTICE` crediting AOUSD, Apache-2.0).
- UsdPreviewSurface spec: https://openusd.org/dev/spec_usdpreviewsurface.html (inputs, UsdUVTexture,
  UsdPrimvarReader_float2, UsdTransform2d). UsdUVTexture `st` (0,0) is the image's LOWER-left.

## Architecture: one data model, four codecs, two mappings

All code under `crates/forma-core/src/usd/` (`pub mod usd;` in lib.rs):

| File | Role |
|---|---|
| `sdf.rs` | Layer data model (below) |
| `write_map.rs` | Forma `PolyMesh` / scene parts -> `Layer` |
| `read_map.rs` | `Layer` -> Forma parts (`Vec<(String, PolyMesh, Trs)>`), with a report of skipped content |
| `usda_write.rs`, `usda_read.rs` | text codec |
| `usdc_write.rs`, `usdc_read.rs`, `lz4.rs`, `intcomp.rs` | crate codec |
| `zip.rs` | USDZ package writer and reader (STORED only, 64-byte aligned) |
| `mod.rs` | public API, format sniffing |

### `sdf.rs` data model

```rust
pub struct Layer {
    pub specs: BTreeMap<SdfPath, Spec>,   // includes the pseudo-root at "/"
}
pub struct SdfPath(String);              // absolute prim or property path, e.g. "/Root/Mesh.points"
pub enum SpecType { PseudoRoot, Prim, Attribute, Relationship, Other(u32) }
pub struct Spec { pub spec_type: SpecType, pub fields: Vec<(String, Value)> }  // insertion order preserved

pub enum Value {
    Bool(bool), UChar(u8), Int(i32), UInt(u32), Int64(i64), UInt64(u64),
    Half(u16), Float(f32), Double(f64),
    String(String), Token(String), Asset(String),
    Vec2f([f32;2]), Vec3f([f32;3]), Vec4f([f32;4]), Vec2d([f64;2]), Vec3d([f64;3]), Vec4d([f64;4]),
    Vec2i([i32;2]), Vec3i([i32;3]), Vec4i([i32;4]), Quatf([f32;4]), Quatd([f64;4]),
    Matrix4d([f64;16]),
    BoolArray(Vec<bool>), IntArray(Vec<i32>), FloatArray(Vec<f32>), DoubleArray(Vec<f64>),
    TokenArray(Vec<String>), StringArray(Vec<String>), AssetArray(Vec<String>),
    Vec2fArray(Vec<[f32;2]>), Vec3fArray(Vec<[f32;3]>), Vec4fArray(Vec<[f32;4]>),
    Vec2dArray(Vec<[f64;2]>), Vec3dArray(Vec<[f64;3]>), Matrix4dArray(Vec<[f64;16]>),
    TokenVector(Vec<String>),          // primChildren, propertyChildren
    PathVector(Vec<SdfPath>),
    TokenListOp(ListOp<String>), PathListOp(ListOp<SdfPath>), StringListOp(ListOp<String>),
    Dictionary(Vec<(String, Value)>),
    Specifier(Specifier), Variability(Variability), Permission(u8),
    ValueBlock,
    Unsupported(String),               // reader placeholder: type name, value skipped
}
pub struct ListOp<T> { pub explicit: Option<Vec<T>>, pub added: Vec<T>, pub prepended: Vec<T>,
                       pub appended: Vec<T>, pub deleted: Vec<T>, pub ordered: Vec<T> }
pub enum Specifier { Def, Over, Class }
pub enum Variability { Varying, Uniform }
```

Field names follow the core spec exactly (`specifier`, `typeName`, `primChildren`, `properties`, `apiSchemas`,
`default`, `variability`, `interpolation`, `connectionPaths`, `targetPaths`, `custom`, `defaultPrim`, `upAxis`,
`metersPerUnit`, `documentation`, `customLayerData`, `kind`, `active`, `doubleSided` is an attribute, etc.).
Attribute specs carry `typeName` as a token (`point3f[]`, `texCoord2f[]`, `color3f`, `asset`, `token`...).
Role types (point3f, normal3f, color3f, texCoord2f) map onto the same `Value` variants as their base types; the
role lives in `typeName`.

## Forma -> USD mapping (`write_map.rs`)

- Layer metadata: `defaultPrim = "<root>"`, `upAxis = "Y"` (default) or `"Z"`, `metersPerUnit` from `units()`
  (default 1.0), `documentation = "Generated by Forma <version>"`. No timestamps (determinism).
- Single part export: `/<Part>` Xform (kind "component") containing Mesh `mesh`. Scene export: `/<root>` Xform
  (name from the script/file stem, sanitized) with one Xform per part (scene instance TRS as `xformOp:transform`
  matrix4d + `xformOpOrder`), each containing Mesh `mesh`. Materials under `/<root>/Looks/<Material>`.
- Prim names sanitized to USD identifiers (`[A-Za-z_][A-Za-z0-9_]*`), deterministic de-duplication.
- Up axis Y: convert positions/normals exactly as the GLB exporter does for Y-up. Z: no conversion.
- Mesh attributes: `point3f[] points`, `int[] faceVertexCounts`, `int[] faceVertexIndices`, `float3[] extent`,
  `uniform token subdivisionScheme = "none"`, `uniform token orientation` omitted (rightHanded default), `uniform
  bool doubleSided` when the first material is double sided, `normal3f[] primvars:normals` faceVarying only when
  the part is smooth-shaded (use the same corner normals as GLB export), `texCoord2f[] primvars:st` /
  `primvars:st1` faceVarying with `v' = 1 - v` when the set exists on all faces (otherwise use the same fallback
  projection as GLB for textured materials, or omit).
- Faces keep their polygon arity (no triangulation). Degenerate faces are skipped consistently in all arrays.
- Materials: one `Material` per used Forma material, `outputs:surface.connect` to a `UsdPreviewSurface` Shader:
  `diffuseColor` (sRGB display color -> linear, same conversion as GLB), `metallic`, `roughness`,
  `emissiveColor` (emissive * strength, linear), `opacity` (alpha), `ior`, `useSpecularWorkflow = 0`.
  Textures: `UsdUVTexture` per slot (`inputs:file` asset path, `sourceColorSpace` sRGB for base/emissive, raw for
  data), `inputs:st.connect` to a `UsdPrimvarReader_float2` (`inputs:varname = "st"` or `"st1"`), optional
  `UsdTransform2d` (translation/rotation(degrees)/scale) between reader and texture when a TexTransform exists,
  converted for the V flip. `wrapS/wrapT`: repeat/clamp/mirror. ORM: one texture, occlusion<-r, roughness<-g,
  metallic<-b. Normal map: `scale = (2s, 2s, 2, 1)`, `bias = (-s, -s, -1, 0)` with s = normal_scale (document).
  Base color alpha -> `opacity.connect` to the texture's `outputs:a` when alpha < 1 or the image has alpha.
- Single material: `rel material:binding` on the Mesh with `apiSchemas = ["MaterialBindingAPI"]`.
  Multiple: one `GeomSubset` per material (`uniform token elementType = "face"`, `uniform token familyName =
  "materialBind"`, `int[] indices`), each with its own binding; set `uniform token subsetFamily:materialBind:familyType = "partition"` on the mesh.
- Texture files: `.usda`/`.usdc` written to a path put images in `<stem>_textures/<image>.<ext>` beside it and
  reference them relatively; `.usdz` embeds them at `textures/<image>.<ext>`. Byte-only exports of .usda/.usdc
  still reference the relative paths and return a warning listing the images that were not written.
- Lossy notes (return as warnings, never errors): transmission, emissive_strength folding, uvs on partial faces.

## USD -> Forma mapping (`read_map.rs`)

- Walk prims from the pseudo-root; accumulate local transforms (`xformOpOrder` with xformOp:translate,
  rotateXYZ/XZY/.../rotateX/Y/Z, scale, orient(quat), transform(matrix4d); `!resetXformStack!`); apply upAxis and
  metersPerUnit (convert to the scene's unit or keep model units with `units()` set accordingly; document).
- Each `Mesh` becomes a part named by its prim path (sanitized, deterministic). Read points, counts, indices,
  `orientation = leftHanded` (flip winding), primvars `st`/`st0`/`UVMap`/`st1` with interpolation faceVarying,
  vertex or uniform and optional `:indices` (indexed primvars), v flipped back. Normals ignored (Forma recomputes);
  smoothness heuristic: if normals were authored and are not per-face constant, set the part smooth.
- Materials: resolve `material:binding` on the mesh, its ancestors and GeomSubsets; follow
  `outputs:surface.connect` to a UsdPreviewSurface; read input values or follow `.connect` to UsdUVTexture ->
  image asset (resolve relative to the layer's directory or inside the usdz), wrap, scale/bias (normal), the
  primvar reader varname (st -> tex_coord 0, st1 -> 1), UsdTransform2d. Unknown shaders -> default material + note.
- Everything unsupported is skipped and listed in a report (`UsdImportReport { skipped: Vec<String> }`) surfaced as
  a note in the observation.

## Public API (`usd/mod.rs`)

```rust
pub enum UsdFormat { Usda, Usdc, Usdz }
pub struct UsdExportOptions { pub format: UsdFormat, pub up_axis: char /* 'y'|'z' */, pub unit: Unit }
pub fn export_usd_bytes(parts: &[(&str, &PolyMesh, Option<Trs>)], root_name: &str, opts: &UsdExportOptions)
    -> Result<(Vec<u8>, Vec<String> /*warnings*/), String>;
pub fn export_usd_file(parts: ..., path: &Path, opts: ...) -> Result<Vec<String>, String>;   // writes textures dir
pub fn read_usd_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<(Vec<UsdPart>, UsdImportReport), String>;
pub fn sniff(bytes: &[u8]) -> Option<UsdFormat>;   // "PXR-USDC", "#usda", PK zip
```

Integration: export by extension `.usda/.usdc/.usd(=usdc)/.usdz` in `export_mesh_bytes(_with_unit)`, scene export,
CLI `--out`, MCP `export`/`eval(out=[...])`, WASM; `load("model.usdz")` (and .usd/.usda/.usdc) through the same
guarded path resolution and WASM asset registry as `.glb`; CLI flag `--up y|z` (default y) if a flag mechanism
exists, otherwise a keyword on export where options are passed. Update help text, `AGENTS.md` format list, docs
topics, npm wrappers' extension lists.

## Hard rules

Same as `docs/texturing-design.md`: no new crates, no panics (all readers must survive truncated/corrupted input:
fuzz by truncation and random byte flips), deterministic output (byte-identical across runs), existing tests and
the untextured identity test stay green, base spec text unchanged, report binary size. Reader caps: refuse
allocations larger than the input could justify (e.g. compressed arrays claiming billions of elements).

## Import decisions (part 3, as built)

- API: `usd::read_usd_bytes(bytes, base_dir)` / `read_usd_bytes_with(.., &ReadOptions { meters_per_unit, yup_override })`
  return `(Vec<UsdImportPart { name, prim_path, mesh }>, UsdImportReport { skipped })`; meshes are baked into world
  space (non-TRS matrices survive). The `.usdc` path goes through `read_usdc_stub` until the crate codec lands.
- Units: coordinates are scaled by `metersPerUnit / target`; `read_usd_bytes` targets metres (like glTF import),
  `load()` targets the scene unit directly. Unauthored `metersPerUnit` uses the USD fallback 0.01 and is reported.
- Multi-mesh files: `load()` merges every Mesh into one part (as multi-node GLB `load()` does, materials remapped);
  `load_scene()` / `load_solid()` take one part per Mesh. Part names: the Mesh prim name, or its parent's name when
  the prim is called `mesh` (Forma's own layout), sanitized and de-duplicated.
- Texture paths: `.usda` assets must be plain relative paths below the file's directory (no `..`, no absolute
  paths, symlinks must stay inside, same guard as GLB external images); `.usdz` assets resolve inside the package
  relative to the root layer and may not climb above the package root; package-relative `a.usdz[b]` paths are skipped.
- Reader notes (skipped variant sets, time samples, splines, references, ...) and mapping notes are concatenated in
  the report; the language surfaces each as a `query: usd import: ...` observation line.
