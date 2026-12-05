# Texture Mapping: Design Spec

Status: in progress on branch `texture-mapping`. This is the shared contract every
texture-mapping change is built against. User-facing docs live in `docs/texturing.md`.

## Goals

Add Blender-style texture mapping to Forma within what glTF 2.0 can carry:

1. Image texture slots on materials, with a lossless GLB round trip and OBJ + MTL output.
2. Projection operators (planar, box, tube, sphere, follow-quads) and 2D texture transforms.
3. A textured software preview and a UV-layout view.
4. A second UV set, seams, texel density, shared atlases, tangents.
5. An opt-in `forma-tex` crate that bakes procedurals, blended box projection, AO and
   high-to-low normals into images.

Every mapping feature resolves to one of two routes: **UVs** (exact, cheap, stored as
`TEXCOORD_n` plus optional `KHR_texture_transform`) or a **bake** (pixels over a UV atlas).

## Hard rules (all phases)

- **No new external crates.** Pure std Rust only. `Cargo.lock` must not gain entries.
- **Untextured output is unchanged.** A script with no texture, projection or bake op must
  produce byte-identical `.glb`, `.obj`, `.stl`, `.3mf`, `.step` and `.png` output compared
  with `main`. Add a regression test that proves this for several existing example scripts.
- **No panics in library code.** Return `Result<_, String>` like the rest of the kernel.
  Follow the workspace clippy lints (`unwrap_used`, `allow_attributes_without_reason`, ...).
- **Determinism.** Same input, same output bytes, on every platform. No hash-map iteration
  order leaking into output, no time or thread-count dependence.
- **Token budget.** The base `forma spec` text and the MCP tool schemas must not grow by more
  than a few tokens. New operators are documented under an on-demand `inspect(topic)` /
  `forma spec --topic` entry (`uv` and a new `texture` topic), not in the base prompt.
  Existing token-budget tests must keep passing.
- **Size.** Keep `forma-core` lean. Measure the release CLI binary size before and after
  and report it. The baker lives in the opt-in `forma-tex` crate.
- **Tests.** Every feature gets unit tests and at least one end-to-end test through the
  language (`eval_script`) and an export. Run
  `cargo test --workspace --exclude forma-wasm`, `cargo clippy --workspace --exclude forma-wasm --all-targets`,
  and `cargo check -p forma-wasm`.

## UV convention

Forma stores UVs in **glTF convention**: `u` to the right, `v` down, origin at the
**top-left** of the image. Projections must place images upright: for a projection whose
"up" axis is `+Z` (or `+Y` for top/bottom faces), image top maps to the up side, so
`v = -(up coordinate) / scale`. OBJ export writes `1 - v` (OBJ origin is bottom-left).

## Data model (`forma-core/src/mesh.rs`)

```rust
pub enum ImageMime { Png, Jpeg }

/// Encoded image held by reference. Equality and hashing use `hash` (FNV-1a 64 of bytes),
/// never the bytes themselves.
pub struct ImageRef {
    pub name: String,        // stem used for exported file names and glTF image.name
    pub mime: ImageMime,
    pub width: u32,
    pub height: u32,
    pub hash: u64,
    pub bytes: Arc<Vec<u8>>, // original encoded bytes, embedded verbatim in GLB
}

pub enum Wrap { Repeat, Clamp, Mirror }          // glTF 10497 / 33071 / 33648
pub enum Filter { Linear, Nearest }              // glTF 9729 / 9728

pub struct TexTransform { pub offset: [f32; 2], pub rotation: f32, pub scale: [f32; 2] }

pub struct TextureRef {
    pub image: ImageRef,
    pub tex_coord: u8,                 // 0 or 1
    pub wrap_s: Wrap, pub wrap_t: Wrap,
    pub filter: Filter,
    pub transform: Option<TexTransform>, // -> KHR_texture_transform
}
```

`Material` gains, all `#[serde(default)]` so old snapshots load:

| Field | glTF slot | Notes |
|---|---|---|
| `base_color_tex: Option<TextureRef>` | `pbrMetallicRoughness.baseColorTexture` | sRGB |
| `metallic_roughness_tex: Option<TextureRef>` | `metallicRoughnessTexture` | G = roughness, B = metallic |
| `normal_tex: Option<TextureRef>`, `normal_scale: f32` (1.0) | `normalTexture` | tangent space, +Y up |
| `occlusion_tex: Option<TextureRef>`, `occlusion_strength: f32` (1.0) | `occlusionTexture` | R channel; may share the ORM image |
| `emissive_tex: Option<TextureRef>` | `emissiveTexture` | sRGB |

Image bytes must never appear in JSON observations, diffs or MCP output. Pick a serde
strategy that keeps snapshots working (check every place `Material`/`PolyMesh` is
serialized) and document it in code.

`Face` gains `uvs1: Vec<[f32; 2]>` (`#[serde(default)]`), the second UV set, maintained by
every path that already maintains `uvs` (triangulate, flip, dedup, merge, instancing hash).

`PolyMesh` gains `uv_recipe: Vec<UvOp>` (`#[serde(default)]`): projection operations recorded
by Phase 2 and re-applied at export/render time to faces whose UVs were lost to later
geometry edits (booleans, bevels). See Phase 2.

## Images (`forma-core/src/image.rs`)

- `probe(bytes) -> Result<ImageInfo, String>`: PNG (IHDR) and JPEG (SOF0..SOF15 markers),
  returns mime, width, height. No decoding.
- `decode_png(bytes) -> Result<RgbaImage, String>`: own zlib/inflate; color types
  0, 2, 3, 4, 6; bit depths 1..16 (16 reduced to 8); palette + tRNS; Adam7.
- `decode_jpeg(bytes) -> Result<RgbaImage, String>`: baseline (SOF0/SOF1) Huffman JPEG,
  grayscale and YCbCr, 4:4:4 / 4:2:2 / 4:2:0, restart markers. Progressive (SOF2) may
  return an error; callers fall back to a checker.
- `decode(bytes)` dispatches by magic bytes.
- `RgbaImage { width, height, data: Vec<u8> }` with `sample_nearest/sample_bilinear(u, v, wrap_s, wrap_t)`
  in glTF UV convention, and `srgb_to_linear` / `linear_to_srgb` helpers.
- `encode_png_rgba(w, h, &[u8]) -> Vec<u8>` (reuse the existing encoder in `render.rs`;
  refactor it into `image.rs` if cleaner).

## Phase 1: texture slots and round trip

- GLB export: `images` (bufferView + `mimeType`, deduped by hash), `samplers`, `textures`,
  material texture slots with `texCoord`, `normalTexture.scale`, `occlusionTexture.strength`,
  `KHR_texture_transform` (listed in `extensionsUsed`, not `extensionsRequired`),
  `TEXCOORD_1` when any face in the primitive group has `uvs1`. Scene export too.
- GLB import: keep `TEXCOORD_0/1`, embedded images (bufferView or data URI), external URIs
  resolved relative to the loaded file when a path is known, samplers, texture slots,
  transforms. Load then export must round-trip losslessly.
- OBJ export: `vt` lines (`1 - v`) when UVs exist. When writing to a file path and any
  material is textured, also write `<stem>.mtl` (`Kd`, `map_Kd`, `map_Bump`/`norm`, `map_Ka`
  for AO, `map_Ke`, `Pr`/`Pm`) and the images beside it as `<stem>_<image>.<ext>`.
  Byte exports without a path keep UVs but skip MTL.
- Language: extend `mat(...)` with
  `base=, mr=, orm=, normal=, normal_scale=, ao=, ao_strength=, emissive_map=,`
  `tile=(u,v)|s, offset=(u,v), rotate=deg, wrap="repeat|clamp|mirror", filter="linear|nearest", uv=0|1`.
  `orm=` sets both `metallic_roughness_tex` and `occlusion_tex` to one image. `tile/offset/rotate`
  produce one `TexTransform` shared by that call's textures. Image paths resolve like
  `load()` does (script dir / cwd, through the CLI filesystem guard); WASM uses the same
  in-memory asset registry as `load()`.
- If a textured material lands on faces without UVs, export keeps today's fallback (world box
  projection, 1 UV per model unit).

## Phase 2: projections and transforms (`forma-core/src/uv_project.rs`)

Operators, all accepting `faces=<selector>` and `set=0|1`:

| Op | Blender equivalent | Mapping |
|---|---|---|
| `uv_planar(axis="z", scale=1, fit=false, origin=)` | Flat, Project from View | drop axis |
| `uv_box(scale=1, fit=false, origin=)` | Box, Cube Projection | per face, dominant normal axis |
| `uv_tube(axis="z", scale=1, fit=false, origin=)` | Tube, Cylinder Projection | u = angle / 2pi, v = height |
| `uv_sphere(axis="z", origin=)` | Sphere | u = longitude, v = latitude |
| `uv_quads(faces=)` | Follow Active Quads | quad strips laid out by edge length |
| `uv_transform(tile=, offset=, rotate=, set=)` | Mapping node (baked) | rewrites UVs in place |

- `scale` is model units per UV repeat. `fit=true` normalizes to the part bounding box
  (Blender "Generated"). `origin=(x,y,z)` sets the projection center (Blender "Object" with an empty).
- Tube/sphere seams: per face, unwrap each corner's `u` to within 0.5 of the face's first
  corner; pole corners take the mean `u` of the face's non-pole corners.
- Each projection op records a `UvOp` in `PolyMesh::uv_recipe`. At export and render time,
  faces with no UVs in a set that has a recipe get the recipe re-applied. Untextured,
  un-projected meshes are unaffected (byte-identical rule).
- Implemented (Phase 2 notes): `fit=true` maps 0..1 over the part bbox divided by `scale` and
  ignores `origin`; default center is the world origin. `uv_transform` is recorded too (scale,
  rotate, translate about the UV origin) so refilled faces get it. `faces=` resolves `all` ->
  `All`, `tag:x`/bare tag -> `Tag`, geometric selectors (`top`, `sides`, `z>1`) -> `Lineage`.
  The pipeline keeps a part's recipe across geometry ops (union also adds the tool's recipe), and
  every `uv_*` op refills lost faces before running. Export/render read `uv_ready_mesh()`.
- Natural UVs (export/render only, never recorded): textured faces still without UVs get a
  projection by face tag: `side|bore|profile|loft|thread` tube about the patch's dominant axis
  (square texels), `surface` sphere, `tube|sweep` follow-quads, anything else box (one repeat across the part's largest
  bounding-box dimension).

## Phase 3: textured preview (`render.rs`)

- Carry per-corner UVs and the material's base color texture into render triangles; the
  camera is orthographic so affine interpolation is exact. Bilinear sampling, wrap modes,
  `TexTransform`, multiply by base color factor. Undecodable images render as a gray checker.
- New views `uv` and `uv1`: draw UV chart edges over the base texture (or a checker) in the
  unit square. Reachable from the CLI/MCP like other views.
- Untextured renders stay byte-identical.

## Phase 4: second UV set, seams, density, tangents

- `unwrap(..., set=0|1, seams=<edge selector>, res=1024, pad=4, texels=)`: seams force
  chart cuts on the selected edges; `res` + `pad` give margins in pixels; `texels` targets
  pixels per model unit.
- `lightmap(res=, pad=)`: non-overlapping unwrap into `set=1` (66 degree charts).
- `atlas(parts=[...], set=1, res=, pad=)`: packs charts from several parts into one shared
  atlas with uniform texel density.
- `forma-core/src/tangent.rs`: MikkTSpace-style per-corner tangents (accumulate per
  (position, normal, uv) group, Gram-Schmidt, handedness sign in `w`). Export `TANGENT` only
  when a primitive's material has `normal_tex` and the group has UVs.

## Phase 5: `crates/forma-tex` (opt-in, not a default member)

Library + `forma-tex` binary, modeled on `forma-print`.

- UV-space rasterizer producing a G-buffer (position, normal, tangent, face) per texel.
- Island margin by dilation.
- Procedurals evaluated in 3D object space: Perlin noise + fBm, Voronoi, checker, brick,
  gradient, wave, plus a color ramp. Seeded and deterministic.
- Bake targets: procedural to base color/roughness/metallic, blended box projection of an
  image (Blender Box Blend), ambient occlusion by ray casting, high-to-low normal map,
  ORM packing.
- Writes PNGs, assigns them to the part's material, and exports GLB.

## Known limitations

Found or confirmed during the review pass; none is a spec violation.

- **Tangents ignore the normal map's texture transform.** `TANGENT` (and the baker's frame) is
  built from the stored UVs. A `rotate=` or a negative `tile=` on a material with `normal=`
  turns the sampled normal map but not the tangent frame, so lighting from that map is rotated
  or mirrored relative to the surface. Use `uv_transform(...)` instead (it rewrites the UVs the
  tangents are built from) when a normal map needs rotating or mirroring. Plain positive
  `tile=` and `offset=` are unaffected.
- **OBJ + MTL carries less than GLB.** MTL has no rotation option, so `rotate=` is dropped
  (`-o`/`-s` are exact only when rotation is 0); mirror wrap is written as repeat; there is
  one UV channel, which carries set 0 unless a face's material samples only set 1 (a material
  that mixes both sets gets set 0 for every map).
- **Recorded projections replay in the part's current world frame.** `uv_*` ops are recorded
  with world-space parameters. `move`/`rot`/`scale` keep the UVs of existing faces, but faces
  rebuilt by a later boolean or bevel are re-projected at the part's new position, so they can
  be offset or turned against the faces that kept their UVs. Project after placing the part,
  or repeat the `uv_*` op after the last geometry edit. `fit=true` likewise uses the bounding
  box at replay time.
- **Recipe scoping across booleans.** Face lineage ids are unique per mesh only. The pipeline
  renumbers the tool before `add`/`cut`/`intersect` when a recipe is present and narrows `All`
  projections to their own operand on `add`, so `faces=<selector>` recipes no longer leak onto
  the other operand. Still open: `Tag` filters match by tag name on both operands; a `cut`
  keeps giving the part's unscoped (`All`) projection to the hole faces (intended); coplanar
  faces merged by a union take one operand's lineage; kernel calls outside the pipeline
  (`boolean_op` directly) do not renumber.
- **`uv_transform` on natural UVs.** The op materializes natural UVs for textured faces. After
  a later boolean, rebuilt faces get natural UVs computed from the rebuilt patch (then the
  recorded transform); tube patches can differ slightly from the original patch layout.
- **UV layout view of off-origin parts.** Natural box UVs are measured from the world origin,
  so a textured part far from the origin shows its charts far from the unit square and the
  `uv` view zooms out to fit them.
- **Preview** shows base color and emissive maps only (no normal, metallic-roughness or
  occlusion shading) and does not decode progressive JPEG (gray checker stand-in).
- **forma-tex procedurals are evaluated in world coordinates** of the evaluated script, so
  moving or rotating a part changes where the pattern falls on it. Bake before placing the
  part, or keep the part at its bake position. A `space=local` option is not implemented.
- **forma-tex PNG size.** The shared encoder uses the Sub filter and fixed-Huffman deflate.
  Opaque maps are written as RGB, but noisy maps still compress poorly (roughly 1 to 2 bytes
  per texel); re-compress with an external optimizer if size matters.

