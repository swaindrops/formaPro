# forma-tex

Opt-in texture baker for Forma. It turns a part's UV atlas into images: procedural
textures, blended box projection of an image, ambient occlusion, and high-to-low normal
maps. Pure std Rust, no dependencies beyond `forma-core` and `forma-lang`.

`forma-tex` is a workspace member but not a default member, so `cargo build` and the
`forma` CLI are unaffected. Build it explicitly:

```bash
cargo build --release -p forma-tex
```

## Command line

```text
forma-tex bake <script.forma|-> --part <name> [options]

  --part <name>             Part to bake (required)
  --uv-set 0|1              UV set to bake into (default 0; a missing set is unwrapped)
  --size <n> | <w>x<h>      Texture size in texels (default 1024, max 16384)
  --margin <px>             Island margin (default 8)
  --base "<expr>"           Procedural base color (sRGB)
  --roughness "<expr>"      Procedural roughness  -> ORM green
  --metallic "<expr>"       Procedural metallic   -> ORM blue
  --box-image <file>        Base color from a blended box projection of a PNG/JPEG
  --box-scale <units>       Model units per image repeat (default 1)
  --box-blend <0..1>        Cross-fade between the three projections (default 0.2)
  --ao [k=v,...]            Ambient occlusion -> ORM red
                            samples=32, dist=0.5 (0 = unlimited), offset=0 (0 = auto), scene=0|1
  --normal-from <part>      Tangent-space normal map baked from a high-resolution part
  --cage <dist>             Cage extrusion for --normal-from (default 0.02)
  --object-normal           Also write the part's object-space normals
  --position                Also write a position map normalized to the part's bounds
  --out <model.glb>         Write the part as GLB with the baked maps embedded
  --images-dir <dir>        Write <part>_basecolor.png, _orm.png, _normal.png, ...
```

At least one of `--out` and `--images-dir` is required. The script is evaluated with
`forma-lang`; `-` reads it from stdin. Exit codes: 0 ok, 1 runtime error, 2 usage error.

If the part has no UVs in set 0, it is unwrapped first with the kernel's LSCM `unwrap`
(45 degree charts, chart spacing derived from `--margin`). Call `unwrap(...)` in the script
to control the layout yourself. With `--uv-set 1`, a part without a second UV set gets the
kernel's non-overlapping `lightmap` unwrap (set 0 is left alone).

### GLB output

`--out model.glb` embeds the baked PNGs and assigns them to every material of the part
(a default material is added if it has none), with `texCoord` set to the baked UV set and
clamped wrapping:

| Baked map | Material slot | Factor set to 1 |
|---|---|---|
| base color | `baseColorTexture` | base color RGB (alpha is kept) |
| ORM with roughness and/or metallic | `metallicRoughnessTexture` | roughness and/or metallic, only the baked ones |
| ORM with AO | `occlusionTexture` (same image) | occlusion strength |
| tangent-space normal | `normalTexture` | normal scale |

glTF multiplies a texture by its factor, so factors of baked channels become 1 and the map
alone decides the look. Object-normal and position maps are written as files only.

Example:

```bash
forma-tex bake rock.forma --part rock \
  --base "noise(scale=8, detail=4) | ramp(#2b1d0e, #c49a6c)" \
  --roughness "noise(12) | ramp(0.35, 0.8)" \
  --ao samples=64,dist=0.5 \
  --normal-from rock_hi --cage 0.05 \
  --size 2048 --margin 8 --images-dir tex --out rock.glb
```

### Output files

| File | Content |
|---|---|
| `<part>_basecolor.png` | sRGB base color (`--base` or `--box-image`) |
| `<part>_orm.png` | R = occlusion, G = roughness, B = metallic (glTF packing). A channel that was not baked is 255, so the material's own factor passes through |
| `<part>_normal.png` | Tangent-space normal map, +Y up (glTF), from `--normal-from` |
| `<part>_normal_object.png` | Object-space shading normals, `rgb = n * 0.5 + 0.5` |
| `<part>_position.png` | Position normalized to the bounds printed on stdout |

All images are RGBA8 with alpha 255. Texels outside the charts and their margin are black
(color maps), white (ORM) or flat `(128, 128, 255)` (normal map).

## Procedural expressions

```text
<source> [| <modifier> ...]
```

Patterns are evaluated at each texel's 3D object-space position, so they are seamless
across UV seams. A leading bare number is `scale`; every random pattern takes `seed=0`.

| Source | Arguments (defaults) | Output |
|---|---|---|
| `noise` | `scale=5, detail=2, roughness=0.5, lacunarity=2, distortion=0` | Perlin fBm, grey |
| `voronoi` | `scale=5, randomness=1, output=distance\|cell` | F1 distance (grey) or a random color per cell |
| `checker` | `scale=5, a=#cccccc, b=#333333` | two colors |
| `brick` | `scale=5, mortar=0.04, offset=0.5, height=0.5, depth=0.5, a=#9c4a36, b=#b8664a, mortar_color=#c7c2b8` | solid 3D brick, courses stacked along Z; each brick is a random mix of `a` and `b` |
| `gradient` | `type=linear\|quadratic\|spherical, axis=z, scale=1, offset=0.5` | grey |
| `wave` | `type=bands\|rings, axis=x, scale=5, distortion=0, detail=2, detail_scale=1, roughness=0.5, phase=0` | sine bands or rings, grey |
| a color | | constant |

| Modifier | Effect |
|---|---|
| `ramp(stop, stop, ..., mode=linear\|constant)` | Maps the grey value through a color ramp. A stop is `color` (evenly spaced) or `pos:color` with `pos` in 0..1 |
| `invert` | `1 - x` |

Colors: `#rgb`, `#rrggbb`, a number `0..1` (grey), or `(r, g, b)`. Colors are sRGB and are
interpolated in sRGB space. For `--roughness` and `--metallic` the value used is the grey
level after the modifier chain (the mean of r, g, b).

```text
noise(scale=8, detail=4, roughness=0.5) | ramp(#2b1d0e, #c49a6c)
brick(scale=4, mortar=0.05)
voronoi(scale=6, output=cell)
wave(scale=3, type=rings, axis=z, distortion=1.5) | ramp(0:#3b2412, 0.6:#8a5a2b, 1:#d9b27c)
noise(12) | ramp(0.35, 0.8)
0.25
```

`scale` is features per model unit for every pattern (a brick is `1/scale` units long).

## How each target works

- **Rasterizer.** Triangles are rasterized in UV space at texel centers (glTF convention:
  u right, v down, origin top-left). Each texel stores face, barycentrics, position,
  shading normal and tangent frame. Shading normals match the exporter (`smooth()` /
  `flat()`, weighted corner normals). Where charts overlap, the lowest face index wins and
  the overlap is reported as a warning. Only the 0..1 tile is baked.
- **Margin.** Each pass, uncovered texels next to covered ones take the average of their
  covered 8-neighbours, like Blender's bake margin in Extend mode.
- **Box projection.** Like Blender's Image Texture set to Box with Blend: the position is
  projected along X, Y and Z and the three samples are weighted by `|normal|^(1/blend)`.
  `blend = 0` gives hard seams. Each projection is upright (Z up on the sides, +Y up on top
  and bottom) and unmirrored when viewed from outside.
- **Ambient occlusion.** Cosine-weighted hemisphere rays per texel against a BVH of the
  part, plus the other scene parts with `scene=1`. `dist` limits the ray length.
- **High-to-low normals.** Like Blender's "Selected to Active": a ray starts `cage` outside
  the low surface along its normal and travels inward to `cage` below it. The first
  front-facing hit on the high mesh supplies the normal, encoded in the low mesh's tangent
  space. Misses are written flat and counted on stdout.

## Library

```rust
use forma_tex::{bake, ensure_uvs, AoSettings, BakeJob, BaseColor, Procedural};

let mut mesh: forma_core::PolyMesh = /* ... */;
ensure_uvs(&mut mesh, 0, 8, 1024)?;
let out = bake(&mesh, &BakeJob {
    base_color: Some(BaseColor::Procedural(Procedural::parse("brick(scale=4)")?)),
    ao: Some(AoSettings::default()),
    ..BakeJob::default()
})?;
for (suffix, map) in out.maps() {
    std::fs::write(format!("part_{suffix}.png"), map.to_png()?)?;
}
```

Lower-level pieces are public too: `raster::rasterize` (G-buffer), `dilate::dilate`,
`procedural` (patterns, `ColorRamp`), `bake::*` (one function per target), `bvh::TriBvh`.

## Determinism and limits

- Same input, same bytes, on every platform and for any thread count. Random values come
  from seeded integer hashes, and the baker avoids platform `sin`/`cos`/`powf`
  (`src/detmath.rs`). Golden hashes of every pattern are checked in the tests.
- The G-buffer takes about 80 bytes per texel (85 MB at 1024, 340 MB at 2048, 1.3 GB at 4096).
- Texel-center sampling: charts thinner than a texel can be missed; the margin covers gaps
  at chart borders.
- Colors are blended in sRGB space (ramps and box projection), not linear.
- Tangents are computed in this crate (angle-weighted, per vertex/normal/UV group). They
  should be switched to forma-core's `tangent.rs` when it lands so the exported `TANGENT`
  attribute matches the baked normal map exactly. Until then a viewer derives its own
  tangents, which can differ slightly at UV seams.
- AO with `scene=1` uses every other part and instance as an occluder, including a
  high-resolution copy that sits on top of the part. Keep such helpers out of the scene or
  leave `scene` off.
- No MCP server yet (it would need a JSON dependency this crate does not take).
