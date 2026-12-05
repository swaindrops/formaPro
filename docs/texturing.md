# Texture Mapping in Forma

This guide is for artists who know Blender and want to put images on Forma models. It does not assume you write code. Every command below was run against the current build, and the pictures come from the scripts in [`examples/texturing/`](../examples/texturing/README.md).

Forma is a modeling kernel, not a renderer. It stores textures and UVs, writes them to GLB and OBJ, and draws a flat-lit software preview. Final shading happens in your viewer (Blender, three.js, a game engine).

Contents: [overview](#overview) | [quick start](#quick-start) | [materials and texture slots](#materials-and-texture-slots) | [getting UVs](#getting-uvs) | [texture transforms](#texture-transforms) | [previewing](#previewing) | [baking with forma-tex](#baking-with-forma-tex) | [export formats](#export-formats) | [known limitations](#known-limitations)

## Overview

There are two routes. Pick per job.

| Route | What you get | Use it when |
|---|---|---|
| **UVs** | An image on the surface through UV coordinates. Exact, cheap, resolution independent. Stored as `TEXCOORD_0` / `TEXCOORD_1` plus an optional `KHR_texture_transform`. | You already have the image (a label, a tileable material, a planet map). |
| **Bake** | New images painted over a UV layout: procedurals, blended box projection, ambient occlusion, high-to-low normal maps. Done by the separate `forma-tex` tool. | The look depends on 3D position (wood rings, brick), or you need AO or a normal map. |

A bake still ends in UVs: the baked PNGs are applied through an ordinary unwrap.

Terms, with Blender equivalents:

- **UV convention.** Forma uses glTF: `u` runs right, `v` runs down, origin at the top-left of the image. Projections place images upright and unmirrored when you look at the surface from outside. OBJ export flips `v` for you.
- **UV set.** Every face corner can hold two UV sets, like two UV maps in Blender. Set 0 is the main one (colors, normals). Set 1 is usually for lightmaps and AO.
- **Recipe.** Each `uv_*` projection is remembered on the part. If a later boolean or bevel rebuilds faces, Forma re-applies the projection to the new faces at export. You do not need to re-project.

## Quick start

Run this from `examples/texturing/` (image paths are relative to the directory you run from, not to the script).

```text
# 01_crate.forma
crate = box(1, 1, 1, z0=0)
  | bevel(all, 0.04)
  | mat("planks", base="textures/crate.png", tile=2, roughness=0.8)
```

Preview and export:

```bash
cd examples/texturing
forma render --view quad --size 512 --out crate.png 01_crate.forma
forma eval --out crate.glb 01_crate.forma
```

![Crate, quad view](images/texturing/crate-quad.png)

There is no UV step. A textured face with no UVs gets natural UVs when you render or export (see [Natural UVs](#natural-uvs-the-default)). `tile=2` repeats the image twice per UV unit. The GLB embeds the PNG and a `KHR_texture_transform` with scale 2. Any glTF viewer shows the planks.

## Materials and texture slots

Textures go on a material with `mat(...)`. All the usual keywords still work (`color`, `metallic`, `roughness`, `alpha`, `emissive`, `faces=`, ...). These add image slots:

| Keyword | Slot | Channels and color space | Blender node input |
|---|---|---|---|
| `base="file"` | Base color | RGB sRGB (alpha is kept) | Base Color |
| `mr="file"` | Metallic-roughness | G = roughness, B = metallic, linear | Roughness, Metallic |
| `orm="file"` | Sets `mr` and `ao` from one image | R = occlusion, G = roughness, B = metallic, linear | packed ORM |
| `normal="file"` | Normal map | Tangent space, +Y up (glTF), linear | Normal Map node |
| `normal_scale=1` | Normal strength | number | Strength |
| `ao="file"` | Occlusion | R channel, linear | glTF occlusion |
| `ao_strength=1` | Occlusion strength | 0..1 | |
| `emissive_map="file"` | Emission | RGB sRGB | Emission Color |

Files are PNG or JPEG. Baseline JPEG only: a progressive JPEG loads and exports fine, but the preview draws it as a gray checker.

Settings shared by all maps in one `mat()` call:

| Keyword | Meaning |
|---|---|
| `tile=(u,v)` or `tile=s` | Repeat count (see [Texture transforms](#texture-transforms)) |
| `offset=(u,v)` | Shift, in UV units |
| `rotate=deg` | Rotation, degrees |
| `wrap="repeat"`, `"clamp"`, `"mirror"` | Behavior outside 0..1. Default `repeat`. Sets both axes. |
| `filter="linear"` or `"nearest"` | Sampling. Use `nearest` for pixel art. Default `linear`. |
| `uv=0` or `uv=1` | Which UV set the maps read. Default 0. |

If you want a different `tile` or `uv` for the base map and the normal map, use two materials. One `mat()` call has one transform and one UV set.

### Color space

Forma copies image bytes into the GLB without conversion. Declare nothing: glTF fixes the rule. Base color and emissive are sRGB. Metallic-roughness, occlusion and normal maps are linear data. Paint them as data, not color (in Blender: Non-Color).

### Defaults when a map drives a factor

glTF multiplies a map by its factor. To make the map win, Forma sets neutral factors when you did not set them yourself:

| You pass | Forma sets, unless you set it |
|---|---|
| `base=` | `color` becomes white (alpha is kept) |
| `mr=` or `orm=` | `metallic = 1`, `roughness = 1` |
| `emissive_map=` | `emissive = (1,1,1)` |

If you set `color=`, `metallic=` or `roughness=` explicitly, your value stays and multiplies the map. With no `base=`, the base color factor keeps its usual default `(0.78, 0.80, 0.84)`.

### ORM packing

`orm="file"` points the metallic-roughness slot and the occlusion slot at the same image, the way glTF engines expect. The GLB stores the image once. You cannot combine `orm=` with `mr=` or `ao=` in one call (error: `orm= already sets mr= and ao=`).

Tile, wrap and the other settings apply to every slot in the call. `normal_scale` and `ao_strength` only work when a map is given; passing them alone is an error.

Unknown keywords error with the list of valid ones. A missing file errors with the path.

## Getting UVs

### Natural UVs (the default)

If a face has a textured material and no UVs, Forma fills them when it renders or exports. Nothing is stored on the part. The projection is chosen by the face tag the primitive assigned:

| Face tags | Natural projection |
|---|---|
| `side`, `bore`, `profile`, `loft`, `thread` | Tube around the patch's own axis, once around, square texels |
| `surface` (spheres, tori) | Sphere about Z |
| `tube`, `sweep` | Follow-quads strips |
| anything else (box faces, caps, untagged) | Box projection, one repeat across the part's largest bounding-box dimension |

The box scale is tied to the part size, not to a unit, so a 100 mm part and a 0.1 m part look the same. Use `tile=` on the material or an explicit projection to change it.

![Textured scene: box, sphere and cylinder with natural UVs](images/texturing/textured-scene.png)

### Projections

Projections write UVs into the part and are remembered. All accept `faces=` (a tag such as `"side"`, or a selector such as `top`) and `set=0|1`.

| Forma | Blender equivalent | Mapping |
|---|---|---|
| `uv_planar(axis=z, scale=1, fit=false, origin=)` | Project From View, looking down an axis | Drops one axis |
| `uv_box(scale=1, fit=false, origin=)` | Box / Cube Projection | Each face uses its dominant normal axis |
| `uv_tube(axis=z, scale=1, fit=false, origin=)` | Cylinder / Tube projection | `u` = angle around the axis, `v` = height |
| `uv_sphere(axis=z, origin=)` | Sphere projection | `u` = longitude, `v` = latitude |
| `uv_quads(faces=)` | Follow Active Quads | Quad strips laid out by edge length |
| `uv_transform(tile=, offset=, rotate=)` | Mapping node, but baked into the UVs | Rewrites existing UVs |

Details:

- `scale` is model units per image repeat. `scale=0.5` on a 1 m box gives two repeats per metre side.
- `fit=true` is Blender's Generated coordinates: 0..1 over the part's bounding box (divided by `scale`). `origin` is ignored then.
- `origin=(x,y,z)` sets the projection center, like Blender's Object coordinates with an empty. The default center is the world origin, not the part center. If the part is far from the origin, use `fit=true` or give `origin=`.
- Tube and sphere: the seam sits at the back, and the front (the `-Y` side for `axis=z`) is at `u=0.5`. Faces that cross the seam are unwrapped so they do not smear. The north pole of a sphere is the top edge of the image.
- Positional arguments work: `uv_tube(z, 1, fit=true)`, `uv_box(0.5)`.
- If `faces=` matches nothing, you get an error. `uv_transform` on a textured part with only natural UVs stores those natural UVs first, then transforms them. On an untextured part with no UVs it errors ("project first").

Example: a bottle with a label. `fit=true` makes the image cover the bottle once around and once top to bottom.

```text
# 02_bottle.forma
bottle = revolve([(0,0),(0.30,0),(0.36,0.05),(0.36,1.0),(0.30,1.3),(0.12,1.55),(0.12,1.9),(0.14,1.95),(0.14,2.0),(0,2.0)], segs=48)
  | uv_tube(axis=z, fit=true)
  | mat("glass_label", base="textures/label.png", roughness=0.25)
```

![Bottle with a label, uv_tube](images/texturing/bottle-quad.png)

The flat top cap also got the tube projection, so it shows a radial smear. For a clean cap, project the walls only with `faces="profile"` and let the cap take its natural UVs, or give the cap its own material.

Example: a planet from an equirectangular map. Use `wrap="clamp"` so the image does not wrap at the poles. The red line on the top edge of `planet.png` marks the north pole.

```text
# 03_planet.forma
planet = sphere(1, segs=48)
  | uv_sphere(axis=z)
  | mat("planet", base="textures/planet.png", roughness=0.9, wrap="clamp")
```

![Planet, uv_sphere](images/texturing/planet-quad.png)

`uv_transform` needs UVs to exist, so it must come after a projection or an `unwrap()`. Natural UVs do not count, because they are only filled at render and export time.

### Unwrap, seams and texel density

`unwrap()` is the Smart UV Project / Unwrap equivalent: an LSCM conformal unwrap with the charts packed into 0..1. Use it for organic shapes and for bakes.

```text
unwrap(angle=45, margin=0.01)
unwrap(set=0|1, seams=<edge selector>, res=1024, pad=4, texels=)
```

| Keyword | Meaning |
|---|---|
| `angle` | Chart split angle in degrees (default 45) |
| `margin` | Chart gap as a fraction of the texture (the older form) |
| `set` | UV set to write. `set=1` leaves set 0 alone. |
| `seams` | Forces cuts on selected edges: `vertical`, `top_rim`, `outer_rim`, `sharp:<deg>`, `boundary`. A seam selector that matches no edges prints a warning. |
| `res` + `pad` | Texture size in pixels and the minimum pixel gap between charts (half of it at the border) |
| `texels` | Target pixels per model unit at `res`. If it does not fit, the density is scaled down and the report says so. |

A plain `unwrap()` is unchanged from earlier versions. The report line shows chart count, utilization and stretch, for example `uv: set=0 charts=8 util=86.8% ... texels=440.63px/unit (target 500.00 does not fit, scaled down)`.

![UV layout view (--view uv) of three unwrapped parts over their base texture](images/texturing/uv-layout.png)

### Lightmap

`lightmap(res=1024, pad=4)` is Blender's Lightmap Pack idea: an overlap-free unwrap into **set 1** with 66 degree charts. If it still finds overlaps it lowers the angle and retries. Set 0 is not touched, so your color texture keeps its tiling UVs while AO and lightmaps use the clean layout. The report line ends with `overlaps=0`.

```text
# 04_bracket_ao.forma
bracket = box(1.2, 0.8, 0.12, z0=0)
  | add(box(1.2, 0.12, 0.6, z0=0), at=(0, -0.34, 0))
  | add(cyl(0.16, 0.3, z0=0.12), at=(0.3, 0.1, 0))
  | cut(cyl(0.07, 0.6, z0=-0.1), at=(0.3, 0.1, 0))
  | cut(cyl(0.05, 0.6, z0=-0.1), at=[(-0.45, 0.1, 0), (-0.15, 0.1, 0)])
  | bevel(vertical, 0.02)
  | uv_box(scale=0.5)
  | mat("steel", base="textures/uvgrid.png", metallic=0.2, roughness=0.5)
  | lightmap(res=512, pad=4)
```

Set 0 (box projection, 0.5 m per repeat) carries the grid texture. Set 1 carries the lightmap layout:

| Set 0 color texture | Set 1 layout (`--view uv1`) |
|---|---|
| ![Bracket, iso view](images/texturing/bracket-iso.png) | ![Bracket lightmap layout](images/texturing/bracket-uv1.png) |

### Atlas

`atlas(parts=[a, b], set=1, res=1024, pad=4, texels=, angle=66, reuse=true)` packs the charts of several parts into one shared atlas at equal texel density, so one image can serve all of them. It is a statement (not a pipe step) and it returns the density in pixels per unit. Existing overlap-free charts on that set are reused when `reuse=true`.

```text
# 05_atlas.forma
a = box(1, 1, 1) | move(-0.9, 0, 0.5)
b = cyl(0.4, 1.6, z0=0) | move(0.9, 0, 0)
atlas(parts=[a, b], set=1, res=512, pad=4)
a = a | mat("atlas_a", base="textures/atlas_paint.png", uv=1)
b = b | mat("atlas_b", base="textures/atlas_paint.png", uv=1)
```

Run with `--scene` so both parts render and export. The report says `atlas: set=1 parts=2 charts=11 [a=6 b=5] ... overlaps=0`.

| Both parts sample one image | Their charts in one layout (blue = box, red = cylinder) |
|---|---|
| ![Two parts sharing an atlas](images/texturing/atlas-iso.png) | ![Atlas layout, uv1 view](images/texturing/atlas-uv1.png) |

### The second UV set

Set 1 exists for things that need a clean, non-overlapping layout (AO, lightmaps, atlases) while set 0 tiles. Choose the set per material with `uv=1`, per projection with `set=1`, and per unwrap with `set=1`. A GLB writes `TEXCOORD_1` when any face in a primitive group has set 1 or its material reads set 1.

## Texture transforms

Two tools move and scale a texture. They differ in where the change lives.

| | `mat(..., tile=, offset=, rotate=)` | `uv_transform(tile=, offset=, rotate=)` |
|---|---|---|
| What changes | The material. UVs stay as they are. | The UV coordinates themselves. |
| Export | `KHR_texture_transform` in the GLB. `-s` and `-o` options in the MTL. | Plain UVs. Works in any viewer. |
| Needs UVs first | No (natural UVs are fine) | Yes (project or unwrap first) |
| Works per face group | No, per material | Yes, `faces=` |
| Equivalent in Blender | Mapping node feeding the Image Texture | Scale / Rotate in the UV editor |

Rules for both: the order is scale, then rotate, then offset. `rotate` is in degrees. `tile=s` is shorthand for `(s,s)`.

Use `mat()` transforms for tiling a material. Use `uv_transform` when the target viewer ignores `KHR_texture_transform` or when you want different tiling on different faces:

```text
e = box(2,2,2) | uv_box(0.5) | uv_transform(tile=(2,1), offset=(0.5,0), rotate=90, faces=front)
```

`uv_transform` is recorded like a projection, so refilled faces get it too. The OBJ/MTL route only carries scale and offset (not rotation) and clamp, see [Export formats](#export-formats).

## Previewing

`forma render` and `forma eval --render` draw textured parts with the software renderer. In the PNG you see:

- base color maps (multiplied by `color`), with wrap, filter, UV set and transform applied;
- emissive maps.

You do not see normal, metallic-roughness or occlusion maps. They are exported, not previewed. An image the preview cannot decode shows as a gray checker.

Add `--scene` to render all parts. The default view is `quad` (front, right, top, iso). Other views: `front`, `back`, `right`, `left`, `top`, `iso`.

Two views show the UVs instead of the model:

```bash
forma render --view uv  --out layout0.png model.forma        # UV set 0
forma render --view uv1 --out layout1.png model.forma        # UV set 1
forma render --scene --view uv1 --out layout1.png model.forma # each part in its own color
```

The view draws every face outline in the 0..1 square over the base texture (or a checker if there is none). Overlapping UV triangles are drawn in magenta, so a healthy lightmap shows no magenta. A part without UVs in the chosen set exits with an error ("no UVs in set 1").

## Baking with forma-tex

`forma-tex` is a separate, optional command that paints images over a part's UV layout. It is not built by default:

```bash
cargo build --release -p forma-tex
```

General form:

```bash
forma-tex bake script.forma --part <name> [options]
```

It evaluates the script, takes the named part, and writes PNGs (`--images-dir`) and/or a GLB with the maps already applied (`--out`). At least one of those two is required. If the part has no set 0 UVs it is unwrapped for you. With `--uv-set 1`, a part without a second UV set gets the kernel's non-overlapping `lightmap` unwrap first (set 0 is left alone).

Full option list: [`crates/forma-tex/README.md`](../crates/forma-tex/README.md) or `forma-tex --help`.

### Procedural textures

`--base`, `--roughness` and `--metallic` take an expression: a source, then optional modifiers separated by `|`.

```bash
forma-tex bake 06_bake.forma --part wall --size 1024 \
  --base "brick(scale=5, mortar=0.05)" --roughness "0.85" \
  --images-dir baked --out baked/wall.glb

forma-tex bake 06_bake.forma --part stump --size 512 \
  --base "wave(type=rings, axis=z, scale=6, distortion=1.2) | ramp(0:#3b2412, 0.6:#8a5a2b, 1:#d9b27c)" \
  --images-dir baked --out baked/stump.glb
```

Sources: `noise`, `voronoi`, `checker`, `brick`, `gradient`, `wave`, or a constant color. Modifiers: `ramp(...)` (Blender's Color Ramp) and `invert`. Patterns are computed from the 3D position of each texel, so they are seamless across UV cuts, like Blender textures on Generated or Object coordinates. `scale` is features per model unit. Everything is seeded and deterministic.

Two things to know:

- The pattern is evaluated at model coordinates, not coordinates local to the part. The wood rings are centered on the Z axis through `(0,0,0)`. Place the part on the origin (the example puts the stump there and moves the wall away).
- Colors are blended in sRGB space.

To preview the bake, load the GLBs back (they carry the UVs and the baked images):

```text
# 06_bake_view.forma
wall = load("baked/wall.glb")
stump = load("baked/stump.glb")
```

![Baked brick wall and wood stump](images/texturing/bake-preview.png)

### Ambient occlusion

```bash
forma-tex bake 04_bracket_ao.forma --part bracket --uv-set 1 --size 512 \
  --ao samples=64,dist=0.5 --images-dir out --out out/bracket.glb
```

`--ao` shoots cosine-weighted rays per texel and writes the result into the **red** channel of `<part>_orm.png`. The other channels stay 255, so the material's own roughness and metallic pass through. Options: `samples=32`, `dist=0.5` (ray length, 0 = unlimited), `offset`, and `scene=0|1` (also count other parts as occluders; this includes any high-resolution helper mesh sitting on the part).

The GLB keeps the part's set 0 color texture and adds the AO image as `occlusionTexture` on `texCoord 1`. This is the red channel of the baked ORM image, shown as grayscale (white = open, dark = occluded):

![Baked AO map for the bracket](images/texturing/bracket-ao-map.png)

Compare the layout in the lightmap section: the dark spots are the inside corners between the plate and the wall and the walls of the boss.

### Box projection with blending

Blender's Box mapping with Blend:

```text
# part.forma
p = box(1,1,1) | unwrap()
```

```bash
forma-tex bake part.forma --part p --size 256 --box-image textures/crate.png --box-scale 0.5 --box-blend 0.2 --images-dir out
```

The position is projected along X, Y and Z and the three samples are mixed by `|normal|^(1/blend)`. `--box-blend 0` gives hard seams. Each projection is upright and unmirrored when viewed from outside. The result is `<part>_basecolor.png`: a tiling image turned into one image that fits the part's UV layout, so the viewer needs no projection.

### High-to-low normals

Blender's Selected to Active bake:

```text
# hilo.forma
low = sphere(1, segs=16) | smooth()
hi  = sphere(1, segs=64) | add(sphere(0.2), at=(0,0,1))
```

```bash
forma-tex bake hilo.forma --part low --normal-from hi --cage 0.1 --size 256 --images-dir out
```

Rays start `--cage` units outside the low mesh and travel inward. The first front-facing hit on the high mesh gives the normal, stored in the low mesh's tangent space. Misses are written flat and the run prints `hits=... misses=...`. Both parts must exist in the script. `--object-normal` also writes an object-space map, and `--position` a normalized position map.

### Output files

| File | Content |
|---|---|
| `<part>_basecolor.png` | sRGB base color (`--base` or `--box-image`) |
| `<part>_orm.png` | R = occlusion, G = roughness, B = metallic. Unbaked channels are 255. |
| `<part>_normal.png` | Tangent-space normal map |
| `<part>_normal_object.png` | Object-space normals (`--object-normal`) |
| `<part>_position.png` | Position normalized to the printed bounds (`--position`) |

With `--out`, the GLB assigns the maps to every material of the part and sets the factors of baked channels to 1. Object-normal and position maps are files only.

Sizes: `--size 1024` by default, up to 16384. The baker keeps about 80 bytes per texel in memory, so 4096 needs roughly 1.3 GB. The baker's PNG encoder does little compression (a 512 px ORM is about 290 KB). Recompress the images yourself if size matters.

## Export formats

| Format | Textures | UV sets | Tangents | Notes |
|---|---|---|---|---|
| **GLB** (`--out x.glb`) | Embedded images (stored once per unique image), samplers (wrap, filter), all five slots | `TEXCOORD_0`, `TEXCOORD_1` | `TANGENT` written for materials with a normal map | `KHR_texture_transform` for `tile/offset/rotate`, listed in `extensionsUsed` only. `normalTexture.scale` and `occlusionTexture.strength` kept. Multi-part `--scene` works. |
| **OBJ + MTL** (`--out x.obj`) | `<stem>.mtl` and the images beside it as `<stem>_<image>.<ext>` | one `vt` channel (set 0, or set 1 for maps that sample only set 1) | none | See below. Writing to a byte buffer (no file path) keeps UVs but skips the MTL. |
| STL, 3MF, STEP | none | none | none | Geometry only. |

GLB is the full-fidelity route. Forma also reads textured GLBs back with `load("file.glb")`: images, samplers, UV sets, transforms and slots survive a load and export round trip.

The MTL for a fully loaded material (from a real run):

```text
newmtl m
Kd 0.780000 0.800000 0.840000
Ke 1.000000 1.000000 1.000000
Pr 1.000000
Pm 1.000000
map_Pr -imfchan g t_uvgrid.png
map_Pm -imfchan b t_uvgrid.png
map_Bump -bm 0.500000 t_uvgrid.png
norm t_uvgrid.png
map_Ka -imfchan r t_uvgrid.png
map_Ke t_atlas_paint.png
```

What OBJ cannot keep:

- UV set 1 (only set 0 is written as `vt`).
- Texture rotation. Tile and offset become `-s` and `-o`; rotate is dropped. Mirror wrap is dropped; clamp becomes `-clamp on`.
- Tangents. Blender and others compute their own.
- The one-image ORM share: the same image is referenced from several `map_` lines, with channel hints (`-imfchan`) that not every importer honors.

If your target needs rotation, a second UV set, or exact channel packing, use GLB.

## Known limitations

Collected from the design record and the code.

- **Preview.** Only base color and emissive maps appear in the PNG. No normal, ORM or AO. No perspective, no lighting from maps. A progressive JPEG (or any image the decoder rejects) previews as a gray checker, though it still exports.
- **Image formats.** PNG and baseline JPEG only. Progressive JPEG, lossless JPEG, arithmetic-coded JPEG are not decoded (the preview checker above). No WebP, KTX2, EXR. 16-bit PNG is reduced to 8 bits.
- **One transform per `mat()` call.** All maps in the call share tile, offset, rotate, wrap, filter and UV set. Use separate materials to differ.
- **Image paths are relative to the working directory.** Not to the script file. `--no-fs` blocks image reading.
- **Projection center is the world origin** unless you pass `origin=` or `fit=true`.
- **Tube and sphere projections smear on caps and poles.** Pole corners take the mean `u` of their face. Projecting walls only (`faces=`) avoids the cap smear.
- **`uv_transform` needs UVs.** It errors on faces without any. Natural UVs are filled at export time and are not visible to it.
- **Natural UVs are computed at render and export.** `uv_transform` stores them first on textured parts. Recorded projections replay in the part's current position after `move`/`rot`/`scale`; project after placing the part.
- **OBJ/MTL** loses set 1, rotation and tangents (above).
- **Atlas and lightmap.** `lightmap` retries with smaller chart angles if it finds overlaps, but a very dense or tiny feature can still leave overlaps; the report says `overlaps=N` and a warning is printed. Check with `--view uv1` (magenta).
- **Baking.**
  - The G-buffer is texel-center sampled: charts thinner than a texel can be missed; the margin covers gaps at chart borders.
  - Only the 0..1 tile is baked. Overlapping charts are reported and the lowest face index wins.
  - Procedural patterns use model coordinates, not part-local ones, so moving a part changes the pattern.
  - Colors blend in sRGB, not linear.
  - The baker and the GLB exporter share one tangent generator, so baked normal maps match the exported `TANGENT`. Tangents ignore a material's `rotate=` or negative `tile=`; use `uv_transform` to rotate a normal-mapped surface.
  - AO with `scene=1` counts a high-resolution helper mesh as an occluder. Keep helpers out of the scene or leave `scene` off.
  - No MCP server for `forma-tex` yet.
  - Memory grows with the square of the size (see above).
- **Untextured output is untouched.** A script with no texture, projection or bake op writes byte-identical files to earlier versions. A test enforces this.

For how the feature was designed and where the build differs from the plan, see [`texturing-design.md`](texturing-design.md).
