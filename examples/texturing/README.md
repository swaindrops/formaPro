# Texturing examples

Small scripts for the texture mapping feature. The guide is [`docs/texturing.md`](../../docs/texturing.md).

Run every command from this directory. Image paths in the scripts are relative to the directory you run from, not to the script. `forma` and `forma-tex` are in `target/release/` after:

```bash
cargo build --release -p forma-cli -p forma-tex
export PATH="$PWD/../../target/release:$PATH"   # run from examples/texturing
```

`textures/` holds the input images (each under 30 KB). `make_textures.py` regenerates them with Pillow. No images were downloaded.

## 1. Textured box with tiling (`01_crate.forma`)

Natural UVs, `tile=2` on the material.

```bash
forma render --view quad --out crate.png 01_crate.forma
forma eval --out crate.glb 01_crate.forma
```

## 2. Labelled bottle (`02_bottle.forma`)

`uv_tube(fit=true)` wraps one image around a revolved profile.

```bash
forma render --view quad --out bottle.png 02_bottle.forma
```

## 3. Planet (`03_planet.forma`)

`uv_sphere` with an equirectangular map and `wrap="clamp"`.

```bash
forma render --view quad --out planet.png 03_planet.forma
```

## 4. Bracket with lightmap UVs and baked AO (`04_bracket_ao.forma`)

Set 0 carries a color texture, set 1 (`lightmap`) carries the AO bake.

```bash
forma render --view iso --out bracket.png 04_bracket_ao.forma
forma render --view uv1 --out bracket_uv1.png 04_bracket_ao.forma
mkdir -p out
forma-tex bake 04_bracket_ao.forma --part bracket --uv-set 1 --size 512 \
  --ao samples=64,dist=0.5 --images-dir out --out out/bracket.glb
```

The AO is the red channel of `out/bracket_orm.png`.

## 5. Two-part atlas (`05_atlas.forma`)

`atlas()` packs two parts into one UV set 1 layout. Both parts use one image.

```bash
forma render --scene --view iso --out atlas.png 05_atlas.forma
forma render --scene --view uv1 --out atlas_uv1.png 05_atlas.forma
```

## 6. Procedural bakes: brick wall and wood stump (`06_bake.forma`, `06_bake_view.forma`)

```bash
mkdir -p baked
forma-tex bake 06_bake.forma --part wall --size 1024 \
  --base "brick(scale=5, mortar=0.05)" --roughness "0.85" \
  --images-dir baked --out baked/wall.glb
forma-tex bake 06_bake.forma --part stump --size 512 \
  --base "wave(type=rings, axis=z, scale=6, distortion=1.2) | ramp(0:#3b2412, 0.6:#8a5a2b, 1:#d9b27c)" \
  --images-dir baked --out baked/stump.glb
forma render --scene --view iso --size 640 --out bake.png 06_bake_view.forma
```

`06_bake_view.forma` loads the two baked GLBs and previews the base color. Run the bakes first.

## Preview images

The renders used in the guide are in [`docs/images/texturing/`](../../docs/images/texturing/). `bracket-ao-map.png` is the red channel of the baked ORM image, saved as grayscale with Pillow.
