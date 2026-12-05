"""Regenerate decoder fixtures with Pillow: python3 gen.py (run from this directory).
Each X.jpg / X.png has X.rgb / X.rgba holding Pillow's decoded pixels."""
import io, zlib
from PIL import Image

def img(w, h, mode="RGB"):
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            chk = 60 if ((x // 4) + (y // 4)) % 2 else 0
            px[x, y] = ((x * 255 // max(w - 1, 1)) // 2 + chk, (y * 255 // max(h - 1, 1)) // 2 + chk, 200 - chk * 2)
    return im.convert(mode)

def jpg(name, im, **kw):
    im.save(name + ".jpg", quality=90, **kw)
    dec = Image.open(name + ".jpg")
    dec.load()
    open(name + ".rgb", "wb").write(dec.convert("RGB").tobytes())

jpg("gray_16x16", img(16, 16, "L"))
jpg("gray_33x17", img(33, 17, "L"))
jpg("444_33x17", img(33, 17), subsampling=0)
jpg("422_33x17", img(33, 17), subsampling=1)
jpg("420_16x16", img(16, 16), subsampling=2)
jpg("420_33x17", img(33, 17), subsampling=2)
jpg("420_restart_33x17", img(33, 17), subsampling=2, restart_marker_blocks=1)
jpg("rgb_adobe_16x16", img(16, 16), subsampling=0, keep_rgb=True)
img(16, 16).save("progressive_16x16.jpg", quality=90, progressive=True)

# PNG with a dynamic-Huffman zlib stream (Pillow/zlib default compression).
rgba = img(33, 17).convert("RGBA")
seed = 12345
noise = []
for _ in range(33 * 17):
    seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    noise.append(seed >> 23)
a = Image.new("L", (33, 17))
a.putdata(noise)
rgba.putalpha(a)
rgba.save("dyn_rgba_33x17.png")
dec = Image.open("dyn_rgba_33x17.png"); dec.load()
open("dyn_rgba_33x17.rgba", "wb").write(dec.convert("RGBA").tobytes())
raw = open("dyn_rgba_33x17.png", "rb").read()
i = raw.index(b"IDAT")
assert (raw[i + 6] >> 1) & 3 == 2, "expected a dynamic Huffman block"
