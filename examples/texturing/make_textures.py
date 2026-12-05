"""Generates the small example textures for examples/texturing (Pillow, no downloads)."""
import math, random, sys
from PIL import Image, ImageDraw, ImageFont
out = sys.argv[1]
random.seed(7)

def save(im, name):
    im.save(f"{out}/{name}", optimize=True)

# crate: planks with grain, 128x128
im = Image.new("RGB", (128, 128))
d = ImageDraw.Draw(im)
for i in range(4):
    y0 = i * 32
    base = (150 + random.randint(-12, 12), 100 + random.randint(-10, 10), 58 + random.randint(-8, 8))
    d.rectangle([0, y0, 127, y0 + 31], fill=base)
    for k in range(18):
        y = y0 + random.randint(2, 29)
        sh = random.randint(-22, -6)
        c = tuple(max(0, min(255, b + sh)) for b in base)
        d.line([(0, y), (127, y + random.randint(-1, 1))], fill=c)
    d.line([(0, y0), (127, y0)], fill=(60, 38, 20), width=2)
d.rectangle([0, 0, 127, 127], outline=(60, 38, 20), width=3)
save(im, "crate.png")

# bottle label: glass-green body with a cream label band, 256x256 (v runs top to bottom)
im = Image.new("RGB", (256, 256), (36, 92, 62))
d = ImageDraw.Draw(im)
d.rectangle([0, 96, 255, 200], fill=(236, 226, 196))
d.rectangle([0, 96, 255, 200], outline=(120, 40, 30), width=3)
d.rectangle([0, 108, 255, 112], fill=(150, 40, 30))
d.rectangle([0, 184, 255, 188], fill=(150, 40, 30))
try:
    f = ImageFont.load_default(size=20)
    f2 = ImageFont.load_default(size=12)
except TypeError:
    f = f2 = ImageFont.load_default()
d.text((128, 142), "FORMA", font=f, fill=(150, 40, 30), anchor="mm")
d.text((128, 166), "PALE ALE", font=f2, fill=(60, 40, 30), anchor="mm")
save(im, "label.png")

# planet: equirectangular 256x128, bands of land and sea from simple sines
im = Image.new("RGB", (256, 128))
px = im.load()
for y in range(128):
    for x in range(256):
        u, v = x / 256 * 2 * math.pi, y / 128 * math.pi
        h = (math.sin(3 * u + 1.2) * math.cos(2 * v) + 0.6 * math.sin(5 * u - v * 3) + 0.5 * math.cos(7 * v + u)) / 2.1
        lat = abs(y / 127 - 0.5) * 2
        if lat > 0.86:
            c = (240, 244, 250)
        elif h > 0.12:
            g = int(110 + 60 * h)
            c = (int(90 + 40 * h), g, 60)
        else:
            c = (30, 70, int(140 + 60 * h))
        px[x, y] = c
d = ImageDraw.Draw(im)
d.line([(0, 0), (255, 0)], fill=(255, 40, 40))  # marks the top edge so the pole is easy to find
save(im, "planet.png")

# UV grid: numbered 4x4 checker with an arrow marking "up", 128x128
im = Image.new("RGB", (128, 128))
d = ImageDraw.Draw(im)
for j in range(4):
    for i in range(4):
        c = (222, 222, 222) if (i + j) % 2 == 0 else (88, 120, 168)
        d.rectangle([i * 32, j * 32, i * 32 + 31, j * 32 + 31], fill=c)
d.polygon([(64, 6), (50, 30), (60, 30), (60, 56), (68, 56), (68, 30), (78, 30)], fill=(200, 40, 40))
try:
    f = ImageFont.load_default(size=20)
except TypeError:
    f = ImageFont.load_default()
d.text((64, 92), "UP", font=f, fill=(20, 20, 20), anchor="mm")
save(im, "uvgrid.png")

# painted atlas: 256x256 four color quadrants with a thin grid, to show shared set-1 layout
im = Image.new("RGB", (256, 256))
d = ImageDraw.Draw(im)
cols = [(220, 90, 70), (240, 190, 70), (90, 170, 120), (80, 120, 200)]
for j in range(2):
    for i in range(2):
        d.rectangle([i * 128, j * 128, i * 128 + 127, j * 128 + 127], fill=cols[j * 2 + i])
for k in range(0, 256, 32):
    d.line([(k, 0), (k, 255)], fill=(255, 255, 255), width=1)
    d.line([(0, k), (255, k)], fill=(255, 255, 255), width=1)
save(im, "atlas_paint.png")
