"""Synthetic phone photos of handwriting-font 'signatures' for audit probes and screenshots.

No dataset image is used, so the outputs can appear in a report.
Usage: python synth.py OUTDIR
"""

import sys
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageDraw, ImageFilter, ImageFont

pillow_heif.register_heif_opener()

FONTS = Path("/System/Library/Fonts/Supplemental")


def render(text, font_file, size, seed, w=4032, h=3024, rotate=0.0, warm=True):
    rng = np.random.default_rng(seed)
    cover = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(cover)
    font = ImageFont.truetype(str(FONTS / font_file), size)
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    x = (w - tw) // 2 - box[0] + int(rng.integers(-60, 60))
    y = (h - th) // 2 - box[1] + int(rng.integers(-60, 60))
    draw.text((x, y), text, fill=255, font=font)
    cover = cover.rotate(rotate, resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.2))
    c = np.asarray(cover, np.float32)[..., None] / 255
    ink = np.array([0.10, 0.14, 0.45], np.float32)
    reflect = 1.0 - c * (1.0 - ink)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 205.0 * (1.0 - 0.25 * (0.5 - 0.5 * np.cos(np.pi * (xx / w + yy / h) / 2)))
    cast = np.array([1.0, 0.92, 0.78] if warm else [1.0, 1.0, 1.0], np.float32)
    rgb = reflect * light[..., None] * cast + rng.normal(0, 3.0, (h, w, 3))
    return Image.fromarray(np.clip(np.round(rgb), 0, 255).astype(np.uint8))


def save(image, path: Path):
    if path.suffix == ".heic":
        image.save(path, "HEIF", quality=80)
    else:
        image.save(path, "JPEG", quality=90)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    name = "Amberly"
    for i, rot in enumerate((-2.0, 1.0, 3.0), start=1):
        save(render(name, "SnellRoundhand.ttc", 900, seed=i, rotate=rot), out / f"ref{i}.jpg")
    save(render(name, "SnellRoundhand.ttc", 880, seed=7, rotate=-1.0), out / "query_same_hand.jpg")
    save(render(name, "Bradley Hand Bold.ttf", 700, seed=8), out / "query_other_hand.jpg")
    save(render("Quist", "Brush Script.ttf", 900, seed=9), out / "query_other_name.jpg")
    save(render(name, "SnellRoundhand.ttc", 900, seed=1, rotate=-2.0), out / "ref1.heic")
    big = render(name, "SnellRoundhand.ttc", 1800, seed=1, w=8064, h=6048, rotate=-2.0)
    save(big, out / "ref1_48mp.jpg")
    blank = Image.new("RGB", (4032, 3024), (205, 190, 160))
    save(blank, out / "blank.jpg")
    # Ink touching the frame: crop the reference so the text runs off the right edge.
    cut = render(name, "SnellRoundhand.ttc", 900, seed=1, rotate=-2.0).crop((0, 0, 2600, 3024))
    save(cut, out / "cut_off.jpg")
    for p in sorted(out.iterdir()):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
