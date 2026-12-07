"""Turn any signature image, flatbed scan or phone photo, into the model's canonical input.

This is the only place that crops, resizes or normalises signature images. Training,
evaluation, calibration and the app all call `preprocess`.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()

CANVAS = (224, 448)
# Phone photos arrive at 12-48 MP; 2000 px on the long side keeps pen strokes several
# pixels wide while bounding the cost of the morphology below.
MAX_SIDE = 2000
# The paper estimate is a grey closing on a copy whose long side is this many pixels.
PAPER_SIDE = 400
# Closing kernel as a fraction of the long side: wider than pen strokes and loops, narrower
# than a shadow edge.
PAPER_KERNEL = 0.06
# Below this darkness a pixel is paper whatever Otsu says. After flattening, paper noise
# on scans and phone photos stays under about 0.06, so the floor only matters on images
# with almost no ink, where Otsu would split the noise.
INK_FLOOR = 0.12
# Ink must exceed the paper level by this many noise standard deviations (strong), and faint
# stroke parts joined to it by this many (weak); for Gaussian noise these are false-alarm
# rates of about 1e-15 and 3e-7 per pixel.
NOISE_STRONG = 8.0
NOISE_WEAK = 5.0
# Specks smaller than this many squared stroke widths are dropped. A pen dot one stroke
# wide covers about 0.8 squared stroke widths, so dots survive.
SPECK_AREA = 0.3
# Small components farther than this many stroke widths from the main ink are dropped.
STRAY_DISTANCE = 4.0
STRAY_AREA = 3.0
# The search for stray marks reaches at most STRAY_DISTANCE times this stroke width. No image
# in the six datasets has strokes wider than 21.3 px after shrinking (results/audit.json), so
# none of them is affected; without a cap, an upload of thick bars made the dilation below run
# for over a minute.
MAX_STRAY_WIDTH = 22.0
MARGIN = 0.03


class NoSignature(ValueError):
    """Raised when no ink can be found in the image."""


@dataclass
class Canonical:
    image: np.ndarray
    measurements: dict


def decode(data: bytes | Path) -> np.ndarray:
    """Decode JPEG, PNG, TIFF or HEIC bytes or a file into an upright RGB uint8 array."""
    source = BytesIO(data) if isinstance(data, bytes) else data
    with Image.open(source) as image:
        # Phone photos store their rotation in EXIF; without this, signatures come out sideways.
        image = ImageOps.exif_transpose(image)
        # Dropping the alpha channel would turn a transparent background black; put it on white
        # paper instead. (The 145 RGBA images in the datasets are fully opaque.)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image.convert("RGBA"))
        return np.asarray(image.convert("RGB"))


def _shrink(rgb: np.ndarray, max_side: int) -> np.ndarray:
    scale = max_side / max(rgb.shape[:2])
    if scale >= 1:
        return rgb
    # At least one pixel: an image thousands of times wider than tall would round to none.
    size = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def _paper(channel: np.ndarray) -> np.ndarray:
    """Estimate paper brightness at every pixel: a grey closing removes the dark ink."""
    h, w = channel.shape
    scale = PAPER_SIDE / max(h, w)
    small = cv2.resize(
        channel, (max(1, round(w * scale)), max(1, round(h * scale))), cv2.INTER_AREA
    )
    k = max(3, int(PAPER_KERNEL * PAPER_SIDE) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    closed = cv2.GaussianBlur(closed, (0, 0), k / 4)
    return cv2.resize(closed, (w, h), interpolation=cv2.INTER_LINEAR)


def _darkness(rgb: np.ndarray) -> np.ndarray:
    """Per-channel flattening, then the darkest channel: 0 is paper, 1 is black ink."""
    flat = []
    for c in range(3):
        channel = rgb[:, :, c].astype(np.float32)
        flat.append(channel / np.maximum(_paper(channel), 1.0))
    return np.clip(1.0 - np.minimum.reduce(flat), 0.0, 1.0)


def _ink_mask(darkness: np.ndarray) -> np.ndarray:
    d8 = np.round(darkness * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Paper covers most of the image, so the median and the median absolute deviation of the
    # darkness describe the paper and its noise. Ink must stand clear of that noise.
    paper = float(np.median(darkness))
    noise = 1.4826 * float(np.median(np.abs(darkness - paper)))
    strong = max(otsu / 255.0, INK_FLOOR, paper + NOISE_STRONG * noise)
    # Hysteresis: faint parts of a stroke are kept when they touch confidently dark ink.
    weak = (darkness > max(strong / 2, paper + NOISE_WEAK * noise)).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    has_strong = np.bincount(labels[darkness > strong], minlength=n) > 0
    has_strong[0] = False
    return has_strong[labels]


def _stroke_width(mask: np.ndarray) -> float:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    # For a stroke of width w the distance transform averages about w/4 over its pixels.
    return max(1.0, 4.0 * float(dist[mask].mean()))


def _clean(mask: np.ndarray, width: float) -> tuple[np.ndarray, int]:
    """Drop specks and small stray marks, relative to this image's own stroke width."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= SPECK_AREA * width**2
    keep[0] = False
    large = keep & (areas >= STRAY_AREA * width**2)
    if large.any():
        reach = 2 * STRAY_DISTANCE * min(width, MAX_STRAY_WIDTH)
        near = cv2.dilate(
            large[labels].astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(reach) | 1,) * 2),
        )
        touching = np.bincount(labels[near > 0], minlength=n) > 0
        keep &= large | touching
    return keep[labels], int(n - 1 - keep[1:].sum())


def _fit(ink: np.ndarray, canvas: tuple[int, int]) -> np.ndarray:
    ch, cw = canvas
    inner_h, inner_w = round(ch * (1 - 2 * MARGIN)), round(cw * (1 - 2 * MARGIN))
    h, w = ink.shape
    scale = min(inner_h / h, inner_w / w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(ink, size, interpolation=interpolation)
    out = np.zeros(canvas, dtype=np.float32)
    top, left = (ch - size[1]) // 2, (cw - size[0]) // 2
    out[top : top + size[1], left : left + size[0]] = resized
    return out


def preprocess(rgb: np.ndarray, canvas: tuple[int, int] = CANVAS) -> Canonical:
    """Canonical image (uint8, ink bright on exactly zero background) plus measurements."""
    rgb = _shrink(rgb, MAX_SIDE)
    darkness = _darkness(rgb)
    mask = _ink_mask(darkness)
    if not mask.any():
        raise NoSignature("no ink found")
    width = _stroke_width(mask)
    mask, removed = _clean(mask, width)
    if not mask.any():
        raise NoSignature("no ink found")

    ys, xs = np.nonzero(mask)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = mask.shape
    ink_values = darkness[mask]
    level = float(np.percentile(ink_values, 95))
    # The canonical image is the ink mask, not the ink's grey level: in the public datasets
    # mean ink grey separated genuine from forged by pen and scanner (docs/experiments.md, Data),
    # and in phone photos it follows the lighting. Area resampling keeps the edges smooth.
    box = mask[top:bottom, left:right].astype(np.float32)
    canonical = _fit(box, canvas)
    scale = canonical.shape[1] * (1 - 2 * MARGIN) / max(box.shape[1], 1)
    scale = min(scale, canvas[0] * (1 - 2 * MARGIN) / max(box.shape[0], 1))

    paper = darkness[~mask]
    grad = cv2.magnitude(
        cv2.Sobel(darkness, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(darkness, cv2.CV_32F, 0, 1, ksize=3),
    )
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    measurements = {
        "touches_edge": bool(top == 0 or left == 0 or bottom == h or right == w),
        "box_long_side_px": int(max(bottom - top, right - left)),
        "canvas_scale": float(scale),
        "stroke_width_canvas_px": float(width * scale),
        "ink_fraction": float(mask.mean()),
        "contrast_to_noise": float(np.median(ink_values) / max(float(paper.std()), 1e-3)),
        # Mean darkness gradient on the ink boundary per canvas pixel, relative to ink level:
        # blur spreads the edge over more pixels and lowers it.
        "sharpness": float(grad[edge].mean() / max(level, 1e-3) / max(scale, 1e-3)),
        "specks_removed": removed,
    }
    return Canonical(np.round(canonical * 255).astype(np.uint8), measurements)
