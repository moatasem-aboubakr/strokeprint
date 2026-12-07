from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image
from PIL.ExifTags import Base

from strokeprint.preprocess import CANVAS, NoSignature, decode, preprocess

# Stroke width in pixels of the synthetic pen.
WIDTH = 10
# Ink reflectance per RGB channel.
BLACK = (0.08, 0.08, 0.08)
BLUE = (0.12, 0.2, 0.65)
# Tungsten-like light: red kept, green and blue attenuated.
WARM = (1.0, 0.85, 0.6)
NEUTRAL = (1.0, 1.0, 1.0)
# A signature that fills 1200 x 400 px, centred on a page with a 150 px margin.
WIDE_BOX = (150, 150, 1350, 550)
WIDE_PAGE = (700, 1500)


def _signature(page, box, dot=False):
    """Ink coverage in [0, 1]: two loops, a wave and an underline whose centre lines fill box.

    The dot, one stroke width across, sits 1.5 stroke widths (edge to edge) above the
    underline, inside the box, so adding it does not change the ink box.
    """
    x0, y0, x1, y1 = box

    def at(u, v):
        # cv2 drawing with shift=4 takes coordinates in sixteenths of a pixel.
        return round((x0 + u * (x1 - x0)) * 16), round((y0 + v * (y1 - y0)) * 16)

    def axes(u, v):
        return round(u * (x1 - x0) * 16), round(v * (y1 - y0) * 16)

    cover = np.zeros(page, np.uint8)
    line = cv2.LINE_AA
    s = np.linspace(0.0, 1.0, 400)
    wave = np.array([at(0.25 + 0.7 * t, 0.45 - 0.3 * np.sin(4 * np.pi * t)) for t in s], np.int32)
    underline = np.array([at(0.0, 1.0), at(1.0, 0.9)], np.int32)
    cv2.polylines(cover, [wave, underline], False, 255, WIDTH, line, 4)
    cv2.ellipse(cover, at(0.12, 0.45), axes(0.1, 0.45), 0, 0, 360, 255, WIDTH, line, 4)
    cv2.ellipse(cover, at(0.62, 0.4), axes(0.06, 0.3), 20, 0, 360, 255, WIDTH, line, 4)
    if dot:
        # The underline falls from v = 1.0 to v = 0.9, so at u = 0.05 it is at v = 0.995.
        x, y = at(0.05, 0.995)
        gap = (WIDTH / 2 + 1.5 * WIDTH + WIDTH / 2) * 16
        cv2.circle(cover, (x, round(y - gap)), WIDTH * 8, 255, -1, line, 4)
    return cover.astype(np.float32) / 255


def _photo(cover, paper=250.0, ink=BLACK, cast=NEUTRAL, noise=0.0, gradient=0.0):
    """RGB uint8 render: light times reflectance, then sensor noise.

    gradient is the fraction by which the light falls from the top-left to the bottom-right
    corner, following a smooth cosine ramp.
    """
    h, w = cover.shape
    reflectance = 1.0 - cover[..., None] * (1.0 - np.asarray(ink, np.float32))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (xx / w + yy / h) / 2)
    light = paper * (1.0 - gradient * ramp)
    rgb = reflectance * light[..., None] * np.asarray(cast, np.float32)
    rgb += np.random.default_rng(0).normal(0.0, noise, rgb.shape)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _phone(cover):
    return _photo(cover, paper=180.0, cast=WARM, noise=4.0, gradient=0.3)


def _ink(rgb):
    return preprocess(rgb).image > 0


def _encode(rgb, fmt, orientation=None):
    buffer = BytesIO()
    image = Image.fromarray(np.ascontiguousarray(rgb))
    if orientation is None:
        image.save(buffer, fmt, quality=95)
    else:
        exif = Image.Exif()
        exif[Base.Orientation] = orientation
        image.save(buffer, fmt, quality=95, exif=exif.tobytes())
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "HEIF"])
def test_decode_applies_exif_orientation(fmt):
    upright = _photo(_signature((320, 640), (40, 40, 600, 280)), ink=BLUE)
    # Orientation 6 means the viewer turns the stored pixels 90 degrees clockwise, so an
    # iPhone held upright stores the scene turned 90 degrees anticlockwise.
    rotated = _encode(np.rot90(upright, 1), fmt, orientation=6)
    plain = decode(_encode(upright, fmt))
    turned = decode(rotated)
    assert turned.shape == plain.shape == upright.shape
    assert np.abs(turned.astype(int) - plain).mean() < 2.0


def test_background_is_exactly_zero_on_a_phone_photo():
    cover = _signature(WIDE_PAGE, WIDE_BOX, dot=True)
    clean = _ink(_photo(cover))
    phone = preprocess(_phone(cover)).image
    near = cv2.dilate(clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    assert np.count_nonzero(phone) > 0.5 * np.count_nonzero(clean)
    assert np.count_nonzero(phone[near == 0]) == 0


@pytest.mark.parametrize(
    ("page", "box"),
    [
        (WIDE_PAGE, WIDE_BOX),
        ((1100, 600), (100, 100, 500, 1000)),
        ((800, 800), (100, 100, 700, 700)),
    ],
    ids=["wide", "tall", "square"],
)
def test_ink_is_not_clipped_by_the_canvas(page, box):
    ink = _ink(_phone(_signature(page, box)))
    rows, cols = np.nonzero(ink)
    assert rows.min() >= 1 and rows.max() <= CANVAS[0] - 2
    assert cols.min() >= 1 and cols.max() <= CANVAS[1] - 2


@pytest.mark.parametrize(
    "rgb",
    [
        np.full((600, 900, 3), 255, np.uint8),
        np.full((600, 900, 3), 128, np.uint8),
        _photo(np.zeros((600, 900), np.float32), paper=180.0, noise=4.0),
        _phone(np.zeros((600, 900), np.float32)),
    ],
    ids=["blank", "grey", "sensor-noise", "phone-noise"],
)
def test_page_without_ink_raises_no_signature(rgb):
    with pytest.raises(NoSignature):
        preprocess(rgb)


# The fit rounds the resized ink box to whole canvas pixels, so one noise pixel that widens
# the box can squeeze or move the canonical strokes, about 5 px wide, by a pixel; with other
# noise seeds that alone drops the paper-level IoU from 0.99 to 0.83. IoU is therefore
# taken at the best shift of at most one pixel. Removing the small loop from this
# signature gives 0.84 at the best shift, so 0.85 fails when a loop is lost.
MIN_IOU = 0.85


def _iou(a, b):
    def overlap(dy, dx):
        moved = np.roll(b, (dy, dx), axis=(0, 1))
        return np.count_nonzero(a & moved) / np.count_nonzero(a | moved)

    return max(overlap(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))


def test_paper_level_does_not_change_the_canonical_image():
    cover = _signature(WIDE_PAGE, WIDE_BOX)
    white = _ink(_photo(cover, paper=250.0))
    grey = _ink(_photo(cover, paper=150.0, noise=4.0))
    assert _iou(white, grey) >= MIN_IOU


def test_margin_around_the_signature_does_not_change_the_canonical_image():
    def framed(margin):
        size = (400 + 2 * margin, 1200 + 2 * margin)
        box = (margin, margin, margin + 1200, margin + 400)
        return _ink(_phone(_signature(size, box)))

    assert _iou(framed(3 * WIDTH), framed(15 * WIDTH)) >= MIN_IOU


def test_resolution_does_not_change_the_canonical_image():
    full = _phone(_signature(WIDE_PAGE, WIDE_BOX))
    half = cv2.resize(full, (full.shape[1] // 2, full.shape[0] // 2), interpolation=cv2.INTER_AREA)
    assert _iou(_ink(full), _ink(half)) >= MIN_IOU


def test_colour_cast_does_not_change_the_canonical_image():
    cover = _signature(WIDE_PAGE, WIDE_BOX)
    neutral = _ink(_photo(cover, ink=BLUE, noise=4.0))
    warm = _ink(_photo(cover, ink=BLUE, cast=WARM, noise=4.0))
    assert _iou(neutral, warm) >= MIN_IOU


def test_dot_one_stroke_wide_survives():
    without = _ink(_phone(_signature(WIDE_PAGE, WIDE_BOX)))
    canonical = preprocess(_phone(_signature(WIDE_PAGE, WIDE_BOX, dot=True)))
    with_dot = canonical.image > 0
    count_without, _ = cv2.connectedComponents(without.astype(np.uint8), connectivity=8)
    count_with, labels = cv2.connectedComponents(with_dot.astype(np.uint8), connectivity=8)
    assert count_with == count_without + 1
    areas = np.bincount(labels[with_dot])[1:]
    dot_width = WIDTH * canonical.measurements["canvas_scale"]
    assert areas.min() >= 0.5 * np.pi / 4 * dot_width**2


def test_preprocess_is_deterministic():
    rgb = _phone(_signature(WIDE_PAGE, WIDE_BOX, dot=True))
    first, second = preprocess(rgb), preprocess(rgb)
    assert first.image.tobytes() == second.image.tobytes()
    assert first.measurements == second.measurements
