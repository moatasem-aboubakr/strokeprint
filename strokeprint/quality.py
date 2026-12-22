"""Checks on the three references: is each photo usable, and do the three agree."""

import numpy as np

MESSAGES = {
    "no_signature": "{name} shows no signature. Photograph the signature on blank paper.",
    "cut_off": "{name} has ink touching its border. Keep the whole signature inside the frame "
    "and only paper around it.",
    "paper_edge": "{name} shows the edge of the paper. Move closer so that only paper shows "
    "around the signature.",
    "too_small": "{name} shows the signature too small. Move closer so it fills the frame.",
    "blurry": "{name} is blurry. Hold the phone still and retake it.",
    "faint": "{name} shows the ink too faintly. Find better light and retake it.",
}
# Width in canvas pixels of the strip along each side of the ink box that `outline` inspects:
# about the width of a pen stroke on the 224 x 448 canvas.
OUTLINE_BAND = 3


def outline(canonical: np.ndarray) -> float:
    """How completely ink runs along all four sides of the ink box: the smallest share of any
    side. A sheet photographed on a desk turns into its own outline (near 1); a signature
    touches its box at a few points."""
    ink = canonical > 0
    ys, xs = np.nonzero(ink)
    box = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    b = OUTLINE_BAND
    sides = (
        box[:b].any(axis=0),
        box[-b:].any(axis=0),
        box[:, :b].any(axis=1),
        box[:, -b:].any(axis=1),
    )
    return min(float(side.mean()) for side in sides)


def sharpness(measurements):
    """Avoid a second size penalty for crops enlarged onto the model canvas."""
    return measurements["sharpness"] * max(1.0, measurements.get("canvas_scale", 1.0))


def photo_problem(measurements: dict, limits: dict) -> str | None:
    """The first reason a photo is unusable, or None. Limits come from calibrate.py."""
    if measurements["touches_edge"]:
        return "cut_off"
    if measurements["outline"] > limits["max_outline"]:
        return "paper_edge"
    if measurements["box_long_side_px"] < limits["min_box_long_side_px"]:
        return "too_small"
    if sharpness(measurements) < limits["min_sharpness"]:
        return "blurry"
    if measurements["contrast_to_noise"] < limits["min_contrast_to_noise"]:
        return "faint"
    return None


def agreement(references: np.ndarray, limit: float, copy_limit: float) -> tuple | None:
    """None when the three references agree. Otherwise what is wrong and which to retake:
    ("copy", [j]) when references i < j are more alike than two different signings of one
    writer ever were in calibration, most likely one signing photographed twice; ("outlier", [i]) when one reference
    disagrees with two that agree; ("all", [0, 1, 2]) when no two agree."""
    sim = references @ references.T
    pairs = [(0, 1), (0, 2), (1, 2)]
    for a, b in pairs:
        if sim[a, b] > copy_limit:
            return "copy", [b]
    if all(sim[a, b] >= limit for a, b in pairs):
        return None
    mean_to_others = [(sim[i].sum() - sim[i, i]) / 2 for i in range(3)]
    worst = int(np.argmin(mean_to_others))
    a, b = [i for i in range(3) if i != worst]
    return ("outlier", [worst]) if sim[a, b] >= limit else ("all", [0, 1, 2])
