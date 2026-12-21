"""Canonical images and their preprocessing identity."""

import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from strokeprint import preprocess as pre

CACHE = Path("data/cache")
CACHE_WORKERS = 8


def preprocess_hash() -> str:
    return hashlib.sha256(Path(pre.__file__).read_bytes()).hexdigest()[:16]


def cache_dir(canvas: tuple[int, int]) -> Path:
    return CACHE / f"{canvas[0]}x{canvas[1]}"


def _cache_one(args):
    path, sha, canvas = args
    out = cache_dir(canvas) / f"{sha}.png"
    rgb = pre.decode(Path(path))
    record = {"raw_height": rgb.shape[0], "raw_width": rgb.shape[1]}
    try:
        canonical = pre.preprocess(rgb, canvas)
    except pre.NoSignature as error:
        return sha, {**record, "failed": str(error)}
    if not cv2.imwrite(str(out), canonical.image):
        raise OSError(f"Cannot write cache image {out}")
    return sha, {**record, **canonical.measurements}


def build_cache(rows: list[dict], canvas: tuple[int, int]) -> dict:
    cache_dir(canvas).mkdir(parents=True, exist_ok=True)
    index_path = cache_dir(canvas) / "index.json"
    # A failed rebuild must not leave a valid index pointing at a mix of two versions.
    index_path.unlink(missing_ok=True)
    _checked.discard(canvas)
    jobs = sorted({(r["path"], r["sha256"], canvas) for r in rows}, key=lambda j: j[1])
    with Pool(CACHE_WORKERS) as pool:
        records = dict(pool.imap_unordered(_cache_one, jobs, chunksize=16))
    index = {"preprocess": preprocess_hash(), "canvas": list(canvas), "images": records}
    index_path.write_text(json.dumps(index))
    return index


def load_cache_index(canvas: tuple[int, int] = pre.CANVAS) -> dict:
    index = json.loads((cache_dir(canvas) / "index.json").read_text())
    if index["preprocess"] != preprocess_hash():
        raise RuntimeError(
            f"{cache_dir(canvas)} was built by a different preprocess.py; rebuild it with "
            "python -m strokeprint.data cache"
        )
    return index


_checked: set[tuple[int, int]] = set()


def cached_image(sha: str, canvas: tuple[int, int] = pre.CANVAS) -> np.ndarray:
    if canvas not in _checked:
        load_cache_index(canvas)
        _checked.add(canvas)
    path = cache_dir(canvas) / f"{sha}.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != canvas:
        raise OSError(f"Missing or invalid cache image {path}")
    return image
