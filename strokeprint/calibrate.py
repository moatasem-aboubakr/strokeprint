"""Write every threshold the app uses, from validation writers, into weights/thresholds.json."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

from strokeprint import data, evaluate, quality
from strokeprint.cache import cached_image, load_cache_index, preprocess_hash
from strokeprint.evaluate import GENUINE_REJECT, group_weights
from strokeprint.metrics import BOOTSTRAP, bootstrap, weighted_quantile
from strokeprint.model import load
from strokeprint.preprocess import NoSignature, decode, preprocess
from strokeprint.verify import THRESHOLDS, WEIGHTS, file_hash, scores

AGREEMENT_PASS = 0.95
# Degradations swept to derive the photo limits, mildest first, on this many validation writers.
SWEEP_WRITERS = 30
SWEEPS = {
    "blur": [0.0, 1.5, 3.0, 5.0, 8.0],
    "shrink": [1.0, 0.4, 0.2, 0.12, 0.07],
    "low_light": [0.0, 0.5, 0.7, 0.85, 0.93],
}
LIMIT_OF = {"blur": "sharpness", "shrink": "box_long_side_px", "low_light": "contrast_to_noise"}
LIMIT_NAME = {
    "blur": "min_sharpness",
    "shrink": "min_box_long_side_px",
    "low_light": "min_contrast_to_noise",
}


def bootstrap_threshold(scores, writers, groups, far: float) -> float:
    """Lowest threshold whose 95th-percentile skilled acceptance over writer resamples is at
    most far, so the target holds with margin for which writers happened to be drawn."""
    _, writer_of_row = np.unique(writers, return_inverse=True)
    n = writer_of_row.max() + 1
    base = group_weights(groups)
    # Reverse cumulative weights avoid a dense trials-by-threshold matrix.
    order = np.argsort(scores)
    candidates, first = np.unique(scores[order], return_index=True)
    rng = np.random.default_rng(0)
    accepted = np.empty((BOOTSTRAP, len(candidates)))
    for b in range(BOOTSTRAP):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)[writer_of_row]
        weights = (base * counts)[order]
        accepted[b] = np.cumsum(weights[::-1])[::-1][first] / weights.sum()
    upper = np.percentile(accepted, 95, axis=0)
    passing = np.flatnonzero(upper <= far + 1e-12)
    return (
        float(candidates[passing[0]])
        if len(passing)
        else float(np.nextafter(float(scores.max()), np.inf))
    )


def degrade(rgb: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    if kind == "blur" and level > 0:
        return cv2.GaussianBlur(rgb, (0, 0), level)
    if kind == "shrink" and level < 1:
        size = (max(8, round(rgb.shape[1] * level)), max(8, round(rgb.shape[0] * level)))
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    if kind == "low_light" and level > 0:
        dark = rgb.astype(np.float32) * (1 - level)
        noisy = dark + rng.normal(0, 4.0, rgb.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    return rgb


def copy_limit(embeddings, trials) -> float:
    """The highest similarity between two different genuine signings of one validation writer.

    Copies of one image within a writer were removed from the data (data.within_writer_copies),
    so two references more alike than this are most likely one signing photographed twice.
    """
    highest = -1.0
    for t in trials.values():
        vectors = np.stack([embeddings[i] for i in t["genuine"]])
        sim = vectors @ vectors.T
        np.fill_diagonal(sim, -1.0)
        highest = max(highest, float(sim.max()))
    return highest


def degraded_photo(case, kind, level):
    i, _, _, _, rgb = case
    try:
        return preprocess(degrade(rgb, kind, level, np.random.default_rng(i)))
    except NoSignature:
        return None


def photo_limits(net, device, rows, trials, embeddings, t_accept, measured) -> dict:
    """Stop each sweep when the response leaves the clean writer-bootstrap interval."""
    chosen = sorted(trials)[:: max(1, len(trials) // SWEEP_WRITERS)][:SWEEP_WRITERS]
    cases = []
    for writer in chosen:
        trial = trials[writer]
        refs = trial["references"][0]
        reference = np.stack([embeddings[i] for i in refs])
        queries = [i for i in trial["genuine"] if i not in refs][:6] + trial["skilled"][:6]
        for i in queries:
            cases.append(
                (i, writer, reference, rows[i]["kind"] == "genuine", decode(Path(rows[i]["path"])))
            )

    clean = np.array([scores(ref, embeddings[i]) >= t_accept for i, _, ref, _, _ in cases])
    writers = np.array([case[1] for case in cases])
    genuine = np.array([case[3] for case in cases])
    _, low, _ = bootstrap(writers[genuine], lambda idx: clean[genuine][idx].mean())
    _, _, high = bootstrap(writers[~genuine], lambda idx: clean[~genuine][idx].mean())
    limits = {}
    for kind, levels in SWEEPS.items():
        key = LIMIT_OF[kind]
        baseline = [measured[rows[c[0]]["sha256"]][key] for c in cases]
        limit = np.percentile(baseline, 5)
        for level in levels[1:]:
            transform = partial(degraded_photo, kind=kind, level=level)
            with ThreadPoolExecutor(max_workers=4) as pool:
                photos = list(pool.map(transform, cases))
            kept = [i for i, p in enumerate(photos) if p is not None]
            valid = genuine[kept]
            if len(kept) < len(cases) // 2 or valid.all() or not valid.any():
                break
            masks = np.stack([photos[i].image for i in kept])
            tensor = torch.from_numpy(masks).float().div(255).unsqueeze(1)
            with torch.no_grad():
                vectors = torch.cat(
                    [net(batch.to(device)).cpu() for batch in tensor.split(64)]
                ).numpy()
            accepted = np.array(
                [scores(cases[i][2], v) >= t_accept for i, v in zip(kept, vectors, strict=True)]
            )
            measures = [photos[i].measurements[key] for i in kept]
            if accepted[valid].mean() < low or accepted[~valid].mean() > high:
                limit = np.median(measures)
                break
            limit = np.percentile(measures, 5)
        limits[LIMIT_NAME[kind]] = float(limit)
        print(kind, limits[LIMIT_NAME[kind]], flush=True)
    return limits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("runs/signature/best.pth"))
    # Scores move slightly between devices, so thresholds hold only for the device that
    # calibrated them; a Linux server (Docker) runs on cpu and needs its own bundle.
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    parser.add_argument("--out", type=Path, default=WEIGHTS.parent)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = args.device
    weights, thresholds = args.out / WEIGHTS.name, args.out / THRESHOLDS.name
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "evaluation.json").exists():
        parser.error("Choose a new --out directory to preserve the evaluated bundle.")
    inputs = data.input_hashes()
    net = load(args.weights, device, inputs)
    rows = data.read_manifest()
    trials, embeddings = evaluate.trial_embeddings(net, net.canvas, device, "val")
    table = evaluate.score_trials(embeddings, trials)

    _, first = np.unique(table["triple"], return_index=True)
    limit = weighted_quantile(
        table["min_pair"][first], group_weights(table["group"][first]), 1 - AGREEMENT_PASS
    )
    copies = copy_limit(embeddings, trials)
    gates = {"agreement_limit": limit, "copy_limit": copies}
    passing = evaluate.reference_filter(table, gates)
    kept = {k: v[passing] for k, v in table.items()}
    genuine, skilled = kept["kind"] == "genuine", kept["kind"] == "skilled"
    scores = kept["score"]
    far = 0.02
    t_accept = bootstrap_threshold(
        scores[skilled], kept["writer"][skilled], kept["group"][skilled], far
    )
    t_reject = weighted_quantile(
        scores[genuine], group_weights(kept["group"][genuine]), GENUINE_REJECT
    )
    if t_reject >= t_accept:
        raise ValueError("Crossed thresholds. Check the calibration data and split assignments.")
    point = {"t_accept": t_accept, "t_reject": t_reject}
    # The largest outline of any validation image that the app would check for it (images with
    # ink at their edge are refused first): a photo whose ink lines its box more completely
    # shows the edge of the sheet, not a signature.
    measured = load_cache_index(net.canvas)["images"]
    shown = {i for t in trials.values() for k in ("genuine", "skilled", "random") for i in t[k]}
    max_outline = max(
        quality.outline(cached_image(rows[i]["sha256"], net.canvas))
        for i in shown
        if not measured[rows[i]["sha256"]]["touches_edge"]
    )
    limits = photo_limits(net, device, rows, trials, embeddings, t_accept, measured)
    if args.weights.resolve() != weights.resolve():
        shutil.copyfile(args.weights, weights)
    settings = {
        "weights_hash": file_hash(weights),
        "preprocess_hash": preprocess_hash(),
        "inputs": inputs,
        "device": device,
        **gates,
        "photo_limits": limits | {"max_outline": max_outline},
        "thresholds": point,
        "validation": evaluate.outcomes(kept, point),
    }
    thresholds.write_text(json.dumps(settings, indent=2))
    print(thresholds.read_text())


if __name__ == "__main__":
    main()
