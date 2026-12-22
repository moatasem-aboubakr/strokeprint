"""Write every threshold the app uses, from validation writers, into weights/thresholds.json."""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from strokeprint import data, evaluate, quality
from strokeprint.cache import cached_image, load_cache_index, preprocess_hash
from strokeprint.evaluate import GENUINE_REJECT, group_weights
from strokeprint.metrics import BOOTSTRAP, weighted_quantile
from strokeprint.model import load
from strokeprint.verify import THRESHOLDS, WEIGHTS, file_hash

AGREEMENT_PASS = 0.95


def bootstrap_threshold(scores, writers, groups, far: float) -> float:
    """Lowest threshold whose 95th-percentile skilled acceptance over writer resamples is at
    most far, so the target holds with margin for which writers happened to be drawn."""
    # Preserve equal collection weights in every replicate. Resample complete
    # writers within each collection, not individual (correlated) reference draws.
    rng = np.random.default_rng(0)
    chunks = []
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        names, owner = np.unique(writers[idx], return_inverse=True)
        n = len(names)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP)
        denom = counts @ np.bincount(owner)
        chunks.append((idx, owner, counts, denom))

    def upper(t):
        rates = []
        for idx, owner, counts, denom in chunks:
            accepts = np.bincount(owner, weights=scores[idx] >= t, minlength=counts.shape[1])
            rates.append((counts @ accepts) / denom)
        return np.percentile(np.mean(rates, axis=0), 95)

    candidates = np.unique(scores.astype(float))
    lo, hi = 0, len(candidates)
    while lo < hi:
        mid = (lo + hi) // 2
        if upper(candidates[mid]) <= far + 1e-12:
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo] if lo < len(candidates) else np.nextafter(candidates[-1], np.inf))


def decision_point(kept):
    genuine, targeted = kept["kind"] == "genuine", kept["kind"] == "skilled"
    scores = kept["score"]
    known = targeted & (kept["group"] != "arabic")
    t_accept = max(
        bootstrap_threshold(scores[m], kept["writer"][m], kept["group"][m], evaluate.SELECTION_FAR)
        for m in (targeted, known)
        if m.any()
    )
    t_reject = weighted_quantile(
        scores[genuine], group_weights(kept["group"][genuine]), GENUINE_REJECT
    )
    if not np.isfinite([t_accept, t_reject]).all() or t_reject >= t_accept:
        raise ValueError("Check calibration data and split assignments")
    return {"t_accept": t_accept, "t_reject": t_reject}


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


def forgery_direction(net, device, rows, splits):
    """Mean genuine minus imitation embedding, with four examples per class per writer."""
    from strokeprint.train import WriterBatches

    train = [r for r in rows if splits[r["writer"]] == "train" and r["kind"] != "opposite_hand"]
    sampler = WriterBatches(train, 4, 4, 1, 0)
    rng = random.Random(0)
    shas = []
    for members in sampler.by_group.values():
        for g, f in members.values():
            if len(f) >= 4:
                shas.extend(train[i]["sha256"] for i in rng.sample(g, 4) + rng.sample(f, 4))
    vectors = evaluate.embed(net, shas, net.canvas, device).reshape(-1, 8, 256)
    direction = (vectors[:, :4] - vectors[:, 4:]).reshape(-1, 256).mean(0)
    return direction / max(np.linalg.norm(direction), 1e-8)


def select_score(table, embeddings, direction):
    # Subtract the mean reference projection so a writer offset cannot act as evidence.
    projection = np.zeros(max(embeddings) + 1)
    for i, x in embeddings.items():
        projection[i] = x @ direction
    difference = projection[table["query"]] - projection[table["refs"]].mean(1)
    sim = table["similarities"].astype(float)
    mean = sim.mean(1)
    rules = {
        "one": sim[:, 0],
        "mean": mean,
        "max": sim.max(1),
        "median": np.median(sim, 1),
        "centroid": mean / np.sqrt((1 + 2 * table["agreement"]) / 3),
        "adaptive": np.average(sim, axis=1, weights=np.exp(5 * sim)) - 0.5 * table["agreement"],
    }
    grid = (0.0, 0.05, 0.1, 0.2, 0.4)
    rules.update({str(a): table["score"] + a * difference for a in grid})
    study = {k: evaluate.selection({**table, "score": s}) for k, s in rules.items()}
    best = max(grid, key=lambda a: study[str(a)]["selection_gar_at_1pct"])
    return (direction * best).tolist(), study, best


def photo_limits(rows, trials, measured):
    """One intake rule across datasets. Bound clean lower-tail losses in each collection."""
    by_source = defaultdict(list)
    for trial in trials.values():
        for i in trial["genuine"]:
            r = rows[i]
            record = measured[r["sha256"]]
            if not record["touches_edge"]:
                by_source[r["dataset"]].append(record | {"sharpness": quality.sharpness(record)})
    return {
        "min_" + key: min(
            float(np.percentile([r[key] for r in group], 5)) for group in by_source.values()
        )
        for key in ("box_long_side_px", "sharpness", "contrast_to_noise")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("runs/episode/best.pth"))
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
    if any((args.out / f).exists() for f in ("evaluation.json", "evaluation.lock")):
        parser.error("Choose a new --out directory to preserve the evaluated bundle.")
    rows, splits = data.preflight()
    inputs = data.input_hashes()
    net = load(args.weights, device, inputs)
    trials, embeddings = evaluate.trial_embeddings(net, net.canvas, device, "val")
    table = evaluate.score_trials(embeddings, trials)
    direction = forgery_direction(net, device, rows, splits)
    correction, study, alpha = select_score(table, embeddings, direction)
    table = evaluate.score_trials(embeddings, trials, correction)
    print(study, alpha, flush=True)

    _, first = np.unique(table["triple"], return_index=True)
    limit = weighted_quantile(
        table["min_pair"][first], group_weights(table["group"][first]), 1 - AGREEMENT_PASS
    )
    copies = copy_limit(embeddings, trials)
    gates = {"agreement_limit": limit, "copy_limit": copies}
    passing = evaluate.reference_filter(table, gates)
    kept = {k: v[passing] for k, v in table.items()}
    point = decision_point(kept)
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
    limits = photo_limits(rows, trials, measured) | {"max_outline": max_outline}
    intake = evaluate.mark_intake(table, rows, {"photo_limits": limits, **gates})
    usable = passing & table["intake"] & table["enrolled"] & ~table["repeated"]
    usable_table = {k: v[usable] for k, v in table.items()}
    # Screening can select a harder population. Maintain the target in both populations.
    point["t_accept"] = max(point["t_accept"], decision_point(usable_table)["t_accept"])
    if args.weights.resolve() != weights.resolve():
        shutil.copyfile(args.weights, weights)
    settings = {
        "weights_hash": file_hash(weights),
        "preprocess_hash": preprocess_hash(),
        "inputs": inputs,
        "device": device,
        **gates,
        "photo_limits": limits,
        "validation_intake": intake,
        "validation_after_intake": evaluate.outcomes(usable_table, point),
        "validation_pipeline": evaluate.end_to_end(table, passing, point),
        "thresholds": point,
        "validation": evaluate.outcomes(kept, point),
        "target_far": evaluate.SELECTION_FAR,
        "selection": evaluate.selection(table),
        "correction": correction,
        "alpha": alpha,
        "scoring_study": study,
    }
    thresholds.write_text(json.dumps(settings, indent=2))
    print(thresholds.read_text())


if __name__ == "__main__":
    main()
