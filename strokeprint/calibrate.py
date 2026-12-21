"""Write every threshold the app uses, from validation writers, into weights/thresholds.json."""

import argparse
import itertools
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from strokeprint import data, evaluate, quality
from strokeprint.cache import cached_image, load_cache_index, preprocess_hash
from strokeprint.evaluate import (
    BETAS,
    FAR_TARGETS,
    GENUINE_REJECT,
    REPORTED_FAR,
    RULES,
    SELECTION_FAR,
    group_weights,
    operating_point,
    rule_scores,
    shared_operating_point,
)
from strokeprint.metrics import BOOTSTRAP, bootstrap, paired_bootstrap, weighted_quantile
from strokeprint.model import DEVICE, load
from strokeprint.preprocess import NoSignature, decode, preprocess
from strokeprint.verify import THRESHOLDS, WEIGHTS, file_hash, score_query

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
    candidates = np.unique(scores[scores >= np.quantile(scores, 1 - 6 * far)])
    rng = np.random.default_rng(0)
    accepted = np.empty((BOOTSTRAP, len(candidates)))
    above = scores[:, None] >= candidates[None, :]
    for b in range(BOOTSTRAP):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)[writer_of_row]
        w = base * counts
        accepted[b] = (w @ above) / w.sum()
    upper = np.percentile(accepted, 95, axis=0)
    passing = np.flatnonzero(upper <= far)
    return float(candidates[passing[0]]) if len(passing) else float(np.nextafter(scores.max(), 2))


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


def copy_limit(net, device, rows, trials) -> float:
    """The highest similarity between two different genuine signings of one validation writer.

    Copies of one image within a writer were removed from the data (data.within_writer_copies),
    so two references more alike than this are most likely one signing photographed twice.
    """
    highest = -1.0
    for t in trials.values():
        vectors = evaluate.embed(net, [rows[i]["sha256"] for i in t["genuine"]], net.canvas, device)
        sim = vectors @ vectors.T
        np.fill_diagonal(sim, -1.0)
        highest = max(highest, float(sim.max()))
    return highest


def photo_limits(net, device, rows, trials, t_accept, rule, beta) -> tuple:
    """For each degradation, the measurement value below which verification measurably
    worsens: genuine acceptance or skilled acceptance at t_accept leaves the clean value's
    writer-bootstrap interval, or no signature is found at all."""
    rng = np.random.default_rng(0)
    chosen = sorted(trials)[:: max(1, len(trials) // SWEEP_WRITERS)][:SWEEP_WRITERS]
    cases = []
    for w in chosen:
        t = trials[w]
        refs = t["references"][0]
        ref_emb = evaluate.embed(net, [rows[i]["sha256"] for i in refs], net.canvas, device)
        queries = [i for i in t["genuine"] if i not in refs][:6] + t["skilled"][:6]
        for i in queries:
            cases.append((w, ref_emb, decode(Path(rows[i]["path"])), rows[i]["kind"] == "genuine"))
    report, limits = {}, {}
    for kind, levels in SWEEPS.items():
        per_level = []
        for level in levels:
            kept, canon, measures = [], [], []
            for case in cases:
                try:
                    c = preprocess(degrade(case[2], kind, level, rng), net.canvas)
                except NoSignature:
                    continue
                kept.append(case)
                canon.append(c.image)
                measures.append(c.measurements[LIMIT_OF[kind]])
            entry = {"level": level, "images_with_ink": len(kept), "images": len(cases)}
            if len(kept) < len(cases) // 2:
                per_level.append(entry)
                continue
            tensor = torch.from_numpy(np.stack(canon)).float().div(255).unsqueeze(1)
            with torch.no_grad():
                q = net(tensor.to(device)).cpu().numpy()
            scores = np.array([score_query(c[1], q[k], rule, beta) for k, c in enumerate(kept)])
            accepted = scores >= t_accept
            genuine = np.array([c[3] for c in kept])
            writer_ids = np.array([c[0] for c in kept])
            entry |= {
                "median_measure": float(np.median(measures)),
                "low_measure": float(np.percentile(measures, 5)),
                "genuine_acceptance": bootstrap(
                    writer_ids[genuine], lambda r, a=accepted[genuine]: float(a[r].mean())
                ),
                "skilled_acceptance": bootstrap(
                    writer_ids[~genuine], lambda r, a=accepted[~genuine]: float(a[r].mean())
                ),
            }
            per_level.append(entry)
        clean = per_level[0]
        limit = None
        for previous, current in itertools.pairwise(per_level):
            lost = "median_measure" not in current
            worse = not lost and (
                current["genuine_acceptance"][0] < clean["genuine_acceptance"][1]
                or current["skilled_acceptance"][0] > clean["skilled_acceptance"][2]
            )
            # A photo as degraded as the first harmful level is refused. When ink stops being
            # found, the last level that still worked bounds what was shown to be safe.
            if worse:
                limit = current["median_measure"]
                break
            if lost:
                limit = previous["low_measure"]
                break
        if limit is None:
            limit = per_level[-1]["low_measure"]
        limits[LIMIT_NAME[kind]] = float(limit)
        report[kind] = per_level
    return limits, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    # Scores move slightly between devices, so thresholds hold only for the device that
    # calibrated them; a Linux server (Docker) runs on cpu and needs its own bundle.
    parser.add_argument("--device", choices=("mps", "cpu"), default=DEVICE)
    parser.add_argument("--out", type=Path, default=WEIGHTS.parent)
    args = parser.parse_args()
    device = args.device
    weights, thresholds = args.out / WEIGHTS.name, args.out / THRESHOLDS.name
    args.out.mkdir(exist_ok=True)
    if args.weights.resolve() != weights.resolve():
        shutil.copyfile(args.weights, weights)
    net = load(weights, device)
    rows = data.read_manifest()
    trials = {w: t for w, t in json.loads(data.TRIALS.read_text()).items() if t["split"] == "val"}
    table = evaluate.table_for(net, net.canvas, device, "val")

    draw_key = np.char.add(table["writer"].astype(str), table["draw"].astype(str))
    _, first = np.unique(draw_key, return_index=True)
    limit = weighted_quantile(
        table["min_pair"][first], group_weights(table["group"][first]), 1 - AGREEMENT_PASS
    )
    passing = table["min_pair"] >= limit
    kept = {k: v[passing] for k, v in table.items()}

    genuine, skilled = kept["kind"] == "genuine", kept["kind"] == "skilled"
    writers = kept["writer"]

    def gar_at_1pct(rule, beta):
        scores = rule_scores(kept, rule, beta)

        def stat(idx):
            sub = {k: v[idx] for k, v in kept.items()}
            return shared_operating_point(sub, scores[idx], SELECTION_FAR)["genuine_acceptance"]

        return stat

    candidates = {(r, b): gar_at_1pct(r, b) for r in RULES for b in BETAS}
    everything = np.arange(len(writers))
    values = {k: f(everything) for k, f in candidates.items()}
    best = max(values, key=values.get)
    # The plain mean is kept unless the best rule beats it beyond writer-bootstrap noise.
    difference = paired_bootstrap(writers, candidates[best], candidates[("mean", 0.0)])
    rule, beta = best if difference[1] > 0 else ("mean", 0.0)
    scores = rule_scores(kept, rule, beta)

    g_weights = group_weights(kept["group"][genuine])
    t_reject = weighted_quantile(scores[genuine], g_weights, GENUINE_REJECT)
    points = {}
    for far in REPORTED_FAR:
        t_accept = bootstrap_threshold(
            scores[skilled], writers[skilled], kept["group"][skilled], far
        )
        if t_reject >= t_accept:
            raise SystemExit(
                f"t_reject {t_reject:.4f} >= t_accept {t_accept:.4f} at {far}: that implies a "
                "pooled skilled EER of at most 2%, below any published result: a leak or a bug."
            )
        points[str(far)] = operating_point(kept, scores, t_accept, t_reject)
    # The app uses the candidate point with the most correct answers minus wrong ones, genuine
    # and skilled queries weighted equally; Not sure counts as neither (docs/model.md).
    net_correct = {
        str(far): points[str(far)]["genuine_outcomes"]["same"]
        - points[str(far)]["genuine_outcomes"]["different"]
        + points[str(far)]["skilled_outcomes"]["different"]
        - points[str(far)]["skilled_outcomes"]["same"]
        for far in FAR_TARGETS
    }
    chosen_far = max(net_correct, key=net_correct.get)
    # The largest outline of any validation image that the app would check for it (images with
    # ink at their edge are refused first): a photo whose ink lines its box more completely
    # shows the edge of the sheet, not a signature.
    measured = load_cache_index(net.canvas)["images"]
    shown = {i for t in trials.values() for k in ("genuine", "skilled", "random") for i in t[k]}
    outlines = {
        rows[i]["sha256"]: quality.outline(cached_image(rows[i]["sha256"], net.canvas))
        for i in shown
        if not measured[rows[i]["sha256"]]["touches_edge"]
    }
    widest = max(outlines, key=outlines.get)
    max_outline = outlines[widest]
    copies = copy_limit(net, device, rows, trials)
    limits, sweep = photo_limits(
        net, device, rows, trials, points[chosen_far]["t_accept"], rule, beta
    )
    agreement_check = {
        "limit": limit,
        "genuine_triples_passing": float(np.mean(table["min_pair"][first] >= limit)),
        "genuine_triples_passing_equal_weight": float(
            np.average(
                table["min_pair"][first] >= limit, weights=group_weights(table["group"][first])
            )
        ),
    }
    settings = {
        "weights_hash": file_hash(weights),
        "preprocess_hash": preprocess_hash(),
        "device": device,
        "rule": rule,
        "beta": beta,
        "agreement_limit": limit,
        "copy_limit": copies,
        "photo_limits": limits | {"max_outline": max_outline},
        "chosen_far": chosen_far,
        "operating_points": {
            k: {"t_accept": v["t_accept"], "t_reject": v["t_reject"]} for k, v in points.items()
        },
    }
    thresholds.write_text(json.dumps(settings, indent=1))
    output = data.RESULTS / "calibration"
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": settings,
        "source_checkpoint": str(args.weights),
        "rules_gar_at_shared_1pct_on_passing_triples": {
            f"{r} beta={b}": v for (r, b), v in values.items()
        },
        "best_vs_mean_paired_difference": difference,
        "net_correct_per_operating_point": net_correct,
        "agreement": agreement_check,
        "max_outline_image": widest,
        "operating_points": points,
        "photo_sweeps": sweep,
    }
    default = args.out.resolve() == WEIGHTS.parent.resolve()
    name = "calibration.json" if default else f"calibration_{args.out.name}.json"
    (output / name).write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
