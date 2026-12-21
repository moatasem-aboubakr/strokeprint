"""Verification metrics and trial scoring. A higher score means more likely genuine; a query
is accepted when score >= threshold."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from strokeprint import data, verify
from strokeprint.cache import cached_image
from strokeprint.metrics import (
    acceptance,
    bootstrap,
    eer,
    three_outcomes,
    threshold_at_far,
)

SELECTION_FAR = 0.01
EMBED_BATCH = 128
GENUINE_REJECT = 0.02


@torch.no_grad()
def embed(net, shas: list[str], canvas, device: str) -> np.ndarray:
    net.eval()
    out = []
    for start in range(0, len(shas), EMBED_BATCH):
        images = np.stack([cached_image(s, canvas) for s in shas[start : start + EMBED_BATCH]])
        tensor = torch.from_numpy(images).float().div(255).unsqueeze(1).to(device)
        out.append(net(tensor).cpu().numpy())
    return np.concatenate(out)


def score_trials(embeddings: dict[int, np.ndarray], trials: dict) -> dict:
    """Reuse each embedding across reference draws. Never score a reference as a query."""
    table = defaultdict(list)
    for writer, t in trials.items():
        dataset = writer.split("/")[0]
        for draw, refs in enumerate(t["references"]):
            r = np.stack([embeddings[i] for i in refs])
            pairs = (r @ r.T)[np.triu_indices(len(refs), 1)]
            min_pair = float(pairs.min())
            queries = {
                "genuine": [i for i in t["genuine"] if i not in refs],
                "skilled": t["skilled"],
                "random": t["random"],
            }
            for kind, indices in queries.items():
                if not indices:
                    continue
                q = np.stack([embeddings[i] for i in indices])
                n = len(indices)
                table["writer"] += [writer] * n
                table["dataset"] += [dataset] * n
                table["group"] += [data.GROUP.get(dataset, dataset)] * n
                table["kind"] += [kind] * n
                table["triple"] += [f"{writer}:{draw}"] * n
                table["max_pair"] += [float(pairs.max())] * n
                table["min_pair"] += [min_pair] * n
                table["one_reference"] += list(q @ r[0])
                table["score"] += list(verify.scores(r, q))
    return {k: np.array(v) for k, v in table.items()}


def group_weights(groups: np.ndarray) -> np.ndarray:
    """Weights that give every dataset group equal total weight."""
    names, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse] / len(names)


def shared_operating_point(table: dict, scores: np.ndarray, far: float) -> dict:
    """One threshold for all datasets: equal-weight skilled-forgery acceptance at `far`.

    Genuine acceptance at that threshold is averaged with equal weight per dataset group.
    """
    skilled = table["kind"] == "skilled"
    genuine = table["kind"] == "genuine"
    threshold = threshold_at_far(scores[skilled], far, group_weights(table["group"][skilled]))
    gar = acceptance(scores[genuine], threshold, group_weights(table["group"][genuine]))
    return {"threshold": float(threshold), "genuine_acceptance": float(gar)}


def validation_report(net, canvas, device: str) -> dict:
    """Selection metric on validation writers: genuine acceptance at a shared 1% threshold."""
    table = table_for(net, canvas, device, "val")
    scores = table["score"]
    point = shared_operating_point(table, scores, SELECTION_FAR)
    skilled = table["kind"] == "skilled"
    genuine = table["kind"] == "genuine"
    return {
        "selection_gar_at_1pct": point["genuine_acceptance"],
        "pooled_eer_skilled": eer(scores[genuine], scores[skilled])[0],
    }


def trial_embeddings(net, canvas, device: str, split: str) -> tuple[dict, dict]:
    trials = {w: t for w, t in json.loads(data.TRIALS.read_text()).items() if t["split"] == split}
    rows = data.read_manifest()
    splits = json.loads(data.SPLITS.read_text())
    data.check_splits(rows, splits, [])
    if not trials:
        raise ValueError(f"No usable trials for {split}")
    for writer, trial in trials.items():
        if (
            splits.get(writer) != split
            or any(
                rows[i]["writer"] != writer or rows[i]["kind"] != "genuine"
                for i in trial["genuine"]
            )
            or any(
                rows[i]["writer"] != writer or rows[i]["kind"] not in data.SKILLED
                for i in trial["skilled"]
            )
            or any(
                rows[i]["writer"] == writer
                or splits[rows[i]["writer"]] != split
                or rows[i]["kind"] != "genuine"
                or rows[i]["dataset"] != writer.split("/")[0]
                for i in trial["random"]
            )
            or any(
                len(set(refs)) != data.REFERENCES or not set(refs) <= set(trial["genuine"])
                for refs in trial["references"]
            )
        ):
            raise ValueError(f"Stale trial for {writer}. Rebuild splits.")
    needed = sorted(
        {i for t in trials.values() for k in ("genuine", "skilled", "random") for i in t[k]}
    )
    vectors = embed(net, [rows[i]["sha256"] for i in needed], canvas, device)
    return trials, dict(zip(needed, vectors, strict=True))


def table_for(net, canvas, device: str, split: str) -> dict:
    trials, vectors = trial_embeddings(net, canvas, device, split)
    return score_trials(vectors, trials)


def reference_filter(table, settings):
    return (table["min_pair"] >= settings["agreement_limit"]) & (
        table["max_pair"] <= settings["copy_limit"]
    )


def outcomes(table, point):
    result = {}
    for kind in ("genuine", "skilled", "random"):
        here = table["kind"] == kind
        result[kind] = three_outcomes(
            table["score"][here], **point, weights=group_weights(table["group"][here])
        )
    return result


def summarize(table, settings):
    """Score discrimination on all draws, then apply the frozen enrollment and decision gates."""
    scores = table["score"]
    genuine = table["kind"] == "genuine"
    skilled = table["kind"] == "skilled"
    random = table["kind"] == "random"
    passing = reference_filter(table, settings)
    point = settings["thresholds"]
    result = {
        "writers": len(set(table["writer"])),
        "triples": len(set(table["triple"])),
        "passing": len(set(table["triple"][passing])),
        "eer_one": eer(table["one_reference"][genuine], table["one_reference"][skilled])[0],
        "eer_skilled": eer(scores[genuine], scores[skilled])[0],
        "eer_random": eer(scores[genuine], scores[random])[0],
    }
    # Resample entire writers, including every reference draw. Rates here are per trial.
    for kind, mask in (("genuine", genuine), ("skilled", skilled), ("random", random)):
        kept = mask & passing
        selected = scores[kept]
        if not len(selected):
            result[kind] = None
            continue
        accepted = selected >= point["t_accept"]
        result[kind] = {
            "trials": len(selected),
            "accepted": int(accepted.sum()),
            **three_outcomes(selected, **point),
            "same_ci": bootstrap(table["writer"][kept], lambda idx, a=accepted: a[idx].mean())[1:],
        }
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate the frozen bundle on both reserved splits."
    )
    parser.add_argument("--bundle", type=Path, default=Path("weights"))
    args = parser.parse_args()
    out = args.bundle / "evaluation.json"
    if out.exists():
        parser.error("This bundle already has an evaluation. Keep the test splits out of tuning.")
    verifier = verify.Verifier(args.bundle / "model.pth", args.bundle / "thresholds.json")
    if verifier.settings.get("inputs") != data.input_hashes():
        parser.error("Dataset or trial definitions differ from calibration.")
    report = {"weights_hash": verifier.settings["weights_hash"]}
    for split in ("test", "heldout"):
        table = table_for(verifier.net, verifier.net.canvas, verifier.device, split)
        summary = summarize(table, verifier.settings)
        if split == "test":
            summary["datasets"] = {
                name: summarize(
                    {k: v[table["dataset"] == name] for k, v in table.items()}, verifier.settings
                )
                for name in sorted(set(table["dataset"]))
            }
        report[split] = summary
    out.write_text(json.dumps(report, indent=2))
    print(out.read_text())


if __name__ == "__main__":
    main()
