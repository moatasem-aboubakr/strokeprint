"""Verification metrics and trial scoring. A higher score means more likely genuine; a query
is accepted when score >= threshold."""

import json
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from strokeprint import data

RULES = ("mean", "max", "min", "prototype")
# Operating points calibration chooses among for the app; 0.1% is reported as well.
FAR_TARGETS = (0.005, 0.01, 0.02)
REPORTED_FAR = (0.001, *FAR_TARGETS)
# Models, checkpoints and rules are compared on genuine acceptance at this shared skilled-forgery
# acceptance (docs/model.md, Evaluation), and normalisation strengths are tried from BETAS.
SELECTION_FAR = 0.01
BETAS = (0.0, 0.5, 1.0)
CONFIDENCE = 0.95
EMBED_BATCH = 128
BOOTSTRAP = 300
GENUINE_REJECT = 0.02


def eer(genuine: np.ndarray, forgery: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold, from a sweep over every distinct score."""
    thresholds = np.unique(np.concatenate([genuine, forgery]))
    frr = np.searchsorted(np.sort(genuine), thresholds, side="left") / len(genuine)
    far = (len(forgery) - np.searchsorted(np.sort(forgery), thresholds, side="left")) / len(forgery)
    best = np.argmin(np.abs(far - frr))
    return float((far[best] + frr[best]) / 2), float(thresholds[best])


def acceptance(scores: np.ndarray, threshold: float, weights: np.ndarray | None = None) -> float:
    """Share of scores at or above the threshold, each score counted with its weight."""
    return float(np.average(scores >= threshold, weights=weights))


def threshold_at_far(forgery: np.ndarray, far: float, weights: np.ndarray | None = None) -> float:
    """Lowest threshold at which the weighted share of accepted forgeries is at most far.

    Give each forgery the weight 1 / (forgeries in its dataset) to count datasets equally.
    """
    order = np.argsort(forgery)
    scores = forgery[order]
    sorted_weights = np.ones(len(scores)) if weights is None else weights[order]
    accepted_from = np.cumsum(sorted_weights[::-1])[::-1] / sorted_weights.sum()
    distinct, first = np.unique(scores, return_index=True)
    # Weights such as 1/n summed in floating point can land a rounding error above an exact far.
    passing = np.flatnonzero(accepted_from[first] <= far + 1e-12)
    if len(passing) == 0:
        return float(np.nextafter(distinct[-1], np.inf))
    return float(distinct[passing[0]])


def three_outcomes(
    scores: np.ndarray, t_accept: float, t_reject: float, weights: np.ndarray | None = None
) -> dict[str, float]:
    """Shares of scores that come out Same, Not sure and Different."""
    # calibrate.py refuses crossed thresholds, which would imply a pooled EER of at most 2%.
    assert t_reject <= t_accept, (t_reject, t_accept)
    return {
        "same": float(np.average(scores >= t_accept, weights=weights)),
        "not_sure": float(np.average((scores >= t_reject) & (scores < t_accept), weights=weights)),
        "different": float(np.average(scores < t_reject, weights=weights)),
    }


def bootstrap(
    writer_ids: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n: int = BOOTSTRAP,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Statistic on all rows with a 95% interval from resampling writers with replacement.

    Rows of one writer are not independent, so a drawn writer brings all its rows, repeated as
    many times as the writer was drawn. statistic receives an array of row indices.
    """
    _, writer_of_row = np.unique(writer_ids, return_inverse=True)
    n_writers = writer_of_row.max() + 1
    rows = np.arange(len(writer_ids))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        times_drawn = np.bincount(rng.integers(n_writers, size=n_writers), minlength=n_writers)
        values.append(statistic(np.repeat(rows, times_drawn[writer_of_row])))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(statistic(rows)), float(low), float(high)


def paired_bootstrap(
    writer_ids: np.ndarray,
    statistic_a: Callable[[np.ndarray], float],
    statistic_b: Callable[[np.ndarray], float],
) -> tuple[float, float, float]:
    """Difference a - b with a 95% interval, both statistics computed on the same resamples."""
    return bootstrap(writer_ids, lambda rows: statistic_a(rows) - statistic_b(rows))


def upper_bound(k: int, n: int) -> float:
    """One-sided Clopper-Pearson upper bound on the rate of an event seen k times in n trials."""
    if k >= n:
        return 1.0
    low, high = 0.0, 1.0
    # 60 halvings take the interval below double precision.
    for _ in range(60):
        p = (low + high) / 2
        log_p, log_q = math.log(p), math.log1p(-p)
        cdf = sum(
            math.exp(
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + i * log_p
                + (n - i) * log_q
            )
            for i in range(k + 1)
        )
        if cdf > 1 - CONFIDENCE:
            low = p
        else:
            high = p
    return (low + high) / 2


@torch.no_grad()
def embed(net, shas: list[str], canvas, device: str) -> np.ndarray:
    net.eval()
    out = []
    for start in range(0, len(shas), EMBED_BATCH):
        images = np.stack([data.cached_image(s, canvas) for s in shas[start : start + EMBED_BATCH]])
        tensor = torch.from_numpy(images).float().div(255).unsqueeze(1).to(device)
        out.append(net(tensor).cpu().numpy())
    return np.concatenate(out)


def score_trials(
    embeddings: dict[int, np.ndarray], trials: dict, single_forger: frozenset = frozenset()
) -> dict:
    """Score every query of every reference draw with every combination rule.

    Returns flat arrays: writer, dataset, group, query kind, query (manifest row), whether a
    skilled query is by UTSig's shared forger, draw, reference agreement (mean pairwise cosine
    of the three references) and its minimum, one-reference score, and one score per rule.
    """
    table = defaultdict(list)
    for writer, t in trials.items():
        dataset = writer.split("/")[0]
        for draw, refs in enumerate(t["references"]):
            r = np.stack([embeddings[i] for i in refs])
            pairs = (r @ r.T)[np.triu_indices(len(refs), 1)]
            agreement, min_pair = float(pairs.mean()), float(pairs.min())
            centre = r.mean(axis=0)
            centre /= np.linalg.norm(centre)
            queries = {
                "genuine": [i for i in t["genuine"] if i not in refs],
                "skilled": t["skilled"],
                "random": t["random"],
            }
            for kind, indices in queries.items():
                if not indices:
                    continue
                q = np.stack([embeddings[i] for i in indices])
                s = q @ r.T
                n = len(indices)
                table["writer"] += [writer] * n
                table["dataset"] += [dataset] * n
                table["group"] += [data.GROUP.get(dataset, dataset)] * n
                table["kind"] += [kind] * n
                table["draw"] += [draw] * n
                table["query"] += indices
                table["single_forger"] += [i in single_forger for i in indices]
                table["agreement"] += [agreement] * n
                table["min_pair"] += [min_pair] * n
                table["one_reference"] += list(s[:, 0])
                table["mean"] += list(s.mean(axis=1))
                table["max"] += list(s.max(axis=1))
                table["min"] += list(s.min(axis=1))
                table["prototype"] += list(q @ centre)
    return {k: np.array(v) for k, v in table.items()}


def score_query(references: np.ndarray, query: np.ndarray, rule: str, beta: float) -> float:
    """One query against its references, as the app scores it; matches `score_trials`."""
    sims = references @ query
    agreement = float((references @ references.T)[np.triu_indices(len(references), 1)].mean())
    if rule == "prototype":
        centre = references.mean(axis=0)
        value = float(query @ centre / np.linalg.norm(centre))
    else:
        value = float(getattr(np, rule)(sims))
    return value - beta * agreement


def rule_scores(table: dict, rule: str, beta: float = 0.0) -> np.ndarray:
    """Score under a combination rule, minus beta times the references' own agreement."""
    return table[rule] - beta * table["agreement"]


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


def dataset_report(table: dict, scores: np.ndarray, threshold: float) -> dict:
    report = {}
    for dataset in sorted(set(table["dataset"])):
        here = table["dataset"] == dataset
        g = scores[here & (table["kind"] == "genuine")]
        s = scores[here & (table["kind"] == "skilled")]
        rnd = scores[here & (table["kind"] == "random")]
        one = table["one_reference"]
        report[dataset] = {
            "writers": len(set(table["writer"][here])),
            "eer_skilled": eer(g, s)[0],
            "eer_random": eer(g, rnd)[0],
            "eer_skilled_one_reference": eer(
                one[here & (table["kind"] == "genuine")], one[here & (table["kind"] == "skilled")]
            )[0],
            "genuine_acceptance_at_shared_threshold": acceptance(g, threshold),
            "skilled_acceptance_at_shared_threshold": acceptance(s, threshold),
            "random_acceptance_at_shared_threshold": acceptance(rnd, threshold),
        }
        shared = here & (table["kind"] == "skilled") & table["single_forger"]
        if shared.any():
            others = here & (table["kind"] == "skilled") & ~table["single_forger"]
            report[dataset]["eer_skilled_without_shared_forger"] = eer(g, scores[others])[0]
            report[dataset]["eer_skilled_shared_forger_only"] = eer(g, scores[shared])[0]
    return report


def validation_report(net, canvas, device: str) -> dict:
    """Selection metric on validation writers: genuine acceptance at a shared 1% threshold."""
    table = table_for(net, canvas, device, "val")
    scores = rule_scores(table, "mean")
    point = shared_operating_point(table, scores, SELECTION_FAR)
    skilled = table["kind"] == "skilled"
    genuine = table["kind"] == "genuine"
    return {
        "selection_gar_at_1pct": point["genuine_acceptance"],
        "pooled_eer_skilled": eer(scores[genuine], scores[skilled])[0],
        "datasets": {
            d: round(v["eer_skilled"], 4)
            for d, v in dataset_report(table, scores, point["threshold"]).items()
        },
    }


def table_for(net, canvas, device: str, split: str) -> dict:
    trials = {w: t for w, t in json.loads(data.TRIALS.read_text()).items() if t["split"] == split}
    rows = data.read_manifest()
    needed = sorted(
        {i for t in trials.values() for k in ("genuine", "skilled", "random") for i in t[k]}
    )
    vectors = embed(net, [rows[i]["sha256"] for i in needed], canvas, device)
    single = frozenset(i for i in needed if rows[i]["kind"] == "skilled_single_forger")
    return score_trials(dict(zip(needed, vectors, strict=True)), trials, single)


def operating_point(table: dict, scores: np.ndarray, t_accept: float, t_reject: float) -> dict:
    """Acceptance and outcome shares at one pair of thresholds, equal weight per dataset group,
    with how many distinct forgery images were accepted in any reference draw."""
    kinds = table["kind"]
    point = {"t_accept": t_accept, "t_reject": t_reject}
    for kind in ("genuine", "skilled", "random"):
        mask = kinds == kind
        weights = group_weights(table["group"][mask])
        point[f"{kind}_acceptance"] = acceptance(scores[mask], t_accept, weights)
        point[f"{kind}_outcomes"] = three_outcomes(scores[mask], t_accept, t_reject, weights)
    skilled = kinds == "skilled"
    images = set(table["query"][skilled].tolist())
    accepted = set(table["query"][skilled & (scores >= t_accept)].tolist())
    point["skilled_images_accepted"] = len(accepted)
    point["skilled_images"] = len(images)
    point["skilled_images_upper_bound"] = upper_bound(len(accepted), len(images))
    return point


def full_report(table: dict, rule: str, beta: float, frozen: dict | None = None) -> dict:
    """Section 6 report. Per dataset: skilled and random EER with writer-bootstrap intervals,
    one-reference EER, and at the 1% operating point genuine acceptance with its interval,
    outcome shares and accepted forgery images. Pooled: the 0.1%, 0.5%, 1% and 2% points.

    On validation writers thresholds are fitted here; on test and held-out writers they are the
    frozen ones from calibrate.py (`frozen`), so the shares are what the app does.
    """
    scores = rule_scores(table, rule, beta)
    kinds = table["kind"]
    genuine = kinds == "genuine"
    t_reject = weighted_quantile(
        scores[genuine], group_weights(table["group"][genuine]), GENUINE_REJECT
    )
    points = {}
    for far in REPORTED_FAR:
        if frozen is None:
            t_accept = shared_operating_point(table, scores, far)["threshold"]
            points[str(far)] = operating_point(table, scores, t_accept, min(t_reject, t_accept))
        else:
            f = frozen[str(far)]
            points[str(far)] = operating_point(table, scores, f["t_accept"], f["t_reject"])
    one = points[str(SELECTION_FAR)]
    datasets = dataset_report(table, scores, one["t_accept"])
    for dataset, values in datasets.items():
        idx = np.flatnonzero(table["dataset"] == dataset)
        sub = {k: v[idx] for k, v in table.items()}
        sub_scores = scores[idx]
        writers = sub["writer"]

        def eer_of(rows, kind, s=sub_scores, k=sub["kind"]):
            return eer(s[rows][k[rows] == "genuine"], s[rows][k[rows] == kind])[0]

        def gar_of(rows, s=sub_scores, k=sub["kind"]):
            return acceptance(s[rows][k[rows] == "genuine"], one["t_accept"])

        for kind in ("skilled", "random"):
            values[f"eer_{kind}_ci"] = list(bootstrap(writers, lambda r, k=kind: eer_of(r, k))[1:])
        values["genuine_acceptance_at_1pct_ci"] = list(bootstrap(writers, gar_of)[1:])
        values["at_1pct"] = operating_point(sub, sub_scores, one["t_accept"], one["t_reject"])
    return {"rule": rule, "beta": beta, "operating_points": points, "datasets": datasets}


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    return float(values[order][np.searchsorted(cumulative, q)])


def rule_comparison(table: dict) -> dict:
    """Experiment 1: every combination rule and normalisation on the same reference draws."""
    out = {}
    for rule in RULES:
        for beta in BETAS:
            scores = rule_scores(table, rule, beta)
            point = shared_operating_point(table, scores, SELECTION_FAR)
            skilled, genuine = table["kind"] == "skilled", table["kind"] == "genuine"
            out[f"{rule} beta={beta}"] = {
                "gar_at_shared_1pct": point["genuine_acceptance"],
                "pooled_eer_skilled": eer(scores[genuine], scores[skilled])[0],
            }
    return out


def sanity(table: dict, net, canvas, device: str) -> dict:
    """Checks that the harness itself works: random scores give EER about 0.5, an image scored
    against itself gives similarity 1, and shuffling writers destroys performance."""
    rng = np.random.default_rng(0)
    genuine, skilled = table["kind"] == "genuine", table["kind"] == "skilled"
    random_scores = rng.normal(size=len(table["mean"]))
    rows = data.read_manifest()
    trials = json.loads(data.TRIALS.read_text())
    some = [rows[i]["sha256"] for t in list(trials.values())[:4] for i in t["genuine"][:4]]
    a, b = embed(net, some, canvas, device), embed(net, some, canvas, device)
    shuffled = table["mean"].copy()
    rng.shuffle(shuffled)
    return {
        "random_scores_eer": eer(random_scores[genuine], random_scores[skilled])[0],
        "self_similarity_min": float((a * b).sum(axis=1).min()),
        "shuffled_eer": eer(shuffled[genuine], shuffled[skilled])[0],
        "real_eer": eer(table["mean"][genuine], table["mean"][skilled])[0],
    }


def compare(table_a: dict, table_b: dict) -> dict:
    """Paired writer bootstrap of model A minus model B on the same trials, per rule."""
    assert (table_a["writer"] == table_b["writer"]).all()
    assert (table_a["query"] == table_b["query"]).all()
    out = {}
    for rule, beta in (("mean", 0.0), ("mean", 0.5), ("prototype", 0.0)):
        sa, sb = rule_scores(table_a, rule, beta), rule_scores(table_b, rule, beta)

        def gar(table, scores):
            def stat(idx):
                sub = {k: v[idx] for k, v in table.items()}
                return shared_operating_point(sub, scores[idx], SELECTION_FAR)["genuine_acceptance"]

            return stat

        def pooled_eer(table, scores):
            def stat(idx):
                k = table["kind"][idx]
                return eer(scores[idx][k == "genuine"], scores[idx][k == "skilled"])[0]

            return stat

        out[f"{rule} beta={beta}"] = {
            "gar_at_shared_1pct_difference": paired_bootstrap(
                table_a["writer"], gar(table_a, sa), gar(table_b, sb)
            ),
            "pooled_eer_difference": paired_bootstrap(
                table_a["writer"], pooled_eer(table_a, sa), pooled_eer(table_b, sb)
            ),
        }
    return out


def main() -> None:
    import argparse

    from strokeprint.model import DEVICE, EmbeddingNet, load
    from strokeprint.verify import THRESHOLDS, file_hash

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, help="checkpoint from train.py")
    parser.add_argument(
        "--frozen", type=str, help="a pretrained backbone with no training (resnet34, signet_s)"
    )
    parser.add_argument("--compare", nargs=2, help="two checkpoints, A and B, on validation")
    parser.add_argument("--split", default="val", choices=["val", "test", "heldout"])
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    data.RESULTS.mkdir(exist_ok=True)
    scored = sorted(data.RESULTS.glob(f"eval_*_{args.split}.json"))
    if args.split != "val" and scored:
        # Test and held-out writers are scored once, after everything is frozen; a second score
        # would let their results steer the next change.
        raise SystemExit(f"{args.split} writers were scored already ({scored[0]}); not again.")
    if args.compare:
        nets = [load(w, DEVICE) for w in args.compare]
        tables = [table_for(n, n.canvas, DEVICE, "val") for n in nets]
        report = {"a": args.compare[0], "b": args.compare[1], "a_minus_b": compare(*tables)}
        (data.RESULTS / f"compare_{args.name}.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return
    if args.frozen:
        net = EmbeddingNet(args.frozen).to(DEVICE)
        net.head = torch.nn.Identity()
    else:
        net = load(args.weights, DEVICE)
    table = table_for(net, net.canvas, DEVICE, args.split)
    report = {"split": args.split, "source": args.weights or f"frozen {args.frozen}"}
    if args.split == "val":
        report["report"] = full_report(table, "mean", 0.0)
        report["rules"] = rule_comparison(table)
        report["sanity"] = sanity(table, net, net.canvas, DEVICE)
        if args.weights and THRESHOLDS.exists():
            settings = json.loads(THRESHOLDS.read_text())
            if settings["weights_hash"] == file_hash(Path(args.weights)):
                # The installed model's own rule and thresholds on the validation writers it
                # was calibrated on, to set beside the test report on equal terms.
                report["calibrated_rule"] = full_report(
                    table, settings["rule"], settings["beta"], frozen=settings["operating_points"]
                )
    else:
        # Test and held-out writers are scored once, with the model, preprocessing, device,
        # rule and thresholds that calibration froze on validation writers.
        settings = json.loads(THRESHOLDS.read_text())
        checks = {
            "weights": settings["weights_hash"] == file_hash(Path(args.weights)),
            "preprocessing": settings["preprocess_hash"] == data.preprocess_hash(),
            "device": settings["device"] == DEVICE,
        }
        if not all(checks.values()):
            raise SystemExit(f"{THRESHOLDS} does not match this evaluation: {checks}")
        rule, beta, frozen = settings["rule"], settings["beta"], settings["operating_points"]
        passing = table["min_pair"] >= settings["agreement_limit"]
        draw_key = np.char.add(table["writer"].astype(str), table["draw"].astype(str))
        _, first = np.unique(draw_key, return_index=True)
        report["report"] = full_report(table, rule, beta, frozen=frozen)
        report["passing_triples"] = full_report(
            {k: v[passing] for k, v in table.items()}, rule, beta, frozen=frozen
        )
        report["share_of_triples_passing_agreement"] = float(passing[first].mean())
    out = data.RESULTS / f"eval_{args.name}_{args.split}.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1)[:5000])


if __name__ == "__main__":
    main()
