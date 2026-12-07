"""Dataset manifest, canonical-image cache, audit, writer splits and fixed evaluation trials."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from strokeprint import preprocess as pre

DATA = Path("data")
RAW = DATA / "raw"
MANIFEST = DATA / "manifest.csv"
CACHE = DATA / "cache"
SPLITS = DATA / "splits.json"
TRIALS = DATA / "trials.json"
SHEETS = DATA / "sheets"
RESULTS = Path("results")

# Chosen before any model was trained: GPDS and MCYT were not obtained, so CEDAR
# stays in training and SOHI (a separate collection, Assamese) is held out.
HELD_OUT = "sohi"
SPLIT_SEED = 0
CACHE_WORKERS = 8
SHEET_PER_KIND = 6
FRACTIONS = (0.6, 0.2)
DRAWS = 10
# Re-saved copies of one image sit 0 bits apart in the 128-bit difference hash; at 2 bits the
# audit of 2026-12-01 already pairs different names written on one line.
NEAR_DUPLICATE_BITS = 1
COPY_IOU = 0.8
REFERENCES = 3
# Bengali and Hindi come from one collection; they count once when datasets are weighted.
GROUP = {"bhsig_bengali": "bhsig260", "bhsig_hindi": "bhsig260"}
SKILLED = ("skilled", "skilled_single_forger")
IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
FIELDS = ["path", "dataset", "writer", "label", "kind", "forger", "script", "sha256"]


def _row(path, dataset, writer, kind, script, forger=""):
    label = "genuine" if kind == "genuine" else "forged"
    return {
        "path": str(path),
        "dataset": dataset,
        "writer": f"{dataset}/{writer}",
        "label": label,
        "kind": kind,
        "forger": forger,
        "script": script,
    }


def _images(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def scan() -> tuple[list[dict], dict]:
    rows = []
    for p in _images(RAW / "cedar/signatures"):
        writer = p.stem.split("_")[1]
        kind = "genuine" if p.stem.startswith("original") else "skilled"
        rows.append(_row(p, "cedar", writer, kind, "latin"))
    for script in ("Bengali", "Hindi"):
        for p in _images(RAW / "bhsig260/BHSig260" / script):
            kind = "genuine" if p.stem.split("-")[3] == "G" else "skilled"
            rows.append(_row(p, f"bhsig_{script.lower()}", p.parent.name, kind, script.lower()))
    utsig_kinds = {
        "Simple": "skilled",
        "Skilled": "skilled_single_forger",
        "Opposite Hand": "opposite_hand",
    }
    for p in _images(RAW / "utsig/UTSig"):
        folder = p.parent.parent.name
        kind = "genuine" if folder == "Genuine" else utsig_kinds[folder]
        forger = "utsig_single" if kind == "skilled_single_forger" else ""
        rows.append(_row(p, "utsig", p.parent.name, kind, "persian", forger))
    for p in _images(RAW / "sohi/SOHI"):
        kind = "genuine" if p.parent.name == "Genuine" else "skilled"
        rows.append(_row(p, "sohi", p.parent.parent.name, kind, "assamese"))
    dutch = RAW / "sigcomp2011/Testdata_SigComp2011/SigComp11-Offlinetestset/Dutch"
    for p in _images(dutch):
        code = p.stem.split("_")[1]
        kind, forger = ("genuine", "") if len(code) == 3 else ("skilled", code[:4])
        rows.append(_row(p, "sigcomp_dutch", code[-3:], kind, "latin", forger))
    copies = defaultdict(list)
    for r in rows:
        r["sha256"] = hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest()
        copies[r["sha256"]].append(r)
    # BHSig260 and a few other sets contain byte-identical copies of an image. A copy of a
    # reference scored as a genuine query has similarity 1, so each image is kept once. An
    # image whose copies carry different labels has no trustworthy label and is dropped.
    kept, conflicts = [], []
    for group in copies.values():
        if len({(r["writer"], r["kind"]) for r in group}) == 1:
            kept.append(group[0])
        else:
            conflicts.append([r["path"] for r in group])
    duplicates = Counter(f"{g[0]['dataset']} {g[0]['kind']}" for g in copies.values() if len(g) > 1)
    summary = {
        "files": len(rows),
        "unique_images": len(copies),
        "byte_identical_groups": sum(len(g) > 1 for g in copies.values()),
        "byte_identical_groups_by_dataset_and_kind": dict(sorted(duplicates.items())),
        "label_conflicts": conflicts,
        "kept": len(kept),
    }
    return kept, summary


def read_manifest() -> list[dict]:
    with MANIFEST.open() as f:
        return list(csv.DictReader(f))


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
    cv2.imwrite(str(out), canonical.image)
    return sha, {**record, **canonical.measurements}


def build_cache(rows: list[dict], canvas: tuple[int, int]) -> dict:
    cache_dir(canvas).mkdir(parents=True, exist_ok=True)
    jobs = sorted({(r["path"], r["sha256"], canvas) for r in rows}, key=lambda j: j[1])
    with Pool(CACHE_WORKERS) as pool:
        records = dict(pool.imap_unordered(_cache_one, jobs, chunksize=16))
    index = {"preprocess": preprocess_hash(), "canvas": list(canvas), "images": records}
    (cache_dir(canvas) / "index.json").write_text(json.dumps(index))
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
    return cv2.imread(str(cache_dir(canvas) / f"{sha}.png"), cv2.IMREAD_GRAYSCALE)


def difference_hash(image: np.ndarray) -> np.ndarray:
    """128-bit difference hash of a canonical image as two uint64 words."""
    small = cv2.resize(image, (17, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).view(">u8").astype(np.uint64)


def near_duplicates(rows: list[dict], max_distance: int) -> list[tuple[int, int, int]]:
    """Pairs of rows from different writers whose canonical images nearly coincide."""
    hashes = np.stack([difference_hash(cached_image(r["sha256"])) for r in rows])
    writers = np.array([r["writer"] for r in rows])
    pairs = []
    for start in range(0, len(rows), 512):
        block = hashes[start : start + 512]
        dist = np.bitwise_count(block[:, None, :] ^ hashes[None, :, :]).sum(axis=2)
        for i, j in zip(*np.nonzero(dist <= max_distance), strict=True):
            a, b = start + int(i), int(j)
            if a < b and writers[a] != writers[b]:
                pairs.append((a, b, int(dist[i, j])))
    return pairs


def connected(items, links) -> list[list]:
    """Items joined into groups by links (union-find), each group sorted."""
    parent = {i: i for i in items}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in links:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for i in items:
        groups[find(i)].append(i)
    return [sorted(g) for g in groups.values()]


def within_writer_copies(rows: list[dict]) -> list[list[int]]:
    """Groups of rows of one writer whose canonical ink masks are copies of each other.

    Re-saved or re-cropped copies of one scan have different bytes, so the byte hash misses
    them. Two different signings by one writer overlap far less: in the leakage review the
    ink-mask IoU of distinct genuine pairs was at most 0.44, while copies were above 0.95.
    """
    by_writer = defaultdict(list)
    for i, r in enumerate(rows):
        by_writer[r["writer"]].append(i)
    groups = []
    for members in by_writer.values():
        masks = np.stack([cached_image(rows[i]["sha256"]) > 0 for i in members])
        flat = masks.reshape(len(members), -1).astype(np.float32)
        inter = flat @ flat.T
        area = flat.sum(axis=1)
        iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1)
        pairs = [
            (members[a], members[b])
            for a, b in zip(*np.nonzero(np.triu(iou > COPY_IOU, 1)), strict=True)
        ]
        groups += [g for g in connected(members, pairs) if len(g) > 1]
    return groups


def _auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a positive scores above a negative (Mann-Whitney), ties counted half."""
    scores = np.concatenate([positive, negative])
    ranks = np.argsort(np.argsort(scores, kind="stable"), kind="stable").astype(float) + 1
    for value in np.unique(scores):
        tied = scores == value
        ranks[tied] = ranks[tied].mean()
    return float(
        (ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2)
        / (len(positive) * len(negative))
    )


PROBE_FEATURES = [
    "raw_width",
    "raw_height",
    "raw_aspect",
    "box_long_side_px",
    "ink_fraction",
    "stroke_width_canvas_px",
    "contrast_to_noise",
    "sharpness",
    "mean_ink",
]


def transparency(rows: list[dict]) -> dict:
    """Images with an alpha channel or a transparent colour, per collection, and how many are
    see-through anywhere: decode puts those on white, which changes them."""
    out = defaultdict(lambda: {"with_alpha": 0, "see_through": 0})
    for r in rows:
        with Image.open(r["path"]) as image:
            if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                out[r["dataset"]]["with_alpha"] += 1
                alpha = np.asarray(image.convert("RGBA"))[..., 3]
                out[r["dataset"]]["see_through"] += int(alpha.min() < 255)
    return dict(out)


def audit(rows: list[dict], index: dict) -> dict:
    images = index["images"]
    counts = defaultdict(Counter)
    writers = defaultdict(set)
    for r in rows:
        counts[r["dataset"]][r["kind"]] += 1
        writers[r["dataset"]].add(r["writer"])
    failed = {
        r["path"]: images[r["sha256"]]["failed"] for r in rows if "failed" in images[r["sha256"]]
    }
    usable = [r for r in rows if "failed" not in images[r["sha256"]]]
    near = near_duplicates(usable, max_distance=NEAR_DUPLICATE_BITS)
    sizes = {}
    probe = {}
    for dataset in counts:
        recs = [(r, images[r["sha256"]]) for r in usable if r["dataset"] == dataset]
        h = np.array([m["raw_height"] for _, m in recs])
        w = np.array([m["raw_width"] for _, m in recs])
        # Stroke width in pixels of the shrunk image, where preprocess measures it.
        stroke = np.array([m["stroke_width_canvas_px"] / m["canvas_scale"] for _, m in recs])
        sizes[dataset] = {
            "height": [int(h.min()), int(np.median(h)), int(h.max())],
            "width": [int(w.min()), int(np.median(w)), int(w.max())],
            "stroke_width_px": [round(float(f(stroke)), 2) for f in (np.min, np.median, np.max)],
            "ink_touches_edge": int(sum(m["touches_edge"] for _, m in recs)),
        }
        feats = defaultdict(lambda: ([], []))
        for r, m in recs:
            if r["kind"] not in ("genuine", "skilled"):
                continue
            values = dict(m)
            values["raw_aspect"] = m["raw_width"] / m["raw_height"]
            values["mean_ink"] = float(
                cached_image(r["sha256"])[cached_image(r["sha256"]) > 0].mean()
            )
            for f in PROBE_FEATURES:
                feats[f][0 if r["kind"] == "genuine" else 1].append(values[f])
        probe[dataset] = {
            f: round(_auc(np.array(g), np.array(s)), 3) for f, (g, s) in feats.items()
        }
    return {
        "counts": {d: dict(c) for d, c in counts.items()},
        "writers": {d: len(w) for d, w in writers.items()},
        "failed": failed,
        "transparency": transparency(rows),
        "near_duplicate_pairs_across_writers": [
            {"a": usable[a]["path"], "b": usable[b]["path"], "distance": d} for a, b, d in near
        ],
        "raw_size_min_median_max": sizes,
        # AUC of genuine vs skilled forgery for features that carry no handwriting shape.
        # Far from 0.5 means the dataset separates the classes by acquisition, not by hand.
        "shortcut_probe_auc": probe,
    }


def make_splits(rows: list[dict], links: list[tuple[str, str]]) -> dict[str, str]:
    """Assign every writer to train, val, test or heldout; linked writers share a split."""
    writers = sorted({r["writer"] for r in rows})
    by_dataset = defaultdict(list)
    for members in connected(writers, links):
        by_dataset[members[0].split("/")[0]].append(members)
    splits = {}
    rng = random.Random(SPLIT_SEED)
    for dataset in sorted(by_dataset):
        clusters = sorted(by_dataset[dataset])
        if dataset == HELD_OUT:
            splits.update({w: "heldout" for c in clusters for w in c})
            continue
        rng.shuffle(clusters)
        n = sum(len(c) for c in clusters)
        assigned = 0
        for cluster in clusters:
            share = assigned / n
            name = "train" if share < FRACTIONS[0] else "val" if share < sum(FRACTIONS) else "test"
            splits.update({w: name for w in cluster})
            assigned += len(cluster)
    return splits


def check_splits(rows: list[dict], splits: dict[str, str], links: list[tuple[str, str]]) -> None:
    for r in rows:
        assert r["writer"] in splits, r["writer"]
    for a, b in links:
        assert splits[a] == splits[b], (a, b)
    by_sha = defaultdict(set)
    for r in rows:
        by_sha[r["sha256"]].add(splits[r["writer"]])
    assert all(len(s) == 1 for s in by_sha.values()), "an identical image crosses splits"
    for r in rows:
        if r["dataset"] == HELD_OUT:
            assert splits[r["writer"]] == "heldout"


def make_trials(rows: list[dict], splits: dict[str, str], usable: set[str]) -> dict:
    """Fixed reference draws and queries for every evaluation writer."""
    rng = random.Random(SPLIT_SEED + 1)
    by_writer = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r["sha256"] in usable:
            by_writer[r["writer"]][r["kind"]].append(i)
    trials = {}
    for split in ("val", "test", "heldout"):
        writers = sorted(w for w in by_writer if splits[w] == split)
        by_dataset = defaultdict(list)
        for w in writers:
            by_dataset[w.split("/")[0]].append(w)
        for members in by_dataset.values():
            for w in members:
                genuine = by_writer[w]["genuine"]
                skilled = [i for k in SKILLED for i in by_writer[w][k]]
                if len(genuine) <= REFERENCES or not skilled:
                    continue
                others = [o for o in members if o != w]
                rng.shuffle(others)
                random_forgeries = [
                    rng.choice(by_writer[others[k % len(others)]]["genuine"])
                    for k in range(len(skilled))
                ]
                trials[w] = {
                    "split": split,
                    "references": [rng.sample(genuine, REFERENCES) for _ in range(DRAWS)],
                    "genuine": genuine,
                    "skilled": skilled,
                    "random": random_forgeries,
                }
    return trials


def contact_sheet(rows: list[dict], out: Path) -> None:
    """Raw image beside its canonical image, a few per dataset and kind."""
    rng = random.Random(SPLIT_SEED)
    ch, cw = pre.CANVAS
    tiles = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["kind"])].append(r)
    for key in sorted(groups):
        for r in rng.sample(groups[key], min(SHEET_PER_KIND, len(groups[key]))):
            raw = cv2.cvtColor(pre.decode(Path(r["path"])), cv2.COLOR_RGB2GRAY)
            scale = min(ch / raw.shape[0], cw / raw.shape[1])
            raw = cv2.resize(raw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            panel = np.full((ch, cw), 128, np.uint8)
            panel[: raw.shape[0], : raw.shape[1]] = raw
            canonical = cached_image(r["sha256"])
            if canonical is None:
                canonical = np.full((ch, cw), 60, np.uint8)
            tile = np.hstack([panel, np.full((ch, 6), 255, np.uint8), canonical])
            cv2.putText(
                tile, f"{r['writer']} {r['kind']}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1
            )
            tiles.append(tile)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(tiles))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["manifest", "cache", "audit", "splits", "sheets"])
    parser.add_argument("--canvas", type=int, nargs=2, default=pre.CANVAS)
    args = parser.parse_args()
    if args.step == "manifest":
        rows, summary = scan()
        with MANIFEST.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "manifest_summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != "label_conflicts"}, indent=1))
    elif args.step == "cache":
        index = build_cache(read_manifest(), tuple(args.canvas))
        print(
            f"{len(index['images'])} images cached at {args.canvas}, preprocess {index['preprocess']}"
        )
    elif args.step == "audit":
        report = audit(read_manifest(), load_cache_index())
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "audit.json").write_text(json.dumps(report, indent=1))
        print(json.dumps({k: v for k, v in report.items() if k != "failed"}, indent=1)[:6000])
    elif args.step == "splits":
        rows = read_manifest()
        index = load_cache_index()
        copies = within_writer_copies(rows)
        drop = {i for group in copies for i in group[1:]}
        # A rerun on the already filtered manifest finds nothing; keep the record of the first.
        if copies:
            (RESULTS / "within_writer_copies.json").write_text(
                json.dumps([[rows[i]["path"] for i in g] for g in copies], indent=1)
            )
        rows = [r for i, r in enumerate(rows) if i not in drop]
        with MANIFEST.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"dropped {len(drop)} within-writer copies in {len(copies)} groups")
        report = json.loads((RESULTS / "audit.json").read_text())
        path_writer = {r["path"]: r["writer"] for r in rows}
        # Writers sharing a near-identical image stay in one split. Pairs across datasets are
        # reported by the audit for inspection; different collections do not share writers.
        links = [
            (path_writer[p["a"]], path_writer[p["b"]])
            for p in report["near_duplicate_pairs_across_writers"]
            if path_writer[p["a"]].split("/")[0] == path_writer[p["b"]].split("/")[0]
        ]
        splits = make_splits(rows, links)
        check_splits(rows, splits, links)
        usable = {s for s, m in index["images"].items() if "failed" not in m}
        trials = make_trials(rows, splits, usable)
        SPLITS.write_text(json.dumps(splits, indent=0))
        TRIALS.write_text(json.dumps(trials))
        summary = Counter((w.split("/")[0], s) for w, s in splits.items())
        report = {f"{d} {s}": n for (d, s), n in sorted(summary.items())}
        report["writers with evaluation trials"] = len(trials)
        (RESULTS / "splits_summary.json").write_text(json.dumps(report, indent=1))
        print(sorted(summary.items()), len(trials), "evaluation writers")
    elif args.step == "sheets":
        rows = read_manifest()
        for dataset in sorted({r["dataset"] for r in rows}):
            contact_sheet([r for r in rows if r["dataset"] == dataset], SHEETS / f"{dataset}.png")
        print(f"sheets in {SHEETS}")


if __name__ == "__main__":
    main()
