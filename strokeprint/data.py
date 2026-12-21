"""Dataset manifest, canonical-image cache, audit, writer splits and fixed evaluation trials."""

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from strokeprint import preprocess as pre
from strokeprint.cache import build_cache, cached_image

DATA = Path("data")
RAW = DATA / "raw"
MANIFEST = DATA / "manifest.csv"
SPLITS = DATA / "splits.json"
TRIALS = DATA / "trials.json"
HELD_OUT = "sohi"
SPLIT_SEED = 0
FRACTIONS = (0.6, 0.2)
DRAWS = 10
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


def scan() -> list[dict]:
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
    return [
        group[0] for group in copies.values() if len({(r["writer"], r["kind"]) for r in group}) == 1
    ]


def input_hashes():
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (MANIFEST, SPLITS, TRIALS)
    }


def read_manifest() -> list[dict]:
    with MANIFEST.open() as f:
        return list(csv.DictReader(f))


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
    seen = {}
    for r in rows:
        writer = r["writer"]
        split = splits.get(writer)
        if split not in {"train", "val", "test", "heldout"}:
            raise ValueError(f"Invalid split for {writer}")
        if (r["dataset"] == HELD_OUT) != (split == "heldout"):
            raise ValueError(f"Incorrect held-out assignment for {writer}")
        if seen.setdefault(r["sha256"], split) != split:
            raise ValueError("An identical image crosses splits")
    for a, b in links:
        if splits[a] != splits[b]:
            raise ValueError(f"Linked writers cross splits: {a}, {b}")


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
                others = [o for o in members if o != w and by_writer[o]["genuine"]]
                if not others:
                    continue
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


def main() -> None:
    rows = scan()
    expected = {"cedar", "bhsig_bengali", "bhsig_hindi", "utsig", "sigcomp_dutch", HELD_OUT}
    missing = expected - {r["dataset"] for r in rows}
    if missing:
        raise SystemExit(f"Missing collections under {RAW}: {sorted(missing)}. See README.md.")
    index = build_cache(rows, pre.CANVAS)
    rows = [r for r in rows if "failed" not in index["images"][r["sha256"]]]
    links = [
        (rows[i]["writer"], rows[j]["writer"])
        for i, j, _ in near_duplicates(rows, NEAR_DUPLICATE_BITS)
    ]
    drop = {i for group in within_writer_copies(rows) for i in group[1:]}
    rows = [r for i, r in enumerate(rows) if i not in drop]
    splits = make_splits(rows, links)
    check_splits(rows, splits, links)
    trials = make_trials(rows, splits, {r["sha256"] for r in rows})
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    SPLITS.write_text(json.dumps(splits, indent=0))
    TRIALS.write_text(json.dumps(trials))
    print(
        f"{len(rows)} images, {len(drop)} copies removed, writers: {dict(Counter(splits.values()))}"
    )


if __name__ == "__main__":
    main()
