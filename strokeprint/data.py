"""Dataset manifest, canonical-image cache, audit, writer splits and fixed evaluation trials."""

import csv
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from strokeprint import preprocess as pre
from strokeprint.cache import build_cache, cached_image, load_cache_index

DATA = Path("data")
RAW = DATA / "raw"
MANIFEST = DATA / "manifest.csv"
SPLITS = DATA / "splits.json"
TRIALS = DATA / "trials.json"
HELD_OUT = "sohi"
SPLIT_SEED = 0
FRACTIONS = (0.6, 0.2)
DRAWS = 10
NEAR_DUPLICATE_BITS = 6
COPY_IOU = 0.8
REFERENCES = 3
# Bengali and Hindi come from one collection; they count once when datasets are weighted.
GROUP = {"bhsig_bengali": "bhsig260", "bhsig_hindi": "bhsig260"}
TARGETED = ("skilled", "skilled_single_forger", "imitation")
ARABIC_SHA = "fe373145fa2a556ce9298eaed614e7108308cb3b124c33c14a5b843f6bb04a3a"
AUDIT = DATA / "audit.json"
EXTERNAL = "sigcomp_chinese"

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


def arabic_rows():
    """Read the pinned release. Keep potentially identifying source filenames out of manifests."""
    archive = DATA / "arabic-v1.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Missing {archive}. See README.md for the pinned release.")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARABIC_SHA:
        raise ValueError("Unexpected Arabic Signature Data release")
    with zipfile.ZipFile(archive) as files:
        for i, name in enumerate(sorted(files.namelist())):
            split, _, folder, _ = name.split("/")
            writer = folder.removesuffix("_forg")
            if not re.fullmatch(r"\d{3}(_forg)?", folder) or split != (
                "train" if 1 <= int(writer) <= 60 else "test"
            ):
                raise ValueError("Unexpected Arabic folder")
            path = RAW / "arabic" / split / folder / f"{i:04d}.jpg"
            path.parent.mkdir(exist_ok=True, parents=True)
            content = files.read(name)
            if not path.exists():
                path.write_bytes(content)
            elif path.read_bytes() != content:
                raise ValueError(f"Modified Arabic scan at {path}")
            yield _row(
                path, "arabic", writer, "genuine" if folder == writer else "imitation", "arabic"
            )


def scan(stats=None) -> list[dict]:
    rows = []
    for p in _images(RAW / "cedar/signatures"):
        if not re.fullmatch(r"(original|forgeries)_\d+_\d+", p.stem):
            raise ValueError(f"Unexpected CEDAR file {p}")
        writer = p.stem.split("_")[1]
        kind = "genuine" if p.stem.startswith("original") else "skilled"
        rows.append(_row(p, "cedar", writer, kind, "latin"))
    for script in ("Bengali", "Hindi"):
        for p in _images(RAW / "bhsig260/BHSig260" / script):
            if p.stem.split("-")[3] not in ("G", "F"):
                raise ValueError(f"Unexpected BHSig file {p}")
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
        if p.parent.name not in ("Genuine", "Forged"):
            raise ValueError(f"Unexpected SOHI file {p}")
        kind = "genuine" if p.parent.name == "Genuine" else "skilled"
        rows.append(_row(p, "sohi", p.parent.parent.name, kind, "assamese"))
    dutch = RAW / "sigcomp2011/Testdata_SigComp2011/SigComp11-Offlinetestset/Dutch"
    for p in _images(dutch):
        code = p.stem.split("_")[1]
        if not code.isdigit() or len(code) not in (3, 7) or code[-3:] != p.parent.name:
            raise ValueError(f"Unexpected Dutch file {p}")
        kind, forger = ("genuine", "") if len(code) == 3 else ("skilled", code[:4])
        rows.append(_row(p, "sigcomp_dutch", code[-3:], kind, "latin", forger))
    rows.extend(arabic_rows())
    for p in _images(dutch.parent / "Chinese"):
        code = p.stem.split("_")[1]
        if len(code) not in (3, 7) or not code.isdigit() or code[-3:] != p.parent.name:
            raise ValueError("Unexpected SigComp code")
        kind, forger = ("genuine", "") if len(code) == 3 else ("skilled", code[:4])
        rows.append(_row(p, EXTERNAL, code[-3:], kind, "chinese", forger))
    copies = defaultdict(list)
    for r in rows:
        r["sha256"] = hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest()
        copies[r["sha256"]].append(r)
    if stats is not None:
        stats["source_counts"] = dict(Counter(r["dataset"] for r in rows))
        stats["exact_repeats"] = len(rows) - len(copies)
        stats["conflicting_hashes"] = sum(
            len({(r["writer"], r["kind"]) for r in g}) > 1 for g in copies.values()
        )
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


def copy_pairs(rows):
    """Find re-encodings globally, including pairs with different target IDs or labels."""
    features = []
    hashes = []
    for row in rows:
        image = cached_image(row["sha256"])
        hashes.append(difference_hash(image))
        small = cv2.resize(image, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        features.append(small.ravel() / max(np.linalg.norm(small), 1))
    features = np.stack(features)
    # Hamming distances shortlist similar gradients alongside density similarity.
    bits = np.stack(hashes)
    for start in range(0, len(rows), 256):
        sim = features[start : start + 256] @ features[start:].T
        dist = np.bitwise_count(bits[start : start + 256, None, :] ^ bits[None, start:, :]).sum(
            axis=2, dtype=np.uint16
        )
        for i, j in zip(
            *np.nonzero(np.triu((sim >= 0.96) | (dist <= NEAR_DUPLICATE_BITS), 1)), strict=True
        ):
            a, b = start + int(i), start + int(j)
            x, y = (cached_image(rows[k]["sha256"]) for k in (a, b))
            mask1, mask2 = x > 0, y > 0
            iou = np.sum(mask1 & mask2) / max(np.sum(mask1 | mask2), 1)
            # Allow small registration and thickness changes after resizing or compression.
            blur = [cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2.5) for im in (x, y)]
            corr = cv2.matchTemplate(
                cv2.copyMakeBorder(blur[0], 4, 4, 4, 4, cv2.BORDER_CONSTANT),
                blur[1],
                cv2.TM_CCORR_NORMED,
            ).max()
            if iou > COPY_IOU or corr >= 0.985 or dist[i, j] <= 1:
                yield a, b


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
        if dataset in ("arabic", EXTERNAL):
            for cluster in by_dataset[dataset]:
                for writer in cluster:
                    if dataset == EXTERNAL:
                        splits[writer] = "chinese"
                    else:
                        n = int(writer.split("/")[1])
                        splits[writer] = "arabic" if n > 60 else "val" if n % 5 == 0 else "train"
            continue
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
    forgers = {}
    for r in rows:
        writer = r["writer"]
        split = splits.get(writer)
        if split not in {"train", "val", "test", "heldout", "arabic", "chinese"}:
            raise ValueError(f"Invalid split for {writer}")
        if (r["dataset"] == HELD_OUT) != (split == "heldout"):
            raise ValueError(f"Incorrect held-out assignment for {writer}")
        if (r["dataset"] == EXTERNAL) != (split == "chinese") or (split == "arabic") != (
            r["dataset"] == "arabic" and int(writer.split("/")[1]) > 60
        ):
            raise ValueError("Incorrect independent assignment")
        f = r.get("forger")
        if f and forgers.setdefault(f, split) != split:
            raise ValueError(f"Shared forger {f} crosses splits")
        if seen.setdefault(r["sha256"], split) != split:
            raise ValueError("An identical image crosses splits")
    for a, b in links:
        if splits[a] != splits[b]:
            raise ValueError(f"Linked writers cross splits: {a}, {b}")


def make_trials(rows: list[dict], splits: dict[str, str], usable: set[str]) -> dict:
    """Fixed reference draws and queries for every evaluation writer."""
    # "skilled" is the legacy targeted-query field name in trials.json.
    # The manifest and published Arabic results distinguish ungraded imitations.
    by_writer = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        if r["sha256"] in usable:
            by_writer[r["writer"]][r["kind"]].append(i)
    trials = {}
    for split in ("val", "test", "heldout", "arabic", "chinese"):
        writers = sorted(w for w in by_writer if splits[w] == split)
        by_dataset = defaultdict(list)
        for w in writers:
            by_dataset[w.split("/")[0]].append(w)
        for name, members in by_dataset.items():
            rng = random.Random(f"{SPLIT_SEED + 1}/{split}/{name}")
            for w in members:
                genuine = by_writer[w]["genuine"]
                skilled = [i for k in TARGETED for i in by_writer[w][k]]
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


def cache_digest(rows):
    h = hashlib.sha256()
    # Hash decoded pixels so equivalent PNG compression remains interchangeable.
    for r in rows:
        h.update(cached_image(r["sha256"]).tobytes())
    return h.hexdigest()


def index_digest(index):
    return hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()


def preflight():
    """Verify the completed audit before any optimizer or validation step."""
    audit = json.loads(AUDIT.read_text())
    if input_hashes() != audit["inputs"]:
        raise ValueError("Manifest, splits or trials changed after audit")
    rows = read_manifest()
    splits = json.loads(SPLITS.read_text())
    check_splits(rows, splits, audit["links"])
    if make_splits(rows, audit["links"]) != splits or make_trials(
        rows, splits, {r["sha256"] for r in rows}
    ) != json.loads(TRIALS.read_text()):
        raise ValueError("Nonreproducible assignment or trial")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image")
    index = load_cache_index()
    if audit["measurements"] != index_digest(index):
        raise ValueError("Image measurements changed after preparation")
    for row in rows:
        if hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Source file changed after preparation")
    if cache_digest(rows) != audit["pixels"]:
        raise ValueError("Cache changed after audit")
    return rows, splits


def prepare(rows, index, stats):
    stats["failed"] = dict(
        Counter(r["dataset"] for r in rows if "failed" in index["images"][r["sha256"]])
    )
    rows = [r for r in rows if "failed" not in index["images"][r["sha256"]]]
    pairs = list(copy_pairs(rows))
    print("Global candidates", len(pairs), flush=True)
    for group in within_writer_copies(rows):
        pairs.extend((group[0], i) for i in group[1:])
    links = []
    drop = set()
    # Near-identical masks consisting only of a narrow border are intake
    # failures, not evidence of a shared writer. Quarantine the entire family.
    borders = set()
    for group in connected(range(len(rows)), pairs):
        if len(group) < 2:
            continue
        if all(
            min(cv2.boundingRect(cached_image(rows[i]["sha256"]))[2:]) <= 0.25 * pre.CANVAS[0]
            for i in group
        ):
            borders.update(group)
            continue
        if len({(rows[i]["writer"], rows[i]["kind"]) for i in group}) > 1:
            drop.update(group)
            for i in group[1:]:
                a, b = rows[group[0]]["writer"], rows[i]["writer"]
                if a != b:
                    links.append((a, b))
        else:
            drop.update(group[1:])
    stats["near_removed"] = dict(Counter(rows[i]["dataset"] for i in drop))
    stats["border_failures"] = dict(Counter(rows[i]["dataset"] for i in borders))
    drop.update(borders)
    stats["links"] = sorted(set(links))
    rows = [r for i, r in enumerate(rows) if i not in drop]
    splits = make_splits(rows, stats["links"])
    # Protect the historical assignment even if new data or duplicate links
    # would perturb the seeded permutation of a collection.
    legacy = {w: part for w, part in splits.items() if w.split("/")[0] not in (EXTERNAL, "arabic")}
    if (
        hashlib.sha256(json.dumps(legacy, indent=0).encode()).hexdigest()
        != "bd1acf984d029e544c66bad4635b6aebf5f4e9f7637e606314d57d4f740bfc9d"
    ):
        raise ValueError("Historical writer assignments changed")
    # A shared forger belongs only to the most protected partition.
    order = ["train", "val", "test", "heldout", "arabic", "chinese"]
    owner = {}
    for r in rows:
        f = r["forger"]
        if f:
            owner[f] = max(owner.get(f, 0), order.index(splits[r["writer"]]))
    removed = Counter()
    kept = []
    for r in rows:
        part = splits[r["writer"]]
        if r["forger"] and owner[r["forger"]] != order.index(part):
            removed[r["dataset"] + "/" + part] += 1
        else:
            kept.append(r)
    stats["shared_forger_removed"] = dict(removed)
    rows = kept
    check_splits(rows, splits, stats["links"])
    trials = make_trials(rows, splits, {r["sha256"] for r in rows})
    if {t["split"] for t in trials.values()} != set(order[1:]):
        raise ValueError("Missing evaluation partition")
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    SPLITS.write_text(json.dumps(splits, indent=0))
    TRIALS.write_text(json.dumps(trials))
    stats.update(
        inputs=input_hashes(),
        pixels=cache_digest(rows),
        measurements=index_digest(index),
        writers=dict(Counter(splits.values())),
        trials=dict(Counter(t["split"] for t in trials.values())),
    )
    AUDIT.write_text(json.dumps(stats, indent=2))
    print(AUDIT.read_text())


def main():
    stats = {}
    rows = scan(stats)
    expected = {
        "cedar",
        "bhsig_bengali",
        "bhsig_hindi",
        "utsig",
        "sigcomp_dutch",
        HELD_OUT,
        "arabic",
        EXTERNAL,
    }
    if expected - set(stats["source_counts"]):
        raise SystemExit("Missing collections. See README.md.")
    AUDIT.unlink(missing_ok=True)
    prepare(rows, build_cache(rows, pre.CANVAS), stats)


if __name__ == "__main__":
    main()
