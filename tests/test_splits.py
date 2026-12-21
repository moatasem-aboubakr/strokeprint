import json
from collections import defaultdict

import pytest

from strokeprint import data


def synthetic_rows():
    rows = []
    for dataset, writers in (("cedar", 20), ("utsig", 30), ("sohi", 10)):
        for w in range(writers):
            for kind, n in (("genuine", 5), ("skilled", 5)):
                for i in range(n):
                    rows.append(
                        {
                            "writer": f"{dataset}/{w}",
                            "dataset": dataset,
                            "kind": kind,
                            "sha256": f"{dataset}-{w}-{kind}-{i}",
                        }
                    )
    return rows


def test_every_writer_lands_in_exactly_one_split_with_planned_shares():
    rows = synthetic_rows()
    splits = data.make_splits(rows, [])
    data.check_splits(rows, splits, [])
    utsig = [s for w, s in splits.items() if w.startswith("utsig/")]
    assert utsig.count("train") == 18 and utsig.count("val") == 6 and utsig.count("test") == 6
    assert all(s == "heldout" for w, s in splits.items() if w.startswith("sohi/"))


def test_linked_writers_share_a_split():
    rows = synthetic_rows()
    links = [("utsig/1", "utsig/2"), ("utsig/2", "utsig/3"), ("cedar/4", "cedar/9")]
    splits = data.make_splits(rows, links)
    assert splits["utsig/1"] == splits["utsig/2"] == splits["utsig/3"]
    assert splits["cedar/4"] == splits["cedar/9"]


def test_identical_image_across_splits_is_caught():
    rows = synthetic_rows()
    splits = data.make_splits(rows, [])
    a = next(w for w, s in splits.items() if s == "train")
    b = next(w for w, s in splits.items() if s == "test")
    rows.append({"writer": b, "dataset": b.split("/")[0], "kind": "genuine", "sha256": f"{a}-x"})
    rows.append({"writer": a, "dataset": a.split("/")[0], "kind": "genuine", "sha256": f"{a}-x"})
    with pytest.raises(ValueError):
        data.check_splits(rows, splits, [])


@pytest.mark.skipif(not data.SPLITS.exists(), reason="needs data/splits.json")
def test_saved_splits_and_trials_never_cross_writers():
    rows = data.read_manifest()
    splits = json.loads(data.SPLITS.read_text())
    data.check_splits(rows, splits, [])
    trials = json.loads(data.TRIALS.read_text())
    for writer, t in trials.items():
        assert splits[writer] == t["split"]
        assert all(rows[i]["writer"] == writer for i in t["genuine"] + t["skilled"])
        for i in t["random"]:
            other = rows[i]["writer"]
            assert other != writer and splits[other] == t["split"]
            assert rows[i]["dataset"] == rows[t["genuine"][0]]["dataset"]
            assert rows[i]["kind"] == "genuine"
        assert all(rows[i]["kind"] != "opposite_hand" for i in t["skilled"])
        for refs in t["references"]:
            assert len(set(refs)) == data.REFERENCES and set(refs) <= set(t["genuine"])
    per_split = defaultdict(set)
    for writer, split in splits.items():
        per_split[split].add(writer)
    names = list(per_split)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not per_split[a] & per_split[b]


@pytest.mark.skipif(not data.SPLITS.exists(), reason="needs data/splits.json")
def test_no_copies_of_one_image_remain_within_an_evaluation_writer():
    rows = data.read_manifest()
    trials = json.loads(data.TRIALS.read_text())
    writers = sorted(trials)[::10]
    subset = [r for r in rows if r["writer"] in set(writers)]
    assert data.within_writer_copies(subset) == []


def test_no_trial_without_an_independent_random_writer():
    rows = [r for r in synthetic_rows() if r["writer"] == "cedar/0"]
    assert data.make_trials(rows, {"cedar/0": "val"}, {r["sha256"] for r in rows}) == {}


def test_cache_write_failure_is_reported(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from strokeprint import cache

    image = np.zeros((2, 2), dtype=np.uint8)
    monkeypatch.setattr(cache, "CACHE", tmp_path)
    monkeypatch.setattr(cache.pre, "decode", lambda path: image)
    monkeypatch.setattr(cache.pre, "preprocess", lambda *args: SimpleNamespace(image=image))
    monkeypatch.setattr(cache.cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError, match="Cannot write"):
        cache._cache_one(("photo", "abc", image.shape))
