import json

import cv2
import numpy as np
import pytest
import torch

from strokeprint import data, evaluate, metrics, train
from strokeprint.preprocess import CANVAS, preprocess


def test_forger_cannot_cross_partitions():
    rows = [
        {"writer": "a/1", "forger": "shared", "dataset": "a", "sha256": "hash1"},
        {"writer": "b/2", "forger": "shared", "dataset": "b", "sha256": "hash2"},
    ]
    with pytest.raises(ValueError, match="forger"):
        data.check_splits(rows, {"a/1": "train", "b/2": "val"}, [])


def test_arabic_and_chinese_cohorts_are_reserved():
    rows = [
        {"writer": f"arabic/{i:03d}", "dataset": "arabic", "sha256": str(i)} for i in range(1, 71)
    ]
    rows.append({"writer": "sigcomp_chinese/011", "dataset": "sigcomp_chinese", "sha256": "cn"})
    splits = data.make_splits(rows, [])
    data.check_splits(rows, splits, [])
    assert list(splits.values()).count("train") == 48
    assert list(splits.values()).count("val") == 12
    assert all(splits[f"arabic/{i:03d}"] == "arabic" for i in range(61, 71))
    assert splits["sigcomp_chinese/011"] == "chinese"
    splits["arabic/064"] = "train"
    with pytest.raises(ValueError, match="independent"):
        data.check_splits(rows, splits, [])


def test_duplicate_detection_on_transformed_scans(monkeypatch):
    rgb = np.full((*CANVAS, 3), 255, np.uint8)
    cv2.putText(rgb, "Original", (42, 132), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2, (12, 12, 12), 3)
    smaller = cv2.resize(rgb, (336, 168), interpolation=cv2.INTER_AREA)
    recolored = rgb.copy()
    recolored[:, :, 2] = 210
    jpeg = cv2.imdecode(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], 1)
    masks = [preprocess(x).image for x in (rgb, rgb[20:190, 10:395], smaller, recolored, jpeg)]
    monkeypatch.setattr(data, "cached_image", lambda key: masks[key])
    pairs = set(data.copy_pairs([{"sha256": i} for i in range(len(masks))]))
    assert {(0, i) for i in range(1, len(masks))} <= pairs


def test_preflight_rejects_stale_metadata(tmp_path, monkeypatch):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"inputs": {"manifest.csv": "before"}}))
    monkeypatch.setattr(data, "AUDIT", audit)
    monkeypatch.setattr(data, "input_hashes", lambda: {"manifest.csv": "after"})
    with pytest.raises(ValueError, match="changed"):
        data.preflight()


def test_episode_training_uses_three_independent_supports():
    w = torch.tensor([0] * 8 + [1] * 8)
    genuine = torch.tensor(([True] * 4 + [False] * 4) * 2)
    z = torch.zeros(16, 3)
    z[:4, 0] = 1
    z[8:12, 1] = 1
    z[~genuine, 2] = 1
    z.requires_grad_()
    loss = train.episode_loss(z, w, genuine)
    imitators = z.detach().clone()
    imitators[4:8] = z[0]
    assert train.episode_loss(imitators, w, genuine) > loss
    p = torch.randperm(len(w))
    assert torch.allclose(loss, train.episode_loss(z[p], w[p], genuine[p]))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_curve_ties_and_low_far():
    g = np.array([0.1, 0.9])
    a = np.array([0.1, 0.1])
    far, gar = metrics.roc(g, a)
    np.testing.assert_allclose(far, [0, 0, 1])
    np.testing.assert_allclose(gar, [0, 0.5, 1])
    assert metrics.discrimination(g, a) == {"auc": 0.75, "tar_at_far": {}}
    assert metrics.discrimination(g, np.tile(a, 100))["tar_at_far"]["0.01"] == 0.5


def test_end_to_end_counts_every_failure_once():
    table = {
        "score": np.tile([0.1, 0.4, 0.6, 0.1, 0.4, 0.6], 3),
        "triple": np.tile(np.arange(6), 3),
        "kind": np.repeat(["genuine", "skilled", "random"], 6),
        "repeated": np.zeros(18, dtype=bool),
        "intake": np.tile([0, 0, 0, 1, 1, 1], 3).astype(bool),
        "enrolled": np.tile([0, 1, 1, 1, 1, 1], 3).astype(bool),
    }
    passing = np.tile([0, 0, 1, 1, 1, 1], 3).astype(bool)
    out = evaluate.end_to_end(table, passing, {"t_accept": 0.5, "t_reject": 0.2})
    assert out["triples_intake_ok"] == 5
    for k in ("genuine", "skilled", "random"):
        assert out[k]["attempts"] == 6
        assert all(v == 1 for field, v in out[k].items() if field not in ("attempts", "query_copy"))
