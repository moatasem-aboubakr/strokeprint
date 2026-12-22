"""API tests on validation writers' images (never test writers) through the real model."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from strokeprint import data, evaluate, server
from strokeprint.cache import cached_image
from strokeprint.preprocess import decode
from strokeprint.verify import THRESHOLDS

pytestmark = pytest.mark.skipif(
    not THRESHOLDS.exists() or not data.TRIALS.exists(), reason="needs weights and data"
)


def jpeg(path: str, blur: float = 0.0) -> bytes:
    bgr = cv2.cvtColor(decode(Path(path)), cv2.COLOR_RGB2BGR)
    if blur:
        bgr = cv2.GaussianBlur(bgr, (0, 0), blur)
    return cv2.imencode(".jpg", bgr)[1].tobytes()


@pytest.fixture(scope="module")
def client():
    client = TestClient(server.app)
    start_over(client)
    return client


def start_over(client):
    """Start over as the page does, and send the new session token with later calls."""
    client.headers["X-Session"] = client.post("/api/reset", headers={"X-Session": "new"}).json()[
        "token"
    ]


@pytest.fixture(scope="module")
def writers():
    rows = data.read_manifest()
    trials = json.loads(data.TRIALS.read_text())
    val = [t for t in trials.values() if t["split"] == "val"]
    return rows, val


def enrol(client, paths):
    reply = None
    for slot, path in enumerate(paths, start=1):
        reply = client.post(f"/api/reference/{slot}", content=jpeg(path)).json()
    return reply


def find_agreeing_writer(client, rows, val):
    for t in val:
        refs = [rows[i]["path"] for i in t["references"][0]]
        start_over(client)
        reply = enrol(client, refs)
        if reply["ready"]:
            return t, refs
    raise AssertionError("no validation writer has three agreeing references")


def test_genuine_triple_passes(client, writers):
    rows, val = writers
    _, refs = find_agreeing_writer(client, rows, val)
    reply = client.post("/api/reference/3", content=jpeg(refs[2])).json()
    assert reply["ok"] and reply["ready"]
    assert reply["message"] == "The references are good."
    assert all(s.startswith("data:image/png;base64,") for s in reply["slots"])


def test_outlier_is_named(client, writers):
    rows, val = writers
    t = find_agreeing_writer(client, rows, val)[0]
    other = next(o for o in val if o is not t and o["genuine"][0] != t["genuine"][0])
    reply = client.post("/api/reference/2", content=jpeg(rows[other["genuine"][0]]["path"])).json()
    assert not reply["ready"]
    assert reply["retake"] in ([2], [1, 2, 3])


def test_blurred_photo_is_refused_with_the_blur_message(client, writers):
    rows, val = writers
    # BHSig scans leave a margin around the ink, so the photo is not refused as cut off first.
    bhsig = next(t for t in val if rows[t["genuine"][0]]["dataset"].startswith("bhsig"))
    path = rows[bhsig["genuine"][0]]["path"]
    reply = client.post("/api/reference/1", content=jpeg(path, blur=12)).json()
    assert not reply["ok"]
    assert "blurry" in reply["problem"]
    assert reply["crop"].startswith("data:image/png;base64,")


def test_unreadable_upload_and_check_without_references(client):
    start_over(client)
    reply = client.post("/api/reference/1", content=b"not an image").json()
    assert not reply["ok"] and "not a photo" in reply["problem"]
    reply = client.post("/api/check", content=b"x").json()
    assert not reply["ok"] and "three matching references" in reply["message"]


def test_each_verdict_is_reachable(client, writers):
    rows, val = writers
    verifier = server.verifier()
    point = verifier.settings["thresholds"]
    wanted = {"same", "different", "not_sure"}
    seen = {}
    for t in val:
        refs = [rows[i]["path"] for i in t["references"][0]]
        start_over(client)
        if not enrol(client, refs)["ready"]:
            continue
        session = server.state["sessions"][client.headers["X-Session"]]
        embeddings = [r.embedding for r in session.references]
        for i in (
            [j for j in t["genuine"] if j not in t["references"][0]] + t["skilled"] + t["random"]
        ):
            photo = verifier.photo(decode(jpeg(rows[i]["path"])))
            if photo.problem:
                continue
            s = verifier.score(embeddings, photo.embedding)
            kind = (
                "same"
                if s >= point["t_accept"]
                else "different"
                if s < point["t_reject"]
                else "not_sure"
            )
            if kind in seen:
                continue
            reply = client.post("/api/check", content=jpeg(rows[i]["path"])).json()
            assert reply["ok"]
            seen[kind] = reply["verdict"]
            assert reply["verdict"] == kind
        if set(seen) == wanted:
            break
    assert set(seen) == wanted, seen
    assert np.all([v in server.VERDICTS for v in seen.values()])


def test_verifier_refuses_thresholds_from_other_weights_or_preprocessing(tmp_path):
    from strokeprint.verify import WEIGHTS, Verifier

    settings = json.loads(THRESHOLDS.read_text())
    for key in ("weights_hash", "preprocess_hash"):
        changed = tmp_path / f"{key}.json"
        changed.write_text(json.dumps({**settings, key: "0" * 16}))
        with pytest.raises(RuntimeError):
            Verifier(WEIGHTS, changed)


def test_app_and_cache_give_identical_canonical_bytes():
    from strokeprint.preprocess import preprocess

    rows = data.read_manifest()
    canvas = server.verifier().net.canvas
    for r in rows[:: len(rows) // 12]:
        fresh = preprocess(decode(Path(r["path"]).read_bytes()), canvas).image
        assert np.array_equal(fresh, cached_image(r["sha256"], canvas))


def test_app_verdicts_on_validation_writers_give_the_outcome_shares_calibration_reported():
    """Compare single-photo inference to the batched validation rates saved in the bundle."""
    verifier = server.verifier()
    point = verifier.settings["validation"]
    trials = {w: t for w, t in json.loads(data.TRIALS.read_text()).items() if t["split"] == "val"}
    rows = data.read_manifest()
    needed = sorted(
        {i for t in trials.values() for k in ("genuine", "skilled", "random") for i in t[k]}
    )
    shas = [rows[i]["sha256"] for i in needed]
    vectors = evaluate.embed(verifier.net, shas, verifier.net.canvas, verifier.device)
    vectors = dict(zip(needed, vectors, strict=True))
    verdicts, kinds, groups = [], [], []
    for writer, t in trials.items():
        group = data.GROUP.get(writer.split("/")[0], writer.split("/")[0])
        for draw in t["references"]:
            refs = [vectors[i] for i in draw]
            if verifier.agreement(refs) is not None:
                continue
            queries = {"genuine": [i for i in t["genuine"] if i not in draw]}
            queries |= {"skilled": t["skilled"], "random": t["random"]}
            for kind, indices in queries.items():
                verdicts += [verifier.verdict(refs, vectors[i]) for i in indices]
                kinds += [kind] * len(indices)
                groups += [group] * len(indices)
    verdicts, kinds, groups = np.array(verdicts), np.array(kinds), np.array(groups)
    for kind in ("genuine", "skilled", "random"):
        here = kinds == kind
        weights = evaluate.group_weights(groups[here])
        for outcome, share in point[kind].items():
            measured = np.average(verdicts[here] == outcome, weights=weights)
            assert measured == pytest.approx(share, abs=1e-3), (kind, outcome)


def test_arabic_attempts_use_the_calibrated_model(client, writers):
    """Exercise genuine and imitation uploads without assuming either is classified correctly."""
    rows, val = writers
    verifier = server.verifier()
    checked = set()
    for trial in val:
        if rows[trial["genuine"][0]]["dataset"] != "arabic":
            continue
        for refs in trial["references"]:
            start_over(client)
            if not enrol(client, [rows[i]["path"] for i in refs])["ready"]:
                continue
            enrolled = server.state["sessions"][client.headers["X-Session"]].references
            for kind in ("genuine", "skilled"):
                if kind in checked:
                    continue
                for i in trial[kind]:
                    if i in refs:
                        continue
                    image = jpeg(rows[i]["path"])
                    photo = verifier.photo(decode(image))
                    response = client.post("/api/check", content=image).json()
                    if photo.problem:
                        assert not response["ok"]
                        continue
                    assert response["verdict"] == verifier.verdict(
                        [p.embedding for p in enrolled], photo.embedding
                    )
                    checked.add(kind)
                    break
            if len(checked) == 2:
                return
    pytest.fail(f"Insufficient usable Arabic attempts: {checked}")


def test_replaying_an_enrolled_photo_requests_a_new_signing(client, writers):
    _, refs = find_agreeing_writer(client, *writers)
    response = client.post("/api/check", content=jpeg(refs[0])).json()
    assert not response["ok"]
    assert "reference photo" in response["problem"]
