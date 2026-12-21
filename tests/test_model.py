import itertools

import pytest
import torch

from strokeprint.model import EmbeddingNet
from strokeprint.train import WriterBatches, ranking_loss, triplet_mask


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs mps")
@pytest.mark.parametrize("backbone", ["resnet18", "resnet34"])
def test_cpu_and_mps_give_the_same_embeddings(backbone):
    torch.manual_seed(0)
    net = EmbeddingNet(backbone, pretrained=False).eval()
    images = (torch.rand(4, 1, *net.canvas) > 0.9).float()
    with torch.no_grad():
        cpu = net(images)
        mps = net.to("mps")(images.to("mps")).cpu()
    assert torch.allclose((cpu * mps).sum(dim=1), torch.ones(4), atol=1e-4)


def test_forgeries_are_never_anchors_or_positives():
    writers = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    genuine = torch.tensor([True, True, False, False, True, True, False, False])
    valid = triplet_mask(writers, genuine)
    for a, p, n in itertools.product(range(8), repeat=3):
        if valid[a, p, n]:
            assert genuine[a] and genuine[p] and a != p and writers[a] == writers[p]
            assert not (writers[n] == writers[a] and genuine[n])
    assert valid[0, 1, 2] and valid[0, 1, 4]
    assert valid[0, 1, 5] and valid[0, 1, 3]
    assert not valid[2, 3, 0] and not valid[0, 2, 4] and not valid[0, 0, 4]


def test_batches_hold_k_genuine_and_k_forged_per_writer():
    rows = []
    for dataset, writers in (("cedar", 6), ("utsig", 6)):
        for w in range(writers):
            rows += [{"dataset": dataset, "writer": f"{dataset}/{w}", "label": "genuine"}] * 5
            rows += [{"dataset": dataset, "writer": f"{dataset}/{w}", "label": "forged"}] * 5
    sampler = WriterBatches(rows, writers_per_batch=4, per_writer=3, steps=20, seed=0)
    for batch in sampler:
        writers = {rows[i]["writer"] for i, _ in batch}
        assert len(writers) == 4
        for w in writers:
            labels = [rows[i]["label"] for i, _ in batch if rows[i]["writer"] == w]
            assert labels.count("genuine") == 3 and labels.count("forged") == 3


def test_insufficient_writers_cannot_stall_training():
    with pytest.raises(ValueError, match="eligible writers"):
        WriterBatches([], writers_per_batch=2, per_writer=2, steps=1, seed=0)


def test_resume_requires_matching_data_and_configuration(tmp_path, monkeypatch):
    from argparse import Namespace

    from strokeprint import data, train

    for name in ("MANIFEST", "SPLITS", "TRIALS"):
        path = tmp_path / name
        path.write_text("initial")
        monkeypatch.setattr(data, name, path)
    args = Namespace(seed=1)
    checkpoint = {"identity": train.run_identity(args)}
    train.check_resume(checkpoint, train.run_identity(args))
    with pytest.raises(ValueError):
        train.check_resume(checkpoint, train.run_identity(Namespace(seed=2)))
    data.SPLITS.write_text("changed")
    with pytest.raises(ValueError):
        train.check_resume(checkpoint, train.run_identity(args))


def test_bundle_rejects_device_mismatch(tmp_path):
    from strokeprint import verify

    path = tmp_path / "weights"
    path.write_bytes(b"model")
    settings = {
        "weights_hash": verify.file_hash(path),
        "preprocess_hash": verify.preprocess_hash(),
        "device": "cpu",
    }
    with pytest.raises(RuntimeError, match="mps"):
        verify.check_bundle(settings, path, "mps")


def test_ranking_penalizes_an_impostor_closer_than_the_genuine_pair():
    writers = torch.tensor([1, 1, 1])
    genuine = torch.tensor([True, True, False])
    good = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    loss = ranking_loss(good, writers, genuine)
    assert loss < ranking_loss(good[[0, 2, 1]], writers, genuine)
    loss.backward()
    assert torch.isfinite(good.grad).all()


def test_calibration_cannot_mix_a_model_and_another_split(tmp_path):
    from strokeprint.model import load

    path = tmp_path / "model.pth"
    torch.save({"inputs": {"splits.json": "training"}}, path)
    with pytest.raises(ValueError, match="splits changed"):
        load(path, "cpu", {"splits.json": "different"})
