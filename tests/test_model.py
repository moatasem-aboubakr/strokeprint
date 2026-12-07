import itertools

import pytest
import torch

from strokeprint.model import EmbeddingNet
from strokeprint.train import WriterBatches, triplet_mask


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs mps")
@pytest.mark.parametrize("backbone", ["resnet18", "signet_s"])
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
