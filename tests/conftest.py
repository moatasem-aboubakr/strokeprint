import json
import os
from pathlib import Path

import pytest
import torch

from strokeprint import server
from strokeprint.cache import preprocess_hash
from strokeprint.model import EmbeddingNet, save
from strokeprint.verify import THRESHOLDS, Verifier, file_hash

# Paths in the code and in the manifest are relative to the repository root; from anywhere else
# the tests that need weights/ or data/ would skip without saying why.
os.chdir(Path(__file__).resolve().parents[1])


@pytest.fixture(scope="session")
def app_model(tmp_path_factory) -> Verifier:
    """The installed model, or, where weights/ is absent (as in CI), an untrained network with
    made-up thresholds. The stand-in is enough for the server and page tests, which test
    sessions, limits and messages; it says nothing about verification."""
    if THRESHOLDS.exists():
        return server.verifier()
    folder = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    save(EmbeddingNet("resnet18", pretrained=False), folder / "model.pth", {})
    stand_in = {
        "weights_hash": file_hash(folder / "model.pth"),
        "preprocess_hash": preprocess_hash(),
        "device": "cpu",
        "rule": "mean",
        "beta": 0.5,
        "agreement_limit": 0.0,
        "copy_limit": 0.9999,
        "photo_limits": {
            "min_sharpness": 0.0,
            "min_box_long_side_px": 0,
            "min_contrast_to_noise": 0.0,
            "max_outline": 0.5,
        },
        "chosen_far": "stand-in",
        "operating_points": {"stand-in": {"t_accept": 0.45, "t_reject": 0.0}},
    }
    (folder / "thresholds.json").write_text(json.dumps(stand_in))
    server.state["verifier"] = Verifier(folder / "model.pth", folder / "thresholds.json")
    return server.state["verifier"]


@pytest.fixture
def one_drawing_three_times(app_model, monkeypatch):
    """The HTTP and page tests enrol one synthetic drawing three times, which the copy check
    rightly refuses as one signing; they test sessions, limits and messages, not agreement."""
    monkeypatch.setitem(app_model.settings, "copy_limit", 1.01)
