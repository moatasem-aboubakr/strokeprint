"""The model, thresholds and checks behind the app: embed photos, check references, verify."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from strokeprint import quality
from strokeprint.cache import preprocess_hash
from strokeprint.model import load
from strokeprint.preprocess import NoSignature, preprocess

WEIGHTS = Path("weights/model.pth")
THRESHOLDS = WEIGHTS.with_name("thresholds.json")


@dataclass
class Photo:
    canonical: np.ndarray | None
    embedding: np.ndarray | None
    problem: str | None


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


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


def check_bundle(settings: dict, weights: Path, device: str) -> None:
    if settings["weights_hash"] != file_hash(weights):
        raise RuntimeError("Thresholds were calibrated for other weights")
    if settings["preprocess_hash"] != preprocess_hash():
        raise RuntimeError("Thresholds were calibrated with other preprocessing")
    if settings["device"] != device:
        raise RuntimeError(f"Thresholds were not calibrated on {device}")


class Verifier:
    def __init__(self, weights: Path = WEIGHTS, thresholds: Path = THRESHOLDS):
        self.settings = json.loads(thresholds.read_text())
        self.device = self.settings["device"]
        check_bundle(self.settings, weights, self.device)
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("thresholds were calibrated on mps, which is not available")
        self.net = load(weights, self.device)
        # The first forward pass on mps builds its kernels and takes far longer than the ones
        # after it; doing it here keeps that wait out of the person's first photo.
        self.embed(np.zeros(self.net.canvas, np.uint8))

    @torch.no_grad()
    def embed(self, canonical: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(canonical).float().div(255)[None, None].to(self.device)
        return self.net(tensor)[0].cpu().numpy()

    def photo(self, rgb: np.ndarray) -> Photo:
        try:
            canonical = preprocess(rgb, self.net.canvas)
        except NoSignature:
            return Photo(None, None, "no_signature")
        measurements = canonical.measurements | {"outline": quality.outline(canonical.image)}
        problem = quality.photo_problem(measurements, self.settings["photo_limits"])
        embedding = None if problem else self.embed(canonical.image)
        return Photo(canonical.image, embedding, problem)

    def agreement(self, references: list[np.ndarray]) -> tuple | None:
        limits = self.settings["agreement_limit"], self.settings["copy_limit"]
        return quality.agreement(np.stack(references), *limits)

    def score(self, references: list[np.ndarray], query: np.ndarray) -> float:
        return score_query(
            np.stack(references), query, self.settings["rule"], self.settings["beta"]
        )

    def verdict(self, references: list[np.ndarray], query: np.ndarray) -> str:
        """Return "same", "different" or "not_sure" from the calibrated thresholds."""
        point = self.settings["operating_points"][self.settings["chosen_far"]]
        s = self.score(references, query)
        if s >= point["t_accept"]:
            return "same"
        if s < point["t_reject"]:
            return "different"
        return "not_sure"
