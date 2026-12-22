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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(references: np.ndarray, queries: np.ndarray, correction=None) -> np.ndarray:
    """Mean query similarity, adjusted for the consistency of the three references."""
    if len(references) != 3:
        raise ValueError("Exactly three references required")
    pairs = (references @ references.T)[np.triu_indices(len(references), 1)]
    result = (queries @ references.T).mean(axis=-1).astype(float) - 0.5 * float(pairs.mean())
    if correction is not None:
        result = result + (queries - references.mean(0)) @ np.asarray(correction)
    return result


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
        lock = thresholds.with_name("evaluation.lock")
        if lock.exists() and json.loads(lock.read_text())["settings_sha256"] != file_hash(
            thresholds
        ):
            raise RuntimeError("Settings differ from the evaluated bundle")
        correction = self.settings.get("correction")
        if correction is not None and (
            np.shape(correction) != (256,) or not np.isfinite(correction).all()
        ):
            raise RuntimeError("Invalid scoring correction")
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
        return float(scores(np.stack(references), query, self.settings.get("correction")))

    def repeated(self, references, query):
        return bool(np.max(np.stack(references) @ query) > self.settings["copy_limit"])

    def verdict(self, references: list[np.ndarray], query: np.ndarray) -> str:
        """Return "same", "different" or "not_sure" from the calibrated thresholds."""
        point = self.settings["thresholds"]
        s = self.score(references, query)
        if s >= point["t_accept"]:
            return "same"
        if s < point["t_reject"]:
            return "different"
        return "not_sure"
