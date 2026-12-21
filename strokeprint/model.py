"""The shared embedding network: one canonical image in, one L2-normalised embedding out."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from strokeprint.preprocess import CANVAS

EMBEDDING = 256
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class EmbeddingNet(nn.Module):
    """The compact encoder uses a downsampled mask. Full-size ResNet-34 bundles still load."""

    canvas = CANVAS

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        encoder = {
            "resnet18": torchvision.models.resnet18,
            "resnet34": torchvision.models.resnet34,
        }[backbone]
        self.backbone = encoder(weights="DEFAULT" if pretrained else None)
        self.head = nn.Linear(self.backbone.fc.in_features, EMBEDDING)
        self.backbone.fc = nn.Identity()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "resnet18":
            images = F.interpolate(images, size=(160, 320), mode="bilinear", align_corners=False)
        images = ((images - 0.449) / 0.226).expand(-1, 3, -1, -1)
        return F.normalize(self.head(self.backbone(images)), dim=1)


def save(net: EmbeddingNet, path: Path, extra: dict) -> None:
    # Plain JSON types only, so the checkpoint loads with weights_only=True.
    extra = json.loads(json.dumps(extra, default=float))
    torch.save({"backbone": net.backbone_name, "state": net.state_dict(), **extra}, path)


def load(path: Path, device: str, inputs: dict | None = None) -> EmbeddingNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if inputs is not None and checkpoint.get("inputs") != inputs:
        raise ValueError("Training data or splits changed. Train again before calibrating.")
    net = EmbeddingNet(checkpoint["backbone"], pretrained=False)
    net.load_state_dict(checkpoint["state"])
    return net.to(device).eval()
