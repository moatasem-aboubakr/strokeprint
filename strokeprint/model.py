"""The shared embedding network: one canonical image in, one L2-normalised embedding out."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from strokeprint.preprocess import CANVAS

EMBEDDING = 256
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SIGNET_S_WEIGHTS = Path("weights/signet_s.pth")
# Canvas each backbone expects. SigNet-S keeps its fully connected layers, which were
# trained on 150 x 220 inputs (Hafemann et al. 2017), so it needs that canvas.
CANVASES = {
    "resnet18": CANVAS,
    "resnet34": CANVAS,
    "signet": (155, 220),
    "signet_s": (150, 220),
}
IMAGENET_MEAN = 0.449
IMAGENET_STD = 0.226


def _conv_bn_relu(cin, cout, k, stride=1, pad=0):
    return nn.Sequential(
        OrderedDict(
            conv=nn.Conv2d(cin, cout, k, stride, pad, bias=False),
            bn=nn.BatchNorm2d(cout),
            relu=nn.ReLU(),
        )
    )


def _linear_bn_relu(cin, cout):
    return nn.Sequential(
        OrderedDict(fc=nn.Linear(cin, cout, bias=False), bn=nn.BatchNorm1d(cout), relu=nn.ReLU())
    )


class SigNetS(nn.Module):
    """Hafemann et al.'s SigNet layout; parameter names match the contrastive_sigver weights."""

    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            OrderedDict(
                conv1=_conv_bn_relu(1, 96, 11, stride=4),
                maxpool1=nn.MaxPool2d(3, 2),
                conv2=_conv_bn_relu(96, 256, 5, pad=2),
                maxpool2=nn.MaxPool2d(3, 2),
                conv3=_conv_bn_relu(256, 384, 3, pad=1),
                conv4=_conv_bn_relu(384, 384, 3, pad=1),
                conv5=_conv_bn_relu(384, 256, 3, pad=1),
                maxpool3=nn.MaxPool2d(3, 2),
            )
        )
        self.fc_layers = nn.Sequential(
            OrderedDict(fc1=_linear_bn_relu(256 * 3 * 5, 2048), fc2=_linear_bn_relu(2048, 2048))
        )

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x).flatten(1))


class SigNetDey(nn.Module):
    """SigNet of Dey et al. 2017, the pair-trained baseline; layer sizes from its Table 1."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 96, 11),
            nn.ReLU(),
            nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=2),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(96, 256, 5, padding=2),
            nn.ReLU(),
            nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=2),
            nn.MaxPool2d(3, 2),
            nn.Dropout(0.3),
            nn.Conv2d(256, 384, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Dropout(0.3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 128),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class EmbeddingNet(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        self.canvas = CANVASES[backbone]
        if backbone.startswith("resnet"):
            weights = "DEFAULT" if pretrained else None
            net = getattr(torchvision.models, backbone)(weights=weights)
            width = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif backbone == "signet_s":
            net = SigNetS()
            if pretrained:
                state = torch.load(SIGNET_S_WEIGHTS, map_location="cpu", weights_only=True)[0]
                net.load_state_dict(state)
            self.backbone, width = net, 2048
        else:
            net = SigNetDey()
            net(torch.zeros(1, 1, *self.canvas))
            self.backbone, width = net, 128
        # Dey et al.'s SigNet is trained with contrastive loss on its own 128-d output.
        self.head = nn.Identity() if backbone == "signet" else nn.Linear(width, EMBEDDING)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, 1, H, W) floats in [0, 1], ink bright on a zero background."""
        if self.backbone_name.startswith("resnet"):
            # ImageNet weights expect three normalised channels; the canonical image stays one
            # channel and this is the network's own input layer, not image preprocessing.
            images = ((images - IMAGENET_MEAN) / IMAGENET_STD).expand(-1, 3, -1, -1)
        return F.normalize(self.head(self.backbone(images)), dim=1)


def save(net: EmbeddingNet, path: Path, extra: dict) -> None:
    # Plain JSON types only, so the checkpoint loads with weights_only=True.
    extra = json.loads(json.dumps(extra, default=float))
    torch.save({"backbone": net.backbone_name, "state": net.state_dict(), **extra}, path)


def load(path: Path, device: str) -> EmbeddingNet:
    # Checkpoints written before `save` converted numpy floats hold numpy scalars in their
    # metadata; these are the only types the safe loader is allowed beyond its defaults.
    allowed = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.StrDType]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = EmbeddingNet(checkpoint["backbone"], pretrained=False)
    net.load_state_dict(checkpoint["state"])
    return net.to(device).eval()
