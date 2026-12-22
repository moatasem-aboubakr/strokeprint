"""Small, fixed-budget validation probes. No holdout scores or deployable checkpoints."""

import argparse
import json
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

from strokeprint import data, evaluate
from strokeprint.cache import cached_image
from strokeprint.model import DEVICE
from strokeprint.train import WriterBatches, episode_loss, ranking_loss, triplet_mask


def objectives(z, writer, genuine, loss):
    if loss == "episode":
        return episode_loss(z, writer, genuine)
    if loss == "ranking":
        return ranking_loss(z, writer, genuine)
    sim = z @ z.T
    mask = triplet_mask(writer, genuine)
    pos = mask.any(2)
    neg = mask.any(1)
    if loss == "triplet":
        return F.relu(sim[:, None, :] - sim[:, :, None] + 0.15)[mask].mean()
    if loss == "contrastive":
        return (1 - sim[pos]).mean() + F.relu(sim[neg] - 0.3).mean()
    if loss == "supcon":
        logits = sim / 0.07
        denom = logits.masked_fill(~(pos | neg), -1e6).logsumexp(1)
        return (denom[:, None] - logits)[pos].mean()
    if loss == "circle":
        margin = 0.25
        ap = F.relu(1 + margin - sim.detach())
        an = F.relu(sim.detach() + margin)
        p = (-64 * ap * (sim - 1 + margin)).masked_fill(~pos, -1e6)
        n = (64 * an * (sim - margin)).masked_fill(~neg, -1e6)
        return F.softplus(p.logsumexp(1) + n.logsumexp(1))[genuine].mean()
    if loss == "multi_similarity":
        positive = torch.log1p((torch.exp(-2 * (sim - 0.5)) * pos).sum(1)) / 2
        negative = torch.log1p((torch.exp(40 * (sim - 0.5)) * neg).sum(1)) / 40
        return (positive + negative)[genuine].mean()
    raise ValueError(loss)


@torch.no_grad()
def encode(name, rows, height):
    if name == "dinov2":
        import timm

        net = timm.create_model(
            "vit_small_patch14_dinov2", pretrained=False, num_classes=0, dynamic_img_size=True
        )
        state = torch.hub.load_state_dict_from_url(
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
            file_name="dinov2_vits14-b938bf1b.pth",
            check_hash=True,
            weights_only=True,
            map_location="cpu",
        )
        state.pop("mask_token")
        net.load_state_dict(state)
    else:
        net = models.get_model(name, weights="DEFAULT")
    if hasattr(net, "fc"):
        net.fc = torch.nn.Identity()
    elif hasattr(net, "classifier"):
        net.classifier[-1] = torch.nn.Identity()
    net.eval().to(DEVICE)
    features = []
    for start in range(0, len(rows), 64):
        x = np.stack([cached_image(r["sha256"]) for r in rows[start : start + 64]])
        x = torch.from_numpy(x).to(DEVICE).float()[:, None] / 255
        x = F.interpolate(x, (height, 2 * height), mode="bilinear", align_corners=False)
        features.append(net(((x - 0.449) / 0.226).expand(-1, 3, -1, -1)).cpu())
    return F.normalize(torch.cat(features))


def probe(train, val, trials, name, height, extra=False):
    x = encode(name, train + val, height)

    def report(z):
        vectors = dict(enumerate(z.detach().numpy()))
        table = evaluate.score_trials(vectors, trials)
        return evaluate.selection(table)

    print(name, height, "frozen", report(x[len(train) :]), flush=True)
    writer = torch.tensor(np.unique([r["writer"] for r in train], return_inverse=True)[1])
    genuine = torch.tensor([r["label"] == "genuine" for r in train])
    losses = ["episode", "ranking", "triplet", "contrastive", "supcon", "multi_similarity"]
    if extra:
        losses = ["arcface", "circle", "slow", "fast"]
    elif name != "resnet18" or height != 128:
        losses = ["episode"]
    for loss in losses:
        for seed in range(3):
            torch.manual_seed(seed)
            head = torch.nn.Linear(x.shape[1], 256)
            params = list(head.parameters())
            if loss == "arcface":
                centers = torch.nn.Parameter(torch.randn(int(writer.max()) + 1, 256) * 0.05)
                params.append(centers)
            lr = {"slow": 0.0005, "fast": 0.0045}.get(loss, 0.0015)
            opt = torch.optim.AdamW(params, lr=lr)
            batches = WriterBatches(train, 4, 4, 240, seed)
            for batch in batches:
                i = [i for i, _ in batch]
                z = F.normalize(head(x[i]))
                if loss == "arcface":
                    # Only genuine examples have a known author.
                    labels = writer[i][genuine[i]]
                    cosine = z[genuine[i]] @ F.normalize(centers).T
                    theta = torch.acos(cosine.clamp(-0.99999, 0.99999))
                    logits = 32 * torch.cos(theta + 0.3 * F.one_hot(labels, len(centers)))
                    objective = F.cross_entropy(logits, labels)
                else:
                    rule = "episode" if loss in ("slow", "fast") else loss
                    objective = objectives(z, writer[i], genuine[i], rule)
                opt.zero_grad()
                objective.backward()
                opt.step()
            print(name, height, loss, seed, report(F.normalize(head(x[len(train) :]))), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extra",
        action="store_true",
        help="Additional losses, step sizes and DINOv2 (requires timm)",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows, splits = data.preflight()
    by_writer = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if splits[row["writer"]] == "train" and row["kind"] != "opposite_hand":
            by_writer[row["writer"]][row["label"]].append(row)
    rng = random.Random(0)
    train = []
    for group in by_writer.values():
        if min(len(group[k]) for k in ("genuine", "forged")) >= 4:
            for label in ("genuine", "forged"):
                train.extend(rng.sample(group[label], 4))
    # Preserve the full validation protocol. Indices are local to val vectors.
    trials = {w: t for w, t in json.loads(data.TRIALS.read_text()).items() if t["split"] == "val"}
    val = [r for r in rows if splits[r["writer"]] == "val"]
    ids = {r["sha256"]: i for i, r in enumerate(val)}

    def remap(indices):
        return [ids[rows[i]["sha256"]] for i in indices]

    for t in trials.values():
        for key in ("skilled", "genuine", "random"):
            t[key] = remap(t[key])
        t["references"] = [remap(draw) for draw in t["references"]]
    print(len(train), len(val), flush=True)
    if args.extra:
        probe(train, val, trials, "resnet18", 128, extra=True)
        probe(train, val, trials, "dinov2", 126)
        return
    for name in ["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny", "convnext_small"]:
        probe(train, val, trials, name, 128)
    probe(train, val, trials, "resnet18", 224)


if __name__ == "__main__":
    main()
