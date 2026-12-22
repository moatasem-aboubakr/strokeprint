"""Train the embedding network on training writers with writer-balanced batches."""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from strokeprint import data, evaluate
from strokeprint.cache import cached_image, preprocess_hash
from strokeprint.model import DEVICE, EmbeddingNet, save

RUNS = Path("runs")
# Warm up the projection before updating residual blocks.
FROZEN_STEPS = 60


def episode_loss(embeddings, writers, genuine):
    """For each genuine query use the other three signings as support.

    Compare with every negative, and add a shared decision boundary on targeted
    attacks. The latter also penalizes globally high scores on easy-to-imitate writers.
    """
    same = writers[:, None] == writers[None, :]
    support = (same & genuine[None, :]).float()
    support.fill_diagonal_(0)
    centroid = support @ embeddings / 3
    scores = centroid @ embeddings.T
    agreement = (3 * centroid.square().sum(1) - 1) / 2
    adjusted = scores - 0.5 * agreement[:, None]
    positive = adjusted.diagonal()
    negative = ~(same & genuine[None, :])
    margins = (adjusted - positive[:, None] + 0.15) / 0.07
    ranking = torch.log1p(margins.masked_fill(~negative, -torch.inf).exp().sum(1))
    # Soft decision loss on the same scale as the cosine margin.
    target = same & ~genuine[None, :]
    real = torch.nn.functional.softplus((0.30 - positive) / 0.07)
    fake = torch.nn.functional.softplus((adjusted - 0.30) / 0.07)
    boundary = real + (fake * target).sum(1) / target.sum(1).clamp_min(1)
    return ((ranking + boundary) * genuine).sum() / genuine.sum()


def triplet_mask(writers, genuine):
    same = writers[:, None] == writers[None, :]
    positive = same & genuine[:, None] & genuine[None, :]
    positive.fill_diagonal_(False)
    negative = ~(same & genuine[None, :])
    return positive[:, :, None] & negative[:, None, :]


def ranking_loss(embeddings, writers, genuine):
    """Each positive competes with all negatives, emphasizing the closest impostors."""
    similarity = embeddings @ embeddings.T
    valid = triplet_mask(writers, genuine)
    logits = (similarity[:, None, :] - similarity[:, :, None] + 0.15) / 0.07
    losses = torch.log1p(logits.masked_fill(~valid, -torch.inf).exp().sum(-1))
    return losses.sum() / valid.any(-1).sum()


class TrainImages(Dataset):
    def __init__(self, rows, seed):
        self.rows, self.seed = rows, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        index, draw = item
        rng = np.random.default_rng((self.seed, index, draw))
        image = cached_image(self.rows[index]["sha256"])
        h, w = image.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-4, 4), rng.uniform(0.9, 1.02))
        matrix[:, 2] += rng.uniform(-0.02, 0.02, 2) * [w, h]
        image = cv2.warpAffine(image, matrix, (w, h))
        if rng.random() < 0.3:
            op = cv2.dilate if rng.random() < 0.5 else cv2.erode
            changed = op(image, np.ones((2, 2), np.uint8))
            if changed.any():
                image = changed
        return torch.from_numpy(image).float().div(255).unsqueeze(0), index


class WriterBatches(Sampler):
    """P writers per batch, each with K genuine signatures and K targeted attacks.

    Writers are drawn by first drawing a dataset group uniformly, so the largest dataset does
    not dominate. Forgeries are only ever negatives.
    """

    def __init__(self, rows, writers_per_batch, per_writer, steps, seed):
        self.p, self.k, self.steps, self.seed = writers_per_batch, per_writer, steps, seed
        self.epoch = 0
        self.by_group = defaultdict(lambda: defaultdict(lambda: ([], [])))
        for i, r in enumerate(rows):
            group = data.GROUP.get(r["dataset"], r["dataset"])
            self.by_group[group][r["writer"]][0 if r["label"] == "genuine" else 1].append(i)
        # A writer needs K independent signings and a forgery to enter the sampler.
        # SigComp2011 writers whose forgers also forged evaluation writers have none left.
        for writers in self.by_group.values():
            for w in [w for w, (g, f) in writers.items() if len(g) < self.k or not f]:
                del writers[w]
        self.by_group = {g: writers for g, writers in self.by_group.items() if writers}
        if self.p < 1 or self.k < 2 or sum(map(len, self.by_group.values())) < self.p:
            raise ValueError("Need enough eligible writers and at least two genuine samples each")
        self.members = {g: sorted(writers) for g, writers in self.by_group.items()}

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = random.Random(self.seed * 1000 + self.epoch)
        self.epoch += 1
        groups = sorted(self.by_group)
        for step in range((self.epoch - 1) * self.steps, self.epoch * self.steps):
            batch = []
            chosen = set()
            while len(chosen) < self.p:
                group = rng.choice(groups)
                writer = rng.choice(self.members[group])
                if writer in chosen:
                    continue
                chosen.add(writer)
                genuine, forged = self.by_group[group][writer]
                batch += [(i, step) for i in rng.sample(genuine, min(self.k, len(genuine)))]
                batch += [
                    (i, step)
                    for i in (
                        rng.sample(forged, self.k)
                        if len(forged) >= self.k
                        else rng.choices(forged, k=self.k)
                    )
                ]
            yield batch


def run_identity(args):
    """Bind a restart to its original data, preprocessing and training schedule."""
    return {
        "args": vars(args),
        "preprocessing": preprocess_hash(),
        "inputs": data.input_hashes(),
    }


def check_resume(checkpoint, identity):
    if checkpoint.get("identity") != identity:
        raise ValueError("Checkpoint configuration or data changed or unknown. Use a new --name.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="episode")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--loss", choices=("ranking", "episode"), default="episode")
    parser.add_argument(
        "--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet18"
    )
    parser.add_argument("--height", type=int, default=160)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--writers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)

    torch.manual_seed(args.seed)
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    if args.epochs * args.steps_per_epoch <= FROZEN_STEPS or args.writers < 1 or args.lr <= 0:
        parser.error("Use positive learning rate and writer count and more than 60 updates.")
    device = DEVICE
    rows, splits = data.preflight()
    identity = run_identity(args)
    last = run / "last.pth"
    checkpoint = None
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        check_resume(checkpoint, identity)
    train_rows = [
        r for r in rows if splits[r["writer"]] == "train" and r["kind"] != "opposite_hand"
    ]
    net = EmbeddingNet(args.backbone, pretrained=checkpoint is None, height=args.height).to(
        device, memory_format=torch.channels_last
    )
    mixed = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    objective = episode_loss if args.loss == "episode" else ranking_loss
    canvas = net.canvas
    optimiser = torch.optim.AdamW(
        [
            {"params": net.backbone.parameters(), "lr": args.lr},
            {"params": net.head.parameters(), "lr": args.lr * 10},
        ],
        weight_decay=0.01,
    )
    total = args.epochs * args.steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=[g["lr"] for g in optimiser.param_groups],
        total_steps=total,
        pct_start=0.1,
    )
    sampler = WriterBatches(train_rows, args.writers, 4, args.steps_per_epoch, args.seed)
    loader = DataLoader(
        TrainImages(train_rows, args.seed),
        batch_sampler=sampler,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers else None,
    )
    writer_ids = {w: i for i, w in enumerate(sorted({r["writer"] for r in train_rows}))}
    row_writer = torch.tensor([writer_ids[r["writer"]] for r in train_rows])
    row_genuine = torch.tensor([r["label"] == "genuine" for r in train_rows])
    start_epoch, best, step = 0, -1.0, 0
    if checkpoint is not None:
        net.load_state_dict(checkpoint["state"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        scaler.load_state_dict(checkpoint["scaler"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, best, step = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["step"]
        sampler.epoch = start_epoch
    log = run / "log.jsonl"
    for epoch in range(start_epoch, args.epochs):
        net.train()
        began = time.perf_counter()
        losses = []
        for images, index in loader:
            frozen = step < FROZEN_STEPS
            net.backbone.requires_grad_(not frozen).train(not frozen)
            with torch.autocast("cuda", enabled=mixed):
                emb = net(images.to(device))
            loss = objective(
                emb.float(), row_writer[index].to(device), row_genuine[index].to(device)
            )
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimiser)
            scaler.update()
            if scale <= scaler.get_scale():
                scheduler.step()
            step += 1
            losses.append(loss.detach())
            if step % 60 == 0:
                print(
                    step,
                    float(torch.stack(losses).mean()),
                    round(time.perf_counter() - began, 2),
                    flush=True,
                )
        seconds = time.perf_counter() - began
        report = evaluate.validation_report(net, canvas, device)
        entry = {
            "epoch": epoch,
            "step": step,
            "loss": float(torch.stack(losses).mean()),
            "images_per_second": len(losses) * images.shape[0] / seconds,
            **report,
        }
        print(json.dumps(entry), flush=True)
        with log.open("a") as stream:
            stream.write(json.dumps(entry) + "\n")
        score = report["selection_gar_at_1pct"]
        extra = {
            "preprocessing": identity["preprocessing"],
            "inputs": identity["inputs"],
            "epoch": epoch,
            "args": vars(args),
        }
        if score > best:
            best = score
            save(net, run / "best.pth", {**extra, "validation": report})
        temporary = last.with_suffix(".tmp")
        torch.save(
            {
                "identity": identity,
                "state": net.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best": best,
                "step": step,
            },
            temporary,
        )
        temporary.replace(last)


if __name__ == "__main__":
    main()
