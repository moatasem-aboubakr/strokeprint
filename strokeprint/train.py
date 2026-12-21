"""Train the embedding network on training writers with writer-balanced batches."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from strokeprint import data, evaluate
from strokeprint.cache import cached_image, preprocess_hash
from strokeprint.losses import contrastive_loss, cotuplet_loss, triplet_loss
from strokeprint.model import DEVICE, EmbeddingNet, save
from strokeprint.preprocess import NoSignature, decode, preprocess

RUNS = Path("runs")
# Steps of stage 1 (backbone frozen) and writers per batch; the same in every run.
FROZEN_STEPS = 150
WRITERS_PER_BATCH = 8


def augment(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Imitate the camera and the paper, never the hand: no elastic warps or strong shear."""
    paper = tuple(float(v) for v in np.percentile(rgb.reshape(-1, 3), 95, axis=0))
    pad = max(rgb.shape[:2]) // 20
    # Padding with paper colour first keeps rotated or tilted ink inside the frame.
    rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=paper)
    h, w = rgb.shape[:2]
    scale = rng.uniform(0.6, 1.0)
    rotate = np.vstack(
        [cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-3, 3), 1.0), [0, 0, 1]]
    )
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    tilted = corners + (rng.uniform(-0.03, 0.03, (4, 2)) * [w, h]).astype(np.float32)
    tilt = cv2.getPerspectiveTransform(corners, tilted)
    transform = np.diag([scale, scale, 1.0]) @ tilt @ rotate
    size = (max(8, round(w * scale)), max(8, round(h * scale)))
    rgb = cv2.warpPerspective(rgb, transform, size, flags=cv2.INTER_AREA, borderValue=paper)
    if rng.random() < 0.3:
        rgb = cv2.erode(rgb, np.ones((2, 2), np.uint8))
    elif rng.random() < 0.3:
        rgb = cv2.dilate(rgb, np.ones((2, 2), np.uint8))
    img = rgb.astype(np.float32)
    if rng.random() < 0.4:
        img *= rng.uniform([0.85, 0.8, 0.6], [1.0, 1.0, 1.0])
    if rng.random() < 0.4:
        img = 255 * (img / 255) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.3:
        img += rng.normal(0, rng.uniform(1, 6), img.shape)
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        jpeg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 90))])[1]
        rgb = cv2.imdecode(jpeg, cv2.IMREAD_UNCHANGED)
    return rgb


class TrainImages(Dataset):
    def __init__(self, rows: list[dict], canvas: tuple[int, int], seed: int):
        self.rows, self.canvas, self.seed = rows, canvas, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        index, draw = item
        rng = np.random.default_rng((self.seed, index, draw))
        rgb = augment(decode(Path(self.rows[index]["path"])), rng)
        try:
            image = preprocess(rgb, self.canvas).image
        except NoSignature:
            image = cached_image(self.rows[index]["sha256"], self.canvas)
        return torch.from_numpy(image).float().div(255).unsqueeze(0), index


class WriterBatches(Sampler):
    """P writers per batch, each with K genuine signatures and K of their skilled forgeries.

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
        # A writer needs two genuine signatures and a forgery to form its part of a batch;
        # SigComp2011 writers whose forgers also forged evaluation writers have none left.
        for writers in self.by_group.values():
            for w in [w for w, (g, f) in writers.items() if len(g) < 2 or not f]:
                del writers[w]
        self.by_group = {g: writers for g, writers in self.by_group.items() if writers}
        if self.k < 2 or sum(map(len, self.by_group.values())) < self.p:
            raise ValueError("Need enough eligible writers and at least two genuine samples each")
        self.members = {g: sorted(writers) for g, writers in self.by_group.items()}

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = random.Random(self.seed * 1000 + self.epoch)
        self.epoch += 1
        groups = sorted(self.by_group)
        for step in range(self.steps):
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
                batch += [(i, step) for i in rng.choices(forged, k=self.k)]
            yield batch


def run_identity(args):
    """Bind a restart to its original data, preprocessing and training schedule."""
    return {
        "args": vars(args),
        "preprocessing": preprocess_hash(),
        "inputs": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (data.MANIFEST, data.SPLITS, data.TRIALS)
        },
    }


def check_resume(checkpoint, identity):
    if checkpoint.get("identity") != identity:
        raise ValueError("Checkpoint configuration or data changed or unknown. Use a new --name.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--backbone", default="resnet34")
    parser.add_argument("--loss", choices=["triplet", "cotuplet", "contrastive"], default="triplet")
    parser.add_argument("--margin", type=float, default=0.2, help="triplet or contrastive")
    parser.add_argument("--delta", type=float, default=0.3, help="co-tuplet mining margin")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--per-writer", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    device = DEVICE
    rows = data.read_manifest()
    splits = json.loads(data.SPLITS.read_text())
    data.check_splits(rows, splits, [])
    identity = run_identity(args)
    last = run / "last.pth"
    checkpoint = None
    if last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        check_resume(checkpoint, identity)
    # A forger who also forged validation, test or held-out writers would teach the network
    # that forger's hand: their forgeries are left out of training (UTSig's single skilled
    # forger, most SigComp2011 forgers).
    evaluation_forgers = {
        r["forger"] for r in rows if r["forger"] and splits[r["writer"]] != "train"
    }
    train_rows = [
        r
        for r in rows
        if splits[r["writer"]] == "train"
        and r["kind"] != "opposite_hand"
        and r["forger"] not in evaluation_forgers
    ]
    net = EmbeddingNet(args.backbone).to(device)
    canvas = net.canvas
    head = list(net.head.parameters())
    backbone = list(net.backbone.parameters())
    groups = [{"params": backbone, "lr": args.lr * 0.1}]
    if head:
        groups.append({"params": head, "lr": args.lr})
    if args.loss == "contrastive":
        optimiser = torch.optim.RMSprop(
            net.parameters(), lr=args.lr, alpha=0.9, eps=1e-8, weight_decay=5e-4
        )
    else:
        optimiser = torch.optim.AdamW(groups, weight_decay=1e-4)
    total = args.epochs * args.steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=[g["lr"] for g in optimiser.param_groups],
        total_steps=total,
        pct_start=0.1,
    )
    sampler = WriterBatches(
        train_rows, WRITERS_PER_BATCH, args.per_writer, args.steps_per_epoch, args.seed
    )
    loader = DataLoader(
        TrainImages(train_rows, canvas, args.seed),
        batch_sampler=sampler,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers else None,
    )
    dataset = loader.dataset
    sheet = [
        np.hstack(
            [cached_image(train_rows[i]["sha256"], canvas)]
            + [(dataset[(i, d)][0][0].numpy() * 255).astype(np.uint8) for d in range(2)]
        )
        for i in range(0, len(train_rows), len(train_rows) // 6)[:6]
    ]
    # Clean canonical image beside two augmented training inputs, to look at before trusting
    # a run; it shows other people's signatures, so it stays under runs/.
    cv2.imwrite(str(run / "augmented_inputs.png"), np.vstack(sheet))
    writer_ids = {w: i for i, w in enumerate(sorted({r["writer"] for r in train_rows}))}
    row_writer = torch.tensor([writer_ids[r["writer"]] for r in train_rows])
    row_genuine = torch.tensor([r["label"] == "genuine" for r in train_rows])
    loss_fn = {
        "triplet": triplet_loss,
        "cotuplet": cotuplet_loss,
        "contrastive": contrastive_loss,
    }[args.loss]

    start_epoch, best, step = 0, -1.0, 0
    if checkpoint is not None:
        net.load_state_dict(checkpoint["state"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, best, step = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["step"]
        sampler.epoch = start_epoch
    log = run / "log.jsonl"
    for epoch in range(start_epoch, args.epochs):
        net.train()
        began = time.perf_counter()
        losses, actives = [], []
        for images, index in loader:
            frozen = args.loss != "contrastive" and step < FROZEN_STEPS
            # Stage 1: the pretrained backbone is frozen, BatchNorm
            # statistics included, while the new embedding layer learns; then everything trains.
            for p in backbone:
                p.requires_grad_(not frozen)
            net.backbone.train(not frozen)
            emb = net(images.to(device))
            margin = args.delta if args.loss == "cotuplet" else args.margin
            loss, active = loss_fn(
                emb, row_writer[index].to(device), row_genuine[index].to(device), margin
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            scheduler.step()
            step += 1
            losses.append(loss.item())
            actives.append(active.item())
        seconds = time.perf_counter() - began
        report = evaluate.validation_report(net, canvas, device)
        entry = {
            "epoch": epoch,
            "step": step,
            "loss": float(np.mean(losses)),
            "active_fraction": float(np.mean(actives)),
            "images_per_second": len(losses) * images.shape[0] / seconds,
            **report,
        }
        print(json.dumps(entry), flush=True)
        with log.open("a") as stream:
            stream.write(json.dumps(entry) + "\n")
        score = report["selection_gar_at_1pct"]
        extra = {"canvas": list(canvas), "epoch": epoch, "args": vars(args)}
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
                "epoch": epoch,
                "best": best,
                "step": step,
            },
            temporary,
        )
        temporary.replace(last)
    save(
        net,
        run / "final.pth",
        {"canvas": list(canvas), "epoch": args.epochs - 1, "args": vars(args)},
    )
    summary = [json.loads(line) for line in log.read_text().splitlines()]
    left_out = [
        r for r in rows if splits[r["writer"]] == "train" and r["forger"] in evaluation_forgers
    ]
    sampled = {w for g in sampler.by_group.values() for w in g}
    training_data = {
        "training_images": len(train_rows),
        "training_writers_sampled": len(sampled),
        "training_writers_without_forgeries": len({r["writer"] for r in train_rows} - sampled),
        "forgeries_left_out_by_dataset": dict(Counter(r["dataset"] for r in left_out)),
        "forgers_also_in_evaluation_splits": len(evaluation_forgers),
    }
    output = data.RESULTS / "training"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"train_{args.name}.json").write_text(
        json.dumps(
            {"args": vars(args), "training_data": training_data, "epochs": summary, "best": best},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
