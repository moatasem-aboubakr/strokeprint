"""Fit a bias-free metric on fixed full-resolution ImageNet features."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from strokeprint import cache, data, evaluate, model, train


def main():
    rows, splits = data.preflight()
    torch.set_num_threads(2)
    trainrows = [r for r in rows if splits[r["writer"]] == "train" and r["kind"] != "opposite_hand"]
    net = model.EmbeddingNet(height=224)
    net.head = torch.nn.Identity()
    z = torch.tensor(evaluate.embed(net, [r["sha256"] for r in trainrows], net.canvas, "cpu"))
    fit(net, z, trainrows)


def fit(net, z, trainrows):
    torch.set_num_threads(2)
    writer = torch.tensor(np.unique([r["writer"] for r in trainrows], return_inverse=True)[1])
    genuine = torch.tensor([r["kind"] == "genuine" for r in trainrows])
    torch.manual_seed(0)
    head = torch.nn.Linear(512, 256, bias=False)
    opt = torch.optim.AdamW(head.parameters(), lr=0.00015)
    sampler = train.WriterBatches(trainrows, 4, 4, 240, 0)
    for epoch in range(3):
        losses = []
        for batch in sampler:
            i = [r[0] for r in batch]
            loss = train.episode_loss(F.normalize(head(z[i])), writer[i], genuine[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print(epoch + 1, np.mean(losses))
    net.head = torch.nn.Linear(512, 256)
    net.head.weight = head.weight
    torch.nn.init.zeros_(net.head.bias)
    run = Path("runs/project")
    run.mkdir(exist_ok=True, parents=True)
    model.save(
        net,
        run / "best.pth",
        {
            "inputs": data.input_hashes(),
            "preprocessing": cache.preprocess_hash(),
            "epoch": 2,
            "seed": 0,
        },
    )


if __name__ == "__main__":
    main()
