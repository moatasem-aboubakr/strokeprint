"""Writer-aware metric learning losses."""

import torch
import torch.nn.functional as F


def pair_masks(writers: torch.Tensor, genuine: torch.Tensor) -> tuple:
    """positive[a, p]: a and p are two different genuine signatures of one writer.
    negative[a, n]: n is the writer's forgery or any image of another writer.
    Forgeries are never anchors or positives; a forgery row has no positives at all."""
    same = writers[:, None] == writers[None, :]
    positive = same & genuine[:, None] & genuine[None, :]
    positive.fill_diagonal_(False)
    negative = ~(same & genuine[None, :])
    return positive, negative


def triplet_mask(writers: torch.Tensor, genuine: torch.Tensor) -> torch.Tensor:
    """valid[a, p, n] for every anchor, positive and negative allowed by `pair_masks`."""
    positive, negative = pair_masks(writers, genuine)
    return positive[:, :, None] & negative[:, None, :]


def triplet_loss(emb, writers, genuine, margin):
    """Batch-all triplet loss on cosine distance over the triplets of `triplet_mask`."""
    dist = 1 - emb @ emb.T
    valid = triplet_mask(writers, genuine)
    losses = F.relu(dist[:, :, None] - dist[:, None, :] + margin)[valid]
    active = losses > 1e-6
    return losses[active].mean() if active.any() else losses.sum() * 0, active.float().mean()


def cotuplet_loss(emb, writers, genuine, delta):
    """Co-tuplet loss of MS-SigNet (Huang and Lu, Eq. 15) on squared distances of normalised
    embeddings. For each genuine anchor: positives are the writer's other genuine signatures,
    negatives are its forgeries and other writers' images. Positives farther than the hardest
    negative minus delta, and negatives nearer than the hardest positive plus delta, enter
    log(1 + sum exp(d+ - d-_hardest) + sum exp(d+_hardest - d-))."""
    dist = (2 - 2 * emb @ emb.T).clamp_min(0)
    positive, negative = pair_masks(writers, genuine)
    losses, active = [], []
    for a in torch.nonzero(genuine & positive.any(dim=1)).flatten():
        d_pos, d_neg = dist[a][positive[a]], dist[a][negative[a]]
        hardest_pos, hardest_neg = d_pos.max(), d_neg.min()
        mined_pos = d_pos[d_pos >= hardest_neg - delta]
        mined_neg = d_neg[d_neg <= hardest_pos + delta]
        terms = torch.cat([mined_pos - hardest_neg, hardest_pos - mined_neg])
        losses.append(torch.log1p(torch.exp(terms).sum()) if len(terms) else d_pos.sum() * 0)
        active.append(float(len(terms) > 0))
    return torch.stack(losses).mean(), torch.tensor(sum(active) / len(active), dtype=torch.float64)


def contrastive_loss(emb, writers, genuine, margin):
    """Dey et al.'s pairs: two genuine signatures of a writer are similar; a genuine signature
    and a skilled forgery of the same writer are dissimilar."""
    dist = torch.cdist(emb, emb)
    same = writers[:, None] == writers[None, :]
    upper = torch.triu(torch.ones_like(same), diagonal=1)
    similar = same & genuine[:, None] & genuine[None, :] & upper
    dissimilar = same & genuine[:, None] & ~genuine[None, :]
    loss = dist[similar].pow(2).mean() + F.relu(margin - dist[dissimilar]).pow(2).mean()
    return loss, (dist[dissimilar] < margin).float().mean()
