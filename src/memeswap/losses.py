from __future__ import annotations

import torch
import torch.nn.functional as F


def supcon(z: torch.Tensor, y: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al.). Rows with y < 0 are ignored."""
    keep = y >= 0
    z, y = z[keep], y[keep]
    n = z.shape[0]
    if n < 2:
        return z.sum() * 0.0
    sim = z @ z.T / temp
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    has = n_pos > 0
    if not has.any():
        return z.sum() * 0.0
    loss = -(logp * pos).sum(1)[has] / n_pos[has]
    return loss.mean()


def info_nce(a: torch.Tensor, b: torch.Tensor, temp: float = 0.05) -> torch.Tensor:
    """Symmetric InfoNCE between paired rows of a and b."""
    logits = a @ b.T / temp
    tgt = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def orthogonality(z_t: torch.Tensor, z_p: torch.Tensor) -> torch.Tensor:
    """|| Z_t^T Z_p ||_F^2 on batch-centered embeddings, scaled by batch size."""
    z_t = z_t - z_t.mean(0, keepdim=True)
    z_p = z_p - z_p.mean(0, keepdim=True)
    return ((z_t.T @ z_p) ** 2).sum() / z_t.shape[0]
