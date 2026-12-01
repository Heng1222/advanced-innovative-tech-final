import numpy as np
import torch
import torch.nn.functional as F

from memeswap import metrics as M
from memeswap.losses import info_nce, orthogonality, supcon
from memeswap.samplers import PKSampler


def test_supcon_prefers_clustered_embeddings():
    y = torch.tensor([0, 0, 1, 1, -1])
    good = F.normalize(torch.tensor([[1.0, 0], [1, 0.1], [0, 1], [0.1, 1], [1, 1]]), dim=-1)
    bad = F.normalize(torch.tensor([[1.0, 0], [0, 1], [1, 0.1], [0.1, 1], [1, 1]]), dim=-1)
    assert supcon(good, y) < supcon(bad, y)
    assert supcon(good, torch.tensor([-1] * 5)).item() == 0.0


def test_info_nce_and_orthogonality():
    a = F.normalize(torch.randn(8, 16), dim=-1)
    assert info_nce(a, a) < info_nce(a, a.roll(1, 0))
    x = torch.tensor([[1.0], [-1], [1], [-1]])
    y = torch.tensor([[1.0], [1], [-1], [-1]])  # uncorrelated with x across the batch
    assert orthogonality(x, y).item() < 1e-6
    assert orthogonality(x, x).item() > 1.0


def test_pk_sampler_spreads_topics():
    tpl = [t for t in range(10) for _ in range(40)]
    top = [i % 5 for i in range(400)]
    s = PKSampler(tpl, top, P=8, K=8)
    batch = next(iter(s))
    assert len(batch) == 64
    assert len({tpl[i] for i in batch}) == 8
    first = batch[:8]
    assert len({top[i] for i in first}) == 5


def test_swap_metric_perfect_when_disentangled():
    rng = np.random.default_rng(0)
    tpl = np.repeat(np.arange(4), 12)
    top = np.tile(np.arange(3), 16)
    z_t = np.eye(4)[tpl] + 0.01 * rng.normal(size=(48, 4))
    z_p = np.eye(3)[top] + 0.01 * rng.normal(size=(48, 3))
    pairs = M.sample_swap_pairs(tpl, top, 50)
    q, g = M.swap_queries_concat(z_t, z_p, pairs)
    assert M.swap_success(q, g, pairs, tpl, top)["success@1"] == 1.0
    assert M.label_retrieval(z_p, top, 5, tpl, cross_group=True)["recall@5"] == 1.0
