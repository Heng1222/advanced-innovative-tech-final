"""Retrieval metrics on numpy embeddings (rows L2-normalized unless noted)."""
from __future__ import annotations

import numpy as np


def _norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def _topk(sim: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-sim, axis=1)[:, :k]


def label_retrieval(emb, labels, k=5, groups=None, cross_group=False) -> dict:
    """Image -> image retrieval, leave-one-out. A hit = retrieved item has the same label.

    labels < 0 = unlabeled (never a query, still a distractor in the gallery).
    cross_group=True removes gallery items from the query's own group (e.g. same template),
    so 'same topic' cannot be satisfied by simply returning the same template.
    """
    labels = np.asarray(labels)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    if cross_group:
        g = np.asarray(groups)
        sim[g[:, None] == g[None, :]] = -np.inf
    top = _topk(sim, k)
    q = labels >= 0
    hits = labels[top] == labels[:, None]
    return {
        f"recall@{k}": float(hits[q].any(1).mean()),
        f"precision@{k}": float(hits[q].mean()),
        "n_queries": int(q.sum()),
    }


def text_retrieval(q_emb, g_emb, labels, ks=(1, 5, 10)) -> dict:
    """Text -> image. Query i is the scene sentence of gallery item i."""
    labels = np.asarray(labels)
    sim = q_emb @ g_emb.T
    order = np.argsort(-sim, axis=1)
    rank = (order == np.arange(len(q_emb))[:, None]).argmax(1)
    out = {f"instance_recall@{k}": float((rank < k).mean()) for k in ks}
    q = labels >= 0
    hits = labels[order[:, :5]] == labels[:, None]
    out["topic_recall@5"] = float(hits[q].any(1).mean())
    out["topic_precision@5"] = float(hits[q].mean())
    return out


def sample_swap_pairs(templates, topics, n=300, seed=0, min_targets=1):
    """(A, B) pairs: A gives the template a, B gives the topic p; a != tpl(B), p != topic(A),
    and the gallery holds >= min_targets other items with (template a, topic p)."""
    templates, topics = np.asarray(templates), np.asarray(topics)
    rng = np.random.default_rng(seed)
    combos = {}
    for i, (t, p) in enumerate(zip(templates, topics)):
        if p >= 0:
            combos.setdefault((t, p), []).append(i)
    valid = [c for c, ix in combos.items() if len(ix) >= min_targets]
    pairs = []
    for _ in range(n * 50):
        if len(pairs) >= n:
            break
        t, p = valid[rng.integers(len(valid))]
        a_pool = np.where((templates == t) & (topics != p))[0]
        b_pool = np.where((templates != t) & (topics == p))[0]
        if len(a_pool) and len(b_pool):
            pairs.append((int(rng.choice(a_pool)), int(rng.choice(b_pool))))
    return np.array(pairs)


def swap_success(q_vecs, gallery, pairs, templates, topics, k=5) -> dict:
    """Top-1 (and any of top-k) result has template(A) and topic(B). A and B are excluded."""
    templates, topics = np.asarray(templates), np.asarray(topics)
    sim = q_vecs @ gallery.T
    rows = np.arange(len(pairs))
    sim[rows, pairs[:, 0]] = -np.inf
    sim[rows, pairs[:, 1]] = -np.inf
    top = _topk(sim, k)
    t_ok = templates[top] == templates[pairs[:, 0]][:, None]
    p_ok = topics[top] == topics[pairs[:, 1]][:, None]
    both = t_ok & p_ok
    return {
        "success@1": float(both[:, 0].mean()),
        f"success@{k}": float(both.any(1).mean()),
        "template_ok@1": float(t_ok[:, 0].mean()),
        "topic_ok@1": float(p_ok[:, 0].mean()),
        "n_pairs": len(pairs),
    }


def swap_queries_concat(z_t, z_p, pairs, alpha=0.5, z_b=None):
    """LoRA: q = alpha * z_template(A) (+) (1 - alpha) * z_topic(B); gallery built the same way."""
    zb = z_p[pairs[:, 1]] if z_b is None else z_b
    q = np.concatenate([alpha * z_t[pairs[:, 0]], (1 - alpha) * zb], axis=1)
    g = np.concatenate([alpha * z_t, (1 - alpha) * z_p], axis=1)
    return q, g


def swap_queries_mix(emb, pairs, alpha=0.5, e_b=None):
    """Baseline: one entangled space, q = norm(alpha * e(A) + (1 - alpha) * e(B))."""
    eb = emb[pairs[:, 1]] if e_b is None else e_b
    return _norm(alpha * emb[pairs[:, 0]] + (1 - alpha) * eb), emb


def linear_probe(x_tr, y_tr, x_te, y_te) -> float:
    from sklearn.linear_model import LogisticRegression

    tr, te = np.asarray(y_tr) >= 0, np.asarray(y_te) >= 0
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(x_tr[tr], np.asarray(y_tr)[tr])
    return float(clf.score(x_te[te], np.asarray(y_te)[te]))
