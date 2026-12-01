"""Qualitative figures: text queries and swaps, raw SigLIP2 vs LoRA, on the test split.

Usage: uv run python -m memeswap.examples --run v1
Figures contain copyrighted meme images, so they go to data/figures/ (not in git).
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from memeswap import metrics as M  # noqa: E402
from memeswap.config import DATA, IMAGES, load_config  # noqa: E402
from memeswap.data.dataset import load_memes  # noqa: E402
from memeswap.evaluate import get_embeddings, labels  # noqa: E402
from memeswap.models.model import pick_device  # noqa: E402

FIG = DATA / "figures"


def show(ax, df, i, title="", color="black"):
    ax.imshow(Image.open(IMAGES / f"{df.id.iloc[i]}.jpg"))
    ax.set_title(title, fontsize=8, color=color)
    ax.axis("off")


def swap_figure(df, raw, z, pairs, y_t, y_p, out, n=6, k=3):
    q_l, g_l = M.swap_queries_concat(z["template"], z["topic"], pairs, 0.5)
    q_r, g_r = M.swap_queries_mix(raw["img"], pairs, 0.5)
    fig, axes = plt.subplots(n, 2 + 2 * k, figsize=(2.3 * (2 + 2 * k), 2.6 * n))
    for r, (a, b) in enumerate(pairs[:n]):
        show(axes[r, 0], df, a, f"A: {df.template_name.iloc[a][:22]}\n(template)")
        show(axes[r, 1], df, b, f"B: topic = {df.topic_main.iloc[b]}")
        for c, (q, g, name) in enumerate([(q_r, g_r, "raw"), (q_l, g_l, "LoRA")]):
            sim = q[r] @ g.T
            sim[[a, b]] = -np.inf
            for j, i in enumerate(np.argsort(-sim)[:k]):
                ok = y_t[i] == y_t[a] and y_p[i] == y_p[b]
                show(axes[r, 2 + c * k + j], df, i,
                     f"{name} #{j + 1}: {df.topic_main.iloc[i] if isinstance(df.topic_main.iloc[i], str) else '-'}", "green" if ok else "red")
    fig.suptitle("Swap: template of A x topic of B (green = right template AND right topic)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    args = ap.parse_args()
    cfg, device, df = load_config("siglip2_lora.yaml"), pick_device(), load_memes()
    te = (df.split == "test").to_numpy()
    raw = {k: v[te] for k, v in get_embeddings(None, df, cfg, device).items()}
    z = {k: v[te] for k, v in get_embeddings(args.run, df, cfg, device).items()}
    dft = df[te].reset_index(drop=True)
    y_t, y_p = labels(df)
    y_t, y_p = y_t[te], y_p[te]
    FIG.mkdir(parents=True, exist_ok=True)
    pairs = M.sample_swap_pairs(y_t, y_p, 40, seed=1)
    swap_figure(dft, raw, z, pairs, y_t, y_p, FIG / f"examples_swap_{args.run}.png")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
