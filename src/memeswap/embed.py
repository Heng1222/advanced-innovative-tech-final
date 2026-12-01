"""Compute embeddings for a set of memes with either the raw model or a trained checkpoint."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from memeswap.data.dataset import MemeDataset, collate, eval_transform
from memeswap.models.model import MemeSwap, Tokenizer


@torch.no_grad()
def embed_memes(model: MemeSwap, tok: Tokenizer, df: pd.DataFrame, device: str, bs: int = 128,
                raw: bool = False) -> dict[str, np.ndarray]:
    """raw=True -> {'img','txt'} tower features; else {'template','topic'} head outputs."""
    model.eval()
    dl = DataLoader(MemeDataset(df, eval_transform(model.cfg["image_size"])), batch_size=bs,
                    collate_fn=collate, num_workers=4)
    caps = df.caption_text.tolist()
    out: dict[str, list] = {}
    for x, ix in dl:
        ids = tok([caps[i] for i in ix.tolist()]).to(device)
        x = x.to(device)
        if raw:
            res = dict(img=model.image_features(x), txt=model.text_features(ids))
        else:
            z_t, z_p = model.encode_meme(x, ids)
            res = dict(template=z_t, topic=z_p)
        for k, v in res.items():
            out.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


@torch.no_grad()
def embed_queries(model: MemeSwap, tok: Tokenizer, texts: list[str], device: str, bs: int = 256,
                  raw: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        ids = tok(texts[i : i + bs]).to(device)
        z = model.text_features(ids) if raw else model.encode_query(ids)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)
