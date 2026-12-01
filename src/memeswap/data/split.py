"""Stratified (by template) train/val/test split. Usage: uv run python -m memeswap.data.split"""
from __future__ import annotations

import numpy as np
import pandas as pd

from memeswap.config import DATA

FRACS = dict(train=0.7, val=0.1, test=0.2)


def main(seed: int = 0) -> None:
    df = pd.read_parquet(DATA / "labeled.parquet")
    rng = np.random.default_rng(seed)
    df["split"] = ""
    # stratify by template x topic_main so every split sees each combination when possible
    key = df.template_id + "/" + df.topic_main.fillna("none")
    for _, idx in df.groupby(key).groups.items():
        idx = rng.permutation(np.asarray(idx))
        n = len(idx)
        n_test = int(round(n * FRACS["test"]))
        n_val = int(round(n * FRACS["val"]))
        df.loc[idx[:n_test], "split"] = "test"
        df.loc[idx[n_test : n_test + n_val], "split"] = "val"
        df.loc[idx[n_test + n_val :], "split"] = "train"
    df.to_parquet(DATA / "memes.parquet", index=False)
    print(df.split.value_counts().to_string())


if __name__ == "__main__":
    main()
