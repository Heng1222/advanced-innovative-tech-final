"""Build the retrieval index used by the demo: embeddings for every meme + FAISS (inner product).

Usage: uv run python -m memeswap.index --run v1
Outputs data/index/: meta.parquet, raw.npz, lora.npz, raw.faiss (768-d), lora.faiss (256-d).
The LoRA index stores [z_template (+) z_topic]; a query [a*z_template(A) (+) (1-a)*z_topic(B)]
therefore scores a*cos_template + (1-a)*cos_topic for any alpha without rebuilding.
"""
from __future__ import annotations

import argparse
import json

import faiss
import numpy as np

from memeswap.config import DATA, load_config
from memeswap.data.dataset import load_memes
from memeswap.evaluate import get_embeddings
from memeswap.models.model import pick_device

INDEX = DATA / "index"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    args = ap.parse_args()
    cfg, device, df = load_config("siglip2_lora.yaml"), pick_device(), load_memes()
    INDEX.mkdir(parents=True, exist_ok=True)
    raw = get_embeddings(None, df, cfg, device)
    z = get_embeddings(args.run, df, cfg, device)
    np.savez(INDEX / "raw.npz", img=raw["img"], txt=raw["txt"])
    np.savez(INDEX / "lora.npz", template=z["template"], topic=z["topic"])
    for name, mat in [("raw", raw["img"]), ("lora", np.concatenate([z["template"], z["topic"]], 1))]:
        ix = faiss.IndexFlatIP(mat.shape[1])
        ix.add(np.ascontiguousarray(mat, dtype=np.float32))
        faiss.write_index(ix, str(INDEX / f"{name}.faiss"))
    cols = ["id", "source_url", "template_id", "template_name", "caption_text", "topics",
            "topic_main", "scene_en", "scene_zh", "split", "views"]
    df[cols].to_parquet(INDEX / "meta.parquet", index=False)
    (INDEX / "info.json").write_text(json.dumps({"run": args.run, "n": len(df)}))
    print(f"indexed {len(df)} memes for run {args.run} -> {INDEX}")


if __name__ == "__main__":
    main()
