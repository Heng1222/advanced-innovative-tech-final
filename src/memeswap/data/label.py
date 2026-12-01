"""Prepare text-only labeling batches for Claude Code and merge the returned JSON labels.

Usage:
    uv run python -m memeswap.data.label prepare   # data/labeling/batches/batch_XXX.json
    uv run python -m memeswap.data.label merge     # data/labeling/labels/*.json -> data/labeled.parquet
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from memeswap.config import DATA, load_config

LDIR = DATA / "labeling"


def prepare() -> None:
    cfg = load_config("labeling.yaml")
    # text-only, so batches can be prepared before the image download finishes
    df = pd.read_parquet(DATA / "candidates.parquet").sample(frac=1.0, random_state=0)
    (LDIR / "batches").mkdir(parents=True, exist_ok=True)
    (LDIR / "labels").mkdir(parents=True, exist_ok=True)
    (LDIR / "INSTRUCTIONS.md").write_text(cfg["instructions"], encoding="utf-8")
    bs = cfg["batch_size"]
    for i in range(0, len(df), bs):
        items = [
            dict(id=r.id, template=r.template_name, text=r.caption_text)
            for r in df.iloc[i : i + bs].itertuples()
        ]
        path = LDIR / "batches" / f"batch_{i // bs:03d}.json"
        path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(df)} items -> {(len(df) + bs - 1) // bs} batches in {LDIR / 'batches'}")


def load_labels(label_dir=None) -> pd.DataFrame:
    topics = set(load_config("labeling.yaml")["topics"])
    rows = []
    for p in sorted((label_dir or LDIR / "labels").glob("batch_*.json")):
        for it in json.loads(p.read_text(encoding="utf-8")):
            ts = [t for t in it.get("topics") or [] if t in topics]
            main = it.get("topic_main") if it.get("topic_main") in ts else (ts[0] if ts else None)
            rows.append(
                dict(
                    id=it["id"],
                    topics=ts,
                    topic_main=main,
                    topic_conf=float(it.get("topic_conf") or 0.0) if main else 0.0,
                    scene_en=(it.get("scene_en") or "").strip(),
                    scene_zh=(it.get("scene_zh") or "").strip(),
                    exclude=bool(it.get("exclude")),
                )
            )
    return pd.DataFrame(rows).drop_duplicates("id")


def merge() -> None:
    df = pd.read_parquet(DATA / "clean.parquet")
    lab = load_labels()
    missing = set(df.id) - set(lab.id)
    out = df.merge(lab, on="id", how="inner")
    n_ex = int(out.exclude.sum())
    out = out[~out.exclude & (out.scene_en.str.len() > 0)].drop(columns=["exclude"])
    out["topic_source"] = "model"
    out.to_parquet(DATA / "labeled.parquet", index=False)
    print(f"labeled={len(lab)} missing={len(missing)} excluded={n_ex} kept={len(out)}")
    print(out.topic_main.fillna("(none)").value_counts().to_string())


if __name__ == "__main__":
    {"prepare": prepare, "merge": merge}[sys.argv[1]]()
