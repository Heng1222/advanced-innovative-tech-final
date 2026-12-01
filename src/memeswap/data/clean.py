"""Validate downloaded images, normalize to RGB JPEG, drop near-identical duplicates (pHash).

Usage: uv run python -m memeswap.data.clean
"""
from __future__ import annotations

import imagehash
import pandas as pd
from PIL import Image

from memeswap.config import DATA, IMAGES

MIN_SIDE = 150
MAX_SIDE = 640


def main() -> None:
    df = pd.read_parquet(DATA / "candidates.parquet")
    keep, seen, stats = [], {}, dict(missing=0, bad=0, small=0, dup=0)
    for r in df.itertuples():
        p = IMAGES / f"{r.id}.jpg"
        if not p.exists():
            stats["missing"] += 1
            continue
        try:
            im = Image.open(p)
            im.seek(0)  # first frame of animated files
            im = im.convert("RGB")
        except Exception:
            stats["bad"] += 1
            continue
        if min(im.size) < MIN_SIDE or max(im.size) / min(im.size) > 4:
            stats["small"] += 1
            continue
        h = str(imagehash.phash(im, hash_size=16))  # 256-bit: same template, different text differ
        if h in seen:
            stats["dup"] += 1
            continue
        seen[h] = r.id
        if max(im.size) > MAX_SIDE:
            im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(p, "JPEG", quality=90)
        keep.append(dict(r._asdict(), width=im.size[0], height=im.size[1], phash=h))
    out = pd.DataFrame(keep).drop(columns=["Index", "kw_topics", "image_url"])
    out.to_parquet(DATA / "clean.parquet", index=False)
    print(stats, "kept", len(out))
    print(out.template_id.value_counts().to_string())


if __name__ == "__main__":
    main()
