"""Sample candidate memes from ImgFlip575K metadata and download their images (rate limited).

Usage:
    uv run python -m memeswap.data.collect sample     # write data/candidates.parquet
    uv run python -m memeswap.data.collect download   # fetch images into data/images/
"""
from __future__ import annotations

import json
import re
import sys
import time

import pandas as pd

from memeswap.config import DATA, IMAGES, ROOT, load_config

WORD = re.compile(r"[a-z0-9']+")


def _num(s) -> int:
    try:
        return int(str(s).replace(",", ""))
    except ValueError:
        return 0


def _clean_text(boxes: list[str]) -> str:
    parts = [re.sub(r"\s+", " ", b).strip() for b in boxes if b and b.strip()]
    return " | ".join(parts)


def guess_topics(words: set[str], keywords: dict[str, list[str]]) -> list[str]:
    return [t for t, kws in keywords.items() if words & set(kws)]


def sample() -> pd.DataFrame:
    src, lab = load_config("sources.yaml"), load_config("labeling.yaml")
    block = set(lab["blocklist"])
    rows = []
    for tpl in src["templates"]:
        base = ROOT / src["dataset"]["local_dir"] / "dataset"
        memes = json.load(open(base / "memes" / f"{tpl}.json", encoding="utf-8"))
        title = json.load(open(base / "templates" / f"{tpl}.json", encoding="utf-8"))["title"]
        title = title.replace(" Meme Template", "")
        cands, seen = [], set()
        for m in memes:
            text = _clean_text(m.get("boxes", []))
            if not text or not text.isascii():
                continue
            words = WORD.findall(text.lower())
            if not (src["min_words"] <= len(words) <= src["max_words"]):
                continue
            wset = set(words)
            if wset & block:
                continue
            key = " ".join(words)
            if key in seen:
                continue
            seen.add(key)
            mid = m["url"].rsplit("/", 1)[-1].split(".")[0]
            cands.append(
                dict(
                    id=mid,
                    source="imgflip575k",
                    source_url=m["post"],
                    image_url=m["url"],
                    template_id=tpl,
                    template_name=title,
                    caption_text=text,
                    views=_num(m["metadata"].get("views")),
                    kw_topics=guess_topics(wset, lab["keywords"]),
                )
            )
        cands.sort(key=lambda r: -r["views"])
        # Keyword-guided quota per topic (most viewed first), then fill with most viewed overall.
        picked, ids = [], set()
        for topic in lab["topics"]:
            n = 0
            for r in cands:
                if n >= src["per_topic_quota"]:
                    break
                if r["id"] not in ids and topic in r["kw_topics"]:
                    picked.append(r)
                    ids.add(r["id"])
                    n += 1
        for r in cands:
            if len(picked) >= src["per_template"]:
                break
            if r["id"] not in ids:
                picked.append(r)
                ids.add(r["id"])
        rows += picked
        print(f"{tpl:35s} pool={len(cands):6d} picked={len(picked)}")
    df = pd.DataFrame(rows).drop_duplicates("id")
    DATA.mkdir(exist_ok=True)
    df.to_parquet(DATA / "candidates.parquet", index=False)
    print(f"wrote {len(df)} candidates")
    return df


def download() -> None:
    """Fetch images with a small thread pool; total rate stays <= requests_per_sec."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import requests

    cfg = load_config("sources.yaml")["download"]
    df = pd.read_parquet(DATA / "candidates.parquet")
    IMAGES.mkdir(parents=True, exist_ok=True)
    todo = [r for r in df.itertuples() if not (IMAGES / f"{r.id}.jpg").exists()]
    workers = int(cfg["requests_per_sec"])
    stop = threading.Event()
    local = threading.local()
    counts = dict(ok=0, fail=0, blocked=0)

    def fetch(r) -> None:
        if stop.is_set():
            return
        if not hasattr(local, "sess"):
            local.sess = requests.Session()
            local.sess.headers["User-Agent"] = cfg["user_agent"]
        t0 = time.time()
        try:
            resp = local.sess.get(r.image_url, timeout=cfg["timeout"])
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
                (IMAGES / f"{r.id}.jpg").write_bytes(resp.content)
                counts["ok"] += 1
            else:
                counts["fail"] += 1
                if resp.status_code in (403, 429):  # never push through blocks
                    counts["blocked"] += 1
                    if counts["blocked"] >= 5:
                        stop.set()
        except requests.RequestException:
            counts["fail"] += 1
        n = counts["ok"] + counts["fail"]
        if n % 200 == 0:
            print(f"{n}/{len(todo)} {counts}", flush=True)
        time.sleep(max(0.0, 1.0 - (time.time() - t0)))  # each worker: at most 1 request / sec

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, todo))
    print(f"done {counts} stopped_early={stop.is_set()}")


if __name__ == "__main__":
    {"sample": sample, "download": download}[sys.argv[1]]()
