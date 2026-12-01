"""Upload the adapter + heads (public), the index (private) and the data (private) to the HF Hub.

Usage: uv run python -m memeswap.publish --run v1 [--what model index data]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from memeswap.config import DATA, IMAGES, RESULTS, ROOT

CARD = """---
license: apache-2.0
base_model: google/siglip2-base-patch16-224
library_name: peft
tags: [meme, retrieval, lora, siglip2, disentanglement]
language: [en, zh]
---

# meme-swap: template x topic meme retrieval (SigLIP2 + LoRA)

Course project. A LoRA adapter (r=16, on the attention `q_proj`/`v_proj` of both SigLIP2
transformers) plus three linear heads (768 -> 128) that split an English image-macro meme into two
subspaces:

- `z_template` - which base image (Drake, Two Buttons, ...), from the image only;
- `z_topic` - what the caption is about (school, work, gaming, ...), from image + caption text.

A free-text query (English; Chinese in the `v2` folder) is projected into the `z_topic` space, and a
"swap" query `alpha * z_template(A) (+) (1 - alpha) * z_topic(B)` retrieves memes with A's template
and B's topic. Code: https://github.com/Heng1222/advanced-innovative-tech-final

## Files

`{run}/adapter/` (PEFT LoRA), `{run}/heads.pt` (three heads + beta), `{run}/config.yaml`,
`results.json` (test metrics).

```python
from memeswap.models.model import MemeSwap, Tokenizer   # from the GitHub repo
model = MemeSwap.load(cfg, "path/to/{run}")              # cfg = yaml.safe_load(config.yaml)
```

## Results (held-out test split, {n_test} memes, {n_templates} templates)

{table}

Swap success = top-1 result has the template of A and the topic of B ({swap_pairs} random pairs).
"raw" = unmodified SigLIP2 image embeddings.

## Data and limitations

- Trained on ~2.2k memes from 28 templates of ImgFlip575K (user-created memes from imgflip.com;
  images are copyrighted by their creators and are not distributed here).
- Topic labels and scene sentences were generated automatically by a language model (Claude) from
  the caption text and spot-checked by hand (89% agreement on 100 samples).
- Political, hateful and NSFW captions were filtered out, but the filter is not perfect.
- Only template-style memes from the 28 seen templates; 10 coarse topics.
- For entertainment and learning only.
"""


def table(res: dict) -> str:
    rows = ["| system | topic R@5 (cross-template) | topic P@5 | template R@5 | text->image R@5 (en) "
            "| text->image R@5 (zh) | swap success (image B) | swap success (text B) |",
            "|---|---|---|---|---|---|---|---|"]
    for k, s in res["systems"].items():
        rows.append(
            f"| {k} | {s['topic_img2img_cross_template']['recall@5']:.1%} "
            f"| {s['topic_img2img_cross_template']['precision@5']:.1%} "
            f"| {s['template_img2img']['recall@5']:.1%} | {s['text2img_en']['instance_recall@5']:.1%} "
            f"| {s['text2img_zh']['instance_recall@5']:.1%} | {s['swap_image_B']['best']['success@1']:.1%} "
            f"| {s['swap_text_B']['best']['success@1']:.1%} |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", default=["v1"])
    ap.add_argument("--what", nargs="+", default=["model", "index", "data"])
    args = ap.parse_args()
    api = HfApi()
    user = api.whoami()["name"]
    res = json.loads((RESULTS / "results.json").read_text())
    if "model" in args.what:
        repo = f"{user}/meme-swap-siglip2-lora"
        api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for run in args.run:
                ck = ROOT / "checkpoints" / run
                shutil.copytree(ck / "best", tmp / run)
                shutil.copy(ck / "config.yaml", tmp / run / "config.yaml")
            shutil.copy(RESULTS / "results.json", tmp / "results.json")
            m = res["meta"]
            (tmp / "README.md").write_text(CARD.format(
                run=args.run[0], table=table(res), n_test=m["n_test"], n_templates=m["n_templates"],
                swap_pairs=m["swap_pairs"]))
            api.upload_folder(folder_path=str(tmp), repo_id=repo, repo_type="model")
        print("model ->", repo)
    if "index" in args.what:
        repo = f"{user}/meme-swap-index"
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(DATA / "index"), repo_id=repo, repo_type="dataset")
        print("index ->", repo, "(private)")
    if "data" in args.what:
        repo = f"{user}/meme-swap-data"
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(DATA / "memes.parquet"), path_in_repo="memes.parquet",
                        repo_id=repo, repo_type="dataset")
        import zipfile

        import pandas as pd

        ids = pd.read_parquet(DATA / "memes.parquet").id  # only the kept (filtered) memes
        with tempfile.TemporaryDirectory() as tmp:  # one archive instead of thousands of files
            arc = Path(tmp) / "images.zip"
            with zipfile.ZipFile(arc, "w", zipfile.ZIP_STORED) as zf:
                for i in ids:
                    zf.write(IMAGES / f"{i}.jpg", f"images/{i}.jpg")
            api.upload_file(path_or_fileobj=str(arc), path_in_repo="images.zip", repo_id=repo,
                            repo_type="dataset")
        print("data ->", repo, "(private)")


if __name__ == "__main__":
    main()
