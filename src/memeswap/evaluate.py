"""Evaluate raw SigLIP2 baselines and (optionally) a trained checkpoint on the test split.

Usage:
    uv run python -m memeswap.evaluate                 # baselines only (phase 0)
    uv run python -m memeswap.evaluate --run v1        # + checkpoints/v1/best
Writes results/results.json (merged per system) and UMAP figures.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import yaml

from memeswap import metrics as M
from memeswap.config import DATA, RESULTS, ROOT, load_config
from memeswap.data.dataset import load_memes, topic_list
from memeswap.embed import embed_memes, embed_queries
from memeswap.models.model import MemeSwap, Tokenizer, pick_device

EMB = DATA / "emb"
ALPHAS = (0.3, 0.5, 0.7)


def labels(df):
    tpls = sorted(df.template_id.unique())
    pix = {t: i for i, t in enumerate(topic_list())}
    y_t = df.template_id.map({t: i for i, t in enumerate(tpls)}).to_numpy()
    y_p = df.topic_main.map(lambda t: pix.get(t, -1)).to_numpy()
    return y_t, y_p


def get_embeddings(run: str | None, df, cfg, device, refresh=False) -> dict:
    """Embeddings for every meme and every scene sentence, cached under data/emb/."""
    EMB.mkdir(parents=True, exist_ok=True)
    path = EMB / f"{run or 'raw'}.npz"
    if path.exists() and not refresh:
        z = dict(np.load(path, allow_pickle=False))
        if len(z["ids"]) == len(df) and (z["ids"] == df.id.to_numpy().astype(str)).all():
            return z
    raw = run is None
    if raw:
        model = MemeSwap(cfg, use_lora=False)
    else:
        ck = ROOT / "checkpoints" / run
        cfg = yaml.safe_load((ck / "config.yaml").read_text())
        model = MemeSwap.load(cfg, ck / "best")
    model.to(device)
    tok = Tokenizer(cfg)
    z = embed_memes(model, tok, df, device, cfg["eval"]["batch_size"], raw=raw)
    z["q_en"] = embed_queries(model, tok, df.scene_en.tolist(), device, raw=raw)
    z["q_zh"] = embed_queries(model, tok, df.scene_zh.tolist(), device, raw=raw)
    z["ids"] = df.id.to_numpy().astype(str)
    np.savez(path, **z)
    return z


def best_alpha(fn) -> dict:
    """Report alpha=0.5 and the best alpha, so no system is hurt by a bad mixing weight."""
    res = {a: fn(a) for a in ALPHAS}
    a_best = max(res, key=lambda a: res[a]["success@1"])
    return {"alpha=0.5": res[0.5], "best": dict(res[a_best], alpha=a_best)}


def eval_system(name, topic_space, tpl_space, q_en, q_zh, y_t, y_p, pairs, swap_fn) -> dict:
    """topic_space / tpl_space: gallery embeddings used for topic / template retrieval."""
    return {
        "topic_img2img_cross_template": M.label_retrieval(topic_space, y_p, 5, y_t, True),
        "topic_img2img": M.label_retrieval(topic_space, y_p, 5),
        "template_img2img": M.label_retrieval(tpl_space, y_t, 5),
        "text2img_en": M.text_retrieval(q_en, topic_space, y_p),
        "text2img_zh": M.text_retrieval(q_zh, topic_space, y_p),
        "swap_image_B": best_alpha(lambda a: swap_fn(a, None)),
        "swap_text_B": best_alpha(lambda a: swap_fn(a, q_en[pairs[:, 1]])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-umap", action="store_true")
    args = ap.parse_args()
    cfg = load_config("siglip2_lora.yaml")
    device = pick_device()
    df = load_memes()
    y_t_all, y_p_all = labels(df)
    te = (df.split == "test").to_numpy()
    tr = (df.split == "train").to_numpy()
    y_t, y_p = y_t_all[te], y_p_all[te]
    pairs = M.sample_swap_pairs(y_t, y_p, cfg["eval"]["swap_pairs"], seed=0)

    raw = get_embeddings(None, df, cfg, device, args.refresh)
    img, fair = raw["img"], M._norm(raw["img"] + raw["txt"])
    systems = {}

    def mix_swap(space):
        def fn(a, e_b):
            q, g = M.swap_queries_mix(space[te], pairs, a, e_b)
            return M.swap_success(q, g, pairs, y_t, y_p)
        return fn

    systems["raw_image"] = eval_system("raw_image", img[te], img[te], raw["q_en"][te],
                                       raw["q_zh"][te], y_t, y_p, pairs, mix_swap(img))
    systems["raw_image_plus_text"] = eval_system("raw_fair", fair[te], fair[te], raw["q_en"][te],
                                                 raw["q_zh"][te], y_t, y_p, pairs, mix_swap(fair))
    probes = {
        "raw_image": {
            "template_from_emb": M.linear_probe(img[tr], y_t_all[tr], img[te], y_t),
            "topic_from_emb": M.linear_probe(img[tr], y_p_all[tr], img[te], y_p),
        }
    }
    z = None
    if args.run:
        z = get_embeddings(args.run, df, cfg, device, args.refresh)

        def concat_swap(a, z_b):
            q, g = M.swap_queries_concat(z["template"][te], z["topic"][te], pairs, a, z_b)
            return M.swap_success(q, g, pairs, y_t, y_p)

        systems[args.run] = eval_system(args.run, z["topic"][te], z["template"][te], z["q_en"][te],
                                        z["q_zh"][te], y_t, y_p, pairs, concat_swap)
        zt, zp = z["template"], z["topic"]
        probes[args.run] = {
            "template_from_z_template": M.linear_probe(zt[tr], y_t_all[tr], zt[te], y_t),
            "topic_from_z_topic": M.linear_probe(zp[tr], y_p_all[tr], zp[te], y_p),
            "LEAK_template_from_z_topic": M.linear_probe(zp[tr], y_t_all[tr], zp[te], y_t),
            "LEAK_topic_from_z_template": M.linear_probe(zt[tr], y_p_all[tr], zt[te], y_p),
        }
    counts = np.bincount(y_p[y_p >= 0])
    meta = {
        "n_total": int(len(df)), "n_test": int(te.sum()), "n_templates": int(y_t_all.max() + 1),
        "n_test_with_topic": int((y_p >= 0).sum()), "swap_pairs": int(len(pairs)),
        "chance": {"template_probe": 1 / (y_t_all.max() + 1),
                   "topic_probe_majority": float(counts.max() / counts.sum())},
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res.setdefault("systems", {}).update(systems)
    res.setdefault("leakage_probes", {}).update(probes)
    res["meta"] = meta
    path.write_text(json.dumps(res, indent=1))

    def row(n, s):
        return (f"{n:22s} topicR@5(xt)={s['topic_img2img_cross_template']['recall@5']:.3f} "
                f"P@5={s['topic_img2img_cross_template']['precision@5']:.3f} "
                f"tplR@5={s['template_img2img']['recall@5']:.3f} "
                f"txtEN R@5={s['text2img_en']['instance_recall@5']:.3f} "
                f"txtZH R@5={s['text2img_zh']['instance_recall@5']:.3f} "
                f"swap@1 img={s['swap_image_B']['best']['success@1']:.3f} "
                f"txt={s['swap_text_B']['best']['success@1']:.3f}")

    for n, s in systems.items():
        print(row(n, s))
    print(json.dumps(probes, indent=1))
    if not args.no_umap:
        from memeswap.plots import umap_figure

        spaces = {"raw SigLIP2 image": img[te]}
        if z is not None:
            spaces.update({"LoRA z_template": z["template"][te], "LoRA z_topic": z["topic"][te]})
        umap_figure(spaces, df[te], RESULTS / f"umap_{args.run or 'raw'}.png")


if __name__ == "__main__":
    main()
