"""Train SigLIP2 + LoRA + projection heads.

Usage:
    uv run python -m memeswap.train --run v1
    uv run python -m memeswap.train --run bench --max-steps 100          # phase-0 benchmark
    uv run python -m memeswap.train --run v2 --init checkpoints/v1/best --set scene_langs=[en,zh]
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from memeswap import metrics as M
from memeswap.config import ROOT, load_config
from memeswap.data.dataset import MemeDataset, collate, load_memes, topic_list, train_transform
from memeswap.embed import embed_memes, embed_queries
from memeswap.losses import info_nce, orthogonality, supcon
from memeswap.models.model import MemeSwap, Tokenizer, pick_device
from memeswap.samplers import PKSampler


def encode_labels(df):
    tpls = sorted(df.template_id.unique())
    tix = {t: i for i, t in enumerate(tpls)}
    pix = {t: i for i, t in enumerate(topic_list())}
    y_t = df.template_id.map(tix).to_numpy()
    y_p = df.topic_main.map(lambda t: pix.get(t, -1)).to_numpy()
    return y_t, y_p


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    for s in sets:
        key, val = s.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(val)
    return cfg


def validate(model, tok, df_val, device, cfg) -> dict:
    y_t, y_p = encode_labels(df_val)
    e = embed_memes(model, tok, df_val, device, cfg["eval"]["batch_size"])
    q = embed_queries(model, tok, df_val.scene_en.tolist(), device)
    topic = M.label_retrieval(e["topic"], y_p, 5, groups=y_t, cross_group=True)
    tpl = M.label_retrieval(e["template"], y_t, 5)
    txt = M.text_retrieval(q, e["topic"], y_p)
    out = {
        "topic_recall@5_xt": topic["recall@5"],
        "topic_precision@5_xt": topic["precision@5"],
        "template_recall@5": tpl["recall@5"],
        "text_instance_recall@5": txt["instance_recall@5"],
        "text_topic_precision@5": txt["topic_precision@5"],
    }
    parts = [out["topic_precision@5_xt"], out["text_instance_recall@5"], out["text_topic_precision@5"]]
    if "zh" in cfg["scene_langs"]:  # v2: Chinese queries count toward model selection
        q_zh = embed_queries(model, tok, df_val.scene_zh.tolist(), device)
        out["text_instance_recall@5_zh"] = M.text_retrieval(q_zh, e["topic"], y_p)["instance_recall@5"]
        parts.append(out["text_instance_recall@5_zh"])
    out["score"] = sum(parts) / len(parts)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="siglip2_lora.yaml")
    ap.add_argument("--run", default="v1")
    ap.add_argument("--init", default=None, help="checkpoint dir to continue from")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. loss.lambda_p=2")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    tc, lc = cfg["train"], cfg["loss"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = pick_device()
    out_dir = ROOT / "checkpoints" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))

    df = load_memes()
    df_tr = df[df.split == "train"].reset_index(drop=True)
    df_val = df[df.split == "val"].reset_index(drop=True)
    y_t, y_p = encode_labels(df_tr)
    # encode with the full label set so ids agree across splits
    all_tpls = sorted(df.template_id.unique())
    y_t = df_tr.template_id.map({t: i for i, t in enumerate(all_tpls)}).to_numpy()

    model = MemeSwap.load(cfg, args.init) if args.init else MemeSwap(cfg)
    if args.init:  # PeftModel.from_pretrained loads adapters frozen
        for n, p in model.backbone.named_parameters():
            p.requires_grad_("lora_" in n)
    model.to(device)
    tok = Tokenizer(cfg)

    sampler = PKSampler(y_t.tolist(), y_p.tolist(), cfg["sampler"]["P"], cfg["sampler"]["K"],
                        seed=tc["seed"])
    dl = DataLoader(MemeDataset(df_tr, train_transform(cfg["image_size"])), batch_sampler=sampler,
                    collate_fn=collate, num_workers=tc["num_workers"], persistent_workers=True)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": tc["lr_lora"]}, {"params": head_params, "lr": tc["lr_head"]}],
        weight_decay=tc["weight_decay"],
    )
    total = args.max_steps or tc["epochs"] * len(sampler)
    warm = tc["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    caps = df_tr.caption_text.tolist()
    scenes = {"en": df_tr.scene_en.tolist(), "zh": df_tr.scene_zh.tolist()}
    yt_t, yp_t = torch.tensor(y_t), torch.tensor(y_p)

    log = open(out_dir / "log.jsonl", "a")
    step, best, bad, times = 0, -1.0, 0, []
    print(f"device={device} train={len(df_tr)} val={len(df_val)} steps/epoch={len(sampler)} total={total}")
    for epoch in range(10**6):
        model.train()
        for x, ix in dl:
            t0 = time.time()
            il = ix.tolist()
            x = x.to(device)
            z_t, z_p = model.encode_meme(x, tok([caps[i] for i in il]).to(device))
            l_tpl = supcon(z_t, yt_t[ix].to(device), lc["temp_supcon"])
            l_top = supcon(z_p, yp_t[ix].to(device), lc["temp_supcon"])
            l_nce = 0.0
            for lang in cfg["scene_langs"]:
                z_q = model.encode_query(tok([scenes[lang][i] for i in il]).to(device))
                l_nce = l_nce + info_nce(z_p, z_q, lc["temp_nce"]) / len(cfg["scene_langs"])
            l_orth = orthogonality(z_t, z_p)
            loss = l_tpl + lc["lambda_p"] * l_top + lc["lambda_t"] * l_nce + lc["lambda_o"] * l_orth
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if device == "mps":
                torch.mps.synchronize()
            times.append(time.time() - t0)
            if step % 10 == 0 or step == 1:
                rec = dict(step=step, epoch=epoch, loss=loss.item(), l_tpl=l_tpl.item(),
                           l_topic=l_top.item(), l_nce=float(l_nce), l_orth=l_orth.item(),
                           beta=model.beta.item(), sec_per_step=float(np.mean(times[-10:])))
                if device == "mps":
                    rec["mps_gb"] = torch.mps.driver_allocated_memory() / 1e9
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step >= total:
                break
        val = validate(model, tok, df_val, device, cfg)
        val.update(step=step, epoch=epoch, val=True)
        print(json.dumps(val), flush=True)
        log.write(json.dumps(val) + "\n")
        log.flush()
        if val["score"] > best:
            best, bad = val["score"], 0
            model.save(out_dir / "best")
            (out_dir / "best" / "val.json").write_text(json.dumps(val, indent=1))
        else:
            bad += 1
        if step >= total or bad >= tc["patience"]:
            break
    summary = dict(steps=step, best_val_score=best, sec_per_step_median=float(np.median(times)),
                   train_minutes=float(np.sum(times) / 60))
    if device == "mps":
        summary["mps_gb_peak_driver"] = torch.mps.driver_allocated_memory() / 1e9
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
