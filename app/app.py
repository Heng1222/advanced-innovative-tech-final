"""Gradio demo: find a meme with one sentence, or swap "template of A" x "topic of B".

Usage: uv run python app/app.py        (local only)
"""
from __future__ import annotations

import json

import gradio as gr
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from memeswap.config import DATA, IMAGES, RESULTS, ROOT, load_config
from memeswap.data.dataset import eval_transform
from memeswap.models.model import MemeSwap, Tokenizer, pick_device

INDEX = DATA / "index"
TOPICS = load_config("labeling.yaml")["topics"]
TOP_K = 12

info = json.loads((INDEX / "info.json").read_text())
meta = pd.read_parquet(INDEX / "meta.parquet")
raw_emb, lora_emb = np.load(INDEX / "raw.npz"), np.load(INDEX / "lora.npz")
# Exact inner-product search in numpy over the same vectors as the FAISS IndexFlatIP files
# (raw.faiss / lora.faiss). On macOS faiss-cpu and PyTorch each bundle libomp and crash when
# loaded in one process, and at ~3k vectors a matrix product is instant.
raw_mat = np.ascontiguousarray(raw_emb["img"], dtype=np.float32)
lora_mat = np.concatenate([lora_emb["template"], lora_emb["topic"]], axis=1).astype(np.float32)
ck = ROOT / "checkpoints" / info["run"]
cfg = yaml.safe_load((ck / "config.yaml").read_text())
device = pick_device()
model = MemeSwap.load(cfg, ck / "best").to(device).eval()
tok = Tokenizer(cfg)
tf = eval_transform(cfg["image_size"])
D = cfg["embed_dim"]
topic_sets = [set(t) for t in meta.topics]


def img_path(i: int) -> str:
    return str(IMAGES / f"{meta.id[i]}.jpg")


def caption(i: int) -> str:
    t = meta.topic_main[i]
    return f"{meta.template_name[i]} · {t if isinstance(t, str) else '—'}"


@torch.no_grad()
def encode_text(text: str, use_lora: bool) -> np.ndarray:
    ids = tok([text]).to(device)
    if use_lora:
        return model.encode_query(ids)[0].cpu().numpy()
    with model.backbone.disable_adapter():
        return model.text_features(ids)[0].cpu().numpy()


@torch.no_grad()
def encode_upload(im: Image.Image, use_lora: bool):
    """Uploaded image (no caption text available without OCR) -> (template vec, topic vec)."""
    x = tf(im.convert("RGB"))[None].to(device)
    if use_lora:
        z_t, z_p = model.encode_meme(x, None)
        return z_t[0].cpu().numpy(), z_p[0].cpu().numpy()
    with model.backbone.disable_adapter():
        e = model.image_features(x)[0].cpu().numpy()
    return e, e


def vectors(sel, upload, use_lora: bool):
    """Template / topic vectors of a gallery item (index) or an uploaded image."""
    if sel is not None:
        if use_lora:
            return lora_emb["template"][sel], lora_emb["topic"][sel]
        return raw_emb["img"][sel], raw_emb["img"][sel]
    if upload is not None:
        return encode_upload(upload, use_lora)
    return None, None


def search(text, a_sel, a_up, b_sel, b_up, alpha, topic, system):
    use_lora = system.startswith("LoRA")
    t_vec, _ = vectors(a_sel, a_up, use_lora)
    text = (text or "").strip()
    p_vec = encode_text(text, use_lora) if text else vectors(b_sel, b_up, use_lora)[1]
    if t_vec is None and p_vec is None:
        return [], "請輸入一句話，或選擇圖 A / 圖 B。"
    if use_lora:
        a = 1.0 if p_vec is None else 0.0 if t_vec is None else alpha
        q = np.concatenate([a * (t_vec if t_vec is not None else np.zeros(D)),
                            (1 - a) * (p_vec if p_vec is not None else np.zeros(D))])
        mat = lora_mat
    else:
        # Control group: one entangled space, so there is nothing to steer. A and B are simply
        # averaged with equal weight; the alpha slider is ignored (and disabled in the UI).
        alpha = 0.5
        parts = [(alpha if p_vec is not None else 1.0, t_vec), (1 - alpha if t_vec is not None else 1.0, p_vec)]
        q = sum(w * v for w, v in parts if v is not None)
        q = q / (np.linalg.norm(q) + 1e-9)
        mat = raw_mat
    order = [int(i) for i in np.argsort(-(mat @ q.astype(np.float32))) if i not in (a_sel, b_sel)]
    note = ""
    if topic != "全部":
        kept = [i for i in order if topic in topic_sets[i]]
        if len(kept) >= TOP_K:
            order = kept
        else:  # not enough results inside the topic: fall back to everything
            order = kept + [i for i in order if i not in set(kept)]
            note = f"（「{topic}」的結果不足 {TOP_K} 張，已補上其他主題）"
    top = order[:TOP_K]
    mode = "置換：A 的模板 × B 的主題" if t_vec is not None and p_vec is not None else (
        "同模板的圖" if p_vec is None else "一句話 / 同主題找梗")
    if not use_lora:
        mode = "A 與 B 的向量直接平均（對照組，無法分開調模板與主題）" if t_vec is not None and p_vec is not None else (
            "與 A 最像的圖" if p_vec is None else "一句話 / 與 B 最像的圖")
    return [(img_path(i), caption(i)) for i in top], f"{mode}｜{system} {note}", top


def do_search(*args):
    res = search(*args)
    return (res[0], res[1], res[2]) if len(res) == 3 else (res[0], res[1], [])


def pick(evt: gr.SelectData, shown):
    return shown[evt.index] if shown and evt.index < len(shown) else None


ALPHA_LABEL = "α：← 重主題 ｜ 重模板 →"


def toggle_alpha(system):
    """Only the LoRA model has separate template / topic subspaces to steer between."""
    if system.startswith("LoRA"):
        return gr.update(interactive=True, label=ALPHA_LABEL)
    return gr.update(interactive=False, label="α（原始 SigLIP2 是對照組，不能調模板／主題比重）")


def set_slot(sel):
    if sel is None:
        return None, None, "先點一張搜尋結果"
    return sel, img_path(sel), caption(sel)


def clear_slot():
    return None, None, ""


def report_md() -> str:
    path = RESULTS / "results.json"
    if not path.exists():
        return "尚未產生 results.json"
    r = json.loads(path.read_text())
    names = {"raw_image": "原始 SigLIP2（影像）", "raw_image_plus_text": "原始 SigLIP2（影像+疊字，公平對照）"}
    rows = ["| 系統 | 主題 R@5（跨模板） | 主題 P@5 | 模板 R@5 | 英文句找圖 R@5 | 中文句找圖 R@5 | 置換成功率（圖 B） | 置換成功率（一句話 B） |",
            "|---|---|---|---|---|---|---|---|"]
    for k, s in r["systems"].items():
        rows.append(
            f"| {names.get(k, 'LoRA ' + k)} | {s['topic_img2img_cross_template']['recall@5']:.1%} "
            f"| {s['topic_img2img_cross_template']['precision@5']:.1%} "
            f"| {s['template_img2img']['recall@5']:.1%} | {s['text2img_en']['instance_recall@5']:.1%} "
            f"| {s['text2img_zh']['instance_recall@5']:.1%} | {s['swap_image_B']['best']['success@1']:.1%} "
            f"| {s['swap_text_B']['best']['success@1']:.1%} |")
    m = r["meta"]
    head = (f"### 測試集結果（{m['n_test']} 張留出資料，{m['n_templates']} 個模板，"
            f"置換 {m['swap_pairs']} 組）\n\n")
    probes = "\n\n### 洩漏測試（線性分類器準確率，越接近隨機代表拆得越乾淨）\n\n```\n" + json.dumps(
        r.get("leakage_probes", {}), indent=1) + "\n```"
    return head + "\n".join(rows) + probes


with gr.Blocks(title="meme-swap") as demo:
    gr.Markdown("# meme-swap：模板 × 主題 梗圖檢索\nSigLIP2 + LoRA 把梗圖拆成「模板」與「主題」兩個子空間。")
    with gr.Tab("模板 × 主題"):
        a_sel, b_sel, cur, shown = gr.State(None), gr.State(None), gr.State(None), gr.State([])
        with gr.Row():
            text = gr.Textbox(label="一句話找梗（中英文皆可；有填就當作主題 B）",
                              placeholder="I didn't study for the exam", scale=4)
            system = gr.Radio(["LoRA（本專案）", "原始 SigLIP2"], value="LoRA（本專案）", label="模型", scale=2)
        topic = gr.Radio(["全部"] + TOPICS, value="全部", label="主題篩選")
        with gr.Row():
            with gr.Column():
                a_img = gr.Image(label="圖 A：提供模板（可上傳）", type="pil", height=220)
                a_txt = gr.Markdown()
                with gr.Row():
                    a_set = gr.Button("用選取的結果當 A")
                    a_clr = gr.Button("清除 A")
            with gr.Column():
                b_img = gr.Image(label="圖 B：提供主題（可上傳）", type="pil", height=220)
                b_txt = gr.Markdown()
                with gr.Row():
                    b_set = gr.Button("用選取的結果當 B")
                    b_clr = gr.Button("清除 B")
            with gr.Column():
                alpha = gr.Slider(0, 1, value=0.5, step=0.05, label=ALPHA_LABEL)
                go = gr.Button("搜尋", variant="primary")
                status = gr.Markdown()
        out = gr.Gallery(label="結果（點一張可設為 A 或 B）", columns=6, height=520, object_fit="contain")
        inputs = [text, a_sel, a_img, b_sel, b_img, alpha, topic, system]
        for trig in (go.click, text.submit, alpha.release, topic.change, system.change):
            trig(do_search, inputs, [out, status, shown])
        system.change(toggle_alpha, system, alpha)
        out.select(pick, shown, cur)
        a_set.click(set_slot, cur, [a_sel, a_img, a_txt])
        b_set.click(set_slot, cur, [b_sel, b_img, b_txt])
        a_clr.click(clear_slot, None, [a_sel, a_img, a_txt])
        b_clr.click(clear_slot, None, [b_sel, b_img, b_txt])
        a_img.upload(lambda: (None, "（上傳的圖）"), None, [a_sel, a_txt])
        b_img.upload(lambda: (None, "（上傳的圖）"), None, [b_sel, b_txt])
    with gr.Tab("成果報告"):
        gr.Markdown(report_md())
        for f in sorted(RESULTS.glob("umap_*.png")) + sorted((DATA / "figures").glob("examples_*.png")):
            gr.Image(str(f), label=f.stem, show_label=True)
    gr.Markdown("資料來源：ImgFlip575K（imgflip.com 使用者創作，版權屬原作者）。主題標籤由模型自動產生並經抽查。**僅供娛樂與學習。**")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", allowed_paths=[str(IMAGES), str(RESULTS), str(DATA / "figures")])
