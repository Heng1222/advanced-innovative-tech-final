"""SigLIP2 + LoRA with three projection heads (template / topic / query)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoModel, AutoTokenizer


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pooled(out):
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class MemeSwap(nn.Module):
    def __init__(self, cfg: dict, use_lora: bool = True, adapter_dir: str | Path | None = None):
        super().__init__()
        self.cfg = cfg
        base = AutoModel.from_pretrained(cfg["model_name"])
        for p in base.parameters():
            p.requires_grad_(False)
        if adapter_dir is not None:
            self.backbone = PeftModel.from_pretrained(base, str(adapter_dir))
        elif use_lora:
            lc = cfg["lora"]
            self.backbone = get_peft_model(
                base,
                LoraConfig(
                    r=lc["r"],
                    lora_alpha=lc["alpha"],
                    lora_dropout=lc["dropout"],
                    target_modules=list(lc["target_modules"]),
                    bias="none",
                ),
            )
        else:
            self.backbone = base
        d_in, d = base.config.vision_config.hidden_size, cfg["embed_dim"]
        self.head_template = nn.Linear(d_in, d)
        self.head_topic = nn.Linear(d_in, d)
        self.head_query = nn.Linear(d_in, d)
        self.beta = nn.Parameter(torch.tensor(float(cfg["beta_init"])))

    # raw (L2-normalized) tower features
    def image_features(self, pixel_values):
        return F.normalize(_pooled(self.backbone.get_image_features(pixel_values=pixel_values)), dim=-1)

    def text_features(self, input_ids):
        return F.normalize(_pooled(self.backbone.get_text_features(input_ids=input_ids)), dim=-1)

    def encode_meme(self, pixel_values, caption_ids=None):
        """-> (z_template, z_topic). The template head only sees the image."""
        h_img = self.image_features(pixel_values)
        h = h_img
        if caption_ids is not None and self.cfg.get("use_caption", True):
            h = h_img + self.beta * self.text_features(caption_ids)
        z_t = F.normalize(self.head_template(h_img), dim=-1)
        z_p = F.normalize(self.head_topic(h), dim=-1)
        return z_t, z_p

    def encode_query(self, input_ids):
        """Free-text query / scene sentence -> z_topic space."""
        return F.normalize(self.head_query(self.text_features(input_ids)), dim=-1)

    def heads_state(self) -> dict:
        keep = ("head_template", "head_topic", "head_query", "beta")
        return {k: v.cpu() for k, v in self.state_dict().items() if k.startswith(keep)}

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(str(out_dir / "adapter"))
        torch.save(self.heads_state(), out_dir / "heads.pt")

    @classmethod
    def load(cls, cfg: dict, ckpt_dir: str | Path) -> MemeSwap:
        ckpt_dir = Path(ckpt_dir)
        m = cls(cfg, adapter_dir=ckpt_dir / "adapter")
        m.load_state_dict(torch.load(ckpt_dir / "heads.pt", map_location="cpu"), strict=False)
        return m


class Tokenizer:
    """SigLIP expects lower-cased text padded to a fixed length."""

    def __init__(self, cfg: dict):
        self.tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.max_len = cfg["max_text_len"]

    def __call__(self, texts: list[str]) -> torch.Tensor:
        texts = [t.lower().replace(" | ", ". ") for t in texts]
        out = self.tok(
            texts, padding="max_length", truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        return out["input_ids"]
