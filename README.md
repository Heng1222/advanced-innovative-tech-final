# meme-swap：模板 × 主題 梗圖檢索（SigLIP2 + LoRA 子空間解纏）

「進階創新科技技術」期末專案。把英文梗圖拆成兩個子空間：

- **模板（template）**：哪張底圖，例如 Drake、Two Buttons。
- **主題（topic）**：疊字在講什麼事，例如 school、work、gaming。

拆開之後可以：

1. **一句話找梗**：輸入「I didn't study for the exam」（v2 也支援中文）。
2. **置換**：「A 的模板 + B 的主題」，例如把講學校的 Drake 換成講工作的 Drake。

完整計畫、進度與結果見 [CLAUDE.md](CLAUDE.md)，指標在 [results/results.json](results/results.json)。

## 方法

```
圖片 ──► SigLIP2 影像 Transformer (ViT-B/16, LoRA on q/v) ──► h_img ──► W_t ──► z_template (128)
                                                                 │
疊字 ──► SigLIP2 文字 Transformer (LoRA on q/v) ──► h_txt ──► h = h_img + β·h_txt ──► W_p ──► z_topic (128)

查詢句 ─► SigLIP2 文字 Transformer ──► W_q ──► 落在 z_topic 空間
```

- 主模型 `google/siglip2-base-patch16-224`；LoRA `r=16, alpha=32`，加在兩個 Transformer 每層 attention 的 `q_proj`、`v_proj`；另訓練三個 768→128 的投影頭。可訓練參數 147 萬（約佔 0.4%）。
- 損失：`SupCon(z_template, 模板) + λp·SupCon(z_topic, 主題) + λt·InfoNCE(z_topic, 情境句) + λo·‖Z_tᵀ Z_p‖²`。
- 置換檢索：`q = α·z_template(A) ⊕ (1−α)·z_topic(B)`，FAISS 內積。

## 資料

[ImgFlip575K](https://github.com/schesa/ImgFlip575K_Dataset) 的 28 個模板、3,143 張（train 2,210 / val 310 / test 623）。
疊字文字與瀏覽數來自資料集；主題與情境句（英文、中文）由 Claude Code 以純文字批次標記，獨立抽查 100 筆一致率 89%。
圖片版權屬原作者，**不放進這個 repo**。

## 結果（留出的 test，623 張）

| 系統 | 主題 R@5（跨模板） | 主題 P@5（跨模板） | 模板 R@5 | 英文句找圖 R@5 | 中文句找圖 R@5 | 置換成功率（圖 B） | 置換成功率（一句話 B） |
|---|---|---|---|---|---|---|---|
| 原始 SigLIP2（影像，主要對照組） | 85.9% | 44.3% | 99.8% | 89.7% | 57.6% | 12.7% | 27.0% |
| 原始 SigLIP2（影像+疊字，公平對照組） | 88.5% | 55.5% | 94.2% | 86.8% | 49.8% | 8.7% | 13.3% |
| **v1：LoRA（英文）** | 92.4% | 80.4% | 100.0% | 91.2% | 53.8% | 76.0% | 68.7% |
| **v2：v1 + 中文情境句對齊** | 92.0% | 80.3% | 100.0% | 92.6% | 74.5% | 77.3% | 60.3% |
| 消融：v1 不輸入疊字（只看像素） | 87.4% | 71.6% | 100.0% | 86.2% | 45.7% | 66.0% | 61.3% |
| 變體 v1b（λp=0.5, λt=1.5） | 93.3% | 80.0% | 100.0% | 93.6% | 60.4% | 74.3% | 65.3% |

置換成功率 = 第一名的模板是 A 的、主題是 B 的（300 組）。「跨模板」= 檢索時排除與查詢同模板的圖。
模型在 Hugging Face：[maxbeettww/meme-swap-siglip2-lora](https://huggingface.co/maxbeettww/meme-swap-siglip2-lora)。

原始 SigLIP2 只按模板分群（左）；`z_template` 與 `z_topic` 各自按模板、主題分群（中、右）：

![UMAP](results/umap_v1.png)

## 重現

```bash
uv sync --group data --group dev
git clone --depth 1 https://github.com/schesa/ImgFlip575K_Dataset.git data/raw/imgflip575k
uv run python -m memeswap.data.collect sample      # 抽樣候選
uv run python -m memeswap.data.collect download    # 限速下載圖片
uv run python -m memeswap.data.clean               # 格式檢查、pHash 去重
uv run python -m memeswap.data.label prepare       # 產生標記批次（由 Claude Code 標記）
uv run python -m memeswap.data.label merge
uv run python -m memeswap.data.review              # 一致率與 Go/No-go
uv run python -m memeswap.data.split
uv run python -m memeswap.train --run v1           # Mac mini (MPS) 約 16 分鐘
uv run python -m memeswap.evaluate --run v1
uv run python -m memeswap.index --run v1
uv run python app/app.py                           # 本機 Gradio demo
```

## 聲明

資料來源為 imgflip.com 使用者創作的梗圖，版權屬原作者。主題標籤由模型自動產生並經抽查。僅供娛樂與學習。
