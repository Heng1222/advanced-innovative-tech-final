# CLAUDE.md

本 repo 是「進階創新科技技術」期末專案，接下來要實作的是**中文迷因檢索 side project（meme-swap）**。

- 完整計畫書：[docs/迷因檢索 Side Project 計畫書：CLIP + LoRA 子空間解纏.pdf](docs/迷因檢索%20Side%20Project%20計畫書：CLIP%20+%20LoRA%20子空間解纏.pdf)（11 頁；檔名寫 CLIP，內文主模型已改為 **SigLIP2**）。細節、表格與時程圖以 PDF 為準，下面是摘要。
- **與計畫書不同之處以本檔為準**（2026-12-01 決定）：
  1. 主打回應檢索與置換，重點是好玩與 demo 成效；
  2. 計畫書的「5 類情緒」改成「6 類**回應功能**」，計畫書中的 `z_emotion` 在本專案叫 `z_reaction`；
  3. 另加「**主題**」標籤，只用於篩選與加分，不進訓練；
  4. go/no-go 加上模板 × 回應功能覆蓋率檢查。
- 課程期末說明：`進階創新科技技術_final.pdf`。
- 計畫書中的 repo 名稱是 `meme-swap/`；程式碼直接放在本 repo 根目錄，依計畫書第 7 節的結構建立。

## 目標

「迷因換用法」檢索器，以台灣迷因為主：把梗圖的**模板**（長什麼樣）和**回應功能**（在對話裡拿來做什麼）拆成兩個子空間，用「A 的模板 + B 的用法」或一句中文情境找梗圖，並可用主題篩選。

**定位**：重點是**好玩與 demo 成效**。報告主打**回應檢索**（一句話找梗）與**置換**（同模板換用法）；模板檢索只當輔助。偽模板是用原始 SigLIP2 向量分群產生的，對照組在模板 Recall@5 上天生占優，所以不拿它當賣點。取捨時優先讓 demo 結果好看、好玩。

完成標準（三項都要達成）：
1. LoRA adapter + 投影頭可從 Hugging Face Hub 下載使用。
2. 留出資料上，`z_reaction` 的回應功能 Recall@5 與置換成功率明顯高於原始 SigLIP2 直接檢索。模板 Recall@5 照樣報告，但不列入成敗。
3. Demo 隨手測 20 個查詢，至少一半讓人覺得「對，就是這張」（最重要的一項）。

## 標籤設計

**回應功能**（`reaction`，單選，6 類）：判斷「這張圖在對話裡拿來回什麼」，不猜作者的內心感受。

| 類別 | 用來 | 例子 |
|---|---|---|
| `agree` 同意／附和 | 認同、支持、說好 | 「沒錯」「+1」「好喔」 |
| `refuse` 拒絕／不要 | 拒絕、不想做、抗拒 | 「我不要」「不可能」 |
| `mock` 嘲諷／吐槽 | 酸人、吐槽、反諷 | 「呵呵」「你說呢」 |
| `despair` 崩潰／求救 | 厭世、崩潰、累、求救 | 「我不行了」「救命」 |
| `speechless` 傻眼／無言 | 驚訝、傻眼、看不懂 | 「蛤？」「……」 |
| `celebrate` 開心／慶祝 | 開心、得意、慶祝 | 「太爽啦」「讚」 |

**主題**（`topics`，可多選、可空白）：`study` 學習、`work` 工作、`love` 感情、`food` 吃喝、`commute` 交通、`weather` 天氣、`money` 錢、`social` 人際，沒有主題的通用反應圖留空。主題**不進訓練**，只用於前端篩選與檢索加分。

兩個標籤由 Claude Code 在同一批一起標，幾乎不增加用量。若 MemeCMD 自帶的「適用情境、動機」標籤能對應到回應功能，優先轉換使用，以減少標記量。

## 資料（約 2,300 張）

- **MemeCMD**（GitHub，共 6,023 張）抽約 2,000 張，作訓練主體。
- **PTT 公開看板**爬約 1,500 張候選，篩後約 300 張台灣迷因，作 demo 索引主體。Threads / Dcard / IG 需登入、有反爬蟲，不使用。
- 收集、去重（pHash）、NSFW 過濾、OCR（PaddleOCR 繁中 + OpenCC）、偽模板分群（SigLIP2 向量 + UMAP/HDBSCAN）、回應功能與主題標記都由 Claude Code 完成，使用者只做審核。
- **標記方式**：程式把圖切成每批約 20 張，連同 OCR 文字與標記指示放進資料夾；Claude Code 逐批看圖、輸出 JSON，再由程式合併。不寫 API 呼叫程式。
- 標記欄位：`id, source, source_url, is_taiwan, ocr_text, ocr_conf, template_id, template_name, reaction（6 類）, reaction_conf, reaction_source（模型／人工審核）, topics（多選）, scene（一句情境描述）, split`。

**第 0 階段 Go/No-go**：
- 去重後 ≥ 2,000 張，且台灣 ≥ 200 張。
- 偽模板 ≥ 15 個，每個 ≥ 40 張。
- OCR 抽查 50 張，可讀率 ≥ 80%。
- 回應功能抽查 100 張，一致率 ≥ 70%。
- **模板 × 回應功能覆蓋率**：至少 N 個模板（暫定 N = 5）各自涵蓋 ≥ 3 種回應功能，每種 ≥ 5 張。這是置換 demo 能成立的前提。

未過則多抓看板、提高 MemeCMD 抽樣，或把回應功能 6 類併成 4 類（例如 agree+celebrate、despair+speechless）。

## 模型與方法

- 主模型 `google/siglip2-base-patch16-224`（多語、Apache-2.0）；備案 `OFA-Sys/chinese-clip-vit-base-patch16`，第 0 階段用 50 張台灣迷因 zero-shot 比較後二選一。
- **LoRA**：影像與文字 Transformer 的 attention `q_proj`、`v_proj`；`r=16, lora_alpha=32, lora_dropout=0.05`。另全量訓練三個投影頭（各一層 Linear，768→128，維度以 config 為準）。輸入 224 px。
- **前向流程**：
  - `h_img` = 影像 encoder(x)；`h_ocr` = 文字 encoder(ocr_text)（無字用零向量）
  - `h = h_img + β·h_ocr`（β 可學，初始 0.5；OCR 信心低時降權）
  - `z_template = norm(W_t·h_img)`、`z_reaction = norm(W_r·h)`
  - 查詢 / scene 句：`norm(W_q·h_txt)`，落在 `z_reaction` 空間
- **損失**：`L = SupCon(z_template, y_template) + λ_r·SupCon(z_reaction, y_reaction) + λ_t·InfoNCE(z_reaction, z_text) + λ_o·‖Z_templateᵀ Z_reaction‖_F²`，起始 `λ_r=1, λ_t=0.5, λ_o=0.1`。`template_id = other` 不進第一項。先不用 GRL。
- **取樣**：P×K，每 batch 8 個偽模板 × 8 張 = 64，同模板內盡量涵蓋不同回應功能。
- **置換檢索**：`q = α·z_template(A) ⊕ (1−α)·z_reaction(B)`（⊕ 為串接，256 維），FAISS 內積檢索；B 可為圖或一句話，α 為前端滑桿。
- **主題篩選與加分**：前端選了主題時，先篩出含該主題的圖（找不到足夠結果時退回全部），或對同主題結果的分數加上固定加分（例如 +0.05，以 demo 效果調整）。
- 對照組只有一個：原始 SigLIP2 向量直接檢索。
- 防過擬合：r ≤ 16、資料增強（裁切、顏色抖動）、以 val Recall@5 做 early stopping。

## 算力

- 全程在 **Mac mini 64GB**（`mps`），Colab T4 為備案。Mac 用 bf16 或 fp32；不支援的運算設 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- 第 0 階段先跑 100 步基準測試；一個 epoch < 15 分鐘就全程在 Mac。主訓練約 batch 64、15 epoch，預估 20–60 分鐘（未實測）。

## 工程架構

用 **uv** 管理；模型、索引與標註放 Hugging Face Hub。

```
pyproject.toml / uv.lock
configs/  sources.yaml · labeling.yaml（6 類回應功能、主題清單、給 Claude Code 的標記指示）· siglip2_lora.yaml
src/memeswap/
  data/  collect.py · clean.py · filter.py · ocr.py · cluster.py · label.py · review.py · split.py
  models/  · losses.py · samplers.py · train.py · evaluate.py · index.py
app/app.py                     # Gradio：「模板 × 用法」檢索、成果報告 兩個分頁
notebooks/colab_train.ipynb    # 備案
data/                          # 不進 git
```

- 依賴：`uv add torch transformers peft datasets faiss-cpu gradio huggingface_hub pillow pyyaml pandas pyarrow`；`--group data`：`requests beautifulsoup4 imagehash paddleocr paddlepaddle opencc umap-learn hdbscan`；`--dev`：`ruff pytest`。
- 執行：`uv sync --all-groups`，各步驟 `uv run python -m memeswap.data.<step>`；前端 `uv run python app/app.py`。
- HF repo：`<user>/meme-swap-siglip2-lora`（model，公開）、`<user>/meme-swap-index`（dataset，私人；元資料含 reaction 與 topics）、`<user>/meme-swap-data`（dataset，私人）。

## 時程與評估

- 第 0–4 階段約 6–8 個工作天；使用者只在第 1 階段末花 1–2 小時審核。每個階段結束都要有一次 GitHub commit，加上 HF 上對應的 repo 或 `results.json` 更新。
- 指標寫進 `results.json`：
  - 主指標：回應功能 Recall@5（台灣測試集另報）。
  - 主指標：置換成功率。隨機 300 組，算第一名模板 = A 且回應功能 = B 的比例；只從覆蓋率檢查通過的組合中抽。
  - 輔助指標：模板 Recall@5。
- 前端「模板 × 用法」分頁：一句話找梗，或選圖 A（模板）與圖 B / 一句話（用法），拉 α 滑桿；上方一排主題按鈕可篩選。結果附偽模板名稱、回應功能與主題。
- 成果報告與 demo 腳本以「一句話找梗」「同模板換用法」（例如同一張臉的拒絕版 → 附和版）「α 滑桿漸變」「主題 + 用法組合」（例如工作 × 崩潰）為主線。
- 前端預設只檢索台灣與繁體圖，可切換全部資料；頁尾標註資料來源與「僅供娛樂與學習」。只在本機執行，HF Spaces 留到延伸階段。

## 合規（必守）

- 圖片版權屬原作者：圖片只放 HF 私人 repo，公開的只有程式碼與模型。`data/` 與圖片不進 git。
- 爬蟲遵守 robots.txt 與網站條款、限速；不繞過登入、驗證碼或反爬蟲。
- 只保留圖與貼文網址，不保留帳號等個人資訊；NSFW 分類器過濾。
- Model card 寫明資料來源、標籤由模型自動產生並經人工審核、僅供娛樂與學習。

## 第 0 階段待驗證

- MemeCMD 的下載方式與格式；其「適用情境、動機」標籤能否轉成回應功能。
- 模板 × 回應功能覆蓋率（見 Go/No-go）。
- PTT 的候選看板，以及篩完能得到的迷因張數。
- PaddleOCR 在 50 張台灣迷因上的可讀率。
- Claude Code 每批標記的速度、用量與一致率。
- SigLIP2 + LoRA 在 Mac 上每步的秒數與記憶體用量。
