# CLAUDE.md

本 repo 是「進階創新科技技術」期末專案：用 Transformer 做一個應用 project，並上台報告 5–6 分鐘。題目是**梗圖檢索 meme-swap：SigLIP2 + LoRA 子空間解纏**。

- 原始計畫書：[docs/迷因檢索 Side Project 計畫書：CLIP + LoRA 子空間解纏.pdf](docs/迷因檢索%20Side%20Project%20計畫書：CLIP%20+%20LoRA%20子空間解纏.pdf)。PDF 是中文表情包版，資料用 MemeCMD + PTT，因子是模板 × 情緒；方法、LoRA 設定、工程架構仍可參考。
- **2026-12-01 已改為英文梗圖、模板 × 主題的設計，與 PDF 不同之處一律以本檔為準。**
- `進階創新科技技術_final.pdf` 是先前另一份期末計畫書（UniXcoder 漏洞偵測），不是本專案。
- 計畫書中的 repo 名稱是 `meme-swap/`；程式碼直接放在本 repo 根目錄。

## 目前進度（2026-12-01）

**v1 與 v2 都已完成：資料、訓練、評估、前端、HF 上傳全部做完。** 剩下的是人要做的事：自己用前端測 20 個查詢（完成標準 3）、做投影片、錄備用 demo 影片。講稿與 demo 腳本在 [docs/presentation.md](docs/presentation.md)。

### 結果（留出的 test：623 張、28 個模板、置換 300 組；`results/results.json`）

| 系統 | 主題 R@5（跨模板） | 主題 P@5（跨模板） | 模板 R@5 | 英文句找圖 R@5 | 中文句找圖 R@5 | 置換成功率（圖 B） | 置換成功率（一句話 B） |
|---|---|---|---|---|---|---|---|
| 原始 SigLIP2（影像，主要對照組） | 85.9% | 44.3% | 99.8% | 89.7% | 57.6% | 12.7% | 27.0% |
| 原始 SigLIP2（影像+疊字，公平對照組） | 88.5% | 55.5% | 94.2% | 86.8% | 49.8% | 8.7% | 13.3% |
| **v1：LoRA（英文）** | 92.4% | 80.4% | 100.0% | 91.2% | 53.8% | 76.0% | 68.7% |
| **v2：v1 + 中文情境句對齊** | 92.0% | 80.3% | 100.0% | 92.6% | 74.5% | 77.3% | 60.3% |
| 消融：v1 不輸入疊字（只看像素） | 87.4% | 71.6% | 100.0% | 86.2% | 45.7% | 66.0% | 61.3% |
| 變體 v1b（λp=0.5, λt=1.5） | 93.3% | 80.0% | 100.0% | 93.6% | 60.4% | 74.3% | 65.3% |

- 置換成功率 = 第一名的模板 = A 且主題 = B。對照組在 α ∈ {0.3, 0.5, 0.7} 取最好的那個，LoRA 版三個 α 幾乎一樣。
- 「跨模板」= 檢索時把與查詢同模板的圖拿掉，所以不能靠「找同一張底圖」得分。主題 R@5 對照組就有 86%（10 個主題、取 5 張太容易中），**P@5 才看得出差距**，報告兩個都列。
- 句子找圖 = 用該圖的情境句當查詢、在 test 裡找回原圖。原始 SigLIP2 會讀圖上的字，所以英文本來就有 90%；LoRA 版的主要價值在置換與主題，不在英文找圖。

**完成標準（v1）**
1. ✅ adapter + 投影頭在 HF Hub：`maxbeettww/meme-swap-siglip2-lora`（公開，含 `v1/`、`v2/`），已實測可下載使用。
2. ✅ 主題 R@5 92.4% vs 85.9%、P@5 80.4% vs 44.3%；置換成功率 76.0% vs 12.7%。也贏公平對照組。
3. ⏳ 要由人判定。Claude 自己用 20 句測（英文 12、中文 8，v2 模型）：英文約 11/12、中文約 4.5/8 的前三名有合適的圖。中文失敗例：「網路又斷線了」「女朋友生氣了不知道為什麼」。

**v2**：中文句找圖 R@5 57.6%（原始）／53.8%（v1，沒教中文）→ **74.5%**（教了中文），英文與置換不受影響；一句話置換略降（68.7% → 60.3%）。前端預設用 v2。

**洩漏測試（解纏不算乾淨，報告要老實講）**

| 線性分類器（test 準確率） | 原始影像向量 | v1 `z_template` | v1 `z_topic` |
|---|---|---|---|
| 預測模板（隨機 3.6%） | 100.0% | 100.0% | 62.0%（洩漏） |
| 預測主題（猜最多的類別 20.2%） | 79.2% | 29.1%（洩漏） | 86.3% |

`z_template` 幾乎讀不出主題（29%，接近猜最多類別的 20%）；但 `z_topic` 仍讀得出模板（62%），因為同一模板的梗圖主題分佈本來就不均、且 `z_topic` 有吃影像特徵。UMAP（`results/umap_v1.png`、`umap_v2.png`）兩種上色都清楚分群。

**消融**：不輸入疊字、只看像素，置換成功率仍有 66.0%、主題 P@5 71.6%——模型能自己從像素讀出主題，所以前端上傳圖片不做 OCR 也能用（效果打折）。

**訓練**：v1 15 epoch、15 分鐘；v2 從 v1 接續 10 epoch、約 12 分鐘（MPS、每步 1.8–2.1 秒、約 20–23 GB）。超參數就是 `configs/siglip2_lora.yaml` 的起始值，只多試了一組 v1b，沒有再調。

**與原計畫不同之處**
- 前端檢索用 numpy 精確內積，不用 FAISS：這台 Mac 上 faiss-cpu 與 PyTorch 各帶一份 libomp，同一個 process 載入就會崩潰。`memeswap.index` 仍會輸出 `.faiss` 檔，結果與 numpy 相同。
- `h_img`、`h_txt` 先各自 L2 正規化再相加（`h = h_img + β·h_txt`），β 才有意義；訓練後 β ≈ 0.66。
- 模板清單沒有 Distracted Boyfriend、This is Fine（資料集沒有）。
- 前端切到「原始 SigLIP2」時 α 滑桿停用：原始模型是純對照組，A 與 B 的向量固定各半平均，只有 LoRA 版能調模板／主題比重（2026-12-01 使用者決定，用來突顯訓練後的可操控性）。
- `docs/screenshots/` 的前端截圖含梗圖縮圖，是「圖片不進 git」的例外（2026-12-01 使用者要求放進 README；GitHub repo 目前是私人的）。**repo 若要改公開，先移除這個資料夾。**
- 前端拿掉「主題篩選」按鈕（2026-12-02 使用者決定）：用標籤過濾不需要解纏，不是本專案的貢獻；主題一律用句子或圖 B 透過 `z_topic` 指定。下方「模型與方法」「時程與評估」裡提到主題篩選／主題按鈕的段落已不適用。
- 前端上傳圖片沒接 OCR（`app` 依賴群組沒裝）；上傳的圖只用像素。
- HF repo：`maxbeettww/meme-swap-siglip2-lora`（公開）、`maxbeettww/meme-swap-index`（私人）、`maxbeettww/meme-swap-data`（私人，含 `memes.parquet` 與 `images.zip`）。成功／失敗案例圖含梗圖，放在 `data/figures/`，不進 git。

### 第 0 階段紀錄（Go/No-go 全數通過，細節見 `results/phase0.json`）

- **資料集**：採用 ImgFlip575K（[schesa/ImgFlip575K_Dataset](https://github.com/schesa/ImgFlip575K_Dataset)）。99 個模板、57.5 萬筆，附疊字文字（`boxes`）與瀏覽數；repo 沒有授權聲明，圖片版權屬原作者，所以圖片只留本機／HF 私人 repo。資料集內沒有 Distracted Boyfriend 與 This is Fine。CM50、MemeMatch 沒用到。
- **抽樣**：28 個模板 × 130 張候選（每個主題用關鍵字配額 11 張分散主題，其餘取瀏覽數最高的），先用字詞黑名單排除政治／仇恨／NSFW。圖片從 `i.imgflip.com` 下載（robots.txt 允許；每秒 ≤ 4 個請求），3,640 張中 36 張已失效。
- **標記**：73 批純文字、由 Claude Code subagent 標記（同時產生 `scene_en` 與 `scene_zh`），另排除 447 筆不適合內容。**最後 3,143 張**，86.5% 有主題。
- **Go/No-go**：3,143 張 ≥ 2,000 ✅；28 個模板、最少 78 張 ✅；獨立抽查 100 筆 `topic_main` 一致率 89%（寬鬆 96%）✅；28 個模板都涵蓋 ≥ 3 種主題（每種 ≥ 5 張），共 223 個可置換組合 ✅。
- **切分**：train 2,210 / val 310 / test 623（依模板 × 主題分層）。
- **原始 SigLIP2 零樣本基準（test）**：主題 R@5（跨模板）85.9%、P@5 44.3%；模板 R@5 99.8%；英文句找圖 R@5 89.7%、中文 57.6%；置換成功率 12.7%（圖 B）／27.0%（一句話 B）。原始模型本身會讀圖上的字，所以英文句找圖很強；主題 R@5 太容易飽和，報告時同時列 P@5。
- **訓練基準**：Mac mini（MPS、fp32、batch 64）每步約 1.8 秒、記憶體約 20 GB；一次 15 epoch 約 16 分鐘。
- mtrCLIP 權重沒去找（選做）。

## Mac 開工步驟

1. `git pull`（或 `gh repo clone Heng1222/advanced-innovative-tech-final`）。
2. 安裝 uv（`brew install uv` 或官方安裝腳本），並確認 Python 3.11 或 3.12 可用。
3. 登入 Hugging Face：`uv run huggingface-cli login`。先在 HF 網頁建好 token，token 由使用者自己貼上。
4. 建立 `pyproject.toml` 與上述目錄結構，`uv sync --all-groups`。
5. 第 0 階段依序進行：
   1. 驗證 ImgFlip575K 與 CM50，下載少量樣本，檢查欄位、圖片連結與授權。
   2. 統計各模板的張數，抽樣 20–30 個模板。
   3. 試標 100 筆主題，算一致率與模板 × 主題覆蓋率。
   4. 原始 SigLIP2 零樣本基準，英文與中文查詢各測一次。
   5. 100 步訓練基準測試，記錄每步秒數與記憶體。
6. 依 Go/No-go 結果決定是否進入第 1 階段；結果寫進本檔的「目前進度」。

## 目標與定位

把英文梗圖拆成兩個子空間：**模板**（哪張底圖）與**主題**（字在講什麼事）。使用者可以：
1. 用一句話找梗，例如「I didn't study for the exam」；
2. 做「A 的模板 + B 的主題」置換，例如把講學校的 Drake 換成講工作的 Drake。

**定位**：重點是**好玩與 demo 成效**。報告主打一句話找梗與置換；取捨時優先讓 demo 結果好看、好玩。

**分兩版做**：
- **v1（必做）**：英文梗圖的模板 × 主題解纏，用英文查詢。
- **v2（有空再做）**：加入中文情境句對齊，讓中文和英文都能查。v1 先測零樣本的中文查詢效果，v2 再比較對齊後的效果，這組「沒教中文 vs. 教了中文」的對照放進報告。

完成標準（v1，三項都要達成）：
1. LoRA adapter + 投影頭可從 Hugging Face Hub 下載使用。
2. 留出資料上，`z_topic` 的主題 Recall@5 與置換成功率明顯高於原始影像對照組（見「對照組」）。模板 Recall@5 照樣報告，但不列入成敗，因為原始模型本來就擅長找長得像的圖。
3. Demo 隨手測 20 個查詢，至少一半讓人覺得「對，就是這張」（最重要的一項）。

## 兩個因子的定義

**模板（template）**：被重複使用的底圖與固定的笑點結構，例如：
- **Drake**：上格拒絕、下格讚許，表示「不要 A，要 B」。
- **Distracted Boyfriend**：表示「有了 A，卻被 B 吸引」。
- **This is Fine**：表示「大難臨頭還假裝沒事」。
- **Two Buttons**：表示「兩個都想要，很掙扎」。
- **Expanding Brain**：越來越扯的做法，反諷成越來越聰明。

模板標籤**直接用資料集提供的真實標籤**，不做分群。換臉、多加格子等變體歸為 `other` 或排除。

**主題（topic）**：疊字在講的生活領域。可多選；另選一個 `topic_main`，用於訓練。清單暫定：
`school, work, programming, gaming, relationships, money, food, sports, family, internet`

- 排除政治、仇恨、NSFW 內容，避免 demo 尷尬。
- 沒有明確主題的圖，`topics` 留空，不進主題的對比損失。

**模型要學到的距離關係**：

| 兩張圖 | `z_template` | `z_topic` |
|---|---|---|
| Drake（學校）vs Drake（工作） | 近 | 遠 |
| Drake（學校）vs This is Fine（學校） | 遠 | 近 |
| Drake（學校）vs This is Fine（工作） | 遠 | 遠 |

## 資料（約 2,000–3,000 張）

- **來源（依優先順序，取得方式、圖片連結、格式與授權第一天就要驗證）**：
  1. **ImgFlip575K 類資料集**：從 imgflip 收集，附模板名稱與疊字文字。
  2. **CM50**（[arXiv 2501.13851](https://arxiv.org/abs/2501.13851)）：從 ImgFlip 收集，50 個熱門模板、約 3.3 萬張。規模與我們需要的幾乎一樣，可能比 1 更合適。
  3. **MemeMatch**（[ICWSM](https://ojs.aaai.org/index.php/ICWSM/article/download/42785/50345/46886)）：約 30 萬張、2,083 個模板，結合 Reddit 與 ImgFlip，每張都有模板標籤。
  4. 其他附文字的英文梗圖資料集，例如 Memotion、MemeCap。
  - 不另寫爬蟲。
- **抽樣**：
  - 挑 20–30 個熱門模板，每個約 100 張。
  - 優先挑主題多樣的模板，同一模板內盡量涵蓋不同主題。
  - imgflip 梗圖品質參差，政治與低俗內容也多。資料集若有瀏覽數或讚數，**優先挑熱門的**，demo 才好笑。
- **前處理**：格式檢查、pHash 去重、NSFW 過濾。疊字文字直接用資料集提供的，**訓練不需要 OCR**；OCR 只在前端讓使用者上傳圖片時才用。
- **標記**：主題只看疊字文字就能判斷。程式把文字切成每批約 50 筆，連同標記指示放進資料夾；Claude Code 以**純文字批次**標記、輸出 JSON，再由程式合併。同一批也產生英文情境句 `scene_en`。不寫 API 呼叫程式。
- **標記欄位**：`id, source, source_url, template_id, template_name, caption_text, topics（多選）, topic_main, topic_conf, topic_source（模型／人工審核）, scene_en, scene_zh（v2）, split`。
- **切分**：train / val / test，依模板分層隨機切分。

**第 0 階段 Go/No-go**：
- 資料集拿得到，去重後 ≥ 2,000 張。
- ≥ 20 個模板，每個 ≥ 60 張。
- 主題標記抽查 100 筆，一致率 ≥ 80%。
- **模板 × 主題覆蓋率**：至少 N 個模板（暫定 N = 10）各自涵蓋 ≥ 3 種主題，每種 ≥ 5 張。這是置換 demo 能成立的前提。

未過的話：換備用資料集、增加每個模板的抽樣量，或合併相近的主題。

## 模型與方法

- 主模型 `google/siglip2-base-patch16-224`（多語、Apache-2.0）。
- **LoRA**：影像與文字 Transformer 的 attention `q_proj`、`v_proj`；`r=16, lora_alpha=32, lora_dropout=0.05`。另全量訓練三個投影頭，各一層 Linear，768→128，維度以 config 為準。輸入 224 px。
- **前向流程**：
  - `h_img` = 影像 encoder(x)；`h_txt` = 文字 encoder(caption_text)，無字時用零向量。
  - `h = h_img + β·h_txt`，β 可學，初始 0.5。
  - `z_template = norm(W_t·h_img)`，模板只看圖；`z_topic = norm(W_p·h)`。
  - 查詢或情境句：`norm(W_q·h_query)`，落在 `z_topic` 空間。
- **損失**：`L = SupCon(z_template, y_template) + λ_p·SupCon(z_topic, y_topic_main) + λ_t·InfoNCE(z_topic, z_scene) + λ_o·‖Z_templateᵀ Z_topic‖_F²`，起始 `λ_p=1, λ_t=0.5, λ_o=0.1`。`template_id = other` 不進第一項，`topics` 為空的不進第二項。先不用 GRL。
- **取樣**：P×K，每 batch 8 個模板 × 8 張 = 64，同模板內盡量涵蓋不同主題。
- **置換檢索**：`q = α·z_template(A) ⊕ (1−α)·z_topic(B)`，⊕ 為串接，共 256 維，用 FAISS 內積檢索。
  - B 可以是圖，也可以是一句話；α 為前端滑桿。
  - 反方向也支援：把 A、B 角色對調，就是「同主題換模板」。
- **主題篩選**：前端選了主題時，先篩出含該主題的圖；結果不夠時退回全部。
- **對照組**：
  1. **原始影像對照組（主要）**：原始 SigLIP2 的影像向量直接檢索。完成標準與前端的「原始 / LoRA」切換開關都用它。
  2. **公平對照組（選做，放附錄）**：原始 SigLIP2 的影像向量與疊字文字向量取平均。不用訓練，只多算一組向量，成本約幾分鐘，所以有時間就順手比較，結果放附錄或備用投影片，不列入成敗。評分者若問「LoRA 版是不是只是多看了文字」，可以拿它回答。
  3. （選做）mtrCLIP：CM50 論文中專為梗圖檢索微調的 CLIP，拿得到權重才做。
  - 定位是好玩的期末作業，對照組比較點到為止，不追求嚴謹的學術比較。
- 防過擬合：r ≤ 16、資料增強（裁切、顏色抖動）、以 val Recall@5 做 early stopping。

## 選做實驗（強化「解纏」的說服力）

模板主要來自圖片、主題主要來自文字，所以評分者可能質疑「解纏是免費的」。時間允許時做：
- **洩漏測試**：凍結向量，用線性分類器從 `z_topic` 預測模板、從 `z_template` 預測主題；越接近隨機，代表拆得越乾淨。
- **只看圖的消融實驗**：不輸入疊字文字（`β·h_txt` 拿掉），讓 `z_topic` 自己從像素讀主題。若成功，是報告亮點，前端上傳圖片也可以不用 OCR。
- **去字版模板頭**：參考 MemeMatch 的做法，先把圖上的字遮掉再算 `z_template`，減少主題資訊從像素漏進模板空間。

## v2：中文對齊（有空再做）

- Claude Code 為每張圖再寫一句中文情境句 `scene_zh`，例如「期中考前一天才開始讀」。可以和 v1 的標記同一批產生，也可以之後補。
- 把 `scene_zh` 加進同一個 InfoNCE 損失，與 `scene_en` 一起使用；從 v1 的 checkpoint 接續訓練。模型結構、索引、前端都不需要改。
- 評估：用同一組中文查詢，比較 v1（零樣本）與 v2（對齊後）的主題 Recall@5 和 demo 結果。

## 算力與儲存

- 全程在 **Mac mini 64GB**（`mps`），Colab T4 為備案。Mac 用 bf16 或 fp32；遇到不支援的運算時，設 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- 第 0 階段先跑 100 步基準測試。單次主訓練（batch 64、約 15 epoch）預估 15–40 分鐘，含調參約 2–5 小時，都還沒實測。
- 主題標記是純文字，約 50 批，預估 1–2 小時。
- 本機約需 8–12 GB，建議預留 20 GB；雲端合計約 2 GB。

## 工程架構

用 **uv** 管理；模型、索引與標註放 Hugging Face Hub。

```
pyproject.toml / uv.lock
configs/  sources.yaml（資料集位置、模板清單、每模板抽樣數）· labeling.yaml（主題清單、給 Claude Code 的標記指示）· siglip2_lora.yaml
src/memeswap/
  data/  collect.py（下載與抽樣）· clean.py · label.py（準備文字批次、合併結果）· review.py · split.py
  models/  · losses.py · samplers.py · train.py · evaluate.py · index.py
app/app.py                     # Gradio：「模板 × 主題」檢索、成果報告 兩個分頁
notebooks/colab_train.ipynb    # 備案
data/                          # 不進 git
```

- 依賴：
  - 核心：`uv add torch transformers peft datasets faiss-cpu gradio huggingface_hub pillow pyyaml pandas pyarrow`
  - `--group data`：`requests imagehash umap-learn`
  - `--group app`：`paddleocr paddlepaddle`，只有前端上傳圖片時需要
  - `--dev`：`ruff pytest`
- 執行：`uv sync --all-groups`，各步驟 `uv run python -m memeswap.data.<step>`；前端 `uv run python app/app.py`。
- HF repo：`<user>/meme-swap-siglip2-lora`（model，公開）、`<user>/meme-swap-index`（dataset，私人）、`<user>/meme-swap-data`（dataset，私人）。

## 時程與評估

- v1 約 5–6 個工作天：資料驗證與下載 1 天、標記與審核 0.5–1 天、訓練與評估 1–2 天、前端與報告 1–2 天。v2 再加 1–2 天。
- 每個階段結束都要有一次 GitHub commit，加上 HF 上對應的 repo 或 `results.json` 更新。
- 指標寫進 `results.json`：
  - 主指標：主題 Recall@5。
  - 主指標：置換成功率。隨機 300 組，算第一名模板 = A 且主題 = B 的比例，只從覆蓋率檢查通過的組合中抽。
  - 輔助指標：模板 Recall@5、UMAP 圖（依模板與依主題上色各一張，比較原始模型與 LoRA）。
- **前端「模板 × 主題」分頁**：
  - 一句話找梗；或選圖 A（模板）與圖 B / 一句話（主題），拉 α 滑桿。
  - 上方一排主題按鈕可篩選；可切換「原始 SigLIP2 / LoRA」。
  - 結果附模板名稱與主題。
- **成果報告分頁**：Recall@5 表、置換成功率、UMAP、成功與失敗案例。
- 頁尾標註資料來源與「僅供娛樂與學習」。只在本機執行。

**上台報告（5–6 分鐘）**：
- 開場：一句話找梗。
- 問題與方法：架構圖要讓評分者看見 Transformer，包括 ViT patch、attention、LoRA 加在 q/v 上、兩個投影頭。
- Demo 約 2 分鐘：同模板換主題、α 滑桿、切換原始模型與 LoRA；有 v2 的話加中文查詢。
- 結果：Recall@5 表與 UMAP。
- 限制與結論。
- 事先錄好備用 demo 影片，主線查詢也要事先挑好。

## 相關研究與新意定位

以下為初步搜尋結果，不是完整的文獻回顧。

| 研究 | 做了什麼 |
|---|---|
| [MemeSequencer](https://ar5iv.labs.arxiv.org/html/1802.04936)（WWW 2018） | 辨識模板，再把疊字資訊與底圖分開；用傳統稀疏表示，沒做置換檢索 |
| [CM50 / mtrCLIP](https://arxiv.org/abs/2501.13851)（2025） | ImgFlip 50 模板資料集，微調 CLIP 做文字 ↔ 梗圖檢索 |
| [Decoding Memes](https://arxiv.org/html/2408.08126)（2024） | 比較 CLIP、pHash、CNN 等模板辨識方法，以 ImgFlip 當真實標籤 |
| [MemeMatch](https://ojs.aaai.org/index.php/ICWSM/article/download/42785/50345/46886)（ICWSM） | 30 萬張、2,083 模板；嵌入前用 OCR 去掉模板上的字 |
| [A Template Is All You Meme](https://arxiv.org/html/2311.06649v2)（NAACL 2025） | 5,200 多個模板的知識庫，以嵌入距離對應模板 |
| [Memetic Matching](https://arxiv.org/abs/2508.03562v1)（2025） | 指出隨機抽樣的梗圖只有約 55% 是模板型，這是本專案的適用限制 |
| [組合式影像檢索綜述](https://arxiv.org/html/2502.18495v2) | 「參考圖 + 修改文字」找目標圖，概念接近我們的置換 |

**新意的說法**（不要說「首創梗圖檢索」）：已有研究做模板辨識與梗圖文字檢索；本專案把模板與主題拆成兩個子空間，做出可置換、可跨語言的檢索。初步搜尋沒找到這種組合。報告要引用 MemeSequencer 與 CM50。

## 可行性評估（主觀估計，未實測）

| 項目 | 估計 |
|---|---|
| 工程可行（流程跑通、模型上 HF、本機 demo） | 90% |
| 資料集拿得到 | 75%；有備用資料集的話 90% |
| 第 0 階段一次過關／用了備案後過關 | 70% / 90% |
| 主題 Recall@5 贏原始影像對照組（完成標準）／贏公平對照組（附錄） | 90% / 70% |
| 置換成功率明顯贏對照組 | 85% |
| UMAP 兩種上色都清楚分群 | 65–70% |
| 乾淨的解纏（洩漏測試接近隨機） | 55% |
| Demo 20 個查詢 ≥ 10 個讓人滿意 | 70%；依熱門度挑圖可到 75–80% |
| **v1 三項完成標準全部達成** | **70–75%** |
| v2 做完且中文查詢明顯改善 | 約 50%，主要看時程 |

主要風險依序：資料集取得、imgflip 梗圖品質、主題資訊從像素洩漏。

## 合規（必守）

- 圖片版權屬原作者：圖片只放 HF 私人 repo，公開的只有程式碼與模型。`data/` 與圖片不進 git。
- 依資料集提供的連結下載圖片時要限速；不繞過登入、驗證碼或反爬蟲。
- 不保留上傳者帳號等個人資訊；NSFW 過濾；排除政治與仇恨內容。
- Model card 寫明資料來源、主題標籤由模型自動產生並經人工審核、僅供娛樂與學習。

## 第 0 階段待驗證

- ImgFlip575K 類資料集與 CM50 的實際來源、圖片連結是否有效、格式與授權，以及是否附瀏覽數或讚數；MemeMatch 等備用資料集是否可用。
- mtrCLIP 權重是否公開。
- 各模板的張數與主題分佈，以及模板 × 主題覆蓋率。
- Claude Code 標記主題的速度與一致率。
- 原始 SigLIP2 的零樣本表現：英文查詢與中文查詢各測一次，作為 v1 與 v2 的比較基準。
- SigLIP2 + LoRA 在 Mac 上每步的秒數與記憶體用量。
