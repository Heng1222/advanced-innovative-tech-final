# meme-swap：模板 × 主題 梗圖檢索（SigLIP2 + LoRA 子空間解纏）

「進階創新科技技術」期末專案。

## 這個專案的貢獻

**一句話**：把梗圖的向量拆成「模板」和「主題」兩個獨立的空間，讓檢索從「找長得像的圖」變成可以分別指定「要哪張底圖」和「要講什麼」。

### 原本的模型哪裡不好

一張梗圖有兩個成分：**模板**（哪張底圖，例如 Drake、Evil Kermit）和**主題**（疊字在講什麼，例如學校、工作、食物）。原始的 SigLIP2 把兩者壓在同一個向量裡，而且幾乎只看模板：

- **拿一張圖去找相似的圖，回來的全是同一個模板。** 給它一張「鳳梨不該放在披薩上」的 Change My Mind，前 12 張全是 Change My Mind，只有 2 張和食物有關。
- **沒辦法只取其中一個成分。** 想要「這個模板、但換個主題」時，只能把兩個向量平均，結果模板對了、主題卻還停在原圖的主題。置換成功率只有 12.7%。
- **沒有東西可以調。** 只有一個空間，就沒有「模板多一點還是主題多一點」這種旋鈕。

UMAP 上看得很清楚：原始模型的向量按模板縮成一團一團，每一團裡各種主題全混在一起（見下方「UMAP」）。

### 解纏之後能做到什麼

我們在 SigLIP2 上加 LoRA 和兩個投影頭，讓每張圖輸出兩個向量：`z_template`（哪張底圖）和 `z_topic`（在講什麼）。只訓練 147 萬個參數（約 0.4%），在 Mac mini 上 15 分鐘。

| 能力 | 原始 SigLIP2 | 本專案 |
|---|---|---|
| **置換**：A 的模板 + B 的主題，第一名就對 | 12.7% | **76.0%**（v1）／77.3%（v2） |
| **同主題換模板**：排除同模板後，前 5 張主題正確的比例 | 44.3% | **80.4%** |
| **α 滑桿**：連續調整模板與主題的比重 | 做不到 | 可以 |
| **中文句找圖**（R@5） | 57.6% | **74.5%**（v2，加入中文情境句對齊） |
| 英文句找圖（R@5） | 89.7% | 91.2%（v1）／92.6%（v2） |

數字來自留出的 test（623 張、28 個模板、置換 300 組）。具體例子：

- 同一張鳳梨披薩的圖，本專案回傳 12 張披薩梗，分屬 12 種不同模板。
- 圖 A 是講學校的 Evil Kermit、文字是 `pineapple on pizza`：α=0 全是各種模板的披薩梗，α=0.5 全是講食物的 Evil Kermit，α=1 全是 Evil Kermit、主題不限。

更多實測案例見 [docs/demo_cases.md](docs/demo_cases.md)。

### 限制（老實說）

- **英文一句話找圖只小贏。** 原始 SigLIP2 會讀圖上的字，本來就有約 90%；本專案的價值在置換與主題，不在這一項。
- **解纏不完全。** 從 `z_topic` 用線性分類器還猜得出模板（62%，隨機是 3.6%）；反方向乾淨（29%，基準 20%）。
- **範圍小。** 28 個模板、10 個粗主題、3,143 張圖；主題標籤由模型自動標記（抽查一致率 89%）。
- **新意的定位。** 已有研究做模板辨識與梗圖文字檢索（MemeSequencer、CM50 / mtrCLIP）；本專案做的是把兩者拆成可置換、可跨語言的兩個子空間，不是首創梗圖檢索。

完整計畫與進度見 [CLAUDE.md](CLAUDE.md)，指標在 [results/results.json](results/results.json)，報告講稿在 [docs/presentation.md](docs/presentation.md)。

## 方法

### 架構：資料怎麼從圖片變成兩個空間

每個方塊裡寫了那一步的向量形狀。橘色是有訓練的部分（LoRA 與三個投影頭），灰色是凍結的 SigLIP2，綠色是最後存下來的向量。

```mermaid
flowchart TD
    IMG["梗圖 224×224×3"] --> PATCH["切成 16×16 的 patch<br/>196 個 patch × 768 維"]
    PATCH --> VIT["影像 Transformer（ViT-B/16，12 層）<br/>每層 attention 的 q、v 加 LoRA r=16"]
    VIT --> POOLI["attention pooling + L2 正規化<br/>h_img：768 維"]

    CAP["疊字文字<br/>最多 64 個 token"] --> TXT["文字 Transformer（12 層）<br/>每層 attention 的 q、v 加 LoRA r=16"]
    TXT --> POOLT["取句子向量 + L2 正規化<br/>h_txt：768 維"]

    POOLI --> WT["投影頭 W_t<br/>Linear 768→128 + L2 正規化"]
    WT --> ZT(["z_template：128 維<br/>哪張底圖"])

    POOLI --> ADD["h = h_img + β·h_txt<br/>768 維，β 可學（訓練後約 0.66）"]
    POOLT --> ADD
    ADD --> WP["投影頭 W_p<br/>Linear 768→128 + L2 正規化"]
    WP --> ZP(["z_topic：128 維<br/>在講什麼"])

    Q["查詢句 / 情境句<br/>英文，v2 也有中文"] --> TXT2["同一個文字 Transformer<br/>（與上面共用權重與 LoRA）"]
    TXT2 --> POOLQ["句子向量 + L2 正規化<br/>768 維"]
    POOLQ --> WQ["投影頭 W_q<br/>Linear 768→128 + L2 正規化"]
    WQ --> ZQ(["z_query：128 維<br/>落在 z_topic 的空間"])

    classDef train fill:#ffe0b2,stroke:#e65100,color:#000
    classDef frozen fill:#eeeeee,stroke:#757575,color:#000
    classDef out fill:#c8e6c9,stroke:#2e7d32,color:#000
    class VIT,TXT,TXT2,WT,WP,WQ,ADD train
    class PATCH,POOLI,POOLT,POOLQ frozen
    class ZT,ZP,ZQ out
```

重點：

- **LoRA 只有一套，不分模板或主題。** 它微調兩個 Transformer 骨幹，讓 768 維的特徵更適合梗圖。
- **兩個空間是在投影頭才分開的。** `W_t` 和 `W_p` 是兩個各自獨立的線性層，把 768 維特徵各自壓成 128 維。
- **輸入有一點不同。** `z_template` 只看影像特徵；`z_topic` 看影像特徵加疊字的文字特徵。
- **查詢句走第三個投影頭 `W_q`**，輸出和 `z_topic` 在同一個空間，所以句子可以直接和圖的主題向量比對。

### 訓練：四個損失讓兩個頭分工

結構上兩個頭只是線性層，讓它們學到不同東西的是損失。每個 batch 是 8 個模板 × 8 張圖。

```mermaid
flowchart LR
    ZT(["z_template"]) --> L1["SupCon（模板標籤）<br/>同模板靠近、不同模板遠離"]
    ZP(["z_topic"]) --> L2["SupCon（主題標籤）× λp=1<br/>同主題靠近、不同主題遠離"]
    ZP --> L3["InfoNCE × λt=0.5<br/>每張圖靠近自己的情境句"]
    ZQ(["z_query（情境句）"]) --> L3
    ZT --> L4["正交懲罰 × λo=0.1<br/>兩個空間的輸出不要相關"]
    ZP --> L4
    L1 --> SUM["總損失"]
    L2 --> SUM
    L3 --> SUM
    L4 --> SUM
    SUM --> UPD["只更新 LoRA 與三個投影頭<br/>147 萬個參數，約 0.4%"]

    classDef out fill:#c8e6c9,stroke:#2e7d32,color:#000
    classDef loss fill:#bbdefb,stroke:#1565c0,color:#000
    class ZT,ZP,ZQ out
    class L1,L2,L3,L4,SUM loss
```

### 檢索：置換時兩個空間怎麼合起來

兩個空間各自算相似度，最後才把兩個**分數**加權相加；向量本身不相加。

```mermaid
flowchart TD
    A["圖 A"] --> AT(["A 的 z_template：128 維"])
    B["B：一張圖或一句話"] --> BP(["B 的主題向量：128 維<br/>圖用 z_topic，句子用 z_query"])

    G["圖庫 3,143 張<br/>每張都存了 z_template 與 z_topic"] --> GT(["候選圖的 z_template"])
    G --> GP(["候選圖的 z_topic"])

    AT --> S1["內積 → 模板相似度"]
    GT --> S1
    BP --> S2["內積 → 主題相似度"]
    GP --> S2

    S1 --> MIX["總分 = α × 模板相似度 + （1−α）× 主題相似度<br/>α 就是前端的滑桿"]
    S2 --> MIX
    MIX --> TOP["排序，取前 12 張"]

    classDef out fill:#c8e6c9,stroke:#2e7d32,color:#000
    classDef score fill:#bbdefb,stroke:#1565c0,color:#000
    class AT,BP,GT,GP out
    class S1,S2,MIX score
```

這等價於把兩個 128 維向量**串接**成 256 維再算一次內積：`q = α·z_template(A) ⊕ (1−α)·z_topic(B)`。

補充：

- 主模型 `google/siglip2-base-patch16-224`；LoRA `r=16, alpha=32, dropout=0.05`。
- 完整損失：`SupCon(z_template, 模板) + λp·SupCon(z_topic, 主題) + λt·InfoNCE(z_topic, 情境句) + λo·‖Z_tᵀ Z_p‖²`。

## 前端三種玩法背後怎麼做的

三種玩法背後都是同一件事：把每張梗圖事先算成向量存起來，搜尋時把輸入也變成向量，再找內積最大的 12 張。差別在用哪些向量。

### 事先準備：每張圖存兩個向量

3,143 張梗圖各自經過訓練後的模型，得到：

- **`z_template`（128 維）**：只看圖片像素，代表「哪張底圖」。
- **`z_topic`（128 維）**：看圖片加上面的疊字文字，代表「在講什麼」。

另外用沒訓練過的原始 SigLIP2 也各算一個 768 維的影像向量，給對照組用。

### 玩法 1：一句話找梗

1. 輸入的句子進文字 Transformer，再經過查詢投影頭，變成一個 128 維向量。
2. 這個向量和所有圖的 `z_topic` 算內積，取最高的 12 張。

訓練時模型學過「每張圖的 `z_topic` 要靠近描述它的情境句」，所以句子能直接落在主題空間裡找到對的圖。v2 多學了中文情境句，所以中文也能查。這個玩法完全不用 `z_template`。

### 玩法 2：置換

1. 從圖 A 拿它的 `z_template`（模板）。
2. 從 B 拿主題向量：B 是一句話就照玩法 1 算；B 是圖就拿那張圖的 `z_topic`。
3. 每張候選圖的分數 = `α × (候選圖的 z_template · A 的 z_template) + (1−α) × (候選圖的 z_topic · B 的主題向量)`。
4. 排序取前 12 張，A 和 B 自己會被排除。

因為模板和主題是兩個分開的向量，所以可以各拿一邊來組合。α 就是兩個分數的權重：α 大時模板不對的圖分數很低，全是 A 的模板；α 小時主題對但模板不同的圖也能排上來。

### 玩法 3：原始 SigLIP2（對照組）

原始模型每張圖只有一個向量，模板和主題混在一起：

- 一句話找梗：句子的文字向量直接和所有圖的影像向量算內積。
- 選了 A 和 B：把兩個向量各半平均成一個查詢向量，再去找最像的圖。

A 的向量裡同時帶著 A 的模板和 A 的主題，拿不掉其中一個，所以結果常常是「模板對了，但主題還是 A 原本的」。沒有兩個分數可以調權重，滑桿才停用。

### 主題篩選

搜尋排序完之後，只留下標籤含該主題的圖；不夠 12 張時用其他主題的結果補滿。它是用標註資料過濾，和模型無關。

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

### UMAP

把 test 的 623 張圖投影到 2D。每張圖三欄，分別是原始 SigLIP2 的影像向量、訓練後的 `z_template`、訓練後的 `z_topic`；上排依模板上色，下排依主題上色（灰色是沒有主題的圖）。

**v1（英文）**

![UMAP v1](results/umap_v1.png)

**v2（加中文情境句對齊）**

![UMAP v2](results/umap_v2.png)

怎麼讀：

- **左欄（原始模型）**：每個模板縮成一小團，但同一團裡各種主題的顏色全混在一起——原始模型幾乎只看「哪張底圖」。
- **中欄（`z_template`）**：一樣按模板分群，主題混在一起。這個空間只負責模板。
- **右欄（`z_topic`）**：分成 10 個主題群（下排），而每一群裡各種模板的顏色混在一起（上排）。這個空間只負責主題。

所以置換才做得到：模板從中欄的空間拿，主題從右欄的空間拿。

## 系統畫面

本機 Gradio 前端（`uv run python app/app.py`）的實際截圖，模型為 v2。

**一句話找梗**：輸入 `I didn't study for the exam`。

![一句話找梗](docs/screenshots/1_text_search.png)

**置換（LoRA）**：圖 A 是一張講學校的 Surprised Pikachu，文字輸入 `one more game before bed`。結果是同一個模板、但講打電動的梗圖。

![置換 LoRA](docs/screenshots/2_swap_lora.png)

**同樣的輸入切到原始 SigLIP2（對照組）**：模板還是 Surprised Pikachu，但主題全停在 school；α 滑桿停用，因為原始模型沒有分開的模板／主題空間可以調。

![置換 原始模型](docs/screenshots/3_swap_raw.png)

截圖裡的梗圖版權屬原作者，僅在這個私人 repo 內作為說明用；repo 若改為公開，請先移除 `docs/screenshots/`。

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
