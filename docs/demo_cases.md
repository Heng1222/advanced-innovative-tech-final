# Demo 案例集（適合簡報與現場展示）

全部用 v2 模型、在 3,143 張圖庫上實測（2026-12-01）。前端啟動：`uv run python app/app.py`。

這些是**挑過的**好案例，不代表平均表現；平均數字見 README 的結果表。文末列了要避開的查詢。

置換案例裡的「N/12」＝前 12 張結果中，模板是 A 的、而且主題標籤是目標主題的張數（依標註資料計算）。

對應的投影片用圖已經產生在 `data/figures/demo/`（含梗圖，不進 git）。

---

## 1. α 滑桿：最能展示「可操控」的一組

**圖 A**：Evil Kermit（講學校）。取得方式：搜尋 `I should do homework and chores but I'd rather nap`，點第一張，按「用選取的結果當 A」。
**文字**：`pineapple on pizza`

| α | 同模板（Evil Kermit） | 主題是 food | 第一名 |
|---|---|---|---|
| 0.0 | 0/12 | 12/12 | Change My Mind：PINEAPPLES DON'T BELONG ON PIZZA |
| 0.1 | 2/12 | 12/12 | Change My Mind：PINEAPPLES DON'T BELONG ON PIZZA |
| 0.2 | 7/12 | 12/12 | Evil Kermit：I SHOULDN'T BUY PIZZA. THERE IS FOOD AT HOME / ALSO ME: BUY IT |
| 0.3 | 11/12 | 11/12 | 同上 |
| 0.5 | 12/12 | 11/12 | 同上 |
| 0.8 | 12/12 | 12/12 | 同上 |
| 1.0 | 12/12 | 2/12 | Evil Kermit：I CAN CLEAN MY ROOM / LET YOUR BROTHER DO IT |

怎麼講：α=0 只看主題，全是各種模板的披薩梗；慢慢往右拉，Evil Kermit 一張一張換進來；到 0.5 全是「Evil Kermit 講食物」；拉到底只看模板，主題就不管了。

圖：`data/figures/demo/alpha_sweep_kermit_pizza.png`

同樣乾淨的另外兩組（α 從 0 → 0.5 → 1 的變化型態相同）：

- 圖 A：One Does Not Simply（搜 `You can't simply stay awake in class`）＋ `pineapple on pizza`。α=0.5 第一名：ONE DOES NOT SIMPLY TAKE THE LAST PIECE OF PIZZA。
- 圖 A：Bad Luck Brian（搜 `Sent home from school with a headache`）＋ `waiting for my crush to text back`。α=0.5 第一名：HIS CRUSH CALLS HIM UP AND SAYS, "COME ON OVER, THERE'S NO ONE HOME"。

---

## 1b. 滑桿兩端的極端案例

### 最左（α = 0）：只看主題 →「同主題、換模板」

最乾淨的展示方式是**只給圖 B、不給圖 A、文字框清空**，這時 LoRA 只用主題空間（等於滑桿拉到最左）。原始模型拿到同一張圖只會找長得像的，所以回傳的全是同一個模板。

操作：搜尋「取得圖 B 的查詢」，點第一張，按「用選取的結果當 B」，**清空文字框**，按搜尋；再切到原始模型對照。

下表每格是前 12 張的統計：主題對的張數／出現幾種不同模板／和圖 B 同模板的張數。

| 圖 B | 取得圖 B 的查詢 | LoRA（主題對／模板種類／同模板） | 原始（主題對／模板種類／同模板） |
|---|---|---|---|
| Change My Mind「PINEAPPLES DON'T BELONG ON PIZZA」 | `pineapple on pizza` | 12／12 種／1 | 2／1 種／12 |
| The Scroll of Truth「Clean your room. -Mom」 | `my mom yelling at me to clean my room` | 12／8 種／0 | 1／1 種／12 |
| Expanding Brain「IT RUNS FINE ON MY MACHINE…」 | `it works on my machine` | 12／10 種／0 | 1／1 種／12 |
| Evil Kermit「IM BROKE / BUY CARDS」 | `I'm broke until payday` | 12／9 種／0 | 0／1 種／12 |
| Ancient Aliens（work） | `my boss wants me to work overtime` | 12／10 種／0 | 0／1 種／12 |
| The Scroll of Truth「you have to study more to pass the exam」 | `I didn't study for the exam` | 12／12 種／1 | 3／1 種／12 |
| Waiting Skeleton「ME WAITING FOR YOU TO UPVOTE」 | `nobody upvotes my meme` | 12／8 種／0 | 2／1 種／12 |

LoRA 的前幾名（鳳梨披薩那組）：Batman「CAN I HAVE A PIZZA WITH PINEAPPLE」、Success Kid「ACCIDENTALLY ATE PINEAPPLE PIZZA」、Disaster Girl「THEY DIDN'T GIVE ME PIZZA」、Drake「HATING ON HAWAIIAN PIZZA BECAUSE OF PINEAPPLE」。
原始模型的前幾名：全是 Change My Mind，內容是「I will never change my mind」「My mind broke」之類。

怎麼講：同一張圖丟進去，原始模型回答「長得像的圖」，我們的模型回答「在講同一件事的圖」。這是整個專案最直觀的一張對比。

圖：`data/figures/demo/left_same_topic_*.png`（pizza、cleanroom、code、broke 四張）。

**有圖 A 時把滑桿拉到最左**也是同樣效果（圖 A 被完全忽略）。實測 12 張裡主題對的張數與模板種類：

| 圖 A | 文字 | 主題對 | 模板種類 |
|---|---|---|---|
| Evil Kermit | `pineapple on pizza` | 12/12 | 9 種 |
| Drake | `nobody upvotes my meme` | 12/12 | 11 種 |
| Mocking Spongebob | `I should go to the gym but I'm lazy` | 12/12 | 8 種 |
| Surprised Pikachu | `健身房辦了會員卻都沒去` | 11/12 | 8 種 |
| Drake | `暗戀的人不回我訊息` | 12/12 | 8 種 |

### 最右（α = 1）：只看模板 →「同模板、各種主題」

文字或圖 B 被完全忽略，結果全是圖 A 的模板，主題五花八門。實測 12 張全部同模板，出現的主題種類：

| 圖 A | 取得圖 A 的查詢 | 同模板 | 出現的主題 |
|---|---|---|---|
| One Does Not Simply | `You can't simply stay awake in class` | 12/12 | 8 種：food、gaming、internet、money、programming、relationships、school、work |
| Evil Kermit | `I should do homework and chores but I'd rather nap` | 12/12 | 6 種主題＋無主題 |
| Surprised Pikachu | `Homework takes over all of students' free time` | 12/12 | 7 種 |
| Bad Luck Brian | `Sent home from school with a headache` | 12/12 | 6 種主題＋無主題 |
| Expanding Brain | `Doing homework later and later, right as the teacher collects it` | 12/12 | 6 種主題＋無主題 |

這一端原始模型也做得到（它本來就擅長找同一張底圖），所以最右端本身不是亮點；它的作用是和最左端放在一起，說明同一個輸入可以拉出兩種完全不同的結果。

圖：`data/figures/demo/right_same_template_*.png`（上排 α=0、下排 α=1 的對照）。

---

## 2. 置換：LoRA 對原始模型差距最大的組合

操作：先搜「取得圖 A 的查詢」，點第一張設為 A，再把文字框改成「主題句」搜尋。然後切到「原始 SigLIP2」對照。

| 圖 A 的模板（原主題） | 取得圖 A 的查詢 | 主題句 | LoRA | 原始 | LoRA 前幾名 |
|---|---|---|---|---|---|
| Evil Kermit（school） | `I should do homework and chores but I'd rather nap` | `pineapple on pizza` | 11/12 | 2/12 | I SHOULDN'T BUY PIZZA… ALSO ME: BUY IT／ME: TIME TO EAT, ALSO ME: ORDER A PIZZA |
| One Does Not Simply（school） | `Can't pay attention in class when everyone has a laptop` | `pineapple on pizza` | 11/12 | 1/12 | ONE DOES NOT SIMPLY TAKE THE LAST PIECE OF PIZZA |
| Bad Luck Brian（school） | `Sent home from school with a headache` | `waiting for my crush to text back` | 11/12 | 2/12 | HIS CRUSH CALLS HIM UP…／9 months of learning Japanese, to find out that his crush is Korean |
| Surprised Pikachu（school） | `Homework takes over all of students' free time` | `waiting for my crush to text back` | 11/12 | 2/12 | me: *sees crush* crush: *gives me food*／Sends text at 3:00am, *No one responds* |
| Expanding Brain（school） | `Doing homework later and later, right as the teacher collects it` | `nobody upvotes my meme` | 12/12 | 3/12 | MAKE MEME / GET AN UPVOTE / MAKE MEME ASKING FOR UPVOTE… |
| Mocking Spongebob（school） | `Teacher says do your homework and I mock them back` | `nobody upvotes my meme` | 12/12 | 4/12 | no memes for you / No MeMEs FoR yOu |
| Woman Yelling at Cat（school） | `Teacher accuses me of stealing markers but I saw who did` | `one more game before bed` | 11/12 | 0/12 | Video games cause violence! / Me playing Pong |
| Surprised Pikachu（school） | `Teacher shocked when a student's answer is right and theirs is wrong` | `one more game before bed` | 8/12 | 0/12 | README 截圖用的就是這組 |

**中文主題句**（v2 才有的能力）：

| 圖 A | 取得圖 A 的查詢 | 主題句 | LoRA | 原始 |
|---|---|---|---|---|
| Drake（school） | `too shy to ask where class is so I wander around` | `媽媽叫我去打掃房間` | 11/12 | 0/12 |
| Expanding Brain（school） | `Doing homework later and later, right as the teacher collects it` | `媽媽叫我去打掃房間` | 9/12 | 0/12 |

注意：中文這兩組的結果主題是 family（講爸媽），但內容不一定是「打掃房間」，講的時候說「換成講家人的 Drake」比較準確。

圖：`data/figures/demo/swap_*.png`（每張上排 LoRA、下排原始模型）。

---

## 3. 置換：用圖當 B（不打字）

操作：設好圖 A 後，**清空文字框**，搜尋「取得圖 B 的查詢」、點第一張、按「用選取的結果當 B」，再清空文字框按搜尋。

| 圖 A | 圖 B | LoRA | 原始 | LoRA 前幾名 |
|---|---|---|---|---|
| Evil Kermit（school），搜 `I should do homework and chores but I'd rather nap` | Waiting Skeleton「ME WAITING FOR MY CRUSH TO SAY HI TO ME」，搜 `waiting for my crush to text back` | 9/12 | 0/12 | My girl mentioned marriage / RUN! |
| Drake（school），搜 `too shy to ask where class is so I wander around` | Ancient Aliens（work），搜 `my boss wants me to work overtime` | 9/12 | 1/12 | Going to work / Going back to sleep |

用圖當 B 比用句子不穩（下面有失敗例），現場展示建議以句子為主。

---

## 4. 一句話找梗

### 英文

| 查詢 | LoRA 前幾名 | 原始模型第一名 |
|---|---|---|
| `pineapple on pizza` | Change My Mind：PINEAPPLES DON'T BELONG ON PIZZA／Batman：CAN I HAVE A PIZZA WITH PINEAPPLE | 也對（Batman 那張） |
| `waiting for my crush to text back` | Waiting Skeleton：ME WAITING FOR MY CRUSH TO SAY HI TO ME／Y U No：Y U NO TEXT ME BACK | 也對 |
| `I should go to the gym but I'm lazy` | Evil Kermit：IT'S TIME TO GO TO THE GYM / MY BED LOOKS LONELY | 也對（First World Problems） |
| `it works on my machine` | Expanding Brain：IT RUNS FINE ON MY MACHINE / IT TIMES OUT ON A DIFFERENT MACHINE… | 也對（同一張） |
| `I'm broke until payday` | Evil Kermit：IM BROKE / BUY CARDS／Waiting Skeleton：WAITING FOR PAYDAY | 也對 |
| `nobody upvotes my meme` | Waiting Skeleton：ME WAITING FOR YOU TO UPVOTE／Running Away Balloon：ONE UPVOTE / ME / THE HATERS | **錯**：被 "nobody" 這個字帶走，回傳「Nobody: / Me:」梗 |
| `my little brother broke my stuff` | Evil Kermit：I CAN CLEAN MY ROOM / LET YOUR BROTHER DO IT／Drake：punishing the younger sibling… | **錯**：被 "broke" 帶走，回傳破產、車壞掉的 Success Kid |
| `my mom yelling at me to clean my room` | The Scroll of Truth：Clean your room. -Mom／Mocking Spongebob：MOM: GO CLEAN YOUR ROOM | 也對 |

`nobody upvotes my meme` 和 `my little brother broke my stuff` 最適合拿來對比：原始模型比對的是字面，LoRA 版比對的是在講什麼。但要老實說明，多數英文查詢原始模型本來就找得到（測試集 R@5 89.7% vs 92.6%）。

### 中文（v2）

| 查詢 | LoRA 前幾名 | 原始模型第一名 |
|---|---|---|
| `媽媽叫我去打掃房間` | Mocking Spongebob：mom: Clean your room / me: ClEaN yOuR rOoM | 也對 |
| `健身房辦了會員卻都沒去` | Roll Safe：EVERYONE HATES ON PLANET FITNESS BUT THEY ATTRACT PEOPLE WHO WILL PAY TO NEVER GO | **錯**：贏得健身房會籍的 Success Kid |
| `暗戀的人不回我訊息` | Waiting Skeleton：ME WAITING FOR MY CRUSH TO SAY HI TO ME／ME WAITING FOR YOU TO TEXT ME BACK | **錯**：Y U No 講情侶在 Facebook 曬恩愛 |
| `弟弟弄壞我的東西` | Drake：punishing the younger sibling who actually did it… | **錯**：無關的 Batman 梗 |
| `披薩上面放鳳梨` | Change My Mind：PINEAPPLES DON'T BELONG ON PIZZA | 也對 |
| `上班好累想下班` | Drake：Going to work / Going back to sleep／Waiting Skeleton：ME WAITING TO LEAVE WORK | 也對（THAT'S ENOUGH LIFE FOR ONE DAY CLOCKING OUT） |
| `房租太貴了` | Batman：PAY YO RENT! | 也對（同一張） |
| `期中考前一天才開始讀書` | Two Buttons：STUDY BUT REALLY PROCRASTINATING／One Does Not Simply：STUDY FOR AN EXAM | 普通（Futurama Fry 講新生去圖書館社交） |
| `忘記密碼了` | Roll Safe：I CHANGED ALL MY PASSWORDS TO "INCORRECT" | 也對（同一張） |

圖：`data/figures/demo/text_*.png`。

---

## 5. 建議的現場順序（約 2 分鐘）

1. 一句話：`pineapple on pizza` → 中文 `健身房辦了會員卻都沒去`。
2. 搜 `I should do homework and chores but I'd rather nap`，點第一張 Evil Kermit 設為 A。
3. 文字改成 `pineapple on pizza` 搜尋 → 全是 Evil Kermit 講食物。
4. 把 α 從 0.5 慢慢拉到 0，再拉到 1。
5. 切到「原始 SigLIP2」→ 結果還停在學校，滑桿不能拉。

---

## 要避開的查詢（實測結果不好）

| 查詢 | 問題 |
|---|---|
| `程式跑不出來` | 被「跑」帶走，回傳跑步的梗 |
| `報告都是我一個人在做` | 回傳無主題的梗 |
| `打電動打到天亮` | 有 gaming 但和熬夜無關 |
| `老師又出一堆作業` | 普通，沒有明確命中 |
| `網路又斷線了`、`女朋友生氣了不知道為什麼` | 先前測過，失敗 |
| `my team lost again` | 跑去 gaming 而不是 sports |
| `when the game lags at the worst moment` | 有 gaming 但和 lag 無關 |
| 圖當 B：One Does Not Simply ＋ 搜 `one more game before bed` 的第一張 | 那張圖其實沒有主題標籤（講賴床），結果 0/12 |
| 圖當 B：Bad Luck Brian ＋ 披薩圖 | 只有 3/12 |
