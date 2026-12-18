# 論文流程對照系統

把論文的「方法章節」整理成可以點擊的流程圖，並且每個步驟都能一鍵跳回原文對照。
實作內容對應 `期末專案發想報告.md`。

- **左邊**：流程圖。先看全文主幹（動機 → 方法 → 結論），對有興趣的方法步驟按「展開」，才即時產生細節。
- **右邊**：原文。點圖上任何方塊，右邊會跳到對應章節，並把用到的公式與原文句子標亮。
- **自動檢查**：模型產出的每張圖都要通過「不會破圖」和「沒有編造章節/公式編號」的檢查；
  沒過就把錯誤回饋給模型修正，最多重試 3 次；還是沒過就把該步驟標成**灰色（出處待確認）**。

---

## 快速開始

### 1. 安裝（只需要一次）

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2A. 先用「示範模式」試玩（不用 API 金鑰、不花錢）

```bash
.venv/bin/python server.py --mock
```

打開 http://localhost:8000 ，選範例論文 → 按「讀取」→ 點方塊 →「展開這一步的細節」。
示範模式用簡單規則假裝成模型，只是為了讓你看介面和流程，內容品質不代表真實結果。

想看「檢查失敗 → 重試」的效果：

```bash
MOCK_INJECT_ERRORS=1 .venv/bin/python server.py --mock       # 第一次故意出錯，重試後通過
MOCK_INJECT_ERRORS=always .venv/bin/python server.py --mock  # 一直出錯，最後變灰色
```

（記得先刪掉 `cache/` 資料夾，否則會直接讀到之前的暫存結果。）

### 2B. 使用 Groq 真正分析

1. 到 https://console.groq.com/keys 建立 API 金鑰。
2. 打開專案資料夾裡的 **`.env`** 檔，把金鑰貼在 `GROQ_API_KEY=` 後面：

```
GROQ_API_KEY=gsk_你的金鑰
PAPERFLOW_PROVIDER=groq
PAPERFLOW_MODEL=openai/gpt-oss-120b
```

3. 啟動：

```bash
.venv/bin/python server.py
```

終端機顯示「模式：groq」就成功了。`PAPERFLOW_MODEL` 可以換成 Groq 網站上列出的其他模型。
`.env` 裡有你的金鑰，**不要上傳或分享**這個檔案（`.env.example` 是不含金鑰的範本）。

### 2C. 改用 Claude

在 `.env` 改成 `PAPERFLOW_PROVIDER=claude`，並加上 `ANTHROPIC_API_KEY=你的金鑰`，
`PAPERFLOW_MODEL` 改成 `claude-opus-5-5`（或刪掉這行，Claude 預設就是它）。

兩種模式的暫存結果分開存放，換模型不會讀到彼此的結果。

> Groq 和 Claude 的差別：Claude 有「結構化輸出」，保證回傳的 JSON 格式完全正確；
> Groq 只保證是合法 JSON，欄位可能缺漏，這時會被自動檢查抓到並要求模型重寫，所以重試次數可能較多。

---

## 論文要怎麼準備

用 Markdown 純文字（發想報告提到：先用乾淨的文字當輸入，避免 PDF 轉換的雜訊）。
放進 `papers/` 資料夾就會出現在選單裡，或在網頁上按「貼上自己的論文」。

```markdown
# 論文標題

## Abstract
...

## 3 Method
## 3.2 Feature Extraction
內文可以寫 Section 3.1 或 Eq. (2)，系統會自動找出跨章節引用。

$$ s = \sum_i w_i h_i \tag{2} $$
```

- 章節標題前面要有編號（`3.2 ...`），系統才能對照「出自第幾節」。
- 公式用 `$$ ... $$` 包起來，用 `\tag{2}` 或結尾的 `(2)` 標編號。

---

## 專案結構（對照發想報告的五個階段）

| 報告中的階段 | 程式位置 | 做了什麼 |
|---|---|---|
| 論文前處理與結構索引 | `paperflow/paper_index.py` | 切出章節、段落、公式編號；找出跨章節引用 |
| 宏觀主幹抽取 | `paperflow/pipeline.py` → `macro()` | 只給模型摘要、導論、方法章開頭與結論，產生 3 段主幹 |
| 局部切片 + 子流程生成 | `paperflow/pipeline.py` → `expand()` | 只給模型該小節全文（加上被引用章節的摘要），並要求第一步輸入、最後一步產出和大步驟一致 |
| 語法檢查 + 公式標籤檢查 + 重試 | `paperflow/validator.py`、`paperflow/mermaid.py` | 不通過就回饋錯誤重試，最多 3 次；仍失敗標灰色並寫入 `logs/validation.jsonl` |
| 雙欄介面與出處高亮 | `server.py`、`static/` | 點方塊 → 右邊跳到原文並標亮公式與句子 |

其他：

- `paperflow/prompts.py`：給模型的指示與輸出格式。模型回傳 JSON（節點 + 箭頭），由程式轉成 Mermaid 圖，減少破圖。
- `paperflow/llm.py`：呼叫 Claude；另有離線用的假模型 `MockLLM`。
- `cache/`：已生成的結果會存在這裡，第二次點同一步驟會立即顯示。想重新生成就刪掉對應檔案。

---

## 量化實驗（消融對照）

**對照組**：整個方法章一次丟給模型，直接要完整流程圖。
**實驗組**：本系統（主幹 + 局部下鑽 + 介面約束 + 雙重檢查）。
兩組同模型、同設定，各跑 3 次取平均。

```bash
.venv/bin/python eval/run_experiment.py papers/sample_two_stage_classifier.md --gold eval/gold_sample.json
```

會使用 `.env` 設定的模型（也可加 `--provider groq` 或 `--provider claude` 指定）。結果會存在 `results/<論文名>-<時間>/`，其中 `summary.md` 是比較表，包含：

| 指標 | 意思 |
|---|---|
| 圖表語法錯誤率 | 有幾成的圖會破圖 |
| 節點召回率 | 標準答案的步驟，有幾成被找到（有沒有漏） |
| 節點精確率 | 系統畫的步驟，有幾成是對的（有沒有多畫、亂編） |
| 邊精確率 / 邊召回率 | 步驟之間的箭頭方向對不對、有沒有漏 |
| 出處標記正確率 | 標的章節與公式是否正確（自動近似，建議人工抽查） |
| 每張圖平均節點數 | 圖的複雜度，越少越好讀 |
| 耗時、token 數 | 成本 |

### 標準答案與配對

- 標準答案格式見 `eval/gold_sample.json`（範例論文的人工標註）。測試論文請照同樣格式自己標。
- 「系統步驟」和「標準步驟」是否描述同一件事，實驗腳本預設請同一個模型協助配對。
  想完全人工配對：

```bash
.venv/bin/python eval/evaluate.py eval/gold_sample.json results/.../ours_run1.json --template match.json
```

  填好 `match.json` 後：

```bash
.venv/bin/python eval/evaluate.py eval/gold_sample.json results/.../ours_run1.json --match match.json
```

- **標註一致性**：請同儕照同格式標一份（例如 `eval/gold_peer.json`），把它當成「系統輸出」來評估，
  得到的召回率／精確率就是兩位標註者的一致程度：

```bash
.venv/bin/python eval/evaluate.py eval/gold_sample.json eval/gold_peer.json --llm-match
```

---

## 注意事項

- 自動檢查只能抓「不存在的章節或公式編號」；編號存在但用錯地方，要靠人工評估（出處標記正確率）。
- 用 Claude 模式會產生 API 費用；每次展開都會呼叫模型，結果會暫存，重複點擊不會重複收費。
- 範例論文 `papers/sample_two_stage_classifier.md` 是為了示範而虛構的內容。
- 前端從 CDN 載入 Mermaid 與 KaTeX，第一次打開需要網路。若展示現場網路不穩，請事先把結果跑好存在 `cache/`。
