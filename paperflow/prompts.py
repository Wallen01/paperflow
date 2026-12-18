"""給模型的指示（提示詞）與輸出格式（JSON Schema）。

模型不直接寫 Mermaid，而是回傳「節點 + 箭頭」的 JSON，由程式轉成圖。
這樣可以大幅減少符號造成的破圖，也方便做出處檢查。
"""

from __future__ import annotations

import json


def _node_schema(with_stage: bool) -> dict:
    props = {
        "id": {"type": "string", "description": "英文字母開頭的短代號，例如 M1、s2"},
        "label": {"type": "string", "description": "步驟名稱，40 字以內"},
        "detail": {"type": "string", "description": "用一兩句白話說明這一步在做什麼"},
        "input": {"type": "string", "description": "這一步吃進什麼資料"},
        "output": {"type": "string", "description": "這一步產出什麼資料"},
        "section": {"type": "string", "description": "出自哪一節，只寫編號，例如 3.2"},
        "equations": {"type": "array", "items": {"type": "string"}, "description": "用到的公式編號，例如 [\"3\"]"},
        "evidence": {"type": "string", "description": "從原文逐字複製的一小段（15 字詞以內）"},
    }
    if with_stage:
        props["stage"] = {"type": "string", "enum": ["motivation", "method", "result"]}
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def flow_schema(with_stage: bool) -> dict:
    return {
        "type": "object",
        "properties": {
            "nodes": {"type": "array", "items": _node_schema(with_stage)},
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "from": {"type": "string"},
                        "to": {"type": "string"},
                        "label": {"type": "string", "description": "箭頭上傳遞的資料，可留空字串"},
                    },
                    "required": ["from", "to", "label"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["nodes", "edges"],
        "additionalProperties": False,
    }


MACRO_SCHEMA = flow_schema(with_stage=True)
SUBFLOW_SCHEMA = flow_schema(with_stage=False)

SYSTEM = """你是一位幫研究生讀論文的助教。你的工作是把論文的方法整理成「流程圖的節點與箭頭」。

寫作原則：
- 節點名稱與說明用繁體中文、白話、短句；專有名詞可保留英文（例如 Transformer、loss）。
- 只寫論文裡真的有的步驟，不要自己補。
- 每個節點都要標出處：section 只寫章節編號（例如 3.2），equations 只寫論文裡真的出現的公式編號。
  沒用到公式就給空陣列 []，寧可不標也不要猜。
- evidence 要從原文「逐字複製」一小段，讓讀者能在原文找到對應位置。
- 箭頭方向代表資料流動方向。"""


def macro_prompt(context: str) -> str:
    return f"""下面是一篇論文的摘要、導論、方法章的開頭與各小節標題、以及結論。
請整理出全文的「宏觀主幹」流程，分成三段：
1. motivation（研究動機）：1–2 個節點，說明要解決什麼問題。
2. method（核心方法）：3–7 個節點，照執行順序排列。每個節點盡量對應到方法章的一個小節（section 填那個小節編號）。
3. result（實驗與結論）：1–2 個節點。

箭頭：motivation → 第一個 method → … → 最後一個 method → result。
method 節點的 input / output 請寫清楚資料是什麼（例如「原始文字」、「詞向量矩陣」），之後會用來對接細節流程。

=== 論文內容 ===
{context}
"""


def subflow_prompt(parent: dict, context: str, allowed_sections: list[str]) -> str:
    return f"""使用者點了宏觀流程中的這個大步驟，想看它裡面的細節：

大步驟：{parent['label']}
說明：{parent.get('detail', '')}
大步驟的輸入：{parent['input']}
大步驟的產出：{parent['output']}

請根據下面的原文段落，把這個大步驟拆成 2–8 個細節步驟（資料怎麼一步步被處理）。

必須遵守的「對接規則」：
- 只能有一個起點、一個終點。
- 起點那一步的 input 必須「一字不差」寫成：{parent['input']}
- 終點那一步的 output 必須「一字不差」寫成：{parent['output']}
- section 只能用這些章節編號：{', '.join(allowed_sections)}
- 節點 id 用 s1、s2、s3…

=== 原文段落 ===
{context}
"""


def fix_prompt(errors: list[str]) -> str:
    bullet = "\n".join(f"- {e}" for e in errors)
    return f"""你剛才的結果沒有通過自動檢查，問題如下：
{bullet}

請只修正這些問題，其餘內容盡量保持不變，重新輸出完整的 JSON。"""


# ---------- 對照組（消融實驗用）：整章一次丟進去，直接要 Mermaid ----------

BASELINE_SYSTEM = "你是一位幫研究生讀論文的助教，擅長畫 Mermaid 流程圖。"


def baseline_prompt(method_text: str) -> str:
    return f"""請讀完下面整個方法章節，直接畫出「完整、詳細」的演算法流程圖。

要求：
- 只輸出 Mermaid flowchart 程式碼，用 ```mermaid 包起來，不要其他說明。
- 每個步驟的標籤最後用括號標出處，格式：（§章節編號, 式 公式編號）。例如：計算注意力（§3.2, 式 3）。沒有公式就寫（§3.2）。
- 節點名稱用繁體中文。
- 請確保語法正確、可以直接被 Mermaid 渲染。

=== 方法章節 ===
{method_text}
"""


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)
