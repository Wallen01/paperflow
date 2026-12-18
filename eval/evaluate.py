"""量化評估：拿系統產出的流程，和人工整理的標準答案比較。

四項內容指標（照發想報告定義）：
- 節點召回率：標準答案的步驟，有幾成被系統找到？（有沒有漏）
- 節點精確率：系統產出的步驟，有幾成對得上標準答案？（有沒有多畫、亂編）
- 邊精確率 / 邊召回率：對得上的步驟之間，箭頭方向是否正確、有沒有漏掉依賴。
  系統的步驟比標準答案細時，中間「對不上的步驟」會被跳過再連線，避免粒度不同造成誤判。
- 出處標記正確率：對得上的步驟中，章節相同、且標的公式都在標準答案允許範圍內的比例。
  （這是自動近似值；最終請人工抽查 report 裡逐節點的對照表。）

配對規則（實驗前固定）：兩個節點描述同一個演算法步驟即算配對；一個標準節點最多配一個系統節點。
若標準步驟較粗、由好幾個系統步驟合成，則挑其中最具代表性的一個配對。

用法：
    # 1) 產生配對範本，人工填寫後再評估
    python eval/evaluate.py eval/gold_sample.json results/xxx/ours_run1.json --template match.json
    # 2) 用人工配對評估
    python eval/evaluate.py eval/gold_sample.json results/xxx/ours_run1.json --match match.json
    # 3) 讓模型（Groq 或 Claude）協助配對（之後建議人工複查）
    python eval/evaluate.py eval/gold_sample.json results/xxx/ours_run1.json --llm-match
    # 4) 標註一致性：把第二位標註者的答案當成「系統輸出」即可
    python eval/evaluate.py eval/gold_sample.json eval/gold_peer.json --llm-match
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paperflow.paper_index import normalize_eq_label, normalize_section_id  # noqa: E402

MATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"pred": {"type": "string"}, "gold": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["pred", "gold", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pairs"],
    "additionalProperties": False,
}


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------- 配對 ----------------

def one_to_one(pairs: dict[str, str], pred_ids: set, gold_ids: set) -> dict[str, str]:
    """確保一個標準節點最多配一個系統節點（先到先配）。"""
    out, used = {}, set()
    for p, g in pairs.items():
        if p in pred_ids and g in gold_ids and g not in used:
            out[p] = g
            used.add(g)
    return out


def llm_match(gold: dict, pred: dict, mock: bool = False, llm=None) -> dict[str, str]:
    if mock:  # 假配對：同一節裡、照順序配
        pairs, used = {}, set()
        for p in pred["nodes"]:
            for g in gold["nodes"]:
                if g["id"] not in used and normalize_section_id(p.get("section", "")) == g["section"]:
                    pairs[p["id"]] = g["id"]
                    used.add(g["id"])
                    break
        return pairs
    from paperflow.llm import make_llm

    llm = llm or make_llm()
    prompt = (
        "請把「系統步驟」和「標準步驟」配對。規則：兩者描述同一個演算法步驟才配對；"
        "一個標準步驟最多配一個系統步驟；對不上的就不要配。只看語意，不看出處標註。"
        "標準步驟可能比系統步驟粗：如果好幾個系統步驟合起來才等於一個標準步驟，"
        "請從中挑最能代表它的那一個來配對，不要因為粒度不同就放棄配對。\n\n"
        f"標準步驟：\n{json.dumps([{'id': g['id'], 'label': g['label']} for g in gold['nodes']], ensure_ascii=False)}\n\n"
        f"系統步驟：\n{json.dumps([{'id': p['id'], 'label': p['label'], 'detail': p.get('detail', '')} for p in pred['nodes']], ensure_ascii=False)}"
    )
    conv = llm.start_json("你是嚴謹的評估助理。", prompt, MATCH_SCHEMA)
    pairs = conv.result.get("pairs", []) if isinstance(conv.result, dict) else []
    return {str(x.get("pred")): str(x.get("gold")) for x in pairs if isinstance(x, dict)}


# ---------------- 指標 ----------------

def induced_edges(pred: dict, matched: set) -> set[tuple[str, str]]:
    """從每個「對得上的節點」出發，穿過對不上的節點，找到下一批對得上的節點。"""
    nxt: dict[str, list[str]] = {}
    for a, b in pred["edges"]:
        nxt.setdefault(a, []).append(b)
    out = set()
    for start in matched:
        seen, q = {start}, deque(nxt.get(start, []))
        while q:
            n = q.popleft()
            if n in seen:
                continue
            seen.add(n)
            if n in matched:
                out.add((start, n))
            else:
                q.extend(nxt.get(n, []))
    return out


def citation_ok(p: dict, g: dict) -> bool:
    if normalize_section_id(p.get("section", "")) != normalize_section_id(g["section"]):
        return False
    pe = {normalize_eq_label(e) for e in p.get("equations", []) if e}
    ge = {normalize_eq_label(e) for e in g.get("equations", [])}
    if not pe <= ge:  # 標了標準答案沒有的公式
        return False
    return not ge or bool(pe & ge)  # 標準答案有公式時，至少要標到一個


def ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def evaluate(gold: dict, pred: dict, match: dict[str, str]) -> dict:
    gold_nodes = {g["id"]: g for g in gold["nodes"]}
    pred_nodes = {p["id"]: p for p in pred["nodes"]}
    match = one_to_one(match, set(pred_nodes), set(gold_nodes))
    matched = set(match)

    gold_edges = {tuple(e) for e in gold["edges"]}
    mapped = {(match[a], match[b]) for a, b in induced_edges(pred, matched) if match[a] != match[b]}
    correct_edges = mapped & gold_edges

    cites = {p: citation_ok(pred_nodes[p], gold_nodes[g]) for p, g in match.items()}
    rows = [
        {
            "pred": p, "pred_label": pred_nodes[p]["label"],
            "gold": match.get(p), "gold_label": gold_nodes[match[p]]["label"] if p in match else None,
            "pred_cite": [pred_nodes[p].get("section"), pred_nodes[p].get("equations", [])],
            "gold_cite": [gold_nodes[match[p]]["section"], gold_nodes[match[p]]["equations"]] if p in match else None,
            "citation_ok": cites.get(p),
        }
        for p in pred_nodes
    ]
    return {
        "node_recall": ratio(len(matched), len(gold_nodes)),
        "node_precision": ratio(len(matched), len(pred_nodes)),
        "edge_precision": ratio(len(correct_edges), len(mapped)),
        "edge_recall": ratio(len(correct_edges), len(gold_edges)),
        "citation_accuracy": ratio(sum(cites.values()), len(cites)),
        "counts": {"gold_nodes": len(gold_nodes), "pred_nodes": len(pred_nodes), "matched": len(matched),
                   "gold_edges": len(gold_edges), "pred_edges_between_matched": len(mapped)},
        "missing_gold": [g for g in gold_nodes if g not in match.values()],
        "per_node": rows,
    }


def main():
    ap = argparse.ArgumentParser(description="和標準答案比較，計算節點/邊/出處指標")
    ap.add_argument("gold")
    ap.add_argument("pred")
    ap.add_argument("--match", help="人工配對檔 {系統節點 id: 標準節點 id}")
    ap.add_argument("--template", help="輸出一份配對範本讓人工填寫")
    ap.add_argument("--llm-match", action="store_true", help="讓模型（Groq 或 Claude）協助配對")
    ap.add_argument("--mock", action="store_true", help="不連網的假配對（只用來測試程式）")
    ap.add_argument("--out", help="把完整報告存成 JSON")
    args = ap.parse_args()

    gold, pred = load(args.gold), load(args.pred)
    if args.template:
        tpl = {p["id"]: "" for p in pred["nodes"]}
        Path(args.template).write_text(json.dumps({
            "_說明": "把每個系統節點對應的標準節點 id 填進去；對不上就留空。",
            "_標準節點": {g["id"]: g["label"] for g in gold["nodes"]},
            "_系統節點": {p["id"]: p["label"] for p in pred["nodes"]},
            "match": tpl,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已輸出配對範本：{args.template}")
        return
    if args.match:
        m = load(args.match)
        match = {k: v for k, v in m.get("match", m).items() if v and not k.startswith("_")}
    elif args.llm_match or args.mock:
        match = llm_match(gold, pred, mock=args.mock)
    else:
        ap.error("請指定 --match、--llm-match 或 --template")

    rep = evaluate(gold, pred, match)
    for k in ("node_recall", "node_precision", "edge_precision", "edge_recall", "citation_accuracy"):
        print(f"{k:18s} {rep[k]}")
    print("counts", rep["counts"])
    if args.out:
        Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
