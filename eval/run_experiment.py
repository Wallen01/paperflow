"""消融對照實驗：

- 對照組（baseline）：整個方法章一次丟給模型，直接要完整的 Mermaid 流程圖。
- 實驗組（ours）：宏觀主幹 → 每個方法步驟局部切片下鑽 → 介面約束 → 語法與出處校驗（含重試）。

兩組使用同一個模型與設定，各跑 N 次（預設 3 次）取平均。不使用快取。
記錄：圖表語法錯誤率、每張圖平均節點數、延遲、token 用量，
若有提供標準答案（--gold），再算節點/邊/出處四項內容指標。

用法：
    python eval/run_experiment.py papers/sample_two_stage_classifier.md --gold eval/gold_sample.json
    python eval/run_experiment.py papers/sample_two_stage_classifier.md --gold eval/gold_sample.json --mock
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.evaluate import evaluate, llm_match  # noqa: E402
from paperflow.llm import LLMError, make_llm  # noqa: E402
from paperflow.mermaid import _ends, check_syntax, compile_flow  # noqa: E402
from paperflow.pipeline import Engine  # noqa: E402

CITE_SEC = re.compile(r"§\s*((?:\d+)(?:\.\d+)*)")
CITE_EQ = re.compile(r"(?:式|Eq\.?|公式)\s*\(?\s*([0-9]+[a-z]?)", re.I)
EDGE_SPLIT = re.compile(r"\s*(?:<?-{2,}>|-{3,}|={2,}>|-\.+->|--\s*[^->]+?\s*-->)\s*(?:\|[^|]*\|)?\s*")


# ---------------- 把兩組結果轉成同樣的格式 ----------------

def flatten_ours(macro: dict, subs: dict[str, dict]) -> dict:
    """把「宏觀 + 已展開子流程」攤平成一張方法層級的細節圖（只留 method 段）。"""
    nodes, edges = [], []
    method = [n for n in macro["flow"]["nodes"] if n.get("stage") == "method"]
    ids = {n["id"] for n in method}
    for n in method:
        sub = subs.get(n["id"])
        if sub:
            for c in sub["flow"]["nodes"]:
                nodes.append({**c, "id": f"{n['id']}__{c['id']}"})
            edges += [[f"{n['id']}__{e['from']}", f"{n['id']}__{e['to']}"] for e in sub["flow"]["edges"]]
        else:
            nodes.append(n)
    for e in macro["flow"]["edges"]:
        a, b = e["from"], e["to"]
        if a not in ids or b not in ids:
            continue
        if a in subs:
            a = f"{a}__{_ends(subs[a]['flow'])[1][-1]}"
        if b in subs:
            b = f"{b}__{_ends(subs[b]['flow'])[0][0]}"
        edges.append([a, b])
    return {"nodes": nodes, "edges": edges}


def parse_mermaid(code: str) -> dict:
    """從對照組的 Mermaid 程式碼抓出節點、箭頭與出處（容錯，抓不到的就略過）。"""
    labels: dict[str, str] = {}
    edges = []
    for line in code.split("\n")[1:]:
        line = line.strip().rstrip(";")
        if not line or line.startswith(("%%", "classDef", "class ", "style", "click", "subgraph", "end", "direction")):
            continue
        parts = [p for p in EDGE_SPLIT.split(line) if p.strip()]
        ids = []
        for part in parts:
            m = re.match(r"([A-Za-z0-9_]+)\s*(.*)$", part.strip())
            if not m:
                continue
            nid, rest = m.group(1), m.group(2).strip()
            if rest:
                labels[nid] = rest.strip("[](){}>/\\ ").strip('"')
            labels.setdefault(nid, nid)
            ids.append(nid)
        edges += [[a, b] for a, b in zip(ids, ids[1:])]
    nodes = []
    for nid, lab in labels.items():
        sec = CITE_SEC.search(lab)
        nodes.append({
            "id": nid, "label": lab,
            "section": sec.group(1) if sec else "",
            "equations": CITE_EQ.findall(lab),
        })
    return {"nodes": nodes, "edges": edges}


# ---------------- 執行一次 ----------------

def run_ours(engine: Engine, paper_id: str) -> dict:
    t0 = time.time()
    macro = engine.macro(paper_id)
    usage = dict(macro["usage"])
    charts = [("macro", macro)]
    subs = {}
    for n in macro["flow"]["nodes"]:
        if n.get("expandable"):
            sub = engine.expand(paper_id, n["id"], macro=macro)
            subs[n["id"]] = sub
            charts.append((n["id"], sub))
            for k in ("calls", "input_tokens", "output_tokens", "seconds"):
                usage[k] += sub["usage"][k]
    syntax_bad = sum(1 for _, c in charts if check_syntax(compile_flow(c["flow"])))
    return {
        "pred": flatten_ours(macro, subs),
        "charts": len(charts),
        "syntax_error_charts": syntax_bad,
        "unverified_charts": sum(1 for _, c in charts if c["status"] != "verified"),
        "avg_nodes_per_chart": statistics.mean(len(c["flow"]["nodes"]) for _, c in charts),
        "retries": sum(len(c["checks"]) - 1 for _, c in charts),
        # 只算模型實際回應的時間，不含因額度限制而等待的時間
        "seconds": round(usage["seconds"], 2),
        "wall_seconds": round(time.time() - t0, 2),
        "usage": usage,
    }


def run_baseline(engine: Engine, paper_id: str) -> dict:
    res = engine.baseline(paper_id)
    pred = parse_mermaid(res["mermaid"]) if res["mermaid"] else {"nodes": [], "edges": []}
    return {
        "pred": pred,
        "mermaid": res["mermaid"],
        "charts": 1,
        "syntax_error_charts": 1 if res["syntax_errors"] else 0,
        "syntax_errors": res["syntax_errors"],
        "avg_nodes_per_chart": len(pred["nodes"]),
        "seconds": res["usage"]["seconds"],
        "usage": res["usage"],
    }


def summarize(runs: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if r.get(k) is not None]
        out[k] = round(statistics.mean(vals), 4) if vals else None
    return out


def main():
    ap = argparse.ArgumentParser(description="對照組 vs 實驗組 的消融實驗")
    ap.add_argument("paper")
    ap.add_argument("--gold", help="標準答案 JSON（可省略）")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--mock", action="store_true", help="用假模型測試流程")
    ap.add_argument("--provider", choices=["groq", "claude"], help="使用哪家模型（預設看 .env）")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    text = Path(args.paper).read_text(encoding="utf-8")
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8")) if args.gold else None
    llm = make_llm(mock=args.mock or None, provider=args.provider)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) / f"{Path(args.paper).stem}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = {"baseline": [], "ours": []}
    for i in range(1, args.runs + 1):
        for group, fn in (("baseline", run_baseline), ("ours", run_ours)):
            engine = Engine(llm, use_cache=False, log_dir=out_dir / "logs")
            pid = engine.load_paper(text).paper_id
            print(f"[第 {i} 次] {group} 執行中…", flush=True)
            try:
                r = fn(engine, pid)
            except LLMError as e:
                print(f"  這次失敗，略過：{e}", flush=True)
                continue
            r["syntax_error_rate"] = r["syntax_error_charts"] / r["charts"]
            r["total_tokens"] = r["usage"]["input_tokens"] + r["usage"]["output_tokens"]
            if gold:
                match = llm_match(gold, r["pred"], mock=args.mock, llm=llm)
                r["match"] = match  # 模型給的配對 {系統節點: 標準節點}，方便人工抽查
                r["metrics"] = evaluate(gold, r["pred"], match)
                # 另存一份可直接給 evaluate.py --match 使用的配對檔
                (out_dir / f"{group}_run{i}_match.json").write_text(json.dumps({
                    "_說明": "模型自動配對的結果。可人工修改後用 evaluate.py --match 重新評估。",
                    "_標準節點": {g["id"]: g["label"] for g in gold["nodes"]},
                    "_系統節點": {p["id"]: p["label"] for p in r["pred"]["nodes"]},
                    "match": {p["id"]: match.get(p["id"], "") for p in r["pred"]["nodes"]},
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                if not match:
                    print("  ⚠ 這次配對結果是空的，請人工檢查配對檔", flush=True)
                r.update({k: r["metrics"][k] for k in
                          ("node_recall", "node_precision", "edge_precision", "edge_recall", "citation_accuracy")})
            (out_dir / f"{group}_run{i}.json").write_text(json.dumps(r["pred"], ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / f"{group}_run{i}_detail.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
            all_runs[group].append(r)

    keys = ["syntax_error_rate", "node_recall", "node_precision", "edge_precision", "edge_recall",
            "citation_accuracy", "avg_nodes_per_chart", "seconds", "total_tokens"]
    summary = {g: summarize(rs, keys) for g, rs in all_runs.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    names = {
        "syntax_error_rate": "圖表語法錯誤率（越低越好）",
        "node_recall": "節點召回率",
        "node_precision": "節點精確率",
        "edge_precision": "邊精確率",
        "edge_recall": "邊召回率",
        "citation_accuracy": "出處標記正確率",
        "avg_nodes_per_chart": "每張圖平均節點數（越少越好讀）",
        "seconds": "模型回應總時間（秒，不含額度等待）",
        "total_tokens": "總 token 數",
    }
    lines = ["| 指標 | 對照組（整章一次生成） | 實驗組（本系統） |", "|---|---|---|"]
    for k in keys:
        lines.append(f"| {names[k]} | {summary['baseline'][k]} | {summary['ours'][k]} |")
    table = "\n".join(lines)
    (out_dir / "summary.md").write_text(f"# 消融實驗結果（{args.runs} 次平均）\n\n{table}\n", encoding="utf-8")
    print("\n" + table)
    print(f"\n結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
