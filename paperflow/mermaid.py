"""把流程資料轉成 Mermaid 圖，並做「會不會破圖」的語法檢查。

- compile_graph()：把宏觀主幹 + 已展開的子流程組成一張 Mermaid 圖。
- check_syntax()：輕量版 Mermaid flowchart 語法檢查。
  只涵蓋常見寫法，目的是在送到前端之前，先攔下會讓畫面壞掉的符號問題。
  （對照組「模型直接寫 Mermaid」也用同一個檢查器，這樣比較才公平。）
"""

from __future__ import annotations

import re

STAGE_TITLES = {
    "motivation": "① 研究動機",
    "method": "② 核心方法",
    "result": "③ 實驗與結論",
}

CLASS_DEFS = [
    "classDef motivation fill:#eef4ff,stroke:#5b7bd5,color:#1d2b55",
    "classDef method fill:#fff6e6,stroke:#d4911c,color:#4a3000",
    "classDef result fill:#eaf7ee,stroke:#3c9a5f,color:#103a20",
    "classDef expandable stroke-width:2.5px",
    "classDef child fill:#ffffff,stroke:#d4911c,color:#4a3000",
    "classDef unverified fill:#e6e6e6,stroke:#8a8a8a,color:#555,stroke-dasharray:4 3",
]


def escape_label(text: str) -> str:
    """把會讓 Mermaid 壞掉的字元換成安全寫法。"""
    s = str(text)
    s = s.replace("&", "#amp;")  # 先處理 &
    s = s.replace('"', "#quot;").replace("<", "#lt;").replace(">", "#gt;")
    s = s.replace("\n", " ").replace("|", "／")
    return s


def cite_text(node: dict) -> str:
    bits = []
    if node.get("section"):
        bits.append(f"§{node['section']}")
    eqs = [e for e in node.get("equations", []) if e]
    if eqs:
        bits.append("式 " + ", ".join(f"({e})" for e in eqs))
    return " · ".join(bits)


def node_label(node: dict) -> str:
    label = escape_label(node.get("label", node["id"]))
    cite = cite_text(node)
    if cite:
        label += f"<br/><small>{escape_label(cite)}</small>"
    return label


def _ends(flow: dict) -> tuple[list[str], list[str]]:
    """找出子流程的「第一步」（沒有箭頭進來）與「最後一步」（沒有箭頭出去）。"""
    ids = [n["id"] for n in flow["nodes"]]
    has_in = {e["to"] for e in flow["edges"]}
    has_out = {e["from"] for e in flow["edges"]}
    starts = [i for i in ids if i not in has_in] or ids[:1]
    ends = [i for i in ids if i not in has_out] or ids[-1:]
    return starts, ends


def child_id(parent: str, cid: str) -> str:
    return f"{parent}__{cid}"


def compile_graph(macro: dict, subflows: dict[str, dict] | None = None, direction: str = "TD") -> str:
    """macro: 宏觀主幹；subflows: {父節點 id: 子流程}（只放「已展開」的）。"""
    subflows = subflows or {}
    lines = [f"flowchart {direction}"]
    lines += [f"  {c}" for c in CLASS_DEFS]

    by_stage: dict[str, list[dict]] = {"motivation": [], "method": [], "result": []}
    for n in macro["nodes"]:
        by_stage.setdefault(n.get("stage", "method"), []).append(n)

    class_lines = []
    for stage, nodes in by_stage.items():
        if not nodes:
            continue
        lines.append(f'  subgraph stage_{stage}["{STAGE_TITLES.get(stage, stage)}"]')
        lines.append("    direction TB")
        for n in nodes:
            sub = subflows.get(n["id"])
            if sub:
                # 已展開：父節點變成一個框，裡面放細節步驟
                status = "" if sub.get("status") == "verified" else "（⚠ 出處待確認）"
                title = escape_label(f"▼ {n.get('label', n['id'])}{status}")
                lines.append(f'    subgraph {n["id"]}["{title}"]')
                lines.append("      direction TB")
                for c in sub["nodes"]:
                    cid = child_id(n["id"], c["id"])
                    lines.append(f'      {cid}["{node_label(c)}"]')
                    class_lines.append(f"  class {cid} {'unverified' if c.get('unverified') else 'child'}")
                for e in sub["edges"]:
                    a, b = child_id(n["id"], e["from"]), child_id(n["id"], e["to"])
                    lab = f'|"{escape_label(e["label"])}"|' if e.get("label") else ""
                    lines.append(f"      {a} -->{lab} {b}")
                lines.append("    end")
            else:
                hint = "<br/><small>▶ 可展開細節</small>" if n.get("expandable") else ""
                lines.append(f'    {n["id"]}["{node_label(n)}{hint}"]')
                cls = "unverified" if n.get("unverified") else stage
                class_lines.append(f"  class {n['id']} {cls}")
                if n.get("expandable"):
                    class_lines.append(f"  class {n['id']} expandable")
        lines.append("  end")

    for e in macro["edges"]:
        a, b = e["from"], e["to"]
        if a in subflows:
            a = child_id(a, _ends(subflows[a])[1][-1])
        if b in subflows:
            b = child_id(b, _ends(subflows[b])[0][0])
        lab = f'|"{escape_label(e["label"])}"|' if e.get("label") else ""
        lines.append(f"  {a} -->{lab} {b}")

    lines += class_lines
    return "\n".join(lines)


def compile_flow(flow: dict, direction: str = "TD") -> str:
    """單獨把一張子流程畫成 Mermaid（用於檢查與實驗）。"""
    lines = [f"flowchart {direction}"]
    for n in flow["nodes"]:
        lines.append(f'  {n["id"]}["{node_label(n)}"]')
    for e in flow["edges"]:
        lab = f'|"{escape_label(e["label"])}"|' if e.get("label") else ""
        lines.append(f"  {e['from']} -->{lab} {e['to']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 輕量語法檢查
# ---------------------------------------------------------------------------

HEADER_RE = re.compile(r"^(flowchart|graph)\s+(TB|TD|BT|RL|LR)\s*;?$")
ID_RE = r"[A-Za-z0-9_\-一-鿿]+"
# 形狀：[[ ]]、[( )]、([ ])、(( ))、{{ }}、[ ]、( )、{ }、> ]
SHAPES = [("[[", "]]"), ("[(", ")]"), ("([", "])"), ("((", "))"), ("{{", "}}"),
          ("[/", "/]"), ("[\\", "\\]"), ("[", "]"), ("(", ")"), ("{", "}"), (">", "]")]
EDGE_RE = re.compile(r"\s*(<?(?:-{2,}|={2,}|-\.+-|~{3})[>ox]?|<?-->|-->)\s*(\|[^|]*\|)?\s*")
RESERVED = {"end", "subgraph", "graph", "flowchart", "class", "classDef", "style", "click", "linkStyle", "direction"}


def _parse_node(text: str, pos: int) -> tuple[int, str | None, str | None]:
    """從 pos 開始讀一個節點，回傳 (新位置, 節點 id, 錯誤訊息)。"""
    m = re.compile(ID_RE).match(text, pos)
    if not m:
        return pos, None, f"找不到節點名稱：『{text[pos:pos + 20]}』"
    nid = m.group(0)
    pos = m.end()
    if nid in RESERVED:
        return pos, nid, f"節點名稱 '{nid}' 是 Mermaid 保留字，會破圖"
    for open_, close in SHAPES:
        if text.startswith(open_, pos):
            start = pos + len(open_)
            if text.startswith('"', start):  # 有加引號：讀到下一個引號
                q = text.find('"', start + 1)
                if q < 0:
                    return pos, nid, f"節點 {nid} 的標籤少了結尾引號"
                if not text.startswith(close, q + 1):
                    return pos, nid, f"節點 {nid} 的標籤引號後面應該接 '{close}'"
                return q + 1 + len(close), nid, None
            end = text.find(close, start)
            if end < 0:
                return pos, nid, f"節點 {nid} 的括號沒有關上（缺少 '{close}'）"
            inner = text[start:end]
            bad = [ch for ch in '()[]{}"' if ch in inner]
            if bad:
                return pos, nid, (f"節點 {nid} 的標籤含有特殊符號 {''.join(sorted(set(bad)))}，"
                                  "沒有加引號會破圖")
            return end + len(close), nid, None
    return pos, nid, None


def check_syntax(code: str) -> list[str]:
    """回傳錯誤清單；空清單代表通過。"""
    errors: list[str] = []
    lines = [ln.strip() for ln in code.strip().split("\n")]
    lines = [ln for ln in lines if ln and not ln.startswith("%%")]
    if not lines:
        return ["圖是空的"]
    if not HEADER_RE.match(lines[0]):
        errors.append(f"第一行應該是 'flowchart TD' 之類的開頭，實際是：{lines[0][:40]}")
    depth = 0
    for i, line in enumerate(lines[1:], start=2):
        line = line.rstrip(";")
        word = line.split()[0]
        if word == "subgraph":
            depth += 1
            continue
        if line == "end":
            depth -= 1
            if depth < 0:
                errors.append(f"第 {i} 行：多了一個 end")
                depth = 0
            continue
        if word in ("classDef", "class", "style", "click", "linkStyle", "direction"):
            continue
        # 一般敘述：節點 (箭頭 節點)*，節點之間可用 & 連接
        pos, ok = 0, True
        while pos < len(line):
            while True:
                pos, nid, err = _parse_node(line, pos)
                if err:
                    errors.append(f"第 {i} 行：{err}")
                    ok = False
                    break
                if line.startswith(":::", pos):  # 節點:::class
                    m = re.compile(r":::[\w-]+").match(line, pos)
                    pos = m.end() if m else pos + 3
                amp = re.compile(r"\s*&\s*").match(line, pos)
                if amp and amp.end() > pos and pos < len(line):
                    pos = amp.end()
                    continue
                break
            if not ok or pos >= len(line):
                break
            m = EDGE_RE.match(line, pos)
            if not m or m.end() == pos:
                errors.append(f"第 {i} 行：看不懂這段 『{line[pos:pos + 25]}』")
                break
            pos = m.end()
            if pos >= len(line):
                errors.append(f"第 {i} 行：箭頭後面少了目標節點")
                break
    if depth != 0:
        errors.append("subgraph 和 end 的數量對不起來")
    return errors
