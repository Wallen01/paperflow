"""自動校驗：模型產出的流程，要通過下面這些檢查才算「已驗證」。

1. 語法檢查（會不會破圖）
   - 節點 id 合法、不重複；箭頭指向的節點都存在；轉成 Mermaid 後語法正確。
2. 出處存在性檢查（有沒有編造章節或公式編號）
   - 標註的章節真的在論文裡（子流程只能引用「被切片給它看」的那些章節）。
   - 標註的公式編號真的出現在該章節（定義或內文提到都算）。
3. 介面對接檢查（只有子流程）
   - 細節的第一步，輸入要等於大步驟的輸入；最後一步，產出要等於大步驟的產出。

注意：這裡只能抓「不存在的標籤」。標籤存在但語意不貼切，要靠 evaluate.py 的人工基準評估。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .mermaid import check_syntax, compile_flow
from .paper_index import PaperIndex, normalize_eq_label, normalize_section_id

ID_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
MAX_LABEL = 40
MAX_NODES = 12


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)  # 要退回給模型修正的
    warnings: list[str] = field(default_factory=list)  # 只提醒，不退回
    bad_nodes: set[str] = field(default_factory=set)  # 出處有問題的節點

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_json(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "bad_nodes": sorted(self.bad_nodes)}


def _norm_io(s: str) -> str:
    return re.sub(r"[\s，,。.、：:；;「」\"'（）()]+", "", str(s)).lower()


def check_structure(flow: dict, rep: Report, min_nodes: int = 2) -> None:
    nodes, edges = flow.get("nodes", []), flow.get("edges", [])
    if len(nodes) < min_nodes:
        rep.errors.append(f"步驟太少（只有 {len(nodes)} 個），至少需要 {min_nodes} 個")
    if len(nodes) > MAX_NODES:
        rep.errors.append(f"步驟太多（{len(nodes)} 個），請合併成 {MAX_NODES} 個以內，避免圖太亂")
    ids = [n.get("id", "") for n in nodes]
    seen = set()
    for nid in ids:
        if not ID_OK.match(nid or ""):
            rep.errors.append(f"節點 id '{nid}' 不合法：只能用英文字母開頭，後面接英數字或底線")
        if nid in seen:
            rep.errors.append(f"節點 id '{nid}' 重複了")
        seen.add(nid)
        if nid.lower() == "end":
            rep.errors.append("節點 id 不能叫 'end'（Mermaid 保留字）")
    for n in nodes:
        if len(n.get("label", "")) > MAX_LABEL:
            rep.errors.append(f"節點 {n.get('id')} 的名稱太長（超過 {MAX_LABEL} 字），請寫短一點，細節放 detail")
    for e in edges:
        for end in ("from", "to"):
            if e.get(end) not in seen:
                rep.errors.append(f"箭頭 {e.get('from')} → {e.get('to')} 指向不存在的節點 '{e.get(end)}'")
        if e.get("from") == e.get("to"):
            rep.errors.append(f"節點 {e.get('from')} 的箭頭指回自己")
    # 每個節點都要和別人連起來（只有一個節點時除外）
    if len(nodes) > 1:
        linked = {e.get("from") for e in edges} | {e.get("to") for e in edges}
        for nid in ids:
            if nid not in linked:
                rep.errors.append(f"節點 {nid} 沒有任何箭頭，和其他步驟斷開了")
    # 轉成 Mermaid 再檢查一次
    if not rep.errors:
        for err in check_syntax(compile_flow(flow)):
            rep.errors.append(f"Mermaid 語法：{err}")


def check_citations(flow: dict, index: PaperIndex, rep: Report, allowed_sections: list[str] | None) -> None:
    allowed = set(allowed_sections) if allowed_sections else set(index.sections)
    for n in flow.get("nodes", []):
        nid = n.get("id")
        sec_raw = (n.get("section") or "").strip()
        if not sec_raw:
            if n.get("stage", "method") == "method":
                rep.errors.append(f"節點 {nid} 沒有標註章節")
                rep.bad_nodes.add(nid)
            continue
        sec = normalize_section_id(sec_raw)
        if sec not in index.sections:
            rep.errors.append(f"節點 {nid} 標註的章節 '{sec_raw}' 在論文裡找不到")
            rep.bad_nodes.add(nid)
            continue
        if sec not in allowed:
            rep.errors.append(
                f"節點 {nid} 標註了章節 {sec}，但這次只提供了章節 {', '.join(sorted(allowed))}，請改用這些章節"
            )
            rep.bad_nodes.add(nid)
            continue
        scope = index.subtree(sec)
        known = index.defined_equations(scope) | index.referenced_equations(scope)
        for eq in n.get("equations", []):
            lab = normalize_eq_label(eq)
            if not lab:
                continue
            if lab not in known:
                where = sorted(known) or ["（這一節沒有公式）"]
                rep.errors.append(
                    f"節點 {nid} 標註了公式 ({lab})，但章節 {sec} 裡沒有這個編號；可用的編號：{', '.join(where)}"
                )
                rep.bad_nodes.add(nid)
        ev = (n.get("evidence") or "").strip()
        if ev and _norm_io(ev) not in _norm_io(index.section_text(sec)):
            rep.warnings.append(f"節點 {nid} 的原文片段在章節 {sec} 找不到完全相同的句子（只提醒，不退回）")


def check_interface(flow: dict, parent: dict, rep: Report) -> None:
    nodes = {n["id"]: n for n in flow.get("nodes", []) if "id" in n}
    edges = flow.get("edges", [])
    has_in = {e.get("to") for e in edges}
    has_out = {e.get("from") for e in edges}
    starts = [i for i in nodes if i not in has_in]
    ends = [i for i in nodes if i not in has_out]
    if len(starts) != 1:
        rep.errors.append(f"細節流程應該只有 1 個起點（沒有箭頭進來的步驟），現在有 {len(starts)} 個：{starts}")
    if len(ends) != 1:
        rep.errors.append(f"細節流程應該只有 1 個終點（沒有箭頭出去的步驟），現在有 {len(ends)} 個：{ends}")
    if len(starts) == 1 and _norm_io(nodes[starts[0]].get("input", "")) != _norm_io(parent.get("input", "")):
        rep.errors.append(
            f"第一步 {starts[0]} 的輸入是「{nodes[starts[0]].get('input')}」，"
            f"必須和大步驟的輸入「{parent.get('input')}」一字不差"
        )
    if len(ends) == 1 and _norm_io(nodes[ends[0]].get("output", "")) != _norm_io(parent.get("output", "")):
        rep.errors.append(
            f"最後一步 {ends[0]} 的產出是「{nodes[ends[0]].get('output')}」，"
            f"必須和大步驟的產出「{parent.get('output')}」一字不差"
        )


def validate_macro(flow: dict, index: PaperIndex) -> Report:
    rep = Report()
    check_structure(flow, rep, min_nodes=3)
    stages = {n.get("stage") for n in flow.get("nodes", [])}
    for s in ("motivation", "method", "result"):
        if s not in stages:
            rep.errors.append(f"缺少 {s} 階段的節點（動機、方法、結論三段都要有）")
    check_citations(flow, index, rep, allowed_sections=None)
    return rep


def validate_subflow(flow: dict, index: PaperIndex, parent: dict, allowed_sections: list[str]) -> Report:
    rep = Report()
    check_structure(flow, rep, min_nodes=2)
    check_citations(flow, index, rep, allowed_sections)
    if not any("箭頭" in e and "不存在" in e for e in rep.errors):
        check_interface(flow, parent, rep)
    return rep
