"""整條處理流程（對應發想報告的架構圖）：

  論文 → 結構索引 → 宏觀主幹 → (使用者點擊) → 局部切片 → 子流程生成
       → 語法檢查 + 公式標籤檢查 → 通過：寫入快取
                                  → 不通過：把錯誤回饋給模型修正，最多重試 3 次
                                  → 還是不通過：標成「未驗證」（灰色），並記錄到 logs/
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from . import prompts
from .llm import LLMError, MockLLM, Usage
from .mermaid import check_syntax, compile_graph
from .paper_index import PaperIndex, build_index, local_context, macro_context, normalize_section_id
from .validator import Report, validate_macro, validate_subflow

MAX_RETRIES = 3
ROOT = Path(__file__).resolve().parent.parent


class Engine:
    def __init__(self, llm, cache_dir: Path = ROOT / "cache", log_dir: Path = ROOT / "logs", use_cache: bool = True):
        self.llm = llm
        self.cache_dir = Path(cache_dir)
        self.log_dir = Path(log_dir)
        self.use_cache = use_cache
        self.papers: dict[str, PaperIndex] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()

    # ---------- 小工具 ----------
    def _llm_for(self, index: PaperIndex):
        if isinstance(self.llm, MockLLM):
            return MockLLM(index)  # 假模型需要知道是哪篇論文
        return self.llm

    def _cache_path(self, paper_id: str, name: str) -> Path:
        model = re.sub(r"[^\w.-]", "_", f"{self.llm.name}-{getattr(self.llm, 'model', '')}")
        return self.cache_dir / paper_id / model / f"{name}.json"

    def _read_cache(self, paper_id: str, name: str) -> dict | None:
        p = self._cache_path(paper_id, name)
        if self.use_cache and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def _write_cache(self, paper_id: str, name: str, data: dict) -> None:
        if not self.use_cache:
            return
        p = self._cache_path(paper_id, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _log(self, record: dict) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        with open(self.log_dir / "validation.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _lock_for(self, key: str) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault(key, threading.Lock())

    # ---------- 核心：生成 → 檢查 → 修正 ----------
    def _generate_checked(self, llm, prompt: str, schema: dict, validate, tag: dict) -> tuple[dict, Report, list, Usage]:
        """回傳 (最後的結果, 最後的檢查報告, 每一輪的紀錄, 用量)。"""
        conv = llm.start_json(prompts.SYSTEM, prompt, schema)
        flow = conv.result
        history = []
        for attempt in range(MAX_RETRIES + 1):
            rep = validate(flow)
            history.append({"attempt": attempt, **rep.to_json()})
            self._log({**tag, "attempt": attempt, **rep.to_json()})
            if rep.ok or attempt == MAX_RETRIES:
                break
            flow = conv.retry(prompts.fix_prompt(rep.errors))
        return flow, rep, history, conv.usage

    # ---------- 對外功能 ----------
    def load_paper(self, text: str) -> PaperIndex:
        index = build_index(text)
        self.papers[index.paper_id] = index
        return index

    def macro(self, paper_id: str) -> dict:
        index = self.papers[paper_id]
        with self._lock_for(f"{paper_id}:macro"):
            cached = self._read_cache(paper_id, "macro")
            if cached:
                return {**cached, "from_cache": True}
            t0 = time.time()
            flow, rep, history, usage = self._generate_checked(
                self._llm_for(index),
                prompts.macro_prompt(macro_context(index)),
                prompts.MACRO_SCHEMA,
                lambda f: validate_macro(f, index),
                {"paper_id": paper_id, "target": "macro"},
            )
            for n in flow["nodes"]:
                n["unverified"] = n["id"] in rep.bad_nodes
                sec = index.section(n.get("section", "")) if n.get("section") else None
                n["expandable"] = n.get("stage") == "method" and sec is not None and not n["unverified"]
                if sec:
                    n["section"] = sec.id
            result = {
                "flow": flow,
                "status": "verified" if rep.ok else "unverified",
                "checks": history,
                "usage": usage.to_json(),
                "seconds": round(time.time() - t0, 2),
            }
            if rep.ok:  # 只有通過檢查的才寫入快取
                self._write_cache(paper_id, "macro", result)
            return {**result, "from_cache": False}

    def expand(self, paper_id: str, node_id: str, macro: dict | None = None) -> dict:
        index = self.papers[paper_id]
        macro = macro or self.macro(paper_id)
        parent = next((n for n in macro["flow"]["nodes"] if n["id"] == node_id), None)
        if parent is None:
            raise KeyError(f"找不到節點 {node_id}")
        if not parent.get("expandable"):
            raise ValueError("這個步驟沒有對應到方法章的小節，無法展開")
        name = f"sub_{node_id}"
        with self._lock_for(f"{paper_id}:{name}"):
            cached = self._read_cache(paper_id, name)
            if cached:
                return {**cached, "from_cache": True}
            t0 = time.time()
            context, allowed = local_context(index, parent["section"])
            flow, rep, history, usage = self._generate_checked(
                self._llm_for(index),
                prompts.subflow_prompt(parent, context, allowed),
                prompts.SUBFLOW_SCHEMA,
                lambda f: validate_subflow(f, index, parent, allowed),
                {"paper_id": paper_id, "target": name},
            )
            for n in flow["nodes"]:
                n["unverified"] = n["id"] in rep.bad_nodes or not rep.ok and not rep.bad_nodes
                if n.get("section"):
                    n["section"] = normalize_section_id(n["section"])
            result = {
                "parent": node_id,
                "flow": flow,
                "status": "verified" if rep.ok else "unverified",
                "checks": history,
                "context_sections": allowed,
                "usage": usage.to_json(),
                "seconds": round(time.time() - t0, 2),
            }
            # 沒通過也寫入快取（標記為未驗證），避免同一步驟每次點都重新花錢；
            # 想重新生成可以刪掉 cache/ 裡對應的檔案。
            self._write_cache(paper_id, name, result)
            return {**result, "from_cache": False}

    def graph(self, paper_id: str, expanded: list[str]) -> str:
        macro = self.macro(paper_id)
        subs = {}
        for nid in expanded:
            cached = self._read_cache(paper_id, f"sub_{nid}")
            if cached:
                subs[nid] = {**cached["flow"], "status": cached["status"]}
        return compile_graph(macro["flow"], subs)

    # ---------- 對照組：整章一次生成 Mermaid ----------
    def baseline(self, paper_id: str) -> dict:
        index = self.papers[paper_id]
        method = index.method_section()
        llm = self._llm_for(index)
        t0 = time.time()
        try:
            text, usage = llm.text(prompts.BASELINE_SYSTEM, prompts.baseline_prompt(index.section_text(method.id)))
        except LLMError as e:
            return {"mermaid": "", "syntax_errors": [str(e)], "usage": Usage().to_json(), "seconds": 0}
        m = re.search(r"```(?:mermaid)?\s*\n(.*?)```", text, re.S)
        code = (m.group(1) if m else text).strip()
        return {
            "mermaid": code,
            "syntax_errors": check_syntax(code),
            "usage": usage.to_json(),
            "seconds": round(time.time() - t0, 2),
        }
