"""和語言模型溝通的地方。

- ClaudeLLM：真的呼叫 Claude API（需要 ANTHROPIC_API_KEY）。
- MockLLM：不連網的假模型，用簡單規則從索引產生流程。
  用途：沒有 API 金鑰時也能跑通整套介面、測試校驗與重試邏輯。

兩者都提供同樣的方法：
- start_json(system, prompt, schema)  → Conversation（第一次生成）
- conv.retry(feedback)                 → 依錯誤訊息修正後重新生成
- text(system, prompt)                 → 純文字回答（對照組用）
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

DEFAULT_MODEL = os.environ.get("PAPERFLOW_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("PAPERFLOW_EFFORT", "medium")


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.seconds += other.seconds

    def to_json(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 2)}


# ---------------------------------------------------------------------------
# 真的 Claude
# ---------------------------------------------------------------------------

@dataclass
class ClaudeConversation:
    llm: "ClaudeLLM"
    system: str
    schema: dict
    messages: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    result: dict | None = None

    def _send(self) -> dict:
        data, content, u = self.llm._call(self.system, self.messages, self.schema)
        # 把模型原本的回覆（含思考區塊）原封不動接回對話，之後修正時模型才看得到自己寫過什麼
        self.messages.append({"role": "assistant", "content": content})
        self.usage.add(u)
        self.result = data
        return data

    def retry(self, feedback: str) -> dict:
        self.messages.append({"role": "user", "content": feedback})
        return self._send()


class ClaudeLLM:
    name = "claude"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def _create(self, system: str, messages: list, output_format: dict | None):
        output_config = {"effort": self.effort}
        if output_format:
            output_config["format"] = output_format
        a = self.anthropic
        try:
            return self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=messages,
                thinking={"type": "adaptive"},
                output_config=output_config,
                # 若模型的安全機制拒答，伺服器會自動改用備援模型重跑
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.AuthenticationError as e:
            raise LLMError("API 金鑰無效或沒有設定：請設定 ANTHROPIC_API_KEY") from e
        except a.RateLimitError as e:
            raise LLMError("呼叫太頻繁被限流了，請稍後再試") from e
        except a.BadRequestError as e:
            raise LLMError(f"請求格式有誤：{e.message}") from e
        except a.APIStatusError as e:
            raise LLMError(f"API 錯誤（{e.status_code}）：{e.message}") from e
        except a.APIConnectionError as e:
            raise LLMError("連不上 Claude API，請檢查網路") from e

    def _check_stop(self, resp) -> None:
        if resp.stop_reason == "refusal":
            raise LLMError("模型拒絕回答這個請求")
        if resp.stop_reason == "max_tokens":
            raise LLMError("輸出太長被截斷了")

    def _usage(self, resp, seconds: float) -> Usage:
        return Usage(1, resp.usage.input_tokens, resp.usage.output_tokens, seconds)

    def _call(self, system: str, messages: list, schema: dict):
        t0 = time.time()
        resp = self._create(system, messages, {"type": "json_schema", "schema": schema})
        self._check_stop(resp)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError("模型回傳的不是合法 JSON") from e
        return data, resp.content, self._usage(resp, time.time() - t0)

    def start_json(self, system: str, prompt: str, schema: dict) -> ClaudeConversation:
        conv = ClaudeConversation(self, system, schema, [{"role": "user", "content": prompt}])
        conv._send()
        return conv

    def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        t0 = time.time()
        resp = self._create(system, [{"role": "user", "content": prompt}], None)
        self._check_stop(resp)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, self._usage(resp, time.time() - t0)


# ---------------------------------------------------------------------------
# 假模型（離線測試用）
# ---------------------------------------------------------------------------

@dataclass
class MockConversation:
    llm: "MockLLM"
    kind: str
    payload: dict
    attempt: int = 0
    usage: Usage = field(default_factory=lambda: Usage(calls=1))
    result: dict | None = None

    def retry(self, feedback: str) -> dict:
        self.attempt += 1
        self.usage.calls += 1
        self.result = self.llm._build(self.kind, self.payload, self.attempt)
        return self.result


class MockLLM:
    """用規則假裝成模型。

    MOCK_INJECT_ERRORS=1 時，第一次會故意編造一個不存在的公式編號，
    用來示範「校驗失敗 → 回饋錯誤 → 修正」的流程。
    MOCK_INJECT_ERRORS=always 時每次都編造，用來示範「重試 3 次仍失敗 → 灰色待確認」。
    """

    name = "mock"
    model = "mock"

    def __init__(self, index=None):
        self.index = index
        self.inject = os.environ.get("MOCK_INJECT_ERRORS", "0")

    def bind(self, index) -> "MockLLM":
        self.index = index
        return self

    def start_json(self, system: str, prompt: str, schema: dict) -> MockConversation:
        kind = "macro" if "stage" in json.dumps(schema) else "subflow"
        payload = {"prompt": prompt}
        if kind == "subflow":
            payload["parent_input"] = re.search(r"大步驟的輸入：(.*)", prompt).group(1).strip()
            payload["parent_output"] = re.search(r"大步驟的產出：(.*)", prompt).group(1).strip()
            payload["sections"] = re.search(r"section 只能用這些章節編號：(.*)", prompt).group(1).split(", ")
        conv = MockConversation(self, kind, payload)
        conv.result = self._build(kind, payload, 0)
        return conv

    def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        idx = self.index
        method = idx.method_section()
        lines = ["flowchart TD"]
        prev = None
        for i, sid in enumerate(idx.subtree(method.id)[1:], start=1):
            sec = idx.sections[sid]
            eqs = [b.eq_label for b in sec.blocks if b.eq_label]
            cite = f"§{sid}" + (f", 式 {eqs[0]}" if eqs else "")
            # 故意不加引號，模擬模型常犯的括號破圖錯誤
            lines.append(f"  N{i}[{sec.title}（{cite}）]" if i % 2 else f"  N{i}[{sec.title} ({cite})]")
            if prev:
                lines.append(f"  {prev} --> N{i}")
            prev = f"N{i}"
        return "```mermaid\n" + "\n".join(lines) + "\n```", Usage(1, len(prompt) // 3, 200, 0.01)

    # ---- 規則產生 ----
    def _should_inject(self, attempt: int) -> bool:
        return self.inject == "always" or (self.inject == "1" and attempt == 0)

    def _build(self, kind: str, payload: dict, attempt: int) -> dict:
        return self._macro(attempt) if kind == "macro" else self._subflow(payload, attempt)

    def _first_sentence(self, text: str, n: int = 60) -> str:
        s = re.split(r"(?<=[.。!?])\s", text.strip())[0]
        return s[:n]

    def _macro(self, attempt: int) -> dict:
        idx = self.index
        nodes, edges = [], []
        tops = [idx.sections[s] for s in idx.order if idx.sections[s].parent is None]
        mot = next((s for s in tops if re.search(r"intro|abstract|摘要|導論", s.title, re.I)), tops[0])
        nodes.append(self._node("A1", "研究動機：" + mot.title, mot, "motivation"))
        method = idx.method_section()
        prev_out = "論文要處理的原始資料"
        for i, cid in enumerate(idx.subtree(method.id)[1:], start=1):
            sec = idx.sections[cid]
            if sec.parent != method.id:
                continue
            n = self._node(f"M{i}", sec.title, sec, "method")
            n["input"], n["output"] = prev_out, f"{sec.title} 的結果"
            prev_out = n["output"]
            nodes.append(n)
        concl = next((s for s in reversed(tops) if re.search(r"conclu|結論|experiment|實驗", s.title, re.I)), tops[-1])
        nodes.append(self._node("R1", "結論：" + concl.title, concl, "result"))
        for a, b in zip(nodes, nodes[1:]):
            edges.append({"from": a["id"], "to": b["id"], "label": ""})
        if self._should_inject(attempt):
            nodes[1]["equations"] = ["99"]  # 故意編造
        return {"nodes": nodes, "edges": edges}

    def _node(self, nid: str, label: str, sec, stage: str | None = None) -> dict:
        text = next((b.text for b in sec.blocks if b.kind == "text"), sec.title)
        eqs = [b.eq_label for b in sec.blocks if b.eq_label][:2]
        n = {
            "id": nid, "label": label[:38], "detail": self._first_sentence(text, 120),
            "input": "", "output": "", "section": sec.id if sec.number else sec.id,
            "equations": eqs, "evidence": " ".join(text.split()[:8]),
        }
        if stage:
            n["stage"] = stage
        return n

    def _subflow(self, payload: dict, attempt: int) -> dict:
        idx = self.index
        sections = [s for s in payload["sections"] if s in idx.sections]
        main = idx.sections[sections[0]]
        own = [sid for sid in sections if sid in idx.subtree(main.id)]
        blocks = [(sid, b) for sid in own for b in idx.sections[sid].blocks if b.kind == "text"][:6]
        if len(blocks) < 2:
            blocks = blocks * 2
        nodes = []
        for i, (sid, b) in enumerate(blocks, start=1):
            sec = idx.sections[sid]
            eqs = [x.eq_label for x in sec.blocks if x.eq_label and f"({x.eq_label})" in b.text][:2]
            nodes.append({
                "id": f"s{i}", "label": f"步驟 {i}：{self._first_sentence(b.text, 24)}",
                "detail": self._first_sentence(b.text, 120),
                "input": f"步驟 {i - 1} 的結果", "output": f"步驟 {i} 的結果",
                "section": sid, "equations": eqs, "evidence": " ".join(b.text.split()[:8]),
            })
        nodes[0]["input"] = payload["parent_input"]
        nodes[-1]["output"] = payload["parent_output"]
        edges = [{"from": a["id"], "to": b["id"], "label": ""} for a, b in zip(nodes, nodes[1:])]
        if self._should_inject(attempt):
            nodes[0]["equations"] = ["42"]
        return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------------------
# Groq（OpenAI 相容的聊天介面）
# ---------------------------------------------------------------------------

GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"


def _schema_hint(schema: dict) -> str:
    return ("\n\n請只輸出一個 JSON 物件，格式必須符合下面的 JSON Schema（所有欄位都要有）：\n"
            + json.dumps(schema, ensure_ascii=False))


def _parse_seconds(s: str) -> float:
    """把 '27.352s'、'1m5s'、'12' 轉成秒數。"""
    s = str(s).strip()
    try:
        return float(s)
    except ValueError:
        pass
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", s):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total or 10.0


@dataclass
class GroqConversation:
    llm: "GroqLLM"
    messages: list
    schema: dict
    usage: Usage = field(default_factory=Usage)
    result: dict | None = None

    def _send(self) -> dict:
        text, u = self.llm._chat(self.messages, schema=self.schema)
        self.messages.append({"role": "assistant", "content": text})
        self.usage.add(u)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError("模型回傳的不是合法 JSON") from e
        if "nodes" in self.schema.get("properties", {}):
            data = _fill_flow_fields(data)  # 退回一般 JSON 模式時的保險
        self.result = data
        return data

    def retry(self, feedback: str) -> dict:
        self.messages.append({"role": "user", "content": feedback})
        return self._send()


def _fill_flow_fields(data: dict) -> dict:
    """一般 JSON 模式不保證欄位齊全，先補上缺的欄位，剩下交給校驗器檢查。"""
    data.setdefault("nodes", [])
    data.setdefault("edges", [])
    for n in data["nodes"]:
        for k in ("id", "label", "detail", "input", "output", "section", "evidence"):
            n[k] = "" if n.get(k) is None else str(n.get(k))
        n["equations"] = [str(x) for x in (n.get("equations") or [])]
    data["edges"] = [
        {"from": str(e.get("from", "")), "to": str(e.get("to", "")), "label": str(e.get("label") or "")}
        for e in data["edges"] if isinstance(e, dict)
    ]
    return data


class GroqLLM:
    """用 Groq 的 API。金鑰放在 .env 的 GROQ_API_KEY。

    預設使用「嚴格 JSON Schema 模式」：模型產生文字時就被強制照格式寫，
    不會出現括號沒關、欄位名稱寫錯或缺欄位。
    如果所選的模型不支援嚴格模式，會自動退回一般 JSON 模式（把格式寫進指示裡，錯了靠校驗器抓）。
    """

    name = "groq"

    def __init__(self, model: str | None = None):
        import groq

        if not os.environ.get("GROQ_API_KEY"):
            raise LLMError("找不到 GROQ_API_KEY：請在專案資料夾的 .env 檔裡填入金鑰")
        self.groq = groq
        self.client = groq.Groq(max_retries=1)
        self.model = model or os.environ.get("PAPERFLOW_MODEL") or GROQ_DEFAULT_MODEL
        self.strict = os.environ.get("PAPERFLOW_STRICT_JSON", "1") != "0"
        self.waited = 0.0

    def _create_waiting(self, kwargs: dict, max_waits: int = 6):
        """免費方案每分鐘只有幾千個 token；超過時照 Groq 建議的秒數等一下再送。"""
        self.waited = 0.0
        for attempt in range(max_waits + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except self.groq.RateLimitError as e:
                if attempt == max_waits:
                    raise
                if "per day" in str(e):  # 每日上限：等幾分鐘也沒用，直接告訴使用者
                    m = re.search(r"try again in ([\dhms.]+)", str(e))
                    raise LLMError(
                        "Groq 今天的免費 token 額度（每日 20 萬）已經用完"
                        + (f"，大約 {m.group(1)} 後才會釋出一點額度" if m else "")
                        + "。可以明天再跑，或在 .env 換成其他模型（各模型額度分開計算）。"
                    ) from e
                h = e.response.headers
                wait = _parse_seconds(h.get("retry-after") or h.get("x-ratelimit-reset-tokens") or "10")
                wait = min(max(wait, 2.0), 65.0) + 1
                print(f"[Groq] 超過每分鐘額度，等 {wait:.0f} 秒後重送…", flush=True)
                time.sleep(wait)
                self.waited += wait

    def _response_format(self, schema: dict | None) -> dict | None:
        if schema is None:
            return None
        if self.strict:
            return {"type": "json_schema", "json_schema": {"name": "output", "strict": True, "schema": schema}}
        return {"type": "json_object"}

    def _chat(self, messages: list, schema: dict | None = None) -> tuple[str, Usage]:
        g = self.groq
        kwargs = {"model": self.model, "messages": messages, "max_completion_tokens": 8000}
        fmt = self._response_format(schema)
        if fmt:
            kwargs["response_format"] = fmt
        if "gpt-oss" in self.model:
            kwargs["reasoning_effort"] = os.environ.get("PAPERFLOW_EFFORT", "medium")
        t0 = time.time()
        try:
            for bad_json_try in range(3):  # 模型偶爾寫出壞掉的 JSON，Groq 會直接擋下；重寫最多 3 次
                try:
                    resp = self._create_waiting(kwargs)
                    break
                except g.BadRequestError as e:
                    msg = str(e)
                    if self.strict and fmt and "json_schema" in msg and "json_validate_failed" not in msg:
                        # 這個模型不支援嚴格模式：改用一般 JSON 模式，並把格式說明補進指示
                        print("[Groq] 這個模型不支援嚴格 JSON 模式，改用一般 JSON 模式", flush=True)
                        self.strict = False
                        kwargs["response_format"] = {"type": "json_object"}
                        kwargs["messages"] = [dict(m) for m in messages]
                        kwargs["messages"][0]["content"] += _schema_hint(schema)
                        continue
                    if "json_validate_failed" not in msg or bad_json_try == 2:
                        raise
                    print("[Groq] 模型寫出的 JSON 格式壞掉，重新產生…", flush=True)
        except g.AuthenticationError as e:
            raise LLMError("Groq 金鑰無效：請檢查 .env 裡的 GROQ_API_KEY") from e
        except g.RateLimitError as e:
            raise LLMError("Groq 一直超過使用額度（可能是每日上限），請稍後再試") from e
        except g.BadRequestError as e:
            raise LLMError(f"Groq 請求有誤（可能是模型名稱不對或 JSON 產生失敗）：{e.message}") from e
        except g.APIStatusError as e:
            raise LLMError(f"Groq API 錯誤（{e.status_code}）：{e.message}") from e
        except g.APIConnectionError as e:
            raise LLMError("連不上 Groq API，請檢查網路") from e
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("輸出太長被截斷了")
        u = resp.usage
        elapsed = time.time() - t0 - self.waited  # 扣掉等待額度的時間
        usage = Usage(1, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0, elapsed)
        return choice.message.content or "", usage

    def start_json(self, system: str, prompt: str, schema: dict) -> GroqConversation:
        # 嚴格模式下格式由 API 保證，指示裡不必再貼整份 Schema（也省 token）
        sys_msg = system if self.strict else system + _schema_hint(schema)
        conv = GroqConversation(self, [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}], schema)
        conv._send()
        return conv

    def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        return self._chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}])


# ---------------------------------------------------------------------------
# 選擇模型
# ---------------------------------------------------------------------------

def load_dotenv(path=None) -> None:
    """讀取專案資料夾的 .env 檔（KEY=VALUE 一行一個），已經設定的環境變數不會被覆蓋。"""
    from pathlib import Path

    p = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_llm(mock: bool | None = None, index=None, provider: str | None = None):
    """依設定選擇模型。

    provider：'groq'、'claude' 或 'mock'。沒指定時看 .env 的 PAPERFLOW_PROVIDER；
    再沒有的話，有 GROQ_API_KEY 就用 Groq，否則用 Claude。
    """
    load_dotenv()
    if mock is None:
        mock = os.environ.get("PAPERFLOW_MOCK", "0") == "1"
    if mock:
        return MockLLM(index)
    provider = (provider or os.environ.get("PAPERFLOW_PROVIDER") or "").lower()
    if not provider:
        provider = "groq" if os.environ.get("GROQ_API_KEY") else "claude"
    if provider == "groq":
        return GroqLLM()
    if provider == "mock":
        return MockLLM(index)
    return ClaudeLLM()
