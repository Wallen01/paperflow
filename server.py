"""網頁伺服器：提供雙欄介面與 API。

啟動：
    python server.py            # 使用 .env 裡設定的模型（Groq 或 Claude）
    python server.py --mock     # 不連網，用假模型示範整套流程
然後打開 http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from paperflow.llm import LLMError, make_llm
from paperflow.pipeline import Engine

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"
STATIC = ROOT / "static"
ENGINE: Engine | None = None


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt, *args):  # 安靜一點，只印 API
        if self.path.startswith("/api"):
            super().log_message(fmt, *args)

    def _json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/papers":
            names = sorted(p.name for p in PAPERS.glob("*.md"))
            return self._json({"papers": names, "mode": ENGINE.llm.name})
        if url.path == "/api/graph":
            q = parse_qs(url.query)
            expanded = [x for x in q.get("expanded", [""])[0].split(",") if x]
            return self._safe(lambda: {"mermaid": ENGINE.graph(q["paper_id"][0], expanded)})
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        body = self._body()
        if url.path == "/api/load":
            return self._safe(lambda: self._load(body))
        if url.path == "/api/expand":
            return self._safe(lambda: ENGINE.expand(body["paper_id"], body["node_id"]))
        self._json({"error": "找不到這個 API"}, 404)

    def _load(self, body: dict) -> dict:
        if body.get("text"):
            text = body["text"]
        else:
            path = (PAPERS / Path(body["name"]).name).resolve()
            if path.parent != PAPERS.resolve() or not path.exists():
                raise FileNotFoundError("找不到這篇論文")
            text = path.read_text(encoding="utf-8")
        index = ENGINE.load_paper(text)
        macro = ENGINE.macro(index.paper_id)
        return {"index": index.to_json(), "macro": macro, "mermaid": ENGINE.graph(index.paper_id, [])}

    def _safe(self, fn):
        try:
            self._json(fn())
        except LLMError as e:
            self._json({"error": str(e)}, 502)
        except (KeyError, ValueError, FileNotFoundError) as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": f"伺服器發生錯誤：{e}"}, 500)


def main():
    global ENGINE
    ap = argparse.ArgumentParser(description="論文流程解構系統")
    ap.add_argument("--mock", action="store_true", help="使用假模型（不需要 API 金鑰）")
    ap.add_argument("--provider", choices=["groq", "claude"], help="使用哪家模型（預設看 .env）")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    try:
        ENGINE = Engine(make_llm(mock=args.mock or None, provider=args.provider))
    except LLMError as e:
        raise SystemExit(f"無法啟動：{e}")
    print(f"模式：{ENGINE.llm.name}（模型：{getattr(ENGINE.llm, 'model', '-')}）")
    print(f"請打開 http://localhost:{args.port}")
    # 本機只開給自己；部署到 Render 時用環境變數 HOST=0.0.0.0 對外開放
    host = os.environ.get("HOST", "127.0.0.1")
    ThreadingHTTPServer((host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
