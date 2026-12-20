"""補充分析：沒有編號的小節，標到前一個有編號的章節也算對，重算出處正確率。

標準答案對沒有編號的小節用的是系統內部代號，對照組通常只會寫 3.1 這種編號，
原本的算法會把它算錯，所以另外用這個寬鬆規則比較一次。

用法：.venv/bin/python -m eval.citation_lenient
"""

import json
from pathlib import Path

from eval.evaluate import citation_ok
from paperflow.paper_index import build_index

ROOT = Path(__file__).resolve().parent.parent
PAPERS = {
    "bert": ["bert-20261219-010231", "bert-20261219-010524"],
    "deepseek_r1": ["deepseek_r1-20261219-011436", "deepseek_r1-20261220-135242"],
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def numbered_sections(paper: str) -> dict[str, str]:
    """每個小節代號 → 它自己或前一個有編號的章節。"""
    index = build_index((ROOT / "papers" / f"{paper}.md").read_text(encoding="utf-8"))
    mapping, latest = {}, ""
    for section_id in index.sections:
        if section_id[0].isdigit():
            latest = section_id
        mapping[section_id] = latest or section_id
    return mapping


def lenient_accuracy(run_file: Path, gold: dict[str, dict], numbered: dict[str, str]) -> float:
    def coarse(node: dict) -> dict:
        section = node.get("section") or ""
        return {**node, "section": numbered.get(section, section)}

    nodes = {node["id"]: node for node in load(run_file)["nodes"]}
    match = load(run_file.with_name(f"{run_file.stem}_match.json"))["match"]
    results = [citation_ok(coarse(nodes[p]), coarse(gold[g])) for p, g in match.items() if g]
    return sum(results) / len(results)


def main() -> None:
    for paper, folders in PAPERS.items():
        gold = {node["id"]: node for node in load(ROOT / "eval" / f"gold_{paper}.json")["nodes"]}
        numbered = numbered_sections(paper)
        for group in ("baseline", "ours"):
            files = [f for d in folders for f in sorted((ROOT / "results" / d).glob(f"{group}_run[0-9].json"))]
            scores = [lenient_accuracy(f, gold, numbered) for f in files]
            print(paper, group, [round(s, 2) for s in scores], "平均", round(sum(scores) / len(scores), 2))


if __name__ == "__main__":
    main()
