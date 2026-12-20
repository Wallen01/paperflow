"""把多次實驗結果加權平均，畫成報告用的比較圖。

用法：uv run --with matplotlib eval/plot_results.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PAPERS = {
    "BERT": ["bert-20261219-010231", "bert-20261219-010524"],
    "DeepSeek-R1": ["deepseek_r1-20261219-011436", "deepseek_r1-20261220-135242"],
}
METRICS = {
    "node_recall": "節點召回率",
    "node_precision": "節點精確率",
    "edge_recall": "邊召回率",
    "edge_precision": "邊精確率",
    "citation_accuracy": "出處正確率",
}
GROUPS = {"baseline": ("對照組", "#eb6834"), "ours": ("我的系統", "#2a78d6")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BAR_HEIGHT = 0.36


def average(folders: list[str], group: str) -> dict[str, float]:
    """各資料夾的 summary 是平均值，所以依執行次數加權。"""
    totals, runs = dict.fromkeys(METRICS, 0.0), 0
    for folder in folders:
        path = ROOT / "results" / folder
        count = len(list(path.glob(f"{group}_run[0-9].json")))
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))[group]
        runs += count
        for metric in METRICS:
            totals[metric] += summary[metric] * count
    return {metric: total / runs for metric, total in totals.items()}


def draw_paper(ax, title: str, folders: list[str]) -> None:
    for offset, (group, (label, color)) in zip((-0.2, 0.2), GROUPS.items()):
        values = list(average(folders, group).values())
        positions = [i + offset for i in range(len(values))]
        ax.barh(positions, values, height=BAR_HEIGHT, color=color, label=label)
        for y, value in zip(positions, values):
            ax.text(value + 0.015, y, f"{value:.2f}", va="center", fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_yticks(range(len(METRICS)), METRICS.values(), color=INK)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.5, 1])
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def main() -> None:
    plt.rcParams["font.family"] = ["PingFang HK", "Heiti TC", "Arial Unicode MS"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (title, folders) in zip(axes, PAPERS.items()):
        draw_paper(ax, title, folders)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output = ROOT / "figures" / "results.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=200)
    print(output)


if __name__ == "__main__":
    main()
