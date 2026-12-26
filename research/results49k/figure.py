"""Render the independent 4.9K evidence figure from the frozen CSV tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INK, GRID, GREEN, RED = "#172f3a", "#d4dfe0", "#08735c", "#b64325"


def rows(name):
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    available = {f.name for f in font_manager.fontManager.ttflist}
    names = ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"]
    selected = next((name for name in names if name in available), None)
    if not selected:
        raise RuntimeError("a CJK font is required to render the Chinese figure")
    plt.rcParams.update(
        {
            "font.family": selected,
            "font.size": 10,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.unicode_minus": False,
            "axes.linewidth": 0.8,
        }
    )
    fig = plt.figure(figsize=(11.0, 4.35))
    fig.text(
        0.03,
        0.92,
        "显式加入三次历史回包后的概率误差与通关变化",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.03,
        0.85,
        "独立验证  ·  19,200 个八帧布局  ·  11,654 个首动触发点  ·  相同的五模型平均与几何后续",
        fontsize=10,
        color="#415965",
    )
    left = fig.add_axes((0.158, 0.234, 0.31, 0.452))
    right = fig.add_axes((0.605, 0.234, 0.354, 0.452))
    for ax in (left, right):
        ax.set_ylim(-0.54, 2.54)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.axvline(0, color="#738c93", lw=1.2)
    fig.text(0.03, 0.741, "A    Brier 分数差，历史组减摘要组", size=12, weight="bold")
    fig.text(0.519, 0.741, "B    与几何策略相比的成败互换", size=12, weight="bold")
    intervals = rows("confirm_predictive.csv")[:3]
    left.set_yticks([2, 1, 0], ["全部触发", "有第二门旧观测", "无第二门旧观测"])
    left.set_xlim(-0.0007, 0.0156)
    left.set_xticks([0, 0.005, 0.010, 0.015], ["0", "0.005", "0.010", "0.015"])
    for y, row in zip([2, 1, 0], intervals, strict=True):
        x, lo, hi = [float(row[k]) for k in ("difference", "lo", "hi")]
        left.errorbar(
            x,
            y - 0.07,
            xerr=[[x - lo], [hi - x]],
            fmt="o",
            lw=1.8,
            capsize=4,
            color=RED if y == 2 else INK,
            markersize=6,
        )
        left.text(x, y + 0.14, f"{x:+.5f}", ha="center", fontsize=9)
    right.set_yticks([2, 1, 0], ["4.9J", "摘要组", "历史组"])
    right.set_xlim(-450, 350)
    right.set_xticks([-400, -200, 0, 200], ["400", "200", "0", "200"])
    for y, row in zip([2, 1, 0], rows("confirm_ranking.csv"), strict=True):
        loss, gain = int(row["lost"]), int(row["rescued"])
        right.barh(y, -loss, height=0.44, color=RED)
        right.barh(y, gain, height=0.44, color=GREEN)
        right.text(
            -loss - 14, y, str(loss), ha="right", va="center", color=RED, weight="bold"
        )
        right.text(gain + 14, y, str(gain), va="center", color=GREEN, weight="bold")
    left.set_xlabel("差值为正表示误差增加", labelpad=9)
    right.set_xlabel("误伤次数（左）             救回次数（右）", labelpad=9)
    fig.text(
        0.03,
        0.031,
        "注   横线为 10,000 次整布局配对重采样的 95% 区间。第二门旧观测指三个较早回包中至少一轴有第二门新估计。",
        fontsize=9,
        color="#415965",
    )
    fig.savefig(ROOT / "evidence.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
