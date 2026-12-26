"""Generate the two-panel 4.9L paper figure from the released confirmation tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
INK = "#122e3b"
GREEN = "#027564"
RUST = "#ba4e26"
SLATE = "#7a93a5"
BLUE = "#2f6894"
MUTED = "#425e6e"
LINE = "#d7e1e3"


def table(name):
    with (ROOT / ("confirm_" + name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    name = next(
        (
            f
            for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei")
            if f in fonts
        ),
        None,
    )
    if not name:
        raise RuntimeError("Install a Simplified Chinese font for rendering")
    plt.rcParams.update(
        {
            "font.family": name,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.unicode_minus": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "AeroNav49L",
        }
    )


def main():
    setup()
    raw, cal = [
        r
        for r in table("calibration")
        if r["view"] == "history" and r["subset"] == "executed"
    ]
    delta = next(
        r
        for r in table("calibrated_ci")
        if r["view"] == "history" and r["subset"] == "executed"
    )
    total = table("summary")[0]
    matched = {
        (r["mask"], r["ref"]): r for r in table("matched_ci") if r["method"] == "joint"
    }
    fig = plt.figure(figsize=(11.8, 5.85))
    left = fig.add_axes((0.087, 0.251, 0.343, 0.425))
    right = fig.add_axes((0.609, 0.251, 0.35, 0.425))
    fig.text(
        0.029, 0.925, "首选动作的概率校准与等额干预效果", fontsize=17, weight="bold"
    )
    fig.text(
        0.029,
        0.858,
        f"独立验证    {int(total['layouts']):,} 个八帧布局    /    {int(total['triggers']):,} 个触发点    /    10,000 次整布局配对重采样",
        color=MUTED,
        fontsize=10.5,
    )
    fig.add_artist(
        Line2D(
            [0.029, 0.967],
            [0.817, 0.817],
            transform=fig.transFigure,
            color=LINE,
            lw=0.9,
        )
    )
    fig.text(0.029, 0.752, "A    固定原历史组已执行的首选", weight="bold", fontsize=12)
    fig.text(0.508, 0.752, "B    联合排序的净救回差", weight="bold", fontsize=12)
    fig.text(
        0.029,
        0.698,
        f"同一批 {int(raw['changed']):,} 次干预，保持动作不变",
        color=MUTED,
    )
    fig.text(
        0.508,
        0.698,
        f"干预触发点的 20%，每组 {int(matched['own', 'history']['k']):,} 次",
        color=MUTED,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", lw=0.7, color=LINE)
        ax.set_axisbelow(True)
    groups = [
        (raw["predicted_rescue"], cal["predicted_rescue"], raw["rescued"]),
        (raw["predicted_loss"], cal["predicted_loss"], raw["lost"]),
    ]
    colors = [SLATE, BLUE, INK]
    bound = max(float(v) for row in groups for v in row)
    for y, values in zip([1, 0], groups, strict=True):
        for j, x in enumerate(values):
            center = y + (1 - j) * 0.22
            left.barh(center, float(x), height=0.17, color=colors[j], zorder=3)
            left.text(
                float(x) + 0.02 * bound,
                center,
                f"{float(x):.0f}",
                va="center",
                fontsize=9.3,
            )
    left.set_yticks([1, 0], ["救回", "误伤"])
    left.set_ylim(-0.47, 1.47)
    left.set_xlim(0, bound * 1.19)
    left.set_xlabel("次数", labelpad=8)
    left.legend(
        handles=[
            Patch(color=c, label=label)
            for c, label in zip(colors, ["原预测", "校准后", "实测"], strict=True)
        ],
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.255),
        fontsize=9.4,
    )
    keys = [("own", "history"), ("history", "history"), ("own", "geometry")]
    triples = [
        [
            100 * float(matched[key]["net_rate" + suffix])
            for suffix in ("", "_lo", "_hi")
        ]
        for key in keys
    ]
    lo = min(0, min(v[1] for v in triples))
    hi = max(0, max(v[2] for v in triples))
    padding = (hi - lo) * 0.13 + 0.05
    right.set_xlim(lo - padding, hi + padding)
    right.axvline(0, color="#6d8891", lw=1.2)
    right.axhline(0.50, color=LINE, ls="--", lw=0.9)
    right.set_ylim(-0.51, 2.54)
    right.set_yticks(
        [2, 1, 0],
        ["各自选状态\n对原历史", "固定同状态\n对原历史", "各自选状态\n对几何"],
    )
    for y, (x, a, b) in zip([2, 1, 0], triples, strict=True):
        color = GREEN if a > 0 else RUST if b < 0 else INK
        right.errorbar(
            x,
            y - 0.10,
            xerr=[[x - a], [b - x]],
            color=color,
            fmt="o",
            ms=6,
            lw=2,
            capsize=4,
        )
        right.text(
            x,
            y + 0.09,
            f"{x:+.2f}",
            ha="center",
            va="bottom",
            weight="bold",
            color=color,
        )
    right.set_xlabel("每百次干预的净救回差", labelpad=8)
    fig.text(
        0.79,
        0.119,
        "横线为 95% 配对区间，正值有利于联合排序",
        ha="center",
        color=MUTED,
        fontsize=9.3,
    )
    fig.text(
        0.029,
        0.049,
        f"注    净救回为救回减误伤。校准后减原预测的三分类 Brier 差为 {float(delta['brier_diff']):+.5f}，95% 区间 "
        f"[{float(delta['brier_diff_lo']):+.5f}, {float(delta['brier_diff_hi']):+.5f}]。等额干预为离线反事实比较。",
        fontsize=9.4,
        color=MUTED,
    )
    fig.savefig(ROOT / "evidence.png", dpi=300, facecolor="white")
    svg = ROOT / "evidence.svg"
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    # Matplotlib appends spaces to multiline path data. Keep plots Git-clean.
    lines = svg.read_text(encoding="utf8").splitlines()
    svg.write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
