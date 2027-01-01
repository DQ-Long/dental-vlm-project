"""E8 曲线图：标签墨迹高度 → 纠正错卡的比例。"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
FIND = ROOT / "results/phase3/analysis/e8_findings.md"


def main() -> int:
    rows = []
    for line in FIND.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| (\d+) \| \*\*(\d+) px\*\* \| (\d+) \| \*\*([\d.]+)%\*\* \| ([\d.]+)%–([\d.]+)% \|", line)
        if m:
            rows.append(dict(pt=int(m.group(1)), ink=int(m.group(2)), n=int(m.group(3)),
                             rate=float(m.group(4)) / 100, lo=float(m.group(5)) / 100,
                             hi=float(m.group(6)) / 100))
    ctrl = re.match(r"\| (\d+)（标签=错卡值） \| (\d+) px \| (\d+) \| \*\*([\d.]+)%\*\*", 
                    [l for l in FIND.read_text(encoding="utf-8").splitlines() if "标签=错卡值" in l][0])
    ctrl_rate = float(ctrl.group(4)) / 100
    ctrl_ink = int(ctrl.group(2))

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    ink = [r["ink"] for r in rows]
    rate = [r["rate"] for r in rows]
    lo = [max(0.0, r["rate"] - r["lo"]) for r in rows]
    hi = [max(0.0, r["hi"] - r["rate"]) for r in rows]
    ax.errorbar(ink, rate, yerr=[lo, hi], marker="o", ms=6, lw=1.8, capsize=3,
                color="#1f6feb", label="正确标签（与卡矛盾）")
    ax.axhline(ctrl_rate, ls="--", lw=1.2, color="#b42318",
               label=f"语义对照：标签=错卡值（{ctrl_ink} px，{ctrl_rate:.0%}）")
    ax.axvline(9, ls=":", lw=1.0, color="#6b7280")
    ax.annotate("全片等效缩放后\n标签≈9 px", xy=(9, 0.055), xytext=(0.5, 0.33),
                fontsize=8, color="#6b7280",
                arrowprops=dict(arrowstyle="->", color="#6b7280", lw=0.8))
    ax.axvline(28, ls=":", lw=1.0, color="#6b7280")
    ax.annotate("E6 原字号\n≈34–40 px", xy=(34, 0.26), xytext=(39, 0.34), fontsize=8,
                color="#6b7280", arrowprops=dict(arrowstyle="->", color="#6b7280", lw=0.8))

    ax.set_xlabel("FDI 标签墨迹高度（像素）")
    ax.set_ylabel("纠正错卡的比例")
    ax.set_ylim(-0.02, 0.45)
    ax.set_xlim(0, 60)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(alpha=0.25, ls=":")
    ax.set_title("E8：图上的牙位号越大，模型越可能推翻错卡（n=37 单元/档）", fontsize=10)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    out = ROOT / "results/phase3/analysis/e8_curve.png"
    fig.tight_layout()
    fig.savefig(out)
    print(f"[e8fig] -> {out}")
    with (ROOT / "results/phase3/analysis/e8_curve.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pt", "ink", "n", "rate", "lo", "hi"])
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
