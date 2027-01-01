"""make_figures.py —— 第四周报告/PPT 主图（只读 final/report/metrics.json）。

输出 final/report/figures/：
  fig1_h1_arms.png      H1 各扰动臂错误率 + 平移剂量-跨界曲线
  fig2_e8_curve.png     E8 墨迹尺寸-错误率
  fig3_h2_groups.png    H2 各臂复核后错误率 + 判别力 AUROC
  fig4_deploy_funnel.png 部署漏斗：牙位召回 → FDI → 病灶召回 → 上界估计
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
M = json.loads((ROOT / "final" / "report" / "metrics.json").read_text(encoding="utf-8"))
OUT = ROOT / "final" / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160


def fig1():
    rows = M["h1"]["dose_response"]
    arms = [r["arm"] for r in rows]
    errs = [float(r["err"]) * 100 for r in rows]
    crosses = [float(r["cross_rate"]) * 100 if r.get("cross_rate") not in (None, "") else float("nan")
               for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = []
    for a in arms:
        if a.startswith("mis_"):
            colors.append("#c0392b")
        elif a.startswith("sc"):
            colors.append("#8e44ad")
        elif a.startswith("tr"):
            colors.append("#2471a3")
        elif a == "g1_nocard":
            colors.append("#7f8c8d")
        else:
            colors.append("#95a5a6")
    ax = axes[0]
    ax.bar(range(len(arms)), errs, color=colors)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("复核后错误率 (%)")
    ax.set_title("H1 各扰动臂错误率（n=1276 行）", fontsize=10)
    for i, v in enumerate(errs):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_ylim(0, 112)

    ax = axes[1]
    dose = [(a, c) for a, c in zip(arms, crosses) if a.startswith("tr")]
    xs = [int(a[2:]) for a, _ in dose]
    ys = [c for _, c in dose]
    ax.plot(xs, ys, marker="o", color="#2471a3", lw=2)
    ax.axhline(M["h1"]["cross_overall"]["non"]["rate"] * 100, color="#27ae60", ls="--", lw=1,
               label=f"非跨界基线 {M['h1']['cross_overall']['non']['rate']*100:.2f}%")
    for x, y in zip(xs, ys):
        ax.text(x, y + 3, f"{y:.1f}%", ha="center", fontsize=8)
    ax.set_xlabel("平移偏移（% 病灶框宽）")
    ax.set_ylabel("跨界样本占比 (%)")
    ax.set_ylim(0, 70)
    ax.set_title("平移剂量 vs 跨界占比", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_h1_arms.png")
    plt.close(fig)


def fig2():
    rows = M["h1"]["e8_curve"]
    xs = [float(r["ink"]) for r in rows]
    ys = [float(r["rate"]) * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(xs, ys, marker="o", color="#c0392b", lw=2)
    for x, y, r in zip(xs, ys, rows):
        ax.text(x, y + 1.5, f"{y:.1f}% (n={r['n']})", ha="center", fontsize=7)
    ax.set_xlabel("合成卡字迹墨迹高度 (px)")
    ax.set_ylabel("错误率 (%)")
    ax.set_ylim(-2, 32)
    ax.grid(alpha=0.3)
    ax.set_title("E8：位置条件不变，仅改变字迹可读性", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_e8_curve.png")
    plt.close(fig)


def fig3():
    g = M["h2"]["groups"]
    names = list(g.keys())
    errs = [g[n]["reviewed_error"] * 100 for n in names]
    ci_lo, ci_hi = [], []
    for n in names:
        if g[n]["ci"]:
            ci_lo.append((g[n]["reviewed_error"] - g[n]["ci"][0]) * 100)
            ci_hi.append((g[n]["ci"][1] - g[n]["reviewed_error"]) * 100)
        else:
            ci_lo.append(0)
            ci_hi.append(0)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    cols = ["#7f8c8d" if "blind" not in n else "#c0392b" for n in names]
    ax.barh(range(len(names)), errs, color=cols, xerr=[ci_lo, ci_hi], capsize=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("复核后错误率 (%)")
    ax.set_title("H2 各臂复核后错误率（红=盲口径）", fontsize=10)
    for i, v in enumerate(errs):
        ax.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=7)
    ax.set_xlim(0, 32)

    ax = axes[1]
    keep = [r for r in M["h2"]["discrimination"] if r.get("model", "").endswith("_lr")]
    dn = [r["model"].replace("_learn_lr", "_learn").replace("_blind_lr", "_blind").replace("_leaky_lr", "_leaky").replace("_deploy_lr", "_deploy") for r in keep]
    dv = [float(r["auroc"]) for r in keep]
    ax.bar(range(len(dn)), dv, color="#2471a3")
    ax.set_xticks(range(len(dn)))
    ax.set_xticklabels(dn, rotation=25, ha="right", fontsize=8)
    ax.axhline(0.5, color="#95a5a6", ls=":", lw=1)
    ax.axhline(0.6, color="#e67e22", ls="--", lw=1, label="门槛 0.60")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("AUROC")
    ax.set_title("难度预测的判别力（LR）", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_h2_groups.png")
    plt.close(fig)


def fig4():
    d = M["deploy"]
    labels = ["牙位召回", "FDI 匹配", "病灶召回", "上界估计"]
    v05 = [d["detector_conf_0.5"]["tooth_recall"], d["detector_conf_0.5"]["fdi_match"],
           d["detector_conf_0.5"]["lesion_recall"], d["upper_bound_estimate"]]
    v25 = [d["detector_conf_0.25"]["tooth_recall"], d["detector_conf_0.25"]["fdi_match"],
           d["detector_conf_0.25"]["lesion_recall"],
           d["detector_conf_0.25"]["lesion_recall"] * d["detector_conf_0.25"]["fdi_match"]]
    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar([i - 0.18 for i in x], v05, width=0.36, label="conf≥0.5", color="#2471a3")
    ax.bar([i + 0.18 for i in x], v25, width=0.36, label="conf≥0.25", color="#e67e22")
    for i, (a, b) in enumerate(zip(v05, v25)):
        ax.text(i - 0.18, a + 0.02, f"{a*100:.0f}%", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.02, f"{b*100:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("比例")
    ax.legend(fontsize=8)
    ax.set_title("部署漏斗（微调 YOLOv8n，n=103 测试图；非端到端实测）", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_deploy_funnel.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("[make_figures] ->", OUT)
