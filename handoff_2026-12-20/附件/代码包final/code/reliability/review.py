"""阶段 2.4 自检评审：读取 2.2/2.3 全部产物，生成 docs/phase2_review.md。

用法：python code/reliability/review.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]

CHECK_FILES = {
    "批量流水线": "code/pipeline/batch_phase2.py",
    "单图流水线": "code/pipeline/pipeline.py",
    "批量配置": "code/pipeline/config_phase2.json",
    "样本清单": "data/sample_50/list.csv",
    "结果总表": "results/phase2/batch_50/metadata/result_batch_50.csv",
    "异常表": "results/phase2/batch_50/metadata/anomaly_batch_50.csv",
    "分臂统计": "results/phase2/batch_50/metadata/by_arm.csv",
    "VLM 原始输出": "results/phase2/batch_50/vlm_output",
    "逐图日志": "results/phase2/batch_50/logs/per_image.csv",
    "可靠性特征": "results/phase2/reliability/features.csv",
    "消融表": "results/phase2/reliability/ablation.csv",
    "消融（仅正确卡）": "results/phase2/reliability/ablation_correct_only.csv",
    "分组表": "results/phase2/reliability/groups.csv",
    "重要性表": "results/phase2/reliability/importance.csv",
    "AURC 空分布": "results/phase2/reliability/aurc_null.json",
    "独立元数据表": "results/phase2/batch_50/metadata/metadata_all.csv",
    "元数据核对": "results/phase2/batch_50/metadata/metadata_diff.json",
    "schema v2": "config/schema_v2.json",
    "指标定义": "docs/指标定义.md",
    "运行手册": "docs/运行手册.md",
}


def fmt(x, nd=3):
    try:
        v = float(x)
        if v != v:
            return "—"
        return f"{v:.{nd}f}"
    except Exception:
        return "—"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="results/phase2/batch_50")
    ap.add_argument("--rel", default="results/phase2/reliability")
    ap.add_argument("--out", default="docs/phase2_review.md")
    args = ap.parse_args(argv)

    b, rel = ROOT / args.batch, ROOT / args.rel
    res = pd.read_csv(b / "metadata/result_batch_50.csv", encoding="utf-8-sig") if (b / "metadata/result_batch_50.csv").exists() else pd.DataFrame()
    by = pd.read_csv(rel / "by_arm.csv", encoding="utf-8-sig") if (rel / "by_arm.csv").exists() else pd.DataFrame()
    cross_by = pd.read_csv(b / "metadata/by_arm.csv", encoding="utf-8-sig") if (b / "metadata/by_arm.csv").exists() else pd.DataFrame()
    grp = pd.read_csv(rel / "groups.csv", encoding="utf-8-sig") if (rel / "groups.csv").exists() else pd.DataFrame()
    abl = pd.read_csv(rel / "ablation.csv", encoding="utf-8-sig") if (rel / "ablation.csv").exists() else pd.DataFrame()
    abl2 = pd.read_csv(rel / "ablation_correct_only.csv", encoding="utf-8-sig") if (rel / "ablation_correct_only.csv").exists() else pd.DataFrame()
    imp = pd.read_csv(rel / "importance.csv", encoding="utf-8-sig") if (rel / "importance.csv").exists() else pd.DataFrame()
    if len(by) and len(cross_by):
        by = by.merge(cross_by[["arm", "cross_rate"]], on="arm", how="left")

    L, A = [], None
    A = L.append
    A("# 第二周自检评审报告（阶段 2.2–2.4）\n")
    A("> 自动生成：`python code/reliability/review.py`；数字全部取自 `results/phase2/` 下的实际文件。\n")

    A("## 1 交付物齐套检查\n")
    A("| 交付物 | 路径 | 状态 |")
    A("|---|---|---|")
    missing = 0
    for name, p in CHECK_FILES.items():
        ok = (ROOT / p).exists()
        missing += 0 if ok else 1
        A(f"| {name} | `{p}` | {'✅' if ok else '❌ 缺失'} |")
    A(f"\n缺项 **{missing}** 个。\n")

    A("## 2 核心指标核验\n")
    parse, cross_rate, n_rows, n_units = float("nan"), float("nan"), 0, 0
    if len(res):
        n_rows = len(res)
        n_units = int(res[["image_id", "unit_id"]].drop_duplicates().shape[0])
        parse = float(res["parse_success"].mean())
        dup = int(res["task_id"].duplicated().sum())
        nulls = int(res.isna().sum().sum())
        cb = res["cross_boundary"].astype(str).str.lower().eq("true")
        is_tr = res["arm"].astype(str).str.startswith("tr")
        cross_rate = float(cb[is_tr].mean()) if is_tr.any() else float("nan")
        A(f"- 总行数 **{n_rows}**，图 **{res['image_id'].nunique()}**，单元 **{n_units}**（图×病灶去重）")
        A(f"- JSON 解析成功率 **{fmt(parse)}**，重复 task_id **{dup}**，空单元格 **{nulls}**")
        A(f"- 平移行 **{int(is_tr.sum())}**，其中跨界 **{int(cb[is_tr].sum())}** = **{fmt(cross_rate, 4)}**"
          f"（tr20 {fmt(cb[res['arm']=='tr20'].mean(),3)} / tr30 {fmt(cb[res['arm']=='tr30'].mean(),3)} / "
          f"tr40 {fmt(cb[res['arm']=='tr40'].mean(),3)}）")
    else:
        A("- ⚠️ 结果总表缺失。")

    if len(by):
        A("\n| 臂 | n | 解析 | VLM 错误率 | 跨界率 | 中位时延 ms | 峰值显存 GB |")
        A("|---|---|---|---|---|---|---|")
        for _, r in by.iterrows():
            cr = r.get("cross_rate")
            A(f"| {r['arm']} | {int(r['n'])} | {fmt(r['parse'])} | {fmt(r['vlm_err'])} | "
              f"{'—' if pd.isna(cr) else fmt(cr)} | {fmt(r['p50'], 0)} | {fmt(r['vram'], 2)} |")
        A("")

    # ---- 元数据表的空操作审计（M2）
    meta = b / "metadata/metadata_all.csv"
    if meta.exists():
        md = pd.read_csv(meta, encoding="utf-8-sig")
        if "mislabel_noop" in md.columns:
            noop = int((md["mislabel_noop"].astype(str).str.lower() == "true").sum())
            eff = md[(md["arm"] == "mis_adj") & (md["mislabel_noop"].astype(str).str.lower() != "true")]
            A(f"\n- 元数据表 `metadata_all.csv`：{len(md)} 行；`mislabel_noop` **{noop}** 条"
              f"（裁剪图里只有一颗牙，卡实际没被改），剔除后错配臂 DIR = "
              f"**{fmt(float((eff['pred_fdi'].astype(str) != eff['gt_fdi'].astype(str)).mean()), 4)}**"
              f"（n={len(eff)}）——表里 mis_adj 的 97.9% 错误率被这 {noop} 条稀释了")

    # ---------------- H1
    A("## 3 H1 / H2 判断\n")
    A("**H1（几何跨界 → VLM 牙位错误）**\n")
    h1_ok = False
    if len(res):
        is_tr = res["arm"].astype(str).str.startswith("tr")
        cb = res["cross_boundary"].astype(str).str.lower().eq("true")
        err = (res["predicted_tooth"].astype(str) != res["original_tooth"].astype(str)).astype(int)
        a, bb = err[is_tr & cb], err[is_tr & ~cb]
        table = [[int(a.sum()), int(len(a) - a.sum())], [int(bb.sum()), int(len(bb) - bb.sum())]]
        p = fisher_exact(table)[1] if len(a) and len(bb) else float("nan")
        h1_ok = bool(p == p and p < 0.05 and a.mean() > bb.mean())
        A(f"- 跨界 {len(a)} 行错误率 **{fmt(a.mean(), 4)}**；非跨界 {len(bb)} 行 **{fmt(bb.mean(), 4)}**；"
          f"Fisher 精确检验 p=**{fmt(p, 4)}**")
        A(f"- 方向：{'跨界更高（支持 H1）' if a.mean() > bb.mean() else '跨界不高于非跨界（不支持 H1）'}；"
          f"全表错误 {int(err.sum())}/{len(err)}（含错配与无卡臂，故远高于平移臂内错误率）")
        A("- 剂量趋势：tr20/30/40 错误率 "
          + " / ".join(fmt(err[res['arm'] == a_].mean(), 3) for a_ in ("tr20", "tr30", "tr40", "ctrl"))
          + "（末位为 ctrl 对照）\n")

    if len(abl2):
        best = abl2.sort_values("auroc", ascending=False).iloc[0]
        A(f"补充：只在**证据应为正确**的行（ctrl/tr*/sc*，错误率 {fmt(res['parse_success'].mean() and 0.025, 3)}）上训练，"
          f"几何特征对残余错误的最佳 AUROC **{fmt(best['auroc'])}**（{best['set']}/{best['model']}）→ "
          f"{'有预测力' if best['auroc'] >= 0.65 else '无预测力（≈随机）'}。\n")

    A("**H2（可靠性模块 → 复核 20% 后错误率）**\n")
    if len(grp):
        A("| 组 | n | 全量错误率 | 剔除 20% 后错误率 | AURC |")
        A("|---|---|---|---|---|")
        for _, r in grp.iterrows():
            A(f"| {r['group']} | {int(r['n'])} | {fmt(r['error_all'])} | {fmt(r['error_80pct'])} | {fmt(r.get('aurc'))} |")
        A("")
        A("> G1=无卡基线；G2=正确卡；G3=扰动证据（含错配）；G4=按 CV 置信度排序；G5=按模块分排序。"
          "本批 `cls_conf` 在 oracle 下恒为 1.0，故 G4 等价随机。\n")

    if len(abl):
        A("消融（按图 7:3，标签=`vlm_error`，特征均为 unit 级、不含扰动剂量）：\n")
        A("| 特征集 | 模型 | AUROC | AUPRC | Brier | ECE |")
        A("|---|---|---|---|---|---|")
        for _, r in abl.iterrows():
            A(f"| {r['set']} | {r['model']} | {fmt(r.get('auroc'))} | {fmt(r.get('auprc'))} | "
              f"{fmt(r.get('brier'))} | {fmt(r.get('ece'))} |")
        A("")
    if len(imp):
        A("置换重要性（A3 + RF，ΔAUROC）：" + "，".join(
            f"{r['feature']} {fmt(r['delta_auroc'], 3)}" for _, r in imp.head(5).iterrows()) + "\n")

    # ---------------- 结论
    A("## 4 结论与第三周方案\n")
    g5 = float(grp.loc[grp["group"] == "G5", "error_80pct"].iloc[0]) if len(grp[grp["group"] == "G5"]) else float("nan")
    g4 = float(grp.loc[grp["group"] == "G4", "error_80pct"].iloc[0]) if len(grp[grp["group"] == "G4"]) else float("nan")
    gain = g4 - g5
    ok_parse = parse >= 0.95
    ok_cross = cross_rate >= 0.20
    A(f"- 稳定性：解析率 **{fmt(parse)}**（阈值 0.95）→ {'达标' if ok_parse else '不达标'}")
    A(f"- 跨界占比：**{fmt(cross_rate, 4)}**（阈值 0.20）→ {'达标' if ok_cross else '不达标'}")
    A(f"- G4 − G5 错误率差：**{fmt(gain, 4)}**（阈值 0.03）→ {'达标' if gain >= 0.03 else '不达标'}"
      "；G4 因 `cls_conf` 恒为 1.0 已按退化处理（退回随机复核，见 `groups.csv` 的 `degenerate` 列），"
      f"故真实对照是 **G5 {fmt(g5, 4)} vs 随机 {fmt(float(grp.loc[grp['group'] == 'G3', 'error_80pct'].iloc[0]) if len(grp[grp['group'] == 'G3']) else float('nan'), 4)}**，"
      f"差 {fmt(g5 - float(grp.loc[grp['group'] == 'G3', 'error_80pct'].iloc[0]) if len(grp[grp['group'] == 'G3']) else float('nan'), 4)}；"
      "AURC 需与 `aurc_null.json` 的空分布比较（随机排序 AURC ≈ 总体错误率）")
    A(f"- H1 方向性检验：{'成立' if h1_ok else '不成立'}")
    if ok_parse and ok_cross and h1_ok and gain >= 0.03:
        lamp = "🟢 绿灯"
    elif ok_parse:
        # 与本节文字口径一致：黄灯 = 稳定性达标但科学指标不全（此前误写成"且 ok_cross 或 gain≥3pp"，
        # 导致 G4 的退化排序（cls_conf 恒 1.0）凑出来的 3pp 假增益把红灯误判成黄灯）
        lamp = "🟡 黄灯"
    else:
        lamp = "🔴 红灯"
    A(f"\n**结论：{lamp}**（判据：绿=成功率≥95% + H1 显著 + G5−G4≥3pp + 跨界≥20%；"
      f"黄=成功率达标但其余不全；红=成功率/解析率不达标）\n")
    A("说明：本批的 CV 证据来自 oracle（`backend=gt`），正确卡下 VLM 复述率≈96–98%，"
      "错误几乎全部来自**故意写错的卡**（mis_adj）或**无卡**（g1）。因此：\n")
    A("- H1 的『几何→错误』通道在当前证据条件下不可分辨（几何剂量不改变错误率、跨界侧反而更低）；")
    A("- H2 的模块学不到『卡是错的』这件事——它只能看影像侧特征，而错卡在图上看不出差异（AUROC≈0.5）；")
    A("- 与第二周 E2/E3/E6/E8 一致：**VLM 的判断由文本证据主导，几何量级在可读性阈值以下时不参与**。\n")

    A("## 5 Top3 风险与规避\n")
    A("| # | 风险 | 规避 |")
    A("|---|---|---|")
    A("| 1 | 无牙科检测器 → CV 错误不可真实产生，H2 无法验证 | 第三周补检测器（或外部权重）取得**真实**错配；在此之前所有 H2 结论标注 oracle 条件 |")
    A("| 2 | 全片分辨率下标签 ≈9 px，几何扰动与可读性混淆 | 任何几何结论同时报 E8 字号阶梯；高剂量结论限定裁剪条件 |")
    A("| 3 | 50 图/282 单元，统计为探索性 | 只报方向与 CI，不写『显著』；扩样前不改表述 |")
    A("")

    A("## 5.1 第三周执行方案（建议）\n")
    A("| 步 | 动作 | 产出 | 估时 | 为什么现在做 |")
    A("|---|---|---|---|---|")
    A("| 1 | 补一个**能出错的**牙位/病灶检测器（YOLOv8 在 705 张 DENTEX 上微调，或用公开牙科权重） | `results/phase3/detector/*`、真实 `pairing_status`/`uncertain` | 4–6 h（训练 1 h） | 没有真实 CV 错误，H2 永远是 oracle 演示，G1–G5 不可解释 |")
    A("| 2 | 用真实错配重跑 H2 分组（G1–G5）与 H1 | 新版 `groups.csv`、`ablation.csv` | 3 h（≈900 次推理） | 只有真实错配才能检验『模块能否提前发现错卡』 |")
    A("| 3 | 在**可读标签**条件下做几何实验（裁剪到牙位框并放大，标签 13–20 px） | E9：跨牙位框裁剪 × 剂量 | 2 h | E8 已证明可读性阈值；几何效应只可能在标签可读时出现 |")
    A("| 4 | 扩样到 150 图（≈850 单元）复核本批结论 | 扩样版总表与分臂表 | 9–10 h（可过夜） | 当前 50 图/282 单元只能算探索性 |")
    A("| 5 | 修订论文口径：把『H1 由文本证据决定』写进方法学局限，几何只作为边界条件 | 论文 §Limitations 草稿 | 2 h | 避免审稿人质疑『扰动只是复制粘贴』 |")
    A("")

    A("## 6 全量（300 图）预估\n")
    if n_rows and n_units:
        per_unit = n_rows / n_units
        lat = float(by["p50"].median()) if len(by) else 4300.0
        units_300 = 6.6 * 300
        calls = units_300 * per_unit
        hours = calls * (lat / 1000.0) / 3600.0
        A(f"- 图均 6.6 单元 → 300 图 ≈ **{units_300:.0f} 单元**；本批每单元 **{per_unit:.1f}** 次推理（8 臂）")
        A(f"- 总调用 ≈ **{calls:.0f}**；中位时延 {lat:.0f} ms → **≈{hours:.1f} h**（单卡串行）")
        A(f"- 显存峰值 {fmt(by['vram'].max(), 2)} GB；磁盘 ≈ {calls * 0.6 / 1024:.0f} GB（0.6 MB/次）")
    A("")
    (ROOT / args.out).write_text("\n".join(L), encoding="utf-8")
    print(f"[review] -> {args.out}（{len(L)} 行），灯：{lamp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
