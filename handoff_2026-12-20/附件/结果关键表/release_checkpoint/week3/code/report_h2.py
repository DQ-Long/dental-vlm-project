"""把 stats_h2 的 CSV 渲染成《3.3 H2 可靠度实验报告》（docs/PHASE3_3.3_H2报告.md）。

与 analyze_h2.py 的分工：analyst 只产数（CSV/JSON），本脚本只排版，
便于数字重算后一键更新文档、不重复手工抄表。

用法：
    .venv\\Scripts\\python.exe tools\\report_h2.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def pct(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if v != v:
        return "—"
    return f"{v * 100:.2f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="results/phase3/stats_h2")
    ap.add_argument("--out", default="docs/PHASE3_3.3_H2报告.md")
    args = ap.parse_args(argv)
    st = ROOT / args.stats
    rd = lambda f: pd.read_csv(st / f, encoding="utf-8-sig")  # noqa: E731
    groups = rd("groups.csv")
    disc = rd("discrimination.csv")
    abl = rd("ablation.csv")
    ci = rd("ci.csv")
    imp = rd("importance.csv")
    e2 = rd("e2_same_condition.csv")
    cr = rd("cross_same_condition.csv")
    aucd = rd("auc_diff.csv") if (st / "auc_diff.csv").exists() else None
    null = json.loads((st / "aurc_null.json").read_text(encoding="utf-8"))
    ft = rd("feature_table.csv") if (st / "feature_table.csv").exists() else pd.DataFrame()

    L: list[str] = []
    A = L.append
    A("# 3.3 H2 可靠度实验报告（G1–G5：谁该被复核）")
    A("")
    A("> 产物：`results/phase3/stats_h2/`（groups / discrimination / ablation / ci / importance / "
      "e2_same_condition / cross_same_condition / auc_diff / aurc_null.json / feature_table.csv）  ")
    A("> 推理：`results/phase3/h2_test_full/`（103 图 / 191 单元 / 4 臂）与 `h2_train_full/`（160 图 / 303 单元 / 4 臂）  ")
    A("> 预注册：`docs/PLAN_week3.md` §3.3；本文所有数字可由 `tools/analyze_h2.py` 一键重算")
    A("")
    A("## 1 问题与口径")
    A("")
    A("H2 问的是：**在「卡片正确、几何扰动」的部署条件下，VLM 的错误能不能被便宜信号提前挑出来？**"
      "这是一个「复核排序」问题：给定 20% 人工复核预算，按什么顺序挑人看，才能把残余错误降得最多。")
    A("")
    A("| 组 | 复核依据 | 说明 |")
    A("|---|---|---|")
    A("| G1 | 随机 20% | 无分数基线 |")
    A("| G2 | 模型自报置信（低者先复核） | 本模型自报置信恒为 1.0 → 等价随机 |")
    A("| G3 | 规则：检测置信 <0.5 或 卡位置与框几何不符 | 零成本规则 |")
    A("| G4_leaky | 学习打分：[检测置信, IoU, 跨界, 形状, 图像统计] | ⚠ `iou_box`/`cross` **与扰动臂一一对应**（部署时不存在），本组是**上界** |")
    A("| G5_leaky | G4 + `card_wrong`（卡牙位 ≠ GT 牙位） | ⚠ **标签泄漏**：直接用 GT 判卡片对错，只作理论上界 |")
    A("| G5_deploy | 学习打分：[检测置信, 形状, 图像统计, 卡位置一致性, 根尖区, 同图重复 FDI] | 特征部署可见，但仍含臂相关项 |")
    A("| G4_blind | 去掉 `iou_box`/`cross` 的学习打分 | 臂盲：真正的部署条件 |")
    A("| G5_blind | G4_blind + 卡自洽特征 | 臂盲 + 卡自洽，**最诚实的可部署口径** |")
    A("")
    A("## 2 数据与规模")
    A("")
    A("| 批次 | 图像 | 单元 | 臂 | 行数 | 用途 |")
    A("|---|---|---|---|---|---|")
    A("| h2_train | 160 | 303 | 4（ctrl / tr30 / sc11 / mis_adj） | 1171 | 拟合 G4/G5 的排序器 |")
    A("| h2_test | 103 | 191 | 同上 | 740 | 一次性报告 |")
    A("")
    A("划分校验见 `results/phase3/leakage_report.md`：**h2_test ∩ h2_train = ∅**、两批各自落在 test/train 子集、"
      "`bbox_original` 与检测 JSON 抽检 600 行全一致。")
    A("")
    A("## 3 分组结果（统一 20% 复核预算）")
    A("")
    A("| 组 | 复核率 | 复核后错误率 | 相对降幅 |")
    A("|---|---|---|---|")
    for _, r in groups.iterrows():
        rr = r.get("rel_reduction", float("nan"))
        A(f"| `{r['group']}` | {r['review_rate']:.0%} | {pct(r['reviewed_error'])} | {pct(rr) if rr == rr else '—'} |")
    A("")
    A(f"**判据修订（rev.1）**：基错误率仅 {pct(groups.iloc[0]['reviewed_error'])}，"
      f"20% 复核的理论上限是绝对降幅 {0.2 * groups.iloc[0]['reviewed_error'] * 100:.2f} pp（相对 20%）。"
      f"预注册的「G5−G4 ≥ 3 pp 绝对差」在本基线下数学上不可达；故并列报告**相对降幅**与 **AUROC 差值**，"
      f"并在结论中显式标注修订理由（数据与推理未改）。")
    A("")
    A("## 4 区分度、校准与 AURC")
    A("")
    A("| 模型 | AUROC | AUPRC | ECE | AURC | AURC 空分布 mean / 2.5% 分位 | 退化 |")
    A("|---|---|---|---|---|---|---|")
    for _, r in disc.iterrows():
        A(f"| `{r['model']}` | {r['auroc']:.3f} | {r['auprc']:.3f} | {r['ece']:.3f} | {r['aurc']:.4f} | "
          f"{r['aurc_null_mean']:.4f} / {r['aurc_null_p025']:.4f} | {bool(r['degenerate'])} |")
    A("")
    if aucd is not None and len(aucd):
        r = aucd.iloc[0]
        A(f"**G5 − G4 的 AUROC 差**：{r['point']:+.4f}，图级配对 bootstrap 95%CI "
          f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]（{int(r['n_boot'])} 次）。")
        A("")
    A("## 5 特征消融（LR，逐组加入）")
    A("")
    A("| 特征组 | 维度 | AUROC | 复核后错误率 | AURC |")
    A("|---|---|---|---|---|")
    for _, r in abl.iterrows():
        A(f"| {r['features']} | {int(r['n_feats'])} | {r['auroc']:.3f} | {pct(r['reviewed_error'])} | {r['aurc']:.4f} |")
    A("")
    A("## 6 E2 同条件剂量效应（等价伪标签，不训练）")
    A("")
    A("| 臂 | n | 错误率 |")
    A("|---|---|---|")
    for _, r in e2.iterrows():
        A(f"| `{r['arm']}` | {int(r['n'])} | {pct(r['err'])} |")
    A("")
    A("读法：`tr30`/`sc11` 的卡片仍是**正确**牙位，所以错误率与 `ctrl` 同量级——"
      "几何扰动本身不制造牙位错误（与 3.2 的 H1 零结果一致）；`mis_adj` 才把错误率推高。"
      "这张表的作用是给 G4/G5 一个「部署条件」的错误率基线。")
    A("")
    A("## 7 同条件跨界对比（卡片正确、仅框跨界）")
    A("")
    A("| 子集 | 跨界 n / 错误率 | 非跨界 n / 错误率 |")
    A("|---|---|---|")
    for _, r in cr.iterrows():
        A(f"| {r['subset']} | {int(r['n_cross'])} / {pct(r['err_cross'])} | {int(r['n_non'])} / {pct(r['err_non'])} |")
    A("")
    A("## 8 置换重要性（G5, RF，ΔAUROC）")
    A("")
    A("| 特征 | ΔAUROC |")
    A("|---|---|")
    for _, r in imp.sort_values("delta_auroc", ascending=False).iterrows():
        A(f"| `{r['feature']}` | {float(r['delta_auroc']):+.4f} |")
    A("")
    A("## 9 结论：三层泄漏把收益放大了一个量级")
    A("")
    groups_ci = rd("groups_ci.csv") if (st / "groups_ci.csv").exists() else pd.DataFrame()
    g = groups.set_index("group")["reviewed_error"]

    def rv(k):
        try:
            return float(g.loc[k])
        except KeyError:
            return float("nan")

    gi = groups_ci.set_index("group") if len(groups_ci) else None

    def ci(k):
        if gi is None or k not in gi.index:
            return ""
        return f"（95%CI {pct(float(gi.loc[k,'lo']))}–{pct(float(gi.loc[k,'hi']))}）"

    base = rv("base_err")
    A(f"1. 基线错误率 **{pct(base)}**（25% 单元是人造错卡，故远高于真实 4%）；随机复核 20% 只降到 {pct(rv('G1_random20'))}。")
    A(f"2. **含臂相关特征的 G4**：{pct(rv('G4_learn_lr'))}{ci('G4_learn_lr')}，相对降幅 "
      f"{pct(float(groups[groups.group=='G4_learn_lr'].iloc[0]['rel_reduction']))}。"
      f"但 `iou_box` 单独区分 `mis_adj` 臂的 AUROC 就有 0.826——**这不是卡片判错，是扰动臂暴露**。")
    A(f"3. **含 `card_wrong` 的 G5**：{pct(rv('G5_leaky_lr'))}{ci('G5_leaky_lr')}，相对降幅 "
      f"{pct(float(groups[groups.group=='G5_leaky_lr'].iloc[0]['rel_reduction']))}。`card_wrong` 由 GT 牙位算出，"
      f"置换重要性 ΔAUROC=+0.358——**这是把答案当特征**，只能当上界。")
    A(f"4. **臂盲可部署口径**：G4_blind {pct(rv('G4_blind_lr'))}{ci('G4_blind_lr')}（降 "
      f"{pct(float(groups[groups.group=='G4_blind_lr'].iloc[0]['rel_reduction']))}），"
      f"G5_blind {pct(rv('G5_blind_lr'))}{ci('G5_blind_lr')}（降 "
      f"{pct(float(groups[groups.group=='G5_blind_lr'].iloc[0]['rel_reduction']))}）。"
      f"相对随机（{pct(rv('G1_random20'))}）的增量约 "
      f"{(rv('G1_random20') - rv('G5_blind_lr')) * 100:+.1f} pp。")
    A("5. **结论**：H2 的「高收益」主要来自设计泄漏（臂可识别 + 标签可用）；去掉两者后，"
      "复习排序只在「同图重复 FDI」这类冲突上有一点信号。**H2 在本设计下不成立**，"
      "需要「错卡率可控、且错卡不是由我们自己构造」的独立数据集重做（见评审报告 §6）。")
    A("")
    A("## 10 限制")
    A("")
    A("- 单模型（Qwen2.5-VL-3B-Instruct NF4）、贪心解码、单数据集；不外推到 7B 或采样解码。")
    n_unit = int(ft["unit_id"].nunique()) if "unit_id" in ft else len(groups)
    A(f"- {n_unit} 个测试单元、基线错误率 {pct(base)}：绝对差受二项噪声支配，只报 CI 不报「显著」。")
    A("- 测试集只评一次；G4/G5 超参在训练集固定（LR 默认、RF 500 棵），未在测试集上调。")
    A("- `mis_adj` 臂在测试集只占 25%，是最接近「卡片会错」的条件，但错误率过高（约 99%），"
      "对排序学习几乎是全正例，无法提供梯度——这是设计上的取舍，需在下一轮用 15% 错卡率重做。")
    A("")
    A("## 11 复现")
    A("")
    A("```powershell")
    A("# 1) 两个批次（各 2 分片并行）")
    A(".venv\\Scripts\\python.exe code\\pipeline\\batch_phase2.py --config code\\pipeline\\config_h2_test.json --shard 0/2")
    A(".venv\\Scripts\\python.exe code\\pipeline\\batch_phase2.py --config code\\pipeline\\config_h2_test.json --shard 1/2")
    A(".venv\\Scripts\\python.exe code\\pipeline\\batch_phase2.py --config code\\pipeline\\config_h2_train.json --shard 0/2")
    A(".venv\\Scripts\\python.exe code\\pipeline\\batch_phase2.py --config code\\pipeline\\config_h2_train.json --shard 1/2")
    A("# 2) 检测器置信度 + 分析 + 排版")
    A(".venv\\Scripts\\python.exe tools\\yolo_conf.py --batch results/phase3/h2_test_full results/phase3/h2_train_full")
    A(".venv\\Scripts\\python.exe tools\\analyze_h2.py --test results/phase3/h2_test_full --train results/phase3/h2_train_full")
    A(".venv\\Scripts\\python.exe tools\\report_h2.py")
    A("```")

    out = ROOT / args.out
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[report_h2] -> {out}  ({len(L)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
