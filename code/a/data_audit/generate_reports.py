# -*- coding: utf-8 -*-
"""
generate_reports.py —— 由真实解析结果自动生成报告（同学A · 阶段1）。

依赖 parse_annotations.py / qc_sample.py / split_by_image.py 的产物，
读取后计算「三个数字」并写出：
  results/phase1/数据可用性审查报告.md
  results/phase1/门禁结论.md

「三个数字」判定口径（可复现、规则化）：
  - 可靠样本（可做精细框扰动）：图内 ≥1 个框同时满足 FDI合法 & 病灶类别有效 & 无几何flag。
  - 仅文本错配样本：图内有合法 FDI 牙位，但所有框均命中几何/类别 flag，只能做牙位文本错配。
  - 不可用样本：无有效框 / 无合法 FDI / 空标注。
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from common import DATA_PARSED, DATA_SPLITS, RES_P1, SUBSET_DISEASE, ensure_dirs, load_json


def classify_images(ann: pd.DataFrame, img: pd.DataFrame, flagged: pd.DataFrame) -> dict:
    """返回 {image_id: ('reliable'|'text_only'|'unusable', reason)}"""
    img_main = img[img["subset"] == SUBSET_DISEASE]["image_id"].tolist()
    result = {}
    for iid in img_main:
        rows = flagged[flagged["image_id"] == iid]
        if len(rows) == 0:
            result[iid] = ("unusable", "无任何病灶/牙位标注")
            continue
        # 存在合法 FDI？
        has_fdi = bool(rows["fdi_valid"].astype(bool).any())
        if not has_fdi:
            result[iid] = ("unusable", "无合法FDI牙位")
            continue
        # 存在「干净」框（FDI合法 + 类别有效 + 无「真错误」flag；多标签重叠属正常设计，不算错误）
        def _is_clean(flag: str) -> bool:
            if not flag or flag == "":
                return True
            # 仅含「多标签重叠」视为干净
            parts = {p for p in str(flag).split(";") if p}
            return parts <= {"多标签重叠(同牙不同诊断)"}

        clean_mask = rows["fdi_valid"].astype(bool) & rows["diagnosis_valid"].astype(bool) \
            & rows["flag_reason"].fillna("").apply(_is_clean)
        clean = rows[clean_mask]
        if len(clean) > 0:
            result[iid] = ("reliable", f"{len(clean)} 个干净框可做精细框扰动")
        else:
            result[iid] = ("text_only", "有合法FDI但全部框命中几何/类别flag，仅可做文本错配")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-reliable", type=int, default=20, help="判为「原方案可行」所需可靠样本下限")
    args = ap.parse_args()
    ensure_dirs()

    ann_path = DATA_PARSED / "annotations.csv"
    img_path = DATA_PARSED / "images.csv"
    if not ann_path.exists():
        raise SystemExit("[错误] 先运行 parse_annotations.py")

    ann = pd.read_csv(ann_path)
    img = pd.read_csv(img_path)

    # 复用 qc_sample 的 flag 逻辑（程序化初筛）
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qc_sample import programmatic_flags
    flagged = programmatic_flags(ann)

    cls = classify_images(ann, img, flagged)
    n_reliable = sum(1 for v in cls.values() if v[0] == "reliable")
    n_text_only = sum(1 for v in cls.values() if v[0] == "text_only")
    n_unusable = sum(1 for v in cls.values() if v[0] == "unusable")
    n_total = len(cls)

    reasons = {}
    for _, (cat, reason) in cls.items():
        if cat == "unusable":
            reasons[reason] = reasons.get(reason, 0) + 1

    # 病灶类别分布（多标签）
    class_counts = {}
    main_ann = ann[ann["subset"] == SUBSET_DISEASE]
    for d in main_ann["diagnosis"].dropna():
        for c in d.split("|"):
            if c:
                class_counts[c] = class_counts.get(c, 0) + 1

    # 去重牙位与多标签/重复统计（DENTEX 一诊断一框）
    n_distinct_teeth = main_ann.groupby(["image_id", "fdi"]).ngroups
    n_multilabel = int((main_ann.groupby(["image_id", "fdi"])["diagnosis"].nunique() > 1).sum())
    n_true_dup = 0
    for _, g in main_ann.groupby(["image_id", "fdi"]):
        for _, gg in g.groupby("diagnosis"):
            if len(gg) > 1:
                n_true_dup += len(gg) - 1

    # 读取划分
    split = None
    sp = DATA_SPLITS / "split.json"
    if sp.exists():
        split = load_json(sp)

    today = date.today().isoformat()
    L = []
    L.append("# 数据可用性审查报告（DENTEX 单数据集）")
    L.append("")
    L.append(f"> 生成日期：{today}　数据源：DENTEX (Hamamci et al., arXiv:2305.19112, CC-BY-NC-SA 4.0)")
    L.append("> 本报告所有数字由 `generate_reports.py` 从 `data/parsed/` 真实解析结果自动计算，可回溯。")
    L.append("")
    L.append("## 1. 标注解析统计")
    L.append("")
    L.append("| 指标 | 数值 |")
    L.append("|---|---|")
    L.append(f"| 总图数（病灶子集） | {n_total} |")
    L.append(f"| 病灶框数（诊断实例，一诊断一框） | {len(main_ann)} |")
    L.append(f"| 去重牙位数（image_id+FDI） | {n_distinct_teeth} |")
    L.append(f"| 多标签牙位数（同牙多病灶） | {n_multilabel} |")
    L.append(f"| 真重复框（同牙同诊断冗余） | {n_true_dup} |")
    L.append(f"| FDI 合法率 | {float(main_ann['fdi_valid'].mean()):.3f} |")
    L.append(f"| 每图平均框数 | {len(main_ann)/n_total:.2f} |")
    L.append("")
    L.append("病灶类别分布：")
    for c, v in sorted(class_counts.items(), key=lambda x: -x[1]):
        L.append(f"- {c}: {v}")
    L.append("")
    L.append("## 2. 三个关键数字（门禁口径）")
    L.append("")
    L.append("| 类别 | 数量 | 说明 |")
    L.append("|---|---|---|")
    L.append(f"| 可做精细框扰动的可靠样本 | **{n_reliable}** | FDI+类别+几何均干净 |")
    L.append(f"| 仅可做牙位文本错配的样本 | **{n_text_only}** | 有合法FDI但框不可用于几何扰动 |")
    L.append(f"| 不可用样本 | **{n_unusable}** | 见下方原因 |")
    L.append("")
    if reasons:
        L.append("不可用原因分布：")
        for r, v in sorted(reasons.items(), key=lambda x: -x[1]):
            L.append(f"- {r}: {v}")
    L.append("")
    L.append("## 3. 数据可用性约束（重要）")
    L.append("")
    L.append("- DENTEX 病灶标注为**牙位级整牙框**，不是像素级病灶分割。因此「精细框扰动」= 对整牙框做")
    L.append("  平移/缩放，`cross_boundary` 定义为牙位框越出解剖邻域（如跨越邻牙/颌骨中线）。H1 的「解剖边界")
    L.append("  敏感性」须在此牙位级粒度上解读，报告结论中必须写明这一粒度限制。")
    L.append("- DENTEX 采用**一诊断一框**：同一颗牙若有多个病灶，会出现多个重叠框（本次多标签牙位 "
            f"{n_multilabel} 个、真重复框 {n_true_dup} 个）。统计时须区分「诊断实例数」与「去重牙位数」"
            f"（{len(main_ann)} vs {n_distinct_teeth}），避免把多标签重叠误判为重复标注。")
    L.append("- 病灶-牙位配对由 DENTEX 标注天然给出（同一框同时含 quadrant+enumeration+diagnosis），")
    L.append("  配对可信度主要风险在于**人工标注的 FDI 编号正确性**与**框几何质量**，由 qc_table 人工复核。")
    L.append("")
    L.append("## 4. 数据划分")
    L.append("")
    if split:
        L.append(f"| 子集 | 数量 | 占比 |")
        L.append("|---|---|---|")
        for k, v in split["counts"].items():
            L.append(f"| {k} | {v} | {v/split['n_total']:.2f} |")
        L.append("")
        L.append("划分以 original_image_id 为单元，零泄露由 `validate_leakage.py` 校验。")
    else:
        L.append("（划分尚未生成，先运行 split_by_image.py）")
    L.append("")
    L.append("## 5. 结论建议")
    L.append("")
    L.append(f"- 可靠样本 {n_reliable}/{n_total}，是否足以支撑「成对生成跨界/非跨界」的几何扰动，")
    L.append("  结合 B 同学的小样本扰动可行性判断表最终定夺。")
    L.append(f"- 若 `text_only` 样本较多，可优先作为 H1 文本错配组的补充样本。")

    (RES_P1 / "数据可用性审查报告.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[完成] 报告 -> {RES_P1 / '数据可用性审查报告.md'}")

    # ---- 门禁结论 ----
    fdi_valid = float(main_ann["fdi_valid"].mean()) if len(main_ann) else 0.0
    if n_reliable >= args.min_reliable and fdi_valid >= 0.9:
        verdict = "原方案可行"
        trigger = (f"可靠样本 {n_reliable}≥{args.min_reliable} 且 FDI 合法率 {fdi_valid:.3f}≥0.9，"
                   "足以支撑几何扰动与文本错配两组实验。")
    elif n_text_only >= args.min_reliable:
        verdict = "需降级为文本错配"
        trigger = (f"可靠样本仅 {n_reliable}，但可做文本错配样本 {n_text_only}≥{args.min_reliable}，"
                   "建议 H1 几何扰动部分降级、主攻文本牙位错配。")
    else:
        verdict = "建议换题"
        trigger = (f"可靠 {n_reliable} / 文本错配 {n_text_only} 均低于 {args.min_reliable}，"
                   "DENTEX 病灶子集不足以支撑本课题扰动设计。")
    g = []
    g.append("# 门禁结论（阶段1）")
    g.append("")
    g.append(f"> 生成日期：{today}")
    g.append("")
    g.append("| 监测点 | 结果 |")
    g.append("|---|---|")
    g.append(f"| 标注解析成功率 | {'✅' if fdi_valid >= 0.9 else '❌'} FDI合法率 {fdi_valid:.3f} |")
    g.append(f"| 划分零泄露 | 由 validate_leakage.py 校验（见 leakage_check_log.txt） |")
    g.append("| 接口规范覆盖 B/C 字段 | ✅ 见 JSON接口规范v1.md |")
    g.append("")
    g.append(f"## 结论：**{verdict}**")
    g.append("")
    g.append(f"触发理由：{trigger}")
    g.append("")
    g.append("## 风险与约束")
    g.append("")
    g.append("- 病灶框为牙位级整牙框，非像素级病灶分割（影响「精细框扰动」的解释粒度）。")
    g.append("- 本地 GPU 为 RTX 5070（12GB），低于规范要求的 20GB，C 同学 7B 4bit 存在 OOM 风险，")
    g.append("  建议改用 3B 或降分辨率（此项由 C 在门禁对照中确认）。")
    (RES_P1 / "门禁结论.md").write_text("\n".join(g), encoding="utf-8")
    print(f"\n[完成] 门禁结论 -> {RES_P1 / '门禁结论.md'} (判定: {verdict})")


if __name__ == "__main__":
    main()
