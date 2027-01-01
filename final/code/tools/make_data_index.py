"""make_data_index.py —— 生成第四周结果索引（CSV + MD）。

输出：
  final/data_index/results_index.csv   （路径、类别、说明、大小）
  final/data_index/结果文件索引.md
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "final" / "data_index"

# (类别, 路径, 说明, 主要生成脚本/来源)
ENTRIES = [
    # ---------- 主交付 ----------
    ("主交付", "final/report/最终研究报告.docx", "最终项目报告（9 页，含 4 张图、摘要、参考文献位置）", "tools/md_to_docx.py"),
    ("主交付", "final/report/最终研究报告.md", "报告源文件（纯文本可 diff）", "人工撰写"),
    ("主交付", "final/report/参考文献.md", "19 条参考文献 + 引用位置对照", "人工整理"),
    ("主交付", "final/report/metrics.json", "全部主数字的唯一数值源（由脚本汇总）", "tools/collect_metrics.py"),
    ("主交付", "final/report/figures/", "4 张报告图（H1 臂/E8 曲线/H2 分组/部署漏斗）", "tools/make_figures.py"),
    ("主交付", "final/ppt/答辩PPT.pptx", "答辩 PPT（10 页，16:9）", "tools/make_ppt.py"),
    ("主交付", "final/ppt/答辩大纲.md", "逐页要点与时长分配", "人工撰写"),
    ("主交付", "final/ppt/讲稿_5min.md", "5 分钟讲稿（约 1250 字）", "人工撰写"),
    ("主交付", "final/ppt/答辩备问.md", "12 个高频问题与回答要点", "人工撰写"),
    ("主交付", "final/code/", "自包含代码包（code + tools + config + 权重 + 复现说明）", "打包自 code/ tools/ config/"),
    ("主交付", "final/data_index/", "本索引（CSV + MD）", "tools/make_data_index.py"),
    # ---------- 阶段一 ----------
    ("阶段1·CV", "results/phase1/cv_output/", "30 张小样本全流程（检测 JSON / 病灶卡 / 扰动 / 日志）", "code/cv/run_phase1_test.py"),
    ("阶段1·CV", "results/archive/cv_output_basis_tw/", "方案② 平移基线（牙宽基线 + 双目标 + 双向，726 行）", "run_phase1_test.py --out-base"),
    ("阶段1·CV", "results/phase1/cv_output_dentex_wide/", "H1 生产用检测（DENTEX 122 图，含逐图检测）", "code/cv/detect.py"),
    ("阶段1·CV", "results/archive/cv_output_dentex107/", "检测评估用检测结果（107 张测试图）", "code/cv/detect.py"),
    ("阶段1·CV", "results/phase1/abc_gate/", "ABC gate 模拟输出与汇总", "code/cv/export_abc.py"),
    ("阶段1·CV", "results/phase1/vlm_output/", "第一周 VLM 门禁输出（B1–B4）", "code/vlm/vlm_gate.py"),
    # ---------- 阶段二 ----------
    ("阶段2·流水线", "results/phase2/batch_50/", "50 图 282 单元 8 臂批量推理（2256 行）", "code/pipeline/batch_phase2.py"),
    ("阶段2·流水线", "results/phase2/batch_50/metadata/metadata_all.csv", "独立元数据表（35 列 2256 行，M2 补全）", "code/pipeline/export_metadata.py"),
    ("阶段2·流水线", "results/phase2/reliability/", "第二周可靠性 G1–G5（诊断口径）", "code/reliability/run_reliability.py"),
    ("阶段2·流水线", "results/phase2/single_test/", "单图端到端冒烟（冷启动 29.65 s 等）", "code/pipeline/pipeline.py"),
    ("阶段2·流水线", "results/phase2/single_test_serve/", "单图服务化常驻测速（p50 9.08 s）", "pipeline.py --serve"),
    ("阶段2·流水线", "results/phase2/analysis/", "第二周 E1–E4 分析（E8 前身）", "tools/week2_analysis.py"),
    # ---------- 阶段三 ----------
    ("阶段3·3.1", "results/phase3/perturbations_full/", "3.1 全量扰动与元数据（116 图 143 单元 10 臂 1378 行 + audit_3_1.json）", "tools/build_phase3_inputs.py"),
    ("阶段3·3.2", "results/phase3/h1_full/", "H1 全量推理（110 图 135 单元 10 臂 1276 行）+ full_perturb_metadata.csv", "batch_phase2.py config_h1.json"),
    ("阶段3·3.2", "results/phase3/h2_test_full/", "H2 测试（103 图 191 单元 4 臂 764 行）", "batch_phase2.py config_h2_test.json"),
    ("阶段3·3.2", "results/phase3/h2_train_full/", "H2 训练（160 图 303 单元 4 臂 1212 行）", "batch_phase2.py config_h2_train.json"),
    ("阶段3·3.2", "results/phase3/stats_h1/", "H1 统计（summary.json、cross_compare、dose_response、strata、mcnemar、gee_result）", "tools/analyze_h1.py"),
    ("阶段3·3.2", "results/phase3/stats_h2/", "H2 统计（groups、ablation、ci、importance、discrimination、aurc_null）", "tools/analyze_h2.py"),
    ("阶段3·3.2", "results/phase3/analysis/", "E5–E8 与 W3 分析（e8_curve.csv、w3_stats.json、findings.md）", "tools/e8_analysis.py / w3_analysis.py"),
    ("阶段3·3.2", "results/phase3/natural_run/", "自然检测批量（44+44）与 card_audit（0/44 错卡）", "tools/make_natural_batch.py + batch_phase2.py"),
    ("阶段3·3.2", "results/phase3/triage/", "检测漏检分流基准（61 单元，VLM 18.03%）", "tools/build_triage.py + score_triage.py"),
    ("阶段3·3.2", "results/phase3/detector_eval.json", "检测评估（lesion recall 40.82%@0.5）", "tools/eval_detector.py"),
    ("阶段3·3.2", "results/phase3/detector_eval_lowconf.json", "检测评估低阈值（lesion recall 72.3%@0.25）", "tools/eval_detector.py --conf 0.25"),
    ("阶段3·3.2", "results/phase3/leakage_report.json", "切分泄漏检查（通过）", "tools/leakage_check_week3.py"),
    ("阶段3·3.4", "results/phase3/blind_review/", "人工盲评包（105 张：80 阳+20 阴+5 复；3 组 zip + 评价表）", "tools/make_blind_review.py"),
    ("阶段3·3.4", "results/phase3/release/", "阶段三发布快照（zip + 代码清单）", "tools/release_package.py"),
    ("阶段3·输入", "results/phase3/inputs/", "E5/E6/E7 输入（img、prompts、vlm_input）", "tools/build_week3_inputs.py"),
    ("阶段3·输入", "results/phase3/inputs_label/", "H1 训练/推理输入（带标签）", "tools/build_phase3_inputs.py"),
    # ---------- 文档 ----------
    ("文档", "docs/PHASE3_3.1_扰动生产.md", "3.1 扰动生产报告", "人工撰写"),
    ("文档", "docs/PHASE3_3.2_H1报告.md", "H1 统计报告", "tools/report_h1.py"),
    ("文档", "docs/PHASE3_3.3_H2报告.md", "H2 统计报告", "tools/report_h2.py"),
    ("文档", "docs/PHASE3_3.4_系统评估.md", "3.4 检测/时延/部署评估", "人工撰写"),
    ("文档", "docs/PHASE3_整体验收报告.md", "阶段三整体验收（R1–R9）", "人工撰写"),
    ("文档", "docs/PHASE3_评审报告.md", "阶段三评审（含 5 轮自我批判索引）", "人工撰写"),
    ("文档", "docs/指标定义.md", "指标唯一定义源（DIR/CAR/复核错误率/AURC）", "人工撰写"),
    ("文档", "docs/a/JSON接口规范v1.md", "跨模块 JSON 接口规范（A 侧原文）", "人工撰写"),
    ("文档", "docs/运行手册.md", "从零环境到读结果的运行手册", "人工撰写"),
    # ---------- 数据 ----------
    ("数据", "data/source_a/", "DENTEX 解析产物与切分（parsed、splits）", "tools/dentex_to_coco.py"),
    ("数据", "data/final/", "阶段三列表（list_h1/h2_test/h2_train.csv + lists_report.json）", "tools/make_phase3_lists.py"),
    ("数据", "data/dentex/", "DENTEX 原图与原始标注（CC BY-NC-SA 4.0，不在代码包内）", "官方数据"),
]


def size_of(p: Path):
    if p.is_dir():
        files = [f for f in p.rglob("*") if f.is_file()]
        return f"{sum(f.stat().st_size for f in files) / 1048576:.1f} MB / {len(files)} 文件"
    if p.exists():
        return f"{p.stat().st_size / 1048576:.2f} MB"
    return "—"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for cat, rel, desc, src in ENTRIES:
        p = ROOT / rel
        rows.append({
            "类别": cat, "路径": rel, "存在": "是" if p.exists() else "否",
            "大小/文件数": size_of(p), "说明": desc, "生成脚本/来源": src,
        })
    csv_path = OUT / "results_index.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = ["# 结果文件索引", "",
          f"> 自动生成：`tools/make_data_index.py`；共 {len(rows)} 条；路径相对项目根 `F:/dental-vlm-project/`。",
          "> 全部结果位于 `results/` 与 `final/`；本索引按“主交付 → 阶段 1/2/3 → 文档 → 数据”排序。", ""]

    md += ["## 一、主交付物（先看这里）", "", "| 路径 | 大小/文件数 | 说明 | 生成脚本 |", "|---|---|---|---|"]
    for r in rows:
        if r["类别"] == "主交付":
            md.append(f"| `{r['路径']}` | {r['大小/文件数']} | {r['说明']} | {r['生成脚本/来源']} |")
    md += ["", "## 二、按“想找什么”快速定位", "",
           "| 想找 | 去看 |", "|---|---|",
           "| 报告/答辩 | `final/report/最终研究报告.docx`、`final/ppt/答辩PPT.pptx`、`final/ppt/讲稿_5min.md` |",
           "| 全部主数字 | `final/report/metrics.json`（唯一数值源） |",
           "| H1 边界条件结果 | `results/phase3/stats_h1/summary.json` + `docs/PHASE3_3.2_H1报告.md` |",
           "| H2 可靠性结果 | `results/phase3/stats_h2/` + `docs/PHASE3_3.3_H2报告.md` |",
           "| 3.1 扰动生产审计 | `results/phase3/perturbations_full/metadata/audit_3_1.json` |",
           "| 检测瓶颈 | `results/phase3/detector_eval.json`（0.5）/`detector_eval_lowconf.json`（0.25） |",
           "| 盲评（等人工回收） | `results/phase3/blind_review/`（zip 35 MB） |",
           "| 可复现代码 | `final/code/`（`复现说明.md` 有逐阶段命令） |",
           "| 指标定义 | `docs/指标定义.md` |", ""]

    for cat in ["阶段1·CV", "阶段2·流水线", "阶段3·3.1", "阶段3·3.2", "阶段3·3.4", "阶段3·输入", "文档", "数据"]:
        sub = [r for r in rows if r["类别"] == cat]
        if not sub:
            continue
        md += [f"## {cat}", "", "| 路径 | 大小/文件数 | 说明 |", "|---|---|---|"]
        for r in sub:
            md.append(f"| `{r['路径']}` | {r['大小/文件数']} | {r['说明']} |")
        md += [""]

    md += ["## 说明", "",
           "- `存在=否` 的条目表示该路径当前不存在（例如需要人工回收的盲评结果、或由旧日志生成的文件）。",
           "- 旧版本/过程快照位于 `results/archive/`、`results/phase3/release/`，可删。",
           "- 唯一数值源是 `final/report/metrics.json`；与旧日志不一致时以它为准。", ""]
    (OUT / "结果文件索引.md").write_text("\n".join(md), encoding="utf-8")
    missing = [r["路径"] for r in rows if r["存在"] == "否"]
    print(f"[data_index] {len(rows)} 条, 缺失 {len(missing)}: {missing}")


if __name__ == "__main__":
    main()
