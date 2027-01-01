# 牙科全景片 CV-VLM 级联流水线 · 代码包

**项目**：牙科全景片 CV-VLM 级联流水线的误差传播机制
**版本**：第四周（2026-12-15）
**作者**：单青龙、孔祥湘湘、张锦柯（基础医学院）

本目录是项目全部源码的自包含快照，可配合 `data/`、`models/` 在项目根目录 `F:/dental-vlm-project/` 下复现全部实验。
（实验已经跑完，产物在 `results/phase1..3/`；本包用于审阅与重跑，不包含模型权重与原始数据，见下。）

---

## 1. 目录结构

```
code/
├── cv/                # 第一周：检测 + 病灶卡 + 三类扰动 + 验收
│   ├── detect.py            YOLOv8 / GT 批量检测 -> 标准化检测 JSON
│   ├── lesion_card.py       检测 -> 病灶卡（文本 + JSON）
│   ├── perturb_translate.py 平移扰动（20/30/40/50% 等，三方向）
│   ├── perturb_scale.py     缩放扰动（0.9 / 1.1）
│   ├── perturb_mislabel.py  文本错配扰动（邻牙 mis_adj / 跨牙位 mis_gap）
│   ├── run_phase1_test.py   一键 30 张小样本全流程
│   ├── validate.py          监测点验收（格式/扰动/性能/可行性）
│   └── utils/               坐标、IoU、跨界判定、配对、元数据、配置、日志
├── vlm/               # 第一/二周：VLM 门禁与速度测试
│   ├── vlm_gate.py          4 组门禁推理（B1–B4）
│   ├── gate_analysis.py     门禁指标（DIR / CAR / 复核错误率）
│   └── make_speed_report.py 测速报告
├── pipeline/          # 第二/三周：端到端与批量推理
│   ├── pipeline.py          单图端到端（detect -> card -> perturb -> VLM）
│   ├── batch_phase2.py      批量推理（多臂、分片、断点续跑）
│   ├── aggregate_batch.py   合并 jsonl -> CSV
│   ├── export_metadata.py   统一元数据表（metadata_all.csv）
│   ├── make_sample50.py     抽样 50 图
│   └── config*.json / config_h*.json / config_natural.json
├── reliability/       # 第二/三周：G1–G5 可靠性模块
│   ├── features.py          22 维特征
│   ├── model.py             LR / RF、消融、盲口径
│   ├── run_reliability.py   一键跑全部臂
│   └── review.py            复核策略与报告
├── common/
│   ├── check_schema.py      字段 schema 校验（--emit / --check）
│   └── metrics.py           权威指标实现（AURC / DIR / CAR / 复核错误率）
├── config/            # 可编辑配置（paths.yaml、schema_v1/v2.json 等）
├── tools/             # 数据转换、列表生成、构建输入、审计、分析与出图
├── weights/           # 微调检测器权重（yolov8n, 6.3 MB）
├── requirements.txt   # 固定版本依赖
├── 复现说明.md         # 从零到跑通的分步说明
└── LICENSE_NOTE.md    # 数据/模型/代码许可说明
```

## 2. 环境

- Python 3.13 + 独立 venv（`.venv/`），Windows 11，RTX 5070 Laptop（8 GB, sm_120）。
- 安装见 `复现说明.md` 第 1 节（**注意**：torch 必须先装 cu128 轮子，见 `requirements.txt` 注释）。
- **数据**：`data/dentex/`（DENTEX 原图 + 标注）与 `data/source_a/`（解析与切分）不在本包内，请从原位置拷贝或按 `复现说明.md` 还原。
- **模型权重**：VLM `models/qwen2.5-vl-3b-instruct/`（4bit 加载）不在本包内；CV 微调权重在 `weights/dentex_yolov8n_best.pt`（来自 `models/runs/dentex_yolov8n/weights/best.pt`）。

## 3. 快速开始（不重训）

在项目根执行：

```powershell
# 环境检查（GPU 可用性）
.venv\Scripts\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available())"

# 单图端到端（detect -> 病灶卡 -> 干扰 -> VLM）
.venv\Scripts\python.exe code\pipeline\pipeline.py --image data\dentex\images\train_105.png ^
  --out results\phase1\single_test_demo

# 从已有批量结果重算统计（不需要 GPU）
.venv\Scripts\python.exe tools\analyze_h1.py --run results\phase3\h1_full --units-from results\phase3\h1_full\inference_task_list.csv --out results\phase3\stats_h1
.venv\Scripts\python.exe tools\analyze_h2.py --test results\phase3\h2_test_full --train results\phase3\h2_train_full
```

## 4. 各阶段入口一览

| 阶段 | 脚本 | 输入 → 输出 |
|---|---|---|
| 数据转换 | `tools/dentex_to_coco.py` / `tools/dentex_to_yolo.py` | DENTEX 原始 → 统一 COCO / YOLO |
| 列表 | `tools/make_phase3_lists.py` | 切分 → `data/final/list_h1.csv` 等 |
| 3.1 扰动生产 | `tools/build_phase3_inputs.py` + `tools/audit_phase3.py` | 列表 → `results/phase3/perturbations_full/` |
| 3.2 H1 推理 | `code/pipeline/batch_phase2.py --config code/pipeline/config_h1.json --shard i/2` | → `results/phase3/h1_full/vlm_output/*.jsonl` |
| 3.2 H1 统计 | `tools/analyze_h1.py` + `tools/report_h1.py` | → `results/phase3/stats_h1/`、`docs/PHASE3_3.2_H1报告.md` |
| 3.2 H2 推理 | `config_h2_test.json` / `config_h2_train.json`（两片） | → `results/phase3/h2_test_full/`、`h2_train_full/` |
| 3.2 H2 统计 | `tools/yolo_conf.py` → `tools/analyze_h2.py` → `tools/report_h2.py` | → `results/phase3/stats_h2/` |
| 3.3 可靠性 | `code/reliability/run_reliability.py --batch results/phase3/...` | → G1–G5 + 消融审计 |
| 3.4 检测与发布 | `tools/eval_detector.py`、`tools/release_package.py` | → `results/phase3/detector_eval*.json`、`release/` |
| 盲评 | `tools/make_blind_review.py` | → `results/phase3/blind_review/` |
| 报告数字 | `tools/collect_metrics.py --out final/report/metrics.json` | → 唯一数值源 |
| 出图/文档 | `tools/make_figures.py` / `tools/md_to_docx.py` | → `final/report/figures`、报告 docx |

## 5. 可复现性

- 固定种子：列表/划分 2026，推理 42；不引入时间戳进 `perturb_id`。
- 已知可复现断言：`build_phase3_inputs.py` 二次运行产物一致；E8 渲染与 E2 粗框逐字节一致；`audit_phase3.py` 全绿。
- 无随机性的分析脚本（H1/H2 统计、可靠性）可从落盘 jsonl 重算，不依赖 GPU。
- 所有报告数字唯一来源：`final/report/metrics.json`（由 `tools/collect_metrics.py` 从结果自动汇总）。

## 6. 许可与免责

见 `LICENSE_NOTE.md`：DENTEX 仅限研究（CC BY-NC-SA 4.0），Qwen2.5-VL Apache 2.0，YOLOv8 AGPL-3.0。本系统不构成临床诊断建议。
