# 牙科全景片 CV–VLM 级联流水线

**误差传播机制、可靠性复核与外部验证**

> 项目组：单青龙、孔祥湘湘、张锦柯（基础医学院）  
> 最后更新：2027-01-01  
> 当前状态：R2（Qwen2.5-VL-3B）主实验已冻结；R3（Qwen2.5-VL-7B 4bit）增量实验完成；PerioXrays 100 张外部人工标注待回收。

本项目把牙科全景片的**目标检测 → 牙位–病灶配对 → 结构化病灶卡 → 可控扰动 → VLM 推理 → 元数据追踪**串成一条可复现的 CV–VLM 流水线，研究误差在模块之间如何传播，以及哪些可靠性信号真正可用于复核。

项目不把“模型越大越好”作为前提，而是把**模型规模、扰动类型、输入文本、检测域差异**放在同一套评测口径下比较。所有结论都以可落盘的推理结果和固定脚本为依据，报告中的主数字唯一来源为 [`final/report/metrics.json`](final/report/metrics.json)。

---

## 1. 核心结论

### 1.1 已经跑完的三条线

| 线 | 结果 | 判定 |
|---|---|---|
| **H1：几何跨界误差** | 3B：跨界 1.12%（2/179）vs 非跨界 3.24%（10/309），差 −2.0pp，Fisher p=0.225；7B：跨界 1.55%（3/193）vs 0%，差 +1.6pp，p=0.232，Fisher p=0.0506 | **不支持**；7B 没有改变机制结论 |
| **H2：可靠性复核** | 3B 主复核器 G5_tok_rf：20.10%，相对降幅 24.1%，AUROC 0.6608；7B：18.07%，相对降幅 32.8%，AUROC 0.7488 | **达到门槛**（相对降幅 ≥20% 且 AUROC ≥0.65）；7B 有适中提升 |
| **文本主导机制** | 7B 错卡组 FDI 正确率 1.39%，跟随错卡率 98.61%；无卡组 27.78%；正确卡基线 98.61% | **“读卡而非读图”未被模型变大打破** |

### 1.2 一句话回答“换 7B 有没有意义”

**有，但边界很清楚：** 7B 4bit 在 8GB 卡上稳定跑通，复核指标明显好于 3B；但 H1 跨界误差仍不显著，文本扰动下的错误率仍在 97%–98%。下一步优先级是**外部样本验证、检测域适配、复核策略**，不是继续上 14B/32B 或反复换种子。

### 1.3 其他关键数字

- **数据**：DENTEX 1,339 张原始影像、21,624 个标注框；其中 705 张有有效诊断，678 张实际可用于训练/评估；诊断框 3,529 个，根尖周病灶 158 个。
- **检测**：R2 的 YOLOv8s noflip 在 test 上 mAP50 **0.3208**（val 0.3902）；R1 的 YOLOv8n test mAP50 0.186。
- **根尖周 ROI**：ResNet18 二阶段 ROI AUROC **0.921**、AP **0.648**；test 根尖周联合召回 7/28，未达到 10/28 目标。
- **7B pilot**：20 条解析 20/20；显存峰值 **6.17 GB**；单次推理均值约 **6.2 s**；牙位正确 15/20，同任务 3B 为 14/20。
- **外部验证**：PerioXrays 100 图 / 152 个根尖周框；现有 YOLOv8s 直接推理 AP50=0，最大 IoU=0.414，检测域迁移失败；需先做域适配，再评外部 VLM。

---

## 2. 任务与流水线

```
全景片
  │
  ▼
YOLOv8 检测（牙位框 + 病灶框）
  │
  ▼
牙位–病灶配对（空间距离 / 重叠 / 不确定性标记）
  │
  ▼
结构化病灶卡（纯文本 + JSON，内容一一对应）
  │
  ├── 平移扰动（相对病灶框宽度，多档）
  ├── 缩放扰动（0.8–1.2，按框中心）
  └── 文本牙位错配（邻牙 / 跨牙位）
  │
  ▼
VLM 推理（Qwen2.5-VL-3B / 7B，4bit NF4）
  │
  ▼
解析 + 复核 + 元数据全链路追踪
```

### 2.1 三类扰动

- **平移**：按病灶框宽度设置多档偏移，支持水平、垂直、45° 斜向；自动计算扰动前后 IoU、中心点像素偏移；越界自动截断并记录 `edge_clip`。
- **缩放**：以病灶框中心为锚点，支持 0.8–1.2 档位；记录缩放前后面积比、IoU。
- **文本牙位错配**：不改图像和框，只把病灶卡归属牙位替换为相邻牙位或跨牙位，分为轻度/重度两档。
- **跨界判定**：仅对平移计算；以相邻牙位框的垂直中线为分界，病灶框中心跨越原牙位与邻牙分界线时标记 `cross_boundary=true`。

### 2.2 元数据

每条扰动样本都有唯一 `perturb_id`，形如 `image_id_lesion_id_扰动类型_参数编号`（规范 v1 的旧示例省略了病灶号；为避免一图多病灶冲突，实际实现统一带病灶号）。强制字段包括：

`source_image_id`、`perturb_id`、`perturb_type`、`perturb_param`、`bbox_original`、`bbox_perturbed`、`iou_before_after`、`center_offset_px`、`scale_ratio`、`cross_boundary`、`edge_clip`、`original_tooth`、`perturbed_tooth`、`detection_confidence`。

总表为 `metadata_all.csv`，可按 `image_id`、`perturb_type` 筛选。R1 的 30 张小样本按“合成 + GT-oracle”跑通，R2/R3 使用 DENTEX 真实标注与推理结果。

---

## 3. 数据与实验划分

| 数据 | 规模 | 用途 |
|---|---|---|
| DENTEX | 1,339 张影像 / 21,624 标注；705 张有有效诊断，678 张可用；3,529 个诊断框 | 主检测、配对、扰动与 VLM 实验 |
| PerioXrays（eval100） | 100 张 / 152 个根尖周病灶框 | 外部验证；检测域适配；人工 FDI 标注中 |
| DENTEX 类别 | caries 2189、deep_caries 578、impacted_tooth 604、periapical_lesion 158 | 四类病灶；根尖周是重点 |

- R2/R3 的 test 不参与调参；固定种子 2026/42；H2 训练/测试严格按图级隔离（同一张图的单元不跨 split）。
- H1 使用配对测量：1,276 行 / 135 单元 / 110 图（3B 分析口径）；7B 分析口径为 1,300 行 / 130 单元 / 102 图。
- H2：test 740 行 / 191 单元 / 103 图；train 1,171 行 / 303 单元 / 160 图。
- 人工盲评 105 份尚未回收，当前结论不包含人工复评结果。

---

## 4. 仓库结构

```text
.
├── code/
│   ├── cv/                  # 检测、病灶卡、三类扰动、验收
│   ├── vlm/                 # 门禁推理、token 特征、解析
│   ├── pipeline/            # 单图/批量端到端、R2/R3 配置
│   ├── reliability/         # 复核模型、特征、审计
│   └── common/              # schema 与指标实现
├── config/                  # paths、schema、扰动配置
├── tools/                   # 数据转换、统计分析、报告/PPT/索引生成
├── docs/                    # 计划书、阶段报告、R3 报告、接口与运行手册
├── final/
│   ├── report/              # 最终研究报告、R2/R3 报告、metrics.json、图
│   ├── ppt/                 # 答辩 PPT 与讲稿
│   ├── code/                # 第四周代码快照（历史归档）
│   └── data_index/          # 结果文件索引
├── results/
│   ├── phase1/              # 30 图小样本、格式与扰动验收
│   ├── phase2/              # 50 图批量与可靠性
│   ├── phase3/              # H1/H2 主实验、可靠性、盲评包
│   └── phase4/              # R3 7B 与 PerioXrays 外部验证
├── demo_live/               # Streamlit 实时演示 UI（3B）
├── demo_portable/           # 离线回放包
├── education/               # 文献与教学材料（不入 Git）
├── data/  models/  weights/ # 本地数据与权重（不入 Git）
├── requirements.txt
└── README.md
```

> 原始数据、模型权重和 `.venv` 按体积/许可原因不进入 Git；代码、文档、结果 JSON/CSV/JSONL/日志和报告已提交。历史文档中的 A/B/C 是早期阶段分工代号，本仓库由项目组统一维护。

---

## 5. 环境与安装

本机实测环境：Windows 11、Python 3.13、独立 `.venv`、RTX 5070 Laptop 8GB（sm_120）。RTX 50 系**必须使用 cu128 版 PyTorch**，否则会报 `no kernel image is available`。

```powershell
cd F:\dental-vlm-project
python -m venv .venv

# 1) 先装 cu128 版 PyTorch
.\.venv\Scripts\python.exe -m pip install torch==2.9.0 torchvision==0.24.0 `
    --index-url https://download.pytorch.org/whl/cu128

# 2) 再装固定版本依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3) 自检
.\.venv\Scripts\python.exe -c "import torch, ultralytics, transformers; print(torch.__version__, torch.cuda.is_available())"
```

说明：`requirements.txt` 记录了本机实测版本；`ultralytics==8.3.253`、`torch==2.9.0+cu128` 是为适配 Python 3.13 / Blackwell 对原规范版本的替代，具体原因写在文件注释中。新增依赖需同步更新本文件。

模型权重需放到本地（不在 Git 中）：

- `models/qwen2.5-vl-3b-instruct/`：Qwen2.5-VL-3B-Instruct（4bit NF4 加载）
- `models/qwen2.5-vl-7b-instruct/`：Qwen2.5-VL-7B-Instruct（R3）
- `weights/`：检测器权重；R2 使用 YOLOv8s noflip

---

## 6. 快速开始

### 6.1 合成数据 30 张冒烟（不需要 VLM）

```powershell
.\.venv\Scripts\python.exe tools\make_demo_data.py --images 40 --seed 42
.\.venv\Scripts\python.exe code\cv\run_phase1_test.py --data data\demo --format coco --backend gt
.\.venv\Scripts\python.exe code\cv\validate.py
```

检查点：`results/phase1/cv_output/` 下应有 `detection/`、`lesion_cards/`、`perturbations/`、`logs/`；`validate.py` 返回 0。

### 6.2 单图端到端（检测 → 病灶卡 → 扰动 → VLM）

```powershell
.\.venv\Scripts\python.exe code\pipeline\pipeline.py `
    --image data\dentex\images\train_105.png `
    --out results\phase1\single_test_demo
```

### 6.3 R2 H1/H2 复算（已有落盘结果，不需要 GPU）

```powershell
# H1 统计（约 1,276 行）
.\.venv\Scripts\python.exe tools\analyze_h1.py `
    --run results\phase3\h1_full `
    --units-from results\phase3\h1_full\inference_task_list.csv `
    --out results\phase3\stats_h1

# H2
.\.venv\Scripts\python.exe tools\analyze_h2.py `
    --test results\phase3\h2_test_full `
    --train results\phase3\h2_train_full
```

### 6.4 R3 7B 入口

R3 配置在 `code/pipeline/config_r3_*.json`，结果在 `results/phase4/r3_7b/`：

```powershell
# pilot（20 条）
.\.venv\Scripts\python.exe tools\r3_run_pilot.py
.\.venv\Scripts\python.exe tools\r3_pilot_summary.py

# H1 / H2 的批量推理沿用 batch_phase2.py，替换为 R3 配置
.\.venv\Scripts\python.exe code\pipeline\batch_phase2.py --config code\pipeline\config_r3_h1.json --shard 0/2
```

### 6.5 实时演示 UI

```powershell
.\启动演示_实时推理.bat
# 或
.\.venv\Scripts\streamlit.exe run demo_live\app.py --server.port 8502
```

浏览器打开 `http://localhost:8502`。当前演示使用 3B 模型；需要本机已有 `models/qwen2.5-vl-3b-instruct/` 与检测权重。

---

## 7. 主要文档与产物

| 内容 | 路径 |
|---|---|
| **R3 7B 完整报告** | [`docs/R3_报告_7B量化试验.md`](docs/R3_报告_7B量化试验.md) / [Word](docs/R3_报告_7B量化试验.docx) |
| **最终研究报告（R2）** | [`final/report/最终研究报告.md`](final/report/最终研究报告.md) / [Word](final/report/最终研究报告.docx) |
| R2 优化报告 | [`docs/R2_优化成果报告.md`](docs/R2_优化成果报告.md) |
| R3 详细计划书 | [`docs/R3_计划书_7B量化与外部验证_详细版.docx`](docs/R3_计划书_7B量化与外部验证_详细版.docx) |
| 数值唯一源 | [`final/report/metrics.json`](final/report/metrics.json) |
| 运行手册 | [`docs/运行手册.md`](docs/运行手册.md) |
| 生医工代码审查与优化建议 | [`docs/代码审查_生医工视角.md`](docs/代码审查_生医工视角.md) |
| 接口说明（供上下游对接） | [`docs/接口说明.md`](docs/接口说明.md) |
| 文件清单与归档说明 | [`docs/文件清单.md`](docs/文件清单.md) |
| R2 检测/ROI/可靠性实验 | [`docs/R2_优化成果报告.md`](docs/R2_优化成果报告.md)、[`results/phase3/`](results/phase3/) |
| R3 7B 产物 | [`results/phase4/r3_7b/`](results/phase4/r3_7b/) |
| 外部验证产物 | [`results/phase4/external_eval_metrics.json`](results/phase4/external_eval_metrics.json) |
| 答辩 PPT / 讲稿 | [`final/ppt/`](final/ppt/) |
| 演示 UI 说明 | [`demo_live/README_现场演示.md`](demo_live/README_现场演示.md) |
| 结果索引 | [`final/data_index/结果文件索引.md`](final/data_index/结果文件索引.md) |

---

## 8. 局限与下一步

1. **H1 仍是否定结论**：3B 与 7B 都没有显著跨界效应，且事件数很少；不能再靠换种子或换更大模型“刷显著”。
2. **文本主导未解**：错误卡跟随率约 98%，说明模型主要依据文本卡；需要从任务设计和评测层面分离文本效应，而不是只加图像分辨率。
3. **检测域迁移失败**：PerioXrays 直接推理 AP50=0；在外部 VLM 结论之前，先做检测域适配与标注验证。
4. **人工标注待补**：PerioXrays 100 张的 FDI 人工标注尚未完成；盲评 105 份也未回收。外部结论必须等人工标签冻结后再评。
5. **成本**：7B 4bit 可行，但 H2 token 特征需要一次额外的 teacher-forcing 前向；部署时需计入时延。
6. **下一步优先级**：外部 100 张标注 → 检测域适配 → 7B 外部复核 → 人工盲评；继续堆扰动行不会增加独立病例数。

---

## 9. 许可与免责

- **DENTEX**：CC BY-NC-SA 4.0，仅限研究/教学；派生标注遵循同一许可。数据不随仓库分发，请从官方渠道获取。
- **PerioXrays**：按原数据集发布条款使用；本项目只保存抽取后的 eval100 与本地产物，不随 Git 分发原数据。
- **Qwen2.5-VL**：Apache License 2.0；权重不随仓库分发。
- **YOLOv8 / Ultralytics**：AGPL-3.0；仅用于研究/教学，商业使用需另行处理许可。
- 本项目不构成临床诊断建议，不得直接用于临床决策。

更多历史说明见 [`docs/`](docs/)；如果只需要复现代码，从当前根目录的 `code/` 与 `tools/` 开始，`final/code/` 是第四周归档快照。
