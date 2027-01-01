# 牙科全景片 CV 流水线（phase1 / B同学）

> **2026-12-08 更新：验收整改 M1–M5 全部补完（第二周验收的 5 个缺项）**
> 新文档：`docs/指标定义.md`（DIR/CAR/复核后错误率/AURC 唯一定义源）、`docs/运行手册.md`（0–8 章，从装环境到读结果）。
> 新表：`results/phase2/batch_50/metadata/metadata_all.csv`（2256 行 × 35 列，14 强制列在前，空值 0、`perturb_id` 无重复）。
> 新 schema：`config/schema_v2.json`（记录 26 字段 + 元数据 35 列），`python code/common/check_schema.py --check` 全绿。
> 新能力：`pipeline.py --serve` 进程内缓存模型 —— cold 29.7 s / **warm p50 9.1 s**（overlay 2.1 + VLM 7.0）/ 摊销 13.1 s。
> **顺带修掉 3 个会把结论算错的 bug**：①`risk_coverage`/`aurc` 排序方向反了（报的是"最高风险 80%"）；
> ②评审脚本的黄灯条件与它自己的文字口径矛盾；③错配率 `dir_flip_vs_d0` 名为 DIR 实为翻转率。
> 修正后 G5 **17.87%** vs 随机 **18.69%**（差 −0.82 pp，仍不支持 H2），旧文"G4 22.60%/G5 19.35%/3.25 pp 增益"作废；
> 新增 `tools/test_metrics.py`（13 条断言）把每个定义钉死。

> **2026-12-05 更新：阶段 2.2–2.4（50 图 × 8 臂全链路批量 + 可靠性模块）**
> **2256 条端到端推理**（50 图 / 282 单元 × ctrl/tr20/tr30/tr40/sc09/sc11/mis_adj/g1_nocard），
> JSON 解析 **100%**、异常 **0**、峰值显存 **2.62 GB**、中位时延 **4.3 s**（含检测与建图的每单元总耗时≈4.4 s）。
> 结论：正确卡下 VLM 复述率 **96.5–97.9%**；错卡 **mis_adj** 错误率 **97.9%**、无卡 **g1** 错误率 **95.7%**。
> **H1 不支持**：平移跨界 124 行错误率 **0.81%** vs 非跨界 722 行 **2.77%**（Fisher p=0.34，方向与假设相反）；
> **H2 不支持**：影像侧特征对 VLM 错误的最佳 AUROC **0.573**（A1/lr），模块未超过随机。
> 评审灯 **🟡 黄灯**（稳定性达标，跨界占比 14.7%<20% 且 H1/H2 不成立）。详见 `docs/phase2_review.md`。


全景片目标检测 → 牙位-病灶配对 → 结构化病灶卡 → 三类可控扰动（平移 / 缩放 / 文本牙位错配）→ 元数据全链路追踪 → 可行性判定。

> **2026-12-02 更新：第三周补充实验（E5/E6/E7/E8，607 条）**
> 按 H1 裁决报告 §4 的两条建议真跑了：**①"让模型显式报冲突"失败**——加了"先看图再比对"的指令后，
> 错卡组 37 条里 `conflict=true` 仍是 **0**，且它自报的"看到的牙位"**0/37 与真相符**（照抄卡上的错误）；
> **②"局部裁剪"部分成立**——裁到病灶牙±1 颗后纠正率 0→**29.7%**，但把图上 FDI 标签去掉后立刻回到 **0%**。
> 结论修正为：**模型的"视觉"是读图上可读的标注文字，不是牙根形态；全片被压缩到 70 万像素后我们的 22px 标签
> 只剩 9px，读不出来**——这才是第二周"几何无效"的一半原因。
> 再加一组 **E8 字号阶梯（222 条）** 把这条通道量化：标签墨迹 6/9/13/20/37 px → 纠正率
> **0 / 5.4 / 16.2 / 24.3 / 24.3%**（趋势 p=0.0014），语义对照（标签与卡一致）**0%**，
> 且 **20 px 以上饱和**——"把标注画大"能把 0 变成 24%，不能变成 90%。
> 详见 `docs/第三周补充实验_E5E6E7.md`、曲线 `results/phase3/analysis/e8_curve.png`。
>
> **2026-12-02 更新：第二周收尾（H1 裁决）**
> 655 条真实推理（Qwen2.5-VL-3B-NF4，40 个病灶单元）跑完 E1–E4 四个臂，结论是
> **"模型读卡、不读图"**：框位移 0→80%（IoU 0.43→0.10）答案改变率 ≤5%（GEE 剂量项 p=0.36、交互 p=0.71）；
> **整图涂黑后牙位正确率仍有 97.5%**，40 条回答里没有一条说"图像不可用"。
> 原 H1（跨界→归属改变）不成立，按"需降级"处理。详见 `docs/H1裁决报告.md`、`docs/周报_week2.md`；
> 单图端到端 `code/pipeline/pipeline.py` 已跑通（热 5.7 s / 冷 24.6 s / 显存 2.62 GB），接口对齐见
> `docs/接口对齐问题清单.md`。目录结构与文件去向见 `docs/文件清单.md`。

**当前状态（先读这一段）**

- ✅ 全流程代码跑通，30 张样本一键产包用时 **0.74–0.95 s**（预算 60 s），单图检测+扰动 **≈14 ms**（预算 500 ms）。
- ✅ 5 个监测点中 1/2/3/5 通过；**监测点 4（可行性阈值）结论为"不达标"**——这是本轮最重要的产出：
  按"偏移量 = 病灶框宽的 0–20%"这一规范，**跨界样本数为 0**，无法构成"跨界 vs 非跨界"对照，建议降级（详见第 8 节）。
- ⚠️ 本次 30 张结果包使用的是**合成片子 + GT-oracle 检测后端**（本机没有 DENTEX/PanoraDent 数据，也没有牙科权重）。
  它能证明"流水线正确、扰动与判定可复现、指标算法可用"，**不能**作为检测精度证据。换真实数据只需换参数，见第 9 节。
- ✅ **GPU 侧已实测**：venv 装好 `torch 2.9.0+cu128`（`arch_list` 含 `sm_120`），`--backend yolo` 用 YOLOv8x 在
  RTX 5070 Laptop 上跑通（imgsz 1024 / fp16 / batch 1）：**32.7 ms/图、峰值显存 0.28 GB**，COCO 权重在没有牙科类别时
  正确落到"未知类别清单"而非静默丢弃（见 6.1 节）。

**2026-12-01 更新：已接上 A 的真实数据，并为 C 备好门禁输入**

- `data/dentex/`：由 `tools/dentex_to_coco.py` 从 A 的 `data/parsed/*.csv` 转换而来，**678 图 / 3529 框**；
  按 `sha256` 精确挑图（DENTEX 同一 `train_NNN.png` 在不同子集里是三张不同的片子，按文件名索引会张冠李戴）。
- `results/phase1/cv_output_dentex/`：**30 图真实数据包**，10890 条扰动，`validate.py` **5 个监测点全✅**，
  单图 203 ms、全程 7.8 s；跨界 9 条 → 配对 27 对（成功率 100%）。**跨界所需位移中位 35%（以框宽为基准）**，
  即真实数据上 30–50% 档位才谈得上跨界（详见 `docs/PLAN_week1_ABC.md` §4）。
- `results/phase1/abc_gate/`：给 C 的 B1/B2/B3 门禁输入（200 条 + 68 张 overlay + 三份 prompt 模板），
  由 `tools/export_abc.py` 生成，同时产出 A 规范列名的 `perturb_meta.csv`（10890 行），
  以及 **A 规范格式的病灶卡 JSON 171 张**（`abc_gate/cards/`：68 张干净卡 + 103 张 `text_mismatch` 卡）。
- `results/phase1/cv_output_dentex107/`：**103 图全量包**（A 的 107 test 图里有 4 张无有效标注），20124 条扰动，
  5 个监测点全✅，单图 108 ms。
- `results/phase1/cv_output_dentex_wide/`：**宽位移包（30%–50%）**，同一批 103 图、`config/perturb_shift_wide.yaml`。
  跨界样本从 0.83% 提到 **26.16%**、可配对 **3388 对**（成功率 92.5%）——这是第二周做 H1 主实验要用的包。

**2026-12-01 深夜更新：开工前复查（v2 门禁）——先读 `docs/开工前复查.md`**

复查发现并当场修掉 5 个 P0，门禁数字因此更新为 **v2 去重版**（旧数据完整保留在 `results/phase1/vlm_output/`）：

| 问题 | 影响 | 处置 |
|---|---|---|
| 68 个"单元"里有 28 个是同牙重复标注 | 分母虚高 70%，配对检验失真 | 按 `(bbox, category)` 去重 → **40 个单元** |
| 33/68 张卡写"根分叉区"却标"根尖周" | B2 的"正确证据"本身矛盾 | 整牙框级标注改用**类别先验**，新增 `position_source` 字段 |
| B1 用的是带红框的叠加图，不是"仅原图" | 违反 C 的规范 | B1 改用无标注原图 |
| "B1 只有 4.4% → 模型不看图"是错误解读 | 图上无牙位编号，任务本身欠定 | 主证据改为 **B3-severe（对侧牙错卡 15/15 全盲从）** |
| E2 有天花板效应（B2 已 97.5%） | "无效应"分不清是几何无关还是天花板 | E2/E3 改为 **2×5 析因 + DIR 主指标** |

v2 结果：B1 **2.5%**、B2 **97.5%**、B3 诱导 **100%**（mild 22/22、severe 15/15）、B4 采纳 **40.5%**；
四组 p95 均 **≤5.3 s**、显存 **2.6 GB**，**时延预算已全部达标**。30 图包重跑后 `validate.py` 5 个监测点仍全 ✅。

另：根目录已清理，逐文件位置见 **`docs/文件清单.md`**（含可删的 14 GB 冗余自测数据）。

**2026-12-01 晚更新：C 的 3B 门禁已跑完（200 条真实推理）**

- 模型：`models/qwen2.5-vl-3b-instruct`（Qwen2.5-VL-3B-Instruct，NF4 4bit，峰值显存 **2.62 GB**，8 GB 卡完全够用）。
- 结果（**v1，68 单元，已被上一节 v2 取代，保留作对照**）：B1 4.4%、B2 98.5%、B3 诱导率 100%；
  McNemar p < 0.0001 → 判定 `pass`，VLM 确实读卡。
- ⚠️ 关键解读：B1 接近随机（1/32），说明模型**几乎不做影像核对、以卡为准**。第二周 H1 若用"是否答对"作指标，
  效应量会接近 1 而失去区分度，应改用**误差方向**（见 `docs/门禁结论_vlm.md` §4）。
- 产物：`results/phase1/vlm_output/`（B1/B2/B3 的 jsonl/csv/summary + 原始回复）、
  `docs/门禁结论_vlm.md`、`docs/C_测速报告.md`（单张均值 6.3 s，p95 4.6–8.5 s）。
- 规划与规范：`docs/PLAN_week1_ABC.md`（三人第一周日程）、`docs/C_操作规范.md`（C 的执行手册）、
  `docs/接口裁决表.md`（A/B/C 12 条字段冲突与裁决）。

## 1. 目录结构

```
F:/dental-vlm-project/
├── code/
│   ├── cv/                     # B 的 CV 流水线（①–⑦）
│   │   ├── detect.py           # ① YOLOv8 批量检测（gt / yolo 双后端）
│   │   ├── lesion_card.py      # ② 病灶卡（纯文本 + JSON，一一对应）
│   │   ├── perturb_translate.py  perturb_scale.py  perturb_mislabel.py   # ③④⑤
│   │   ├── run_phase1_test.py  # ⑥ 一键小样本全流程
│   │   ├── validate.py         # ⑦ 监测点 1–5 自动审计
│   │   └── utils/              # 坐标/IoU/跨界/配对/元数据/可行性/日志
│   ├── vlm/                    # C 的门禁推理与统计
│   │   ├── vlm_gate.py         # B1/B2/B3/B4 推理（含 --mock 自测）
│   │   ├── gate_analysis.py    # 配对分析、McNemar、待核项
│   │   └── make_speed_report.py
│   ├── a/                      # A 的审计与统计脚本（data_audit/ stats/ dev/）
│   └── pipeline/               # 【待建】端到端 pipeline.py + config.json
├── config/                     # paths.yaml / perturb*.yaml / schema_v1.json
├── data/
│   ├── dentex/                 # images(678) annotations manifest.csv raw/(DENTEX 原图)
│   ├── demo/                   # 合成全景片（仅方法学验证）
│   └── source_a/               # A 的中间表 parsed/ splits/
├── models/qwen2.5-vl-3b-instruct/
├── weights/                    # yolov8x.pt / yolov8n.pt
├── tools/                      # 数据转换、渲染、探针（dentex_to_coco / export_abc / ...）
├── docs/                       # 我写的文档；docs/a/ 放 A 的规范与报告
└── results/
    ├── phase1/
    │   ├── cv_output/                # 合成 30 图（方法学验证）
    │   ├── cv_output_dentex/         # 真实 30 图（门禁输入来源）
    │   ├── cv_output_dentex_wide/    # 真实 103 图，30–50% 位移（H1 主实验包）
    │   ├── abc_gate/                 # A 规范 CSV + B1–B4 输入 + overlay
    │   ├── vlm_output/               # B1/B2/B3/B4 推理结果与 summary
    │   ├── yolo_smoke/  _inputs/     # 冒烟与样本 ID 清单
    ├── archive/                      # 被取代的旧包（basis_tw、dentex107）
    └── a/phase1  a/phase2            # A 的统计产物
```

每个实验包的内部结构一致：`detection/ lesion_cards/ perturbations/ logs/`，
单样本扰动的元数据在 `perturbations/<image_id>/<perturb_id>.json`，总表是 `perturbations/metadata_all.csv`。

## 2. 环境

Python 3.13 + 独立 venv（本机无 conda）。**torch 必须装 cu128 轮子**：RTX 5070 是 Blackwell(sm_120)，
`pip install torch` 拿到的 CPU 版 / 旧版会在前向时报 `no kernel image is available`。

```powershell
cd F:\dental-vlm-project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
# ① 非 torch 依赖（国内建议走镜像，约 1 分钟）
.\.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple `
    opencv-python==4.10.0.84 "numpy>=1.26,<3" "pandas>=2.2" "pyyaml>=6.0" "pillow>=10.0"
# ② torch / torchvision（cu128）：wheel 共约 2.9 GB
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --timeout 120 `
    torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
#    pip 若长时间 0 进度（实测本机会卡在 download.pytorch.org 的 302 链上），改用可续传直连：
#    .\.venv\Scripts\python.exe -m pip install .wheels\torch-2.9.0+cu128-cp313-cp313-win_amd64.whl `
#        .wheels\torchvision-0.24.0+cu128-cp313-cp313-win_amd64.whl
# ③ 检测框架（torch 已就位，不会重装）
.\.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ultralytics==8.3.0
```

跑纯合成数据 + `--backend gt` 的流程**不需要** torch（只用 numpy/Pillow/pyyaml），
所以只要 `python`（系统解释器）+ requirements 里的非 torch 部分即可复现本文所有结果。

显存口径：整卡 8151 MiB，规范里的"空闲≥8 GB"物理不可满足，本项目改为 **空闲≥5 GB 放行**
（`config/paths.yaml: min_free_vram_gb`），batch=1、imgsz=1024、half=True；OOM 时按 imgsz 1024→896→768 降档，不改模型结构。

## 3. 一键跑通（合成数据，30 张）

```powershell
cd F:\dental-vlm-project
python tools\make_demo_data.py --images 40 --seed 42      # 首次生成合成数据（已生成可跳过）
python code\cv\run_phase1_test.py --data data\demo --format coco --backend gt
python tools\cross_probe.py                                # 跨界判定机制验证
python tools\render_perturb.py                             # 扰动可视化 -> perturbations/viz/
python tools\render_perturb.py --split --only-cross --out-base results\phase1\cv_output_basis_tw `
  --out results\phase1\cv_output_basis_tw\perturbations\viz_cross   # 跨界证据图（逐样本）
python code\cv\validate.py                                        # 监测点 1–5 审计
```

产物：`results/phase1/cv_output/` 下 30 份检测 JSON、33 张病灶卡、726 条扰动元数据、可行性表、验收报告。

并列方案②（牙位框宽基准，跨界样本可产出，见 §8.1）：

```powershell
python code\cv\run_phase1_test.py --data data\demo --format coco --backend gt `
  --perturb-config config\perturb_basis_tw.yaml --out-base results\phase1\cv_output_basis_tw
python code\cv\validate.py --out-base results\phase1\cv_output_basis_tw
```

## 4. 分步运行

```powershell
# 检测（--backend gt 用标注当检测结果；--backend yolo 走真实推理）
python code\cv\detect.py --data data\demo --format coco --backend gt
python code\cv\detect.py --data F:\dental-vlm-project\data\dentex --format coco --backend yolo --weights weights\yolov8x_dentex.pt

# 病灶卡（读 detection/，写 lesion_cards/）
python code\cv\lesion_card.py --image-ids case001,case002

# 三类扰动（读 detection/，写 perturbations/）
python code\cv\perturb_translate.py --levels 0,5,10,15,20 --directions horizontal,vertical,diagonal_45
python code\cv\perturb_scale.py --ratios 0.8,0.9,1.0,1.1,1.2
python code\cv\perturb_mislabel.py
```

所有脚本都支持 `--image-ids id1,id2` 与 `--limit N`；参数默认值来自 `config/perturb.yaml`，改配置不必改代码。

## 5. 产物一览

| 产物 | 位置 | 说明 |
|---|---|---|
| 单图检测 JSON | `detection/<image_id>.json` | 严格遵循接口规范 v1，字段与 `config/schema_v1.json` 完全一致 |
| 检测汇总表 | `detection/detection_summary.csv` | 每图牙位/病灶数、assigned/uncertain、分段耗时 |
| 病灶卡 JSON | `lesion_cards/json/<image_id>.json` | 程序解析用 |
| 病灶卡文本 | `lesion_cards/text/<image_id>.txt` | 直接拼 prompt 用，与 JSON 一一对应（`validate.py` 逐行比对） |
| 扰动元数据 | `perturbations/metadata_*.csv` + `metadata_all.csv` | 14 个强制字段 + 扩展列，可按 `image_id`/`perturb_type` 筛选 |
| 单扰动样本 | `perturbations/<image_id>/<perturb_id>.json` | 下游按样本读取（bbox 为数组） |
| 可行性判断表 | `perturbations/perturb_feasibility.md` | 数字全部由代码渲染，不手填 |
| 验收报告 | `logs/validation_report.md` | 5 个监测点逐项结论 |
| 异常样本清单 | `logs/exception_samples.csv` | 检测/病灶卡/错配三处的跳过与失败原因，不静默 |
| 运行摘要 | `logs/run_summary.json` | 样本、计数、耗时、指纹、输出版本 |
| 扰动可视化 | `perturbations/viz/<image_id>.png` | 牙位框+原病灶框+扰动框+分界线，人工抽查用 |
| 逐样本证据图 | `--split`（可选 `--only-cross`）→ `perturbations/viz_cross/<image_id>__<type>_<NN>.png` | 一张图只有 1 个扰动框 + 图注（方向/符号/档位/IoU/跨界/截断），审稿与复核用 |
| 方案②并列包 | `results/phase1/cv_output_basis_tw/` | 同结构；990 条元数据、25 个跨界样本，见 §8.1 |
| GPU 冒烟证据 | `results/phase1/yolo_smoke/` | `--backend yolo` 的真实推理 JSON、`detect_run_meta_yolo.json`、日志 |

## 6. 五个监测点

| 监测点 | 结论 | 证据 |
|---|---|---|
| 1 格式合规性 | ✅ | 抽 20/30 张 JSON 走严格白名单校验 0 不合规；33 张卡文本/JSON 逐行比对 0 不一致；置信度均两位小数 |
| 2 扰动功能完整性 | ✅ | 726 行元数据、10164 个必填字段 0 空值；726 条 IoU、226 条跨界标记**独立复算** 0 不一致；跨界探针 44 条，判定与几何预测 16/16 一致、重复判定 100% 一致 |
| 3 性能 | ✅ | 单图检测+扰动 14–28 ms ≤ 500 ms；30 张全程 0.74–1.23 s ≤ 60 s（`--backend gt` 路径，含方案②包 19.2 ms）；`--backend yolo` 实测 32.7 ms/图（yolov8x@1024 fp16，见 6.1 节） |
| 4 可行性阈值 | ❌ / ✅ | 默认 profile：跨界 0 条 → 判定 `fail_no_cross_samples`（设计结论）。方案② profile：跨 25 条、63 对、成功率 100% → `pass`（见 §8.1） |
| 5 可复现性 | ✅ | 固定种子二次运行指纹完全一致（JSON 的 `timing_ms` 为实测耗时，哈希前归零归一化）；附 requirements.txt |

### 6.1 GPU 冒烟（`--backend yolo`，真实推理）

```powershell
# 权重：GitHub 直连不通时用镜像
curl.exe -sL -o weights\yolov8x.pt "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt"

# 真实推理（VRAM 校验、fp16、batch=1）
.\.venv\Scripts\python.exe detect.py --data data\demo --format coco --backend yolo `
    --weights weights\yolov8x.pt --limit 20 --out results\phase1\yolo_smoke\detection
```

实测（RTX 5070 Laptop，8151 MiB）：

| 项 | 值 |
|---|---|
| torch / CUDA | 2.9.0+cu128 / 12.8，`arch_list` 含 `sm_120` |
| 模型与设置 | yolov8x.pt，imgsz 1024、fp16、batch 1、`max_det 300` |
| 单图耗时（含前后处理） | **32.74 ms/图**（20 张均值），p95 见 `detection_summary.csv` |
| 峰值显存（`torch.cuda.max_memory_allocated`） | **0.28 GB** |
| VRAM 校验 | 启动时报 `total=7.96GB free=6.75GB threshold=5.0GB`，通过 |
| 未知类别处理 | COCO 类名（`refrigerator`/`tv`/`stop sign`/`person`/`airplane`）全部计入 `unknown_yolo_classes`，JSON 仍 0 不合规 |

> COCO 权重不含"牙齿/根尖周病灶"类别，所以这次冒烟**只证明推理链路与 GPU 适配正确**，检测框数为 0 是预期结果；
> 换成牙科权重后 `_classify()` 才会把类别名映射成 FDI 牙位与病灶类别（见第 9 节）。
> 换权重的判定标准只有一条：**类别名写 FDI 两位数码**或 `periapical_radiolucency` 等已知病灶别名，否则一律进未知类别清单。

## 7. 扰动与元数据规则（实现口径）

- **平移**：5 档 × 3 方向 = 15 个参数编号，偏移量以**病灶框宽**为基准；越界自动截断并记 `edge_clip=true` + `edge_clip_sides`。
- **缩放**：绕病灶框中心等比例缩放，记录 `area_ratio`、IoU、中心偏移（缩放的 `center_offset_px` 恒为 0，因为锚点在中心）。
- **文本错配**：只改病灶卡里的 FDI 牙位，不动图与框。轻度=同象限 FDI 邻牙，重度=优先跨中线镜像（如 36→46）。
- **跨界判定**：分界线 = 相邻两牙牙位框中心的竖直中线（`x = sep_x`；真实牙间隙时取间隙中点）。
  病灶框中心**符号翻转**才算跨界，贴线不算；仅水平/斜向平移计算，垂直平移/缩放/文本错配一律 `n/a`。
  > 规范原文"垂直中线（全景片上下方向）"按笔误处理：全景片的牙位邻接沿水平方向排列，分界线必须是**竖直**的，
  > 否则"36→37"这类错配在几何上无从定义。
- **不适用值**：用 `n/a` 而不是空字符串，保证"字段完整率 100%"与"无空值"同时成立。

## 8. 核心结论：边界跨越在规范参数下不可行

| 指标 | 数值 |
|---|---|
| 已配对病灶中心到最近分界线的距离 | p10 22.95 px / p50 118.35 px / p90 233.29 px |
| 病灶框宽（均值） | 60.8 px → 20% 档位仅约 12 px 位移 |
| 首次跨界所需偏移（以病灶框宽为基准） | 最小 **25.45%** / 中位 200% |
| 规范档位（≤20%）内跨界样本 | **0 / 495 条平移样本** |

结论：**量纲不匹配** —— 偏移量以病灶框宽为尺度（≤20% ≈ 十几像素），分界线距离以牙位框宽为尺度（数十至数百像素）。
更麻烦的是：病灶中心贴近分界线时，通常同时与两侧牙位框重叠相近，会被配对规则判 `uncertain` 而不参与扰动，
进一步压缩了可用样本。

**降级建议（按代价从低到高，详见 `perturb_feasibility.md`）**

1. 保留**文本牙位错配**作为 H1 主证据（产量稳定，每病灶轻/重各 1 条，本次 66 条）。
2. 把偏移基准从"病灶框宽"改为"**牙位框宽**"的 1–15%：按反事实估算，20% 档可达 21% 病灶跨越最近分界线。
3. 放宽跨界定义（病灶中心移出归属牙位框）或改用**重叠**牙位框定义分界线。
4. 放弃几何跨界对照，改用 `assigned vs uncertain` 分层或"病灶中心归一化位置"作连续变量。

### 8.1 方案②：牙位框宽基准 + 双向平移（已实现，达标）

在不改动冻结包的前提下，另备一份 profile：`config/perturb_basis_tw.yaml`。

```powershell
python code\cv\run_phase1_test.py --data data\demo --format coco --backend gt `
  --perturb-config config\perturb_basis_tw.yaml --out-base results\phase1\cv_output_basis_tw
python code\cv\validate.py --out-base results\phase1\cv_output_basis_tw
```

| 项 | 冻结包（病灶框宽 0–20%） | 方案②（牙位框宽 8–18% + 双向） |
|---|---|---|
| 平移档位 | 0/5/10/15/20% × 3 方向 × 单向 = 15 | 0/8/11/14/18% × 3 方向 × 双向 = 23 |
| 平移样本 | 495 | **759** |
| 跨界 true / false / n-a | 0 / 258 / 237 | **25 / 393 / 341** |
| 跨界占比 | 0.00% | **5.98%** |
| 跨界样本配对 | 0 | **21 个样本 → 63 对，成功率 100%** |
| 可行性判定 | `fail_no_cross_samples` | **`pass`** |
| 元数据行数 | 726 | 990 |

代价与口径（必须写进论文/汇报）：

- 跨界样本天然位于大位移端，`iou_before_after` 落在 **0.15–0.45**；非跨界对照覆盖 0.45–0.95。**对照必须按 IoU 分桶匹配**，
  不能用"全库随机对照"，否则混淆了"IoU 效应"与"跨界效应"。
- 该 profile 的 `feasibility.iou_min` 显式放宽到 0.15（默认 0.50），这是**有意为之的准入带**，不是放宽判定标准。
- 冻结包仍是默认 profile（15 档、param 01–15、726 行），回归指纹与改动前逐字节一致；方案② 的 param 16–30 仅在该包内出现。

## 9. 换成真实数据

```powershell
# COCO JSON（DENTEX 的 quadrant/enumeration/diagnosis 标注需先转成"牙位框 + 病灶框"两张表）
python code\cv\run_phase1_test.py --data F:\dental-vlm-project\data\dentex --format coco --backend gt
# YOLO TXT（ultralytics 格式，classes.txt 里类别名必须是 FDI 两位数码或病灶类别名）
python code\cv\run_phase1_test.py --data F:\dental-vlm-project\data\dentex_yolo --format yolo --backend yolo `
    --weights F:\dental-vlm-project\weights\yolov8x_dentex.pt
```

接入要求：
- **牙位类别名用 FDI 两位数码**（36/37…），**病灶类别名**用 `periapical_radiolucency`（或 `caries`/`deep_caries`，加进 `compute_lesion_names` 或配置 `lesion_categories`）。
- COCO 走 `annotations/instances.json`，YOLO 走 `labels/*.txt` + `classes.txt`；图像与标注同名即可。
- `--backend yolo` 时 `detector` 字段会写真实权重名与 imgsz，`timing_ms` 为实测值。

## 10. 复现性

- 种子固定（`config/paths.yaml: seed=42`），样本抽样用 `random.Random(seed).sample` 且按 image_id 排序。
- CSV 行排序、浮点格式（4 位小数去尾零）全部确定；不写墙钟时间戳进内容文件。
- `run_phase1_test.py` 对检测 JSON / 病灶卡 JSON / 三张元数据表 / 可行性表做 SHA-256 指纹，
  与上次运行比对并写入 `logs/run_summary.json:determinism`；JSON 里 `timing_ms` 属实测耗时，哈希前归零。
- 重跑不会追加脏数据：`purge_outputs()` 先清空检测/卡/扰动输出与 `detect_errors.jsonl`。

## 11. 排错

| 现象 | 处理 |
|---|---|
| `CUDA out of memory` | 降 `imgsz` 1024→896→768（`config/paths.yaml: imgsz_fallback`），batch 固定 1；**不要**改模型结构 |
| `no kernel image is available` | torch 不是 cu128 轮子，按第 2 节重装 |
| `Invalid CUDA 'device=0' requested` | 装到了 CPU 版 torch（`torch.__version__` 末尾是 `+cpu`），或机器无 GPU：重装 cu128 版，或临时加 `--device cpu` |
| `pip install ultralytics==8.3.0` 报 `metadata-generation-failed` | 8.3.0 钉 `numpy<2.0.0`，py3.13 无该轮子；改用 `ultralytics==8.3.253`（见 requirements.txt 注释） |
| 权重下载卡住 | GitHub 直连不通，用 `https://ghfast.top/https://github.com/...` 代理，或手动放 `weights/` 下 |
| GPU 利用率 <10% | 检查 `torch.cuda.is_available()`、模型 `.to('cuda')`、`imgsz` 过小/数据加载阻塞（本流水线单图推理，利用率波动正常） |
| 标注解析失败 | 看 `logs/detect_errors.jsonl` / `logs/exception_samples.csv`，内含 image_id 与原因；不静默跳过 |
| `KeyError: 元数据缺失字段` | `utils/metadata.py:COLUMNS` 与 `build_row()` 调用不一致，改调用处补齐 |
| JSON 校验不过 | 看 `logs/detection_summary.csv` 的 `schema_errors` 列，字段白名单在 `config/schema_v1.json` |

## 12. 下一步

- **第二周实验**（E1–E4：几何剂量 / 交互 / 盲测）见 [docs/PLAN_week2.md](docs/PLAN_week2.md)。
- **端到端 pipeline**（单图 → 检测 → 卡 → 扰动 → VLM）的提示词评审与执行计划见
  [docs/整合提示词评审与执行计划.md](docs/整合提示词评审与执行计划.md)，代码落点 `code/pipeline/`。
- 拿到牙科权重后，把 `weights/yolov8x.pt`（COCO）换成牙科权重，跑 `--backend yolo` 复测第 6 节全部指标。
- 论文图建议：原图-扰动图并排 + 病灶放大插图；现有 `perturbations/viz/` 只是线框叠加。

---

## 13. 第四周最终交付入口（2026-12-15）

第四周全部提交材料在 `final/`，从 `final/README.md` 进入：

- 最终研究报告：`final/report/最终研究报告.docx`（源 `最终研究报告.md`，数字唯一源 `final/report/metrics.json`）
- 答辩：`final/ppt/答辩PPT.pptx`（10 页）+ `答辩大纲.md` + `讲稿_5min.md` + `答辩备问.md`
- 代码包：`final/code/`（源码 + tools + config + 微调检测器权重 + `README.md`/`复现说明.md`/`requirements.txt`/`LICENSE_NOTE.md`）
- 结果索引：`final/data_index/结果文件索引.md` 与 `results_index.csv`（51 条，全部校验存在）
- 验收与终评：`final/验收/4.1_批判性验收报告.md`、`final/验收/项目终评.md`

生成命令：`tools/collect_metrics.py` → `tools/make_figures.py` → `tools/make_ppt.py` → `tools/md_to_docx.py` → `tools/make_data_index.py`。

---

## 14. 读片学习包与初学者盲评（2026-12-15 新增）

给初学者读者的全景片读片学习包在 `education/`，从 `education/00_从这里开始_学习路线.md` 进入：

- **单文件完整手册（只给组员这一个 Word 即可）**：`education/全景片读片学习手册.docx`（168 页 / 50 MB，由 `tools/make_member_manual.py` 生成）。内含：读片教程+速查卡+术语表+文献依据核验；20 张练习图与答案（每图下方带 7 列填写表）；105 张盲评图（3 组 × 35，每图下方带填写表）；盲评规则与“怎么填”说明；不含 `_key` 答案。
- 教程 `01_全景片读片入门.md` + 一页速查卡 `02_根尖周透射影判读卡.md` + 术语表 `04_术语表_中英对照.md`
- 20 张带答案练习：`education/练习包/`
- 正式盲评操作手册 `03_盲评任务操作手册.md`、回收后怎么算分 `05_检验流程_你读完以后怎么算分.md`
- 开放获取教材/综述 PDF 8 份（USP 葡语教材、Springer 系统综述、MDPI 综述、SLAJOL 综述、2 篇 IntechOpen 章节、DENTEX 原始论文、STARD 2015）及来源许可：`education/教材资料/`、`education/来源与许可.md`
- 知识出处核验：`education/文献依据核验.md`（读片知识逐条配 文件+页码+原文摘录；盲评规格标明为项目自定研究设计，方法学依据为 STARD 2015 / Cohen 1960）
- 组员说明：`education/给组员_先读这个.md`
- 可发送压缩包：`education/全景片读片学习包.zip`（学习包+练习包+8 份 PDF+核验表，61 条目 / 96.2 MB）、`education/组员学习与盲评包.zip`（学习包 + 盲评 105 图/3 张评价表/双盲说明，171 条目 / 131.2 MB，**不含 `_key` 答案**）
- 盲评材料：`results/phase3/blind_review/`（105 张，3 组 × 35 张，含 5 对重复图；`_key/` 为答案，阅片期间禁止打开）
- 回收评分：`python tools/analyze_blind_review.py --r1 组1.xlsx 组2.xlsx 组3.xlsx [--r2 ...]`，结果写入 `results/phase3/blind_review/analysis/`

注意：初学者读者结果只用于方法学检验/人机比对，不能替代专业牙医金标准，也不能用于临床诊断。


---

## 15. 交接包给下一个模型（2026-12-20）

- `handoff_2026-12-20/`：交接目录；`handoff_2026-12-20.zip` 为同内容压缩包（含 `08_材料清单.csv`，sha256）。
- 必读顺序：`00_给下一个模型_必读.md` → `01_工作图谱.md` → `02_工作进程核对与核验清单.md`（人工核验 H1–H10 / 模型核验 M1–M12）→ `03_下一步工作计划.md` → `04_方向性文件_研究定位与边界.md` → `07_给新模型_操作手册_复现与验证.md`。
- `05_初稿_论文_【初稿未定稿】_2026-12-20.md/.docx`、`06_初稿_答辩PPT_【初稿未定稿】_2026-12-20.pptx` 为**初稿**（已加"初稿（未定稿）"标记，勿直接定稿提交）。
- 附件：过程文档 37 篇、代码包（final/code）、关键结果表、验收与索引、环境与工具。
- 状态变更（2026-12-20 用户决定）：人工盲评 105 张**取消**（不再回收）；读片学习包**搁置**（`education/` 仅留档）；后续核查由下一个模型 + 组员人工完成。
- 已知 6 处待改文字（D1–D6；如论文摘要"591 条 H2 测试"应为 740、"3 单元"应为 191 单元、盲评表述改为"未实施（已取消）"）见 `handoff_2026-12-20/02_工作进程核对与核验清单.md` §D；**改完源再重生成**。

---

## 16. 课堂演示 UI 与文献对比（2026-12-28）

- **UI（Streamlit）**：`demo_ui/app.py`；启动：`.venv\Scripts\python.exe -m streamlit run demo_ui/app.py --server.port 8501`，浏览器打开 http://localhost:8501 。
  说明与 2–3 分钟讲稿：`demo_ui/README_演示说明.md`。界面回放 `results/phase2/single_test/` 的真实运行输出（含 train_162 错卡→VLM 跟随卡片的案例），不现场加载 3B 模型。
- **文献对比与进步性说明**：`final/report/与文献对比_进步性说明.md`（同名 `.docx` 已生成）。
  最直白的结论：检测器 val mAP50 **0.200**，低于文献 YOLOv11m 迁移学习 0.557 [20]；**不是 SOTA**。我们的增量是机制证据（文本错卡 DIR=1.0、H1 几何跨界阴性）、评测严谨性（双口径上界 0.35、泄漏审计与盲化重评）与端到端可复现工程（9.1 s/图、2.6 GB）。
- `requirements.txt` 追加 `streamlit==1.69.0`（仅 UI 需要）。

---

## 17. 课堂演示可运行包与教师讲稿（2026-12-28）

- **便携演示包**：`demo_portable/`；压缩包 `课堂演示_可运行包.zip`（约 11.2 MB，44 条目，含 5 个回放案例、metrics.json、`run_demo.bat`、`README_使用说明.md`；2026-12-29 R2 后已重打包）。
  另一台电脑只需装 Python 3.10–3.13：双击 `run_demo.bat`，首次联网自动 `pip install streamlit pandas` 后启动，**不需要 GPU、模型权重或联网推理**（界面是已保存真实运行输出的回放）。
- **教师汇报讲稿（医工交叉版）**：`docs/教师汇报讲稿_医工交叉版.md` + 同名 `.docx`（约 10 分钟含口径说明、数字、Q&A、3 分钟精简版、现场演示脚本）。讲稿副本也放进演示包 `docs/`。
- 构建脚本：`tools/build_demo_portable.py`、`tools/build_demo_zip.py`（改案例或指标后重跑即可）。

---

## 18. R2 显著性冲刺（2026-12-28/29）

- 报告：`docs/R2_优化成果报告.md`（副本 `final/report/R2_优化成果报告.md` + `.docx`）；汇总唯一数字源 `results/phase3/r2_metrics.json`，已并入 `final/report/metrics.json → r2`。
- A 根尖周 ROI 二阶段：test ROI AUROC **0.9210**（CI [0.830, 0.981]）、AP 0.6481；部署口径根尖周类别召回 0/28 → **8/28**（未达预注册 10/28；定位上限 10/28）；总体联合 48.52% → 49.07%（+0.55 pp，CI 跨 0）。
- B VLM token 置信度 → H2：G5_tok_rf 复核后错误率 **20.10%（相对降 24.1%）**、AUROC **0.6608**（过 ≥20%/≥0.65 门槛）；G5_tok_lr 21.28%（19.6%）、AUROC 0.6387（未过）；R1 冻结 G5_blind_lr 22.64%（14.5%）、AUROC 0.5909。消融显示 token 特征在无卡/有卡两路都提升。
- C YOLOv8s noflip：val mAP50 **0.3902** / test **0.3208**（R1 YOLOv8n test 0.1860，+72%；test 未达 0.35 门槛）；`models/runs_ablation/yolov8s_noflip_seed2026/`。
- D 自然跨界冲突臂（72 单元，最小跨界剂量图）：错卡跟卡率 **95.83%**、FDI 正确率 1.39%；无卡 FDI 正确率 20.83%；正确卡基线（n=66）98.48%——机制补强（文本主导），不是 H1 翻案。
- 脚本：`tools/make_roi_dataset.py`、`train_roi.py`、`roi_integrate_eval.py`、`vlm_logprob.py`、`analyze_h2_r2.py`、`train_yolov8s_noflip.py`、`eval_yolov8s.py`、`d1_conflict.py`、`collect_r2_metrics.py`、`merge_r2_metrics.py`。
- 已同步更新：`demo_ui/app.py`（R2 块）、`demo_portable/` 与 `课堂演示_可运行包.zip`、`final/report/最终研究报告.md/.docx`、`final/report/与文献对比_进步性说明.md/.docx`、`final/ppt/答辩PPT.pptx`（11 页新增 R2 页）、`final/ppt/{讲稿_5min,答辩大纲,答辩备问}.md`。

---

## 19. 课堂实时演示 UI、含链接 PPT 与汇报包（2026-12-29）

- **实时 UI（非回放）**：`demo_live/app.py`；双击根目录 `启动演示_实时推理.bat`，或 `.venv\Scripts\streamlit.exe run demo_live\app.py --server.port 8502`；打开 http://localhost:8502 。
  真实链路：YOLOv8s（noflip，conf 0.05）→ ROI ResNet18 复核（阈值 0.1）→ guarded 配对 → 固定模板病灶卡 → 平移/缩放/错配扰动 → Qwen2.5-VL-3B（4bit，本地 `models/qwen2.5-vl-3b-instruct`）→ 解析 JSON + 元数据。说明：`demo_live/README_现场演示.md`。
  已用 Streamlit AppTest 验证整条交互链（检测→选 periapical_lesion·37→平移 10%→生成+VLM，无异常）；首次加载 VLM 约 15–20 s、显存约 2.7 GB。
- **含 UI 链接的 PPT**：`final/ppt/答辩PPT_含UI链接.pptx`（13 页；第 1 页与第 11 页含 `http://localhost:8502` 超链接；第 10 页为 R2b 负结果，第 11 页为现场演示页）。生成脚本 `tools/make_ppt_live.py`。
- **13 分钟讲稿（零基础版，先现场运行再讲 PPT）**：`docs/讲稿_课堂汇报_13分钟_含UI演示_零基础版.md` + `.docx`（约 13 分钟，先演示 UI 操作与背后逻辑，再回到第 2 页讲完 PPT；含 10 分钟压缩方案、QA 口径。注意：`讲稿_课堂汇报_13分钟_含UI演示.docx` 旧二进制仍被 WPS 占用，内容为旧版，请使用 `_零基础版`；旧 `docs/教师汇报讲稿_医工交叉版.md` 已过时）。
- **课堂汇报包**：`课堂汇报包_2026-12-29/`（含最新 PPT、讲稿、实时 UI 代码与启动器、回放兜底包、报告、metrics/图表/负结果记录、答辩备问；README：`00_先看这里_课堂汇报包说明.md`）；zip `课堂汇报包_2026-12-29.zip`（23 条目 / 12.1 MB）；构建脚本 `tools/build_class_package.py`。
- **R2b 负结果记录**：`docs/R2b_追加优化尝试_负结果记录.md`（ROI v3 val 0.9167/0.6026 低于冻结 0.9467/0.6327，未替换未测 test；B v3 `G5_v3_lr` 0.6322/19.01%、集成 0.6488/20.92%，均低于冻结 G5_tok_rf 0.6608/24.1%）。
