# B同学｜CV 流水线与扰动原型 — 实施方案（待审核）

> 状态：**方案待审**，未创建任何代码。审核通过后按 §7 里程碑执行。
> 生成时间：2026-11-29

---

## 0. 现状勘察结论（全部为本机实测，非假设）

| 项 | 实测结果 | 影响 |
|---|---|---|
| 工作区内容 | `F:\dental-vlm-project\` 仅 `.memsearch\`、`bc.tgz`（billion-context 安装包，与本任务无关） | **项目为空**，从零搭建 |
| 数据集 | F 盘全盘（深度 3）未发现 DENTEX/PanoraDent 任何标注或图像 | 任务 1.1、5.1 无输入 |
| 模型权重 | 未发现任何 `.pt` 牙科权重 | 任务 1.2 无输入 |
| 《JSON接口规范v1》 | 工作区无此文件，提示词未附字段表 | 任务 1.4 无契约可依 |
| Python | 3.13.15（`C:\Users\lenovo\...\Python313`），**无 conda**（`conda` 不在 PATH） | 提示词要求的 `dental-vlm` conda 环境不存在 |
| 已装包 | numpy / pandas / pyyaml / pillow / openpyxl 有；**torch、ultralytics、opencv 全无** | 需新建环境 |
| GPU | RTX 5070 Laptop，显存 **8151 MiB 总量**，当前占用 2249 MiB（Edge + LockApp），空闲 ≈ 5.9 GB | 见冲突 C2 |
| 驱动 | 582.05 / CUDA 13.0 | 支持 cu128 轮子 |
| 磁盘 | F: 空闲 181 GB | 足够 |
| 网络 | pypi 可达（HTTP 200） | 可安装依赖 |

### 硬冲突（必须裁决，否则无法开工）

- **C1 版本冲突（阻断级）**：`torch==2.4.0` 只有 cp38–cp312 轮子，**Python 3.13 装不上**；更关键的是 RTX 5070 为 Blackwell 架构（sm_120），torch 2.4（cu118/cu121/cu124）**不含 sm_120 内核，GPU 上前向会报 `no kernel image is available`**。→ 必须 `torch>=2.7.0+cu128`（建议 2.9.x）配套 `ultralytics` 8.3.x 最新补丁版，或退回 Python 3.12 + torch 2.7。
- **C2 显存门槛不成立**：整卡 8 GB，规则要求"空闲 ≥8GB"。任何时刻都不可能满足 → 建议改为 **空闲 ≥5 GB 即放行**，固定 `batch=1`、`imgsz=1024`、`half=True`（YOLOv8x 该配置峰值约 2.5–3.5 GB，留出余量）。
- **C3 检测能力缺口（最大科学风险）**：COCO 预训练的 `yolov8x.pt` **没有"牙齿"与"根尖周病灶"类别**，直接推理只会输出 person/car 之类。真实产出 FDI 牙位框与病灶框，必须有 DENTEX 训练权重（或自训练）。在权重到位前，检测层只能跑 **GT-oracle 后端**（读标注当检测结果），否则任务 5 的统计结论没有意义。

### 软冲突（需确认口径）

- **C4 分界线定义有歧义**：原文"相邻两颗牙的牙位框的垂直中线（全景片上下方向）"。全景片中相邻牙是**左右**排列，分隔线应是**竖直直线**；"上下方向"疑为笔误。本方案按几何定义实现（§5），并单列该字段的复现用例。
- **C5 尺寸描述口径**：全景片无 px/mm 标定（DENTEX 不提供），直接写 mm 是伪精度。
- **C6 0.5 s/图**：可达成但需实测（预期 检测 80–150 ms + 预处理 30–60 ms + 扰动与落盘 100–200 ms）。

---

## 1. 目录结构

```
F:\dental-vlm-project\
├─ docs\
│  ├─ PLAN.md                     # 本文档
│  ├─ JSON_SCHEMA_v1.md           # 接口规范 v1（字段定义/示例/校验规则）
│  └─ INTERFACE.md                # 《CV模块接口说明文档》交付给 A、C 同学
├─ config\
│  ├─ paths.yaml                  # 全部路径集中配置（F 盘，无系统盘临时目录）
│  ├─ perturb.yaml                # 扰动档位、配对阈值、种子、方向表
│  └─ schema_v1.json              # 机器可读字段白名单（严格校验用）
├─ utils\                         # 公共函数（提示词指定目录名）
│  ├─ __init__.py
│  ├─ config.py                   # 读 yaml、建目录、seed、显存预检
│  ├─ geometry.py                 # xyxy/xywh 互转、clip、IoU、中心偏移、绕中心缩放
│  ├─ iodata.py                   # COCO JSON / YOLO TXT → 统一内部格式 + 失败清单
│  ├─ toothfdi.py                 # FDI 编号、象限、邻牙表、跨象限距离
│  ├─ pairing.py                  # 病灶→牙位配对（距离+重叠打分，uncertain 判定）
│  ├─ boundary.py                 # 邻牙分界线、cross_boundary 判定
│  ├─ schema.py                   # JSON v1 构造/严格校验（禁多禁少）
│  ├─ detector.py                 # 检测后端抽象：yolo | gt(oracle)
│  ├─ metadata.py                 # perturb_id、元数据行、确定性 CSV 汇总
│  ├─ validate.py                 # 监测点 1/2/5 自检（抽样 20 条、复现性 diff）
│  └─ logging_utils.py            # 分级日志、异常样本清单（jsonl）
├─ tools\
│  └─ make_demo_data.py           # 合成全景片 + COCO 标注（仅为跑通流水线，见 §5.4）
├─ detect.py                      # ① 批量检测
├─ lesion_card.py                 # ② 病灶卡
├─ perturb_translate.py           # ③ 平移
├─ perturb_scale.py               # ④ 缩放
├─ perturb_mislabel.py            # ⑤ 牙位错配
├─ run_phase1_test.py             # ⑥ 30 例一键全流程
├─ requirements.txt
├─ README.md                      # 运行说明（环境、命令、产物位置、排错）
└─ results\phase1\cv_output\{detection,perturbations,lesion_cards,logs}\
```

**设计原则**：7 个脚本=薄 CLI 壳（`main()` + argparse），全部逻辑在 `utils\`；`run_phase1_test.py` **直接 import 函数**串流程（不重复加载权重），保证单图耗时达标；每个脚本仍可独立 `python code\cv\detect.py --config ...` 运行。

---

## 2. 数据契约（统一内部格式）

### 2.1 内部对象（内存态，dataclass）

```
ToothBox(tooth_id:"36", bbox:[x1,y1,x2,y2], confidence:float, source:"gt"|"det")
LesionBox(lesion_id:"L1", category:"periapical_radiolucency", bbox, confidence, tooth_id:str|None, pairing_status:"assigned"|"uncertain")
ImageRecord(image_id, width, height, path, teeth:[ToothBox], lesions:[LesionBox], parse_errors:[...])
```

### 2.2 单图检测 JSON —— v1 草案（**需你确认或替换为小组正式版**）

```json
{
  "schema_version": "v1",
  "image_id": "case001",
  "image_path": "F:/dental-vlm-project/data/images/case001.png",
  "image_size": {"width": 2990, "height": 1495},
  "detector": {"backend": "yolo", "weights": "yolov8x-dentex.pt", "imgsz": 1024, "conf": 0.25},
  "teeth":   [{"tooth_id": "36", "bbox": [1012, 630, 1180, 902], "confidence": 0.94}],
  "lesions": [{"lesion_id": "L1", "category": "periapical_radiolucency",
               "bbox": [1050, 860, 1120, 940], "confidence": 0.81,
               "tooth_id": "36", "pairing_status": "assigned",
               "distance_px": 41.2, "overlap_ratio": 0.37}],
  "timing_ms": {"preprocess": 42.1, "inference": 96.3, "total": 168.5}
}
```

- 字段白名单写进 `config/schema_v1.json`，`utils/schema.py` 做 **集合相等**校验（多一个字段=不合格），监测点 1 就是调用它。
- `teeth[].tooth_id` 必须是合法 FDI 两位数；无牙位标签的检测框丢弃并计入异常清单（不静默）。
- 病灶 `tooth_id` 为 `null` ⇔ `pairing_status="uncertain"`，两者强一致（校验器会断言）。
- `timing_ms` 属性能诊断，若小组规范不许，删除即可（此处等你确认）。

### 2.3 病灶卡（文本 / JSON 一一对应）

文本版（固定模板，供 prompt 拼接）：

```
[病灶卡] image_id=case001 lesion_id=L1
牙位: 36
类别: 根尖周透射影
置信度: 0.81
位置: 根尖区
尺寸: 宽约 70 px(≈0.42×牙宽), 高约 80 px(≈0.32×牙长)
```

JSON 版字段严格等于：`image_id, lesion_id, tooth_id, category, confidence, position, size_px{w,h}, size_ratio{tooth_w, tooth_h}`。`confidence` 一律 `round(x,2)` 且以**格式化字符串**输出（避免 0.8 vs 0.80 的不一致）；`position` 枚举仅 `根尖区|根分叉区|冠部`，映射规则写进 INTERFACE.md：

> 以牙位框长轴（垂直）三等分：冠部 = 上 1/3；中 1/3 且为磨牙（FDI 个位 ∈ 6,7,8）→ 根分叉区；其余 → 根尖区。

---

## 3. 模块设计与 CLI

| 脚本 | 输入 | 输出 | 关键点 |
|---|---|---|---|
| `detect.py` | `--data-root`（含 images/ 与 annotations/）、`--backend yolo\|gt`、`--weights` | `detection/{image_id}.json` + `detection/summary.csv`（每图耗时/牙数/病灶数） | 显存预检 → 失败即退出并给建议；OOM 自动 `imgsz` 1024→896→768 降档重试（**不改模型结构**，符合规范 4.1） |
| `lesion_card.py` | `detection/` | `lesion_cards/{image_id}.txt` + `{image_id}.json` | 同时生成，回读校验二者逐字段一致 |
| `perturb_translate.py` | detection JSON | `perturbations/{image_id}/*.json` + 元数据行 | 5 档 × 3 方向 = 15/病灶；越界截断并 `edge_clip=true` |
| `perturb_scale.py` | 同上 | 同上 | 5 档，锚点=框中心，等比 |
| `perturb_mislabel.py` | 同上 | 同上 | 轻/重两档，仅改卡内牙位 |
| `run_phase1_test.py` | `--n 30 --seed 42` | 三大目录 + `metadata_all.csv` + `feasibility.md` + `logs/` | 抽样→检测→配对→三类扰动→统计→判定 |

统一 CLI 约定：`--config config/paths.yaml`、`--limit N`、`--image-id`、`--overwrite`、`--seed`、`--log-level`。

---

## 4. 扰动参数矩阵与元数据

### 4.1 平移编号表（`perturb_param`）

| 编号 | 方向 | 偏移 |
|---|---|---|
| 01–05 | horizontal | 0, 5, 10, 15, 20 % × 病灶框宽 |
| 06–10 | vertical | 同上（**不计** `cross_boundary`，作对照） |
| 11–15 | diagonal_45 | 同上，dx=dy=offset/√2 |

`perturb_id = {image_id}_{lesion_id}_{type}_{param:02d}`，例：`case001_L1_translate_13`。原示例 `case001_translate_03` 缺少 lesion 维度，多病灶图会碰撞，故加 `lesion_id`（**如你要求严格照抄示例，我去掉该段**）。

### 4.2 元数据 CSV 列（前 18 列为提示词强制项，全部非空）

`source_image_id, perturb_id, perturb_type, perturb_param, bbox_original, bbox_perturbed, iou_before_after, center_offset_px, scale_ratio, cross_boundary, edge_clip, original_tooth, perturbed_tooth, detection_confidence` + 扩展列 `lesion_id, lesion_category, translate_direction, translate_offset_pct, area_ratio, boundary_x, neighbor_tooth, mislabel_type, edge_clip_sides, image_width, image_height, run_seed`

- **无空值策略**：不适用处填语义值而非空串 —— `scale_ratio=1.0`（平移行）、`cross_boundary=n/a`（缩放/错配行，因提示词 3.4 明确"不计算"）、`neighbor_tooth=none`。
- **确定性**：CSV **不含任何墙钟时间戳/绝对临时路径**，按 `(image_id, lesion_id, perturb_type, param)` 排序；`run_seed` 固定 42 → 二次运行 `fc /b` 可完全一致（监测点 5）。时间信息只进 `logs/`。
- 嵌套字段 `bbox_*` 在 CSV 内以 `[x1,y1,x2,y2]` 字符串原样保存（与提示词写法一致）。

---

## 5. 关键算法

### 5.1 病灶→牙位配对（`pairing.py`）

1. 候选 = 与病灶框 **IoU>0** 或 **中心距离 ≤ 1.5×牙宽** 的牙位框；
2. 打分 `score = 0.6*overlap_ratio + 0.4*exp(-d/(0.5*tooth_w))`；
3. 取最高分 `s1`，次高 `s2`：
   - `s1 ≥ 0.55` 且 `s1 - s2 ≥ 0.15` → `assigned`；
   - 否则 `uncertain`（`tooth_id=null`），**不强行分配**，并写异常清单（含 s1/s2 便于回溯）。
4. 阈值全部放 `config/perturb.yaml`，便于按真实数据调参后复跑。

### 5.2 邻牙分界线（`boundary.py`，解决 C4）

对已分配牙位 T，取同象限（同 FDI 象限位）+ 水平相邻的牙位 N（左右各查）。分隔线为竖直线：

```
sep_x = (cx(T) + cx(N)) / 2          # 两框中心 x 的中点
若 T、N 水平不重叠 → sep_x = (T.x2 + N.x1)/2   （真实牙间隙中点）
```

`cross_boundary = sign(cx_lesion_before - sep_x) ≠ sign(cx_lesion_after - sep_x)`，且仅当 `|dx|>0` 且存在合法 N 时计算；否则 `n/a`。纯函数、无随机、无浮点累积 → 同一输入必然同标记（监测点 2）。附 6 个手算用例（左右跨界/贴线/垂直不动/无邻牙/uncertain/edge_clip 叠加）做单测。

### 5.3 30 例抽样与可行性判定（监测点 4）

- 抽样：`seed=42` 随机取 30 张，条件 = 至少 1 个 `periapical_radiolucency` 且 `pairing_status=assigned` 且存在水平邻牙（不满足则顺延并把"被排除张数/原因"写进报告）。
- 对每个病灶做全平移扫描，记录 `(iou, cross, offset, boundary_distance)`。
- **配对**：同一病灶内，按 IoU 桶宽 0.05 分桶（0.50–0.95），桶内若同时存在 `cross=true` 与 `cross=false` 样本 → 记 1 个"匹配对"；严格版额外要求两者 `|Δoffset| ≤ 0.05×病灶宽`。
- **成功率** = 有 ≥1 匹配对的病灶数 / 参与判定病灶数；`≥60%` 判可行。
- 报告额外给 **"最小跨界所需偏移/病灶宽"** 分布 —— 这是判断"参数上限 20% 是否本身就是瓶颈"的直接证据（若多数病灶需 >20% 才能跨界，说明不是代码问题而是选样/参数问题，降级建议里要写清）。
- 低于 60% → 输出降级建议：放弃几何跨界，仅保留文本牙位错配（含保留部分的预期样本量与统计功效说明）。

### 5.4 关于"没有数据也能先跑通"（需你批准）

新增 `tools/make_demo_data.py`：生成 30 张合成全景片（牙列弧、牙位框、根尖周暗区）+ COCO 标注，病灶位置按"贴边界/远离边界"两族可控分布。用途**仅限**：验证代码正确性、跑通端到端、产出可行性表的**方法学示范**。所有产物目录带 `SYNTHETIC` 前缀标记，README 与报告首行注明"不可作为论文证据"。真实数据到位后零改动切换（同一套 CLI）。

---

## 6. 与验收监测点的对应

| 监测点 | 落地手段 |
|---|---|
| 1 格式合规 | `utils/schema.py` 集合相等校验 + `utils/validate.py --sample 20` 抽检 + 卡↔JSON 逐字段比对 |
| 2 扰动完整性 | 每类扰动跑通、失败样本进 `logs/errors.jsonl`；元数据非空断言；`boundary.py` 单测 6 例 |
| 3 性能 | `detect.py` 记录 preprocess/inference/total；`run_phase1_test.py` 汇总 P50/P95 与总时长，自动对比 0.5 s / 60 s 阈值并打印 PASS/FAIL |
| 4 可行性 | `feasibility.md` + `feasibility.csv`：匹配对数、成功率、最小跨界偏移分布、降级建议 |
| 5 可复现 | seed 固定、CSV 无时间戳、`validate.py --repeat 2` 做文件级哈希比对；`requirements.txt` + README |

---

## 7. 里程碑与待办（审核通过后按序执行）

| # | 里程碑 | 内容 | 验收 |
|---|---|---|---|
| M0 | 环境骨架 | venv、requirements、config、utils 基础（geometry/config/logging）、目录 | `python -c "import utils"` 通过；GPU 预检脚本打印可用显存与建议档位 |
| M1 | 数据层 | `iodata.py`（COCO+YOLO→内部，失败清单）、`toothfdi.py`、合成数据生成器 | 两种格式解析同一批样本结果一致；坏样本 100% 进清单 |
| M2 | 检测层 | `detector.py`（yolo/gt 双后端）、`detect.py`、`schema.py` | 单图 JSON 通过严格校验；OOM 降档逻辑有日志证据 |
| M3 | 病灶卡 | `lesion_card.py` | 文本↔JSON 一致性自动断言通过 |
| M4 | 扰动三件套 | translate / scale / mislabel + `boundary.py` + `metadata.py` | 三类均 0 崩溃；CSV 100% 非空；边界单测全绿 |
| M5 | 端到端与交付 | `run_phase1_test.py`、`validate.py`、`feasibility.md`、`INTERFACE.md`、`README.md`、`requirements.txt` | 30 例 ≤60 s 跑通；二次运行哈希一致；监测点 1–5 自检表全 PASS |

预估：M0–M2 约 1 轮，M3–M5 约 1–2 轮；合成数据路径可在 M2 后立刻出可看的端到端结果。

---

## 8. 风险清单（按严重度）

| ID | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | 无 DENTEX 牙科权重 → 检测结果不真实 | **H1 结论可能无效** | 双后端 + 报告标注数据来源；加权到位后零改动重跑 |
| R2 | torch/ultralytics 版本冲突 | 装不上/GPU 不可用 | 先做 M0 冒烟：cu128 轮子 + `torch.cuda.is_available()` + 一次 `yolov8x` 前向 |
| R3 | 跨界样本不足（20% 上限 / 病灶离界线远） | 监测点 4 不达标 | 双邻牙双方向扫描 + 最小跨界偏移分析 + 按需扩大档位至 30–40%（**需你同意偏离提示词**） |
| R4 | 8 GB 显存 + 0.5 s 预算 | 性能不达标 | batch=1、fp16、imgsz 1024、预热一次再计时；必要时 896 |
| R5 | 接口规范缺失 | 返工 | 先定 v1 草案并冻结，规范到位后只改 `schema_v1.json` 一处 |

---

## 9. 交付物对照

1. 代码：`detect.py` / `lesion_card.py` / `perturb_translate.py` / `perturb_scale.py` / `perturb_mislabel.py` / `run_phase1_test.py` / `utils\`（+ `tools\make_demo_data.py`、`utils\validate.py`）
2. 30 例结果包：`results\phase1\cv_output\{detection,lesion_cards,perturbations}` + `metadata_all.csv`
3. `docs\FEASIBILITY.md`（可行性判断表）+ `feasibility.csv`
4. `docs\INTERFACE.md`（供 A、C 对接）
5. `results\...\logs\`（运行日志 + `errors.jsonl` 异常清单）
6. `requirements.txt` + `README.md`

---

## 10. 需要你裁决的 4 个问题

1. **JSON v1 字段**：用 §2.2 草案冻结（推荐），还是你贴小组正式规范？
2. **检测后端**：无权重无数据 → 先走"合成数据 + GT-oracle"跑通并出方法学结果（推荐），还是只交代码等数据？
3. **环境**：批准 `torch 2.9+cu128 / ultralytics 8.3.x 最新` + venv（推荐），还是坚持 2.4.0（则只能 CPU、且需 Python 3.12，0.5 s 目标不可达）？
4. **尺寸描述**：相对牙宽/牙长比例 + 像素（推荐，诚实），还是假定 px/mm 折算 mm（需你给标定来源）？
