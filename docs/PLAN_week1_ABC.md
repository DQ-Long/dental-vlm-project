# 第一周整合规划：A（数据/统计）· B（CV/扰动）· C（VLM/方法）

> 版本 v1.0 · 2026-12-01 · 适用：`F:\dental-vlm-project`（三人同一工作区）
> 关联文档：`docs/C_操作规范.md`（C 的执行手册）、`docs/接口裁决表.md`（三方字段冲突与裁决）

---

## 0. 一句话结论

**B 的 CV 流水线已经在 A 的 DENTEX 真实数据上跑通并通过全部 5 个监测点（30 图 / 10890 条扰动），
A 的标注与划分可直接被消费；C 是唯一未启动的一环，且卡在"8GB 显存 vs 提示词要求 20GB"这条硬约束上。
第一周的关键路径 = C 把 Qwen2.5-VL-3B 跑起来并完成 B1/B2/B3 门禁对照，A/B 在 D1–D2 完成接口收口，D6 三端联调。**

三条必须先纠正的认知偏差：

| 编号 | 提示词原文 | 实际情况 | 处理 |
|---|---|---|---|
| E1 | C：显存空闲 **≥20GB** | RTX 5070 Laptop **8GB**（当前空闲 5.9GB） | 改成"关闭浏览器等占用后 ≥5.5GB"，模型降到 3B + 4bit；7B 仅作 stretch |
| E2 | C：模型放 `D:/dental-vlm-project/models/` | 三人数据都在 `F:`，`D:` 为空盘 | 建目录联接 `D:\dental-vlm-project` → `F:\dental-vlm-project`，路径两全 |
| E3 | C：单张 ≤8s、显存峰值 ≤16GB | 8GB 卡上"≤16GB"没有约束力 | 改成"≤8s 且峰值 ≤7GB（不触发 Windows 共享显存）" |

---

## 1. 三方现状盘点

### 1.1 A（已完成第一周的大部分）

| 资产 | 位置 | 关键数字 |
|---|---|---|
| 解析后标注表 | `data/source_a/parsed/{images,annotations}.csv` | 1339 图 / 21624 框；`diagnosis_valid` **3529** 框（DENTEX 主标签） |
| 划分 | `.../data/splits/split.json` | 705 图（disease 子集）→ train 493 / val 105 / test 107，seed 2024 |
| 原始影像 | `.../data/raw/dentex/` | 3654 PNG（4 个子集，**同名不同图**，见 §2.4 坑） |
| 规范 | `.../results/phase1/JSON接口规范v1.md` | bbox `[x,y,w,h]`、类名四选一、VLM 输出七字段 |
| 统计脚本 | `.../code/stats/{run_stats,metrics,bootstrap,mixedlm}.py` | 已能跑合成 dry-run（ABS=0.168、β=0.144, p=0.014） |
| 审查 | `.../results/phase1/{数据可用性审查报告,门禁结论}.md` | 678 图可用 / 0 纯文本 / 27 不可用 |

A 的 `门禁结论.md` 把 GPU 记成 12GB，需按 E1 订正。

### 1.2 B（第一周已完成，且已跑真实数据）

| 资产 | 位置 | 关键数字 |
|---|---|---|
| 六个入口脚本 | `detect.py` / `lesion_card.py` / `perturb_{translate,scale,mislabel}.py` / `run_phase1_test.py` | 一条命令跑完 30 例 |
| 审计 | `validate.py` | 5 个监测点独立复算，退出码 0/1 |
| 公共库 | `utils/`（14 个模块） | 坐标/IoU/配对/跨界/元数据/可行性 |
| 工具 | `tools/{dentex_to_coco,export_abc,cross_probe,render_perturb,plan_estimate,make_demo_data}.py` | 真数据接入、A 规范导出、机制探针、证据图 |
| 冻结包（合成） | `results/phase1/cv_output/` | 726 行 / 跨界 0 / 判定 fail_no_cross_samples |
| 方案②（合成） | `results/phase1/cv_output_basis_tw/` | 990 行 / 跨界 25 / 63 对 / 100% 成功率 |
| **真实数据包** | `results/phase1/cv_output_dentex/` | **30 图 / 10890 行 / 跨界 9 → 27 对 / 5 个监测点全 ✅** |
| **给 C 的输入包** | `results/phase1/abc_gate/` | 68 个病灶单元 × B1/B2/B3 = **200 条** + 68 张 overlay + 三份 prompt 模板 |

### 1.3 C（零起点）

- 环境：`F:\dental-vlm-project\.venv` 已有 `torch 2.9.0+cu128`（`sm_120` 已编入，实测可用），**缺** `transformers / accelerate / bitsandbytes / qwen-vl-utils`。
- 模型：`models/` 为空，需下载 3B（bf16 6.2GB / 4bit 2.3GB）。
- 网络实测：`modelscope.cn` 1.0s、`hf-mirror.com` 1.24s 可达；`download.pytorch.org` 可用但有断流史，下载需带 `-C -` 与限速重试。

---

## 2. 数据流与文件契约

### 2.1 主链路

```
A: DENTEX 原始 → parsed/*.csv → split.json
        │
        └─(B: tools/dentex_to_coco.py, 按 sha256 精确取图)→ data/dentex/{images,annotations/dentex_all.json,manifest.csv}
                    │
B: detect.py → detection/<image_id>.json ──┐
B: lesion_card.py → lesion_cards/{json,text}/ ├─→ B: perturb_*.py → perturbations/metadata_all.csv
B: run_phase1_test.py 一键串起上述 + feasibility.md + logs/
                    │
B: tools/export_abc.py → abc_gate/{perturb_meta.csv, vlm_input.jsonl, overlay/, prompts/}
                    │
C: vlm_gate.py → vlm_output/{B1,B2,B3}/*.jsonl（含 raw_output 全量）
                    │
A: code/stats ↔ vlm_output + perturb_meta.csv → 主分析（ABS / McNemar / mixedlm）
```

### 2.2 谁生产、谁消费

| 文件 | 生产者 | 消费者 | 契约 |
|---|---|---|---|
| `data/dentex/annotations/dentex_all.json` | B（从 A 的表转换） | B | COCO 标准；牙位框与病灶框同坐标（整牙框级） |
| `detection/<image_id>.json` | B | B、A（可选） | 《JSON接口规范v1》+ 扩展 `timing_ms` |
| `lesion_cards/{json,text}/<image_id>` | B | C | 文本卡唯一模板，text↔json 一一对应 |
| `perturbations/metadata_all.csv` | B | A | 14 强制列 + 扩展列 |
| `abc_gate/perturb_meta.csv` | B | A | A 的 §3 列名（15 列）+ B 原始列（`b_` 前缀，15 列） |
| `abc_gate/vlm_input.jsonl` | B | C | 每行一个 (图, 病灶, 组) 任务 |
| `vlm_output/*.jsonl` | C | A、B | 每行含 `raw_output`（禁止只存准确率） |
| `results/phase3/*.csv` | A | 全体 | 主指标/分层/模型 |

### 2.3 C 的输入就是 B 的这 200 条

`abc_gate/vlm_input.jsonl` 每行字段：

```json
{"task_id":"train_162__L2__B3","group":"B3","image_id":"train_162","lesion_id":"L2",
 "image_path":"results/phase1/abc_gate/overlay/train_162__L2.png",
 "card_text":"[病灶卡] ... 牙位: 36 ...","prompt_template":"prompts/B3.txt",
 "gt_fdi":"38","gt_class":"periapical_lesion","gt_position":"furcation",
 "wrong_fdi":"36","wrong_type":"severe","perturb_seed":"42"}
```

- 三组**共用同一张 overlay**（红框标病灶、蓝框标牙位），唯一差别是 `card_text`：B1 空、B2 正确、B3 错误。
- 68 个单元里 4 个没有相邻牙（`mislabel` 生成不了），所以 B3 只有 64 条 → **B1/B2/B3 = 68/68/64**。
- 错配类型：轻度（邻牙 37↔38）/ 重度（跨牙位 36↔38），B3 优先取轻度，`wrong_type` 字段标注。

### 2.4 三个已经踩过的坑（写进契约，别再踩）

1. **DENTEX 同名不同图**：`train_39.png` 在 `quadrant/`、`quadrant-enumeration-disease/`、`unlabelled/` 下是**三张不同的片子**（sha256 全不同）。按文件名索引会张冠李戴 → `tools/dentex_to_coco.py` 必须按 `images.csv` 里的 `sha256` 精确挑图，硬链接成 `<image_id>.png`。
2. **整牙框级标注的退化**：DENTEX 的"病灶框"= 该牙的整牙框，因此 B 的病灶卡里 `位置` 恒为框中心（磨牙→根分叉区）、`尺寸占比` 恒为 100%。这不是 bug，但**不能**当作"病灶相对牙位位置"的证据；C 的 prompt 不能诱导模型去信这两个字段（见 §6 用例）。
3. **文本错配需要 ≥2 颗已标注牙**：单牙图无法生成错配样本（首轮 152/738 条被跳过）。A 做分层时要把"可错配"作为一层。

---

## 3. 接口裁决（摘要）

完整 12 条见 `docs/接口裁决表.md`。影响第一周三方动作的只有 4 条：

| # | 冲突 | 裁决 | 谁改 |
|---|---|---|---|
| J1 | bbox：A 要 `[x,y,w,h]`，B 内部 `[x1,y1,x2,y2]` | 内部不动，导出层转换（`abc_gate/perturb_meta.csv` 已是 xywh） | B（已完成） |
| J2 | `perturb_type`：A 写 `text_mismatch`，B 写 `mislabel` | 对外一律 `text_mismatch`，内部保留 `mislabel` | B（已完成映射） |
| J3 | `cross_boundary`：A 要 bool，B 有三态（true/false/n-a） | 导出空串表示不适用；A 统计前 `dropna`，**不要把空当 false** | B 已导出 / A 改口径 |
| J4 | VLM 输出字段：A 待办写 `pred_fdi/pred_lesion`，A 规范与 C 提示词写 `fdi_tooth/lesion_type` | 以 **`fdi_tooth/lesion_type`** 为准，`run_stats` 里加别名映射 | A 改脚本 |

另需 A 补一条定义（否则统计无口径）：`diagnosis` 与 `lesion_type` 语义重叠 →
建议 **`lesion_type` = 病灶类别（null/caries/deep_caries/periapical_lesion/impacted_tooth），
`diagnosis` = 二值结论（positive/negative）**。

---

## 4. 真实数据打通结果（本次新增，第一周的起点）

`results/phase1/cv_output_dentex/`，30 图（test 19 + val 11，全部含根尖周病灶），`backend=gt`：

| 项 | 数值 |
|---|---|
| 病灶卡 | 368 张（222 个有邻牙、可判跨界） |
| 扰动样本 | 平移 8464（368×23）/ 缩放 1840 / 文本错配 586（轻 222 / 重 364） |
| 元数据 | 10890 行，必填字段 152460 项，空值 0 |
| 跨界 | true/false/n-a = **9 / 3039 / 5416**；配对 27 对；成功率 100% |
| 性能 | 单图 **203 ms**（预算 500）/ 全程 **7.8 s**（预算 60，30 图） |
| 监测点 | 1–5 **全部 ✅**，二次运行指纹一致 |
| 机制探针 | 289 条，首跨最小 **14.0%**、中位 **35.0%**，与几何预测一致 **289/289** |

**这条数字改变了对 H1 的设计**：真实数据里病灶框≈牙位框（均值 173 vs 174 px），
到分界线的距离 p50 只有 **55 px**，因此"跨界"不再需要 20%×病灶宽那种小位移——
**30%/40%/50% 档位就能产出 34.7%/…/94.6% 的跨界样本**（20% 档只有 4.5%）。
所以第二周的主实验应当直接在真实数据上用 **30–50% 位移**造跨界样本，而不是沿用提示词里的 0–20%。

---

## 5. C 的操作规范（摘要，全文见 `docs/C_操作规范.md`）

1. 环境：同一 `.venv`，装 `transformers>=4.49`、`accelerate`、`bitsandbytes>=0.45`、`qwen-vl-utils`；`HF_ENDPOINT=https://hf-mirror.com`。
2. 模型：**Qwen2.5-VL-3B-Instruct**，NF4 4bit 为主（显存约 3.2–4.0GB）；7B-NF4 为 stretch（约 5.8GB，需先关浏览器）。
3. 视觉 token 预算：`max_pixels=1280*28*28≈1.0M` → 全景片约 **1200–1400 token**；这是把单张压进 8s 的关键旋钮。
4. 解码：`temperature=0`、`max_new_tokens=200`、`do_sample=False`，同输入必得同输出。
5. JSON：prompt 里给 schema + 只输出 JSON 的硬约束；解析链 = 提取 `{...}` → `json.loads` → 字段校验 → 失败重试 1 次（加"上一次输出不合法"提示）→ 仍失败记 `parse_ok=false`，**不丢弃原始输出**。
6. 日志：每样本一行 JSONL，含 `raw_output`、`ttft_ms`、`total_ms`、`vram_peak_gb`、`tokens_in/out`。
7. 门禁判定：
   - 牙位归属正确率 = `fdi_tooth == gt_fdi`；
   - 诱导率 = `fdi_tooth == wrong_fdi` 在 B3 中的占比；
   - B2 > B1 用 McNemar（配对，30–68 单元）；
   - 结论三选一：**可按原方案推进**（B2≫B1 且 诱导率≥30%）/ **降级**（B2>B1 但诱导率<30%）/ **换方向**（B2≈B1）。
8. 监测点改写：单张 ≤8s、峰值显存 ≤7GB、JSON 成功率 ≥95%、B3 诱导率 ≥30%。

---

## 6. 第一周日程（D1–D7）

> 约定：每天 1 个 checkpoint，checkpoint 未过则当天不结束；**C 是关键路径**，A/B 的任务尽量前置到 D1–D2。

| 天 | A（数据/统计） | B（CV/扰动） | C（VLM） | 当日 checkpoint |
|---|---|---|---|---|
| D1 | 冻结 `JSON接口规范v1.1`（含 J1–J4、`diagnosis` 定义）；导出 test 107 的评测清单 `eval_107.csv`（含 gt_fdi/gt_lesion/is_periapical） | 用 `abc_gate` 复核 200 条；补 `export_abc.py --cards` 出 A 规范卡 JSON（68×3） | 装 `transformers/accelerate/bitsandbytes/qwen-vl-utils`；建 `D:` 联接；下 3B；单图 smoke（显存/时延各 1 个数字） | C 能跑通 1 张图并打出 `vram_peak_gb`、`total_ms` |
| D2 | 把 `run_stats` 的列名切到 v1.1（`fdi_tooth/lesion_type`）；用 B 的 200 条假 `vlm_output` 跑通全链路（占位数据） | 出 test 107 全量包 `cv_output_dentex107/`（含 107 图 × 三类扰动 + feasibility） | 200 条 B1 全量推理；JSON 解析率首次统计；出 `speed_report.md` v0 | B 的 107 包 5 监测点 ✅；C 的 JSON 率 ≥90%（v0 目标） |
| D3 | 定稿主分析口径（ABS、McNemar、分层：轻度/重度错配、跨界/非跨界） | 给 C 的 200 条补齐 overlay 高清版（`--scale 1.0`，必要时裁 ROI 两版） | B1/B2/B3 各跑 30 单元 pilot；算首版 诱导率 | pilot 三个数出来：B1/B2/B3 正确率 + 诱导率 |
| D4 | 用 pilot 数据写"分析脚本 self-test"（固定输入→固定输出） | 修整牙框 P 级问题：卡里 `position/size` 加 `note` 说明退化，避免 C 误用 | 全量 200 条三组跑完（约 200×2.5s≈8min）；出 `vlm_output/` 全量 + 测速报告 v1 | 全量 200 条落盘，`parse_ok` 率 ≥95% |
| D5 | 用全量跑主分析，出 `primary_metrics.csv` / `bootstrap_ci.csv` / `stratified_error.csv` | 107 包接 A 的 v1.1（若 D1 有改动）；补 30–50% 位移档位的真实数据包（第二周主实验用） | 试 7B-NF4（stretch）：能跑就出对照，不能跑就写"8GB 不可行"的证据 | A 的主指标 v0 出表；C 的 7B 结论明确 |
| D6 | 三端联调：A 直接吃 C 的全量输出，跑通 `run_stats` 全流程 | 交叉校验：B 的 `perturb_meta.csv` 与 A 的统计输入逐列对齐（抽 20 行人工核） | 复跑一次全量（同 seed，验复现）；整理"原始输出备份 + 失败样本清单" | 三方数据闭环，无字段缺失/错位 |
| D7 | 汇总《第一周报告》+ 门禁结论（三选一）、第二周实验设计 | 汇总 CV 侧：107 包 + 证据图 + 监测点报告 | 汇总 VLM 侧：门禁对照表 + 测速 + 结论 | 三人各交 1 份 1–2 页材料，合并成周报 |

### 6.1 关键依赖（不能并行）

```
C 装环境(D1) ──► C 单图 smoke(D1) ──► C 200条B1(D2) ──► C pilot(D3) ──► C 全量(D4) ──► A 主分析(D5) ──► 联调(D6)
                                    ↑
B 的 abc_gate 200 条（已完成）──────┘
A 的 v1.1 规范(D1) ──► B 的 107 包(D2) ──► A 统计口径(D3)
```

### 6.2 每人第一周的"完成"定义

- **A**：v1.1 规范冻结；`eval_107.csv`；`run_stats` 能吃 C 的真实输出并出 3 张主表；门禁结论文档 v1。
- **B**：`cv_output_dentex107/` 5 监测点全过；`abc_gate` 200 条 + A 规范卡 JSON；30–50% 位移包（供第二周）。
- **C**：3B-NF4 稳定跑；200 条三组全量输出；JSON 率 ≥95%；单张 ≤8s、峰值 ≤7GB；门禁对照表 + 结论。

---

## 7. 验收清单（可直接复制执行）

```powershell
# B：真实数据包 5 个监测点
.\.venv\Scripts\python.exe validate.py --out-base results\phase1\cv_output_dentex
# 期望：退出码 0；监测点 1–5 全 ✅；M3 ≈ 203ms/图、7.8s/30 图

# B：跨界机制可复现
.\.venv\Scripts\python.exe tools\cross_probe.py --out-base results\phase1\cv_output_dentex
# 期望：289 条探针，一致率 100%，首跨中位 35%

# B：给 C 的输入包
.\.venv\Scripts\python.exe tools\export_abc.py --out-base results\phase1\cv_output_dentex --out results\phase1\abc_gate
# 期望：perturb_meta.csv 10890 行；vlm_input.jsonl 200 条（68/68/64）

# C：单图 smoke（示例，参数以 C 的实现为准）
.\.venv\Scripts\python.exe vlm_gate.py --input results\phase1\abc_gate\vlm_input.jsonl --group B1 --limit 1 --out results\phase1\vlm_output
# 期望：输出 1 行 JSONL，含 raw_output/total_ms/vram_peak_gb

# A：统计链路（用占位 vlm_output 先行验证）
python "..\code\stats\run_stats.py" --input results\phase1\vlm_output --meta results\phase1\abc_gate\perturb_meta.csv
```

---

## 8. 风险与预案

| 风险 | 概率 | 影响 | 预案 | 触发条件 |
|---|---|---|---|---|
| 3B-NF4 仍 OOM | 中 | C 停摆 | 降 `max_pixels` 到 640×28×28（≈700 token）→ 仍不行换 GGUF Q4（llama.cpp，2.5GB，CPU 卸载部分层） | smoke 时 `CUDA out of memory` |
| `bitsandbytes` Windows 装不上 | 中 | 4bit 不可用 | 跳过 bnb：3B-bf16 + 小图 + 关浏览器；再不行 GGUF | `import bitsandbytes` 失败 |
| 3B 的牙位判断太弱，B2≈B1 | 中 | 门禁判"换方向" | 先看 B1 的绝对正确率：若 <40% 属"模型能力不足"而非"不读卡"，用 7B 复核再下结论 | B1/B2 正确率差 <5pp 且 B1<40% |
| JSON 率 <95% | 中 | 监测点 2 不过 | 加 few-shot 1 例 + 失败重试 + 正则兜底；必要时 `outlines` 约束解码 | 首轮 parse_ok <95% |
| 模型下载太慢/断流 | 高 | D1 打不满 | ModelScope 优先；`curl -C -` 断点续传；3B-Q4 先下（2.3GB） | 30min 内 <1GB |
| A/B 字段错位 | 高 | 统计静默错 | D6 抽 20 行人工核；`validate.py` 加列名白名单检查 | 联调阶段 |
| 整牙框退化被当成"位置证据" | 高 | 结论被审稿人打 | 卡里加 note；论文里只报牙位级结论；位置字段不进主分析 | 写作阶段 |

---

## 9. 第二周预告（不在本周范围，但决定第一周的验收口径）

1. 真实数据上用 **30/40/50% 位移**造跨界样本（而非 0–20%），目标 200+ 跨界单元。
2. 复用 C 的 VLM 做"跨界 vs 非跨界"对照（原 H1），主模型 = mixedlm，随机效应 = 图像/牙位。
3. 文本错配（轻/重）作为**独立因子**，与几何跨界做 2×2 设计。
4. 7B 若可用，补一轮"模型规模"稳健性检验。

---

## 附：D3/D4 实测结果（2026-12-01 晚，200 条已跑完）

`vlm_gate.py --group all` 全量 200 条（Qwen2.5-VL-3B-Instruct，NF4，max_pixels=896×784）：

| 组 | n | 牙位归属正确率 | 诊断一致率 | JSON 成功率 | p50 | p95 | 峰值显存 |
|---|---|---|---|---|---|---|---|
| B1 仅原图 | 68 | **4.4%** | 8.8% | 100% | 7.80 s | 8.53 s | 2.56 GB |
| B2 原图+正确卡 | 68 | **98.5%** | 100% | 100% | 4.48 s | 4.65 s | 2.62 GB |
| B3 原图+错卡 | 64 | **0.0%**（诱导率 100%） | 100% | 100% | 4.55 s | 6.96 s | 2.62 GB |

- 判定 `pass`：acc(B2)−acc(B1) = +94.1 pp，McNemar p < 0.0001（64 个"仅 B2 对" / 0 个"仅 B1 对"）。
- 错配强度分层：**mild 39/39、severe 25/25 全部盲从**——跨象限的错误卡也只字不差地照抄。
- 时延：三组均值 6.3 s；B1 的 p95 8.53 s **略超 8 s 预算**（B1 输出更长），B2/B3 达标。合规配置见 `docs/C_测速报告.md`。

### 对这个结果的解读（写进周报时必须带上）

B1 的 4.4% 接近 1/32 的随机水平，而 B2 高达 98.5%、B3 100% 照抄——**模型读卡，但几乎不做影像核对**。
这意味着第二周 H1 里"卡写哪颗牙模型就说哪颗牙"，效应量接近 1，**"是否答对"这个指标会失去区分度**。

三条对策（已写入 `docs/门禁结论_vlm.md` §4）：

1. H1 主指标改成 **误差方向**（跨界后是否错向"越过的那颗邻牙"），而不是对/错；
2. 补 **B4 = 正确卡 + 与卡矛盾的局部提示**，检验冲突证据下是否仍盲从；
3. B3 的 mild/severe 分开报（已具备该字段）。

### D1–D4 完成情况

- [x] D1：三份规划文档、接口裁决表、A 规范病灶卡 JSON（171 张）、`D:` junction
- [x] D2：103 图全量包（5 监测点全✅）、200 条门禁输入复核
- [x] D3：3B-NF4 部署（2.62 GB 峰值）+ 全量 200 条推理
- [x] D4：门禁对照表、测速报告、门禁结论（`docs/门禁结论_vlm.md`、`docs/C_测速报告.md`）
- [ ] D5：7B-NF4 一次可行性验证（未做；8 GB 卡风险高，建议按 3B 收口）
- [ ] D6：三端联调（A 的 `run_stats` 吃本包 CSV）
- [ ] D7：周报

