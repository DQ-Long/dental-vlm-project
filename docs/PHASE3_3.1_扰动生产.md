# 3.1 全量扰动生产（检查点①）· 交付说明

> 生成时间：2026-12-09 20:25 · 对应 `docs/PLAN_week3.md` §4「周一傍晚」
> 原则：**只生产不推理**——几何、病灶卡、元数据、任务列表全部落盘，VLM 一条都不调。

## 0. 一句话结论

三份清单（H1 116 图/143 单元、H2-test 103 图/191 单元、H2-train 160 图/303 单元）已全量生产完毕，
共 **3 289 条**扰动样本（H1 1 378 + H2-test 740 + H2-train 1 171），**三份审计全部通过**
（字段完整率 100%、`perturb_id` 唯一、IoU/中心偏移/跨界独立复算 0 不一致、任务图 0 缺失、越界裁剪 0 条）。
本条同时修掉阶段 2 的两处实现缺陷（见 §7），第三周所有数字以本目录为准。

## 1. 单位与命名口径

| 概念 | 定义 | 例 |
|---|---|---|
| 单元 unit | 一张图 × 一个病灶框 | `train_100__L7` |
| 扰动样本 | 单元 × 一个实验臂 | `train_100_L7_translate_30` |
| `task_id` | 推理任务 ID（= 单元×臂，不带类型） | `train_100__L7__tr30` |
| `perturb_id` | 对外唯一 ID：`{image_id}_{lesion_id}_{type}_{param:02d}` | `train_100_L7_scale_11` |

`perturb_type ∈ {none, translate, scale, text_mismatch}`；`param` 语义按类型固定：

| type | param | 含义 |
|---|---|---|
| `none` | `00` / `01` | `00`=有卡对照（ctrl）；`01`=无卡消融（`g1_nocard`） |
| `translate` | `20/30/40/50` | 相对**牙位框宽度**的偏移百分比 |
| `scale` | `09/11` | 缩放比例 ×10（`09`=×0.9，`11`=×1.1） |
| `text_mismatch` | `01` / `02` | 邻牙（轻度）/ 隔一颗牙（重度） |

> 为什么 `scale` 用 9/11 而不是 0.9/1.1：`perturb_id` 要两位定宽数字。`scale_ratio` 字段里写的是真实比例（0.90/1.10），不会混淆。

## 2. 三份清单

| 清单 | 图 | 单元 | 每图上限 | 病灶构成 | 用途 |
|---|---|---|---|---|---|
| `data/final/list_h1.csv` | 116 | 143 | 2 | 根尖周 100% | H1 机制实验（不训练、不调参） |
| `data/final/list_h2_test.csv` | 103 | 191 | 2 | 龋 111 / 阻生 47 / 深龋 26 / 根尖周 7（单元计） | H2 主结果（官方 test 划分） |
| `data/final/list_h2_train.csv` | 160 | 303 | 2 | 龋 124 / 阻生 74 / 深龋 70 / 根尖周 35（单元计） | H2 可靠度 LR/RF 训练 |

H1 的 143 单元少于清单的 158：15 个单元归属牙在检测结果里找不到牙位框（`tooth_by_id` 为空），
按"不静默跳过"规则写进 `metadata/build_report.json` 的 `skipped_*`，并从 3.1 起就不进入后续。

## 3. 实验臂

| 臂 | type/param | 影像 | 病灶卡 | 用途 |
|---|---|---|---|---|
| `ctrl` | none/00 | 原框 | 正确 | 基线 |
| `tr20..tr50` | translate/20..50 | 框沿"朝最近 FDI 邻牙"方向平移 | 同步改 offset | 剂量-反应（H1 主变量） |
| `sc09`,`sc11` | scale/09,11 | 框以中心等比缩放 | 同步改尺寸描述 | 单调性检验 |
| `mis_adj` | text_mismatch/01 | 原框 | 牙位改邻牙 | 文本错配（轻度） |
| `mis_gap` | text_mismatch/02 | 原框 | 牙位改隔一颗 | 文本错配（重度） |
| `g1_nocard` | none/01 | 原图（无任何框） | 无卡 | 影像-only 下界 |

## 4. 产物位置

```
results/phase3/perturbations_full/        # 3.1 的 build + 审计产物（143 单元 / 1378 行）
results/phase3/h1_full/                   # 3.2 H1 真正跑推理的目录（同 build 口径，138 单元有推理）
results/phase3/h2_test_full/              # H2 主结果（4 臂）
results/phase3/h2_train_full/             # H2 可靠度（4 臂）
├─ detection/<image_id>.json              # 已按 arm 的类别过滤（H1 只留根尖周）
├─ overlays/<image_id>__<lesion>__<arm>.jpg
├─ perturbations/                         # 3.2 运行时按同一代码路径重生成
├─ lesions_cards/<perturb_id>.txt         # 纯文本卡（g1 写占位说明）
├─ full_perturb_metadata.csv              # 26 列（规范 14 列在前，顺序固定）
├─ inference_task_list.csv                # 含 card_text / image_path / prompt_hash
├─ perturb_distribution.csv               # 臂×类型×参数 的行数分布
├─ skipped_units.csv                      # 无同牙弓邻牙、未生成的臂
└─ metadata/{build_report.json, audit_3_1.json}
```

元数据 14 列与规范一致：`source_image_id, perturb_id, perturb_type, perturb_param, bbox_original,
bbox_perturbed, iou_before_after, center_offset_px, scale_ratio, cross_boundary, edge_clip,
original_tooth, perturbed_tooth, detection_confidence`；扩展列 `arm, unit_id, lesion_id, lesion_type,
wrong_fdi, hint_fdi, neighbor, sign, image_width, image_height, mask_src, prompt_hash`。
`cross_boundary` 仅平移臂写 `true/false`，其余一律 `n/a`（与阶段 2 同约定）。

> **目录分工（2026-12-10 修正）**：`perturbations_full/` 是 3.1 的审计基线，**不要再往里写推理**；
> 3.2 的 H1 推理在 `h1_full/`（同 build 规则；138 个单元有推理行，主分析用其中 10 臂齐全的 135 个）。
> 之前两个目录混用，导致"任务表 1378 行 / 推理 1448 行"对不上；批次不套 `cap_per_image` 的 bug 也已修。

## 5. 跨界分布（H1 主变量）

| 臂 | 平移量 | 该臂样本 | 跨界 | 跨界率 | 界内 IoU(中位) |
|---|---|---|---|---|---|
| `tr20` | 20% 牙宽 | 130 | 10 | **7.7%** | 0.667 |
| `tr30` | 30% | 130 | 44 | **33.8%** | 0.538 |
| `tr40` | 40% | 130 | 67 | **51.5%** | 0.429 |
| `tr50` | 50% | 130 | 72 | **55.4%** | 0.333 |

H2 侧同剂量（`tr30`）：test 24/167 = **14.4%**，train 44/262 = **16.8%**（四类病灶混合，许多牙位距分界更远）。

**这条曲线满足 H1 的前提**：40% 档给出 51.5% 跨界、48.5% 非跨界，两类样本量都在 60 以上；
30% 档提供"同 IoU 带、低跨界"的对照。剂量-反应在 30→40 之间有明显跳变，与阶段 2 的 E2（30%:19.6% → 40%:51.0%）形状一致。

## 6. 机器审计（`tools/audit_phase3.py`，独立实现，不复用产出代码）

| 检查 | H1 | H2-test | H2-train |
|---|---|---|---|
| 行数 = 任务数 | 1378 = 1378 | 740 = 740 | 1171 = 1171 |
| 14 字段齐全 / 空值 | ✅ / 0 | ✅ / 0 | ✅ / 0 |
| `perturb_id` 唯一 & 格式 | ✅ | ✅ | ✅ |
| IoU 复算不一致 | 0 | 0 | 0 |
| 中心偏移复算不一致 | 0 | 0 | 0 |
| 跨界复算不一致 | 0 | 0 | 0 |
| 越界裁剪标 true 但框未触边 | 0 | 0 | 0 |
| 任务图缺失 | 0 | 0 | 0 |
| 结论 | **pass** | **pass** | **pass** |

跨界复算是按定义独立写的：朝位移方向、**同牙弓**、间隙中线最近的邻牙，其分界线是否被中心点跨过。
两次运行（重建前后）结果一致 ⇒ 跨界判定可复现。

## 7. 本条修掉的两处阶段 2 缺陷（必须写进报告，否则数字对不上）

1. **邻牙选取没限牙弓**（`batch_phase2.pick_neighbor` 旧实现）：全景片上下颌 x 区间重叠，取"分界最近的牙"
   可能取到**对颌牙**，导致平移方向与跨界判据来源不一致（方向按 A 牙、判据按 B 牙）。
   现改为：同牙弓（垂直重叠 ≥30%）→ FDI 同象限邻牙优先 → 间隙中线最近；**方向与判据用同一颗邻牙**。
   - 影响面：阶段 2 `batch_50` 的 translate 方向与跨界率受此影响，**不可与第三周直接比**；
     阶段 2 的 E2（用 `B.select_neighbor`，本来就是 FDI 规则）可与第三周比。
2. **缩放臂比例解析错误**：`int(arm[2:])/100` 把 `sc09` 解析成 **0.09**（而不是 0.9），
   所以阶段 2 的"±10% 缩放"实际是"缩到 9%/11%"，IoU 中位数只有 0.008。
   现改为查表 `SCALE_RATIO = {sc09:0.9, sc11:1.1}`，IoU 中位数 0.81/0.826。
   - 影响面：阶段 2 所有 scale 相关结论（E3 的 scale 臂、`batch_50` 的 sc 臂）需按"缩到 1/10"重读；
     第三周的 sc 结论以本条为准。

## 8. 已知限制

- **`detection_confidence` 全为 1.0**：H1/H2 清单与 3.1 都用神谕后端（gt），置信度无方差。
  → G4（置信度×病例比值）在 H1 上不可用；H2 的 G4 将在 YOLOv8n 微调权重上单独跑（见 3.1 附注与 `docs/PHASE3_3.2_*.md`）。
- **无同牙弓邻牙的单元**：H1 13 单元 ×4 平移臂（52 条）、H2-test 24 单元 ×1 平移臂（24 条）、H2-train 41 单元 ×1 平移臂（41 条）未生成（`skipped_units.csv`）。
  这些单元无法定义"跨哪条界"，生成平移样本没有意义；它们仍保留 ctrl/mis/scale 臂。
- **越界裁剪 0 条**：平移以牙宽为基准、病灶必然在牙内，50% 也不会出图；缩放以框中心为锚点同理。
  即 `edge_clip` 字段在本批全为 `false`，是分布特性，不是逻辑缺失（`tests` 里有专门的越界用例覆盖该分支）。
- 病灶卡文本里"位置（根尖区/根分叉/冠部）"来自 `lesion_card` 的几何推断，未做人工校对；
  第三周卡片文本统一由 `lesion_card.py` 生成，不做逐条修改，以保证可比。

## 9. 复现

```powershell
python tools/build_phase3_inputs.py --config code/pipeline/config_h1.json
python tools/build_phase3_inputs.py --config code/pipeline/config_h2_test.json
python tools/build_phase3_inputs.py --config code/pipeline/config_h2_train.json
python tools/audit_phase3.py --run results/phase3/perturbations_full
python tools/audit_phase3.py --run results/phase3/h2_test_full
python tools/audit_phase3.py --run results/phase3/h2_train_full
```

重跑不改变任何数值（无随机成分；`perturb_id` 不含时间戳），审计 `audit_3_1.json` 应逐字段相同。
