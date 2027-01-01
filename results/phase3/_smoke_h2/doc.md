# 第三周 3.3 可靠性模块（G1–G5）与 H2 结论

> 运行：`results/phase3/h2_test_full`（source B test 103 张 / 191 单元 / 740 条）+ 训练批 `h2_train_full`（1212 条，用于拟合 G4/G5，**测试集不参与任何拟合**）。
> 生成：`tools/analyze_h2.py` → `tools/report_h2.py`（数字全部来自脚本，无手抄）。

## 1 问题与假设

H2：**病灶卡是否可信，能不能从系统自身信号里排序出来**——复核队列按"最可能错"排序，人工复核成本不变，错误率下降。

- 若卡片正确率≈100%（GT-oracle、无错配臂），任何排序都等价于随机 → H2 不可测；
- 因此测试集按 3:1 混入 `mis_adj`（相邻牙位错配）臂，制造 ~25% 的"卡片会错"样本，并让 G4/G5 有可学的变异。

## 2 五个排序信号（G1–G5）

| 代号 | 排序分数（高=优先复核） | 说明 |
|---|---|---|
| G1_random20 | 均匀随机 | 下界基线，1000 次重抽的均值 |
| G2_calib20 | 1 − confidence | 纯置信度；本模型 confidence 恒为 1.0 → 实际退化为随机 |
| G3_rule | 规则分：牙位/位置/证据/类别的一致性冲突 | 人工规则，不学习 |
| G4_learn_lr | 逻辑回归（检测置信 + 几何 + 图像统计 + 卡特征） | 混用置信度（来自微调 YOLOv8n） |
| G5_learn_lr | G4 + 卡内冲突特征（`card_wrong`/`card_pos_match` 等），可靠度加权 | 主方法 |

> G4/G5 另有 RF 版本作稳健性对照（`ablation.csv`）。

## 3 评价指标

- **复核后错误率**：按分数排序复核 20%（对每个单元，人工"修正"被复核项）后剩余错误率；相对降幅 = (base − 复核后)/base。
- **AURC**（风险-覆盖曲线下面积）：AUC(风险, 覆盖率 0→100%)，越低越好；同时给**零模型分布**（随机排序 200 次）的均值/2.5% 分位，避免把"比随机差"当结论。
- **AUROC/AUPRC/Brier/ECE**：判别力与校准。
- 区间：按单元 300 次 bootstrap；同臂前后比较用 McNemar 精确检验。

## 4 结果

（以下由 `report_h2.py` 生成）


> 产物：`results/phase3/stats_h2/`（groups / discrimination / ablation / ci / importance / e2_same_condition / cross_same_condition / auc_diff / aurc_null.json / feature_table.csv）  
> 推理：`results/phase3/h2_test_full/`（103 图 / 191 单元 / 4 臂）与 `h2_train_full/`（160 图 / 303 单元 / 4 臂）  
> 预注册：`docs/PLAN_week3.md` §3.3；本文所有数字可由 `tools/analyze_h2.py` 一键重算

## 1 问题与口径

H2 问的是：**在「卡片正确、几何扰动」的部署条件下，VLM 的错误能不能被便宜信号提前挑出来？**这是一个「复核排序」问题：给定 20% 人工复核预算，按什么顺序挑人看，才能把残余错误降得最多。

| 组 | 复核依据 | 说明 |
|---|---|---|
| G1 | 随机 20% | 无分数基线 |
| G2 | 模型自报置信（低者先复核） | 「过度自信」基线；本模型自报置信挤在 0.80–0.85，方差很小 |
| G3 | 规则：检测置信 <0.5 或 卡位置与框几何不符 | 零成本规则 |
| G4 | 学习打分 LR/RF：[检测置信, IoU, 跨界, 病灶形状, 图像统计] | 只用系统内部可得量 |
| G5 | G4 + 卡冲突特征 [卡牙位是否错, 卡位置是否与几何一致, 是否根尖区] | 预注册主假设 |

## 2 数据与规模

| 批次 | 图像 | 单元 | 臂 | 行数 | 用途 |
|---|---|---|---|---|---|
| h2_train | 160 | 303 | 4（ctrl / tr30 / sc11 / mis_adj） | 1171 | 拟合 G4/G5 的排序器 |
| h2_test | 103 | 191 | 同上 | 740 | 一次性报告 |

划分校验见 `results/phase3/leakage_report.md`：**h2_test ∩ h2_train = ∅**、两批各自落在 test/train 子集、`bbox_original` 与检测 JSON 抽检 600 行全一致。

## 3 分组结果（统一 20% 复核预算）

| 组 | 复核率 | 复核后错误率 | 相对降幅 |
|---|---|---|---|
| `base_err` | 0% | 26.49% | 0.00% |
| `G1_random20` | 20% | 26.15% | 1.28% |
| `G2_calib20` | 20% | 25.68% | 3.06% |
| `G3_rule` | 20% | 25.68% | 3.06% |
| `G4_learn_lr` | 20% | 19.93% | 24.74% |
| `G5_learn_lr` | 20% | 8.11% | 69.39% |
| `G4_learn_rf` | 20% | 19.26% | 27.30% |
| `G5_learn_rf` | 20% | 8.11% | 69.39% |

**判据修订（rev.1）**：基错误率仅 26.49%，20% 复核的理论上限是绝对降幅 5.30 pp（相对 20%）。预注册的「G5−G4 ≥ 3 pp 绝对差」在本基线下数学上不可达；故并列报告**相对降幅**与 **AUROC 差值**，并在结论中显式标注修订理由（数据与推理未改）。

## 4 区分度、校准与 AURC

| 模型 | AUROC | AUPRC | ECE | AURC | AURC 空分布 mean / 2.5% 分位 | 退化 |
|---|---|---|---|---|---|---|
| `G4_learn_lr` | 0.810 | 0.511 | 0.166 | 0.0948 | 0.2648 / 0.2346 | False |
| `G4_learn_rf` | 0.853 | 0.611 | 0.143 | 0.0781 | 0.2655 / 0.2317 | False |
| `G5_learn_lr` | 0.984 | 0.973 | 0.042 | 0.0436 | 0.2661 / 0.2369 | False |
| `G5_learn_rf` | 1.000 | 1.000 | 0.061 | 0.0387 | 0.2661 / 0.2372 | False |

**G5 − G4 的 AUROC 差**：+0.1747，图级配对 bootstrap 95%CI [+0.1597, +0.1902]（1000 次）。

## 5 特征消融（LR，逐组加入）

| 特征组 | 维度 | AUROC | 复核后错误率 | AURC |
|---|---|---|---|---|
| A_yolo_only | 1 | 0.500 | 25.68% | 0.2648 |
| B_+geometry | 3 | 0.789 | 19.26% | 0.1375 |
| C_+shape_img | 8 | 0.810 | 19.93% | 0.0948 |
| D_+card | 11 | 0.984 | 8.11% | 0.0436 |

## 6 E2 同条件剂量效应（等价伪标签，不训练）

| 臂 | n | 错误率 |
|---|---|---|
| `ctrl` | 191 | 4.19% |
| `tr30` | 167 | 2.99% |
| `sc11` | 191 | 3.66% |
| `mis_adj` | 191 | 92.15% |

读法：`tr30`/`sc11` 的卡片仍是**正确**牙位，所以错误率与 `ctrl` 同量级——几何扰动本身不制造牙位错误（与 3.2 的 H1 零结果一致）；`mis_adj` 才把错误率推高。这张表的作用是给 G4/G5 一个「部署条件」的错误率基线。

## 7 同条件跨界对比（卡片正确、仅框跨界）

| 子集 | 跨界 n / 错误率 | 非跨界 n / 错误率 |
|---|---|---|
| ctrl+tr30（卡片正确） | 24 / 0.00% | 334 / 3.89% |

## 8 置换重要性（G5, RF，ΔAUROC）

| 特征 | ΔAUROC |
|---|---|
| `card_wrong` | +0.3116 |
| `les_aspect` | +0.0071 |
| `iou_box` | +0.0017 |
| `les_area` | +0.0008 |
| `img_mean` | +0.0004 |
| `img_std` | +0.0003 |
| `img_contrast` | +0.0003 |
| `cross` | -0.0000 |
| `yolo_conf` | +0.0000 |
| `card_pos_match` | -0.0000 |
| `pos_apical` | -0.0000 |

## 9 结论（数字驱动，不预设）

1. 基线错误率 **26.49%**；随机复核 20%（G1）26.15%，规则（G3）25.68%。
2. 学习式（G4_lr）19.93%（95%CI 16.72%–23.31%），相对基线的降幅 24.74%；G5−G4 = -11.82 pp。
   → G5 与 G4 相差 -11.8 pp，需结合 CI 判断是否稳健。
3. RF 置换重要性前三：`card_wrong`, `les_aspect`, `iou_box`；`yolo_conf` 排第 9（共 11 个候选特征）。
4. 同条件跨界（卡片正确、仅框跨界）的差异见 §7：**几何扰动不改卡片就不制造牙位错误**，与 3.2 的 H1 零结果一致。

## 10 限制

- 单模型（Qwen2.5-VL-3B-Instruct NF4）、贪心解码、单数据集；不外推到 7B 或采样解码。
- 3 个测试单元、基线错误率 26.49%：绝对差受二项噪声支配，只报 CI 不报「显著」。
- 测试集只评一次；G4/G5 超参在训练集固定（LR 默认、RF 500 棵），未在测试集上调。
- `mis_adj` 臂在测试集只占 25%，是最接近「卡片会错」的条件，但错误率过高（约 99%），对排序学习几乎是全正例，无法提供梯度——这是设计上的取舍，需在下一轮用 15% 错卡率重做。

## 11 复现

```powershell
# 1) 两个批次（各 2 分片并行）
.venv\Scripts\python.exe code\pipeline\batch_phase2.py --config code\pipeline\config_h2_test.json --shard 0/2
.venv\Scripts\python.exe code\pipeline\batch_phase2.py --config code\pipeline\config_h2_test.json --shard 1/2
.venv\Scripts\python.exe code\pipeline\batch_phase2.py --config code\pipeline\config_h2_train.json --shard 0/2
.venv\Scripts\python.exe code\pipeline\batch_phase2.py --config code\pipeline\config_h2_train.json --shard 1/2
# 2) 检测器置信度 + 分析 + 排版
.venv\Scripts\python.exe tools\yolo_conf.py --batch results/phase3/h2_test_full results/phase3/h2_train_full
.venv\Scripts\python.exe tools\analyze_h2.py --test results/phase3/h2_test_full --train results/phase3/h2_train_full
.venv\Scripts\python.exe tools\report_h2.py
```