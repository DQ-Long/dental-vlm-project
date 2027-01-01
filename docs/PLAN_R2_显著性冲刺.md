# R2 显著性冲刺计划（2026-12-28

> 目标：在"框架/审计型贡献"已站住的基础上，用 ~12 小时持续工作，把三个薄弱点做成**可度量、可复现、有 CI 的显著增益**。
> 原则：所有数字来自脚本；test 只评一次；调参只看 train/val；负结果照实报；不追 SOTA（数据/模型规模不可比，详见 §1 注）。

## 0. 一句话

| 流 | 当前基线 | 目标（test，一次性） | 作用 |
|---|---|---|---|
| A 根尖周 ROI 二阶段 | 根尖周类别召回 **0/28**（conf 0.25） | **≥10/28**，ROI AUROC ≥0.85 | 补上检测器最大短板 |
| B VLM 自置信 → 可靠性 | G5_blind 相对降幅 **14.54%**，AUROC **0.5909** | 相对降幅 **≥20%**，AUROC **≥0.65** | 把 H2 从"差一点"变成"达标且显著" |
| C 检测器配方 | YOLOv8n noflip test mAP50 **0.279** | **≥0.35** | 总体检测显著上台阶 |

## 1. 现状基线（"显著性"的参照系）

| 指标 | 当前 | 备注 |
|---|---|---|
| YOLOv8n base test | mAP50 **0.186** / mAP50-95 0.118；joint 60/540 | 原始主线 |
| YOLOv8n noflip test | mAP50 **0.279** / mAP50-95 0.179；joint 189/540 | 关掉翻转增强后大幅提升 |
| 根尖周 AP50（test） | base **0.049** → noflip **0.037**；类别召回 0/28 | 28 个 GT，当前最大短板 |
| 根尖周定位 | @0.25 定位 **4/28**；@0.05 定位 15/28 | 定位有、分类没有 |
| H2 最诚实口径 G5_blind | 相对降幅 **14.54%**，AUROC **0.5909** | 判据 15% + 0.60，差一点点 |
| H2 上界（有泄漏）G5_leaky | 相对降幅 69.39% | 只作上界，不能用 |
| H1 跨界 | 跨界 2/179 vs 非跨界 10/309，差 −2.0pp，CI [−5.4,+0.4]，p=0.129 | 负结果，保留；功效不足 |
| 自然整片 VLM | 18.0% 正确率 = 36 号牙先验 | 机制性结论，保留 |

> 文献参照：DENTEX 原文 top AP50 ≈ 0.759（更大模型、全量数据、不同评测细节）；预印本 YOLOv11m 在 DENTEX test n=103 上 mAP50 0.557/mAP50-95 0.361。我们 474 张训练图 / 36 类 / YOLOv8n，**不追 SOTA，只把"自身基线→目标"做成显著、诚实、可复现的增益**；文献对比表已写好（`docs/与文献对比_进步性说明.md`），本文不重复。

## 2. 五个工作流（按优先级 A → B → C → D → E）

### A 根尖周 ROI 二阶段（3–4 h，GPU ~0.5 h）

- **A1 数据**：3529 个有效疾病框（train 2437 / val 529 / test 540）；periapical 158（107/23/28），负类=其他 3371。每框裁 ROI（margin 15%，512×512，CLAHE），按官方 image split 分。产物 `data/roi/roi_splits.csv`、`tools/make_roi_dataset.py`。
- **A2 模型**：ResNet18（ImageNet 预训练）二分类，类平衡 BCE，增强（hflip / ±10° / scale / brightness），10–15 epoch，val early-stop；**test 只评一次**。指标：AUROC、AP、recall@p，图像级 bootstrap CI（1000 次，seed 2026）。
  - Go/no-go：val AUROC ≥0.85。
- **A3 部署集成**：对 noflip 检测器输出框（conf≥0.05）裁 ROI 分类，periapical 优先融合；输出新检测 JSON（保留 raw）；按 **540 疾病框**评估 joint / per-class / precision-recall，对比 base 与 noflip。目标：根尖周类别召回 ≥10/28；总体 joint ≥200/540。

### B VLM token 置信度 → 可靠性 H2（3–4 h，GPU ~1.5 h）

- **B1**：对现有输出（h2_test 764 + h2_train 1171 行）做 teacher-forcing 一次前向，取 token logprob（mean / min / entropy / FDI 数字 token 概率 / n_tokens）；不重新生成，预计 ~1–1.5 h。产物 `results/phase3/vlm_logprob/`、`tools/vlm_logprob.py`。
- **B2**：新特征入 `code/reliability`，train 拟合、按 unit 分 dev 调参、test 只评一次；G1–G5 全表 + AUC diff bootstrap CI 重算。目标：G5_blind 相对降幅 ≥20% 且 AUROC ≥0.65（至少越过 15%/0.60 判据且 CI 不含 0）。
- **B3**：自然批 44 行同样打分，做外部检验。
- **止损**：量化模型 logprob 校准差 → 备选"二次核验问句"（图与卡是否一致 yes/no 概率），764 行约 15 min；仍不达标如实报负结果。

### C 检测器配方（2–3 h，GPU ~2 h）

- **C1**：YOLOv8s（或 ultralytics 可用的 YOLO11s）noflip，imgsz 960，batch 4，60–80 epoch，seed 2026，同 split/同标签；val 选 best。预期 mAP50 0.28 → 0.35+，根尖周不降。
- **C2 消融**：n/s × flip/noflip（已有 n-flip、n-noflip；补 s-noflip）；test 一次全表。
- 不换数据、不改评测分母（540 疾病框、36 类）。

### D H1 / 机制补强（1–2 h，可选）

- **D1**：对 H1 交叉单元做"卡缺失 vs 错卡"冲突臂（沿用 E5/E6 协议），验证文本主导在自然交叉单元上成立（E6 已有：给图证据后跟卡率 70.3%→10.8%）；约 30 min GPU。
- **D2**：H1 主对比保持负结果，补功效分析（n=488 可检出最小效应），写进报告。

### E 集成、冻结与交付（2 h）

- **E1**：冻结 R2 数字 → `results/phase3/r2_metrics.json`，一键重算脚本。
- **E2**：`docs/R2_优化成果报告.md`（含负结果与边界）；更新 `final/report/最终研究报告.md`、PPT、`docs/与文献对比_进步性说明.md`、`docs/文件清单.md` 的数字。
- **E3**：`demo_ui/app.py` 加"优化前后"对照（periapical 0/28→X/28；H2 14.54%→Y；mAP50 0.279→Z）。
- **E4**：`final/` 重新打包；docx/pptx 重建（保留【初稿未定稿】标记）。

## 3. 时间表（假设 23:15 开始，连续跑）

| 时间 | 工作 |
|---|---|
| 23:15–23:45 | 计划 + 协议冻结（本文件） |
| 23:45–02:45 | A（ROI 数据 → 训练 → 集成评估） |
| 02:45–05:45 | B（logprob 提取 → 特征 → G1–G5 重算） |
| 05:45–08:30 | C（YOLOv8s 训练 + 消融） |
| 08:30–09:30 | D（可选） |
| 09:30–11:30 | E（报告 / UI / 打包） |

约 12 h；脚本按序落盘并写日志，早上直接看 `docs/R2_优化成果报告.md`。

## 4. 预注册与防自欺

1. 三个主终点各只测 test 一次：A 根尖周类别召回 + ROI AUROC；B G5_blind 相对降幅 + AUROC；C test mAP50。
2. 调参只用 train/val；配置冻结后跑 test；所有 CI 用图像/单元级 bootstrap 1000 次（seed 2026）。
3. 每个流有 go/no-go；不达标就停并写负结果，不换指标硬凑。
4. 记录 config / seed / 日志 / 数据 hash，保证可复现。

## 5. 待确认（不同意可直接改顺序）

- 是否允许 A 训练后把 periapical 分类器作为默认检测输出（UI/报告切换）？
- 是否接受"过夜连续跑 ~12 h"？
