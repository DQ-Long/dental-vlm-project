# R2b 追加优化尝试与负结果记录（2026-12-29）

> 目的：在 R2 冻结配置之上，对 A（根尖周 ROI 二阶段）与 B（VLM token 置信度 → H2 可靠性）各再试一轮优化。**总结论：两轮追加尝试都没有超过 R2 冻结配置**，因此冻结数字不变，以下为负结果与原因。所有选择只用 train/val，未新增 test 评分。

## A：ROI 二阶段追加尝试（ResNet18 seed 2027 / 16 epoch）

- 脚本：`tools/train_roi_v3.py`，数据同 R2（3529 ROI；train 2437 / val 552 / test 540），seed 2027、16 epoch、TTA（水平翻转平均）。
- 结果：best epoch 8，**val AUROC(TTA) 0.9167 / AP 0.6026**，低于 R2 冻结模型 val AUROC 0.9467 / AP 0.6327。
- 处置：不替换冻结模型，**不在 test 上评估 v3**（保持 test 只评一次的纪律）；模型文件保留在 `models/roi_v3/resnet18_seed2027_best.pt` 作为负结果证据。
- 分析：R2 的 ROI 模型在 28 个 test 阳性上 AUROC 0.9210（CI [0.8302, 0.9814]）已达到预注册的 ≥0.85；继续加深主干或换种子没有带来可复现增益，且 test 阳性仅 28 例，任何微小提升都落在 CI 噪声内。

## B：token 置信度特征追加尝试（v3 扩展）

- 思路：在 R2 的 14 个特征（几何/图像/卡+token）上再扩展 token 统计与卡配置交互项，用 train 内 5 折 GroupKFold 选特征，LR/RF/ET 及软投票集成；阈值、复核规则与 R2 一致（20% 复核、seed 2026）。
- train CV（`tools/h2_cv_explore.py`）：最优单模型 G5_tok2_card2(rf) AUROC 0.6315 / 复核后错误率 22.31%；ET 0.6312 / 21.45%；集成 0.6352。
- test（`tools/analyze_h2_r3.py`，固定后评一次）：`G5_v3_lr` AUROC 0.6322 / 相对降幅 19.01%；v3 集成 AUROC 0.6488 / 相对降幅 20.92%。
- 对照 R2 冻结 `G5_tok_rf`：AUROC 0.6608 / 相对降幅 24.1%。**v3 未超过 R2**。
- 处置：不修改 R2 冻结结果；v3 输出保留在 `results/phase3/stats_h2_r3/`，作为“扩展特征未带来增益”的负结果记录。

## 结论

1. **R2 仍是当前最优冻结配置**：A 的 AUROC 达标但类别召回 8/28 未达 10/28（定位上限 10/28）；B 的 G5_tok_rf 达标（24.1% / AUROC 0.6608）。
2. 追加尝试的失败说明：**继续堆特征/换种子在当前 740 行 test、28 个根尖周阳性上收益不稳定**；下一步应优先扩大标注样本与更细粒度病灶框，而不是在验证集上反复试模型。
3. 与文献的关系：本工作的贡献不是 SOTA 检测精度，而是级联误差传播机制、评测审计与可复现的可靠性特征；v3 的负结果支持“不要在小样本上过度调参”的审慎结论。

## 相关文件

- R2 冻结报告：`final/report/R2_优化成果报告.md`
- R2 指标：`final/report/metrics.json` → `r2`
- v3 ROI：`tools/train_roi_v3.py`、`models/roi_v3/resnet18_seed2027_best.pt`、`results/phase3/roi/train_roi_v3.log`
- v3 B：`tools/h2_cv_explore.py`、`tools/analyze_h2_r3.py`、`results/phase3/stats_h2_r3/`
