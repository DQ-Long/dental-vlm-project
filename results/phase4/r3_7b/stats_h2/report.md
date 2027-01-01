# R3 H2：Qwen2.5-VL-7B-4bit token 置信度 → H2 可靠性（臂盲，test 一次性）

- 训练 1171 行 / 160 图；测试 740 行 / 103 图；基错误率 **26.89%**
- 基线 G5_blind_lr：复核后错误率 20.78%，相对降幅 22.7%
- **新 G5_tok_lr**：复核后错误率 18.41%，相对降幅 31.5%
- **新 G5_tok_rf**：复核后错误率 18.07%，相对降幅 32.8%

## 分组（复核 20%）

| 组 | 复核后错误率 | 相对降幅 |
|---|---|---|
| base_err | 26.89% | 0.0% |
| G4_blind_lr | 26.35% | 2.0% |
| G5_blind_lr | 20.78% | 22.7% |
| G4_blind_rf | 26.01% | 3.3% |
| G5_blind_rf | 20.78% | 22.7% |
| G4_tok_lr | 22.64% | 15.8% |
| G5_tok_lr | 18.41% | 31.5% |
| G4_tok_rf | 20.27% | 24.6% |
| G5_tok_rf | 18.07% | 32.8% |

## 区分度

| 模型 | 特征数 | AUROC | AUPRC | ECE | AURC | 退化 |
|---|---|---|---|---|---|---|
| G4_blind_lr | 6 | 0.5308 | 0.3076 | 0.223 | 0.252 | False |
| G5_blind_lr | 9 | 0.6479 | 0.5404 | 0.148 | 0.2009 | False |
| G4_blind_rf | 6 | 0.5171 | 0.2851 | 0.2045 | 0.2567 | False |
| G5_blind_rf | 9 | 0.6264 | 0.5324 | 0.1485 | 0.2165 | False |
| G4_tok_lr | 11 | 0.607 | 0.459 | 0.17 | 0.2244 | False |
| G5_tok_lr | 14 | 0.7493 | 0.6279 | 0.1337 | 0.1459 | False |
| G4_tok_rf | 11 | 0.7017 | 0.5407 | 0.1262 | 0.1639 | False |
| G5_tok_rf | 14 | 0.7488 | 0.6332 | 0.1359 | 0.1429 | False |

## 消融

| 特征组 | 分类器 | AUROC | 复核后错误率 | AURC |
|---|---|---|---|---|
| B0_base_blind | lr | 0.5308 | 26.35% | 0.252 |
| B1_+card_deploy | lr | 0.6479 | 20.78% | 0.2009 |
| B2_+token(no card) | lr | 0.607 | 22.64% | 0.2244 |
| B3_+card+token | lr | 0.7493 | 18.41% | 0.1459 |
| B0_base_blind_rf | rf | 0.5171 | 26.01% | 0.2567 |
| B3_+card+token_rf | rf | 0.7488 | 18.07% | 0.1429 |

## 95% CI（图级 bootstrap，1000 次，seed 2026）

| 比较 | 复核后错误率 CI | AUROC CI |
|---|---|---|
| G5_blind_lr | [0.1882, 0.2265] | [0.5946, 0.6966] |
| G5_tok_lr | [0.1642, 0.2026] | [0.6975, 0.7976] |
| G4_blind_lr | [0.2364, 0.2935] | [0.4977, 0.5662] |
| G5_tok_rf | [0.1572, 0.2013] | [0.7016, 0.7932] |
| G5_tok_lr - G5_blind_lr | [-0.0439, -0.0071] | — |
| G5_tok_lr - G4_blind_lr | [-0.1093, -0.0496] | — |
| G5_tok_rf - G5_blind_rf | [-0.053, -0.0134] | — |

## 置换重要性（G5_tok_rf）

       feature  delta_auroc
   fdi_logprob       0.1196
  card_fdi_dup       0.0535
    pos_apical       0.0227
    les_aspect       0.0116
  mean_logprob       0.0062
      les_area       0.0022
card_pos_match       0.0000
   fdi_missing       0.0000
     yolo_conf       0.0000
       img_std      -0.0007
   min_logprob      -0.0017
  mean_entropy      -0.0024
  img_contrast      -0.0036
      img_mean      -0.0104

## 判据

- 目标：G5 口径相对降幅 ≥20% 且 AUROC ≥0.65（test 一次性）。
- 实测 G5_tok_lr：rel 31.5%，AUROC 0.7493；G5_tok_rf：rel 32.8%，AUROC 0.7488。
- 负结果如实报告；token 特征来自 teacher-forcing，部署时需一次额外前向（成本另算）。