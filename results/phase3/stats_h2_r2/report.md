# R2 B2：VLM token 置信度 → H2 可靠性（臂盲，test 一次性）

- 训练 1171 行 / 160 图；测试 740 行 / 103 图；基错误率 **26.49%**
- 基线 G5_blind_lr：复核后错误率 22.64%，相对降幅 14.5%
- **新 G5_tok_lr**：复核后错误率 21.28%，相对降幅 19.6%
- **新 G5_tok_rf**：复核后错误率 20.10%，相对降幅 24.1%

## 分组（复核 20%）

| 组 | 复核后错误率 | 相对降幅 |
|---|---|---|
| base_err | 26.49% | 0.0% |
| G4_blind_lr | 24.83% | 6.3% |
| G5_blind_lr | 22.64% | 14.5% |
| G4_blind_rf | 25.68% | 3.1% |
| G5_blind_rf | 22.97% | 13.3% |
| G4_tok_lr | 23.82% | 10.1% |
| G5_tok_lr | 21.28% | 19.6% |
| G4_tok_rf | 22.13% | 16.5% |
| G5_tok_rf | 20.10% | 24.1% |

## 区分度

| 模型 | 特征数 | AUROC | AUPRC | ECE | AURC | 退化 |
|---|---|---|---|---|---|---|
| G4_blind_lr | 6 | 0.5367 | 0.2897 | 0.2398 | 0.2438 | False |
| G5_blind_lr | 9 | 0.5909 | 0.4212 | 0.2372 | 0.223 | False |
| G4_blind_rf | 6 | 0.5224 | 0.2939 | 0.2223 | 0.2521 | False |
| G5_blind_rf | 9 | 0.5736 | 0.417 | 0.209 | 0.2336 | False |
| G4_tok_lr | 11 | 0.5743 | 0.4108 | 0.2236 | 0.2394 | False |
| G5_tok_lr | 14 | 0.6387 | 0.5002 | 0.2196 | 0.2011 | False |
| G4_tok_rf | 11 | 0.6271 | 0.4486 | 0.1917 | 0.2136 | False |
| G5_tok_rf | 14 | 0.6608 | 0.5429 | 0.1975 | 0.2052 | False |

## 消融

| 特征组 | 分类器 | AUROC | 复核后错误率 | AURC |
|---|---|---|---|---|
| B0_base_blind | lr | 0.5367 | 24.83% | 0.2438 |
| B1_+card_deploy | lr | 0.5909 | 22.64% | 0.223 |
| B2_+token(no card) | lr | 0.5743 | 23.82% | 0.2394 |
| B3_+card+token | lr | 0.6387 | 21.28% | 0.2011 |
| B0_base_blind_rf | rf | 0.5224 | 25.68% | 0.2521 |
| B3_+card+token_rf | rf | 0.6608 | 20.10% | 0.2052 |

## 95% CI（图级 bootstrap，1000 次，seed 2026）

| 比较 | 复核后错误率 CI | AUROC CI |
|---|---|---|
| G5_blind_lr | [0.2041, 0.2496] | [0.5534, 0.6335] |
| G5_tok_lr | [0.1864, 0.2304] | [0.5935, 0.6866] |
| G4_blind_lr | [0.2334, 0.2663] | [0.5054, 0.5704] |
| G5_tok_rf | [0.1772, 0.22] | [0.6178, 0.7086] |
| G5_tok_lr - G5_blind_lr | [-0.0354, 0.0017] | — |
| G5_tok_lr - G4_blind_lr | [-0.0639, -0.0202] | — |
| G5_tok_rf - G5_blind_rf | [-0.0511, -0.0134] | — |

## 置换重要性（G5_tok_rf）

       feature  delta_auroc
   fdi_logprob       0.0667
  card_fdi_dup       0.0624
  mean_logprob       0.0139
    les_aspect       0.0131
     yolo_conf       0.0043
      img_mean       0.0019
      les_area       0.0003
   min_logprob       0.0003
   fdi_missing       0.0000
card_pos_match       0.0000
  mean_entropy      -0.0003
    pos_apical      -0.0007
       img_std      -0.0008
  img_contrast      -0.0022

## 判据

- 目标：G5 口径相对降幅 ≥20% 且 AUROC ≥0.65（test 一次性）。
- 实测 G5_tok_lr：rel 19.6%，AUROC 0.6387；G5_tok_rf：rel 24.1%，AUROC 0.6608。
- 负结果如实报告；token 特征来自 teacher-forcing，部署时需一次额外前向（成本另算）。