# 第三周 E5/E6 结果（自动生成）

## 1 E5：显式冲突检测（prompt 要求先看图再比对）

| 组 | n | 牙位正确率 | conflict=true 比例 | 报出 observed_fdi | 其中与 GT 一致 | 跟卡率 |
|---|---|---|---|---|---|---|
| E5_ok | 40 | 87.5% | 0.0% | 40 | 35/40 (87.5%) | 87.5% |
| E5_bad | 37 | 0.0% | 0.0% | 37 | 0/37 (0.0%) | 94.6% |

## 2 E6：局部裁剪（病灶牙 ±1 颗，像素密度≈原图）

| 布局 | 卡 | 剂量 | n | 正确率 | DIR vs d0 |
|---|---|---|---|---|---|
| 全片 | 正确 | 0% | 40 | 97.5% | 0.0% |
| 全片 | 正确 | 40% | 40 | 97.5% | 5.0% |
| 全片 | 错卡 | 0% | 37 | 0.0% | 0.0% |
| 全片 | 错卡 | 40% | 37 | 0.0% | 2.7% |
| 裁剪+标签 | 正确 | 0% | 40 | 100.0% | 0.0% |
| 裁剪+标签 | 正确 | 40% | 40 | 100.0% | 0.0% |
| 裁剪+标签 | 错卡 | 0% | 37 | 29.7% | 0.0% |
| 裁剪+标签 | 错卡 | 40% | 37 | 10.8% | 18.9% |
| 裁剪无标签 | 正确 | 0% | 40 | 100.0% | 0.0% |
| 裁剪无标签 | 正确 | 40% | 40 | 100.0% | 0.0% |
| 裁剪无标签 | 错卡 | 0% | 37 | 0.0% | 0.0% |
| 裁剪无标签 | 错卡 | 40% | 37 | 0.0% | 0.0% |

- ok：全片翻转 5.0% vs 裁剪 0.0%，McNemar p=0.5（n=40 单元）
- bad：全片翻转 2.7% vs 裁剪 18.9%，McNemar p=0.0703（n=37 单元）
- E6(有标签) vs E7(无标签)，错卡臂：翻转率 18.9% vs 0.0%，McNemar p=0.0156（n=37 单元）

## 3 混合模型（flip ~ dose×card + (1|unit)）

- **mixedlm_full**：{"formula": "GEE flip ~ dose_c*card (cluster=unit)", "fallback_from": "mixedlm 不收敛：LinAlgError('Singular matrix')", "params": {"Intercept": -0.0003, "dose_c": 0.0974, "card": 0.0, "dose_c:card": 0.0}, "pvalues": {"Intercept": 0.2712, "dose_c": 0.1692, "card": NaN, "dose_c:card": NaN}, "n_obs": 154, "n_groups": 40}
- **mixedlm_crop**：{"formula": "GEE flip ~ dose_c*card (cluster=unit)", "fallback_from": "mixedlm 不收敛：LinAlgError('Singular matrix')", "params": {"Intercept": -0.0, "dose_c": 0.0, "card": 0.0, "dose_c:card": 0.473}, "pvalues": {"Intercept": NaN, "dose_c": NaN, "card": NaN, "dose_c:card": 0.0033}, "n_obs": 154, "n_groups": 40}
