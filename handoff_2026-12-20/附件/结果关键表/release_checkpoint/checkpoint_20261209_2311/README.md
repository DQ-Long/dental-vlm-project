# 第三周发布包（checkpoint_20261209_2311）

生成：2026-12-09T23:12:09

## 内容

| 目录 | 内容 |
|---|---|
| `code/` | 跑出本周结果的脚本与配置（清单见 `../week3_code_manifest.csv`，含 sha256） |
| `stats/` | H1/H2 统计产物、检测器评测、泄漏校验、随机种子清单 |
| `docs/` | 3.1–3.4 四份阶段报告 + 周计划 |
| `env/` | requirements 与版本快照 |

## 复现三步

```powershell
pip install -r env/requirements.txt
# 1) 两个机制/可靠度批次（各 2 分片）
.venv\Scripts\python.exe code\batch_phase2.py --config code\config_h1.json --shard 0/2
.venv\Scripts\python.exe code\batch_phase2.py --config code\config_h1.json --shard 1/2
# 2) 分析（统计口径与报告一致）
.venv\Scripts\python.exe code\analyze_h1.py --run results/phase3/perturbations_full --out results/phase3/stats_h1
.venv\Scripts\python.exe code\analyze_h2.py --test results/phase3/h2_test_full --train results/phase3/h2_train_full
```

## 不打包

模型权重（`models/`，7.3 GB）、原始图像（`data/`）、逐行推理日志（`*/vlm_output/`）：体积大且可由上述脚本重跑。

缺失（未生成或路径不同）：['results/phase3/detector_eval', 'docs/PHASE3_3.3_H2报告.md', 'docs/PHASE3_3.4_系统评估.md']