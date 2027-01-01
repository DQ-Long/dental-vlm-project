# D9–D12 检查点：计划 vs 实际

> 第二个检查点（承 `docs/CHECKPOINT_D8.md`）。只记差异与证据，不重复周报正文。

## 1 计划 vs 实际

| 计划项（PLAN_week2 §6） | 实际 | 偏差 / 处置 |
|---|---|---|
| D9 跑 2×5（400 条） | E2 200 + E3 185 = 385 条 | 3 个单元无邻牙 → 每档 37 而非 40；按各自 n 报，不插补 |
| D10 E4 80 + E1 40 | E4 80 + E1 36 = 116 条 | 4 个单元无 gap=2 → E1 36；已注明 |
| 补跑 60/80% | E2 +80、E3 +74 = 154 条 | 计划外，为排除"剂量不足"质疑；合计 **655 条** |
| D10 `tools/week2_analysis.py` | 完成，输出 4 个文件 | 初次把剂量写死成 `[0,10,20,30,40]`，补跑后改成含 60/80 |
| D11 GEE + bootstrap | GEE(cluster=unit) + 聚类 bootstrap | 全量程下交互项从 p=0.0002 变为 p=0.71，说明 40% 时的"交互"是偶然 |
| D12 裁决报告 + 周报 | `docs/H1裁决报告.md`、`docs/周报_week2.md` | — |
| pipeline 单图冒烟 | 冷 24.6 s / 热 5.7 s / 2.62 GB | 冷启含 19 s 加载；已拆两段报 |

## 2 过程中发现并修掉的问题

| # | 问题 | 现象 | 修法 |
|---|---|---|---|
| 1 | `build_week2_inputs.py` 的 `meta.append` 写在剂量循环内 | `units.csv` 200 行（每单元 5 行） | 移到循环外 |
| 2 | `vlm_gate.build_prompt` 只查静态模板文件 | `FileNotFoundError: prompts\E1_gap2.txt` | 三级回退：命令行 > 目录 > 行内模板 |
| 3 | `mock_answer` 只认 B1–B4 | `KeyError: 'E1_gap2'` | 用 `group.split("_")[0]` 前缀匹配 |
| 4 | 补跑图片路径写死在 `inputs/img` | `FileNotFoundError: train_162__L2__d60.png` | 出图后复制到该目录（未改脚本路径约定） |
| 5 | 邻牙按 FDI 邻接 | 15/40 单元误判"无邻牙" | 改"同侧最近可见牙"，只剩 3 个真无邻牙 |
| 6 | E2_d0 与 B2 是否等价未知 | — | 40/40 预测完全一致，锚点成立 |

## 3 证据清单（可复核）

```powershell
# 655 条推理分布
.venv\Scripts\python.exe -c "import json,glob,collections;c=collections.Counter();[c.update([json.loads(l)['group']]) for f in glob.glob('results/phase2/vlm_output/*.jsonl') for l in open(f,encoding='utf-8')];print(sorted(c.items()))"
# 统计复算
.venv\Scripts\python.exe tools\week2_analysis.py
# 黑图确实是黑的
.venv\Scripts\python.exe -c "from PIL import Image; import numpy as np; a=np.asarray(Image.open('results/phase2/inputs/img/train_162__L2__black.png'));print(a.mean(), a.max(), a.shape)"
```

- `results/phase2/vlm_output/`：17 个组（E1 1 + E2 7 + E3 7 + E4 2），655 行。
- `results/phase2/analysis/`：`week2_by_dose.csv`（14 行）、`week2_e4.csv`（2 行）、`week2_stats.json`、`week2_findings.md`。
- 时延 p50 全程 4.25–4.44 s；显存 2.624 GB（单组峰值），预算 8 s / 16 GB 均满足。

## 4 未做（明确留到下周）

- 矛盾检测实验（prompt 显式要求报 conflict）——半天，见周报 §7.1。
- 局部裁剪替代全片——需要新的图像构造工具。
- 7B/32B API 对照——取决于外网许可。
- 删 `data/dentex/raw`（14 GB）——等用户确认。
