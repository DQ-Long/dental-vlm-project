# D8 检查点：计划 vs 实际（2026-12-01 22:4x）

> 用户要求"每约 1M token 找节点对一次计划"。本文件是第二周第一个检查点，只记
> **计划要求什么、实际做成什么、差在哪、下一步怎么补**，不做叙述性总结。

## 1 计划（`docs/PLAN_week2.md` §6 D8）

| # | 计划项 | 状态 | 证据 |
|---|---|---|---|
| 1 | `tools/make_blind.py`：整图置黑 / 涂抹病灶牙 | ✅ | `results/phase2/inputs/img/*__black.png`、`*__mask.png`（各 40 张） |
| 2 | 构建 E2/E3 的 2×5 输入（正确卡 / 邻牙错卡 × 0–40%） | ✅ | `vlm_input_e.jsonl` 中 E2 200 条、E3 185 条 |
| 3 | 构建 E4（黑 / 涂抹）与 E1（gap=2） | ✅ | E4 80 条、E1 36 条 |
| 4 | `code/pipeline/pipeline.py` + `config.json` | ✅ | 单图跑通（`--no-vlm` 1.1 s；含 VLM 冷启 24.6 s） |
| 5 | 单图冒烟：检测→卡→扰动→VLM→解析 | ✅ | `results/phase2/single_test/train_162_*/` |

## 2 实际产出（数字）

- 输入：**501 条**（E2 200 / E3 185 / E1 36 / E4 80），新渲染 **280 张**图（2952×1316，约 2 MB/张）。
- 组分布：`E2_d0..d40` 各 40；`E3_d0..d40` 各 37；`E1_gap2` 36；`E4_black`/`E4_mask` 各 40。
- 几何：40% 档 IoU 中位 **0.429**，**0 条越界截断**（说明平移还在图内，没被裁切污染）。
- 单元：40 个（=去重后门禁单元数）；其中 **3 个单元无邻牙**（图上只有这一颗牙）、**4 个单元无 gap=2 目标**（牙位太少）。
- 与计划差异：E3 是 37 而非 40、E1 是 36 而非 40 —— 与 m01969 批准的"保留并注明"一致，分析时按各自 n 报。

## 3 pipeline 冒烟（`train_162`，病灶 38）

| 阶段 | 结果 |
|---|---|
| 检测（gt 后端） | 牙位 2、病灶 4，读 `detection/train_162.json` |
| 病灶卡 | L2 → 38 / periapical_radiolucency |
| 扰动（mislabel） | #1，tooth 38 → 邻牙，IoU 1.0 |
| 叠加图 | 红框=扰动后框、蓝框=牙位 |
| VLM（3B-4bit） | 5111 ms，tokens_in 1326 / out 66，显存 2.623 GB，**parse ok** |
| 总计 | **24.6 s（含 19 s 模型加载）**；热路径约 **5.7 s** |

结论：检查点 3（≤15 s）在**热路径**成立；冷启动 24.6 s 不达标，按计划拆成两段报
（模型加载 19 s 是一次性成本，`--warm` 模式待 D12 补）。

## 4 发现的问题与处置

1. `vlm_gate.build_prompt` 只认 `<template_dir>/<group>.txt`，E2_d10 这类动态组名直接
   `FileNotFoundError` → 改为"命令行 > 目录 > 行内 `prompt_template`"三级回退。
2. `mock_answer` 的组名查表只认 B1–B4 → 改为前缀匹配（E1/E2/E3/E4）。
3. `build_week2_inputs.py` 的 `units.csv` 曾按剂量重复写 5 遍（200 行） → 移出循环，现 40 行。
4. 邻牙选择从"FDI 邻接"改为"同侧最近可见牙"：DENTEX 裁片常缺牙，FDI 邻接会把
   15/40 个单元误判成"无邻牙"（实为 3 个）。

## 5 下一步（D9–D12）

- D9：跑 501 条（进行中，后台 job `pwsh-d79de2365b074b9f`），预计 40 分钟。
- D10：`tools/week2_analysis.py`（已写好并在 mock 上验证）出 `week2_by_dose.csv`、`week2_e4.csv`、`week2_stats.json`、`week2_findings.md`。
- D11：GEE（cluster=unit）+ bootstrap CI + 出图。
- D12：《H1 裁决报告》+ 周报，并把 pipeline 的冷/热两段耗时补进接口文档。
