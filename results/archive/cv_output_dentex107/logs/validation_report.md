# 《CV 流水线验收报告》（5 个监测点）

> 审计时间 2026-12-01T18:27:01+0800（产物生成于 2026-12-01T18:26:36+0800）；样本 103 张 / 扰动 20124 条；backend=gt。
> 本报告由 `validate.py` 对落盘产物独立复算生成，不读取运行时的中间变量。

| 监测点 | 结论 | 关键数字 |
|---|---|---|
| 1 格式合规性 | ✅ 通过 | 抽样 20/103 张，不合规 0；病灶卡 683 张，文本/JSON 不一致 0，置信度格式违规 0 |
| 2 扰动功能完整性 | ✅ 通过 | 元数据 20124 行 / 必填字段 281736 项，空值 0；IoU 复算不一致 0/20124；跨界标记复算不一致 0/4718；跨界机制探针 未运行（可执行 `python tools/cross_probe.py`） |
| 3 性能 | ✅ 通过 | 单图检测+扰动 108.036 ms（预算 500.0 ms）；全程 14.225 s（预算 60.0 s） |
| 4 可行性阈值 | ✅ 通过 | 配对成功率 1.0000（阈值 0.6）；跨界占比 0.83%；判定 `pass` |
| 5 可复现性 | ✅ 通过 | 二次运行指纹一致；requirements.txt 存在 |

## 环境

| 项 | 值 |
|---|---|
| python | 3.13.15 |
| torch | 2.9.0+cu128 |
| cuda_available | True |
| cuda_version | 12.8 |
| gpu | NVIDIA GeForce RTX 5070 Laptop GPU |
| arch_list | ['sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120'] |
| ultralytics | 8.3.253 |
| opencv | 4.10.0 |
| yolo_smoke | yolov8x.pt @ imgsz 1024 (cuda:0) -> 32.74 ms/图 × 20 张，峰值显存 0.28 GB，未知类别 5 种 |

## 明细与异常样本

- 三类扰动不齐的图像数：15
- images_without_samples（前 5 条）：`[{"image_id": "train_115", "missing": ["mislabel"]}, {"image_id": "train_173", "missing": ["mislabel"]}, {"image_id": "train_21", "missing": ["mislabel"]}, {"image_id": "train_227", "missing": ["mislabel"]}, {"image_id": "train_230", "missing": ["mislabel"]}]`

> 说明：监测点4 通过（该 profile 的位移基准与档位能产出足够跨界样本），跨界/非跨界对照需按 IoU 分桶匹配使用。
> 机制正确性由 `tools/cross_probe.py` 单独给出证据（判定与几何预测一致率、重复判定一致性）。
