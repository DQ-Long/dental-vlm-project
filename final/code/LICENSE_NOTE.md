# 许可与免责声明（LICENSE_NOTE）

本代码包为课程项目 / 研究用途的快照，**不构成临床诊断建议**，不得直接用于临床决策。

## 数据

- **DENTEX**（Hamamci et al., arXiv:2305.19112）：按 **CC BY-NC-SA 4.0**（署名-非商业性使用-相同方式共享）发布，**仅限研究/教学用途**。
  - 本项目对 DENTEX 原图与标注的派生格式（COCO / YOLO / 列表 CSV）同样遵循 CC BY-NC-SA 4.0。
  - 数据不在本代码包内；请从官方渠道获取并遵守其原始许可。

## 模型

- **Qwen2.5-VL-3B-Instruct**（阿里云 / Qwen Team）：Apache License 2.0。
  - 本项目以 4-bit NF4 量化加载做推理，未修改模型结构；权重不随本代码包分发。
- **Ultralytics YOLOv8**：**AGPL-3.0**。本项目仅用于研究/教学；如需商业使用须另行处理 AGPL 合规。
- **DENTEX 上微调的检测器权重**（`weights/dentex_yolov8n_best.pt`）：由 YOLOv8 在 DENTEX 数据上训练得到，同时受 AGPL-3.0 与 CC BY-NC-SA 4.0 的约束，仅随本包用于研究复现。

## 代码

- 本项目自写代码（`code/`、`tools/`、`config/`）可随项目文档一并提交与审阅；引用、再分发请署名。
- 第三方依赖（torch、transformers、scikit-learn、statsmodels 等）遵循各自许可，见各包 LICENSE。

## 引用

如使用本项目的流水线、扰动设计或评测代码，请引用：

1. Hamamci I E, et al. DENTEX: An abnormal tooth detection with dental enumeration and diagnosis benchmark for panoramic X-rays. arXiv:2305.19112, 2023.
2. Qwen Team. Qwen2.5-VL technical report. arXiv:2502.13923, 2025.
3. 本项目最终研究报告（`final/report/最终研究报告.docx`），2026-12。
