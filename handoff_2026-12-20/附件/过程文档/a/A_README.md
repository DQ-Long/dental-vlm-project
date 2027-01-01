# 牙科 VLM 误差传播课题 —— 同学 A 部分

> 数据与统计线：数据质控 / 泄露校验 / 统计评估框架 / 正式统计。
> 本目录为小组共用项目 `D:/dental-vlm-project/` 中同学 A 负责的代码与结果。

## 目录结构

```
D:/dental-vlm-project/
├── data/
│   ├── raw/dentex_hf/      # DENTEX 原始数据（HF 镜像下载，含 train/val/test 压缩包）
│   ├── parsed/             # 解析后的统一标注表（images.csv / annotations.csv）
│   └── splits/             # train/val/test 划分（split.json + *_images.csv）
├── code/
│   ├── data_audit/         # 阶段1：schema探测/解析/质检/划分/泄露校验
│   └── stats/              # 阶段2-3：指标/bootstrp/混合模型/编排
├── results/
│   ├── phase1/             # 数据可用性审查、JSON规范v1、质检表、划分日志、门禁结论
│   ├── phase2/             # 指标定义表、统计框架 dry-run 结果
│   ├── phase3/             # 正式统计结果、H1/H2 结论
│   └── phase4/             # 收尾合稿
└── models/                 # 模型权重（C 同学使用）
```

## 环境
- 解释器：`C:\Users\user\miniconda3\envs\AITong310\python.exe`（含 pandas/scipy/numpy/cv2/openpyxl）
- 本部分全部 CPU 运行；不新增任何第三方依赖（混合模型用 scipy 剖面似然实现）。

## 数据下载（一次性）

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
hf download ibrahimhamamci/DENTEX --repo-type dataset `
  --local-dir D:\dental-vlm-project\data\raw\dentex_hf `
  "DENTEX/training_data.zip" "DENTEX/validation_data.zip" "DENTEX/validation_triple.json"
```

> DENTEX 许可：CC BY-NC-SA 4.0（非商业）。引用：Hamamci et al., arXiv:2305.19112 (2023)。

## 运行顺序（同学 A 流水线）

```powershell
$py = "C:\Users\user\miniconda3\envs\AITong310\python.exe"
cd D:\dental-vlm-project\code\data_audit

# 1) 解压（把 DENTEX 三个 zip 解到 data/raw/dentex/）
# 2) 探测 schema（确认真实字段）
& $py probe_schema.py --root D:\dental-vlm-project\data\raw\dentex
# 3) 解析标注 + 统计
& $py parse_annotations.py --root D:\dental-vlm-project\data\raw\dentex
# 4) 50 张分层抽样 + 程序化初筛
& $py qc_sample.py --n 50 --seed 42
# 5) 按原图ID划分 train/val/test
& $py split_by_image.py --seed 2024
# 6) 泄露校验
& $py validate_leakage.py

cd ..\stats
# 7) 正式统计（B/C 交付 perturb_meta.csv 与 vlm_output.csv 后）
& $py run_stats.py --perturb <扰动元数据.csv> --vlm <VLM输出.csv> --outdir D:\dental-vlm-project\results\phase3
```

## 监测点 → 产出映射
| 监测点 | 产出文件 |
|---|---|
| 标注解析成功率100% | `parse_annotations.py` + `results/phase1/annotation_stats.csv` |
| 划分零泄露 | `split_by_image.py` + `validate_leakage.py` + `leakage_check_log.txt` |
| 接口覆盖 B/C 字段 | `results/phase1/JSON接口规范v1.md` |
| bootstrap 以图像为单元 | `code/stats/bootstrap.py`（cluster bootstrap） |
| 门禁结论 | `results/phase1/数据可用性审查报告.md` |

## 合规红线
- 原始影像、标注文件只存本地，绝不发送境外模型 API。
- 仅纯文本（报告、表格）可调用校内课堂 API 润色。
- 所有脚本只读本地路径；无 GPU 依赖。
