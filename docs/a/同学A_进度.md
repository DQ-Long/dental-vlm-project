# 同学 A 工作进度与待办（牙科 VLM 误差传播课题）

> 更新日期：2026-12-01　数据：DENTEX 单数据集（705 张病灶训练集已下载、解析、划分完毕）

## 一、已完成（可交付）

### 阶段 1（数据与标签审查）✅ 全部完成，真实数据驱动

| 交付物 | 文件 | 结果摘要 |
|---|---|---|
| 数据可用性审查报告 | `results/phase1/数据可用性审查报告.md` | 705 图 / 3529 病灶框（=3456 去重牙位）/ FDI合法率 100% |
| JSON接口规范v1 | `results/phase1/JSON接口规范v1.md` | 九字段覆盖、像素坐标系、FDI集合 |
| 样本质检表 | `results/phase1/qc_table.xlsx` | 50 张分层抽样 + 程序化初筛（多标签重叠 66 牙、真重复框 6） |
| 数据划分脚本+日志 | `code/data_audit/split_by_image.py` + `split_log.txt` | 493/105/107（70/15/15），按原图ID分层 |
| 泄露校验 | `code/data_audit/validate_leakage.py` + `leakage_check_log.txt` | ✅ 零泄露 |
| 门禁结论 | `results/phase1/门禁结论.md` | **原方案可行**（可靠样本 678≥20，FDI合法率 1.0） |

**三个关键数字**：可靠样本 **678**；仅文本错配 **0**；不可用 **27**（无病灶标注的健康片）。

### 阶段 2（泄露校验 + 统计框架）✅ 框架完成，模拟数据已跑通

| 交付物 | 文件 |
|---|---|
| 评估指标定义表 | `results/phase2/评估指标定义表.md` |
| 统计脚本框架 | `code/stats/{metrics,bootstrap,mixedlm,run_stats}.py` |
| 框架 dry-run（模拟数据，已标注） | `results/phase2/{sim_perturb_meta,sim_vlm_output,primary_metrics,bootstrap_ci,mixed_model,...}.csv` |
| 泄露复核 | 复用 `validate_leakage.py`（已通过） |

框架验证结果（模拟数据，注入跨界→错误效应）：ABS=0.168（95%CI 不含0）、混合模型 `cross_boundary` β=0.144（p=0.014）——证明统计逻辑正确，待 B/C 真实数据替换。

## 二、待办（依赖 B、C 同学）

### 阶段 3（正式统计与结论）⏳ 需 B/C 交付
A 侧代码已就绪（`run_stats.py`），等两表到位即一键出结果：
1. **B 交付**：全量扰动元数据表 `perturb_meta.csv`（列见 `JSON接口规范v1.md` §3，含 `source_image_id/perturb_id/perturb_type/iou/offset_px/scale_ratio/cross_boundary/gt_fdi/gt_lesion`）
2. **C 交付**：VLM 原始输出表 `vlm_output.csv`（列：`perturb_id/pred_fdi/pred_lesion/confidence/evidence`）
3. A 执行：`run_stats.py --perturb ... --vlm ... --outdir results/phase3` → 主要终点 G5 vs G4、H1（ABS+跨界/非跨界+混合模型系数）、分层分析、绘图数据源、局限性、结果初稿。

### 阶段 4（收尾合稿）⏳ 需前三周正式结果
产出：口径统一、最终研究报告、参考文献、答辩PPT大纲、3分钟讲稿。红线：数字可回溯、不显著如实写、AI辅助声明、合规说明。

## 三、已发现的关键约束（已写入报告）
1. **病灶框为牙位级整牙框**（非像素级病灶分割）→「精细框扰动」解释粒度受限，H1 需据此措辞。
2. **DENTEX 一诊断一框**：同牙多病灶会产生重叠框（66 牙多标签），统计须区分「诊断实例 3529」与「去重牙位 3456」。
3. **GPU 12GB < 规范 20GB**：C 同学 7B 4bit 有 OOM 风险，建议 3B 或降分辨率。
4. 训练集含 27 张无病灶标注的健康片，不可用于病灶级扰动（已归入「不可用」）。

## 四、复现命令
```powershell
$py = "C:\Users\user\miniconda3\envs\AITong310\python.exe"
cd D:\dental-vlm-project\code\data_audit
& $py parse_annotations.py
& $py qc_sample.py --n 50 --seed 42
& $py split_by_image.py --seed 2024
& $py validate_leakage.py
& $py generate_reports.py
cd ..\stats
& $py run_stats.py --perturb <B的perturb_meta.csv> --vlm <C的vlm_output.csv> --outdir D:\dental-vlm-project\results\phase3
```
