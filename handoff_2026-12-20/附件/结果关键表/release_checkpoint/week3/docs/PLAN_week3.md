# 第三周执行方案（全量实验 + 统计 + 结论）

> 写于 2026-12-08，基于：阶段 2.2–2.4 的 2256 条结果、E5–E8 的 666 条补充实验、验收整改 M1–M5。
> 本文不是"把四周提示词翻译一遍"，而是**用已经测出来的数字重算容量、指出原方案里会翻车的 12 个点、给出可执行的修订版**。
> 配套文件：`docs/指标定义.md`（唯一定义源）、`docs/phase2_review.md`（第二周结论）、`docs/H1裁决报告.md`、`docs/运行手册.md`。

## 0. 一句话结论

**原方案的方向对，但三处会致命**：①"黄灯方案"只留 4 臂会直接把 H1 的统计功效砍到 0；
②3.1 的"全量"若按 678 图 × 9 臂 算，需要 **49 小时推理**，两周也跑不完；
③3.3 的 H2 在**神谕检测器（置信度恒 1.0）**下无法评估——这是第二周 G4 退化的根因，不修检测器，3.3 做出来也是假的。

修订后的第三周主线：**H1 用 116 张根尖周图做全剂量测量（不需要训练/测试划分）；H2 用 DENTEX 微调一个真检测器拿到有方差的置信度，再按图像 7:1.5:1.5 评估**。总量约 4 500 条推理 ≈ 5.5 h 挂机。

---

## 1. 现状盘点：有什么、缺什么

| 已有 | 位置 | 关键数字 |
|---|---|---|
| 全量标注（COCO） | `data/dentex/annotations/dentex_all.json` | 678 图 / 7 058 框；根尖周 **158 框 / 116 图**；龋 2 189、深龋 578、阻生 604 |
| 官方划分（按图） | `data/source_a/splits/split.json` | 493 / 105 / 107 图；根尖周 107 / 23 / **28 个单元** |
| 检测 JSON | `results/phase1/cv_output_dentex_wide/detection/` | **只有 103 个文件**（最近一次 `--limit 103`），需补跑 |
| 扰动+元数据工具 | `perturb_*.py`、`utils/perturb_common.py`、`export_metadata.py` | 已过 30 图 + 50 图两轮，字段与 `n/a` 约定见接口说明 §8.1 |
| VLM 推理 | `code/vlm/vlm_gate.py`（单臂/分组）、`pipeline.py` | 3B-NF4，4.3–4.6 s/条，峰值 2.62 GB |
| 可靠性模块 | `code/reliability/{features,model,run_reliability}.py` | 22 维特征、G1–G5、AURC、图像级 bootstrap |
| 已有结论 | `docs/phase2_review.md` | H1 不支持（跨界 0.81% vs 非跨界 2.77%，p=0.34）；H2 不支持（AUROC 0.573） |

| 缺什么 | 影响 | 补法 | 工时 |
|---|---|---|---|
| 678 图的检测 JSON | 3.1 没法起跑 | `detect.py --backend gt`（annotation→detection） | 10 min |
| **有方差的检测置信度** | H2 的 G4/G5 无意义 | 微调 YOLOv8n/s 于 `quadrant_enumeration_disease`，取 val 集 mAP 与每框 conf | **4–6 h（周一必做）** |
| 7B 权重 | 提示词指定 7B | `models/` 只有 3B；7B-NF4 约 4.5 GB 权重、8.1 GB 卡可跑但要看 max_pixels | 下载 4 h（可不下载） |
| `final_list.csv` / `config_phase2.json` | 提示词引用的路径不存在 | 由本方案生成 `data/final/*.csv` 与 `config_final.json` | 0.5 h |

---

## 2. 对四段提示词的逐条批改

| # | 位置 | 原文 | 问题 | 改成 |
|---|---|---|---|---|
| 1 | 3.1 路径 | `data/final_list.csv`、`code/pipeline/config_phase2.json` | 两个文件都不存在 | 生成 `data/final/list_h1.csv`（116 图，H1 主分析）与 `data/final/list_h2_test.csv`（107 图，H2 测试）；配置用 `code/pipeline/config_final.json` |
| 2 | 3.1 §1.1 | 黄灯方案 = 错配 2 档 + 平移 2 档 + 缩放 1.0 | 第二周结论是黄灯，但黄灯方案只剩 4 臂，**跨界样本从 124 条掉到约 30 条**，H1 直接失去检验能力；而"黄灯"的本意是"降级但不放弃" | 保留**全剂量平移**（0/20/30/40/50%，50% 覆盖 30% 那一档），错配保留 2 档，缩放保留 0.9/1.1 + 1.0 基准。理由：E6/E8 已证明"几何无效"一半来自标签不可读，H1 必须先有剂量-反应曲线才能下结论 |
| 3 | 3.1 §2.2 | `image_id_扰动类型_参数档位_序号` | 与阶段 2 的 `{image_id}_{lesion_id}_{type}_{param}` 不一致，AI 与你现有 2256 条对不上 | 沿用阶段 2 格式并加 lesion_id（接口说明 §8.1 已声明），序号段用 0 填充 |
| 4 | 3.1 §2.3 | 20 个"强制字段" | 与阶段 2 的 14 列 + 扩展列不同名（`bbox_original_x1` vs `bbox_original`，`original_tooth_fdi` vs `original_tooth`） | **两套都给**：14 强制列按 v1 名，扁平列另加 `*_x1..x2` 作为冗余视图，`metadata_diff.json` 里声明映射 |
| 5 | 3.1 §3.2 | 抽 10% 人工核对 | 64 000 行时是 6 400 条，人工不可能 | 抽 **50 条分层样本**（跨界 20 / 非跨界 20 / 错配 10）+ 全量机器校验 |
| 6 | 3.1 §3.4 | 泄漏校验：`source_image_id` 属于正式列表 | 只查"在列表里"没用；真正要查的是**图像级不跨子集** | 断言 `split.json` 里每张图只属于一个 subset，且训练图不出现在测试列表 |
| 7 | 3.1 §4 | 基于第二周平均耗时预估 | 对，但要按**臂**算（ctrl 4.3 s、g1 4.9 s）并加 8% 重试冗余 | 见 §3 容量表 |
| 8 | 3.2 模型 | `models/qwen2.5-vl-7b-instruct/` | 不存在；7B-NF4 权重 4.5 GB + 视觉塔，8.1 GB 卡在 `max_pixels=702464` 下大概率 OOM | 主实验用 **3B**（所有历史结果都是 3B，可比性）；7B 只做 200 条稳健性抽检，且必须降到 `max_pixels=300k` |
| 9 | 3.2 §2.3 | 每 50 条备份一次 | 50 条 ≈ 4 min，太频繁；且 jsonl 逐行追加本身已抗中断 | 每 **200 条**或每 15 min 备份 |
| 10 | 3.2 §3.3 | 单条超 30 s 强制终止 | 我们的 p99 是 5.4 s，30 s 只是防死锁的保险；cuda 同步下的单条无法真正超时中断，需用子进程 | 保留阈值但实现为**子进程超时**，或退化为"连续 3 条 >30 s 则重启进程" |
| 11 | 3.3 §1 | 全量元数据表按 7:1.5:1.5 划分 | 如果 3.1 的"全量"= 测试集 107 图，则**没有训练数据可分**；逻辑上必须先分再生成 | 划分对象是 **493/105/107 图**，3.1 只对测试图 + H1 图生成，训练/验证图按需再生成 |
| 12 | 3.3 §2 | 特征集与第二周一致 | 一致没错，但**神谕检测器下 `cv_conf≡1.0`**，G4 在阶段 2 已退化为 G3（AURC 0.1869=G3） | 周一先微调检测器（E10），`cv_conf` 取自真模型后处理；否则 H2 只能报"无法评估" |

---

## 3. 容量测算（决定方案能不能跑完）

单元 = 图 × 病灶。每单元每臂 1 条推理，按阶段 2 实测 **4.4 s/条**（含检测复用与建图）。

| 方案 | 图 | 单元 | 臂 | 推理条数 | 小时 |
|---|---|---|---|---|---|
| 原方案"全量" | 678 | 3 529 | 9 | 31 761 | **38.8 h** |
| 根尖周全量（H1） | 116 | 158 | 10 | 1 580 | 1.9 h |
| H1 + 全类别测试集（H2 评价） | 116 + 107 | 158 + 540 | 10 / 3 | 1 580 + 1 620 | 3.9 h |
| H2 训练侧抽样 | 160 | ~400 | 4 | 1 600 | 2.0 h |
| **合计（推荐）** | — | — | — | **≈ 4 800** | **≈ 5.9 h** |

> 关键取舍：**不追求 678 图全量**。根尖周只有 158 个单元，这是硬上限；把 3 529 个龋/阻生框也全跑一遍，只会把 6 小时变成 39 小时，而对 H1 的结论没有增量（H1 的边界效应定义在"病灶-牙位"上，与病灶类别无关，跨类别只作为稳健性）。

---

## 4. 修订后的执行方案

### 周一上午：E10 检测器最小可用（4–6 h，H2 的前提）

**为什么必须做**：第二周 G4 的 `cls_conf` 是常数 1.0，模块退化成"只看几何"，H2 因此判"不支持"——但这是**测量工具坏了**，不是假设错了。没有这一步，3.3 做出来仍然是退化结果。

```powershell
# 1) 把 DENTEX 转 YOLO 格式（病灶 4 类 + 37 个牙位类取并集，或只训"是否病灶/是否牙"二分类，先做二分类）
python tools/dentex_to_yolo.py --root data/dentex --out data/yolo_dentex --classes lesion,tooth
# 2) 微调（8.1 GB 卡：imgsz=640, batch=4, epochs=30, yolov8n 起步；yolov8s 若 OOM 降到 512）
yolo detect train data=data/yolo_dentex/data.yaml model=yolov8n.pt imgsz=640 batch=4 epochs=30 `
  project=models/runs name=dentex_yolov8n device=0 workers=2
# 3) 产出带方差的置信度
python detect.py --backend yolo --weights models/runs/dentex_yolov8n/weights/best.pt `
  --out results/phase1/cv_output_yolo_finetuned/detection --limit 0
```

验收：val mAP50 ≥ 0.55（牙位）/ 病灶 recall ≥ 0.5；检测置信度**不是常数**（标准差 > 0.05）；103 图复跑，牙位匹配率 ≥ 90%（阶段 2 用 COCO 权重时是 9/30）。

### 周一傍晚：3.1 全量扰动生产（1.5 h，不调 VLM）

```powershell
# 0) 补 678 图检测（神谕后端，给 H1 与对照用）
python detect.py --backend gt --limit 0 --out results/phase1/cv_output_gt_full/detection
# 1) 生成两张正式清单（脚本新增）
python tools/make_phase3_lists.py   # -> data/final/list_h1.csv（116 图）、list_h2_test.csv（107 图）、list_h2_train.csv（160 图抽样）
# 2) 生成扰动 + 元数据 + 任务列表（新脚本，复用 perturb_*）
python tools/build_phase3_inputs.py --config code/pipeline/config_final.json
# 3) 机器校验 + 抽样清单
python tools/audit_phase3.py        # 字段完整率、唯一性、越界、n/a、跨界一致、泄漏
```

`config_final.json` 的关键内容（**参数选型说明就写在这里**）：

| 键 | 值 | 依据 |
|---|---|---|
| `arms` | `ctrl, tr20, tr30, tr40, tr50, sc09, sc11, mis_light, mis_severe, g1_nocard` | 全剂量平移给 H1 剂量-反应；两张缩放给单调性；错配两档分离"邻牙/隔牙"；g1 是"无卡"对照 |
| `translate.levels_pct` | `[0, 20, 30, 40, 50]` | 阶段 2 实测跨界率 0.6% / 2.6% / 19.6% / 51.0% / 74.1%（20/30/40/50），覆盖从"几乎不跨"到"大部分跨" |
| `translate.directions` | `horizontal, vertical, diag45` | 只对 horizontal + diag45 记 `cross_boundary`（第二周规则） |
| `scale.ratios` | `[0.9, 1.1]` + 基准 1.0 | 0.8/1.2 在阶段 2 的 IoU 中位数 < 0.55，界外裁剪多，信噪比差 |
| `mislabel.levels` | `adjacent, gap2` | 轻度/重度 |
| `seed` | `2026` | 固定；`perturb_id` 不含随机成分，二次运行逐字节相同 |
| `detector` | `yolo_finetuned`（H2）/ `gt`（H1 对照） | 见 §2 第 12 条 |

### 周二–周三：3.2 分两批挂机（≈6 h）

| 批 | 内容 | 条数 | 预计 |
|---|---|---|---|
| A | H1 主批：116 图 × 10 臂 | 1 580 | 2.0 h |
| B | H2 训练侧 160 图 × 4 臂（ctrl/tr30/sc11/mis_adj） | 1 600 | 2.0 h |
| C | H2 测试侧 107 图 × 3 臂（ctrl/tr30/mis_adj） | 1 620 | 2.0 h |

运行方式沿用 `vlm_gate.py`（已支持 `--arm`、断点续跑、`--out` 隔离）。新增两条保护：
- **子进程超时**：单条 > 30 s 杀子进程重试 1 次（替代提示词里的"强制终止"）；
- **失败归档**：解析失败/超时/OOM 一律进 `anomaly_samples.csv` 并**保留原始文本**。

验收门槛（比提示词更严，且对齐我们的实测）：解析成功率 ≥ 0.98（阶段 2 是 1.000）、重复 `task_id` = 0、总数对平（`n_rows = n_tasks`）、原始输出文件数 = 成功条数。

### 周四：3.3 可靠性模块（3 h）

- **划分**：`split.json` 493/105/107，**按图**，测试集只在最后一轮用一次；
- **特征**：`code/reliability/features.py` 的 22 维（CV 置信度、几何、解剖、图像代理），**不加不减**；
- **模型**：LR(L2) 与 RF，验证集调参（`C ∈ {0.1,1,10}`、`n_estimators ∈ {200,500}`、`max_depth ∈ {3,6,None}`）；
- **G1–G5**：统一 20% 复核率，测试集计算，**图像级 bootstrap 2 000 次**（重采样单元=图，不是行）；
- **消融 A0–A3**：与第二周同名同义；
- **一致性**：把第三周的 G1/G2/G5 与第二周（95.7/3.7/17.9）并列，差 > 5 pp 必须解释。

**预注册门槛**：G5 − G4 ≥ 3 pp 且 95% CI 下界 > 0 → 支持 H2；否则不支持。

### 周五：3.4 统计与结论（2 h）

- H1 主模型：`error ~ arm + cross_boundary + scale(IoU) + (1|image_id)`，二项 GLMM（statsmodels GEE 或 BinomialBayesMixedGLM）；报 `cross_boundary` 的 OR 与 95% CI；
- 匹配法：按 IoU 分层（0.1 宽）后比较跨界/非跨界；
- **功效说明必须写**：158 个根尖周单元、跨界占比 15%，80% 功效下可检出的最小差异 ≈ 11–12 pp（α=0.05），因此 H1 以**效应量 + CI** 报告，不追 p 值；
- 分层：病灶大小（框面积三分位）、牙位（前/后、上/下）、扰动类型；
- 失败模式：5 类（牙位错/类别错/幻觉/漏检/格式），每类给 3 个典型案例（`perturb_id` 可点开）；
- 局限性：3B 单模型、3 类病灶、人工扰动、只评牙位归属。

### 周六：周度验收 + 第四周材料

按你给的总评审结构出一份 `docs/phase3_review.md`，并把可绘图数据表整理进 `results/phase3/stats_final/figs/`。

---

## 5. 时间表

| 日 | 上午 | 下午 | 晚上 |
|---|---|---|---|
| 周一 | E10 训练（4–6 h） | 3.1 清单+扰动+校验（1.5 h） | 批 A 挂机（2 h） |
| 周二 | 批 A 收尾 + 3.2 验收 | 批 B 挂机（2 h） | 批 C 挂机（2 h） |
| 周三 | 3.2 汇总对账 | 特征表构建 + 泄漏自检 | 3.3 训练/消融（3 h） |
| 周四 | 3.3 收尾 + 一致性 | 3.4 H1 统计 | 3.4 分层/失败模式 |
| 周五 | 图表 + 结论草稿 | 批判验收自查 | 缓冲/返工 |
| 周六 | 周度总评审 + 第四周材料清单 | — | — |

---

## 6. 风险与降级

| 风险 | 触发信号 | 降级动作 |
|---|---|---|
| 检测器训不出来（mAP50 < 0.4） | 周一 18:00 前 val mAP 不达标 | H2 改为"几何-only + 仿真置信度"并在结论里标注"检测器不可用，H2 结论仅为方法学演示"；H1 不受影响 |
| 跨界样本仍不足（< 10%） | 3.1 统计 < 150 条跨界行 | 提高平移档到 60/70%（阶段 2 已验证 50% 达 74% 跨界，60% 只会更高），并把 H1 主分析改为"按剂量分层"而非"跨界 vs 非跨界" |
| 推理超时/断电 | 批处理日志中断 | 断点续跑已内置；每批独立 `--out`，重跑只补缺失 `task_id` |
| 7B 不可用 | OOM | 主结论一律 3B；7B 只作为"模型规模"备注，不做假设检验 |
| G5−G4 仍 < 3 pp | 周四结果 | **不硬凑**：如实写"不支持"，并把 E6/E8 的"标签可读性"证据链写成机制解释——这比强行显著更有价值 |

---

## 7. 与第二周的可比性对照

| 维度 | 第二周 | 第三周（本方案） | 是否可比 |
|---|---|---|---|
| 模型 | Qwen2.5-VL-3B NF4 | 同 | ✅ |
| `max_pixels` / `max_new_tokens` | 702 464 / 96 | 同 | ✅ |
| prompt | `code/vlm/prompt.txt`（hash 记录） | 同 hash | ✅ |
| 扰动逻辑 | `config/perturb_basis_tw.yaml` | 同（新增 50% 档，其余不变） | ✅ |
| 检测后端 | 神谕（H1）/ COCO 权重（链路） | H1 神谕 + H2 微调 | ⚠️ H2 换了后端，需单列"后端"敏感性 |
| 单元定义 | 图 × 病灶框 | 同 | ✅ |
| 复核率 | 20% | 20% | ✅ |

> 唯一不可比的是 H2 的检测后端。处理办法：H2 同时报"神谕后端（退化）"与"微调后端（主）"两列，并在结论里说明差异来源。

---

## 8. 需要新写的脚本（周一开工前）

| 脚本 | 作用 | 复用 | 工时 |
|---|---|---|---|
| `tools/dentex_to_yolo.py` | COCO → YOLO（`lesion`/`tooth` 二分类），按 `split.json` 写 `train/val` txt | `utils/iodata.py` | 0.5 h |
| `tools/make_phase3_lists.py` | 生成 `data/final/list_h1.csv`（116 图）、`list_h2_test.csv`（107 图）、`list_h2_train.csv`（160 图分层抽样） | `split.json`、`dentex_all.json` | 0.5 h |
| `tools/build_phase3_inputs.py` | 按 `config_final.json` 批量生成卡 + 扰动 + 元数据 + `inference_task_list.csv` | `perturb_translate/scale/mislabel`、`utils/perturb_common`、`export_metadata` | 1.5 h |
| `tools/audit_phase3.py` | 字段完整率、`perturb_id` 唯一、越界、`n/a`、跨界一致、泄漏、总量对平 | `audit_week2.py` 改写 | 1 h |

已有的不用重写：`detect.py`（加 `--out` 即可）、三个 `perturb_*.py`、`lesion_card.py`、`export_metadata.py`、`vlm_gate.py`、`run_reliability.py`、`aggregate_batch.py`、`metrics.py`。

## 9 执行记录与勘误（滚动更新）

| 日期 | 事件 | 影响 |
|---|---|---|
| 12-09 | 3.1 扰动生产完成：116 图 / 143 单元 / 10 臂 / 1442 行；	ools/audit_3_1.py 全绿 | 扰动臂按「牙位框宽」定档（非病灶框宽），跨界率 7.7/33.8/51.5/55.4%（tr20–tr50） |
| 12-09 | 发现并修复 3 个几何/文本扰动 bug：same_arch 邻牙跨牙弓、缩放比例被当成面积比、perturb_id 跨臂重复 | 修复后扰动语义与文档一致；3.1 文档 §4.2 已更新 |
| 12-09 | H1 全量重跑（1395 行有效 / 147 单元 / 108 图）：**跨界 1.0% vs 非跨界 3.2%，差 −2.2 pp（CI [−5.3,+0.2]），GEE 完全分离** | H1 未获支持；G3 降级为设计臂，机制归因交 G5；见 docs/PHASE3_3.2_H1报告.md |
| 12-09 | 检测器评测：periapical mAP50 0.135 / 召回 40.8%（conf 0.25），置信度方差把 50 单元切成低置信 30 / 高置信 20 | 3.3 G4 的检测噪声基线成立；G2 自报置信在 0.8–0.85 窄带 → 仅作「过度自信」对照 |
| 12-10 | 3.3 H2 设计修订（rev.1）：基错误率约 4%，复核 20% 的绝对降幅上限 0.8 pp → 预注册「≥3 pp」不可达；改为并列报告**相对降幅**与 **AUROC 差值（图级 bootstrap）** | 数据不变，判据在 3.3 报告中显式标注「判据修订」 |

| 12-10 | **口径重算（见 docs/自我批判_第三周.md）**：H1 目录里 3.1 build（1378 行/143 单元）与推理（1448 行/152 单元）两套口径混放；`load_units` 未套 `cap_per_image` | 拆出 `h1_full/`，H1 主分析定为 **135 单元 / 1276 行 / 112 图**；跨界 1.12%(2/179) vs 3.24%(10/309)，差 −2.0 pp CI[−5.4,+0.4] p=0.129，MH OR 0.30 [0.06,1.58] |
| 12-10 | 统计口径修正 3 处：0 事件格 CI 退化→Wilson；各臂独立两比例→McNemar 精确检验；合并剂量→MH 分层 | 结论方向不变（H1 仍未获支持），但"不可检验"改为有区间、有分层 |
| 12-10 | H2 分析修正 2 处：`GT_CLASS` 缺 `periapical_radiolucency` 别名（27 行全判错，base_err 虚高 2.8 pp）；同分排序未定义（G2 假基线"比随机差 6.5 pp"） | 修后 G2=G1=G3≈随机；`groups_ci.csv` 复用同一 `_review_error`，CI 与点估计同源 |
| 12-10 | 新增 `tools/check_batch.py`（任务×行完整性核对）与 `tools/make_h2_doc.py`（文档拼装）；`report_h2.py` 的结论段改为数字驱动 | 防止"报告写死结论、数据变了也不变" |

## 9.3 暂停存档（2026-12-09 23:12）

- 用户要求暂停，明日继续；GPU 已释放（507 MiB / 7%），无 python 进程残留。
- 3.1、3.2、H2 test 批（740 行）已完成；H2 train 批停在 28/1212 行，可断点续跑。
- 冷启动说明书：`docs/第三周_暂停存档_20261209.md`（含四条恢复命令与两个要盯的判据数）。
- 快照：`results/phase3/release/phase3_checkpoint_20261209_2311.zip`。
