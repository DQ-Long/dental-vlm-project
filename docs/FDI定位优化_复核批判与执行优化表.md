# 牙位定位优化实验：独立复核、自我批判与执行优化表

日期：2026-12-28
审阅对象：`utils(1).zip`、`fdi_localization(1).py`、`牙位定位优化实验.md`、`最终研究报告.docx`、`期末汇报_牙科全景片误差传播_编辑式排版.pptx`
复核脚本：`tools/verify_fdi_localization.py`（原始候选缓存 `results/verification_fdi_localization/raw_test.jsonl`、`raw_val.jsonl`）
本文件记录：①独立复算结果；②批判表（组员交付 + 我方历史工作）；③已执行/进行中的优化动作与验证证据。

---

## 0　一页结论

1. **组员的核心数字可以逐项复现**：同一 YOLOv8n 权重，CPU/FP32/imgsz=1024/conf≥0.05 重新推理 103 张测试图、101 张验证图，按 md 的匹配协议重算，测试集旧配对 60/540（11.11%）→标准 guarded 116/540（21.48%），验证集 35/552 → 88/552，**与 md 逐格一致**。
2. **这是“后处理配对修复”，不是新模型**：检测框完全不重训、不改结构；提升来自“去重前候选 + 侧别约束 + IoU/margin 阈值”。它的价值是真实、可复现、已验证的，但范围窄，不能写成“模型整体更优”。
3. **标准模式把可核实的错号从 52 个降到 1 个**（273 个定位命中中：牙位正确 68→136，错误 52→1，未赋号 153→136），这是本项工作最有说服力的证据。
4. **标准模式仍未解决根尖周**：28 条根尖周源标注在病灶阈值 0.25 下仅 4 条能定位、0 条类别正确；病灶阈值降到 0.05 能定位 15 条但类别正确仅 1 条，联合命中仍为 0。瓶颈在检测/分类，不在配对。
5. **我检查出 3 类必须修的交付问题**：①旧主流程在 `detector.py` 先按 FDI 去重，若只替换配对函数、不保留原始候选，提升会从 116 掉回 88（已验证）；②`utils(1).zip` 缺少 md 引用的 tools/结果目录/环境，原命令在本机不可运行；③报告/PPT 与 metrics.json 的多处分母和口径不同（如 H1 −2.12 vs −2.00 pp、E5 95.16% vs 94.59%），缺版本与单一事实源。
6. **已执行优化**：把 guarded 配对集成进 `code/cv/detect.py`（默认 guarded，可用 `--fdi-strategy legacy` 复现旧流程）、新增 10 个单测（全过）、1 张图 schema 冒烟 0 错误；用原始候选做了 guard-band 消融（0 vs 6% 在测试集无差异）；完成 fliplr=0 对照训练（同 seed/40 epoch/batch 4/imgsz 960）：**检出总体大漲（test mAP50 0.186→0.279，联合命中 legacy 60→189/540），但根尖周变差（test AP50 0.049→0.037，低阈值定位 15/28→11/28），因此不建议直接替换主线权重，只作为检测器的候选升级与后续消融证据**。

---

## 1　独立复核：结果与口径

### 1.1 复核方法

- 权重：`models/runs/dentex_yolov8n/weights/best.pt`；推理：CPU、FP32、imgsz=1024、iou=0.7、conf=0.05（保存**去重前**原始牙框/病灶框）。
- 源标注：`data/source_a/parsed/annotations.csv`，`diagnosis_valid==True`；分母：test 540 条（107 张测试图中 103 张有病灶标注）、val 552 条（105 张中 101 张有病灶标注）。4 张/4 张无病灶图不进入当前分母（见批判表 C6）。
- 匹配：每图忽略类别与牙号，IoU≥0.50 下求**一对一最大匹配数**，再最大化总 IoU（scipy `linear_sum_assignment`，权重 1000+IoU）；定位=已匹配；类别正确=预测类别与源标注一致（预测 `periapical_radiolucency` 与源 `periapical_lesion` 为同义，已归一化）；三项全对=定位+类别+FDI 同时正确。
- 策略：legacy=先按 FDI 保首个框+旧 `assign_all` 打分法；guarded=侧别/6% guard 过滤+每 FDI 最高置信度+IoU≥0.50 且 margin≥0.10；side/mirror 为 md 消融；expanded=牙框阈值 0.05、病灶 0.25；conservative=牙框 0.05、病灶 0.45。
- 差值 95% 区间：按图配对 bootstrap 5000 次（seed 2026），**与 md 的区间略不同**（标准 +6.85~+14.26 vs md +7.04~+13.98；扩展 +18.33~+28.52 vs md +18.86~+28.06；保守 +4.63~+13.71 vs md +4.80~+13.81），因为随机种子/重采样实现不同；点估计完全一致。

### 1.2 测试集复算（分母 540）

| 策略 | 牙框阈值 | 病灶阈值 | 预测框 | 定位 | 类别正确 | 三项全对 | 联合命中率 | 赋号 | 已赋号未匹配 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧配对 legacy | 0.25 | 0.25 | 507 | 273 | 229 | 60 | 11.11% | 197 | 77 |
| 标准 guarded | 0.25 | 0.25 | 507 | 273 | 229 | 116 | 21.48% | 209 | 72 |
| 只筛侧别 side | 0.25 | 0.25 | 507 | 273 | 229 | 117 | 21.67% | 235 | 89 |
| 镜像补充 mirror | 0.25 | 0.25 | 507 | 273 | 229 | 154 | 28.52% | 310 | 116 |
| 扩展 expanded | 0.05 | 0.25 | 507 | 273 | 229 | 186 | 34.44% | 415 | 184 |
| 保守 conservative | 0.05 | 0.45 | 206 | 146 | 125 | 109 | 20.19% | 175 | 47 |

定位命中的 FDI 分布（273 条已匹配）：legacy 正确 68 / 错误 52 / 未赋号 153；guarded 136 / 1 / 136；side 137 / 9 / 127；mirror 177 / 17 / 79；expanded 218 / 13 / 42；conservative 122 / 6 / 18。**标准模式唯一错误是 37↔36 邻牙错配**（与 md 一致）。

### 1.3 验证集复算（分母 552）

legacy 35/552（6.34%）→ guarded 88/552（15.94%），side 88、mirror 124（22.46%）、expanded 182（32.97%）、conservative 100（18.12%）。与 md 中“35/552 增至 88/552”一致。

### 1.4 病种分层（测试集）

| 疾病 | 源标注 | legacy 联合 | guarded | expanded |
|---|---:|---:|---:|---:|
| 龋 caries | 335 | 25 | 42 | 94 |
| 深龋 deep_caries | 75 | 4 | 6 | 6 |
| 阻生牙 impacted_tooth | 102 | 31 | 68 | 86 |
| 根尖周 periapical_lesion | 28 | 0 | 0 | 0 |

检测端（与配对无关，IoU≥0.50 最大匹配）：病灶阈值 0.25 时定位 135/335、40/75、94/102、4/28，类别正确 127/9/93/0；阈值 0.05 时定位 275/335、68/75、101/102、15/28，类别正确 239/16/90/**1**。即根尖周在 0.05 下可定位 15/28，但类别几乎全错（1/28），联合命中 0。md 正文“降到 0.05 后 15/28 定位、1 个类别正确”成立，表格中“扩展 根尖周 0”也成立（扩展行病灶阈值仍是 0.25）。

### 1.5 fliplr=0 对照训练结果（已执行）

同 seed=2026、40 epoch、batch=4、imgsz=960、flipud=0，仅把 fliplr 从 0.5 改为 0（其余沿用原 `models/runs/dentex_yolov8n/args.yaml`）。权重：`runs/detect/models/runs_ablation/noflip_seed2026/weights/best.pt`；同协议评估：`tools/eval_ablation.py` → `results/verification_fdi_localization/ablation_val.json`；配对复核：`results/verification_fdi_localization_noflip/`。

| 指标 | 原权重 base val | noflip val | 原权重 base test | noflip test |
|---|---:|---:|---:|---:|
| 总体 mAP50 | 0.2034 | **0.3350** | 0.1860 | **0.2789** |
| 总体 mAP50-95 | 0.1388 | **0.2299** | 0.1183 | **0.1787** |
| 龋 AP50 | 0.3296 | 0.3197 | 0.3175 | 0.3011 |
| 深龋 AP50 | 0.2447 | 0.2366 | 0.2575 | 0.2571 |
| 阻生 AP50 | 0.9236 | 0.9194 | 0.9328 | 0.9279 |
| 根尖周 AP50 | **0.0919** | 0.0575 | **0.0490** | 0.0372 |
| 根尖周 P/R（val） | 0.1789 / 0.1739 | 0.1922 / 0.0936 | 0.0889 / 0.0714 | 0.0000 / 0.0000（检出 test 含更少框） |

配对复核（test/540）：base legacy 60→guarded 116；noflip legacy **189（35.0%）**→guarded **188（34.81%）**；noflip val legacy/guarded 191/552（34.6%）。noflip 的检出总数增加（test 病灶候选 507→589@0.25），FDI 错号 legacy 52→15、guarded 1→8；但根尖周低阈值定位 base 15/28→noflip 11/28、类别正确 1→0。
**结论**：fliplr=0 是关键检测改进，说明“普通水平翻转会制造左右标签噪声”的风险在本数据上成立且影响很大；但它并没有改善根尖周（反而下降），且换来更多误检框（assigned_unmatched 72→209/227）。**主线（根尖周误差传播）暂不替换权重**；把 noflip 作为“检测器候选升级”记录，待根尖周专项解决后合并进主线，并用外部数据复核。

---

## 2　批判表

| 编号 | 对象 | 批判点 | 依据/证据 | 严重度 | 应立即做的事 |
|---|---|---|---|---|---|
| C1 | 组员 md | 只有测试集后处理重算，test 集此前已用于分析（md 自述探索性再分析）；无新数据、无外部中心、无患者级去重 | md §1；本机 split 仅图级划分 | 高 | 论文中明确写“探索性、不可当临床性能”，补新数据/中心验证 |
| C2 | 组员 md | 超参与了验证集选型（0.50/0.10、0.05、0.45、6% guard band），测试集只做一次没做敏感性；guard band 是固定中线几何假设 | md §2/§3；本机消融：guard 0 vs 0.06 在 test 均为 116，前牙区未单独报告 | 中 | 报告阈值敏感性；单独报告前牙/中线区；用图像中线估计替代固定 6% |
| C3 | 组员 md | 只报联合命中，未报 precision/FP；“已赋号未匹配 72→184”可能包含误检/重复预测，没有被计入代价 | 复算表；md 自己承认不能全算牙位错误 | 中 | 加每图误报数、按类 AP、precision-recall；做误报代价分析 |
| C4 | 组员 md | 根尖周未解决且样本少（28 条） | 复算：0.25 定位 4/28、类别 0；0.05 定位 15/28、类别 1；联合 0 | 高（对课题主线） | 单独立根尖周检测/分类提升子任务（见执行表 O5） |
| C5 | 双方共同 | 原 YOLOv8n 训练 `fliplr=0.5` 普通水平翻转不会同步交换 FDI 象限标签，可能制造左右标签噪声；组员指出风险但未验证，我方训练也继承此配置 | `models/runs/dentex_yolov8n/args.yaml` fliplr=0.5；md §1；本次已做 fliplr=0 对照（§1.5）：总体 mAP 明显上升，但根尖周下降 | 中高 | 已完成对照（见 O4）；把 noflip 作为候选权重，主线根尖周暂不替换 |
| C6 | 我方历史/组员 | 指标口径与分母不统一：PPT H1 “−2.12 pp [−5.57,+0.52]”，`stats_h1/summary.json` 为 −2.00 pp [−5.4,+0.4]；PPT E5 95.16%（236/248），早前审计为 94.59%（35/37） | PPT 第 5/6 页；`results/phase3/stats_h1/summary.json`；`results/phase3/*/` | 中 | 指定单一事实源与版本日期；所有表格带 denominator/unit/seed；未解释前不写进对外材料 |
| C7 | 组员交付包 | `utils(1).zip` 含 `__pycache__`；md 引用的 `localize_panorama.py`、`cache_fdi_candidates.py`、`evaluate_fdi_candidates.py`、`check_fdi_replay.py`、`test_fdi_localization.py`、`results/localization_v2/`、`.venv-review/` 不存在，原命令不可运行 | 本机目录检查；md §5 路径 | 中 | 补全可运行包（本次已补脚本与 raw 缓存；重打 zip 时排除 pycache） |
| C8 | 组员 md/我方 | 自然批次 44 条中 19 条可核对，但该批次与 train/val 有重叠（md 自述），不能与旧模型 7/19 直接前后比 | md §4 末段 | 中 | 在独立新批次上对比；或明确标为内部一致率不算效果 |
| C9 | 我方历史 | 此前 H1/H2 主实验用标注生成框（oracle），检测/配对从未真正进入主链路，直到才出现本问题；结果对真实检测的泛化未验证 | 早前 plan/报告；“端到端 pipeline”有 gt/oracle 后端 | 高 | 把 guarded 配对设为默认（已做）；下一轮至少跑一个真实检测端到端子集 |
| C10 | 我方历史 | 最终研究报告.docx 与我方 12-15 版本同 hash（64D07B…），未包含本轮牙位定位更新；PPT 有更新数字，两文档版本不同步 | 文件 hash/时间 | 中 | 报告/PPT/指标同版本重出；对外附“版本号+生成时间+源文件” |
| C11 | 我们的集成 | `detector.py` 按 FDI 先保首个框，若只替换配对函数会把提升从 116 打回 88；且 JSON schema v1 禁止重复 tooth_id | 实测（用已存 JSON 的 188/317 牙框重算 = 88）；`schema.py` `seen_tooth` 唯一性检查 | 高 | 不改 schema 前提下加 `dedupe_teeth` 开关并在检测输出用过滤后的牙位（已做，冒烟 0 错） |
| C12 | 我方代码质量 | 过去缺少针对配对/定位的单元测试与独立复核脚本 | 本次新增 10 个 unittest 全过 | 中 | 保留 `code/cv/tests/test_fdi_localization.py` 与 `tools/verify_fdi_localization.py` |

---

## 3　执行优化表

| 编号 | 优化动作 | 解决的问题 | 具体改动/产物 | 验证结果 | 状态 |
|---|---|---|---|---|---|
| O1 | 独立复核组员实验 | 无法信任/复现 md 数字 | `tools/verify_fdi_localization.py`；`results/verification_fdi_localization/{raw_test.jsonl,raw_val.jsonl,test_summary.csv,test_by_diagnosis.csv,val_summary.csv,val_by_diagnosis.csv,*_verification.json}` | test 60→116/540、val 35→88/552，逐格一致；记录了 bootstrap 区间差异来源 | ✅ 完成 |
| O2 | 把 guarded 集成进 CV 主检测脚本 | 新配对只存在 md，未进入我的 pipeline | `code/cv/utils/fdi_localization.py`（拷贝组员实现）；`code/cv/utils/detector.py` 新增 `dedupe_teeth`；`code/cv/detect.py` 新增 `--fdi-strategy {legacy,side,mirror,guarded}`，默认 guarded，`--fdi-strategy legacy` 复现冻结流程；summary 加 `fdi_strategy` 列 | `python code/cv/detect.py --data data/dentex --format coco --backend yolo --weights models/runs/dentex_yolov8n/weights/best.pt --image-ids train_105 --conf 0.05 --imgsz 1024 --fdi-strategy guarded`：牙位框 11、病灶框 16、assigned 13/uncertain 3、schema 不合规 0；输出 `results/verification_fdi_localization/smoke_guarded/detection/train_105.json` | ✅ 完成 |
| O3 | 补单元测试 | 无回归测试 | `code/cv/tests/test_fdi_localization.py`（10 个用例：侧别、guard band、mirror、同 FDI 取最高置信、IoU/margin、确定性、schema v1 合规） | Ran 10 tests OK | ✅ 完成 |
| O4 | 去水平翻转训练对照 | 验证 fliplr=0.5 标签噪声风险 | `tools/train_noflip.py`：YOLOv8n 同 seed 2026、40 epoch、batch 4、imgsz 960、fliplr=0、flipud=0；日志 `results/verification_fdi_localization/train_noflip_v2.log`；权重实际保存于 `runs/detect/models/runs_ablation/noflip_seed2026/weights/best.pt`（project 相对路径被 ultralytics 解析到 runs/detect 下） | 已完成：test mAP50 0.1860→0.2789、mAP50-95 0.1183→0.1787；val mAP50 0.2034→0.3350；但根尖周 test AP50 0.0490→0.0372、低阈值定位 15/28→11/28、类别 1→0；配对联合命中 test legacy 60→189/540、guarded 116→188/540（见 §1.5）。结论：不替换主线权重，待根尖周专项后重新评估 | ✅ 完成 |
| O5 | 根尖周专项提升 | 28 条根尖周是主线瓶颈 | 复核确认：0.25 定位 4/28、类别 0；0.05 定位 15/28、类别 1、联合 0；计划：全片检测→根尖周局部高分辨率二次分类/检出（ROI 裁剪、负样本挖掘），单独报框召回/类别召回/每图误报 | 证据已有（by_diagnosis、perclass 结果）；模型实验待做 | 🟡 证据已固化，实验待做 |
| O6 | guard band 消融 | 6% 中线带是手工假设 | 用 `raw_test.jsonl` 重算 band 0 vs 6%：assigned 209/209、定位 273/273、联合 116/116、错号 1/1 | 本数据无差异，但不说明前牙/裁剪/偏转图安全；建议后续单独报告前牙并与中线估计对比 | ✅ 完成（结论：需谨慎） |
| O7 | 指标口径对账与文档版本 | PPT/报告/指标不一致 | 列出冲突项（C6,C10），建议以 metrics.json + 带日期的源文件为单一事实源；本次新增本复核文档 | 对账表已列；对外报告/PPT 需按确认口径重出（未改老师版） | 🟡 待确认口径后重出 |
| O8 | 可运行交付包 | 组员包缺脚本/结果/环境 | 本机已新增 `tools/verify_fdi_localization.py`、raw 缓存、summary 表、测试；重打包时排除 `__pycache__`；`.venv-review` 不提供，改注明用项目 `.venv` | 复核脚本可直接运行（本次已跑通） | ✅ 部分完成 |

---

## 4　直接建议（按投入产出排序）

1. **保留并启用 guarded 作为默认配对**（已做，`detect.py --fdi-strategy guarded`）；旧论文数字用 `legacy` 复现。发现矛盾时以 guarded 作为方法学修正，在报告中写成“后处理修正”，不写成新模型。
2. **先做 fliplr=0 对照**（进行中）：若 val/test 的 mAP 或左右侧错误明显改善，就换权重；若没有，就把 fliplr 记为无害/待查。不要同时改多个训练超参，否则归因不清。
3. **给根尖周开子任务**：当前 28 条测试标注太少，需要从 DENTEX 全部 158 条根尖周标注扩到训练/验证/测试并单独报告；方法上全片检测后 ROI 二次分类最直接。根尖周是答辩/审稿最容易被问住的点。
4. **所有对外表格统一口径**：分母（540/552/全部源标注）、单位（框/病灶/图）、匹配阈值（0.50）、配对策略（legacy/guarded/expanded）四元组必须随表出现；区间种子写进脚注。请先定 `metrics.json` 是否作为唯一事实源，再把报告/PPT按它统一重出。
5. **新数据验证**：test 已被用过，下一轮至少留一组从未看过的外部/新拆分，报告 guarded 在新数据上的 540-like 指标；否则只能停留在探索性结论。
6. **不要用 mirror**：115+ 联合命中是用合成对侧 FDI 换来的，17 个错号且违背“不强行赋号”原则，临床/答辩风险高；只在消融表里出现即可。

---

## 5　复现方式

```powershell
# 1) 复核（读取已缓存 raw 候选，无需 GPU）
.venv\Scripts\python.exe -X utf8 tools\verify_fdi_localization.py --split test
.venv\Scripts\python.exe -X utf8 tools\verify_fdi_localization.py --split val

# 2) 重新推理原始候选（CPU/FP32，约 1–2 分钟）
.venv\Scripts\python.exe -X utf8 tools\verify_fdi_localization.py --split test --infer --device cpu

# 3) 单元测试
.venv\Scripts\python.exe code\cv\tests\test_fdi_localization.py

# 4) 集成后的检测（示例）
.venv\Scripts\python.exe -X utf8 code\cv\detect.py --data data\dentex --format coco --backend yolo ^
  --weights models\runs\dentex_yolov8n\weights\best.pt --image-ids train_105 --conf 0.05 --imgsz 1024 ^
  --device cuda:0 --no-vram-check --fdi-strategy guarded --out results\verification_fdi_localization\smoke_guarded

# 5) 无翻转对照训练（已启动）
.venv\Scripts\python.exe -X utf8 tools\\train_noflip.py
```

> 备注：本文件在 2026-12-28 生成；fliplr=0 对照训练与根尖周专项是未完成项，后续需把最终结果补进本文件第 3 节。
