# final/ 最终交付索引（第四周，2026-12-15）

本目录是第四周全部可提交材料的入口；实验原始产物在 `results/` 与 `docs/`，索引见 `data_index/结果文件索引.md`。

| 目录/文件 | 内容 | 给谁 |
|---|---|---|
| `report/最终研究报告.docx` | 最终项目报告（9 页，含 4 图；作者 单青龙、孔祥湘湘、张锦柯；答辩 2026-12-22） | 提交/评审 |
| `report/最终研究报告.md` | 报告源文件（可 diff、可再转 docx） | 组内修改 |
| `report/参考文献.md` | 19 条已核验文献 + 引用位置对照 | 提交/评审 |
| `report/metrics.json` | 全部主数字唯一数值源 | 对数字/复算 |
| `report/figures/` | fig1_h1_arms / fig2_e8_curve / fig3_h2_groups / fig4_deploy_funnel | 报告/PPT |
| `ppt/答辩PPT.pptx` | 答辩 PPT（10 页，16:9） | 答辩 |
| `ppt/答辩大纲.md` | 逐页要点 + 时长 + 演示注意事项 | 讲者 |
| `ppt/讲稿_5min.md` | 5 分钟讲稿（约 1250 字） | 讲者 |
| `ppt/答辩备问.md` | 12 个高频问答 | 讲者 |
| `code/` | 自包含代码包：`code/`（cv/vlm/pipeline/reliability/common）+ `tools/` + `config/` + `weights/` + `requirements.txt` + `README.md` + `复现说明.md` + `LICENSE_NOTE.md` | 审阅/复现 |
| `data_index/结果文件索引.md` | 按"主交付/阶段/想找什么"组织的索引（51 条，全部校验存在） | 查结果 |
| `data_index/results_index.csv` | 机器可读索引（类别/路径/大小/说明/生成脚本） | 程序/检索 |
| `验收/4.1_批判性验收报告.md` | 6 项提交材料核对 + 10 条批判性发现与处理 + 数值抽查 | 验收 |
| `验收/项目终评.md` | 5 维度终评（A-/B+）+ 三条保留做法 + 三条待补功课 | 终评 |

## 生成脚本

- 报告 docx：`python tools/md_to_docx.py final/report/最终研究报告.md final/report/最终研究报告.docx`
- PPT：`python tools/make_ppt.py`（10 页）
- 报告图：`python tools/make_figures.py`（读 `metrics.json`）
- 数值汇总：`python tools/collect_metrics.py --out final/report/metrics.json`
- 结果索引：`python tools/make_data_index.py`

## 已知占位/待回收

- 人工盲评 105 张（`results/phase3/blind_review/`，zip 35 MB）尚未回收，报告中只写"待回收"，不写结果。
- 参考文献为联网核验版本；如组里有指定清单请替换（`参考文献.md` 首部已注明）。
- `final/code/` 不含原始数据与 VLM 权重（体积/许可原因），从项目根运行。
