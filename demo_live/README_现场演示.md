# 现场实时演示 UI（demo_live）

> 用途：课堂汇报时展示**真实模型**的端到端推理（不是回放）。
> 启动：双击项目根目录 `启动演示_实时推理.bat`，或：
>
> ```powershell
> cd F:\dental-vlm-project
> .\.venv\Scripts\streamlit.exe run demo_live\app.py --server.port 8502
> ```
> 打开：http://localhost:8502

## 界面功能

**Tab 1 现场推理（真实模型）**
1. 选择示例图（默认 `train_105`，DENTEX test）或上传一张全景片。
2. 点击 **① 运行 CV 检测**：
   - YOLOv8s（noflip 微调）检测牙位/病灶；
   - ResNet18 根尖周 ROI 复核（默认开启，阈值冻结 0.1）；
   - `guarded` 牙位-病灶配对；
   - 右侧显示叠加图（蓝=牙位框、绿=其他病灶、红=当前选中病灶）。
3. 在“选择病灶”里选一个已归属牙位的病灶，查看固定模板病灶卡（文本 + JSON）。
4. 选择扰动（无 / 平移 / 缩放 / 文本牙位错配）并点击 **② 生成扰动 + 调用 Qwen2.5-VL**：
   - 扰动后的图上黄框=原病灶框、红框=扰动后病灶框（VLM 实际看到的图）；
   - 右侧展示 VLM 原始输出、解析 JSON、元数据（IoU / 中心偏移 / 跨界 / 元数据）。
5. 首次调用 VLM 需约 15–20 秒加载（4bit 量化），显存峰值约 2.7 GB；同会话后续请求约 5 秒。

**Tab 2 实验结果**：R2 冻结指标（A ROI / B token 置信度 / C YOLOv8s / D 冲突臂）与图表。
**Tab 3 方法与限制**：方法路线、口径与局限，便于答辩问答。

## 课堂演示脚本（约 2 分钟）

推荐流程：
1. `train_105` → “① 运行 CV 检测” → 指出右边蓝框牙位与绿框病灶；
2. 选择 `periapical_lesion · 37`（ROI 复核后的结果）→ 扰动「平移 · horizontal · 10%」→ “② 生成扰动 + 调用 Qwen2.5-VL”；
3. 读右侧：病灶卡文本 → VLM 输出 JSON（fdi/lesion_type/diagnosis/confidence/evidence）→ 元数据（IoU、中心偏移、cross_boundary、edge_clip）；
4. 可切到 Tab 2 展示 R2 的三条改进线和未达标项。

## 依赖与模型（本机路径）

- Python 环境：`F:\dental-vlm-project\.venv`（streamlit、torch、ultralytics、transformers、accelerate、bitsandbytes 等，见 `requirements.txt`）
- 模型：
  - `models\runs_ablation\yolov8s_noflip_seed2026\weights\best.pt`
  - `models\roi\resnet18_periapical_best.pt`
  - `models\qwen2.5-vl-3b-instruct\`（本地 Qwen2.5-VL-3B-Instruct，4bit 加载）
- 数据：`data\dentex\images\`（示例图 `train_105.png` 等）

## 兜底方案（无 GPU / 无模型 / 现场环境异常）

使用已打好的回放包 `课堂演示_可运行包.zip`（解压后运行 `demo_portable\run_demo.bat`，端口 8501）：
- 不需要 GPU 与模型文件，展示的是已保存的真实运行输出（每次运行结果不变）；
- 优点：课堂零等待、可复现；缺点：不能现场换图实时推理。

## 注意

- UI 只做“展示与推理”，**不改变任何实验结论/冻结指标**；现场推理的非确定性只来自输入图片与阈值选择。
- 模型推理只在本机离线运行；不把任何数据/模型上传到外部服务。
- 如需固定阈值复现 R2 的 ROI 结果：牙位 0.05、病灶 0.10、ROI 0.10（`config/perturb.yaml` 与 `final/report/R2_优化成果报告.md`）。
