@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  牙科全景片 CV-VLM 级联误差传播研究 · 现场实时演示 UI
echo  真实模型链路：YOLOv8s + ROI ResNet18 + Qwen2.5-VL-3B(4bit)
echo ============================================================
if not exist ".venv\Scripts\streamlit.exe" (
  echo [错误] 未找到 .venv\Scripts\streamlit.exe，请先在项目根目录准备好 .venv 环境。
  pause
  exit /b 1
)
if not exist "models\qwen2.5-vl-3b-instruct" (
  echo [警告] 未找到本地 VLM 模型目录 models\qwen2.5-vl-3b-instruct，现场推理会失败。
  echo        可先用课堂演示_可运行包 的回放界面作为兜底。
  pause
)
if exist "models\qwen2.5-vl-3b-instruct" (
  echo 使用本地模型：models\qwen2.5-vl-3b-instruct
)
echo 正在启动 Streamlit（首次需 10-20 秒加载，浏览器会自动打开）...
".venv\Scripts\streamlit.exe" run demo_live\app.py --server.port 8502 --server.headless false --browser.gatherUsageStats false
pause
