@echo off
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo [错误] 未检测到 Python，请先安装 Python 3.10-3.13 并勾选 Add python.exe to PATH
  pause
  exit /b 1
)
python -c "import streamlit, pandas" >nul 2>nul
if errorlevel 1 (
  echo [首次运行] 正在安装依赖 streamlit/pandas，请保持联网 ...
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络或换用校园网/镜像后重试
    pause
    exit /b 1
  )
)
python -m streamlit run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false
pause
