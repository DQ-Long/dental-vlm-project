"""构建课堂演示可运行包 demo_portable/（回放已保存输出，无需 GPU/模型文件）。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "demo_portable"
CASE_SRC = ROOT / "results" / "phase2" / "single_test"

NEED = [
    "detection.json", "card.json", "card.txt", "card_perturbed.txt",
    "perturbation.json", "vlm_raw.txt", "vlm_meta.json", "overlay.png",
]

if PKG.exists():
    shutil.rmtree(PKG)
(PKG / "data" / "single_test").mkdir(parents=True)

shutil.copy2(ROOT / "demo_ui" / "app.py", PKG / "app.py")
shutil.copy2(ROOT / "final" / "report" / "metrics.json", PKG / "data" / "metrics.json")

kept = 0
for d in sorted(CASE_SRC.glob("*")):
    if not all((d / n).exists() for n in NEED):
        continue
    dst = PKG / "data" / "single_test" / d.name
    dst.mkdir(parents=True)
    for n in NEED:
        shutil.copy2(d / n, dst / n)
    kept += 1

(PKG / "requirements.txt").write_text(
    "streamlit==1.69.0\npandas>=2.0\n", encoding="utf-8", newline="\n"
)

(PKG / "run_demo.bat").write_text(
    "@echo off\r\n"
    "chcp 65001 >nul\r\n"
    "cd /d \"%~dp0\"\r\n"
    "where python >nul 2>nul\r\n"
    "if errorlevel 1 (\r\n"
    "  echo [错误] 未检测到 Python，请先安装 Python 3.10-3.13 并勾选 Add python.exe to PATH\r\n"
    "  pause\r\n"
    "  exit /b 1\r\n"
    ")\r\n"
    "python -c \"import streamlit, pandas\" >nul 2>nul\r\n"
    "if errorlevel 1 (\r\n"
    "  echo [首次运行] 正在安装依赖 streamlit/pandas，请保持联网 ...\r\n"
    "  python -m pip install -r requirements.txt\r\n"
    "  if errorlevel 1 (\r\n"
    "    echo [错误] 依赖安装失败，请检查网络或换用校园网/镜像后重试\r\n"
    "    pause\r\n"
    "    exit /b 1\r\n"
    "  )\r\n"
    ")\r\n"
    "python -m streamlit run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false\r\n"
    "pause\r\n",
    encoding="utf-8",
)

print(json.dumps({"pkg": str(PKG), "cases": kept}, ensure_ascii=False))
