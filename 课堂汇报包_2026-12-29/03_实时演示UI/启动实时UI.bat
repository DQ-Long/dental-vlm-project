@echo off
chcp 65001 >nul
if exist "F:\dental-vlm-project\启动演示_实时推理.bat" (
  cd /d "F:\dental-vlm-project"
  call "启动演示_实时推理.bat"
) else (
  echo 未找到 F:\dental-vlm-project\启动演示_实时推理.bat
  echo 请先在项目根目录双击“启动演示_实时推理.bat”。
  pause
)
