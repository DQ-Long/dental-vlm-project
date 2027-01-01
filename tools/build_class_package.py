from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "课堂汇报包_2026-12-29"
ZIP = ROOT / "课堂汇报包_2026-12-29.zip"

if PKG.exists():
    shutil.rmtree(PKG)
PKG.mkdir()

def cp(rel_src: str, dst_rel: str) -> None:
    src = ROOT / rel_src
    if not src.exists():
        raise FileNotFoundError(src)
    dst = PKG / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)

cp("final/ppt/答辩PPT_含UI链接.pptx", "01_PPT/答辩PPT_含UI链接.pptx")
cp("docs/讲稿_课堂汇报_13分钟_含UI演示_零基础版.docx", "02_讲稿/讲稿_课堂汇报_13分钟_含UI演示_零基础版.docx")
cp("docs/讲稿_课堂汇报_13分钟_含UI演示_零基础版.md", "02_讲稿/讲稿_课堂汇报_13分钟_含UI演示_零基础版.md")
cp("demo_live/app.py", "03_实时演示UI/demo_live/app.py")
cp("demo_live/README_现场演示.md", "03_实时演示UI/demo_live/README_现场演示.md")
cp("启动演示_实时推理.bat", "03_实时演示UI/启动演示_实时推理_项目根目录版本.bat")
cp("课堂演示_可运行包.zip", "04_回放兜底/课堂演示_可运行包.zip")
for name in ["R2_优化成果报告.docx", "R2_优化成果报告.md", "最终研究报告.docx", "最终研究报告.md",
             "与文献对比_进步性说明.docx", "与文献对比_进步性说明.md"]:
    cp(f"final/report/{name}", f"05_报告/{name}")
cp("final/report/metrics.json", "06_数据与证据/metrics.json")
cp("final/report/figures", "06_数据与证据/figures")
cp("docs/R2b_追加优化尝试_负结果记录.md", "06_数据与证据/R2b_追加优化尝试_负结果记录.md")
cp("final/ppt/答辩备问.md", "07_答辩/答辩备问.md")
cp("final/ppt/答辩大纲.md", "07_答辩/答辩大纲.md")

# 现场 UI 启动器：从解压位置也能找到项目根目录
launcher = """@echo off
chcp 65001 >nul
if exist "F:\\dental-vlm-project\\启动演示_实时推理.bat" (
  cd /d "F:\\dental-vlm-project"
  call "启动演示_实时推理.bat"
) else (
  echo 未找到 F:\\dental-vlm-project\\启动演示_实时推理.bat
  echo 请先在项目根目录双击“启动演示_实时推理.bat”。
  pause
)
"""
(PKG / "03_实时演示UI" / "启动实时UI.bat").write_text(launcher, encoding="utf-8")

readme = """# 课堂汇报包（2026-12-29）

## 先看这里

- **PPT**：`01_PPT/答辩PPT_含UI链接.pptx`（13 页；第 1 页与第 11 页均含 `http://localhost:8502` 超链接）
- **讲稿（零基础版，先演示后讲 PPT）**：`02_讲稿/讲稿_课堂汇报_13分钟_含UI演示_零基础版.docx`（约 13 分钟；另附 10 分钟压缩方案）
- **冻结结论**：`05_报告/`，其中 `metrics.json` 是全部数字的唯一来源
- **实时 UI**：`03_实时演示UI/`；**回放兜底**：`04_回放兜底/课堂演示_可运行包.zip`

## 现场演示怎么开

1. 在展厅电脑上保持项目目录为 `F:\\dental-vlm-project`，把 `.venv`、`models` 带齐（同机课室演示时已具备）。
2. 双击 `03_实时演示UI/启动实时UI.bat`（或项目根目录的 `启动演示_实时推理.bat`）。
3. 浏览器打开 `http://localhost:8502`。
4. 演示流程：选 `train_105` → ① 运行 CV 检测 → 选 `periapical_lesion · 37` → 扰动「平移 · horizontal · 10%」→ ② 生成扰动 + 调用 Qwen2.5-VL → 右侧依次读病灶卡、VLM JSON、元数据。
5. 兜底：若 GPU/网络/模型文件不可用，解压 `04_回放兜底/课堂演示_可运行包.zip`，运行 `demo_portable\\run_demo.bat`（端口 8501，回放已保存输出）。

## 一句话结论（答辩口径）

我们没有宣称 SOTA：YOLOv8s test mAP50 0.3208（文献 DENTEX ~0.76、公开预印本 YOLOv11m 0.557）；我们贡献的是**级联误差传播机制、可控扰动、可靠性复核与完整可复算的评测流水线**，且 H1 未检验出“跨界显著改变准确率”，R2b 继续优化也低于 R2 冻结版本。所有负结果都保留在 `06_数据与证据/`。

## 文件清单

| 目录 | 内容 |
|---|---|
| 01_PPT | 含 UI 超链接的课堂汇报 PPT（13 页） |
| 02_讲稿 | 13 分钟讲稿 docx/md（零基础版，先现场运行再讲 PPT） |
| 03_实时演示UI | demo_live 代码、说明、启动器 |
| 04_回放兜底 | 离线回放包（5 案例，无需 GPU） |
| 05_报告 | 最终研究报告、R2 成果报告、文献对比、参考文献 |
| 06_数据与证据 | metrics.json、4 张图、R2b 负结果记录 |
| 07_答辩 | 答辩备问、答辩大纲 |
"""
(PKG / "00_先看这里_课堂汇报包说明.md").write_text(readme, encoding="utf-8")

if ZIP.exists():
    ZIP.unlink()
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(PKG.rglob("*")):
        if p.is_file():
            z.write(p, PKG.name / p.relative_to(PKG))
with zipfile.ZipFile(ZIP) as z:
    print("entries:", len(z.namelist()), "| corrupt:", z.testzip(), "| MB:", round(ZIP.stat().st_size / 1e6, 2))
print("pkg:", PKG)
