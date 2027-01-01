# -*- coding: utf-8 -*-
"""生成交接包（附件 + 初稿 docx/pptx + zip）。
用法：python tools/build_handoff.py
"""
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.shared import RGBColor as DocxRGB
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "handoff_2026-12-20"
ATT = PKG / "附件"
BANNER = "【初稿 · 未定稿】本稿为 2026-12-20 交接时生成的初稿，数字与表述仍待组员与下一个模型核验（已知待修项见 handoff_2026-12-20/02_工作进程核对与核验清单.md §D）；请勿直接作为答辩定稿提交。"
BANNER_MD = f"> **【初稿 · 未定稿】** 本文件为 2026-12-20 交接时的**初稿**，数字与表述仍待下一个模型核验与组员确认（已知待修项见 `handoff_2026-12-20/02_工作进程核对与核验清单.md` §D）。请勿直接作为答辩定稿提交。\n\n"


def copy_tree(src: Path, dst: Path, ignore_names=("__pycache__",)):
    def ign(dir_, names):
        out = [n for n in names if n in ignore_names or n.endswith(".pyc")]
        return out

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ign)


def main():
    PKG.mkdir(exist_ok=True)
    ATT.mkdir(exist_ok=True)

    # ---- 05 论文初稿（md + docx）----
    src_md = ROOT / "final" / "report" / "最终研究报告.md"
    text = src_md.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    # 在第一行标题后插入 banner
    if lines and lines[0].startswith("#"):
        out = lines[0] + "\n" + BANNER_MD + "".join(lines[1:])
    else:
        out = BANNER_MD + text
    md_out = PKG / "05_初稿_论文_【初稿未定稿】_2026-12-20.md"
    md_out.write_text(out, encoding="utf-8", newline="\n")

    src_docx = ROOT / "final" / "report" / "最终研究报告.docx"
    doc = Document(str(src_docx))
    first = doc.paragraphs[0] if doc.paragraphs else None
    p = first.insert_paragraph_before() if first is not None else doc.add_paragraph()
    run = p.add_run(BANNER)
    run.bold = True
    run.font.size = Pt(10)
    run.font.color.rgb = DocxRGB(0xC0, 0x00, 0x00)
    for sec in doc.sections:
        hp = sec.header.paragraphs[0] if sec.header.paragraphs else sec.header.add_paragraph()
        if hp.text.strip():
            hp.text = hp.text.rstrip() + " · 初稿（未定稿）2026-12-20"
        else:
            hp.text = "初稿（未定稿）· 2026-12-20 交接 · 请勿直接提交"
        if hp.runs:
            hp.runs[0].font.size = Pt(9)
            hp.runs[0].font.color.rgb = DocxRGB(0xC0, 0x00, 0x00)
    docx_out = PKG / "05_初稿_论文_【初稿未定稿】_2026-12-20.docx"
    doc.save(str(docx_out))

    # ---- 06 答辩 PPT 初稿 ----
    src_pptx = ROOT / "final" / "ppt" / "答辩PPT.pptx"
    prs = Presentation(str(src_pptx))
    sw, sh = prs.slide_width, prs.slide_height
    for i, slide in enumerate(prs.slides):
        tb = slide.shapes.add_textbox(sw - Inches(2.35), sh - Inches(0.34), Inches(2.25), Inches(0.28))
        tf = tb.text_frame
        tf.text = "初稿（未定稿）2026-12-20"
        para = tf.paragraphs[0]
        para.alignment = PP_ALIGN.RIGHT
        para.font.size = Pt(10)
        para.font.bold = True
        para.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
    pptx_out = PKG / "06_初稿_答辩PPT_【初稿未定稿】_2026-12-20.pptx"
    prs.save(str(pptx_out))

    # ---- 附件 ----
    copy_tree(ROOT / "docs", ATT / "过程文档", ignore_names=("__pycache__", "_h2_preamble.md"))
    (ATT / "过程文档" / "_h2_preamble.md").unlink(missing_ok=True)

    src_rep = ATT / "论文初稿源文件"
    src_rep.mkdir(exist_ok=True)
    for f in ("最终研究报告.md", "参考文献.md", "metrics.json"):
        shutil.copy2(ROOT / "final" / "report" / f, src_rep / f)
    copy_tree(ROOT / "final" / "report" / "figures", src_rep / "figures")

    src_ppt = ATT / "答辩源文件"
    src_ppt.mkdir(exist_ok=True)
    for f in ("答辩大纲.md", "讲稿_5min.md", "答辩备问.md"):
        shutil.copy2(ROOT / "final" / "ppt" / f, src_ppt / f)

    copy_tree(ROOT / "final" / "code", ATT / "代码包final")

    copy_tree(ROOT / "final" / "data_index", ATT / "验收与索引" / "data_index")
    copy_tree(ROOT / "final" / "验收", ATT / "验收与索引" / "验收")
    shutil.copy2(ROOT / "final" / "README.md", ATT / "验收与索引" / "final_README.md")

    envd = ATT / "环境"
    envd.mkdir(exist_ok=True)
    for f in ("requirements.txt", "README.md"):
        shutil.copy2(ROOT / f, envd / f)
    (ATT / "工具").mkdir(exist_ok=True)
    for f in ("handoff_manifest.py", "build_handoff.py"):
        shutil.copy2(ROOT / "tools" / f, ATT / "工具" / f)

    # ---- 结果关键表 ----
    rk = ATT / "结果关键表"
    rk.mkdir(exist_ok=True)
    p3 = ROOT / "results" / "phase3"
    for sub in ("stats_h1", "stats_h2", "analysis"):
        copy_tree(p3 / sub, rk / sub)
    (rk / "triage").mkdir(exist_ok=True)
    for f in ("units.csv", "cost_benefit.csv"):
        shutil.copy2(p3 / "triage" / f, rk / "triage" / f)
    for sub in ("vlm_output", "vlm_output_hi"):
        f = p3 / "triage" / sub / "triage_summary.json"
        if f.exists():
            shutil.copy2(f, rk / "triage" / f"triage_summary_{sub}.json")
    p3root = rk / "phase3_根级"
    p3root.mkdir(exist_ok=True)
    for f in ("detector_eval.json", "detector_eval_lowconf.json", "detector_per_image.csv",
              "leakage_report.json", "leakage_report.md", "seed_manifest.json", "yolo_dataset_report.json"):
        if (p3 / f).exists():
            shutil.copy2(p3 / f, p3root / f)
    if (p3 / "inputs" / "meta.csv").exists():
        shutil.copy2(p3 / "inputs" / "meta.csv", p3root / "meta.csv")
    ns = p3 / "natural_run" / "natural_summary.csv"
    if ns.exists():
        shutil.copy2(ns, rk / "natural_summary.csv")
    copy_tree(p3 / "release", rk / "release_checkpoint")

    p1 = ROOT / "results" / "phase1" / "cv_output_dentex"
    p1d = rk / "phase1_关键"
    p1d.mkdir(exist_ok=True)
    for rel in ("logs/validation_report.md", "logs/validation_report.json", "logs/run_summary.json",
                "logs/cross_probe_summary.json", "detection/detection_summary.csv",
                "perturbations/feasibility_report.json", "perturbations/translate_summary.csv",
                "perturbations/scale_summary.csv"):
        s = p1 / rel
        if s.exists():
            shutil.copy2(s, p1d / s.name)
    p2 = ROOT / "results" / "phase2"
    p2d = rk / "phase2_关键"
    p2d.mkdir(exist_ok=True)
    for rel in ("reliability/summary.json", "reliability/ablation.csv", "reliability/by_arm.csv",
                "reliability/groups.csv", "reliability/importance.csv",
                "single_test/summary.csv", "single_test_serve/serve_report.json"):
        s = p2 / rel
        if s.exists():
            shutil.copy2(s, p2d / s.name)

    print("附件构建完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
