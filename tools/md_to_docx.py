"""md_to_docx.py —— 简易 Markdown → DOCX 转换（报告用，不依赖 pandoc）。

支持：#/##/### 标题、段落、- 列表、1. 编号列表、> 引用、![alt](图) 插图、| 表格 |、--- 分隔。
用法：python tools/md_to_docx.py <in.md> <out.docx>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def set_cn_font(run, name="宋体", size=None, bold=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_inline(par, text, size=10.5, color=None):
    """把 **粗体** 与 `代码` 拆成 run。"""
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2])
            set_cn_font(r, "宋体", size, True)
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1])
            set_cn_font(r, "Consolas", size - 1)
        else:
            r = par.add_run(part)
            set_cn_font(r, "宋体", size)
        if color:
            r.font.color.rgb = color


def set_doc_styles(doc):
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        h = doc.styles[name]
        h.font.name = "黑体"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = None
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.4)
        sec.top_margin = sec.bottom_margin = Cm(2.4)


def convert(md_path: Path, out_path: Path):
    doc = Document()
    set_doc_styles(doc)
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                alt, rel = m.group(1), m.group(2)
                img = (md_path.parent / rel).resolve()
                if img.exists():
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(str(img), width=Cm(15.5))
                    cap = doc.add_paragraph()
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    add_inline(cap, alt or img.stem, size=9)
                else:
                    doc.add_paragraph(f"[缺少图片: {rel}]")
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(lines[j].strip())
                j += 1
            data = [[c.strip() for c in r.strip("|").split("|")] for r in rows if not re.match(r"^\|[\s:\-|]+\|$", r.strip())]
            if data:
                ncol = max(len(r) for r in data)
                table = doc.add_table(rows=len(data), cols=ncol)
                table.style = "Table Grid"
                for ri, row in enumerate(data):
                    for ci in range(ncol):
                        cell = table.cell(ri, ci)
                        cell.text = ""
                        p = cell.paragraphs[0]
                        add_inline(p, row[ci] if ci < len(row) else "", size=9)
                        if ri == 0:
                            for rn in p.runs:
                                rn.bold = True
                doc.add_paragraph()
            i = j
            continue
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 3")
            add_inline(p, line[4:], size=12)
        elif line.startswith("## "):
            p = doc.add_paragraph(style="Heading 2")
            add_inline(p, line[3:], size=14)
        elif line.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, line[2:], size=16)
        elif line.strip() == "---":
            pass
        elif line.startswith("> "):
            p = doc.add_paragraph()
            add_inline(p, line[2:], size=9)
            for r in p.runs:
                r.italic = True
        elif re.match(r"^\s*[-*] ", line):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, re.sub(r"^\s*[-*] ", "", line))
        elif re.match(r"^\s*\d+\. ", line):
            p = doc.add_paragraph(style="List Number")
            add_inline(p, re.sub(r"^\s*\d+\. ", "", line))
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(21)
            add_inline(p, line.strip())
        i += 1
    # 页脚页码
    for sec in doc.sections:
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = ftr.add_run()
        fld = r._element.makeelement(qn("w:fldSimple"), {qn("w:instr"): "PAGE"})
        r._element.append(fld)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[md_to_docx] {md_path} -> {out_path}")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
