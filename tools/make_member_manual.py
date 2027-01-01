"""make_member_manual.py —— 生成单文件自包含手册（组员只需这一个 Word）。

内容：学习路线 + 01 入门 + 02 速查卡 + 04 术语表 + 文献依据核验 + 来源许可摘要
      + 20 张练习（每图配填写表）+ 练习答案与答案图
      + 105 张盲评图（3 组，每图配填写表）+ 盲评规则 + 附录
不含 _key 答案。输出：education/全景片读片学习手册.docx
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
EDU = ROOT / "education"
BLIND = ROOT / "results" / "phase3" / "blind_review"
OUT = EDU / "全景片读片学习手册.docx"

FILL_FIELDS = ["有无\n(有/无)", "病灶1牙位\n(FDI)", "病灶1位置", "病灶2牙位\n(FDI)",
               "病灶2位置", "把握度\n(1-5)", "备注"]

SUB = [
    ("`来源与许可.md`", "本手册第一部分 6 节"),
    ("`文献依据核验.md`", "本手册第一部分 5 节"),
    ("`02_根尖周透射影判读卡.md`", "本手册第一部分 3 节速查卡"),
    ("`03_盲评任务操作手册.md`", "本手册第三部分 10 节"),
    ("`01_全景片读片入门.md`", "本手册第一部分 2 节"),
    ("`双盲阅片说明.docx`", "本手册第三部分 10 节"),
    ("`results/phase3/blind_review/双盲阅片说明.docx`", "原始双盲阅片说明"),
    ("不看 `_key`", "不看任何答案"),
    ("与 `_key/mapping.csv` 中的 GT 对照", "与组织者保存的 GT 答案表对照"),
]


def set_cn_font(run, name="宋体", size=None, bold=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_inline(par, text, size=10.5, color=None, bold_all=False):
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2])
            set_cn_font(r, "宋体", size, True)
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1])
            set_cn_font(r, "Consolas", size - 1, bold_all or None)
        else:
            r = par.add_run(part)
            set_cn_font(r, "宋体", size, bold_all or None)
        if color:
            r.font.color.rgb = color


def set_doc_styles(doc):
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(10.5)
    st.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12), ("Heading 4", 11)):
        h = doc.styles[name]
        h.font.name = "黑体"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = None
        h.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "黑体")
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.2)


def add_h(doc, level, text):
    p = doc.add_paragraph(style=f"Heading {level}")
    add_inline(p, text, size={1: 16, 2: 14, 3: 12, 4: 11}[level])
    return p


def add_page(doc):
    doc.add_page_break()


def add_table(doc, data, header=True, size=9, widths=None):
    if not data:
        return None
    ncol = max(len(r) for r in data)
    table = doc.add_table(rows=len(data), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(data):
        for ci in range(ncol):
            cell = table.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, row[ci] if ci < len(row) else "", size=size)
            if ri == 0 and header:
                for rn in p.runs:
                    rn.bold = True
    if widths:
        for row in table.rows:
            for ci, w in enumerate(widths):
                if ci < ncol:
                    row.cells[ci].width = Cm(w)
    doc.add_paragraph()
    return table


def add_md(doc, text, level_shift=1, base_dir=EDU):
    """把 md 文本写入 docx：H1→Heading (1+shift)，H2→(2+shift)…"""
    for old, new in SUB:
        text = text.replace(old, new)
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.strip().startswith("```"):
            j = i + 1
            block = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                block.append(lines[j])
                j += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            for k, b in enumerate(block):
                r = p.add_run(b)
                set_cn_font(r, "Consolas", 8.5)
                if k < len(block) - 1:
                    r.add_break()
            i = j + 1
            continue
        if line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                img = (base_dir / m.group(2)).resolve()
                if img.exists():
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(str(img), width=Cm(15.5))
                else:
                    doc.add_paragraph(f"[缺少图片: {m.group(2)}]")
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(lines[j].strip())
                j += 1
            data = [[c.strip() for c in r.strip("|").split("|")]
                    for r in rows if not re.match(r"^\|[\s:\-|]+\|$", r.strip())]
            add_table(doc, data, header=True, size=8.5)
            i = j
            continue
        if line.startswith("---"):
            i += 1
            continue
        if line.startswith("#### "):
            add_h(doc, min(4, 4 + level_shift), line[5:])
        elif line.startswith("### "):
            add_h(doc, min(4, 3 + level_shift), line[4:])
        elif line.startswith("## "):
            add_h(doc, min(4, 2 + level_shift), line[3:])
        elif line.startswith("# "):
            add_h(doc, min(4, 1 + level_shift), line[2:])
        elif line.startswith("> "):
            p = doc.add_paragraph()
            add_inline(p, line[2:], size=9)
            for r in p.runs:
                r.italic = True
        elif re.match(r"^\s*[-*] \[ \] ", line):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, "☐ " + re.sub(r"^\s*[-*] \[ \] ", "", line))
        elif re.match(r"^\s*[-*] ", line):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, re.sub(r"^\s*[-*] ", "", line))
        elif re.match(r"^\s*\d+\. ", line):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            add_inline(p, line.strip())
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(21)
            add_inline(p, line.strip())
        i += 1


def fill_table(doc, fields=FILL_FIELDS):
    table = doc.add_table(rows=2, cols=len(fields))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [1.5, 1.8, 2.9, 1.8, 2.1, 1.4, 5.0]
    for ci, f in enumerate(fields):
        c = table.cell(0, ci)
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for k, part in enumerate(f.split("\n")):
            r = p.add_run(part)
            set_cn_font(r, "宋体", 8, True)
            if k == 0:
                r.add_break()
    for row in table.rows:
        for ci, w in enumerate(widths[: len(fields)]):
            row.cells[ci].width = Cm(w)
    return table


def add_image_block(doc, img, label, note=None, page_break=True):
    if page_break:
        add_page(doc)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(label)
    set_cn_font(r, "黑体", 14, True)
    if note:
        r2 = p.add_run("　" + note)
        set_cn_font(r2, "宋体", 9)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img), width=Cm(15.5))
    if note is not None:
        return
    fill_table(doc)
    doc.add_paragraph()


def cover(doc):
    for _ in range(4):
        doc.add_paragraph()
    for text, size, bold in [
        ("全景片读片学习与盲评手册", 28, True),
        ("（组员版 · 只发这一个 Word 文件即可完成全部流程）", 12, False),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        set_cn_font(r, "黑体" if bold else "宋体", size, bold)
    for _ in range(3):
        doc.add_paragraph()
    for text in [
        "内容：零基础读片入门 · 20 张练习与答案 · 105 张盲评与填写表",
        "版本：2026-12-20",
        "组织者：项目组",
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cn_font(p.add_run(text), "宋体", 11)
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_cn_font(p.add_run("本手册仅用于本项目方法学研究，不能用于临床诊断。"), "宋体", 10.5, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_cn_font(p.add_run("本手册不含盲评答案。"), "宋体", 10.5)
    add_page(doc)


def howto(doc):
    add_h(doc, 1, "怎么用这本手册")
    add_md(doc, """
这本手册是**唯一需要打开的文件**：读片教程（第一部分）、20 张练习与答案（第二部分）、105 张盲评图与填写表（第三部分）都在里面，不需要任何其他文件、表格或文件夹。

**使用顺序**

1. 先读第一部分（约 1.5–2 小时）。
2. 再做第二部分 20 张练习（约 40 分钟），按“练习答案”自检，达到过关线。
3. 最后做第三部分盲评（分 3 天，每天 1 组 35 张，每组约 25–30 分钟）。

**怎么填写**

- 每张图下面都有一个只有表头的表格，直接在表格的空白行里打字（电脑 / 手机 Word 均可）。
- 不要删除表格，不要改动图片上方的编号（E001…、P001…）。
- 做练习时：练习答案在第二部分末尾，**练习题没做完不要翻到答案**。
- 做盲评时：本手册**没有盲评答案**；三组全部填完后，把整个文件另存为 `全景片读片与盲评手册_你的名字.docx` 发回组织者。

**本手册结构**

| 部分 | 内容 | 你需要做的 | 预计时间 |
|---|---|---|---|
| 第一部分 | 读片入门（方位、FDI、正常解剖、根尖周透射影标准、速查卡、术语表、文献依据） | 通读（重点 2–4 节） | 1.5–2 小时 |
| 第二部分 | 20 张练习图（10 阳 + 10 阴）+ 练习答案与答案图 | 逐张填写，自检过关 | 约 40 分钟 |
| 第三部分 | 105 张盲评图（3 组 × 35 张）+ 盲评规则 | 独立完成，按组填写 | 3 天 × 25–30 分钟 |

> 重要：本手册只用于本项目研究方法学训练，**不能用于临床诊断**。真实牙病请找口腔科医生。
""", level_shift=1)


def part1(doc):
    add_page(doc)
    add_h(doc, 1, "第一部分 学习：怎么读全景片")
    add_h(doc, 2, "1 学习路线与过关标准（2–3 小时）")
    add_md(doc, """
建议按下面顺序学。**练习过关线以本表为准**：

| 步骤 | 做什么 | 本手册位置 | 时间 | 过关标准 |
|---|---|---|---|---|
| 1 | 认方位与 FDI 编号 | 第 2 节 §1–§2 | 20 分钟 | 能说出“影像左 = 患者右”，能定位任意牙的 FDI 号 |
| 2 | 认正常解剖结构 | 第 2 节 §3 | 30 分钟 | 能认出上颌窦底、颏孔、下颌管、鼻腔、硬腭、颧突 |
| 3 | 根尖周透射影标准与假病灶排除 | 第 2 节 §4–§6 + 第 3 节速查卡 | 30 分钟 | 能背出“有 / 无 / 不标”标准 |
| 4 | 做 20 张练习 | 第二部分 | 40 分钟 | 有无判断 ≥16/20，且 10 张阳性中牙位 ≥7 个 |
| 5 | 对答案、回读错因 | 第二部分“练习答案” | 20 分钟 | 每个错能说出错因（左右反/颏孔/窦底/漏诊/假阳性…） |
| 6 | 做正式盲评 105 张 | 第三部分 | 3 天 × 25–30 分钟 | 每组 35 张填完、独立、不回看 |
| 7 | 交回 | 第三部分“交回” | — | 按命名发回组织者 |

> 说明：下文引用的 `教材资料/0X_….pdf` 是项目组内保存的 8 份开放获取文献；本手册不附 PDF 原文（版权与体积原因），每条出处的页码与原文摘录已写在本部分第 5–6 节，需要原文可向组织者索取。
""", level_shift=1)

    # 01 入门（去掉 H1，截断 §7 以后）
    t01 = (EDU / "01_全景片读片入门.md").read_text(encoding="utf-8")
    t01 = re.sub(r"^# .*\n", "", t01, count=1)
    cut = t01.find("## 7. ")
    if cut > 0:
        t01 = t01[:cut]
    t01 = t01.replace("适用对象：零基础、第一次看牙科 X 光片的同学", "适用对象：零基础、第一次看牙科 X 光片的同学")
    add_h(doc, 2, "2 全景片读片入门")
    add_md(doc, t01, level_shift=2)
    doc.add_paragraph("（教程到此。接下来请做第二部分 20 张练习；速查卡见第 3 节，可打印放旁边。）")

    t02 = (EDU / "02_根尖周透射影判读卡.md").read_text(encoding="utf-8")
    t02 = re.sub(r"^# .*\n", "", t02, count=1)
    add_h(doc, 2, "3 根尖周透射影判读卡（一页速查）")
    add_md(doc, t02, level_shift=2)

    t04 = (EDU / "04_术语表_中英对照.md").read_text(encoding="utf-8")
    t04 = re.sub(r"^# .*\n", "", t04, count=1)
    add_h(doc, 2, "4 术语表（中英对照）")
    add_md(doc, t04, level_shift=2)

    th = (EDU / "文献依据核验.md").read_text(encoding="utf-8")
    th = re.sub(r"^# .*\n", "", th, count=1)
    add_h(doc, 2, "5 文献依据核验（出处、页码与原文摘录）")
    add_md(doc, th, level_shift=2)

    src = (EDU / "来源与许可.md").read_text(encoding="utf-8")
    src = re.sub(r"^# .*\n", "", src, count=1)
    add_h(doc, 2, "6 来源与许可（摘要）")
    add_md(doc, "> 说明：本手册未附上述 PDF 原文（版权与体积原因）；PDF 保存在项目组 `education/教材资料/` 目录，需要可向组织者索取。\n\n" + src, level_shift=2)


def part2(doc):
    add_page(doc)
    add_h(doc, 1, "第二部分 练习：20 张对照题")
    add_h(doc, 3, "7 练习说明")
    add_md(doc, """
- 20 张：**10 张阳性 + 10 张阴性**，来自 DENTEX 训练集图像、已脱敏，**与第三部分盲评 105 张不重叠**。
- 阴性 = DENTEX 疾病子集中未标注根尖周病灶（按本任务标准判为“无”）。
- 这些练习表仅供自学，**不需要交回**；交回的是第三部分的盲评表。

**做法**

1. 先通读第一部分，把第 3 节速查卡放在手边。
2. 按顺序看 E001–E020，每张先按七步法判断：有无 → 牙位（FDI）→ 位置 → 把握度，填在图下方的表格里。
3. 20 张都填完之前**不要翻到答案**。
4. 做完后对照“练习答案”和答案图：错题记录错因（左右反/颏孔/窦底/漏诊/假阳性…），回读第 2 节对应条目。
5. 未达过关线（有无 ≥16/20 且 10 张阳性中牙位 ≥7/10）请重做练习。

> 提醒：练习答案来自 DENTEX 数据集标注，是医院放射科标注，不代表绝对金标准；它的作用是校准你的判读标准，而不是“考试答案”。本手册不构成任何诊断建议。
""", level_shift=1)

    add_h(doc, 3, "8 练习图（E001–E020）")
    add_md(doc, "每张图下方有一张表：第 1 列填 **有/无**；有则填病灶 1 的牙位（两位 FDI）与位置（根尖区 / 根分叉区 / 冠部 / 不确定）；最多可填 2 处病灶；**把握度**填 1–5 的整数（5=非常确定）；备注可空。每页一张，图与填写表在同一页。", level_shift=1)
    pdir = EDU / "练习包" / "练习图"
    for i in range(1, 21):
        label = f"E{i:03d}"
        add_image_block(doc, pdir / f"{label}.jpg", label, page_break=True)

    # 答案表
    add_page(doc)
    add_h(doc, 3, "9 练习答案（做完 20 张后再看）")
    add_md(doc, "下表与后面 20 张答案图：**蓝框 = 牙位框 + FDI 号，红框 = 根尖周病灶框 + “根尖周病变”标签**。", level_shift=1)
    rows = list(csv.DictReader(open(EDU / "练习包" / "练习答案.csv", encoding="utf-8-sig")))
    data = [["序号", "有无", "GT 牙位", "GT 位置", "来源 image_id", "说明"]]
    for r in rows:
        data.append([r["序号"], r["有无根尖周透射影"], r["GT牙位"], r["GT位置"], r["来源image_id"], r["说明"]])
    add_table(doc, data, header=True, size=8.5, widths=[1.3, 1.2, 1.6, 1.5, 2.6, 8.0])
    for i in range(1, 21):
        label = f"E{i:03d}"
        add_image_block(doc, EDU / "练习包" / "答案图" / f"{label}_答案.jpg",
                        f"{label} 答案（蓝框=牙位，红框=病灶）", note="", page_break=True)


def part3(doc):
    add_page(doc)
    add_h(doc, 1, "第三部分 盲评：105 张全景片（请独立完成）")
    add_h(doc, 2, "10 盲评任务规则")
    add_md(doc, """
**10.1 你要做什么**

1. 看每张全景片，判断**有无根尖周透射影**（有 / 无）。
2. 有则标出**牙位**（FDI 两位编号，如 36、47；最多 2 处病灶，主病灶必填）。
3. 给出**位置**（根尖区 / 根分叉区 / 冠部 / 不确定）。
4. 给出**把握度 1–5**（5 = 非常确定，1 = 几乎靠猜）。
5. **独立完成**，不要讨论、不要查资料、不要看任何 AI / 系统输出。
6. 三组共 105 张，约 25–30 分钟一组。
7. 全部填完后交回（见 10.7）。
8. 结果会看：与金标准的一致率、敏感度 / 特异度、牙位命中率、把握度分布、重复图一致性。

**10.2 本批数据构成**

- 105 张全景片：**80 张阳性（有根尖周病损）+ 20 张阴性（无）+ 5 张重复图**。
- 分 3 组，每组 35 张：组 1（P001–P035）、组 2（P036–P070）、组 3（P071–P105）；组内顺序已随机打乱。
- 5 张重复图分散在不同组，用来检验你前后判读是否一致。**你不需要去找哪张是重复图**，照常判读即可。
- 阳性 / 阴性比例在每组不固定，**不要按比例猜**。
- 图像已脱敏，分辨率统一缩放到长边 2000 px，与原图等效；原图与脱敏前信息不随本手册提供。

**10.3 双盲与独立规则**

1. **独立**：不看系统 / AI 输出，不查患者信息，**不与任何人讨论**。
2. **按组顺序**：一次只做一组 35 张，组间至少休息 10 分钟；建议**一天只做一组**（3 天完成）。
3. **不回看**：不要做完组 1 回去改组 2，也不要改前面组的答案；重复图在不同组，就按你的标准独立判断。
4. 允许组内对当前这张反复看、修订本组内的判断；**不允许跨组回改**。
5. **不加图不修饰**：看图用整张原图，可放大看根尖，但不要调对比度 / 锐化 / 局部裁剪成“找答案”。
6. 疲劳时停一停；拿不准就给低把握度，**允许“有 + 1 分”**。
7. 本手册**不含盲评答案**；任何情况下不要向别人询问或索要答案。
8. 有症状请到口腔科就诊；本任务的结果只用于本项目研究，**不能用于临床诊断**。

**10.4 判读标准（项目规则，不是教科书条文；出处见第一部分 5 节）**

| 类别 | 标准 |
|---|---|
| 有 | 根尖区 / 根分叉区出现边界相对清楚的圆形或卵圆形低密度透射影；建议伴以下至少 1 条：根尖周牙周膜间隙增宽（>0.5 mm）、硬骨板（LD）中断或消失、邻牙根尖周骨质稀疏、与根尖区相连的冠部低密度影；根管治疗牙的根尖透射影仍记“有”；**≤3 mm 的可疑小病灶也记“有”**，把握度给低分 |
| 无 | 按上述标准未见根尖周透射影 |
| 不标（不算病灶） | 根管充填物 / 修复体 / 龋洞 / 牙周骨吸收 / 正常解剖结构（上颌窦、颏孔、下颌管、营养管、硬腭、气道、舌骨、鼻腔）/ 重叠影 / 下颌骨内侧弧形透射区（颈孔、下颌舌骨线、下颌下腺窝） |
| 多发病灶 | 每图最多填 2 处（病灶 1、病灶 2），各有牙位 + 位置；多于 2 处时填最明显或最可疑的 2 处 |
| 牙位 | 两位 FDI（如 36、47）；看不清就填不确定并降把握度 |
| 位置 | 根尖区 / 根分叉区 / 冠部（三选一，或“不确定”） |

**10.5 怎么在这本手册里填**

每张图片下面有一个 2 行 × 7 列的表格（只有表头），**直接在空白行打字**：

| 列 | 填什么 |
|---|---|
| 有无(有/无) | 填“有”或“无” |
| 病灶1牙位(FDI) | 有 → 填两位 FDI；无 → 留空 |
| 病灶1位置 | 根尖区 / 根分叉区 / 冠部 / 不确定 |
| 病灶2牙位(FDI) | 第 2 处病灶（没有就留空） |
| 病灶2位置 | 同上 |
| 把握度(1-5) | 1–5 的整数（无病灶也要填） |
| 备注 | 可空；可写模糊、假象、看不清等 |

**10.6 节奏**：每组 25–30 分钟；看不清可放大；累了就停；不要连续做两组。

**10.7 交回**

1. 三组 105 张**全部填完**。
2. 整个文件另存为 `全景片读片与盲评手册_你的名字.docx`。
3. 发回组织者（微信 / 邮件均可）。
4. 不要删图片、不要改图片上方编号；如用打印版，纸质填写后清晰拍照 / 扫描回传，并保留原 Word。
5. 中途放弃 / 想退出可随时告知，不影响其他成员。

**10.8 隐私与用途**

- 图像来自公开数据集 DENTEX，已脱敏；你的姓名只用于回传识别，统计时匿名化（如“ reader_01 ”）。
- 你的读片结果是“**初学者读者**”数据（非专业），用于方法学研究（人机比对、初学者基线），**不作为金标准，不用于临床诊断**。
- 回收后由组织者用脚本从 Word 表格自动抽取并统计：一致率、敏感度 / 特异度、牙位命中率、把握度分布、重复图一致性；如有牙医读者，再算阅片者间 Kappa。
""", level_shift=1)

    add_h(doc, 2, "11 盲评图与填写表（按组）")
    group_titles = {
        1: ("组 1（P001–P035）", range(1, 36)),
        2: ("组 2（P036–P070）", range(36, 71)),
        3: ("组 3（P071–P105）", range(71, 106)),
    }
    for g, (title, rng) in group_titles.items():
        add_page(doc)
        add_h(doc, 3, title)
        add_md(doc, "本组 35 张。仔细看，按 10.4 标准填图下表格（位置：根尖区 / 根分叉区 / 冠部 / 不确定）；做完本组后休息至少 10 分钟。", level_shift=1)
        for n, k in enumerate(rng):
            label = f"P{k:03d}"
            add_image_block(doc, BLIND / f"组{g}" / f"{label}.jpg", label, page_break=(n > 0))

    add_page(doc)
    add_h(doc, 2, "附录 A 检验与算分（简述）")
    add_md(doc, """
- 组织者回收 Word 后，用脚本从每张图下方的表格抽取你的“有/无、牙位、位置、把握度”，与 `_key/mapping.csv` 中的 GT 对照。
- 主要指标：有无判断准确率 / 敏感度 / 特异度；牙位命中率（仅阳性）；把握度分布；5 张重复图的自身一致性；若有多位读者，算 Cohen's Kappa（Cohen 1960；阈值参考 Landis & Koch 1977）。
- 系统输出与你的读片结果平行比较，用于回答：系统相比无 AI 的初学者有没有优势、错在哪些病例上。
- 算分与统计全部由组织者完成，不需要你计算或提交任何额外表格。
""", level_shift=1)

    add_h(doc, 2, "附录 B 开始前确认")
    add_md(doc, """
- [ ] 我已读完第一部分 2–4 节，理解“影像左 = 患者右”与 FDI 编号
- [ ] 我已完成 20 张练习并达到过关线（有无 ≥16/20、阳性牙位 ≥7/10）
- [ ] 我理解双盲与独立规则（不讨论、不查资料、不看 AI 输出、按组、不回看）
- [ ] 我已准备好 3 天、每天 25–30 分钟，安静环境
- [ ] 我知道结果用于研究、不作诊断；我也知道本手册不含盲评答案
""", level_shift=1)


def setup_footer(doc):
    for sec in doc.sections:
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = ftr.add_run("— ")
        set_cn_font(r, "宋体", 9)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        rr = OxmlElement("w:r")
        tt = OxmlElement("w:t")
        tt.text = "1"
        rr.append(tt)
        fld.append(rr)
        ftr._p.append(fld)
        r = ftr.add_run(" —")
        set_cn_font(r, "宋体", 9)


def build():
    doc = Document()
    set_doc_styles(doc)
    cover(doc)
    howto(doc)
    part1(doc)
    part2(doc)
    part3(doc)
    setup_footer(doc)
    doc.core_properties.title = "全景片读片学习与盲评手册（组员版）"
    doc.core_properties.author = "dental-vlm project"
    doc.save(str(OUT))
    n_img = len([p for p in doc.paragraphs for r in p.runs if r._element.findall(".//" + qn("w:drawing"))])
    print(f"[manual] saved {OUT} paragraphs={len(doc.paragraphs)} tables={len(doc.tables)} images={n_img} size={OUT.stat().st_size/1e6:.1f}MB")


if __name__ == "__main__":
    build()
