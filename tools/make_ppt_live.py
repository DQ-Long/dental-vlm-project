# -*- coding: utf-8 -*-
"""在答辩PPT基础上生成课堂汇报版：新增 R2b 负结果页 + 现场UI演示页（含超链接），并更新日期/盲评状态。"""
from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "final" / "ppt" / "答辩PPT.pptx"
OUT = ROOT / "final" / "ppt" / "答辩PPT_含UI链接.pptx"
UI_URL = "http://localhost:8502"

NAVY = RGBColor(0x1F, 0x38, 0x64)
DARK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x59, 0x59, 0x59)
RED = RGBColor(0xC0, 0x00, 0x00)
GREEN = RGBColor(0x1F, 0x7A, 0x4D)
LIGHT = RGBColor(0xEE, 0xF2, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"


def set_font(run, size, bold=False, color=DARK):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = FONT
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)


def tb(slide, x, y, w, h, lines, size=17, color=DARK, bold=False, space=6,
       align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        segs = line.split("**")
        for j, s in enumerate(segs):
            if not s:
                continue
            r = p.add_run()
            r.text = s
            set_font(r, size, bold or (j % 2 == 1), color)
    return box


def title_bar(slide, title, num):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tb(slide, 0.45, 0.17, 11.5, 0.7, [title], size=24, color=WHITE, bold=True)
    tb(slide, 12.35, 0.25, 0.8, 0.5, [f"{num:02d}"], size=16, color=WHITE, align=PP_ALIGN.RIGHT)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(1.12), Inches(12.4), Inches(0.05))
    line.fill.solid(); line.fill.fore_color.rgb = RED; line.line.fill.background()


def card(slide, x, y, w, h, head, body, fill=LIGHT, head_color=NAVY, size=12.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = fill
    box.line.color.rgb = NAVY; box.line.width = Pt(1)
    box.shadow.inherit = False
    tb(slide, x + 0.2, y + 0.12, w - 0.4, 0.4, [head], size=15, bold=True, color=head_color)
    tb(slide, x + 0.2, y + 0.55, w - 0.4, h - 0.65, body, size=size, color=DARK, space=4)


def replace_tf_text(tf, old, new):
    done = False
    for p in tf.paragraphs:
        full = "".join(r.text for r in p.runs)
        if old in full:
            p_old = p
            txt = full.replace(old, new)
            for r in list(p.runs):
                r._r.getparent().remove(r._r)
            r = p_old.add_run()
            r.text = txt
            set_font(r, 16, False, DARK)
            done = True
        else:
            for r in p.runs:
                if old in r.text:
                    r.text = r.text.replace(old, new)
                    done = True
    return done


def hyperlink_run(paragraph, text, url, size=16, color=RGBColor(0x0B, 0x5C, 0xAD), bold=True):
    r = paragraph.add_run()
    r.text = text
    set_font(r, size, bold, color)
    r.hyperlink.address = url
    return r


def main():
    prs = Presentation(str(SRC))

    # ---- 1. 更新第 1 页日期 & 加超链接 ----
    s1 = prs.slides[0]
    from pptx.enum.shapes import MSO_SHAPE
    for sh in s1.shapes:
        if sh.has_text_frame and "答辩日期" in sh.text_frame.text:
            replace_tf_text(sh.text_frame, "答辩日期：2026-12-22", "课堂汇报：2026-12-29")
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    r.font.color.rgb = RGBColor(0xC8, 0xD6, 0xEA)
        if sh.has_text_frame and "汇报人" in sh.text_frame.text:
            # 浅色底条 + 移到文字下方，保证深蓝底上的蓝色超链接可读
            pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.86), Inches(5.74), Inches(5.9), Inches(0.42))
            pill.fill.solid(); pill.fill.fore_color.rgb = RGBColor(0xF3, 0xF7, 0xFC)
            pill.line.fill.background()
            sp = sh._element
            sp.getparent().remove(sp)
            s1.shapes._spTree.append(sp)
            # 追加演示链接一句话
            p = sh.text_frame.add_paragraph()
            p.space_before = Pt(6)
            hyperlink_run(p, "▶ 现场演示入口：http://localhost:8502", UI_URL, size=14)

    # ---- 2. 更新旧第 10 页盲评状态 & 首页编号 ----
    old10 = prs.slides[9]
    for sh in old10.shapes:
        if sh.has_text_frame:
            if "盲评 105 张尚未回收（待人工）" in sh.text_frame.text:
                replace_tf_text(sh.text_frame, "盲评 105 张尚未回收（待人工）",
                                "人工盲评已取消（未回收）；当前结论不含人工验证")
            replace_tf_text(sh.text_frame,
                "模型：单一 VLM（Qwen2.5-VL-3B-Instruct 4bit）＋ 2 个随机种子；NF4 量化误差未单独评估",
                "模型：R2 主实验 3B 4bit；R3 追加 7B 4bit（H1 仍阴性、H2 复核提升）；量化误差未单独评估")
            if sh.text_frame.text.strip() == "10":
                replace_tf_text(sh.text_frame, "10", "13")
    old11 = prs.slides[10]
    for sh in old11.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip() == "11":
            replace_tf_text(sh.text_frame, "11", "14")
        if sh.has_text_frame and "回收人工盲评（105 张）" in sh.text_frame.text:
            replace_tf_text(sh.text_frame, "回收人工盲评（105 张）补全外部效度",
                            "人工盲评已取消；后续如需外部效度需重新组织志愿者")
        replace_tf_text(sh.text_frame,
            "▪ 阴性是结论，不是失败：H1/H2 均未支持；但在该粒度下系统是“读卡器”，误差主要走文本通道",
            "▪ 阴性是结论，不是失败：H1 在 3B/7B 均不支持；但在该粒度下系统是“读卡器”，误差主要走文本通道")
        replace_tf_text(sh.text_frame,
            "token 置信度 H2 24.1% / AUROC .6608（过门槛）；D1 冲突臂机制补强",
            "token 置信度 H2 24.1% / AUROC .6608（过门槛）；R3 7B H2 18.07% / AUROC .7488（H1 仍阴性）；D1 冲突臂机制补强")
        replace_tf_text(sh.text_frame,
            "▪ ② 推进牙科专用模型，在中文口腔场景验证泛化；人工盲评已取消；后续如需外部效度需重新组织志愿者",
            "▪ ② 用 100 张 PerioXrays 人工 FDI 做外部验证；再推进牙科专用模型与中文场景验证")

    # ---- 3. 新第 10 页：R2b 负结果 ----
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title_bar(s, "R2b 追加优化：尝试了，但没有超过冻结版本", 10)
    card(s, 0.55, 1.55, 6.05, 2.55, "A 根尖周 ROI（再次训练）",
         ["▪ 数据/规则同 R2，seed 2027，16 epoch，TTA",
          "▪ **val AUROC(TTA) 0.9167 / AP 0.6026**",
          "▪ 低于 R2 冻结 val 0.9467 / 0.6327",
          "▪ 处置：**不替换、不在 test 复评**；",
          "  模型保留作负结果证据"],
         size=13.5)
    card(s, 6.75, 1.55, 6.05, 2.55, "B token 置信度特征 v3（再扩展）",
         ["▪ train 内 5 折 GroupKFold 选特征；LR/RF/ET + 集成",
          "▪ test：G5_v3_lr **0.6322 / 相对降幅 19.01%**",
          "▪ v3 集成 **0.6488 / 20.92%**",
          "▪ R2 冻结 G5_tok_rf：**0.6608 / 24.1%** → 不换",
          "  "],
         size=13.5)
    card(s, 0.55, 4.35, 12.25, 1.55, "我们怎么处理负结果",
         ["▪ 只用 train/val 选模型；**test 只评一次**，不为“好看”再调",
          "▪ 负结果写入 docs/R2b_追加优化尝试_负结果记录.md，与 R2 冻结数字并存",
          "▪ 解读：当前 740 行 test（根尖周阳性仅 28）上继续堆特征/换种子收益不稳定 → 下一步应扩数据/更细粒度标注，而不是过拟合验证集"],
         size=13.5)
    tb(s, 0.55, 6.25, 12.25, 0.6,
       ["一句话：**提升要经得起复现与盲化**；R2 的 0.9210（ROI）/ 24.1%（G5_tok_rf）保持不变。"],
       size=14, color=GREY)

    # ---- 4. 新第 11 页：R3 7B 增量验证 ----
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title_bar(s, "R3 增量：7B 4bit 跑通，复核更好、机制没变", 11)
    card(s, 0.55, 1.55, 6.05, 2.75, "H1 跨界（7B 全量，n=130 单元）",
         ["▪ 跨界错误 1.55%（3/193）vs 非跨界 0.00%（0/327）",
          "▪ 差 +1.6pp，95%CI [0,+4.2]，p=0.232；Fisher p=0.0506",
          "▪ → **仍不支持 H1**；只有 3 个错误事件",
          "▪ ctrl 错误 3.08%；mis_adj 98.46%、mis_gap 97.69%",
          "▪ 7B 对比 3B 仅小幅提升（ctrl +0.72pp）"],
         size=12.5)
    card(s, 6.75, 1.55, 6.05, 2.75, "H2 复核（7B 全量，test 740 行）",
         ["▪ G5_tok_rf：**18.07%**，相对降幅 **32.8%**，AUROC **0.7488**",
          "▪ 对比 R2 3B：20.10% / 24.1% / 0.6608",
          "▪ G5_tok_lr：18.41% / 31.5% / 0.7493",
          "▪ 达到 rel≥20%、AUROC≥0.65 门槛",
          "▪ 成本：token 特征需额外一次 teacher-forcing 前向"],
         size=12.5)
    card(s, 0.55, 4.45, 12.25, 1.55, "D1 文本冲突（7B，72 个自然跨界单元）",
         ["▪ 错误卡：FDI 正确 **1.39%**，跟随错卡 **98.61%**；无卡：27.78%；正确卡：98.61%",
          "▪ 结论：模型变大没有打破“读卡而非读图”；D1 错误卡跟随率与 3B 一致（97.6%→98.6%）"],
         size=13)
    tb(s, 0.55, 6.25, 12.25, 0.6,
       ["一句话：**7B 对复核有中等增益，对跨界机制没有质变；下一步是 100 张人工外部验证，不是继续堆 14B/32B。**"],
       size=14, color=GREY)

    # ---- 5. 新第 12 页：现场 UI 演示（含超链接） ----
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title_bar(s, "现场演示：真实模型全链路（点击进入 UI）", 12)
    btn = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.45), Inches(11.7), Inches(0.95))
    btn.fill.solid(); btn.fill.fore_color.rgb = LIGHT
    btn.line.fill.background()
    btn.click_action.hyperlink.address = UI_URL
    tf = btn.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "▶ 点击打开实时演示 UI：http://localhost:8502"
    set_font(r, 22, True, NAVY)
    r.hyperlink.address = UI_URL

    # 流程图示
    steps = ["YOLOv8s\n牙位/病灶检测", "ROI 复核\nResNet18", "配对 + 病灶卡\n固定模板", "可控扰动\n平移/缩放/错配", "Qwen2.5-VL\n3B 4bit", "JSON + 元数据\n全链路可追溯"]
    x = 0.55
    for i, st in enumerate(steps):
        box = s.shapes.add_shape(MSO_SHAPE.CHEVRON if i < len(steps) - 1 else MSO_SHAPE.ROUNDED_RECTANGLE,
                                 Inches(x), Inches(2.75), Inches(1.85), Inches(0.95))
        box.fill.solid(); box.fill.fore_color.rgb = LIGHT
        box.line.color.rgb = NAVY
        box.shadow.inherit = False
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        for j, line in enumerate(st.split("\n")):
            if j:
                p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = line
            set_font(r, 10.5, j == 0, DARK)
        x += 1.95

    card(s, 0.55, 4.0, 6.05, 2.45, "课堂演示脚本（约 2 分钟）",
         ["1. 选 **train_105** → 点击「① 运行 CV 检测」",
          "2. 选病灶 **根尖周病灶 · 37 号牙**",
          "3. 扰动「平移 · 水平 · 10%」",
          "4. 点击「② 生成扰动 + 调用 Qwen2.5-VL」",
          "5. 看右侧：病灶卡 → VLM 输出（中文对照）→ 元数据",
          "6. UI 已加中文解释；英文键名按接口规范保留并配中文释义"],
         size=12.5)
    card(s, 6.75, 4.0, 6.05, 2.45, "现场要点 / 兜底",
         ["▪ 这是**实时推理**，不是录屏：检测→ROI→配对→扰动→VLM 全在本地 GPU",
          "▪ 显存峰值约 **2.7 GB**；首次加载 VLM 约 15–20 s",
          "▪ 若现场无 GPU/网络/模型文件：切到备份回放界面（8501）",
          "▪ 实验数字页（Tab 2）可现场核对 R2 的 A/B/C/D 指标"],
         size=13.5)
    tb(s, 0.55, 6.65, 12.25, 0.5,
       ["启动方式：项目根目录运行 「启动演示_实时推理.bat」，或 `.venv\\Scripts\\streamlit.exe run demo_live\\app.py --server.port 8502`"],
       size=12, color=GREY)

    # ---- 6. 把三个新页移到第 9 页之后（index 9, 10, 11） ----
    sldIdLst = prs.slides._sldIdLst
    ids = list(sldIdLst)
    new1, new2, new3 = ids[-3], ids[-2], ids[-1]
    sldIdLst.remove(new1); sldIdLst.insert(9, new1)
    sldIdLst.remove(new2); sldIdLst.insert(10, new2)
    sldIdLst.remove(new3); sldIdLst.insert(11, new3)

    prs.save(str(OUT))
    print(f"[make_ppt_live] saved {OUT} ({len(prs.slides._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
