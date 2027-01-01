"""make_ppt.py —— 生成第四周答辩 PPT（10 页，16:9）。

输出：final/ppt/答辩PPT.pptx
编号/数字均来自 final/report/metrics.json 与 docs/ 报告。
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "final" / "ppt" / "答辩PPT.pptx"
FIG = ROOT / "final" / "report" / "figures"

NAVY = RGBColor(0x1F, 0x38, 0x64)
DARK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x59, 0x59, 0x59)
RED = RGBColor(0xC0, 0x00, 0x00)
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


def tb(slide, x, y, w, h, lines, size=17, color=DARK, bold=False, space=6, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        # 支持 "**粗体**：普通" 简单标记
        segs = line.split("**")
        for j, s in enumerate(segs):
            if not s:
                continue
            r = p.add_run()
            r.text = s
            set_font(r, size, bold or (j % 2 == 1), color)
    return box


def title_bar(slide, title, num):
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tb(slide, 0.45, 0.17, 11.5, 0.7, [title], size=24, color=WHITE, bold=True)
    tb(slide, 12.35, 0.25, 0.8, 0.5, [f"{num:02d}"], size=16, color=WHITE, align=PP_ALIGN.RIGHT)
    line = slide.shapes.add_shape(1, Inches(0.45), Inches(1.12), Inches(12.4), Inches(0.05))
    line.fill.solid(); line.fill.fore_color.rgb = RED; line.line.fill.background()


def bullets(slide, x, y, w, h, items, size=17):
    """items: list of (level, text)。level 0/1。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, (lvl, line) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        p.level = min(lvl, 4)
        marker = "▪ " if lvl == 0 else "• "
        segs = line.split("**")
        r = p.add_run(); r.text = marker
        set_font(r, size - 2, False, NAVY)
        for j, s in enumerate(segs):
            if not s:
                continue
            r = p.add_run(); r.text = s
            set_font(r, size - (2 if lvl else 0), j % 2 == 1, DARK)
    return box


def card(slide, x, y, w, h, head, body, fill=LIGHT, head_color=NAVY, size=13.5):
    box = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = fill
    box.line.color.rgb = NAVY; box.line.width = Pt(1)
    box.shadow.inherit = False
    tb(slide, x + 0.2, y + 0.12, w - 0.4, 0.4, [head], size=15, bold=True, color=head_color)
    tb(slide, x + 0.2, y + 0.55, w - 0.4, h - 0.65, body, size=size, color=DARK, space=4)


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # ---------- 1 标题 ----------
    s = new_slide(prs)
    bg = s.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    acc = s.shapes.add_shape(1, Inches(0.9), Inches(3.55), Inches(2.2), Inches(0.07))
    acc.fill.solid(); acc.fill.fore_color.rgb = RED; acc.line.fill.background()
    tb(s, 0.9, 1.45, 11.6, 1.9, ["牙科全景片 CV-VLM 级联流水线的", "误差传播机制"], size=36, bold=True, color=WHITE, space=4)
    tb(s, 0.9, 3.85, 11.6, 0.6, ["—— 扰动实验、可靠性复核与三层泄漏自查"], size=20, color=RGBColor(0xD6, 0xE0, 0xEE))
    tb(s, 0.9, 5.05, 11.6, 1.3,
       ["汇报人：单青龙、孔祥湘湘、张锦柯（基础医学院）", "答辩日期：2026-12-22"], size=17, color=WHITE, space=6)

    # ---------- 2 问题与假设 ----------
    s = new_slide(prs); title_bar(s, "问题与两个可证伪假设", 2)
    tb(s, 0.55, 1.35, 12.2, 0.5, ["上游几何误差与文本误差，会不会、有多少进入 VLM 的最终答案？"], size=19, bold=True, color=NAVY)
    card(s, 0.55, 2.15, 5.9, 2.3, "H1  几何跨界 → 牙位错误",
         ["RCT：只平移病灶框，使其中心越过相邻牙中线，病灶本身与卡片不变",
          "H0：跨界与非跨界错误率无差异；备择：跨界更高",
          "预设控制：IoU / 偏移量 / 置信度几何配对"])
    card(s, 6.85, 2.15, 5.9, 2.3, "H2  可学习可靠性 → 复核增益",
         ["用系统自身信号给“是否出错”排序，固定复核预算 20%",
          "统计预测的卡片错误：card_fdi_dup / card_wrong / card_lesion_conf",
          "门槛：复核后错误率相对降低 ≥15% 且 AUROC ≥0.60"])
    tb(s, 0.55, 4.75, 12.2, 0.9,
       ["两个假设在第三周被预注册为探索性假设，前一周已冻结数据切分与度量口径；",
        "预注册版本、偏差记录与 5 轮自我批判见 docs/PHASE3_中期评审报告.md 与最终报告 §5。"],
       size=14.5, color=GREY, space=3)
    box = s.shapes.add_shape(5, Inches(0.55), Inches(5.85), Inches(12.2), Inches(1.0))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = RED; box.line.width = Pt(1.25)
    tb(s, 0.75, 5.98, 11.8, 0.8,
       ["预注册约束（事后未改）：DENTEX 病灶框与牙位框同粒度（整牙框）→ “病灶跨界”无法在天然标注中产生，"
        "H1 只能手工平移造样；这一约束本身成为理解两个阴性结果的关键。"], size=13.5, color=DARK)

    # ---------- 3 数据与流水线 ----------
    s = new_slide(prs); title_bar(s, "数据与端到端流水线", 3)
    card(s, 0.55, 1.35, 3.9, 2.35, "DENTEX（source A）",
         ["1,339 张解析全景片，21,624 框", "705 张含有效诊断 → 实际可用 678", "3,529 个诊断框（3,456 颗去重牙位）",
          "caries 2189 · impacted 604", "deep_caries 578 · periapical 158"], size=12.5)
    card(s, 4.68, 1.35, 3.9, 2.35, "切分与列表",
         ["705 图原切分 493/105/107", "去重修正后 678 图：474/101/103", "根尖周 158 框/116 图（test 28）",
          "H1：116 图/158 单元；H2 test：103/191", "H2 train：160 图/303 单元；盲评包 105"], size=11.5)
    card(s, 8.8, 1.35, 3.95, 2.35, "环境",
         ["RTX 5070 Laptop · 8 GB", "Torch 2.4.0+cu128 · ultralytics 8.3.0", "Qwen2.5-VL-3B-Instruct 4bit（NF4）",
          "固定种子：2026 / 42"], size=13)
    tb(s, 0.55, 4.0, 12.2, 0.4, ["端到端链路（每步均可复现、可审计）"], size=17, bold=True, color=NAVY)
    steps = ["YOLOv8 检测\n牙位+病灶框", "标准化 JSON\n/ 病灶卡", "三类扰动\n几何+文本", "Qwen2.5-VL\n4bit 推理", "解析+复核\n+ 元数据"]
    x = 0.55
    for k, st in enumerate(steps):
        sh = s.shapes.add_shape(5, Inches(x), Inches(4.55), Inches(2.15), Inches(1.05))
        sh.fill.solid(); sh.fill.fore_color.rgb = LIGHT; sh.line.color.rgb = NAVY
        tf = sh.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = st; set_font(r, 13, True, DARK)
        if k < 4:
            ar = s.shapes.add_shape(1, Inches(x + 2.17), Inches(4.95), Inches(0.32), Inches(0.28))
            ar.fill.solid(); ar.fill.fore_color.rgb = RED; ar.line.fill.background()
        x += 2.5
    tb(s, 0.55, 5.95, 12.2, 0.8,
       ["交付物：CV/VLM/pipeline/reliability 代码 + 9 个阶段文档 + 结果索引 + 105 张盲评包（zip 35 MB）；"
        "主实验共 3,936 条 VLM 推理，全部带 perturb_id 可追溯到每张图/每个扰动。"],
       size=13.5, color=GREY)

    # ---------- 4 方法与指标 ----------
    s = new_slide(prs); title_bar(s, "方法：扰动臂、文本对照与指标", 4)
    tb(s, 0.55, 1.3, 12.2, 0.45, ["H1：10 个扰动臂（轨迹级负样本 + 文本通道）"], size=16, bold=True, color=NAVY)
    bullets(s, 0.55, 1.75, 12.2, 1.9, [
        (0, "**几何臂**：ctrl、tr20/tr30/tr40/tr50（相对病灶框宽 20–50% 平移）、sc09/sc11（0.9/1.1 缩放）"),
        (0, "**文本臂**：mis_adj（邻牙牙位错配）、mis_gap（跨牙位错配）—— 图像与框不变，只改卡"),
        (0, "**补臂**：g1_nocard（卡片只给图像与问题）；**E8**：字迹高度 6→37 px 剂量；**E2**：粗病灶框 4 档"),
    ], size=15.5)
    tb(s, 0.55, 3.75, 12.2, 0.45, ["指标口径（权威定义 docs/指标定义.md）"], size=16, bold=True, color=NAVY)
    card(s, 0.55, 4.2, 3.05, 1.75, "DIR 方向诱导率",
         ["错误牙位 == 被诱导牙位的比例", "H1：E1 DIR = 1.00；带错卡时几乎 100% 照抄"], size=12.5)
    card(s, 3.78, 4.2, 3.05, 1.75, "复核后错误率",
         ["固定 20% 复核预算下，保留样本的错误率", "三口径：随机 / 置信度 / 选择性"], size=12.5)
    card(s, 7.0, 4.2, 3.05, 1.75, "AURC / AUROC",
         ["错误-风险曲线下面积（越低越好）", "AUROC 用于难度排序判别力；空分布对照"], size=12.5)
    card(s, 10.23, 4.2, 2.5, 1.75, "泄漏对照",
         ["G5_leaky 用 GT 靶标（上界）", "G5_blind 只保留输入时可见特征"], size=12.5)
    tb(s, 0.55, 6.2, 12.2, 0.7,
       ["所有扰动均由真实坐标生成并写元数据；E2/E8 通过脚本确定性渲染，相同输入二次运行逐字节一致（seed 固定）。"], size=13, color=GREY)

    # ---------- 5 H1 结果 ----------
    s = new_slide(prs); title_bar(s, "H1：几何跨界 → 错误牙位（未支持）", 5)
    s.shapes.add_picture(str(FIG / "fig1_h1_arms.png"), Inches(0.35), Inches(1.3), width=Inches(7.3))
    bullets(s, 7.85, 1.3, 5.1, 4.9, [
        (0, "**主检验**：跨界 2/179 = 1.12%，非跨界 10/309 = 3.24%"),
        (0, "差 −2.0pp，95% CI [−5.4, +0.4]，Fisher p = 0.225；方向与 H1 相反、不显著"),
        (1, "配对（同 IoU 档/同 dose 几何匹配）：24 vs 334，0% vs 3.89%"),
        (0, "**E2 剂量**：tr20/30/40/50 错误率 3.28 / 1.64 / 2.46 / 2.46%，跨界率 7.4 / 34.4 / 50.8 / 54.1%"),
        (0, "**文本臂极强**：mis_adj 99.19%，mis_gap 100%，g1_nocard 98.52%"),
        (0, "结论：几何位移本身不驱动失败；下游几乎完全读卡"),
    ], size=14.5)
    tb(s, 0.45, 6.35, 12.4, 0.8,
       ["边界声明：H1 的几何匹配对极少（4 组），统计功效不足；阴性结果只说明“在本数据与本模型下未观察到跨界效应”，"
        "不等于证明几何无用。"], size=12.5, color=GREY)

    # ---------- 6 H2 结果 ----------
    s = new_slide(prs); title_bar(s, "H2：能力排序 → 复核增益（未达门槛）", 6)
    s.shapes.add_picture(str(FIG / "fig3_h2_groups.png"), Inches(0.35), Inches(1.3), width=Inches(7.3))
    bullets(s, 7.85, 1.3, 5.1, 5.0, [
        (0, "base 26.49%；G1 26.15 / G2 25.68 / G3 25.17（相对降 1.3–5.0%）"),
        (0, "G4_learn 20.27%（−23.5%，AUROC .805）**但含泄漏特征（GT 靶标）**"),
        (0, "**G5_blind**（只保留输入可见）：22.64%（相对降 14.54%，AUROC .591）→ 两项门槛均未过"),
        (0, "泄漏链对照：.521 → .795 → .805 → .968（逐层攀升）"),
        (0, "置换 card_wrong 后 AUROC 降 0.358 → 主要是“卡片是否写错”在起作用"),
        (0, "结论：系统自评的“难度”主要暴露了观测到的文本错误，不是图像难度"),
    ], size=14.5)
    tb(s, 0.45, 6.45, 12.4, 0.7,
       ["G1/G2/G3 使用 20% 复核预算时**严格**按“先复核排序前 20%”计算；复核后错误率越低越好。"],
       size=12.5, color=GREY)

    # ---------- 7 机制解释 ----------
    s = new_slide(prs); title_bar(s, "机制：三层泄漏与“读卡而非读图”", 7)
    card(s, 0.55, 1.35, 3.95, 2.4, "① 目标泄漏",
         ["card_wrong 由 GT 判定；iou_box 与所测臂相关；card_fdi_dup 直接来自该臂", "→ 只有输入可见的特征才能进部署模型"], fill=LIGHT, head_color=RED)
    card(s, 4.68, 1.35, 3.95, 2.4, "② 文本通道主导",
         ["E1 DIR=1.0；错卡时 97.6% 样本照抄卡片牙位", "E8：字迹 6→37px，错误率 0→24.3%（p=.0014）",
          "真图正确性与输出错误几乎无关"], fill=LIGHT, head_color=RED)
    card(s, 8.81, 1.35, 3.95, 2.4, "③ 自然样本几乎无错卡",
         ["natural 44+44 条：错卡 0/44（ctrl 正确率 97.73%）", "真实场景下“卡片错”本身就是稀有事件",
          "合成错卡 100% 被照抄，自然样本 0 错卡——本质差异"], fill=LIGHT, head_color=RED)
    tb(s, 0.55, 4.05, 12.2, 0.45, ["推论：若要检验“几何误差进入答案”，必须让 VLM 直接看图找病灶，而不是只读卡片"], size=17, bold=True, color=NAVY)
    bullets(s, 0.55, 4.55, 12.2, 2.2, [
        (0, "后续两档方案（本轮未做）：① **crop 级 VLM**——只喂单个牙位裁片找病灶；② **端到端 VLM**——图像+结构化双输入、冲突处理机制"),
        (0, "评估要同时报告：复核后错误率、AURC、翻盘率、人工一致率（k）以及**空配对**的占比"),
        (0, "所有结果写入唯一数值源 metrics.json，报错/空表显式记录；脚本从数据到文档全链路可复跑"),
    ], size=14.5)

    # ---------- 8 部署评估 ----------
    s = new_slide(prs); title_bar(s, "工程侧：检测是瓶颈，端到端有硬约束", 8)
    s.shapes.add_picture(str(FIG / "fig4_deploy_funnel.png"), Inches(0.35), Inches(1.3), width=Inches(7.3))
    bullets(s, 7.85, 1.3, 5.1, 5.0, [
        (0, "检测置信度阈值 0.5：病灶召回 40.82%，牙位召回 32.2%，FDI 22.73%"),
        (0, "阈值 0.25：病灶召回 72.3%，牙位 60.98%，FDI 48.3%"),
        (0, "**端到端上界**（检测完全正确时）= 0.349；阈值 0.5 时整链上界 ≈0.349×0.408"),
        (0, "置信度几乎无判别力（sd 0.226）→ 需重新校准后才能作复核分数"),
        (0, "服务化：单图分时 13.10 s（冷启动 29.65 s），VLM 单图 8.18 s，显存 2.619 GB"),
        (0, "R2 更新：YOLOv8s noflip test mAP50 **0.3208**（val 0.3902；R1 0.1860，+72%，test 未达 0.35）"),
    ], size=14.5)
    tb(s, 0.45, 6.35, 12.4, 0.7,
       ["说明：detector_eval 基于 YOLOv8 微调（val 每类 AP 低）；该上界仅说明“检测端必须补，"
        "否则下游无从谈起”，不替代部署环境实测。"], size=12.5, color=GREY)

    # ---------- 9 R2 显著性冲刺 ----------
    s = new_slide(prs); title_bar(s, "R2 显著性冲刺：三条改进线（含未达门槛）", 9)
    card(s, 0.55, 1.30, 3.95, 2.55, "A 根尖周 ROI 二阶段（PASS 一半）",
         ["test ROI AUROC 0.9210（CI [0.830, 0.981]）", "根尖周类别召回 0/28 → 8/28",
          "整体联合 48.52% → 49.07%（+0.55pp，CI 跨 0）", "未达 10/28：定位上限只有 10/28"], fill=LIGHT, head_color=NAVY, size=12.5)
    card(s, 4.68, 1.30, 3.95, 2.55, "B token 置信度 → H2（RF PASS）",
         ["G5_blind_lr 22.64%（14.5%，AUROC .591）", "G5_tok_rf 20.10%（24.1%，AUROC .6608）",
          "G5_tok_lr 21.28%（19.6%，.6387）未过", "token 特征在无卡/有卡两路都提升"], fill=LIGHT, head_color=NAVY, size=12.5)
    card(s, 8.81, 1.30, 3.95, 2.55, "C YOLOv8s noflip（val PASS / test 未过）",
         ["test mAP50 0.3208（R1 0.1860，+72%）", "val mAP50 0.3902（过 0.35 门槛）",
          "test mAP50-95 0.2155；仍低于文献 0.557", "未重评部署口径召回，沿用 R1 数字"], fill=LIGHT, head_color=NAVY, size=12.5)
    tb(s, 0.55, 4.05, 12.2, 0.42, ["D 冲突臂：自然跨界 72 单元上，文本仍然压倒图像几何"], size=15.5, bold=True, color=NAVY)
    bullets(s, 0.55, 4.50, 12.2, 2.2, [
        (0, "D1_wrong（E2 + 邻牙错卡）：FDI 正确率 **1.39%**、跟卡率 **95.83%**（72/72 parse_ok）"),
        (0, "D1_nocard（B1 + 无卡）：FDI 正确率 20.83%；H1 正确卡同臂基线（n=66）98.48%"),
        (0, "解读：机制补强（H1 阴性机制 = 文本主导），**不是** H1 翻案或方法有效性证明"),
    ], size=14)
    tb(s, 0.55, 6.65, 12.2, 0.6, ["全部数字来自 docs/R2_优化成果报告.md 与 metrics.json → r2；test 只评一次、调参只用 train/val、bootstrap 1000 次 seed 2026。"],
       size=11.5, color=GREY)

    # ---------- 10 局限与交付 ----------
    s = new_slide(prs); title_bar(s, "局限、开源与交付物", 10)
    tb(s, 0.55, 1.3, 12.2, 0.42, ["已知局限（在最终报告 §5.2 完整表述）"], size=16, bold=True, color=NAVY)
    bullets(s, 0.55, 1.75, 12.2, 2.1, [
        (0, "**几何**：DENTEX 粒度 = 整牙框，天然“病灶跨界”不存在；H1 为手工平移造样，配对仅 4 组，外推有限"),
        (0, "**模型**：单一 VLM（Qwen2.5-VL-3B-Instruct 4bit）＋ 2 个随机种子；NF4 量化误差未单独评估"),
        (0, "**数据**：DENTEX 仅研究用途（CC BY-NC-SA 4.0），样本量与语言域有限；盲评 105 张尚未回收（待人工）"),
        (0, "**推理**：单卡 8 GB 环境，推理分批，未做高并发/长上下文版本对比"),
    ], size=14.5)
    tb(s, 0.55, 4.0, 12.2, 0.42, ["交付物（全部在 final/ 与 results/ 下，可独立复现）"], size=16, bold=True, color=NAVY)
    card(s, 0.55, 4.45, 2.95, 2.0, "代码", ["code/{cv,vlm,pipeline,reliability,common}", "tools/ 共 40+ 脚本", "config/ 含 schema_v2.json"], size=12)
    card(s, 3.72, 4.45, 2.95, 2.0, "数据", ["results/phase3 全部产物", "final/data_index 索引 CSV", "盲评包 zip 35 MB"], size=12)
    card(s, 6.9, 4.45, 2.95, 2.0, "报告", ["最终研究报告.docx（9 页）", "PHASE3 三份阶段报告", "答辩 PPT + 讲稿 + 备问"], size=12)
    card(s, 10.08, 4.45, 2.65, 2.0, "复现", ["requirements.txt", "README + 复现说明", "固定种子 2026 / 42"], size=12)
    tb(s, 0.55, 6.55, 12.2, 0.6, ["开源声明：DENTEX 仅限研究；Qwen2.5-VL Apache 2.0；YOLOv8 AGPL-3.0（仅研究用途）；不构成临床诊断建议。"], size=12.5, color=GREY)

    # ---------- 11 结论 ----------
    s = new_slide(prs); title_bar(s, "结论与展望", 11)
    tb(s, 0.55, 1.35, 12.2, 0.45, ["四个结论（对应报告 §6）"], size=16, bold=True, color=NAVY)
    bullets(s, 0.55, 1.85, 12.2, 2.6, [
        (0, "**阴性是结论，不是失败**：H1/H2 均未支持；但在该粒度下系统是“读卡器”，误差主要走文本通道"),
        (0, "**三重泄漏被识别并分离**：只有输入可见的特征才能解释“可学习的可靠性”，否则得到的是虚假的高 AUROC"),
        (0, "**工程瓶颈已定位**：检测端 FDI 召回 22.7–48.3%，是端到端可用性的第一道墙；端到端时延 9–13 s 可接受"),
        (0, "**R2 追加提升**：YOLOv8s test mAP50 .186→**0.321**（+72%，未达 0.35）；ROI 类别召回 0→**8/28**（AUROC .921，未达 10/28）；token 置信度 H2 **24.1% / AUROC .6608**（过门槛）；D1 冲突臂机制补强"),
    ], size=14)
    tb(s, 0.55, 4.35, 12.2, 0.45, ["展望（下一步可做的三件事）"], size=16, bold=True, color=NAVY)
    bullets(s, 0.55, 4.85, 12.2, 2.2, [
        (0, "① 换成 **crop 级/端到端 VLM**（图像+卡片冲突处理），在 DENTEX 上重新检验几何误差传播"),
        (0, "② 推进牙科专用模型，在中文口腔场景验证泛化；回收人工盲评（105 张）补全外部效度"),
        (0, "③ 部署前把置信度校准与按不确定性拒识接进来，并按病例而不是按抽签分配复核预算"),
    ], size=15)
    tb(s, 0.55, 6.75, 12.2, 0.5, ["谢谢！欢迎批评指正。"], size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"[make_ppt] {OUT} ({len(prs.slides._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
