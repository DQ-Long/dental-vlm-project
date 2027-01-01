"""生成双盲阅片的说明文档（md + docx）与给牙医的压缩包（分 3 组版）。

用法：python tools/make_blind_docs.py
"""
from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "blind_review"

MD = """# 双盲阅片说明（全景片根尖周病灶 · 牙位判读）

> 用途：评估"全景片病灶卡自动生成系统"的牙位判定是否可靠。**本次只看图、只填表，不看任何系统输出。**
> 数据：105 张已脱敏全景片，**分 3 组、每组 35 张**，每组配一张空白评价表（`评价表_组1/2/3.xlsx`）。

## 1 你要做什么

对每张片子：
1. 判断**有无根尖周透射影**（有 / 无）；
2. 若有，标出**最多 2 处**最明确的病灶：FDI 牙位（两位数字，如 36）+ 位置（根尖区 / 根分叉区 / 冠部）；
3. 给一个**把握度** 1–5（1=基本靠猜，3=较有把握，5=确定）；
4. 有额外发现写"备注"。

**分组做**：一次只做一组（35 张，约 25–30 分钟）。做完一组可以先停，改天再做下一组；**别一口气做 105 张**。

## 2 双盲规则（重要）

- **独立完成**：不与另一位阅片者讨论、不互看表格；两人结果在回收后才比对。
- **不看系统结果**：不要参考任何算法输出、原始报告或既往诊断。
- **不查患者信息**：片子已脱敏（无姓名/ID/日期），也请不要尝试反查。
- **按组内编号顺序**判读；允许组内最后统一修订，但**不要跨组回看**（一致性靠这个）。
- 包内**含 5 张重复图**（同一张片子以不同编号出现，可能跨组），用于检验你自己前后是否一致，属正常设计，不必刻意寻找。

## 3 判读标准

| 项 | 标准 |
|---|---|
| 根尖周透射影 | 根尖区或根分叉区、边界相对清楚的密度减低区；≤3 mm 的可疑影也标，把握度给低 |
| 不标 | 龋、深龋、阻生、修复体、牙槽骨吸收、囊肿样大范围改变（写备注即可） |
| 多发病灶 | 最多标 2 处（选最明确的），其余写备注 |
| 牙位 | FDI 两位数字；实在定不了写"不确定"，备注里写象限与邻牙 |
| 位置 | 根尖区 / 根分叉区 / 冠部 / 不确定（四选一） |

## 4 填表说明（每组一张 xlsx）

| 列 | 填法 |
|---|---|
| 序号 / 图像文件 | 已预填，勿改 |
| 有无根尖周透射影 | 下拉选"有/无" |
| 病灶1牙位 / 位置 | 有病灶时必填 |
| 病灶2牙位 / 位置 | 有第二处时填，否则留空 |
| 把握度(1-5) | 整数 1–5 |
| 备注 | 可选 |

三张表都填完后一起回传；中途随时保存即可。

## 5 时间与节奏（建议）

| 组 | 张数 | 预估 |
|---|---|---|
| 组1 | 35 | 25–30 分钟 |
| 组2 | 35 | 25–30 分钟 |
| 组3 | 35 | 25–30 分钟 |

组间休息 ≥10 分钟；建议一天做 1–2 组、分 2–3 天完成。疲劳会显著影响一致性。

## 6 交付

- 回传三张填好的 **xlsx**（文件名改成 `阅片者_姓名_组1.xlsx` 这种）；
- 不要改图片文件名、不要压缩或转格式；
- 回收方式：微信 / 邮箱（联系人：____）。

## 7 隐私与用途

仅用于方法学研究与论文统计，**不用于临床诊断**；数据不外传；结果匿名（R1/R2 代称）。

## 8 回收后我们会做什么

- 两位阅片者结果比对：一致性（逐图一致率 + Cohen's Kappa）；
- 5 张重复图：计算你自己的组内一致性；
- 与系统自动判读比对：系统牙位准确率、按把握度分层的准确率与错误类型；
- 全程只用编号 P001–P105 分析，不涉及任何身份信息。

## 9 文件清单

```
README_阅片说明.md            本说明
双盲阅片说明.docx             同上（打印/转发用）
images/组1/P001.jpg …         35 张（组1）
images/组2/…                  35 张（组2）
images/组3/…                  35 张（组3）
表单/评价表_组1.xlsx          组1 的空白表（另附 .csv 备用）
表单/评价表_组2.xlsx
表单/评价表_组3.xlsx
```
"""


def build_docx(n_images: int, groups: dict[str, int]):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Microsoft YaHei"
    st.font.size = Pt(10.5)

    t = doc.add_heading("双盲阅片说明（全景片根尖周病灶 · 牙位判读）", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = doc.add_paragraph()
    r = p.add_run("用途：评估“全景片病灶卡自动生成系统”的牙位判定是否可靠。本次只看图、只填表，不看任何系统输出。")
    r.bold = True
    doc.add_paragraph(f"数据：{n_images} 张已脱敏全景片，分 {len(groups)} 组、每组 {list(groups.values())[0]} 张，"
                      f"每组配一张空白评价表（评价表_组1/2/3.xlsx）。")

    doc.add_heading("1 你要做什么", level=1)
    for s in ["判断有无根尖周透射影（有 / 无）；",
              "若有，标出最多 2 处最明确的病灶：FDI 牙位（两位数字，如 36）+ 位置（根尖区 / 根分叉区 / 冠部）；",
              "给一个把握度 1–5（1=基本靠猜，3=较有把握，5=确定）；",
              "有额外发现写“备注”。"]:
        doc.add_paragraph(s, style="List Number")
    p = doc.add_paragraph()
    r = p.add_run("分组做：一次只做一组（35 张，约 25–30 分钟）。做完一组可以先停，改天再做下一组；别一口气做 105 张。")
    r.bold = True

    doc.add_heading("2 双盲规则（重要）", level=1)
    for s in ["独立完成：不与另一位阅片者讨论、不互看表格；",
              "不看系统结果：不参考任何算法输出、原始报告或既往诊断；",
              "不查患者信息：片子已脱敏（无姓名/ID/日期）；",
              "按组内编号顺序判读；允许组内最后统一修订，但不要跨组回看；",
              "包内含 5 张重复图（同一张片子以不同编号出现，可能跨组），用于检验你自己前后是否一致，不必刻意寻找。"]:
        doc.add_paragraph(s, style="List Bullet")

    doc.add_heading("3 判读标准", level=1)
    rows = [("根尖周透射影", "根尖区或根分叉区、边界相对清楚的密度减低区；≤3 mm 的可疑影也标，把握度给低"),
            ("不标", "龋、深龋、阻生、修复体、牙槽骨吸收、囊肿样大范围改变（写备注即可）"),
            ("多发病灶", "最多标 2 处（选最明确的），其余写备注"),
            ("牙位", "FDI 两位数字；实在定不了写“不确定”，备注里写象限与邻牙"),
            ("位置", "根尖区 / 根分叉区 / 冠部 / 不确定（四选一）")]
    tb = doc.add_table(rows=1, cols=2)
    tb.style = "Light Grid Accent 1"
    hdr = tb.rows[0].cells
    hdr[0].text, hdr[1].text = "项", "标准"
    for a, b in rows:
        c = tb.add_row().cells
        c[0].text, c[1].text = a, b

    doc.add_heading("4 填表说明（每组一张 xlsx）", level=1)
    doc.add_paragraph("每张表 35 行；“序号/图像文件”已预填，请勿修改。三张表都填完后一起回传，中途随时保存。")
    cols = [("有无根尖周透射影", "下拉选“有 / 无”"), ("病灶1牙位 / 位置", "有病灶时必填"),
            ("病灶2牙位 / 位置", "有第二处时填，否则留空"), ("把握度(1-5)", "整数 1–5"),
            ("备注", "可选，写其他发现或不确定原因")]
    tb2 = doc.add_table(rows=1, cols=2)
    tb2.style = "Light Grid Accent 1"
    h2 = tb2.rows[0].cells
    h2[0].text, h2[1].text = "列", "填法"
    for a, b in cols:
        c = tb2.add_row().cells
        c[0].text, c[1].text = a, b

    doc.add_heading("5 时间与节奏（建议）", level=1)
    tb3 = doc.add_table(rows=1, cols=3)
    tb3.style = "Light Grid Accent 1"
    h3 = tb3.rows[0].cells
    for i, x in enumerate(["组", "张数", "预估"]):
        h3[i].text = x
    for g, n in groups.items():
        c = tb3.add_row().cells
        c[0].text, c[1].text, c[2].text = g, str(n), "25–30 分钟"
    doc.add_paragraph("组间休息 ≥10 分钟；建议一天做 1–2 组、分 2–3 天完成。疲劳会显著影响一致性。")

    doc.add_heading("6 交付", level=1)
    for s in ["回传三张填好的 xlsx，文件名改成 阅片者_姓名_组1.xlsx 这种；",
              "不要改图片文件名、不要压缩或转格式；",
              "回收方式：微信 / 邮箱（联系人：____）。"]:
        doc.add_paragraph(s, style="List Bullet")

    doc.add_heading("7 隐私与用途", level=1)
    doc.add_paragraph("仅用于方法学研究与论文统计，不用于临床诊断；数据不外传；结果匿名（R1/R2 代称）。")

    doc.add_heading("8 回收后我们会做什么", level=1)
    for s2 in ["两位阅片者结果比对：一致性（逐图一致率 + Cohen's Kappa）；",
               "5 张重复图：计算你自己的组内一致性；",
               "与系统自动判读比对：系统牙位准确率、按把握度分层的准确率与错误类型；",
               "全程只用编号 P001–P105 分析，不涉及任何身份信息。"]:
        doc.add_paragraph(s2, style="List Bullet")

    doc.add_heading("9 文件清单", level=1)
    doc.add_paragraph("README_阅片说明.md ｜ 双盲阅片说明.docx ｜ images/组1…组3/*.jpg ｜ 表单/评价表_组1/2/3.xlsx（含 .csv）")

    doc.save(OUT / "双盲阅片说明.docx")


def main():
    rows = list(csv.DictReader((OUT / "_key" / "mapping.csv").open(encoding="utf-8-sig")))
    design = json.loads((OUT / "_key" / "design.json").read_text(encoding="utf-8"))
    groups = {k: n for k, n in design["per_group"].items()}
    n = len(rows)
    (OUT / "README_阅片说明.md").write_text(MD, encoding="utf-8")
    build_docx(n, groups)

    zp = OUT / "给牙医_双盲阅片_v2_分组版.zip"
    for old in OUT.glob("给牙医_双盲阅片_v*.zip"):
        if old != zp:
            old.unlink()
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(OUT / "README_阅片说明.md", "README_阅片说明.md")
        z.write(OUT / "双盲阅片说明.docx", "双盲阅片说明.docx")
        for f in sorted((OUT / "表单").iterdir()):
            if f.suffix in (".xlsx", ".csv"):
                z.write(f, f"表单/{f.name}")
        for f in sorted((OUT / "images").rglob("*.jpg")):
            z.write(f, str(f.relative_to(OUT)).replace("\\", "/"))
    mb = zp.stat().st_size / 2 ** 20
    print(f"[blind] docs ok: n={n}, groups={groups}, zip={mb:.1f} MB, "
          f"{len(list((OUT/'images').rglob('*.jpg')))} 图")


if __name__ == "__main__":
    main()
