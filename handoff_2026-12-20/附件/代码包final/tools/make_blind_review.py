"""生成给牙医的双盲阅片包（分 3 组，每组 35 张 + 独立评价表）。

设计：
  100 张判读图 = 80 张"GT 有根尖周病灶" + 20 张"GT 无根尖周病灶"（同库随机，种子固定）
  另加 5 张重复图（同一张图以不同序号再次出现，用于组内一致性；不告知阅片者）
  编号 P001–P105，随机打乱后**分 3 组、每组 35 张**，每组一个文件夹 + 一张评价表
  组名不透露阳性/阴性比例；编号烧在图左下角
  盲法：图上无任何标注叠加、无患者信息；答案键放 _key/，不进给牙医的压缩包

产物：results/phase3/blind_review/
  images/组1/P001.jpg …           35 张/组
  表单/评价表_组1.xlsx / .csv      每组一张空白表（35 行）
  README_阅片说明.md
  双盲阅片说明.docx
  _key/mapping.csv, _key/design.json
  给牙医_双盲阅片_v2_分组版.zip    README + docx + 3 组表 + 3 组图（不含 _key）

用法（需要 Pillow / openpyxl / python-docx）：
  python tools/make_blind_review.py
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "blind_review"
IMG_SRC = ROOT / "data" / "dentex" / "images"
COCO = ROOT / "data" / "dentex" / "annotations" / "dentex_all.json"
GTD = ROOT / "results" / "phase3" / "natural_detect" / "gt" / "detection"
SEED = 2026
N_POS, N_NEG, N_REPEAT = 80, 20, 5
N_GROUPS = 3

COLS = ["序号", "图像文件", "有无根尖周透射影(有/无)", "病灶1牙位(FDI)", "病灶1位置",
        "病灶2牙位(FDI)", "病灶2位置", "把握度(1-5)", "备注"]


def draw_tag(img: Image.Image, tag: str) -> Image.Image:
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.load_default(size=max(28, img.width // 70))
    except TypeError:
        f = ImageFont.load_default()
    pad = max(8, img.width // 200)
    box = d.textbbox((0, 0), tag, font=f)
    w, h = box[2] - box[0], box[3] - box[1]
    d.rectangle([pad, img.height - h - 3 * pad, pad + w + 2 * pad, img.height - pad], fill=(0, 0, 0))
    d.text((pad * 2, img.height - h - 2 * pad - 2), tag, fill=(255, 235, 59), font=f)
    return img


def load_coco():
    coco = json.loads(COCO.read_text(encoding="utf-8"))
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    metas = {im["id"]: im for im in coco["images"]}
    periap = {k: [a for a in v if a["category_id"] == 36] for k, v in by_img.items()}
    teeth = {k: [a for a in v if 1 <= a["category_id"] <= 32] for k, v in by_img.items()}
    return metas, periap, teeth


def write_form(path_stem: Path, rows: list[list[str]]):
    with path_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(rows)

    wb = Workbook(); ws = wb.active; ws.title = "判读表"
    head_fill = PatternFill("solid", fgColor="1F4E79")
    head_font = Font(color="FFFFFF", bold=True, size=11)
    thin = Side(style="thin", color="BFBFBF"); border = Border(left=thin, right=thin, top=thin, bottom=thin)
    ws.append(COLS)
    for c in ws[1]:
        c.fill, c.font = head_fill, head_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True); c.border = border
    for r in rows:
        ws.append(r)
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=len(COLS)):
        for c in row:
            c.border = border; c.alignment = Alignment(horizontal="center", vertical="center")
    for i, wd in enumerate([8, 14, 22, 16, 14, 16, 14, 12, 30], 1):
        ws.column_dimensions[chr(64 + i)].width = wd
    ws.freeze_panes = "A2"
    dv1 = DataValidation(type="list", formula1='"有,无"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"根尖区,根分叉区,冠部,不确定"', allow_blank=True)
    dv3 = DataValidation(type="whole", operator="between", formula1=1, formula2=5, allow_blank=True)
    for dv in (dv1, dv2, dv3):
        ws.add_data_validation(dv)
    for r in range(2, ws.max_row + 1):
        dv1.add(ws[f"C{r}"]); dv2.add(ws[f"E{r}"]); dv2.add(ws[f"G{r}"]); dv3.add(ws[f"H{r}"])
    wb.save(path_stem.with_suffix(".xlsx"))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for d in ("表单", "_key"):
        (OUT / d).mkdir(parents=True)

    metas, periap, teeth = load_coco()
    pos = sorted(k for k in metas if periap.get(k))
    neg = sorted(k for k in metas if not periap.get(k) and len(teeth.get(k, [])) >= 8)
    rnd = random.Random(SEED)
    items = [("pos", k) for k in rnd.sample(pos, N_POS)] + [("neg", k) for k in rnd.sample(neg, N_NEG)]
    rnd.shuffle(items)
    items += [(kind, k, True) for kind, k in rnd.sample([it for it in items if it[0] == "pos"], N_REPEAT)]
    rnd.shuffle(items)  # 重复图打散
    if len(items[-1]) == 3:  # 避免"最后一张恰好是重复图"这种小破绽
        mid = len(items) // 2
        items[-1], items[mid] = items[mid], items[-1]

    mapping, per_group_rows = [], defaultdict(list)
    for i, it in enumerate(items, 1):
        kind, img_int = it[0], it[1]
        is_rep = len(it) == 3
        group = (i - 1) * N_GROUPS // len(items) + 1  # 均匀分 3 组
        tag = f"P{i:03d}"
        gdir = OUT / "images" / f"组{group}"
        gdir.mkdir(parents=True, exist_ok=True)

        meta = metas[img_int]
        im = Image.open(IMG_SRC / meta["file_name"]).convert("RGB")
        if im.width > 2000:
            im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
        im = draw_tag(im, tag)
        im.save(gdir / f"{tag}.jpg", quality=88, optimize=True)

        fdis, boxes = [], []
        gt = GTD / f"{meta['image_id']}.json"
        if gt.is_file():
            for l in json.loads(gt.read_text(encoding="utf-8")).get("lesions", []):
                if l.get("tooth_id"):
                    fdis.append(l["tooth_id"])
                    boxes.append([round(v) for v in l["bbox"]])
        per_group_rows[group].append([tag, f"{tag}.jpg", "", "", "", "", "", "", ""])
        mapping.append(dict(序号=tag, 图像文件=f"{tag}.jpg", 组=f"组{group}",
                            image_id=str(meta["image_id"]), split=meta.get("split", ""),
                            是否阳性="1" if kind == "pos" else "0",
                            GT牙位="|".join(sorted(set(fdis))),
                            GT框=json.dumps(boxes, ensure_ascii=False),
                            是否重复="1" if is_rep else "0"))

    for g in range(1, N_GROUPS + 1):
        write_form(OUT / "表单" / f"评价表_组{g}", per_group_rows[g])
    with (OUT / "_key" / "mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0].keys())); w.writeheader(); w.writerows(mapping)
    (OUT / "_key" / "design.json").write_text(json.dumps(dict(
        seed=SEED, n_pos=N_POS, n_neg=N_NEG, n_repeat=N_REPEAT, total=len(items),
        n_groups=N_GROUPS, per_group={f"组{g}": len(per_group_rows[g]) for g in range(1, N_GROUPS + 1)},
        protocol="双盲独立判读，分 3 组，每组 35 张；5 张重复图用于组内一致性",
        note="重复图序号只记录在本文件中，不告知阅片者"), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[blind] images={len(items)} groups={N_GROUPS} "
          f"sizes={[len(per_group_rows[g]) for g in range(1, N_GROUPS + 1)]} "
          f"pos={sum(1 for m in mapping if m['是否阳性']=='1')} rep={sum(1 for m in mapping if m['是否重复']=='1')}")


if __name__ == "__main__":
    main()
