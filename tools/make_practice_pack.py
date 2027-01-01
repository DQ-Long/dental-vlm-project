"""生成初学者读片练习包（20 张：10 阳性 + 10 阴性，带答案与答案图）。

- 阳性：DENTEX 中有根尖周病灶标注、且位于 GT 检测 JSON 可配对（train 划分、未用于盲评）
- 阴性：DENTEX disease 子集内、未标注根尖周病灶（train 划分、未用于盲评、牙位框 ≥8）
- 练习图带 E001–E020 编号（烧左下角），与正式盲评 P001–P105 不重叠
- 答案键与答案图单独存放，请先判读完再看答案

产物：education/练习包/
  练习图/E001.jpg … E020.jpg
  练习表_空白.csv
  练习答案.csv
  答案图/E001_答案.jpg …
  README.md
用法：python tools/make_practice_pack.py
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "education" / "练习包"
IMG_SRC = ROOT / "data" / "dentex" / "images"
COCO = ROOT / "data" / "dentex" / "annotations" / "dentex_all.json"
GTD = ROOT / "results" / "phase3" / "natural_detect" / "gt" / "detection"
BLIND_KEY = ROOT / "results" / "phase3" / "blind_review" / "_key" / "mapping.csv"
SEED = 2027
N_POS, N_NEG = 10, 10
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


def font(size: int):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_answers(img: Image.Image, teeth: list[dict], lesions: list[dict]) -> Image.Image:
    d = ImageDraw.Draw(img)
    ft = font(max(18, img.width // 90))
    for t in teeth:
        x1, y1, x2, y2 = t["bbox"]
        d.rectangle([x1, y1, x2, y2], outline=(80, 150, 220), width=max(2, img.width // 800))
        d.text((x1 + 3, max(0, y1 - ft.size - 4)), str(t["tooth_id"]), fill=(60, 140, 220), font=ft)
    for l in lesions:
        x1, y1, x2, y2 = l["bbox"]
        d.rectangle([x1, y1, x2, y2], outline=(230, 40, 40), width=max(4, img.width // 400))
        label = f"根尖周病变 {l.get('tooth_id') or '?'}"
        tb = d.textbbox((x1, 0), label, font=ft)
        ly = max(0, y1 - (tb[3] - tb[1]) - 8)
        d.rectangle([x1, ly, x1 + (tb[2] - tb[0]) + 10, ly + (tb[3] - tb[1]) + 6], fill=(0, 0, 0))
        d.text((x1 + 5, ly + 2), label, fill=(255, 70, 70), font=ft)
    return img


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "练习图").mkdir(parents=True)
    (OUT / "答案图").mkdir(parents=True)

    coco = json.loads(COCO.read_text(encoding="utf-8"))
    metas = {int(im["id"]): im for im in coco["images"]}
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[int(a["image_id"])].append(a)
    blind = {r["image_id"] for r in csv.DictReader(BLIND_KEY.open(encoding="utf-8-sig"))}

    # 阳性候选：有 GT 检测 JSON、coco 该图有根尖周标注、train、不在盲评
    pos_cands = []
    for f in sorted(GTD.glob("*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        name = j["image_path"].split("/")[-1]
        im = next((m for m in metas.values() if m["file_name"] == name), None)
        if im is None or im.get("split") != "train" or im["image_id"] in blind:
            continue
        lesions = [a for a in by_img[im["id"]] if a["category_id"] == 36]
        if not lesions:
            continue
        if len(j.get("lesions", [])) == 1 and j["lesions"][0].get("tooth_id"):
            pos_cands.append(im["id"])

    # 阴性候选：disease 子集（有牙位框）、无根尖周标注、train、不在盲评、牙位框 >=8
    neg_cands = []
    for iid, im in metas.items():
        if im.get("split") != "train" or im["image_id"] in blind:
            continue
        ann = by_img.get(iid, [])
        if not any(1 <= a["category_id"] <= 32 for a in ann):
            continue
        if any(a["category_id"] == 36 for a in ann):
            continue
        if sum(1 for a in ann if 1 <= a["category_id"] <= 32) < 8:
            continue
        neg_cands.append(iid)

    rnd = random.Random(SEED)
    pos_sel = rnd.sample(sorted(pos_cands), N_POS)
    neg_sel = rnd.sample(sorted(neg_cands), N_NEG)
    items = [("pos", i) for i in pos_sel] + [("neg", i) for i in neg_sel]
    rnd.shuffle(items)

    rows, blank = [], []
    for k, (kind, iid) in enumerate(items, 1):
        tag = f"E{k:03d}"
        im_meta = metas[iid]
        im = Image.open(IMG_SRC / im_meta["file_name"]).convert("RGB")
        ow, oh = im.width, im.height
        if im.width > 2000:
            im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
        s = im.width / ow
        img_tag = draw_tag(im.copy(), tag)
        img_tag.save(OUT / "练习图" / f"{tag}.jpg", quality=88, optimize=True)

        teeth = []
        for a in by_img.get(iid, []):
            if 1 <= a["category_id"] <= 32:
                x, y, w, h = a["bbox"]
                teeth.append(dict(tooth_id=coco_cat(metas, coco, a),
                                  bbox=[round(x * s), round(y * s), round((x + w) * s), round((y + h) * s)]))
        lesions = []
        if kind == "pos":
            gt = GTD / f"{im_meta['image_id']}.json"
            for l in json.loads(gt.read_text(encoding="utf-8")).get("lesions", []):
                lesions.append(dict(tooth_id=l.get("tooth_id"),
                                     bbox=[round(v * s) for v in l["bbox"]]))
        ans_img = draw_answers(im.copy(), teeth, lesions)
        ans_img.save(OUT / "答案图" / f"{tag}_答案.jpg", quality=88, optimize=True)

        fdis = sorted({l["tooth_id"] for l in lesions if l.get("tooth_id")})
        boxes = [l["bbox"] for l in lesions]
        rows.append(dict(序号=tag, 图像文件=f"{tag}.jpg",
                         有无根尖周透射影="有" if kind == "pos" else "无",
                         GT牙位="|".join(fdis), GT位置="根尖区" if kind == "pos" else "",
                         GT框=json.dumps(boxes, ensure_ascii=False),
                         来源image_id=im_meta["image_id"], split=im_meta.get("split", ""),
                         说明="DENTEX 标注：根尖周病灶" if kind == "pos"
                              else "DENTEX 疾病子集中未标注根尖周病灶（按本任务标准判为无）"))
        blank.append([tag, f"{tag}.jpg", "", "", "", "", "", "", ""])

    with (OUT / "练习答案.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "练习表_空白.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(blank)

    (OUT / "README.md").write_text(f"""# 读片练习包（20 张）

- `练习图/E001.jpg … E020.jpg`：带编号的原始全景片（编号烧在左下角，无任何标注）
- `练习表_空白.csv`：按正式盲评格式填（有/无、FDI、位置、把握度 1-5）
- `练习答案.csv`：判读完 20 张之后再看；含答案、GT 框、来源 image_id（train 划分，未用于正式盲评）
- `答案图/E001_答案.jpg …`：答案图上蓝框=牙位框+FDI，红框=根尖周病灶

## 用法
1. 先读 `../01_全景片读片入门.md` 和 `../02_根尖周透射影判读卡.md`
2. 按 E001 → E020 顺序独立判读，填 `练习表_空白.csv`（不要先看答案）
3. 对照 `练习答案.csv`：统计“有/无”正确率、牙位正确率、把握度是否与对错相符
4. 错误 ≥4 张或“有/无”错 ≥3 张：重读教程再练一次，再进入正式盲评

## 重要说明
- 阳性 10 张 / 阴性 10 张（本包比例与正式盲评不同：盲评为 80 阳 / 20 阴，别背比例）
- 阴性 = DENTEX 疾病子集内**未标注**根尖周病灶，不等于影像学上彻底排除（DENTEX 标注不保证穷尽）
- 练习包与正式盲评 P001–P105 **无重叠**，不泄露答案
""", encoding="utf-8")
    print(f"[practice] pos_cands={len(pos_cands)} neg_cands={len(neg_cands)} "
          f"wrote={len(items)} ({N_POS} pos + {N_NEG} neg) -> {OUT}")


def coco_cat(metas, coco, a) -> str:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    return cats[a["category_id"]]


if __name__ == "__main__":
    main()
