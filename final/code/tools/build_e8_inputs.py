"""构建 E8 输入：同一张裁剪图、只改「牙位号文字大小」的阶梯实验。

目的：E6/E7 已证明"纠正错卡"依赖图上可读的 FDI 文字（有标签 29.7% / 无标签 0%）。
本实验把"可读性"变成**有序自变量**：字号 8/12/18/28/52 pt，测量实际墨迹高度，
看纠正率是否随字号单调上升。另设一个语义对照：把标签改成**与错卡一致**的牙位号，
用来排除"任何文字都会让模型改答案"这一解释。

不变量（核对用）：
  - 裁剪区、缩放系数、红框位置、蓝框位置、颜色、字体文件完全相同；
  - 只有 text 的 font size（以及对照组的 text 内容）变化；
  - 每组输出 `label_ink_h`（实测墨迹高度，像素），写进 jsonl 与 meta.csv。
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code" / "cv"))

import lesion_card as LC  # noqa: E402
from utils import geometry as G  # noqa: E402
from utils.store import load_json, record_from_json  # noqa: E402

FONT_SIZES = (8, 12, 18, 28, 52)
BLUE = (70, 150, 230)
RED = (220, 40, 40)


def _font(size: int):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_crop_sized(rec, crop_box, red_box, path: Path, scale: float,
                    font_px: int, label_override: dict[str, str] | None = None,
                    draw_text: bool = True) -> dict:
    """与 build_week3_inputs.draw_crop 相同布局，只是字号可控；返回绘制信息。"""
    src = Path(rec.path)
    if not src.is_file():
        src = ROOT / rec.path
    x0, y0, x1, y1 = crop_box
    with Image.open(src) as im:
        crop = im.convert("RGB").crop((round(x0), round(y0), round(x1), round(y1)))
        if scale != 1.0:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)),
                               Image.LANCZOS)
        dr = ImageDraw.Draw(crop)
        f = _font(font_px)
        ink_h, drawn = 0, []
        for t in rec.teeth:
            bx1, by1, bx2, by2 = t.bbox
            if bx2 < x0 or bx1 > x1 or by2 < y0 or by1 > y1:
                continue
            bb = [(bx1 - x0) * scale, (by1 - y0) * scale,
                  (bx2 - x0) * scale, (by2 - y0) * scale]
            dr.rectangle([round(v) for v in bb], outline=BLUE, width=3)
            txt = (label_override or {}).get(t.tooth_id, t.tooth_id)
            pos = (bb[0] + 4, bb[1] + 2)
            if draw_text:
                dr.text(pos, txt, fill=BLUE, font=f)
            tb = dr.textbbox(pos, txt, font=f)
            ink_h = max(ink_h, tb[3] - tb[1])
            drawn.append({"fdi": t.tooth_id, "text": txt, "ink_h": tb[3] - tb[1],
                          "ink_w": tb[2] - tb[0]})
        rb = [(red_box[0] - x0) * scale, (red_box[1] - y0) * scale,
              (red_box[2] - x0) * scale, (red_box[3] - y0) * scale]
        dr.rectangle([round(v) for v in rb], outline=RED, width=5)
        path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(path, optimize=True)
        return {"label_ink_h": int(ink_h), "labels": drawn,
                "crop_w": crop.width, "crop_h": crop.height}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 E8 字号阶梯输入")
    ap.add_argument("--base", default="results/phase1/cv_output_dentex")
    ap.add_argument("--gate", default="results/phase1/abc_gate")
    ap.add_argument("--out", default="results/phase3/inputs_label")
    ap.add_argument("--max-pixels", type=int, default=702464)
    ap.add_argument("--sizes", default=",".join(str(s) for s in FONT_SIZES))
    args = ap.parse_args(argv)

    base, gate, out = ROOT / args.base, ROOT / args.gate, ROOT / args.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]

    units = []
    for line in (gate / "vlm_input.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["group"] == "B2":
            units.append(r)
    units.sort(key=lambda r: (r["image_id"], r["lesion_id"]))

    b3_wrong = {}
    for line in (gate / "vlm_input.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["group"] == "B3" and r.get("wrong_fdi"):
            b3_wrong[(r["image_id"], r["lesion_id"])] = r["wrong_fdi"]

    recs = {}
    for p in sorted((base / "detection").glob("*.json")):
        rec = record_from_json(load_json(p))
        recs[rec.image_id] = rec

    # 与 E6_bad 完全相同的 prompt（只差图上的字号）
    (out / "prompts" / "E8_bad.txt").write_text(
        (ROOT / "results/phase2/inputs/prompts/E3.txt").read_text(encoding="utf-8"),
        encoding="utf-8", newline="\n")

    rows, meta = [], []
    for u in units:
        rec, gt, lid = recs[u["image_id"]], u["gt_fdi"], u["lesion_id"]
        tooth = next((t for t in rec.teeth if t.tooth_id == gt), None)
        les = next((x for x in rec.lesions if x.lesion_id == lid), None)
        wrong = b3_wrong.get((u["image_id"], lid), "")
        if tooth is None or les is None or not wrong:
            continue
        bad_card = LC.render_card(LC.build_card(rec, les, tooth_override=wrong))

        tw, th = G.width(tooth.bbox), G.height(tooth.bbox)
        x0 = max(0.0, tooth.bbox[0] - tw)
        x1 = min(float(rec.width), tooth.bbox[2] + tw)
        y0 = max(0.0, tooth.bbox[1] - 0.25 * th)
        y1 = min(float(rec.height), tooth.bbox[3] + 0.25 * th)
        raw_px = max(1.0, (x1 - x0) * (y1 - y0))
        sc = max(1.0, min(3.0, (args.max_pixels / raw_px) ** 0.5))
        crop_box = (x0, y0, x1, y1)

        for size in sizes:
            tag = f"{u['image_id']}__{lid}__lab{size}"
            rel = f"{args.out}/img/{tag}.png"
            info = draw_crop_sized(rec, crop_box, les.bbox, out / "img" / f"{tag}.png",
                                   scale=sc, font_px=size)
            rows.append({
                "task_id": tag, "group": f"E8_{size}", "image_id": u["image_id"],
                "lesion_id": lid, "image_path": rel, "card_text": bad_card,
                "prompt_template": f"{args.out}/prompts/E8_bad.txt",
                "gt_fdi": gt, "gt_class": u["gt_class"],
                "gt_position": u.get("gt_position", ""), "wrong_fdi": wrong,
                "wrong_type": "adjacent", "hint_fdi": "", "perturb_seed": "2024",
                "dose": 0, "dx_px": 0.0, "iou_after": 1.0, "edge_clip": False,
                "neighbor_fdi": wrong, "layout": "crop_label_size",
                "label_pt": size, "label_ink_h": info["label_ink_h"],
                "crop_w": info["crop_w"], "crop_h": info["crop_h"],
            })
            meta.append({"task_id": tag, "label_pt": size,
                         "label_ink_h": info["label_ink_h"],
                         "crop_w": info["crop_w"], "crop_h": info["crop_h"]})

        # 语义对照：最大字号，但标签改成与错卡一致的牙位号
        if sizes:
            size = max(sizes)
            tag = f"{u['image_id']}__{lid}__labctrl"
            rel = f"{args.out}/img/{tag}.png"
            info = draw_crop_sized(rec, crop_box, les.bbox, out / "img" / f"{tag}.png",
                                   scale=sc, font_px=size,
                                   label_override={gt: wrong})
            rows.append({
                "task_id": tag, "group": "E8_ctrl", "image_id": u["image_id"],
                "lesion_id": lid, "image_path": rel, "card_text": bad_card,
                "prompt_template": f"{args.out}/prompts/E8_bad.txt",
                "gt_fdi": gt, "gt_class": u["gt_class"],
                "gt_position": u.get("gt_position", ""), "wrong_fdi": wrong,
                "wrong_type": "adjacent", "hint_fdi": "", "perturb_seed": "2024",
                "dose": 0, "dx_px": 0.0, "iou_after": 1.0, "edge_clip": False,
                "neighbor_fdi": wrong, "layout": "crop_label_ctrl",
                "label_pt": size, "label_ink_h": info["label_ink_h"],
                "crop_w": info["crop_w"], "crop_h": info["crop_h"],
            })
            meta.append({"task_id": tag, "label_pt": size,
                         "label_ink_h": info["label_ink_h"],
                         "crop_w": info["crop_w"], "crop_h": info["crop_h"]})

    dst = out / "vlm_input_e8.jsonl"
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8", newline="\n")
    (out / "meta.csv").write_text(
        "task_id,label_pt,label_ink_h,crop_w,crop_h\n" +
        "".join(f"{m['task_id']},{m['label_pt']},{m['label_ink_h']},{m['crop_w']},{m['crop_h']}\n"
                for m in meta),
        encoding="utf-8", newline="\n")

    c = collections.Counter(r["group"] for r in rows)
    print(f"[e8] 输入 {len(rows)} 条 -> {dst}")
    for k in sorted(c, key=lambda x: (x != "E8_ctrl", x)):
        hit = [r["label_ink_h"] for r in rows if r["group"] == k]
        print(f"     {k}: {c[k]} 条，墨迹高度中位 {sorted(hit)[len(hit) // 2]} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
