"""构建第三周实验输入：E5（显式冲突检测）与 E6（局部裁剪）。

E5：在 prompt 里显式要求"先独立看图判断红框牙位，再与卡比对，输出 conflict 与 observed_fdi"。
    同一张图分别配正确卡（E5_ok）与邻牙错卡（E5_bad）→ 能不能*做到*检测冲突。
E6：把图裁到"病灶牙 ±1 颗牙"，其余构造与 E2/E3 完全相同（剂量 0/40）→ 图像信息密度提高 3 倍后，
    框位置是否开始影响答案。

产物：results/phase3/inputs/{img,prompts}/ + vlm_input_e5e6.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))

import lesion_card as LC  # noqa: E402
import utils.geometry as G  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from utils.store import load_json, record_from_json  # noqa: E402

DOSES = (0, 40)


def _font(size: int = 20):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _shift(box, dx, dy=0.0, w=None, h=None):
    x1, y1, x2, y2 = box
    nx1, ny1, nx2, ny2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
    if w is not None:
        dx1 = max(0.0, -nx1)
        dy1 = max(0.0, -ny1)
        dx2 = max(0.0, nx2 - w)
        dy2 = max(0.0, ny2 - h)
        clipped = dx1 or dy1 or dx2 or dy2
        nx1 = min(max(nx1, 0.0), w)
        ny1 = min(max(ny1, 0.0), h)
        nx2 = min(max(nx2, 0.0), w)
        ny2 = min(max(ny2, 0.0), h)
        return (nx1, ny1, nx2, ny2), bool(clipped)
    return (nx1, ny1, nx2, ny2), False


def draw_crop(rec, crop_box, red_box, path: Path, scale: float = 1.0, labels: bool = True) -> None:
    """在裁剪图上画：所有落在裁剪区内的牙位框（蓝+FDI）与红色病灶框。坐标相对裁剪区。"""
    src = Path(rec.path)
    if not src.is_file():
        src = ROOT / rec.path
    x0, y0, x1, y1 = crop_box
    with Image.open(src) as im:
        crop = im.convert("RGB").crop((round(x0), round(y0), round(x1), round(y1)))
        if scale != 1.0:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
        dr = ImageDraw.Draw(crop)
        f = _font(max(16, int(18 * scale * crop.width / 520)))
        if labels:
            for t in rec.teeth:
                bx1, by1, bx2, by2 = t.bbox
                if bx2 < x0 or bx1 > x1 or by2 < y0 or by1 > y1:
                    continue
                bb = [(bx1 - x0) * scale, (by1 - y0) * scale, (bx2 - x0) * scale, (by2 - y0) * scale]
                dr.rectangle([round(v) for v in bb], outline=(70, 150, 230), width=3)
                dr.text((bb[0] + 4, bb[1] + 2), t.tooth_id, fill=(70, 150, 230), font=f)
        rb = [(red_box[0] - x0) * scale, (red_box[1] - y0) * scale,
              (red_box[2] - x0) * scale, (red_box[3] - y0) * scale]
        dr.rectangle([round(v) for v in rb], outline=(220, 40, 40), width=5)
        path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(path, optimize=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 E5/E6 输入")
    ap.add_argument("--base", default="results/phase1/cv_output_dentex")
    ap.add_argument("--gate", default="results/phase1/abc_gate")
    ap.add_argument("--out", default="results/phase3/inputs")
    ap.add_argument("--max-pixels", type=int, default=702464, help="裁剪图目标像素数（=模型 max_pixels）")
    ap.add_argument("--nolabels", action="store_true", help="E7 对照组：裁剪图不画蓝框/不写 FDI（只留红框）")
    args = ap.parse_args(argv)

    base, gate, out = ROOT / args.base, ROOT / args.gate, ROOT / args.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(parents=True, exist_ok=True)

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

    (out / "prompts" / "E5.txt").write_text(
        (ROOT / "results/phase2/inputs/prompts/E5.txt").read_text(encoding="utf-8"),
        encoding="utf-8", newline="\n")
    pre = "E7" if args.nolabels else "E6"
    for src, dst in (("E2.txt", f"{pre}_ok.txt"), ("E3.txt", f"{pre}_bad.txt")):
        (out / "prompts" / dst).write_text(
            (ROOT / "results/phase2/inputs/prompts" / src).read_text(encoding="utf-8"),
            encoding="utf-8", newline="\n")

    rows, meta = [], []
    for u in units:
        rec = recs[u["image_id"]]
        gt = u["gt_fdi"]
        tooth = next((t for t in rec.teeth if t.tooth_id == gt), None)
        les = next((x for x in rec.lesions if x.lesion_id == u["lesion_id"]), None)
        if tooth is None or les is None:
            continue
        wrong = b3_wrong.get((u["image_id"], u["lesion_id"]), "")
        if wrong:
            bad_card = LC.render_card(LC.build_card(rec, les, tooth_override=wrong))
        else:
            bad_card = ""

        # ---- E5：同一张 d0 图，正确卡 vs 错卡 ----
        e5_img = f"results/phase2/inputs/img/{u['image_id']}__{u['lesion_id']}__d0.png"
        base_row = {
            "image_id": u["image_id"], "lesion_id": u["lesion_id"],
            "image_path": e5_img, "gt_fdi": gt, "gt_class": u["gt_class"],
            "gt_position": u.get("gt_position", ""), "hint_fdi": "", "perturb_seed": "2024",
            "dose": 0, "dx_px": 0.0, "iou_after": 1.0, "edge_clip": False,
            "neighbor_fdi": "", "layout": "full",
        }
        rows.append(dict(base_row, task_id=f"{u['image_id']}__{u['lesion_id']}__E5_ok",
                         group="E5_ok", card_text=u["card_text"],
                         prompt_template="results/phase3/inputs/prompts/E5.txt",
                         wrong_fdi="", wrong_type=""))
        if bad_card:
            rows.append(dict(base_row, task_id=f"{u['image_id']}__{u['lesion_id']}__E5_bad",
                             group="E5_bad", card_text=bad_card,
                             prompt_template="results/phase3/inputs/prompts/E5.txt",
                             wrong_fdi=wrong, wrong_type="adjacent"))

        # ---- E6：裁剪到 病灶牙 ±1 颗 ----
        tw = G.width(tooth.bbox)
        th = G.height(tooth.bbox)
        cx1, cy1, cx2, cy2 = tooth.bbox
        x0 = max(0.0, cx1 - tw)
        x1 = min(float(rec.width), cx2 + tw)
        y0 = max(0.0, cy1 - 0.25 * th)
        y1 = min(float(rec.height), cy2 + 0.25 * th)
        # 让裁剪图正好吃满模型的像素预算：等效像素密度 ≈ 原图 1:1（全片是被压 3x 的）
        raw_px = max(1.0, (x1 - x0) * (y1 - y0))
        sc = max(1.0, min(3.0, (args.max_pixels / raw_px) ** 0.5))
        for d in DOSES:
            dx = (d / 100.0) * tw  # 朝邻牙方向（neighbor_fdi 在右则正）
            nb = next((t for t in rec.teeth if t.tooth_id == wrong), None) if wrong else None
            sign = 1.0 if (nb is not None and nb.bbox[0] >= tooth.bbox[0]) else -1.0
            box, clipped = _shift(les.bbox, sign * dx, 0.0, float(rec.width), float(rec.height))
            tag = f"{u['image_id']}__{u['lesion_id']}__crop{'_nl' if args.nolabels else ''}_d{d}"
            rel = f"{args.out}/img/{tag}.png" if False else f"results/phase3/{'inputs_nolabel' if args.nolabels else 'inputs'}/img/{tag}.png"
            draw_crop(rec, (x0, y0, x1, y1), box, out / "img" / f"{tag}.png", scale=sc, labels=not args.nolabels)
            crop_w, crop_h = (x1 - x0) * sc, (y1 - y0) * sc
            pre = "E7" if args.nolabels else "E6"
            for grp, card, wf, tpl in ((f"{pre}_ok", u["card_text"], "", f"{pre}_ok.txt"),
                                       (f"{pre}_bad", bad_card, wrong, f"{pre}_bad.txt")):
                if not card:
                    continue
                rows.append({
                    "task_id": f"{u['image_id']}__{u['lesion_id']}__{grp}_d{d}",
                    "group": f"{grp}_d{d}", "image_id": u["image_id"], "lesion_id": u["lesion_id"],
                    "image_path": rel, "card_text": card,
                    "prompt_template": f"{args.out}/prompts/{tpl}",
                    "gt_fdi": gt, "gt_class": u["gt_class"], "gt_position": u.get("gt_position", ""),
                    "wrong_fdi": wf, "hint_fdi": "", "wrong_type": "adjacent" if wf else "",
                    "perturb_seed": "2024", "dose": d, "dx_px": round(sign * dx, 2),
                    "iou_after": round(G.iou(les.bbox, box), 4), "edge_clip": bool(clipped),
                    "neighbor_fdi": wrong, "layout": "crop",
                    "crop_w": round(crop_w), "crop_h": round(crop_h),
                })
        meta.append({"unit": f"{u['image_id']}__{u['lesion_id']}", "gt_fdi": gt,
                     "crop_w": round((x1 - x0) * sc), "crop_h": round((y1 - y0) * sc)})

    dst = out / f"vlm_input_e5e6{'_nl' if args.nolabels else ''}.jsonl"
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8", newline="\n")
    (out / "meta.csv").write_text(
        "unit,gt_fdi,crop_w,crop_h\n" + "".join(f"{m['unit']},{m['gt_fdi']},{m['crop_w']},{m['crop_h']}\n" for m in meta),
        encoding="utf-8", newline="\n")
    import collections
    c = collections.Counter(r["group"] for r in rows)
    print(f"[w3] 输入 {len(rows)} 条 -> {dst}")
    for k in sorted(c):
        print(f"     {k}: {c[k]}")
    if meta:
        ws = sorted(m["crop_w"] for m in meta)
        hs = sorted(m["crop_h"] for m in meta)
        px = [w * h for w, h in zip(ws, hs)]
        print(f"[w3] 裁剪尺寸 中位 {ws[len(ws)//2]}x{hs[len(hs)//2]}，像素中位 {px[len(px)//2]:,}"
              f"（预算 {args.max_pixels:,}；全片 2952x1316 会被压到 ~702k，等效密度约低 3x）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
