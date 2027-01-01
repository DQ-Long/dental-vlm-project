"""render_perturb.py —— 扰动样本可视化（人工抽查 / 论文配图用）。

每张图导出 1 张 PNG：
  牙位框（蓝细线 + FDI 标签）、原始病灶框（绿）、以及若干个代表样本的扰动后框（红），
  水平/斜向样本额外画分界线（青色虚线）。
默认只画"每病灶的最大水平偏移"与"最大缩放"，避免图太乱；`--all` 画全部扰动样本。

用法：
  python tools/render_perturb.py                 # 全部检测图
  python tools/render_perturb.py --image-ids case001,case002 --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "cv"))

from PIL import Image, ImageDraw, ImageFont

from utils import config as C
from utils import geometry as G
from utils.metadata import read_csv
from utils.store import iter_detection_files, record_from_json
from utils.store import load_json


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="扰动可视化")
    ap.add_argument("--out-base", default=None, help="输出/输入根目录（并列实验用）")
    ap.add_argument("--image-ids", default=None)
    ap.add_argument("--all", action="store_true", help="同一张图叠加全部扰动框（默认每病灶 2 个代表样本）")
    ap.add_argument("--only-cross", action="store_true",
                    help="只画 cross_boundary=true 的样本（配合 --split 出跨界证据图）")
    ap.add_argument("--split", action="store_true",
                    help="每个扰动样本单独出图（<image_id>__<type>_<NN>.png），便于逐条抽查；文件较多")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def _font(size: int = 20):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _parse_bbox(s: str):
    return [float(x) for x in s.strip("[]").split(",")]


def _sample_caption(r: dict) -> str:
    """单样本图注：方向/符号/档位 + IoU + 跨界/截断 + 牙位变化。"""
    ptype = r["perturb_type"]
    if ptype == "translate":
        sgn = "" if str(r.get("translate_sign")) in ("1", "1.0", "n/a", "") else "-"
        head = f"translate {r.get('translate_direction')} {sgn}{float(r.get('translate_offset_pct') or 0):g}%"
    elif ptype == "scale":
        head = f"scale x{float(r['scale_ratio']):g}"
    else:
        head = f"mislabel {r.get('original_tooth')}->{r.get('perturbed_tooth')}"
    tail = f"IoU {float(r.get('iou_before_after') or 0):.2f}"
    if r.get("cross_boundary") not in (None, "n/a", ""):
        tail += f" cross={r['cross_boundary']}"
    if str(r.get("edge_clip")) == "true":
        tail += " edge_clip"
    if ptype == "mislabel":
        tail += " (no geometry change)"
    return f"{r['perturb_id']}  |  {head}  |  {tail}"


def _draw_caption(im, dr, text: str, font) -> None:
    pad, y = 6, 6
    try:
        tw = dr.textlength(text, font=font)
    except Exception:  # 老版本 PIL / 位图字体
        tw = len(text) * 8
    dr.rectangle([0, 0, min(im.width, tw + 2 * pad), y + 26], fill=(0, 0, 0))
    dr.text((pad, y), text, fill=(255, 235, 120), font=font)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    if args.out_base:
        cfg = C.with_out_base(cfg, args.out_base)
    per_dir = Path(cfg.out_perturb)
    all_csv = per_dir / "metadata_all.csv"
    if not all_csv.exists():
        print("[viz] 缺少 metadata_all.csv，先跑 run_phase1_test.py")
        return 2
    rows = read_csv(all_csv)
    keep = set(args.image_ids.split(",")) if args.image_ids else None

    by_img: dict[str, list[dict]] = {}
    for r in rows:
        if keep and r["source_image_id"] not in keep:
            continue
        by_img.setdefault(r["source_image_id"], []).append(r)

    out_dir = Path(args.out) if args.out else per_dir / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)
    det_map = {Path(f).stem: Path(f) for f in iter_detection_files(cfg.out_detection)}
    n = 0
    n_split = [0]
    for iid in sorted(by_img):
        det_file = det_map.get(iid)
        if det_file is None:
            continue
        rec = record_from_json(load_json(det_file))
        img_path = Path(rec.path)
        if not img_path.is_absolute():
            img_path = Path(cfg.root) / img_path
        if not img_path.exists():
            print(f"[viz] 跳过 {iid}：原图不存在 {img_path}")
            continue
        im = Image.open(img_path).convert("RGB")
        dr = ImageDraw.Draw(im)
        f_tooth, f_les = _font(18), _font(20)
        # 牙位框
        for t in rec.teeth:
            x1, y1, x2, y2 = t.bbox
            dr.rectangle([x1, y1, x2, y2], outline=(70, 130, 200), width=2)
            dr.text((x1 + 3, y1 + 2), t.tooth_id, fill=(90, 170, 240), font=f_tooth)
        # 原始病灶框
        for les in rec.lesions:
            x1, y1, x2, y2 = les.bbox
            dr.rectangle([x1, y1, x2, y2], outline=(0, 160, 60), width=2)
            dr.text((x1 + 2, max(0, y1 - 22)), f"{les.lesion_id}:{les.tooth_id or 'uncertain'}", fill=(0, 200, 80), font=f_les)

        # 选代表样本：每病灶取"最大 offset_pct 的水平平移" + "最大 |ratio-1| 的缩放"
        picked: list[dict] = []
        if args.all:
            picked = by_img[iid]
        else:
            groups: dict[tuple, list[dict]] = {}
            for r in by_img[iid]:
                key = (r["lesion_id"], r["perturb_type"])
                if r["perturb_type"] == "translate" and r["translate_direction"] != "horizontal":
                    continue
                groups.setdefault(key, []).append(r)
            for (lid, ptype), rs in groups.items():
                if ptype == "translate":
                    picked.append(max(rs, key=lambda r: float(r["translate_offset_pct"] or 0)))
                elif ptype == "scale":
                    picked.append(max(rs, key=lambda r: abs(float(r["scale_ratio"]) - 1.0)))
                else:
                    picked.append(rs[0])

        if args.split:
            f_cap = _font(19)
            sel = by_img[iid]
            if args.only_cross:
                sel = [r for r in sel if str(r.get("cross_boundary")).lower() == "true"]
            for r in sel:
                im2 = im.copy()
                dr2 = ImageDraw.Draw(im2)
                x1, y1, x2, y2 = _parse_bbox(r["bbox_perturbed"])
                dr2.rectangle([x1, y1, x2, y2], outline=(220, 30, 30), width=3)
                bx = r.get("boundary_x", "n/a")
                if bx and bx != "n/a":
                    sep = float(bx)
                    for yy in range(0, im2.height, 12):
                        dr2.line([sep, yy, sep, min(im2.height, yy + 6)], fill=(0, 150, 160), width=1)
                _draw_caption(im2, dr2, _sample_caption(r), f_cap)
                tag = r["perturb_id"].split("_", 2)[-1]
                im2.save(out_dir / f"{iid}__{tag}.png")
                n_split[0] += 1
            continue

        for r in picked:
            x1, y1, x2, y2 = _parse_bbox(r["bbox_perturbed"])
            color = (220, 30, 30)
            dr.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = r["perturb_id"].split("_", 2)[-1]
            dr.text((x1 + 3, min(im.height - 22, y2 + 2)), label, fill=(255, 90, 90), font=f_tooth)
            bx = r.get("boundary_x", "n/a")
            if bx and bx != "n/a":
                sep = float(bx)
                for yy in range(0, im.height, 12):  # 虚线
                    dr.line([sep, yy, sep, min(im.height, yy + 6)], fill=(0, 150, 160), width=1)

        out = out_dir / f"{iid}.png"
        im.save(out)
        n += 1
    if args.split:
        print(f"[viz] 单样本导出 {n_split[0]} 张（{n} 张底图）-> {out_dir}")
    else:
        print(f"[viz] 导出 {n} 张 -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
