"""生成 E4 盲测用的"看不见病灶"图：整体置黑 / 把病灶牙涂掉。

为什么要做：B1（仅原图）只有 2.5% 的正确率，不能证明"模型不看图"——图上没有牙位编号，
人类也推不出 FDI。要证明模型是否真的在看影像，就得让它**看得见、但看不见那个病灶**：
- `black`：整张图置黑，只剩病灶卡文字。若答案与 B2 一致 → 它根本不看影像。
- `mask`：把病灶所在牙的整块矩形用周围背景灰度涂掉，其余牙、牙弓走势都保留。
  若答案仍与 B2 一致 → 它是在"照着卡说话"，而不是在数牙。

用法（一般由 build_week2_inputs.py 调用，也可单独跑）：
    python tools/make_blind.py --image data/dentex/images/train_162.png --bbox 2100,700,2600,1300 --mode both --out results/phase2/inputs/blind
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def _ring_median(im: Image.Image, bbox) -> int:
    """取框外一圈像素的中位灰度，用作涂抹色（比固定灰更贴合背景）。"""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    w, h = im.size
    pad = max(8, int(0.06 * max(x2 - x1, y2 - y1)))
    bx1, by1 = max(0, x1 - pad), max(0, y1 - pad)
    bx2, by2 = min(w, x2 + pad), min(h, y2 + pad)
    px = im.load()
    vals = []
    step = max(1, (bx2 - bx1) // 60)
    for x in range(bx1, bx2, step):
        for y in (by1, max(0, by1 + 1), min(h - 1, by2 - 1), min(h - 1, by2 - 2)):
            vals.append(px[x, y])
    for y in range(by1, by2, step):
        for x in (bx1, max(0, bx1 + 1), min(w - 1, bx2 - 1), min(w - 1, bx2 - 2)):
            vals.append(px[x, y])
    vals = [v for v in vals if v is not None]
    return int(sorted(vals)[len(vals) // 2]) if vals else 0


def make_black(src: Path, dst: Path) -> None:
    with Image.open(src) as im:
        Image.new("L", im.size, 0).save(dst, optimize=True)


def make_mask(src: Path, bbox, dst: Path) -> None:
    with Image.open(src) as im:
        im = im.convert("L")
        fill = _ring_median(im, bbox)
        dr = ImageDraw.Draw(im)
        dr.rectangle([int(round(v)) for v in bbox], fill=fill)
        im.save(dst, optimize=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E4 盲测图生成")
    ap.add_argument("--image", required=True)
    ap.add_argument("--bbox", required=True, help="x1,y1,x2,y2（要涂掉的区域，通常=病灶牙框）")
    ap.add_argument("--mode", default="both", choices=["black", "mask", "both"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    src, out = Path(args.image), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bbox = [float(v) for v in args.bbox.split(",")]
    stem = src.stem
    if args.mode in ("black", "both"):
        make_black(src, out / f"{stem}__black.png")
    if args.mode in ("mask", "both"):
        make_mask(src, bbox, out / f"{stem}__mask.png")
    print(f"[blind] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
