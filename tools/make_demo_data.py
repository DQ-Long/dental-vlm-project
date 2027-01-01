"""make_demo_data.py —— 生成用于全链路自检的"合成全景片"小样本集（非真实数据）。

为什么需要：仓库内没有 DENTEX/PanoraDent 影像与牙科权重，无法取得真实检测结果。
本脚本生成结构与真实全景片同构的合成片子（牙位框 + 根尖周透射影 + COCO/YOLO 标注），
只用于验证"检测->配对->病灶卡->三类扰动->元数据->可行性表"流程是否正确，
**不可**用于任何精度的论文表述（报告中须标 backend=gt / synthetic）。

用法：python tools/make_demo_data.py --out data/demo --images 40 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
W, H = 1600, 800
LESION_NAME = "periapical_radiolucency"

# 牙列布局：每张图取一条连续牙弓片段（FDI 由左到右排列）
LAYOUTS = [
    [34, 35, 36, 37, 38],
    [44, 45, 46, 47, 48],
    [36, 37, 38, 46, 47, 48],
    [35, 36, 37, 46, 47],
    [36, 37, 38, 41, 42, 43],
    [45, 46, 47, 48],
]


def build_boxes(ids: list[int], rng: random.Random) -> list[tuple[int, tuple[float, float, float, float]]]:
    n = len(ids)
    margin = 110.0
    spacing = (W - 2 * margin) / n
    out = []
    for i, tid in enumerate(ids):
        cx = margin + spacing * (i + 0.5)
        tw = spacing * 0.80
        y0 = H * 0.16 + 70 * ((cx - W / 2) / (W / 2)) ** 2 + rng.uniform(-6, 6)
        th = H * 0.52
        out.append((tid, (cx - tw / 2, y0, cx + tw / 2, y0 + th)))
    return out


def draw_tooth(img: np.ndarray, box, rng: random.Random) -> None:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    tw = x2 - x1
    th = y2 - y1
    crown_bot = y1 + 0.38 * th
    bright = rng.uniform(105, 135)
    ys, ye = int(y1), int(crown_bot)
    xs, xe = int(x1), int(x2)
    img[ys:ye, xs:xe] += bright
    # 牙根：沿 y 逐行收窄
    for row in range(int(crown_bot), int(y2)):
        t = (row - crown_bot) / max(1.0, (y2 - crown_bot))
        hw = (0.5 - 0.33 * t) * tw
        img[row, int(cx - hw) : int(cx + hw)] += bright * 0.78
    # 咬合面高光
    img[ys : ys + 6, xs:xe] += 55


def draw_lesion(img: np.ndarray, bbox) -> None:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = max(2.0, (x2 - x1) / 2), max(2.0, (y2 - y1) / 2)
    xs, xe = max(0, int(x1) - 2), min(W, int(x2) + 3)
    ys, ye = max(0, int(y1) - 2), min(H, int(y2) + 3)
    yy, xx = np.mgrid[ys:ye, xs:xe]
    mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    region = img[ys:ye, xs:xe]
    region[mask] *= 0.52
    img[ys:ye, xs:xe] = region


def make_one(idx: int, rng: random.Random, np_rng: np.random.Generator):
    layout = LAYOUTS[rng.randrange(len(LAYOUTS))]
    boxes = build_boxes(layout, rng)
    img = np.full((H, W), 16.0, np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    img += np.clip(34 * (1 - dist), 0, None)

    for _, box in boxes:
        draw_tooth(img, box, rng)

    lesions = []
    n_les = 1 if rng.random() < 0.65 else 2
    chosen = rng.sample(range(len(boxes)), k=min(n_les, len(boxes)))
    for k, ti in enumerate(sorted(chosen)):
        tid, (x1, y1, x2, y2) = boxes[ti]
        tw, th = x2 - x1, y2 - y1
        lw = tw * rng.uniform(0.18, 0.36)
        lh = lw * rng.uniform(0.85, 1.25)
        mode = rng.random()
        if mode < 0.40 and ti + 1 < len(boxes):
            # 骑在牙间隙上（易判 uncertain / 易跨界）
            nb = boxes[ti + 1][1]
            cx = (x2 + nb[0]) / 2 + rng.uniform(-0.10, 0.10) * tw
        elif mode < 0.55:
            # 靠牙位右侧边界（跨界对照组）
            cx = x2 - rng.uniform(0.05, 0.14) * tw
        else:
            cx = (x1 + x2) / 2 + rng.uniform(-0.22, 0.22) * tw
        cy = y1 + th * rng.uniform(0.58, 0.86)
        lesions.append(
            (
                f"L{k + 1}",
                LESION_NAME,
                (
                    max(1.0, min(W - 2.0, cx - lw / 2)),
                    max(1.0, min(H - 2.0, cy - lh / 2)),
                    max(2.0, min(W - 1.0, cx + lw / 2)),
                    max(3.0, min(H - 1.0, cy + lh / 2)),
                ),
                {"straddle": mode < 0.40, "near_edge": 0.40 <= mode < 0.55},
            )
        )

    for _, _, bbox, _ in lesions:
        draw_lesion(img, bbox)

    img += np_rng.normal(0, 5.0, (H, W))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, boxes, lesions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成合成全景片小样本集（方法学自检用）")
    ap.add_argument("--out", default=str(ROOT / "data" / "demo"))
    ap.add_argument("--images", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    out = Path(args.out)
    img_dir = out / "images"
    ann_dir = out / "annotations"
    lab_dir = out / "labels"
    for d in (img_dir, ann_dir, lab_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    coco_images, coco_anns = [], []
    used_cats: set[str] = set()
    manifest = []
    ann_id = 1
    for i in range(1, args.images + 1):
        image_id = f"case{i:03d}"
        img, boxes, lesions = make_one(i, rng, np_rng)
        Image.fromarray(img, mode="L").save(img_dir / f"{image_id}.png")
        coco_images.append({"id": i, "file_name": f"{image_id}.png", "width": W, "height": H})
        for tid, (x1, y1, x2, y2) in boxes:
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": i,
                    "category_id": None,  # 稍后回填
                    "fdi": tid,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "iscrowd": 0,
                    "score": 1.0,
                }
            )
            used_cats.add(str(tid))
            ann_id += 1
        for lid, cat, (x1, y1, x2, y2), flags in lesions:
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": i,
                    "category_id": None,
                    "lesion_id": lid,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "iscrowd": 0,
                    "score": 1.0,
                }
            )
            used_cats.add(cat)
            ann_id += 1
        manifest.append(
            {
                "image_id": image_id,
                "layout": "|".join(str(t) for t in [b[0] for b in boxes]),
                "teeth": len(boxes),
                "lesions": len(lesions),
                "straddle_lesions": sum(1 for l in lesions if l[3]["straddle"]),
                "near_edge_lesions": sum(1 for l in lesions if l[3]["near_edge"]),
            }
        )

    cat_names = sorted(used_cats, key=lambda s: (0, int(s)) if s.isdigit() else (1, s))
    cat_id = {name: idx + 1 for idx, name in enumerate(cat_names)}
    for a in coco_anns:
        key = a.pop("fdi", None)
        if key is not None:
            a["category_id"] = cat_id[str(key)]
        else:
            a["category_id"] = cat_id[LESION_NAME]

    coco = {
        "info": {"description": "SYNTHETIC panoramic demo set (not real dental images)", "seed": args.seed},
        "licenses": [],
        "images": coco_images,
        "annotations": coco_anns,
        "categories": [{"id": cid, "name": name} for name, cid in cat_id.items()],
    }
    with open(ann_dir / "instances.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # 同一批数据的 YOLO TXT 版本（验证两种标注格式的解析）
    (lab_dir / "classes.txt").write_text("\n".join(cat_names) + "\n", encoding="utf-8", newline="\n")
    by_img: dict[int, list[dict]] = {}
    for a in coco_anns:
        by_img.setdefault(a["image_id"], []).append(a)
    for i in range(1, args.images + 1):
        lines = []
        for a in by_img.get(i, []):
            x, y, w, h = a["bbox"]
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            cid = a["category_id"] - 1
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
        (lab_dir / f"case{i:03d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)

    print(f"[demo] {args.images} 张 -> {img_dir}")
    print(f"[demo] COCO: {ann_dir / 'instances.json'} | YOLO: {lab_dir} | manifest: {out / 'manifest.csv'}")
    print(f"[demo] 类别: {cat_names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
