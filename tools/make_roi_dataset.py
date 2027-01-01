# -*- coding: utf-8 -*-
"""A1: 从 source_a 的 3529 个有效疾病框裁 ROI（根尖周二分类）。

用法:
  python tools/make_roi_dataset.py            # 生成 data/roi/roi_splits.csv + images/
输出:
  data/roi/images/{train,val,test}/{image_id}_{box_id}.jpg  (512x512, L)
  data/roi/roi_splits.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ROI = ROOT / "data" / "roi"
IMG_DIR = ROOT / "data" / "dentex" / "images"
MARGIN = 0.15
SIZE = 512


def square_crop(img: np.ndarray, box: tuple[float, float, float, float], margin: float = MARGIN,
                size: int = SIZE) -> np.ndarray:
    H, W = img.shape[:2]
    x, y, w, h = box
    side = max(w, h) * (1.0 + 2 * margin)
    side = max(side, 8.0)
    cx, cy = x + w / 2.0, y + h / 2.0
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = x1 + int(round(side)), y1 + int(round(side))
    canvas = np.zeros((side_i := int(round(side)), side_i), dtype=np.uint8)
    sx1, sy1 = max(x1, 0), max(y1, 0)
    sx2, sy2 = min(x2, W), min(y2, H)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - y1: sy2 - y1, sx1 - x1: sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return np.asarray(Image.fromarray(canvas, mode="L").resize((size, size), Image.BILINEAR))


def main() -> None:
    ann = pd.read_csv(ROOT / "data" / "source_a" / "parsed" / "annotations.csv")
    valid = ann[ann["diagnosis"].notna()].copy()
    split = json.loads((ROOT / "data" / "source_a" / "splits" / "split.json").read_text(encoding="utf-8"))
    inv = {im: k for k, v in split["splits"].items() for im in v}
    valid["split"] = valid["image_id"].map(inv)
    assert valid["split"].notna().all(), "split 映射缺失"
    valid["label"] = (valid["diagnosis"] == "periapical_lesion").astype(int)

    rows = []
    cache = {}
    for _, r in valid.iterrows():
        iid = r["image_id"]
        if iid not in cache:
            cache[iid] = np.asarray(Image.open(IMG_DIR / f"{iid}.png").convert("L"))
        img = cache[iid]
        crop = square_crop(img, (float(r["bbox_x"]), float(r["bbox_y"]),
                                 float(r["bbox_w"]), float(r["bbox_h"])))
        rel = Path("data/roi/images") / r["split"] / f"{iid}_{int(r['box_id'])}.jpg"
        out = ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop, mode="L").save(out, quality=92)
        rows.append({
            "image_id": iid, "box_id": int(r["box_id"]), "split": r["split"],
            "fdi": str(r["fdi"]), "diagnosis": r["diagnosis"], "label": int(r["label"]),
            "bbox_x": float(r["bbox_x"]), "bbox_y": float(r["bbox_y"]),
            "bbox_w": float(r["bbox_w"]), "bbox_h": float(r["bbox_h"]),
            "crop_path": rel.as_posix(),
        })
    df = pd.DataFrame(rows)
    ROI.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROI / "roi_splits.csv", index=False)
    print(f"[roi] {len(df)} crops -> {ROI / 'roi_splits.csv'}")
    print(df.groupby(["split", "label"]).size().to_string())
    print("per-class:", df.groupby(["split", "diagnosis"]).size().to_string())


if __name__ == "__main__":
    main()
