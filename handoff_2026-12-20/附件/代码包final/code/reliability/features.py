"""阶段 2.3 特征工程：从批量结果 + 检测 JSON 构造特征表。

一行 = 一个 (unit, arm)。unit 级特征在各臂之间共享，arm 级特征（iou/offset/scale）随臂变化。

用法（被 run_reliability.py 调用，也可单独 dump）：
  python code/reliability/features.py --batch results/phase2/batch_50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "cv"))

from utils import boundary as B, geometry as G  # noqa: E402
from utils.store import load_json, record_from_json  # noqa: E402


def _img_stats(path: Path) -> dict:
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((256, 256)), dtype=np.float32)
    return {
        "img_mean": round(float(a.mean()), 2),
        "img_std": round(float(a.std()), 2),
        "img_contrast": round(float(np.percentile(a, 95) - np.percentile(a, 5)), 2),
    }


def unit_features(det_dir: Path, batch_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(det_dir.glob("*.json")):
        rec = record_from_json(load_json(f))
        img = ROOT / rec.path if not Path(rec.path).is_absolute() else Path(rec.path)
        stats = _img_stats(img) if img.exists() else {"img_mean": np.nan, "img_std": np.nan, "img_contrast": np.nan}
        for les in rec.lesions:
            if not les.tooth_id:
                continue
            tooth = rec.tooth_by_id(les.tooth_id)
            if tooth is None:
                continue
            nb = None
            best = None
            cx = G.center(tooth.bbox)[0]
            for other in rec.teeth:
                if other.tooth_id == tooth.tooth_id:
                    continue
                sep = B.separator_x(tooth.bbox, other.bbox)
                d = abs(cx - sep)
                if best is None or d < best[0]:
                    best = (d, other, sep)
            if best is not None:
                d, nb, sep = best
                dist_pct = d / max(1.0, tooth.bbox[2] - tooth.bbox[0])
                nb_overlap = round(G.intersection_area(les.bbox, nb.bbox) / max(1.0, G.area(les.bbox)), 4)
                nb_id = nb.tooth_id
            else:
                dist_pct, nb_overlap, nb_id = np.nan, 0.0, ""
            rows.append(
                {
                    "image_id": rec.image_id,
                    "unit_id": les.lesion_id,
                    "gt_fdi": les.tooth_id,
                    "neighbor": nb_id,
                    "category": les.category,
                    "cls_conf": float(les.confidence),
                    "les_area": round(G.area(les.bbox) / (rec.width * rec.height), 5),
                    "les_aspect": round(G.width(les.bbox) / max(1.0, G.height(les.bbox)), 3),
                    "tooth_w": round(G.width(tooth.bbox), 1),
                    "iou_box": round(G.iou(les.bbox, tooth.bbox), 4),
                    "neighbor_overlap": nb_overlap,
                    "dist_sep_pct": round(float(dist_pct), 4) if dist_pct == dist_pct else np.nan,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def load_rows(batch_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((batch_dir / "vlm_output").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["pred_fdi"] = df["pred_fdi"].astype(object)
    df["vlm_error"] = (df["pred_fdi"].astype(str) != df["gt_fdi"].astype(str)).astype(int)
    if "wrong_fdi" in df.columns:
        wrong = df["wrong_fdi"].astype(str).replace({"None": "", "nan": "", "NaN": ""})
        df["cv_error"] = ((wrong != "") & (wrong != df["gt_fdi"].astype(str))).astype(int)
    else:
        df["cv_error"] = 0
    df["arm"] = df["arm"].astype(str)
    df["iou"] = df["iou"].astype(float)
    df["center_offset_px"] = df["center_offset_px"].astype(float)
    df["cross_boundary"] = df["cross_boundary"].astype(int)
    df["offset_pct"] = df["perturb_param"].astype(float) / 100.0
    return df


def build(batch_dir: Path, det_dir: Path) -> pd.DataFrame:
    rows = load_rows(batch_dir)
    units = unit_features(det_dir, batch_dir)
    df = rows.merge(units, on=["image_id", "unit_id"], how="left", suffixes=("", "_u"))
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="results/phase2/batch_50")
    ap.add_argument("--det", default="results/phase1/cv_output_dentex_wide/detection")
    ap.add_argument("--out", default="results/phase2/reliability/features.csv")
    args = ap.parse_args(argv)
    df = build(ROOT / args.batch, ROOT / args.det)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[feat] {len(df)} 行 × {df.shape[1]} 列 -> {out.relative_to(ROOT)}")
    print(f"[feat] 臂分布 {df['arm'].value_counts().to_dict()}")
    print(f"[feat] vlm_error 率 {df['vlm_error'].mean():.3f} / cv_error 率 {df['cv_error'].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
