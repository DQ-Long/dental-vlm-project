"""用微调 YOLOv8n 在 H2 图像上推理，给出每个单元的"检测器置信度"（供 3.3 的 G4/G5 使用）。

G4/G5 需要一个在单元之间有**方差**的检测置信度：H1/H2 的扰动生产用的是 GT 检测
（detection_confidence 恒为 1.0，分数退化成常数）。本脚本对同一张图跑真实检测器，
把病灶标注框与检测框做 IoU≥0.3 匹配，取匹配框的最高分作为该单元的 detector_conf；
未匹配（漏检）记 0.0 —— 这正是"检测噪声"的来源。

用法：
    .venv\\Scripts\\python.exe tools\\yolo_conf.py --batch results/phase3/h2_test_full results/phase3/h2_train_full
输出：<batch>/metadata/yolo_conf.csv  (unit_id, yolo_conf, iou_match, n_det, matched)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code" / "cv"))


from utils.geometry import iou as bbox_iou  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "models" / "runs" / "dentex_yolov8n" / "weights" / "best.pt"
IMG_DIR = ROOT / "data" / "dentex" / "images"
IOU_MIN = 0.30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", nargs="+", required=True, help="H2 批次目录（含 full_perturb_metadata.csv）")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.05, help="低阈值，保证每个病灶都有候选框")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.weights)
    for b in args.batch:
        bdir = Path(b)
        det_dir = bdir / "detection"
        rows = []
        for f in sorted(det_dir.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            img_id = d["image_id"]
            p = IMG_DIR / f"{img_id}.png"
            if not p.exists():
                continue
            res = model.predict(str(p), conf=args.conf, verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            names = [res.names[int(c)] for c in res.boxes.cls.tolist()]
            scores = res.boxes.conf.cpu().numpy()
            les = [(bb, s) for bb, nm, s in zip(boxes, names, scores) if not str(nm).isdigit()]
            for i, l in enumerate(d.get("lesions", [])):
                bb = [float(x) for x in l["bbox"]]
                best_iou, best_s = 0.0, 0.0
                for db, s in les:
                    iou = bbox_iou(bb, [float(v) for v in db])
                    if iou > best_iou:
                        best_iou, best_s = iou, float(s)
                rows.append({
                    "ukey": f"{img_id}__{l.get('lesion_id', f'L{i+1}')}",
                    "yolo_conf": round(best_s, 4) if best_iou >= IOU_MIN else 0.0,
                    "iou_match": round(best_iou, 4),
                    "n_det": len(les),
                    "matched": int(best_iou >= IOU_MIN),
                })
        out = bdir / "metadata" / "yolo_conf.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        n = len(rows)
        m = sum(r["matched"] for r in rows)
        print(f"[{bdir.name}] {n} 单元，匹配 {m} ({m/n:.1%})，零置信度 {n-m} -> {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
