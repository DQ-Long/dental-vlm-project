"""构建"自然错卡"批次（H2-natural）：卡片完全由部署侧 CV 输出生成，不注入任何错卡。

与 H2（构造错卡）的区别：
- 卡片牙位 = 微调 YOLOv8 的检出口 + 几何配对结果（含检测器的漏检/错配/FDI 误判）；
- 没有任何 `mis_adj` 式的人为替换，GT 只用于**事后评分**，绝不进入卡片。

步骤：
1. 在 val 子集上挑出"GT 有根尖周病灶且 FDI 有效"的图；
2. 用微调权重推理 → 部署侧 detection JSON（teeth/lesions + 配对）；
3. 同时导出 GT detection JSON（仅供评分：病灶真实牙位）；
4. 写清单 CSV 供 `batch_phase2.py` 使用。

用法：
    python tools/make_natural_batch.py --weights models/yolo_dentex_yolov8n/weights/best.pt \
        --subsets val --conf 0.10 --imgsz 1024 --out-data results/phase3/natural_detect
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))

LESION_ALIASES = {"periapical_lesion", "periapical_radiolucency", "periapical"}


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def euclid(x1, y1, x2, y2) -> float:
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def containment(inner, outer) -> float:
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return inter / area if area > 0 else 0.0


def pair_lesion(bbox, teeth, policy="strict"):
    """部署侧配对：IoU 优先 → 中心落在牙位框内 → 最近牙（限 0.6 倍短边）。"""
    if not teeth:
        return None, "no_tooth_detected"
    best = max(teeth, key=lambda t: iou(bbox, t["bbox"]))
    if iou(bbox, best["bbox"]) >= 0.3:
        return best["tooth_id"], "iou"
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    for t in teeth:
        if containment([cx, cy, cx, cy], t["bbox"]) > 0 or (
            t["bbox"][0] <= cx <= t["bbox"][2] and t["bbox"][1] <= cy <= t["bbox"][3]
        ):
            return t["tooth_id"], "center_inside"
    d, t = min(((euclid((t["bbox"][0] + t["bbox"][2]) / 2, (t["bbox"][1] + t["bbox"][3]) / 2, cx, cy), t)
                for t in teeth), key=lambda x: x[0])
    if policy == "nearest":
        return t["tooth_id"], "nearest_forced"
    short = min(t["bbox"][2] - t["bbox"][0], t["bbox"][3] - t["bbox"][1])
    if d <= 0.6 * short:
        return t["tooth_id"], "nearest"
    return None, "too_far"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/yolo_dentex_yolov8n/weights/best.pt")
    ap.add_argument("--subsets", default="val", help="逗号分隔：val / test / train")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-data", default="results/phase3/natural_detect")
    ap.add_argument("--list-csv", default="data/final/list_natural.csv")
    ap.add_argument("--mode", default="natural", choices=["natural", "assign"],
                    help="natural=卡片全由检测器产出；assign=病灶框用 GT（检测神谕），牙位用部署配对")
    ap.add_argument("--pair-policy", default="strict", choices=["strict", "nearest"],
                    help="strict=配对不成功就 uncertain；nearest=总是给最近牙（部署里常见的简化策略）")
    a = ap.parse_args()

    from ultralytics import YOLO

    classes = json.load(open(ROOT / "data/yolo_dentex/classes.json", encoding="utf-8"))["classes"]
    split = json.load(open(ROOT / "data/source_a/splits/split.json", encoding="utf-8"))["splits"]
    want = {s.strip() for s in a.subsets.split(",") if s.strip()}
    ids = sorted({i for s in want for i in split[s]})

    ann = pd.read_csv(ROOT / "data/source_a/parsed/annotations.csv", encoding="utf-8-sig")
    idx = pd.read_csv(ROOT / "data/source_a/parsed/images.csv", encoding="utf-8-sig").set_index("image_id")

    per = ann[(ann.image_id.isin(ids)) & (ann.diagnosis.isin(["periapical_lesion"])) & (ann.fdi_valid)]
    keep = sorted(per.image_id.unique())
    if a.limit:
        keep = keep[: a.limit]
    print(f"[natural] 候选图 {len(keep)}（{sorted(want)} 中有根尖周病灶且 FDI 有效）")

    det_dir = ROOT / a.out_data / "deploy" / "detection"
    gt_dir = ROOT / a.out_data / "gt" / "detection"
    for d in (det_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(ROOT / a.weights))
    paths = [ROOT / "data/dentex/images" / f"{i}.png" for i in keep]
    paths = [p for p in paths if p.exists()]
    res = model.predict([str(p) for p in paths], imgsz=a.imgsz, conf=a.conf, verbose=False)

    rows = []
    n_les = n_assigned = 0
    for r in res:
        img_id = Path(r.path).stem
        teeth, lesions = [], []
        for b in r.boxes:
            cls = classes[int(b.cls)]
            xyxy = [float(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf)
            if len(cls) == 2 and cls.isdigit():
                teeth.append({"tooth_id": cls, "bbox": xyxy, "confidence": round(conf, 4)})
            elif cls.lower() in LESION_ALIASES:
                lesions.append({"category": "periapical_lesion", "bbox": xyxy, "confidence": round(conf, 4)})
        if a.mode == "assign":
            g = ann[(ann.image_id == img_id) & (ann.diagnosis == "periapical_lesion") & (ann.fdi_valid)]
            lesions = [{"category": "periapical_lesion",
                        "bbox": [x.bbox_x, x.bbox_y, x.bbox_x + x.bbox_w, x.bbox_y + x.bbox_h],
                        "confidence": 1.0} for x in g.itertuples()]
            lesions.sort(key=lambda x: -x["bbox"][1])
        else:
            lesions.sort(key=lambda x: -x["confidence"])
        out_les = []
        for i, l in enumerate(lesions, 1):
            tid, how = pair_lesion(l["bbox"], teeth, a.pair_policy)
            n_les += 1
            n_assigned += int(tid is not None)
            out_les.append({"lesion_id": f"L{i}", "category": "periapical_lesion", "bbox": l["bbox"],
                            "confidence": l["confidence"], "tooth_id": tid,
                            "pairing_status": "assigned" if tid else "uncertain",
                            "pairing_method": how})
        h, w = r.orig_shape
        rec = {"schema_version": "v1", "image_id": img_id,
               "image_path": f"data/dentex/images/{img_id}.png",
               "image_size": {"width": int(w), "height": int(h)},
               "detector": {"backend": "yolo_natural", "weights": a.weights, "imgsz": a.imgsz,
                            "conf": a.conf, "iou": 0.7},
               "teeth": teeth, "lesions": out_les,
               "timing_ms": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0, "total": 0.0}}
        (det_dir / f"{img_id}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")

        # GT：同一批图的人工标注（仅供评分）
        g = ann[(ann.image_id == img_id) & (ann.fdi_valid)]
        g_teeth = [{"tooth_id": str(int(x.fdi)), "bbox": [x.bbox_x, x.bbox_y, x.bbox_x + x.bbox_w, x.bbox_y + x.bbox_h],
                    "confidence": 1.0} for x in g.itertuples()]
        g_les = [{"lesion_id": f"G{i}", "category": "periapical_lesion",
                  "bbox": [x.bbox_x, x.bbox_y, x.bbox_x + x.bbox_w, x.bbox_y + x.bbox_h],
                  "confidence": 1.0, "tooth_id": str(int(x.fdi)), "pairing_status": "assigned"}
                 for i, x in enumerate(g[g.diagnosis == "periapical_lesion"].itertuples(), 1)]
        grec = {"schema_version": "v1", "image_id": img_id,
                "image_path": f"data/dentex/images/{img_id}.png",
                "image_size": {"width": int(w), "height": int(h)},
                "detector": {"backend": "gt", "weights": "n/a", "imgsz": a.imgsz, "conf": 0.25, "iou": 0.7},
                "teeth": g_teeth, "lesions": g_les,
                "timing_ms": {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0, "total": 0.0}}
        (gt_dir / f"{img_id}.json").write_text(json.dumps(grec, ensure_ascii=False), encoding="utf-8")

        n_ass = sum(1 for l in out_les if l["tooth_id"])
        if n_ass:
            n_used = min(n_ass, 2)
            rows.append({"image_id": img_id, "subset": "natural",
                         "n_units_total": n_ass, "n_units_used": n_used,
                         "diagnoses": "periapical_lesion",
                         "image_path": f"data/dentex/images/{img_id}.png",
                         "split": "val" if img_id in set(split["val"]) else "train"})

    lc = ROOT / a.list_csv
    lc.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(lc, index=False, encoding="utf-8-sig")
    print(f"[natural] 图 {len(res)} / 病灶检出 {n_les} / 已配对 {n_assigned}"
          f"（{n_assigned / n_les:.1%}） / 可评单元 {len(rows)} -> {lc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
