"""检测器评测：YOLO 微调权重 vs 神谕（GT）标注。

回答三件事（`docs/PLAN_week3.md` §4 周一上午的验收项）：
1. 病灶/牙位的 recall@IoU0.5 是多少（能不能撑起 H2）；
2. 置信度**是否有方差**（阶段 2 的 G4 死在"常数 1.0"上）；
3. 牙位编号是否认得对（同 FDI 且 IoU≥0.5 的比例）——这是 H1/H2 的牙位口径前提。

用法：
    python tools/eval_detector.py --pred results/phase1/cv_output_yolo_test/detection \
        --gt results/phase1/cv_output_gt_full/detection --split test
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", default="results/phase1/cv_output_gt_full/detection")
    ap.add_argument("--split", default="test", choices=["test", "val", "all"])
    ap.add_argument("--out", default="results/phase3/detector_eval.json")
    args = ap.parse_args(argv)

    pred_dir, gt_dir = ROOT / args.pred, ROOT / args.gt
    ids = [p.stem for p in gt_dir.glob("*.json")]
    if args.split != "all":
        sp = json.loads((ROOT / "data/source_a/splits/split.json").read_text(encoding="utf-8"))
        keep = set(sp.get("splits", sp)[args.split])
        ids = [i for i in ids if i in keep]

    lesion_c = collections.Counter()
    tooth_c = collections.Counter()
    confs = collections.defaultdict(list)
    per_image = []
    missed_gt = []

    for iid in ids:
        g = json.loads((gt_dir / f"{iid}.json").read_text(encoding="utf-8-sig"))
        p = json.loads((pred_dir / f"{iid}.json").read_text(encoding="utf-8-sig")) if (pred_dir / f"{iid}.json").is_file() else {"lesions": [], "teeth": []}
        g_les = [l for l in g.get("lesions", []) if l.get("bbox")]
        g_teeth = [t for t in g.get("teeth", []) if t.get("bbox")]
        p_les = [l for l in p.get("lesions", []) if l.get("bbox")]
        p_teeth = [t for t in p.get("teeth", []) if t.get("bbox")]

        def match(gts, preds, tag):
            used = set()
            hit = 0
            for gt in gts:
                best, bj = 0.0, -1
                for j, pr in enumerate(preds):
                    if j in used:
                        continue
                    v = iou(gt["bbox"], pr["bbox"])
                    if v > best:
                        best, bj = v, j
                if best >= 0.5:
                    hit += 1
                    used.add(bj)
                    confs[tag].append(float(preds[bj].get("confidence") or preds[bj].get("score") or 0.0))
                else:
                    missed_gt.append((iid, tag, str(gt.get("tooth_id") or gt.get("category")),
                                      str(gt.get("category") or "")))
            return hit, len(used)

        lh, lused = match(g_les, p_les, "lesion")
        th, tused = match(g_teeth, p_teeth, "tooth")
        lesion_c["gt"] += len(g_les)
        lesion_c["hit"] += lh
        lesion_c["pred"] += len(p_les)
        tooth_c["gt"] += len(g_teeth)
        tooth_c["hit"] += th
        tooth_c["pred"] += len(p_teeth)
        per_image.append({"image_id": iid, "gt_lesions": len(g_les), "hit_lesions": lh,
                          "gt_teeth": len(g_teeth), "hit_teeth": th,
                          "pred_lesions": len(p_les), "pred_teeth": len(p_teeth)})

    # 牙位编号一致率：同 FDI 且 IoU>=0.5
    fdi_ok = fdi_n = 0
    for iid in ids:
        g = json.loads((gt_dir / f"{iid}.json").read_text(encoding="utf-8-sig"))
        p = json.loads((pred_dir / f"{iid}.json").read_text(encoding="utf-8-sig")) if (pred_dir / f"{iid}.json").is_file() else {"teeth": []}
        for gt in g.get("teeth", []):
            if not gt.get("bbox"):
                continue
            fdi_n += 1
            for pr in p.get("teeth", []):
                if str(pr.get("tooth_id")) == str(gt.get("tooth_id")) and iou(gt["bbox"], pr["bbox"]) >= 0.5:
                    fdi_ok += 1
                    break

    def rate(a, b):
        return round(a / b, 4) if b else 0.0

    rep = {
        "pred": args.pred, "gt": args.gt, "split": args.split, "images": len(ids),
        "lesion": {"recall@0.5": rate(lesion_c["hit"], lesion_c["gt"]),
                   "gt": lesion_c["gt"], "hit": lesion_c["hit"], "pred": lesion_c["pred"],
                   "precision_proxy": rate(lesion_c["hit"], lesion_c["pred"])},
        "tooth": {"recall@0.5": rate(tooth_c["hit"], tooth_c["gt"]),
                  "gt": tooth_c["gt"], "hit": tooth_c["hit"], "pred": tooth_c["pred"]},
        "fdi_match_rate": rate(fdi_ok, fdi_n),
        "conf": {k: {"n": len(v), "mean": round(st.mean(v), 4) if v else None,
                     "sd": round(st.pstdev(v), 4) if len(v) > 1 else 0.0,
                     "min": round(min(v), 4) if v else None,
                     "max": round(max(v), 4) if v else None}
                 for k, v in confs.items()},
        "missed_gt_sample": missed_gt[:20],
    }
    outp = ROOT / args.out
    outp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    ip = outp.with_name("detector_per_image.csv")
    with ip.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(per_image)
    print(json.dumps({k: rep[k] for k in ("images", "lesion", "tooth", "fdi_match_rate", "conf")},
                     ensure_ascii=False, indent=2))
    print("->", outp.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
