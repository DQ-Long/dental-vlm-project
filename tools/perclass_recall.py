"""按疾病类分别统计检测定位/类别命中（IoU>=0.50 一对一最大匹配）。

用法：python tools/perclass_recall.py [--dir 结果目录] [--split test]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import linear_sum_assignment

import verify_fdi_localization as V

CLASSES = ["caries", "deep_caries", "impacted_tooth", "periapical_lesion"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(V.OUT))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    V.OUT = Path(args.dir)
    ann, ids, gt = V.load_split_gt(args.split)
    raw = V.load_raw(args.split)
    for conf in (0.25, 0.05):
        print("== lesion conf", conf)
        tot = {d: sum(int((g["diagnosis"] == d).sum()) for g in gt.values()) for d in CLASSES}
        loc = {d: 0 for d in CLASSES}
        cls = {d: 0 for d in CLASSES}
        for iid, j in raw.items():
            g = gt[iid]
            if len(g) == 0:
                continue
            les = [l for l in j["lesions"] if l["confidence"] >= conf]
            n, m = len(g), len(les)
            W = np.zeros((n, m))
            for a in range(n):
                gb = (g.loc[a, "bbox_x"], g.loc[a, "bbox_y"],
                      g.loc[a, "bbox_x"] + g.loc[a, "bbox_w"], g.loc[a, "bbox_y"] + g.loc[a, "bbox_h"])
                for b, l in enumerate(les):
                    v = V.iou(gb, tuple(l["bbox"]))
                    if v >= 0.5:
                        W[a, b] = 1000 + v
            ri, ci = linear_sum_assignment(-W) if m else ([], [])
            for a, b in zip(ri, ci):
                if W[a, b] > 0:
                    d = g.loc[a, "diagnosis"]
                    loc[d] += 1
                    cls[d] += int(V._norm_cat(les[b]["category"]) == d)
        for d in CLASSES:
            print(f"{d:18s} n={tot[d]:4d} loc={loc[d]:4d} cls={cls[d]:4d}")


if __name__ == "__main__":
    main()
