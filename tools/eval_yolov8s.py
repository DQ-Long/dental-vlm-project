"""C: 评估 YOLOv8s noflip（val + test 一次性），输出 mAP 与根尖周类别指标。"""
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data/yolo_dentex/data.yaml")
W = ROOT / "models/runs_ablation/yolov8s_noflip_seed2026/weights/best.pt"
OUT = ROOT / "results/phase3/yolov8s_eval.json"


def main():
    torch.manual_seed(2026)
    model = YOLO(str(W))
    out = {"weights": str(W)}
    for split in ("val", "test"):
        r = model.val(data=DATA, split=split, imgsz=960, batch=4, device=0, workers=0,
                      conf=0.001, iou=0.7, seed=2026, verbose=False)
        names = {int(k): str(v) for k, v in r.names.items()}
        per = {}
        for j, ci in enumerate(r.box.ap_class_index):
            i = int(ci)
            cname = names.get(i, str(i))
            per[cname] = {"p": round(float(r.box.p[j]), 4), "r": round(float(r.box.r[j]), 4),
                          "ap50": round(float(r.box.ap50[j]), 4), "ap": round(float(r.box.ap[j]), 4)}
        out[split] = {"precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
                      "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
                      "per_class": per}
        print(split, "mAP50", out[split]["mAP50"], "mAP50-95", out[split]["mAP50_95"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
