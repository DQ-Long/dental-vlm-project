"""同协议评估 base 与 no-flip 权重的 YOLO 验证指标（val/test）。"""
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = str(ROOT / "data/yolo_dentex/data.yaml")
MODELS = {
    "base": ROOT / "models/runs/dentex_yolov8n/weights/best.pt",
    "noflip": ROOT / "runs/detect/models/runs_ablation/noflip_seed2026/weights/best.pt",
}
OUT = ROOT / "results/verification_fdi_localization/ablation_val.json"


def main():
    out = {}
    torch.manual_seed(2026)
    for name, wpath in MODELS.items():
        model = YOLO(str(wpath))
        out[name] = {}
        for split in ("val", "test"):
            r = model.val(data=DATA, split=split, imgsz=960, batch=4, device=0, workers=0,
                          conf=0.001, iou=0.7, seed=2026, verbose=False)
            names = {int(k): str(v) for k, v in r.names.items()}
            per = {}
            for j, ci in enumerate(r.box.ap_class_index):
                i = int(ci)
                cname = names.get(i, str(i))
                per[cname] = {
                    "p": round(float(r.box.p[j]), 4),
                    "r": round(float(r.box.r[j]), 4),
                    "ap50": round(float(r.box.ap50[j]), 4),
                    "ap": round(float(r.box.ap[j]), 4),
                }
            out[name][split] = {
                "weights": str(wpath),
                "precision": round(float(r.box.mp), 4),
                "recall": round(float(r.box.mr), 4),
                "mAP50": round(float(r.box.map50), 4),
                "mAP50_95": round(float(r.box.map), 4),
                "per_class": per,
            }
            print(name, split, out[name][split]["mAP50"], out[name][split]["mAP50_95"], flush=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
