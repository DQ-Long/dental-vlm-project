from ultralytics import YOLO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    w = ROOT / "weights" / "yolov8s.pt"
    m = YOLO(str(w) if w.exists() else "yolov8s.pt")
    m.train(data=str(ROOT / "data/yolo_dentex/data.yaml"), epochs=60, batch=4, imgsz=960, device=0, workers=2,
            project=str(ROOT / "models/runs_ablation"), name="yolov8s_noflip_seed2026", exist_ok=True,
            seed=2026, deterministic=True, fliplr=0.0, flipud=0.0, close_mosaic=10,
            patience=15, pretrained=True, optimizer="auto", plots=False)


if __name__ == "__main__":
    main()
