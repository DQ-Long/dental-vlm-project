from ultralytics import YOLO


def main():
    m = YOLO("weights/yolov8n.pt")
    m.train(data="data/yolo_dentex/data.yaml", epochs=40, batch=4, imgsz=960, device=0, workers=2,
            project="models/runs_ablation", name="noflip_seed2026", exist_ok=True,
            seed=2026, deterministic=True, fliplr=0.0, flipud=0.0, close_mosaic=10,
            patience=12, pretrained=True, optimizer="auto")


if __name__ == "__main__":
    main()
