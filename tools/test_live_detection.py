# -*- coding: utf-8 -*-
"""Smoke test: live UI detection path on 5 sample images."""
import sys, time
from pathlib import Path
import numpy as np, torch, yaml
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "code" / "cv", ROOT / "tools"):
    sys.path.insert(0, str(p))
from utils.detector import YoloDetector
from utils.fdi_localization import localize
from utils.types import ImageRecord
from make_roi_dataset import square_crop
import torchvision.models as models
from PIL import ImageOps

pcfg = yaml.safe_load((ROOT / "config/perturb.yaml").read_text(encoding="utf-8"))["pairing"]
det = YoloDetector(str(ROOT / "models/runs_ablation/yolov8s_noflip_seed2026/weights/best.pt"),
                   device="cuda:0" if torch.cuda.is_available() else "cpu", imgsz=1024, conf=0.05,
                   half=torch.cuda.is_available(), dedupe_teeth=False, root=str(ROOT))
ck = torch.load(ROOT / "models/roi/resnet18_periapical_best.pt", map_location="cpu", weights_only=False)
m = models.resnet18(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 1)
m.load_state_dict(ck["state_dict"]); m = m.to("cuda" if torch.cuda.is_available() else "cpu").eval()
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)

def roi_score(crops):
    def bx(flip):
        xs = []
        for c in crops:
            im = Image.fromarray(c, mode="L").convert("RGB").resize((384, 384), Image.BILINEAR)
            if flip:
                im = ImageOps.mirror(im)
            a = (np.asarray(im, np.float32) / 255.0 - mean) / std
            xs.append(torch.from_numpy(a).permute(2, 0, 1))
        return torch.stack(xs).to(m.device if hasattr(m, "device") else "cuda")
    with torch.no_grad():
        x = bx(False); y = bx(True)
        p = (torch.sigmoid(m(x).squeeze(1)) + torch.sigmoid(m(y).squeeze(1))) / 2
    return p.cpu().numpy()

for sid in ["train_105", "train_137", "train_147", "train_148", "train_162"]:
    p = ROOT / "data/dentex/images" / f"{sid}.png"
    with Image.open(p) as im:
        W, H = im.size; gray = np.asarray(im.convert("L"))
    rec = ImageRecord(image_id=sid, path=str(p), width=W, height=H)
    t0 = time.perf_counter()
    teeth, lesions, _ = det.detect(rec)
    teeth = [t for t in teeth if t.confidence >= 0.05]
    lesions = [l for l in lesions if l.confidence >= 0.10]
    if lesions:
        crops = [square_crop(gray, (l.bbox[0], l.bbox[1], l.bbox[2] - l.bbox[0], l.bbox[3] - l.bbox[1])) for l in lesions]
        probs = roi_score(crops)
        for l, q in zip(lesions, probs):
            if q >= 0.1:
                l.category = "periapical_lesion"
        print(sid, f"det={time.perf_counter()-t0:.2f}s", "teeth", len(teeth), "lesions", len(lesions),
              "cats", [(l.category, round(float(l.confidence), 2), round(float(q), 2)) for l, q in zip(lesions, probs)])
    else:
        print(sid, "teeth", len(teeth), "lesions 0", f"det={time.perf_counter()-t0:.2f}s")
    teeth_s, diags = localize(lesions, teeth, W, "guarded", pcfg)
    print("  assigned:", [(l.lesion_id, l.category, l.tooth_id, round(l.confidence, 2)) for l in lesions if l.tooth_id])
