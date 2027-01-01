# -*- coding: utf-8 -*-
"""Smoke test: live UI perturbation + Qwen2.5-VL path."""
import importlib.util, sys, time, json
from pathlib import Path
import numpy as np, torch, yaml
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "code" / "cv", ROOT / "code" / "vlm", ROOT / "code" / "pipeline", ROOT / "tools"):
    sys.path.insert(0, str(p))
_spec = importlib.util.spec_from_file_location("phase_pipeline", ROOT / "code" / "pipeline" / "pipeline.py")
PL = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(PL)
from utils.detector import YoloDetector
from utils.fdi_localization import localize
from utils.types import ImageRecord
from vlm_gate import QwenBackend, parse_output
import lesion_card as LC

pcfg = yaml.safe_load((ROOT / "config/perturb.yaml").read_text(encoding="utf-8"))["pairing"]
sid = "train_105"; p = ROOT / "data/dentex/images" / f"{sid}.png"
with Image.open(p) as im:
    W, H = im.size
rec = ImageRecord(image_id=sid, path=str(p), width=W, height=H)
det = YoloDetector(str(ROOT / "models/runs_ablation/yolov8s_noflip_seed2026/weights/best.pt"),
                   device="cuda:0" if torch.cuda.is_available() else "cpu", imgsz=1024, conf=0.05,
                   half=torch.cuda.is_available(), dedupe_teeth=False, root=str(ROOT))
teeth, lesions, _ = det.detect(rec)
teeth = [t for t in teeth if t.confidence >= 0.05]
lesions = [l for l in lesions if l.confidence >= 0.10]
# ROI reclassification (same as UI default)
import torchvision.models as models
from make_roi_dataset import square_crop
ck = torch.load(ROOT / "models/roi/resnet18_periapical_best.pt", map_location="cpu", weights_only=False)
rm = models.resnet18(weights=None); rm.fc = torch.nn.Linear(rm.fc.in_features, 1)
rm.load_state_dict(ck["state_dict"]); rm = rm.to("cuda").eval()
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
with Image.open(p) as im:
    gray = np.asarray(im.convert("L"))
xs = []
for l in lesions:
    c = square_crop(gray, (l.bbox[0], l.bbox[1], l.bbox[2] - l.bbox[0], l.bbox[3] - l.bbox[1]))
    ci = Image.fromarray(c, mode="L").convert("RGB").resize((384, 384), Image.BILINEAR)
    arr = (np.asarray(ci, np.float32) / 255.0 - mean) / std
    xs.append(torch.from_numpy(arr).permute(2, 0, 1))
with torch.no_grad():
    x = torch.stack(xs).to("cuda")
    probs = ((torch.sigmoid(rm(x).squeeze(1)) + torch.sigmoid(rm(torch.flip(x, dims=[3])).squeeze(1))) / 2).cpu().numpy()
for l, q in zip(lesions, probs):
    if q >= 0.1:
        l.category = "periapical_lesion"
teeth, diags = localize(lesions, teeth, W, "guarded", pcfg)
rec.teeth, rec.lesions = teeth, lesions
per = [l for l in lesions if l.category in ("periapical_lesion", "periapical_radiolucency") and l.tooth_id]
print("periapical assigned:", [(l.lesion_id, l.category, l.tooth_id, round(l.confidence, 2)) for l in per])
les = per[0]
card = LC.build_card(rec, les)
cfg = {"perturb": {"type": "translate", "direction": "horizontal", "offset_pct": 10.0, "scale_ratio": 1.0}}
row, new_card, new_text, new_bbox = PL.apply_perturb(rec, les, card, cfg, W, H)
print("row:", json.dumps(row, ensure_ascii=False))
print("new_text:", new_text)
out_img = ROOT / "demo_live" / "cache" / "smoke_pert.png"
out_img.parent.mkdir(parents=True, exist_ok=True)
with Image.open(p) as im:
    im = im.convert("RGB"); dr = ImageDraw.Draw(im)
    for t in rec.teeth:
        dr.rectangle([round(v) for v in t.bbox], outline=(60, 150, 230), width=3)
    dr.rectangle([round(v) for v in les.bbox], outline=(230, 170, 20), width=4)
    dr.rectangle([round(v) for v in new_bbox], outline=(220, 40, 40), width=6)
    im.save(out_img, optimize=True)
prompt = PL.build_prompt(ROOT / "results/phase1/abc_gate/prompts/B2.txt", new_text, "")
print("prompt head:", prompt[:200].replace("\n", " | "))
t0 = time.time()
backend = QwenBackend(str(ROOT / "models/qwen2.5-vl-3b-instruct"), 702464, 200704, use_4bit=True)
print(f"vlm loaded in {time.time()-t0:.1f}s, vram={torch.cuda.memory_allocated()/2**30:.2f}GB")
run = backend.run(str(out_img), prompt, max_new_tokens=96)
print("run:", {k: v for k, v in run.items() if k != "raw"})
print("raw:", run["raw"])
parsed, err = parse_output(run["raw"])
print("parsed:", parsed, "err:", err)
