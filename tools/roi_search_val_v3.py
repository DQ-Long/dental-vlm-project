# -*- coding: utf-8 -*-
"""A3b: 在 val 上搜索阈值组合（tooth_thr, lesion_thr, roi_thr），test 只在配置冻结后评一次。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from PIL import Image
from torchvision import transforms
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "code" / "cv"))
import verify_fdi_localization as V
from make_roi_dataset import square_crop
from utils.fdi_localization import localize
from utils.types import Lesion, Tooth
OUT = ROOT / "results" / "phase3" / "roi"
ROI_MODEL = ROOT / "models" / "roi" / "resnet18_periapical_best.pt"
RAW_DIR = ROOT / "results" / "verification_fdi_localization_noflip"

class RoiScores:
    def __init__(self, ckpt=str(ROI_MODEL), device=None):
        import torchvision.models as models
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        size = int(st.get("size", 384))
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, 1)
        m.load_state_dict(st["state_dict"])
        self.model = m.to(self.dev).eval(); self.model.eval()
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.Grayscale(3),
                                      transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    @torch.no_grad()
    def score(self, crops):
        if not crops: return np.zeros(0)
        xs = torch.stack([self.tf(Image.fromarray(c, mode="L")) for c in crops]).to(self.dev)
        ps = []
        for i in range(0, len(xs), 64):
            x = xs[i:i+64]
            p = torch.sigmoid(self.model(x).squeeze(1))
            p = (p + torch.sigmoid(self.model(torch.flip(x, dims=[3])).squeeze(1))) / 2
            ps.append(p.cpu().numpy())
        return np.concatenate(ps)

def load_raw(split):
    raw = {}
    for line in (RAW_DIR / f"raw_{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line); raw[j["image_id"]] = j
    return raw

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--tooth-thrs", default="0.05,0.10,0.15,0.20,0.25")
    ap.add_argument("--lesion-thrs", default="0.25,0.15,0.10,0.075,0.05,0.03,0.02,0.01")
    ap.add_argument("--roi-thrs", default="0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ann, split_ids, gt = V.load_split_gt(args.split); raw = load_raw(args.split)
    pcfg = yaml.safe_load((ROOT / "config/perturb.yaml").read_text(encoding="utf-8")).get("pairing", {})
    n_den = int(sum(len(g) for g in gt.values()))
    scorer = RoiScores(); probs = {}; cache = {}
    for iid, j in raw.items():
        cand = [l for l in j["lesions"] if float(l["confidence"]) >= 0.02]
        if not cand: continue
        img = cache.get(iid)
        if img is None:
            img = np.asarray(Image.open(ROOT / "data/dentex/images" / f"{iid}.png").convert("L")); cache[iid] = img
        crops = []
        for l in cand:
            x1,y1,x2,y2 = l["bbox"]; crops.append(square_crop(img,(x1,y1,x2-x1,y2-y1)))
        ps = scorer.score(crops)
        for l,p in zip(cand,ps):
            x1,y1,x2,y2 = l["bbox"]
            probs[(iid, round(x1,1), round(y1,1), round(x2,1), round(y2,1))] = float(p)
    def build(tthr, lthr, rthr):
        rows = []
        for iid,j in raw.items():
            g = gt.get(iid)
            if g is None or len(g)==0: continue
            teeth=[Tooth(t["tooth_id"],tuple(t["bbox"]),float(t["confidence"])) for t in j["teeth"] if float(t["confidence"])>=tthr]
            lesions=[]
            for i,l in enumerate(j["lesions"]):
                if float(l["confidence"]) < lthr: continue
                cat=l["category"]; x1,y1,x2,y2=l["bbox"]
                if rthr is not None:
                    p=probs[(iid,round(x1,1),round(y1,1),round(x2,1),round(y2,1))]
                    if p>=rthr: cat="periapical_lesion"
                lesions.append(Lesion(f"L{i+1}",cat,tuple(l["bbox"]),float(l["confidence"])))
            localize(lesions, teeth, j["width"], "guarded", pcfg)
            matched=V.match_image(g,lesions); per=[]
            for a,b in matched.items():
                l=lesions[b]; cc=V._norm_cat(l.category)==g.loc[a,"diagnosis"]; fc=l.tooth_id==str(int(g.loc[a,"fdi"]))
                per.append((g.loc[a,"diagnosis"],bool(cc),bool(fc),bool(cc and fc)))
            rows.append({"image_id":iid,"n_gt":len(g),"loc":len(matched),"cls":int(sum(x[1] for x in per)),"joint":int(sum(x[3] for x in per)),
                         "per_gt":int((g["diagnosis"]=="periapical_lesion").sum()),
                         "per_loc":sum(1 for x in per if x[0]=="periapical_lesion"),
                         "per_cls":sum(1 for x in per if x[0]=="periapical_lesion" and x[1]),
                         "per_joint":sum(1 for x in per if x[0]=="periapical_lesion" and x[3])})
        return pd.DataFrame(rows)
    res=[]
    for tthr in [float(x) for x in args.tooth_thrs.split(",")]:
        for lthr in [float(x) for x in args.lesion_thrs.split(",")]:
            for rthr in [float(x) for x in args.roi_thrs.split(",")]:
                df=build(tthr,lthr,rthr); s=df[["loc","cls","joint","per_gt","per_loc","per_cls","per_joint"]].sum().to_dict()
                res.append({"tooth_thr":tthr,"lesion_thr":lthr,"roi_thr":rthr,"n_gt":n_den,
                            **{k:int(v) for k,v in s.items()},"joint_rate":round(100*s["joint"]/n_den,2)})
            # no ROI baseline once per lthr (roi_thr=0 keeps predicted class untouched under rthr None)
    base=build(0.05, 0.02, None)
    res_df=pd.DataFrame(res); res_df.to_csv(out/"val_grid_v3.csv",index=False,encoding="utf-8-sig")
    print(res_df.sort_values(["per_cls","joint"],ascending=False).head(20).to_string(index=False))
    print("saved", out/"val_grid_v3.csv")
if __name__=="__main__": main()
