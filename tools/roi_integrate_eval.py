# -*- coding: utf-8 -*-
"""A3: 把根尖周 ROI 分类器接入检测候选，评估 540 疾病框口径的 joint/分病种指标。

用法:
  python tools/roi_integrate_eval.py --split val      # 在 val 选检测阈值（调参）
  python tools/roi_integrate_eval.py --split test     # 配置冻结后 test 只评一次
输出:
  results/phase3/roi/integration_{split}.json / integration_{split}.csv / integration_{split}_by_diag.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code" / "cv"))
import verify_fdi_localization as V  # noqa: E402
from make_roi_dataset import square_crop  # noqa: E402
from utils.fdi_localization import localize  # noqa: E402
from utils.pairing import assign_all  # noqa: E402
from utils.types import Lesion, Tooth  # noqa: E402

OUT = ROOT / "results" / "phase3" / "roi"
ROI_MODEL = ROOT / "models" / "roi" / "resnet18_periapical_best.pt"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
RAW_DIR_NOFLIP = ROOT / "results" / "verification_fdi_localization_noflip"


class RoiScores:
    def __init__(self, ckpt: str = str(ROI_MODEL), device: str | None = None):
        import torchvision.models as models
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        size = int(st.get("size", 384))
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, 1)
        m.load_state_dict(st["state_dict"])
        self.model = m.to(self.dev).eval()
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.Grayscale(3),
                                      transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    @torch.no_grad()
    def score(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros(0)
        xs = torch.stack([self.tf(Image.fromarray(c, mode="L")) for c in crops]).to(self.dev)
        ps = []
        for i in range(0, len(xs), 64):
            ps.append(torch.sigmoid(self.model(xs[i:i + 64]).squeeze(1)).cpu().numpy())
        return np.concatenate(ps)


def load_raw(split: str) -> dict:
    p = RAW_DIR_NOFLIP / f"raw_{split}.jsonl"
    raw = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            raw[j["image_id"]] = j
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--tooth-thrs", default="0.25,0.05")
    ap.add_argument("--lesion-thrs", default="0.25,0.15,0.10,0.05")
    args = ap.parse_args()

    ann, split_ids, gt = V.load_split_gt(args.split)
    raw = load_raw(args.split)
    pcfg = yaml.safe_load((ROOT / "config/perturb.yaml").read_text(encoding="utf-8")).get("pairing", {})
    n_den = int(sum(len(g) for g in gt.values()))
    roi_ck = torch.load(ROI_MODEL, map_location="cpu", weights_only=False)
    roi_thr = json.loads((OUT / "val_metrics.json").read_text(encoding="utf-8"))["f1_threshold"]
    print(f"[a3] split={args.split} n_den={n_den} images={len(raw)} roi_thr={roi_thr}", flush=True)

    # 1) 对所有病灶候选 ROI 打分（缓存）
    scorer = RoiScores()
    probs: dict[tuple, float] = {}
    imgs_cache: dict[str, np.ndarray] = {}
    for iid, j in raw.items():
        cand = [l for l in j["lesions"] if float(l["confidence"]) >= 0.02]
        if not cand:
            continue
        img = imgs_cache.get(iid)
        if img is None:
            img = np.asarray(Image.open(ROOT / "data/dentex/images" / f"{iid}.png").convert("L"))
            imgs_cache[iid] = img
        crops = []
        for l in cand:
            x1, y1, x2, y2 = l["bbox"]
            crops.append(square_crop(img, (x1, y1, x2 - x1, y2 - y1)))
        ps = scorer.score(crops)
        for l, p in zip(cand, ps):
            x1, y1, x2, y2 = l["bbox"]
            probs[(iid, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))] = float(p)

    def build_eval(tooth_thr: float, lesion_thr: float, use_roi: bool) -> pd.DataFrame:
        rows = []
        for iid, j in raw.items():
            g = gt.get(iid)
            if g is None or len(g) == 0:
                continue
            teeth = [Tooth(t["tooth_id"], tuple(t["bbox"]), float(t["confidence"]))
                     for t in j["teeth"] if float(t["confidence"]) >= tooth_thr]
            lesions = []
            for i, l in enumerate(j["lesions"]):
                if float(l["confidence"]) < lesion_thr:
                    continue
                cat = l["category"]
                if use_roi:
                    x1, y1, x2, y2 = l["bbox"]
                    p = probs[(iid, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))]
                    if p >= roi_thr:
                        cat = "periapical_lesion"
                lesions.append(Lesion(f"L{i+1}", cat, tuple(l["bbox"]), float(l["confidence"])))
            localize(lesions, teeth, j["width"], "guarded", pcfg)
            matched = V.match_image(g, lesions)
            per = []
            for a, b in matched.items():
                l = lesions[b]
                cc = V._norm_cat(l.category) == g.loc[a, "diagnosis"]
                fc = l.tooth_id == str(int(g.loc[a, "fdi"]))
                per.append((g.loc[a, "diagnosis"], bool(cc), bool(fc), bool(cc and fc)))
            rows.append({
                "image_id": iid, "n_gt": len(g), "n_pred": len(lesions), "loc": len(matched),
                "cls": int(sum(x[1] for x in per)), "joint": int(sum(x[3] for x in per)),
                "per_gt": int((g["diagnosis"] == "periapical_lesion").sum()),
                "per_loc": sum(1 for x in per if x[0] == "periapical_lesion"),
                "per_cls": sum(1 for x in per if x[0] == "periapical_lesion" and x[1]),
                "per_joint": sum(1 for x in per if x[0] == "periapical_lesion" and x[3]),
            })
        return pd.DataFrame(rows)

    tooth_thrs = [float(x) for x in args.tooth_thrs.split(",")]
    lesion_thrs = [float(x) for x in args.lesion_thrs.split(",")]
    summary = []
    details = {}
    for tthr in tooth_thrs:
        for lthr in lesion_thrs:
            for use_roi in (False, True):
                key = f"{'roi' if use_roi else 'noflip'}_t{tthr}_l{lthr}"
                df = build_eval(tthr, lthr, use_roi)
                details[key] = df
                s = df[["loc", "cls", "joint", "per_gt", "per_loc", "per_cls", "per_joint"]].sum().to_dict()
                summary.append(dict(strategy=key, tooth_thr=tthr, lesion_thr=lthr, roi=use_roi,
                                    n_gt=n_den, loc=int(s["loc"]), cls=int(s["cls"]), joint=int(s["joint"]),
                                    joint_rate=round(100 * s["joint"] / n_den, 2),
                                    per_gt=int(s["per_gt"]), per_loc=int(s["per_loc"]),
                                    per_cls=int(s["per_cls"]), per_joint=int(s["per_joint"])))
                print(summary[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUT / f"integration_{args.split}.csv", index=False, encoding="utf-8-sig")

    # 2) 分病种（选 0.25 与 0.05 两组）
    by_diag = []
    for key in [k for k in details if k.endswith("_l0.25") or k.endswith("_l0.05")]:
        df = details[key]
        by_diag.append({"strategy": key, **{f"joint": int(df.joint.sum()), "per_joint": int(df.per_joint.sum()),
                                           "per_cls": int(df.per_cls.sum()), "per_loc": int(df.per_loc.sum()),
                                           "per_gt": int(df.per_gt.sum())}})
    # 3) bootstrap：roi - noflip 配对差（按图，1000 次，seed 2026）
    rng = np.random.default_rng(2026)
    boot = {}
    for tthr in tooth_thrs:
        for lthr in lesion_thrs:
            k1, k0 = f"roi_t{tthr}_l{lthr}", f"noflip_t{tthr}_l{lthr}"
            a, b = details[k1].set_index("image_id"), details[k0].set_index("image_id")
            ids = sorted(set(a.index) | set(b.index))
            a = a.reindex(ids).fillna(0)
            b = b.reindex(ids).fillna(0)
            base = a["n_gt"].sum() or 1
            idx = rng.integers(0, len(ids), size=(1000, len(ids)))
            dj = (a["joint"].to_numpy()[idx].sum(1) - b["joint"].to_numpy()[idx].sum(1)) / base * 100
            dp = (a["per_joint"].to_numpy()[idx].sum(1) - b["per_joint"].to_numpy()[idx].sum(1))
            boot[f"{k1}_vs_noflip"] = {
                "joint_delta_pp": round(float(np.mean(dj)), 2),
                "joint_delta_ci95": [round(float(np.percentile(dj, 2.5)), 2), round(float(np.percentile(dj, 97.5)), 2)],
                "per_joint_delta": round(float(np.mean(dp)), 2),
                "per_joint_delta_ci95": [int(np.percentile(dp, 2.5)), int(np.percentile(dp, 97.5))],
                "n_boot": 1000, "seed": 2026,
            }
    report = {"split": args.split, "n_den": n_den, "roi_threshold": roi_thr,
              "model": str(ROI_MODEL.relative_to(ROOT)), "summary": summary, "bootstrap": boot}
    (OUT / f"integration_{args.split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", OUT / f"integration_{args.split}.json", flush=True)


if __name__ == "__main__":
    main()
