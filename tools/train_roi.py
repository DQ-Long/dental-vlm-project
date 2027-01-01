# -*- coding: utf-8 -*-
"""A2: 根尖周 ROI 二分类（ResNet18）。

用法:
  python tools/train_roi.py [--epochs 12] [--batch 32] [--size 384] [--out-epochs 12]
输出:
  models/roi/resnet18_periapical_best.pt
  results/phase3/roi/val_metrics.json
  results/phase3/roi/eval_test.json        (test 只评一次)
  results/phase3/roi/test_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "roi" / "roi_splits.csv"
OUT = ROOT / "results" / "phase3" / "roi"
MODELS = ROOT / "models" / "roi"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class RoiDS(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, size: int):
        self.df = df.reset_index(drop=True)
        self.imgs = [Image.open(ROOT / p).convert("L") for p in self.df["crop_path"]]
        if train:
            geo = [transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                   transforms.RandomHorizontalFlip(0.5),
                   transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.2)], p=0.5)]
        else:
            geo = [transforms.Resize((size, size))]
        self.tf = transforms.Compose(geo + [transforms.Grayscale(3), transforms.ToTensor(),
                                            transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), torch.tensor(self.df.loc[i, "label"], dtype=torch.float32)


def build_model() -> nn.Module:
    try:
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        print("[roi] resnet18 ImageNet pretrained", flush=True)
    except Exception as e:  # 离线回退
        print(f"[roi] pretrained 下载失败，改随机初始化: {e}", flush=True)
        m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        p = torch.sigmoid(model(x).squeeze(1)).cpu().numpy()
        ps.extend(p.tolist())
        ys.extend(y.numpy().tolist())
    return np.asarray(ps), np.asarray(ys)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"auroc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
           "n": int(len(y)), "n_pos": int(y.sum())}
    for t in (0.3, 0.5):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        out[f"thr{t}"] = {"recall": round(tp / max(1, int(y.sum())), 4),
                          "precision": round(tp / max(1, tp + fp), 4), "tp": tp, "fp": fp}
    return out


def best_f1(y: np.ndarray, p: np.ndarray) -> tuple[float, dict]:
    best = (0.0, 0.5, {})
    for t in np.linspace(0.02, 0.9, 89):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (float(f1), float(t), {"tp": tp, "fp": fp, "recall": tp / max(1, int(y.sum())),
                                          "precision": tp / max(1, tp + fp)})
    return best[1], best[2]


def boot_ci(ids: np.ndarray, y: np.ndarray, p: np.ndarray, n: int = 1000, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    uniq = np.unique(ids)
    idx_by = {u: np.where(ids == u)[0] for u in uniq}
    aucs, aps = [], []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[u] for u in pick])
        yy, pp = y[idx], p[idx]
        if yy.min() == yy.max():
            continue
        aucs.append(roc_auc_score(yy, pp))
        aps.append(average_precision_score(yy, pp))
    return {"auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
            "ap_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
            "n_boot": len(aucs), "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[roi] device={device} epochs={args.epochs} batch={args.batch} size={args.size}", flush=True)

    df = pd.read_csv(CSV)
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    ds_tr, ds_va, ds_te = RoiDS(tr, True, args.size), RoiDS(va, False, args.size), RoiDS(te, False, args.size)
    cls_cnt = tr["label"].value_counts().to_dict()
    w = tr["label"].map(lambda y: 1.0 / cls_cnt[y]).to_numpy()
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, sampler=sampler, num_workers=0, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    best = (-1.0, -1, None)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(y)
        sched.step()
        pv, yv = predict(model, dl_va, device)
        auc = float(roc_auc_score(yv, pv))
        print(f"[roi] ep {ep:02d}/{args.epochs} loss={tot / len(tr):.4f} val_auroc={auc:.4f} "
              f"val_ap={average_precision_score(yv, pv):.4f} ({time.time() - t0:.0f}s)", flush=True)
        if auc > best[0]:
            best = (auc, ep, {k: v.clone() for k, v in model.state_dict().items()})
    assert best[2] is not None
    model.load_state_dict(best[2])
    ck = MODELS / "resnet18_periapical_best.pt"
    torch.save({"state_dict": model.state_dict(), "epoch": best[1], "val_auroc": best[0],
                "size": args.size, "seed": args.seed}, ck)
    pv, yv = predict(model, dl_va, device)
    thr, thr_stats = best_f1(yv, pv)
    val_m = metrics(yv, pv)
    val_m.update({"best_epoch": best[1], "f1_threshold": thr, "f1_stats": thr_stats})
    (OUT / "val_metrics.json").write_text(json.dumps(val_m, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[roi] val:", json.dumps(val_m, ensure_ascii=False), flush=True)

    # ---- test：只评一次（配置已冻结：best ckpt + val 选定阈值） ----
    pt, yt = predict(model, dl_te, device)
    ids = te["image_id"].to_numpy()
    test_m = metrics(yt, pt)
    test_m.update({"f1_threshold": thr, "f1_stats": {**thr_stats,
                                                      "recall": round(thr_stats["recall"], 4),
                                                      "precision": round(thr_stats["precision"], 4)},
                   "threshold_source": "val_best_f1", "model": str(ck.relative_to(ROOT)),
                   "config": vars(args)})
    test_m.update(boot_ci(ids, yt, pt, n=1000, seed=2026))
    (OUT / "eval_test.json").write_text(json.dumps(test_m, ensure_ascii=False, indent=2), encoding="utf-8")
    pred = te.copy()
    pred["prob"] = pt
    pred["pred"] = (pt >= thr).astype(int)
    pred.to_csv(OUT / "test_predictions.csv", index=False)
    print("[roi] TEST (once):", json.dumps(test_m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
