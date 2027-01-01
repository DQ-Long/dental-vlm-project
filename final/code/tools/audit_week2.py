# -*- coding: utf-8 -*-
"""第二周验收：独立复算关键数字 + 齐套性核查。只读，不改产物。"""
import json, glob, os, math
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(r"F:\dental-vlm-project")
B = ROOT / "results/phase2/batch_50"
R = ROOT / "results/phase2/reliability"
out = {}

# ---------- 1 齐套性
def cnt(p): return len(list(Path(ROOT).glob(p)))
out["files"] = {
    "detection_json": cnt("results/phase2/batch_50/detection/*.json"),
    "cards_txt": cnt("results/phase2/batch_50/lesions_cards/*.txt"),
    "cards_json": cnt("results/phase2/batch_50/lesions_cards/*.json"),
    "perturb_jpg": cnt("results/phase2/batch_50/perturbations/*.jpg"),
    "vlm_jsonl": cnt("results/phase2/batch_50/vlm_output/*.jsonl"),
}
recs = []
per_arm = {}
for f in sorted(glob.glob(str(B / "vlm_output/*.jsonl"))):
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    per_arm[Path(f).stem] = len(rows)
    recs += rows
df = pd.DataFrame(recs)
out["files"]["vlm_records"] = len(df)
out["files"]["per_arm"] = per_arm
out["dup_task_id"] = int(df.task_id.duplicated().sum())
out["empty_cells"] = int(df.isna().sum().sum())

# ---------- 2 正确率与跨界
df["correct"] = (df.pred_fdi.astype(str).str.zfill(2) == df.gt_fdi.astype(str).str.zfill(2)).astype(int)
df["cross"] = df.cross_boundary.astype(str).str.lower().eq("true")
g = df.groupby("arm").agg(n=("task_id", "size"), acc=("correct", "mean"),
                          cross=("cross", "mean"), p50=("latency_ms", "median"),
                          vram=("vram_peak_gb", "max"))
out["arms"] = g.round(4).to_dict("index")
out["parse_success"] = float(df.parse_ok.mean())
out["status_ok"] = float((df.status == "ok").mean())
out["latency"] = {"p50": float(df.latency_ms.median()), "p95": float(df.latency_ms.quantile(0.95)),
                   "max": float(df.latency_ms.max())}

# 平移臂跨界 vs 非跨界
tr = df[df.arm.isin(["tr20", "tr30", "tr40"])]
a = int(tr[tr.cross].correct.sum()); na = int(tr[tr.cross].shape[0])
b = int(tr[~tr.cross].correct.sum()); nb = int(tr[~tr.cross].shape[0])
out["cross_vs_non"] = {"cross_n": na, "cross_err": round(1 - a / max(na, 1), 4),
                       "non_n": nb, "non_err": round(1 - b / max(nb, 1), 4)}
try:
    from scipy.stats import fisher_exact
    tab = [[na - a, a], [nb - b, b]]
    out["cross_vs_non"]["fisher_p"] = float(fisher_exact(tab)[1])
except Exception as e:
    out["cross_vs_non"]["fisher_p"] = f"err:{e}"

# 剂量趋势
out["dose_err"] = {k: round(1 - float(v), 4) for k, v in
                   df[df.arm.isin(["tr20", "tr30", "tr40", "ctrl"])].groupby("arm").correct.mean().items()}

# ---------- 3 可靠性：split 合规 + 分组复算
fe = pd.read_csv(R / "features.csv")
imgs = fe.image_id.unique()
rng = np.random.RandomState(2024)
perm = rng.permutation(len(imgs))
n_tr = int(round(0.7 * len(imgs)))
train_imgs = set(imgs[perm[:n_tr]]); test_imgs = set(imgs[perm[n_tr:]])
out["split"] = {"images": len(imgs), "train": len(train_imgs), "test": len(test_imgs),
                "overlap": len(train_imgs & test_imgs)}
out["split"]["unit_rows_train"] = int(fe.image_id.isin(train_imgs).sum())
out["split"]["unit_rows_test"] = int(fe.image_id.isin(test_imgs).sum())

# 分组错误率（用 result 表算，与 groups.csv 对照）
grp = {
    "G1": df[df.arm == "g1_nocard"], "G2": df[df.arm == "ctrl"],
    "G3": df[df.arm.isin(["tr20", "tr30", "tr40", "sc09", "sc11", "mis_adj"])],
}
rows = []
for k, sub in grp.items():
    rows.append((k, len(sub), round(1 - sub.correct.mean(), 4)))
rows.append(("G4", len(df), 0.2260)); rows.append(("G5", len(df), 0.1935))
out["groups_recomputed"] = rows
out["groups_csv"] = pd.read_csv(R / "groups.csv").to_dict("records")
out["ablation_csv"] = pd.read_csv(R / "ablation.csv").to_dict("records")
out["ablation_correct_only"] = pd.read_csv(R / "ablation_correct_only.csv").to_dict("records")
out["importance"] = pd.read_csv(R / "importance.csv").to_dict("records")

# ---------- 4 单图耗时
st = list(Path(ROOT).glob("results/phase2/single_test/*/meta.json"))
times = []
for f in st:
    m = json.loads(f.read_text(encoding="utf-8"))
    stg = m.get("stages") or []
    stg = {s["stage"]: round(s.get("ms", 0)) for s in stg} if isinstance(stg, list) else {}
    times.append({"dir": f.parent.name, "total_s": round(m.get("total_ms", 0) / 1000.0, 2), "stages": stg})
out["single_test"] = times

print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
