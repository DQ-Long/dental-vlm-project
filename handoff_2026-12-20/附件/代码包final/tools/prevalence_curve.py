"""错误率敏感性：复核收益随"真实错卡率"如何变化（回应"69% 是不是 100% 错卡抬出来的"）。

做法：在 H2 test 的 (unit, ctrl) 与 (unit, mis_adj) 配对行上，按概率 p 抽取"错卡"行、否则取 ctrl 行，
构造错卡率为 p 的合成测试集；再用已有打分（`feature_table.csv` 的 score_* 列）做 20% 复核，
计算复核后错误率与相对降幅；每个 p 重复 300 次给区间。

用法：
    python tools/prevalence_curve.py --stats results/phase3/stats_h2 --out results/phase3/stats_h2/prevalence.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

ROOT = None


def review_error(score, y, rate):
    k = int(round(len(y) * rate))
    order = np.argsort(-score, kind="stable")
    fixed = np.zeros(len(y), bool)
    fixed[order[:k]] = True
    return float((y & ~fixed).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="results/phase3/stats_h2")
    ap.add_argument("--review", type=float, default=0.2)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", default="results/phase3/stats_h2/prevalence.csv")
    a = ap.parse_args()

    st = __import__("pathlib").Path(a.stats)
    f = pd.read_csv(st / "feature_table.csv", encoding="utf-8-sig")
    f = f[f.status.astype(str) != "geometry/no_same_arch_neighbor"]
    c = f[f.arm == "ctrl"]
    m = f[f.arm == "mis_adj"]
    n = len(c)
    print(f"[prev] ctrl 行 {len(c)}（错误率 {c.y.mean():.3f}），mis_adj 行 {len(m)}（错误率 {m.y.mean():.3f}）；"
          f"按行重采样模拟混合错误率（同单元跨臂配对极少，见文档口径说明）")

    rng = np.random.default_rng(2026)
    rows = []
    for score_col in ["score_G5_blind_lr", "score_G5_leaky_lr", "score_G4_learn_lr"]:
        for p in [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00]:
            reps = []
            for _ in range(a.reps):
                take_wrong = rng.random(n) < p
                iw = rng.integers(0, len(m), n)
                ic = rng.integers(0, n, n)
                y = np.where(take_wrong, m.y.to_numpy(int)[iw], c.y.to_numpy(int)[ic])
                sc = np.where(take_wrong, m[score_col].to_numpy(float)[iw], c[score_col].to_numpy(float)[ic])
                base = y.mean()
                re = review_error(sc, y.astype(bool), a.review)
                rnd = review_error(rng.random(len(y)), y.astype(bool), a.review)
                reps.append((base, re, rnd))
            arr = np.array(reps)
            rows.append({
                "score": score_col, "prevalence": p,
                "base_err": arr[:, 0].mean(),
                "reviewed_err": arr[:, 1].mean(),
                "random_err": arr[:, 2].mean(),
                "rel_reduction": float((arr[:, 0].mean() - arr[:, 1].mean()) / arr[:, 0].mean()),
                "rel_reduction_random": float((arr[:, 0].mean() - arr[:, 2].mean()) / arr[:, 0].mean()),
                "gain_vs_random_pp": float((arr[:, 2].mean() - arr[:, 1].mean()) * 100),
                "ci_low": float(np.percentile(arr[:, 1], 2.5)),
                "ci_high": float(np.percentile(arr[:, 1], 97.5)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    piv = df.pivot(index="prevalence", columns="score", values="rel_reduction").round(3)
    print(piv.to_string())
    print(f"[prev] -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
