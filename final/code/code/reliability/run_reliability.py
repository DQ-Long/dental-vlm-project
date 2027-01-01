"""阶段 2.3 主程序：特征 → 模型 → G1–G5 → A0–A3 → 报告。

用法：
  python code/reliability/run_reliability.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "reliability"))
sys.path.insert(0, str(ROOT / "code" / "common"))

import features as F  # noqa: E402
import metrics as MTR  # noqa: E402  指标唯一定义源（docs/指标定义.md）
import model as M  # noqa: E402

PERT = ("tr20", "tr30", "tr40", "sc09", "sc11", "mis_adj")


def random_review_error(df: pd.DataFrame, rate: float = 0.2, seeds: int = 5) -> float:
    """随机复核 20% 后的错误率（实现见 code/common/metrics.py::post_review_error_random）。"""
    return MTR.post_review_error_random(df["vlm_error"].tolist(), rate, seeds)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="results/phase2/batch_50")
    ap.add_argument("--det", default="results/phase1/cv_output_dentex_wide/detection")
    ap.add_argument("--out", default="results/phase2/reliability")
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    df = F.build(ROOT / args.batch, ROOT / args.det)
    df.to_csv(out / "features.csv", index=False, encoding="utf-8-sig")
    n_units = int(df[["image_id", "unit_id"]].drop_duplicates().shape[0])
    print(f"[rel] {len(df)} 行 / {df['image_id'].nunique()} 图 / {n_units} 单元")

    # ---- 分臂
    by = df.groupby("arm").agg(
        n=("task_id", "size"),
        parse=("parse_ok", "mean"),
        vlm_err=("vlm_error", "mean"),
        cv_err=("cv_error", "mean"),
        p50=("latency_ms", "median"),
        vram=("vram_peak_gb", "max"),
    ).reset_index()
    by.to_csv(out / "by_arm.csv", index=False, encoding="utf-8-sig")
    print(by.to_string(index=False))

    # ---- H1 初步：平移臂内 跨界 vs 非跨界（仅当存在错误时才有信息）
    tr = df[df["arm"].str.startswith("tr")].copy()
    tr["cross"] = tr["cross_boundary"].astype(bool)
    h1 = {}
    if len(tr) and tr["vlm_error"].nunique() > 1:
        from scipy.stats import fisher_exact

        a = tr[tr["cross"]]["vlm_error"]
        b = tr[~tr["cross"]]["vlm_error"]
        table = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
        odds, p = fisher_exact(table)
        h1 = {"n_cross": len(a), "err_cross": round(float(a.mean()), 4), "n_non": len(b),
              "err_non": round(float(b.mean()), 4), "odds_ratio": round(float(odds), 3), "p": round(float(p), 4)}
    else:
        h1 = {"note": "平移臂内 vlm_error 无变异（正确卡 + oracle CV），H1 无法在本批估计",
              "n_translate": int(len(df[df["arm"].str.startswith("tr")]))}

    # ---- 模型（A0–A3），按图 7:3
    train, valid = M.split_by_image(df, args.seed)
    train = train.assign(y=train["vlm_error"])
    valid = valid.assign(y=valid["vlm_error"])
    abl = []
    for name, feats in M.SETS.items():
        for mname in ("lr", "rf"):
            clf, p = M.fit_predict(train, valid, feats, mname, args.seed)
            met = M.metrics(valid["y"], p)
            abl.append({"set": name, "model": mname, **met})
    abl_df = pd.DataFrame(abl)
    abl_df.to_csv(out / "ablation.csv", index=False, encoding="utf-8-sig")
    print(abl_df.to_string(index=False))

    # ---- 附加：只在"证据应为正确"的行上训练（ctrl/tr*/sc*），看几何能否预测残余错误
    sub = df[df["arm"].isin(["ctrl", "tr20", "tr30", "tr40", "sc09", "sc11"])].copy()
    t2, v2 = M.split_by_image(sub, args.seed)
    t2, v2 = t2.assign(y=t2["vlm_error"]), v2.assign(y=v2["vlm_error"])
    abl2 = []
    for name, feats in M.SETS.items():
        for mname in ("lr", "rf"):
            clf2, p2 = M.fit_predict(t2, v2, feats, mname, args.seed)
            abl2.append({"set": name, "model": mname, **M.metrics(v2["y"], p2)})
    pd.DataFrame(abl2).to_csv(out / "ablation_correct_only.csv", index=False, encoding="utf-8-sig")
    print("[rel] 仅正确卡行：", pd.DataFrame(abl2)[["set", "model", "auroc"]].to_dict("records"))

    # ---- 置换重要性（A3 + RF）
    clf, _ = M.fit_predict(train, valid, M.SETS["A3"], "rf", args.seed)
    if clf is not None:
        imp = M.permutation_importance(clf, valid, M.SETS["A3"], args.seed)
        imp.to_csv(out / "importance.csv", index=False, encoding="utf-8-sig")

    # ---- G1–G5（20% 复核）
    g1 = df[df["arm"] == "g1_nocard"]
    g2 = df[df["arm"] == "ctrl"]
    g3 = df[df["arm"].isin(PERT)]
    oof = pd.Series(np.nan, index=g3.index)
    from sklearn.model_selection import GroupKFold

    n_splits = max(2, min(5, int(g3["image_id"].nunique())))
    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in gkf.split(g3, groups=g3["image_id"]):
        trn, van = g3.iloc[tr_idx].assign(y=g3.iloc[tr_idx]["vlm_error"]), g3.iloc[va_idx].assign(y=g3.iloc[va_idx]["vlm_error"])
        _, p = M.fit_predict(trn, van, M.SETS["A3"], "rf", args.seed)
        oof.iloc[va_idx] = p
    groups = []
    degenerate_groups: list[str] = []
    for name, sub, score, kind in (
        ("G1", g1, None, "random"),
        ("G2", g2, None, "random"),
        ("G3", g3, None, "random"),
        ("G4", g3, -g3["cls_conf"].to_numpy(float), "conf"),
        ("G5", g3, oof.to_numpy(float), "module"),
    ):
        if len(sub) == 0:
            continue
        row = {"group": name, "n": len(sub), "error_all": round(float(sub["vlm_error"].mean()), 4)}
        if kind == "random":
            row["error_80pct"] = round(random_review_error(sub), 4)
            row["aurc"] = np.nan
            row["degenerate"] = False
        elif M.is_degenerate(score):
            # 分数为常数（oracle 下 cls_conf 恒 1.0）→ 排序无意义，退回随机复核，避免"按文件顺序"的伪信号
            row["error_80pct"] = round(random_review_error(sub), 4)
            row["aurc"] = np.nan
            row["degenerate"] = True
            degenerate_groups.append(name)
        else:
            rc = M.risk_coverage(sub["vlm_error"], score)
            row["error_80pct"] = float(rc.loc[(rc["coverage"] - 0.8).abs().idxmin(), "error_rate"])
            row["aurc"] = M.aurc(sub["vlm_error"], score)
            row["degenerate"] = False
        groups.append(row)
    gdf = pd.DataFrame(groups)
    # AURC 的空分布：随机排序 200 次，报 mean/sd/2.5 分位，判定"是否有预测力"必须与之比较
    if "aurc" in gdf.columns and gdf["aurc"].notna().any():
        rng = np.random.default_rng(args.seed)
        y_all = g3["vlm_error"].to_numpy(int)
        null = [M.aurc(y_all, rng.random(len(y_all))) for _ in range(200)]
        aurc_null = {"mean": round(float(np.mean(null)), 4), "sd": round(float(np.std(null)), 4),
                     "p025": round(float(np.percentile(null, 2.5)), 4),
                     "random_overall_error": round(float(y_all.mean()), 4), "n_perm": len(null)}
        (out / "aurc_null.json").write_text(json.dumps(aurc_null, ensure_ascii=False, indent=2),
                                            encoding="utf-8", newline="\n")
        print(f"[rel] AURC 空分布 {aurc_null}")
    gdf.to_csv(out / "groups.csv", index=False, encoding="utf-8-sig")
    print(gdf.to_string(index=False))

    # ---- 报告
    summary = {
        "n_rows": int(len(df)), "n_images": int(df["image_id"].nunique()),
        "n_units": n_units, "parse_rate": round(float(df["parse_ok"].mean()), 4),
        "h1": h1, "groups": groups,
        "ablation_best": abl_df.sort_values("auroc", ascending=False).head(3).to_dict("records"),
        "arm_table": by.to_dict("records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[rel] -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
