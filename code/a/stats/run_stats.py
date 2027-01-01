# -*- coding: utf-8 -*-
"""
run_stats.py —— 正式统计编排（同学A · 阶段2/3）。

输入（均为 B/C 按《JSON接口规范v1》落盘的 CSV）：
  --perturb  扰动元数据表，必需列：
             source_image_id, perturb_id, perturb_type, iou, offset_px, scale_ratio,
             cross_boundary, gt_fdi, gt_lesion[, group, mislead_target_fdi]
  --vlm      VLM 输出表，必需列：
             perturb_id, pred_fdi, pred_lesion[, confidence]

输出（results/phase2 或 phase3，见 --outdir）：
  primary_metrics.csv        主要终点指标（含 95%CI）
  stratified_error.csv       按扰动类型/IoU分层/偏移分层/病灶类别 分层错误率
  bootstrap_ci.csv           关键指标聚类 bootstrap CI
  mixed_model.csv            混合效应回归系数表
  plot_error_vs_offset.csv   绘图数据源：错误率随偏移变化
  plot_risk_coverage.csv     绘图数据源：风险-覆盖率曲线（若含 confidence/group）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from metrics import (
    abs_metric,
    compute_primary,
    diag_flip_rate,
    make_error_col,
    stratified_error,
    tooth_attr_acc,
)
from bootstrap import cluster_bootstrap, paired_diff_bootstrap
from mixedlm import fit_lmm


def load(path: str, kind: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[错误] 找不到 {kind} 表: {p}")
    if p.suffix == ".jsonl":
        df = pd.read_json(p, lines=True)
    elif p.suffix == ".json":
        df = pd.read_json(p)
    else:
        df = pd.read_csv(p)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturb", required=True)
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--outdir", default="D:/dental-vlm-project/results/phase2")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    perturb = load(args.perturb, "扰动元数据")
    vlm = load(args.vlm, "VLM输出")

    # 关联：以 perturb_id 为键
    df = perturb.merge(vlm, on="perturb_id", how="inner", suffixes=("", "_vlm"))
    if len(df) == 0:
        raise SystemExit("[错误] perturb 与 vlm 无交集（perturb_id 不匹配）")

    # 关键字段规整
    for col in ("pred_fdi", "gt_fdi", "pred_lesion", "gt_lesion"):
        if col not in df:
            df[col] = None
    df["error"] = make_error_col(df, mode="fdi")
    df["error_lesion"] = make_error_col(df, mode="lesion")

    # ---- 1) 主要终点指标 ----
    primary = compute_primary(df, error_col="error", cross_col="cross_boundary")

    # ---- 2) 聚类 bootstrap ----
    boot_results = {}
    for name, col in (("tooth_attr_acc", None), ("diag_flip_rate", None), ("abs", "abs")):
        if col is None:
            if name == "tooth_attr_acc":
                boot_results[name] = cluster_bootstrap(df, tooth_attr_acc, n_boot=args.n_boot, seed=args.seed)
            else:
                boot_results[name] = cluster_bootstrap(df, diag_flip_rate, n_boot=args.n_boot, seed=args.seed)
        else:
            # ABS 的 bootstrap：整图重采样后重算
            boot_results[name] = cluster_bootstrap(
                df, lambda d: abs_metric(d, error_col="error", cross_col="cross_boundary"),
                n_boot=args.n_boot, seed=args.seed)

    # ---- 3) 分层错误率 ----
    strat1 = stratified_error(df, "error", ["perturb_type"])
    df["iou_bin"] = pd.cut(df["iou"], bins=5, duplicates="drop").astype(str) if "iou" in df else "?"
    df["offset_bin"] = pd.cut(df["offset_px"], bins=5, duplicates="drop").astype(str) if "offset_px" in df else "?"
    strat2 = stratified_error(df, "error", ["iou_bin"])
    strat3 = stratified_error(df, "error", ["offset_bin"])
    strat4 = stratified_error(df, "error", ["gt_lesion"]) if "gt_lesion" in df else pd.DataFrame()
    strat = pd.concat([strat1, strat2, strat3, strat4], ignore_index=True)

    # ---- 4) 混合效应模型 ----
    fe_cols = []
    for c in ("perturb_type", "iou", "offset_px", "scale_ratio", "cross_boundary"):
        if c in df.columns:
            fe_cols.append(c)
    mm = fit_lmm(df, "error", fe_cols, cluster_col="source_image_id") if fe_cols else {}
    mm_rows = []
    for k, v in (mm.get("coef") or {}).items():
        if isinstance(v, dict):
            mm_rows.append({"term": k, **v})
    mm_df = pd.DataFrame(mm_rows)

    # ---- 5) 绘图数据源 ----
    plot_offset = stratified_error(df, "error", ["offset_bin"]).sort_values("offset_bin")
    # 风险-覆盖率曲线（按置信度降序，累积错误率）
    rc_rows = []
    if "confidence" in df.columns:
        s = df.sort_values("confidence", ascending=False).reset_index(drop=True)
        n = len(s)
        cum_err = 0
        for i in range(n):
            cum_err += int(s.loc[i, "error"])
            coverage = (i + 1) / n
            rc_rows.append({"coverage": round(coverage, 4), "error_rate": cum_err / (i + 1)})
    rc = pd.DataFrame(rc_rows)

    # ---- 落盘 ----
    pd.DataFrame([primary]).to_csv(outdir / "primary_metrics.csv", index=False)
    strat.to_csv(outdir / "stratified_error.csv", index=False)
    pd.DataFrame(boot_results).transpose().to_csv(outdir / "bootstrap_ci.csv")
    mm_df.to_csv(outdir / "mixed_model.csv", index=False)
    plot_offset.to_csv(outdir / "plot_error_vs_offset.csv", index=False)
    rc.to_csv(outdir / "plot_risk_coverage.csv", index=False)
    with open(outdir / "mixed_model_meta.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in mm.items() if k != "summary"}, f, ensure_ascii=False, indent=2)

    print("==== 主要终点 ====")
    for k, v in primary.items():
        print(f"  {k}: {v}")
    print("\n==== 聚类 bootstrap 95%CI ====")
    for k, v in boot_results.items():
        print(f"  {k}: est={v['estimate']:.4f}  [{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]")
    print(f"\n==== 混合模型引擎: {mm.get('engine')}  converged={mm.get('converged')} ====")
    if mm.get("summary"):
        print(mm["summary"])
    else:
        for k, v in (mm.get("coef") or {}).items():
            print(f"  {k}: β={v['estimate']:.4f} (SE={v['se']:.4f}, z={v['z']:.3f}, p={v['p']:.4f})")
    print(f"\n[完成] 结果写入 {outdir}")


if __name__ == "__main__":
    main()
