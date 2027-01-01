"""阶段 2.2 S2b：把 vlm_output/*.jsonl 汇总成 result_batch_50.csv + 异常表 + 分臂统计。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

COLS = [
    "task_id", "image_id", "unit_id", "perturb_type", "perturb_param",
    "iou", "center_offset", "cross_boundary", "original_tooth", "predicted_tooth",
    "diagnosis_correct", "parse_success", "confidence", "raw_ok", "status", "arm",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="results/phase2/batch_50")
    args = ap.parse_args(argv)
    b = ROOT / args.batch

    rows = []
    for f in sorted((b / "vlm_output").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if df.empty:
        print("[agg] 还没有结果")
        return 1

    df["cross_boundary"] = df["cross_boundary"].map({True: "true", False: "false"}).fillna("")
    df["diagnosis_correct"] = (df["pred_diag"].astype(str) == "positive").astype(int)
    df["raw_ok"] = (df["tokens_out"].astype(float) > 0).astype(int)
    out = pd.DataFrame({
        "task_id": df["task_id"],
        "image_id": df["image_id"],
        "unit_id": df["unit_id"],
        "perturb_type": df["perturb_type"],
        "perturb_param": df["perturb_param"],
        "iou": df["iou"].round(4),
        "center_offset": df["center_offset_px"].round(1),
        "cross_boundary": df["cross_boundary"],
        "original_tooth": df["gt_fdi"],
        "predicted_tooth": df["pred_fdi"],
        "diagnosis_correct": df["diagnosis_correct"],
        "parse_success": df["parse_ok"],
        "confidence": df["confidence"],
        "raw_ok": df["raw_ok"],
        "status": df["status"],
        "arm": df["arm"],
    })[COLS]
    out.to_csv(b / "metadata" / "result_batch_50.csv", index=False, encoding="utf-8-sig")

    bad = df[(df["parse_ok"] != 1) | (df["status"] != "ok")]
    bad = bad.assign(reason=lambda d: d["parse_err"].fillna("unknown"))[
        ["task_id", "arm", "image_id", "unit_id", "reason", "raw"]
    ]
    bad.to_csv(b / "metadata" / "anomaly_batch_50.csv", index=False, encoding="utf-8-sig")

    g = df.groupby("arm").agg(
        n=("task_id", "size"),
        parse=("parse_ok", "mean"),
        acc=("pred_fdi", lambda s: 0.0),  # 占位，下面重算
        p50=("latency_ms", "median"),
        vram=("vram_peak_gb", "max"),
    )
    g["acc"] = df.groupby("arm").apply(lambda d: (d["pred_fdi"].astype(str) == d["gt_fdi"].astype(str)).mean())
    cross = df[df["perturb_type"].isin(["translate", "scale"])]
    g["cross_rate"] = cross.groupby("arm").apply(
        lambda d: (d["cross_boundary"] == "true").mean() if len(d) else float("nan"))
    g = g.reset_index()
    g.to_csv(b / "metadata" / "by_arm.csv", index=False, encoding="utf-8-sig")

    n = len(df)
    n_img = df["image_id"].nunique()
    print(f"[agg] {n} 行 / {n_img} 图 / 解析成功 {df['parse_ok'].mean():.3f} / 异常 {len(bad)}")
    print(g.to_string(index=False))
    tr = df[df["arm"].str.startswith("tr")]
    if len(tr):
        judge = tr[tr["cross_boundary"].isin(["true", "false"])]
        print(f"[agg] 平移可判行 {len(judge)}，跨界 {(judge['cross_boundary']=='true').sum()} "
              f"({(judge['cross_boundary']=='true').mean() if len(judge) else 0:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
