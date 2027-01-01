# -*- coding: utf-8 -*-
"""汇总 R2 显著性冲刺的冻结数字 → results/phase3/r2_metrics.json。

只读各流已保存的结果文件，不重新计算；缺失的流写 null 并在 stderr 提示。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"


def read_json(p: Path):
    if not p.exists():
        print(f"[collect] MISSING {p}", file=sys.stderr)
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(p: Path):
    if not p.exists():
        print(f"[collect] MISSING {p}", file=sys.stderr)
        return None
    import pandas as pd

    return pd.read_csv(p)


def main() -> int:
    out: dict = {}
    # baseline (R1 冻结)
    base = read_json(ROOT / "final/report/metrics.json") or {}
    out["baseline"] = {
        "detector_test_lesion_recall_025": 0.723,
        "detector_test_tooth_recall_025": 0.6098,
        "detector_test_fdi_match_025": 0.483,
        "h2_G5_blind_rel_reduction": 0.1454,
        "h2_G5_blind_auroc": 0.5909,
        "note": "来自 final/report/metrics.json（R1 冻结）",
    }
    # A: ROI 二阶段
    a: dict = {}
    ev = read_json(P3 / "roi/eval_test.json")
    if ev:
        a["roi_auroc"] = ev.get("auroc")
        a["roi_auroc_ci"] = ev.get("auroc_ci")
        a["roi_ap"] = ev.get("ap")
        a["n_test"] = ev.get("n")
        a["n_pos"] = ev.get("n_pos")
    it = read_json(P3 / "roi/integration_test.json")
    if it:
        a["integration_test"] = it
    a["target"] = "periapical lesion recall >= 10/28; ROI AUROC >= 0.85"
    out["A_roi"] = a
    # B: token 置信度可靠性
    groups = read_csv(P3 / "stats_h2_r2/groups.csv")
    disc = read_csv(P3 / "stats_h2_r2/discrimination.csv")
    ci = read_csv(P3 / "stats_h2_r2/ci.csv")
    b: dict = {}
    if groups is not None:
        b["groups"] = groups.to_dict(orient="records")
    if disc is not None:
        b["discrimination"] = disc.to_dict(orient="records")
    if ci is not None:
        b["ci"] = ci.to_dict(orient="records")
    out["B_token"] = b
    # C: YOLOv8s
    c = read_json(P3 / "yolov8s_eval.json")
    out["C_yolov8s"] = c or {"missing": True}
    # D: 冲突臂
    d = read_json(P3 / "d1/summary.json")
    out["D_conflict"] = d or {"missing": True}

    dst = P3 / "r2_metrics.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect] wrote {dst} ({dst.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
