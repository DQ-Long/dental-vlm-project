"""Summarize the R3 7B 20-item pilot and compare against the matching R2 3B rows."""
from __future__ import annotations

import glob
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/phase4/r3_7b/pilot/vlm_output/pilot.jsonl"
R2_DIRS = [
    ROOT / "results/phase3/h1_full/vlm_output",
    ROOT / "results/phase3/h2_test_full/vlm_output",
]
OUT = ROOT / "results/phase4/r3_7b/pilot/summary.json"


def main() -> None:
    rows = [json.loads(line) for line in PILOT.read_text(encoding="utf-8").splitlines() if line.strip()]
    base: dict[str, dict] = {}
    for d in R2_DIRS:
        for p in glob.glob(str(d / "*.jsonl")):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if "task_id" in r:
                        base[r["task_id"]] = r

    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)

    groups = {}
    for g, rs in sorted(by_group.items()):
        n = len(rs)
        ok = sum(bool(r.get("parse_ok")) for r in rs)
        correct7 = sum(bool(r.get("fdi_correct")) for r in rs)
        matched = [(r, base[r["task_id"]]) for r in rs if r["task_id"] in base]
        correct3 = sum(bool(b.get("parse_ok")) and str(b.get("pred_fdi")) == str(r.get("gt_fdi")) for r, b in matched)
        groups[g] = {
            "n": n,
            "parse_rate_7b": ok / n,
            "fdi_acc_7b": correct7 / n,
            "fdi_acc_3b": correct3 / len(matched) if matched else None,
            "matched_3b": len(matched),
            "fdi_acc_diff_7b_minus_3b": (correct7 - correct3) / n,
        }

    lat = [float(r["total_ms"]) for r in rows]
    vram = [float(r["vram_peak_gb"]) for r in rows]
    summary = {
        "n": len(rows),
        "quant": sorted({r.get("model_quant") for r in rows}),
        "parse_rate": sum(bool(r.get("parse_ok")) for r in rows) / len(rows),
        "fdi_acc": sum(bool(r.get("fdi_correct")) for r in rows) / len(rows),
        "fdi_acc_3b_matched": (
            sum(bool(b.get("parse_ok")) and str(b.get("pred_fdi")) == str(r.get("gt_fdi"))
                for r in rows for b in [base.get(r["task_id"])] if b)
            / sum(1 for r in rows if r["task_id"] in base)
        ),
        "latency_ms": {"mean": statistics.mean(lat), "median": statistics.median(lat),
                       "min": min(lat), "max": max(lat)},
        "vram_peak_gb": {"mean": statistics.mean(vram), "max": max(vram)},
        "groups": groups,
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
