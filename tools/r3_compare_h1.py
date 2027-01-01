"""Compare R3 7B H1 outputs with R2 3B outputs on identical task ids."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted((root / "vlm_output").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[str(r.get("task_id"))] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", default="results/phase4/r3_7b/h1")
    ap.add_argument("--out", default="results/phase4/r3_7b/compare_h1.json")
    args = ap.parse_args()
    r3 = load(ROOT / args.r3)
    r2 = load(ROOT / "results/phase3/h1_full")
    by_arm = defaultdict(lambda: {"n": 0, "ok7": 0, "ok3": 0, "acc7": 0, "acc3": 0,
                                  "diff": Counter()})
    for tid, a in r3.items():
        b = r2.get(tid)
        if b is None:
            continue
        arm = a.get("arm", "?")
        d = by_arm[arm]
        d["n"] += 1
        ok7 = bool(a.get("parse_ok"))
        ok3 = bool(b.get("parse_ok"))
        cor7 = ok7 and str(a.get("pred_fdi")) == str(a.get("gt_fdi"))
        cor3 = ok3 and str(b.get("pred_fdi")) == str(b.get("gt_fdi"))
        d["ok7"] += ok7
        d["ok3"] += ok3
        d["acc7"] += cor7
        d["acc3"] += cor3
        d["diff"][f"{'7' if cor7 else '3'}{'7' if cor3 else '3'}"] += 1
    summary = {"n_r3": len(r3), "n_r2": len(r2), "matched": sum(v["n"] for v in by_arm.values()),
               "arms": {}}
    for arm, v in sorted(by_arm.items()):
        summary["arms"][arm] = {
            "n": v["n"],
            "parse_rate_7b": round(v["ok7"] / v["n"], 4),
            "parse_rate_3b": round(v["ok3"] / v["n"], 4),
            "fdi_acc_7b": round(v["acc7"] / v["n"], 4),
            "fdi_acc_3b": round(v["acc3"] / v["n"], 4),
            "acc_diff_7b_minus_3b": round((v["acc7"] - v["acc3"]) / v["n"], 4),
            "both_correct": v["diff"]["77"],
            "only_7b_correct": v["diff"]["73"],
            "only_3b_correct": v["diff"]["37"],
            "both_wrong": v["diff"]["33"],
        }
    out = ROOT / args.out
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
