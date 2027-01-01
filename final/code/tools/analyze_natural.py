"""自然卡片批次评估：卡片正确性 + VLM 表现（对照 H2 的构造错卡）。

批次行字段（batch_phase2 输出）：arm / image_id / unit_id / gt_fdi / pred_fdi / wrong_fdi /
parse_ok / pred_diag / gt_lesion / latency_ms / raw。

口径：
  1) 卡片层：wrong_fdi 的比例 = 自然错卡率（卡里的牙位 ≠ GT 牙位）；
  2) VLM 层：牙位准确率（pred_fdi==gt_fdi）、诊断准确率（pred_diag 与 gt_lesion 同类）、结构错误率；
  3) ctrl vs tr30：自然卡片下 tr30 还有没有增益（错卡率≈0 时应≈0）。

用法：python tools/analyze_natural.py
"""
from __future__ import annotations

import csv
import glob
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "natural_run"


def load_jsonl(p: Path):
    out = []
    for f in glob.glob(str(p / "*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                out.append(json.loads(line))
    return out


DIAG = {"0": "caries", "1": "deep_caries", "2": "periapical_lesion", "3": "impacted_tooth"}


def main():
    rows = [r for r in load_jsonl(OUT / "vlm_output") if r.get("status") == "ok"]
    print(f"[rows] {len(rows)}")
    if not rows:
        return

    card = {}
    for r in rows:
        card.setdefault((r["image_id"], r["unit_id"]), r)
    n_card = len(card)
    wrong = sum(1 for r in card.values() if int(r.get("wrong_fdi") or 0) == 1)
    nofdi = sum(1 for r in card.values() if not r.get("gt_fdi") or not r.get("pred_fdi"))
    print(f"[card] units={n_card} wrong_fdi={wrong} no_fdi={nofdi} nat_err_rate={wrong/n_card*100:.2f}%")

    def by_arm(arm):
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            return None
        tok = sum(1 for r in sub if r.get("pred_fdi") and r.get("gt_fdi")
                  and str(r["pred_fdi"]) == str(r["gt_fdi"]))
        # batch 的诊断字段是二值（positive/negative），与 gt_lesion（有病灶）对应
        dok = sum(1 for r in sub if r.get("gt_lesion") and str(r.get("pred_diag")).lower() == "positive")
        pok = sum(1 for r in sub if r.get("parse_ok"))
        lat = sorted(float(r.get("latency_ms") or 0) for r in sub)
        return dict(n=len(sub), tooth_acc=round(tok / len(sub), 4),
                    diag_acc=round(dok / len(sub), 4),
                    parse_ok=round(pok / len(sub), 4),
                    p50_ms=round(lat[len(lat) // 2], 1))

    table = {a: by_arm(a) for a in ("ctrl", "tr30")}
    table = {k: v for k, v in table.items() if v}
    print("[vlm]", json.dumps(table, ensure_ascii=False))

    with (OUT / "natural_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["arm", "n", "tooth_acc", "diag_acc", "parse_ok", "p50_ms"])
        for a, v in table.items():
            w.writerow([a, v["n"], v["tooth_acc"], v["diag_acc"], v["parse_ok"], v["p50_ms"]])
    with (OUT / "card_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "image_id", "gt_fdi", "pred_fdi", "wrong_fdi", "arm"])
        for u, r in card.items():
            w.writerow([u[1], u[0], r.get("gt_fdi"), r.get("pred_fdi"), r.get("wrong_fdi"), r["arm"]])
    print("[out]", OUT / "natural_summary.csv")
    # 诊断分布，检查卡片里的病灶类型是否只有 periapical
    print("[diag truth]", Counter(str(r.get("gt_lesion")) for r in rows))


if __name__ == "__main__":
    main()
