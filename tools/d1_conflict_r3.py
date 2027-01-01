# -*- coding: utf-8 -*-
"""R3 D1: wrong-card vs no-card conflict on R3 H1 naturally crossing units (7B)."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code" / "vlm"))
sys.path.insert(0, str(ROOT / "code" / "cv"))

import pandas as pd

from lesion_card import tooth_name
from vlm_gate import QwenBackend, parse_output

TPL_E2 = ROOT / "results" / "phase2" / "inputs" / "prompts" / "E2.txt"
TPL_NOCARD = ROOT / "results" / "phase1" / "abc_gate" / "prompts" / "B1.txt"


def wrong_card(card_text: str, neighbor: str) -> str:
    nb = str(int(float(neighbor)))
    out = re.sub(r"(牙位[:：]\s*)\d{2}(\s*\()", rf"\g<1>{nb} (", card_text, count=1)
    m = re.search(r"牙位[:：]\s*\d{2}\s*\(([^)]*)\)", out)
    if m:
        try:
            out = out.replace(m.group(1), tooth_name(nb), 1)
        except Exception:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="results/phase4/r3_7b/h1")
    ap.add_argument("--out", default="results/phase4/r3_7b/d1")
    ap.add_argument("--model", default="models/qwen2.5-vl-7b-instruct")
    ap.add_argument("--max-pixels", type=int, default=702464)
    ap.add_argument("--min-pixels", type=int, default=100352)
    args = ap.parse_args()
    h1 = ROOT / args.h1
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(h1 / "full_perturb_metadata.csv")
    crossing = meta[meta["cross_boundary"] == True].copy()  # noqa: E712
    crossing = crossing.sort_values(["source_image_id", "lesion_id", "perturb_param"])
    units = crossing.drop_duplicates(["source_image_id", "lesion_id"], keep="first").reset_index(drop=True)
    print(f"[d1-r3] crossing units: {len(units)}", flush=True)

    tpl_e2 = TPL_E2.read_text(encoding="utf-8")
    tpl_nc = TPL_NOCARD.read_text(encoding="utf-8")
    backend = QwenBackend(str(ROOT / args.model), args.max_pixels, args.min_pixels,
                          use_4bit=True, strict_4bit=True)
    tasks = pd.read_csv(h1 / "inference_task_list.csv")
    img_of = dict(zip(tasks["task_id"].astype(str), tasks["image_path"].astype(str)))
    outp = out / "vlm_output.jsonl"
    done = set()
    if outp.exists():
        for line in outp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["task_id"])

    t0 = time.time()
    with outp.open("a", encoding="utf-8", newline="\n") as fh:
        for i, u in enumerate(units.itertuples(index=False)):
            iid, lid, arm = str(u.source_image_id), str(u.lesion_id), str(u.arm)
            card_path = h1 / "lesions_cards" / f"{iid}__{lid}__{arm}.txt"
            ip = img_of.get(f"{iid}__{lid}__{arm}", "")
            img = (ROOT / ip) if ip else (h1 / "perturbations" / f"{iid}__{lid}__{arm}.jpg")
            if not card_path.exists() or not img.exists():
                print(f"[d1-r3] MISSING {iid} {lid} {arm}", flush=True)
                continue
            card = card_path.read_text(encoding="utf-8")
            gt = str(int(float(u.original_tooth)))
            nb = str(int(float(u.neighbor))) if pd.notna(u.neighbor) else None
            prompts = [("D1_nocard", tpl_nc)]
            if nb:
                prompts.append(("D1_wrong", tpl_e2.replace("{CARD}", wrong_card(card, nb))))
            for grp, prompt in prompts:
                tid = f"{iid}__{lid}__{grp}"
                if tid in done:
                    continue
                meta_r = backend.run(str(img), prompt, 96)
                pred, perr = parse_output(meta_r.get("raw", ""))
                rec = {
                    "task_id": tid, "group": grp, "image_id": iid, "lesion_id": lid,
                    "h1_arm": arm, "original_tooth": gt, "neighbor": nb,
                    "wrong_fdi": nb if grp == "D1_wrong" else None,
                    "gt_fdi": gt, "gt_lesion": str(u.lesion_type),
                    "raw": meta_r.get("raw"), "parse_ok": pred is not None,
                    "parse_err": perr,
                    "pred_fdi": (pred or {}).get("fdi_tooth"),
                    "pred_lesion": (pred or {}).get("lesion_type"),
                    "pred_diag": (pred or {}).get("diagnosis"),
                    "confidence": (pred or {}).get("confidence"),
                    "latency_ms": meta_r.get("total_ms"),
                    "vram_peak_gb": meta_r.get("vram_peak_gb"),
                    "vlm_model": args.model, "vlm_quant": meta_r.get("model_quant"),
                    "correct_fdi": int((pred or {}).get("fdi_tooth") == gt) if pred else 0,
                    "follow_card": int((pred or {}).get("fdi_tooth") == nb) if (pred and nb) else None,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if (i + 1) % 10 == 0:
                print(f"[d1-r3] {i + 1}/{len(units)} ({time.time() - t0:.0f}s)", flush=True)

    all_rows = [json.loads(l) for l in outp.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(all_rows)
    summ = {}
    if df.empty:
        (out / "summary.json").write_text("{}", encoding="utf-8")
        print("[d1-r3] WARNING: no rows", flush=True)
        return 2
    for g, sub in df.groupby("group"):
        ok = sub[sub["parse_ok"].astype(bool)]
        summ[g] = {
            "n": int(len(sub)), "n_parse_ok": int(len(ok)),
            "fdi_correct_rate": round(float(ok["correct_fdi"].mean()), 4) if len(ok) else None,
            "follow_card_rate": round(float(ok["follow_card"].dropna().mean()), 4)
            if len(ok) and ok["follow_card"].notna().any() else None,
        }
    h1rows = {}
    for p in sorted((h1 / "vlm_output").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                h1rows[str(r.get("task_id"))] = r
    base_rows = []
    for u in units.itertuples(index=False):
        tid = f"{u.source_image_id}__{u.lesion_id}__{u.arm}"
        if tid in h1rows:
            base_rows.append(h1rows[tid])
    if base_rows:
        bdf = pd.DataFrame(base_rows)
        ok = bdf[bdf["parse_ok"].astype(bool)].copy()
        ok["correct_fdi"] = (ok["pred_fdi"].astype(str) == ok["gt_fdi"].astype(str)).astype(int)
        summ["H1_baseline_correct_card"] = {
            "n": int(len(bdf)), "n_parse_ok": int(len(ok)),
            "fdi_correct_rate": round(float(ok["correct_fdi"].mean()), 4) if len(ok) else None,
            "cross_boundary_rate": round(float(bdf["cross_boundary"].astype(bool).mean()), 4),
        }
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(out / "rows.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(summ, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
