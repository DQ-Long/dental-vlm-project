# -*- coding: utf-8 -*-
"""D1: 在 H1 的“自然跨界单元”上做冲突臂（错卡 vs 无卡），检验文本主导是否在自然跨界单元成立。

不新造图：直接复用 H1 full 里该单元首次跨界的扰动图（最小剂量），只换 prompt/卡。
两组：
  D1_wrong : E2 模板 + 邻牙错卡（文本与图/几何冲突）
  D1_nocard: B1 模板 + 无卡（纯图像）
基线（正确卡）取自 H1 full 同一张图/同一单元/同一臂的既有行（cross_boundary=True）。

用法: python tools/d1_conflict.py
输出: results/phase3/d1/{vlm_output.jsonl, summary.json, rows.csv}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code" / "vlm"))
sys.path.insert(0, str(ROOT / "code" / "cv"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lesion_card import tooth_name  # noqa: E402
from vlm_gate import QwenBackend, parse_output  # noqa: E402

OUT = ROOT / "results" / "phase3" / "d1"
H1 = ROOT / "results" / "phase3" / "h1_full"
TPL_E2 = ROOT / "results" / "phase2" / "inputs" / "prompts" / "E2.txt"
TPL_NOCARD = ROOT / "results" / "phase1" / "abc_gate" / "prompts" / "B1.txt"


def pick_units() -> pd.DataFrame:
    m = pd.read_csv(H1 / "full_perturb_metadata.csv")
    c = m[m["cross_boundary"] == True].copy()  # noqa: E712
    c = c.sort_values(["source_image_id", "lesion_id", "perturb_param"])
    u = c.drop_duplicates(["source_image_id", "lesion_id"], keep="first")
    return u.reset_index(drop=True)


def wrong_card(card_text: str, neighbor: str) -> str:
    import re

    nb = str(int(float(neighbor)))
    out = re.sub(r"(牙位[:：]\s*)\d{2}(\s*\()", rf"\g<1>{nb} (", card_text, count=1)
    # 同步替换牙位名称（若卡片带名称）
    m = re.search(r"牙位[:：]\s*\d{2}\s*\(([^)]*)\)", out)
    if m:
        try:
            out = out.replace(m.group(1), tooth_name(nb), 1)
        except Exception:
            pass
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    units = pick_units()
    print(f"[d1] crossing units: {len(units)}", flush=True)
    tpl_e2 = TPL_E2.read_text(encoding="utf-8")
    tpl_nc = TPL_NOCARD.read_text(encoding="utf-8")
    backend = QwenBackend(str(ROOT / "models/qwen2.5-vl-3b-instruct"), 702464, 100352, use_4bit=True)
    # 实际文件命名：图 = overlays/{iid}__{lid}__{arm}.jpg；卡 = lesions_cards/{perturb_id}.txt
    tasks = pd.read_csv(H1 / "inference_task_list.csv")
    img_of = dict(zip(tasks["task_id"].astype(str), tasks["image_path"].astype(str)))
    outp = OUT / "vlm_output.jsonl"
    done = set()
    if outp.exists():
        for l in outp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l)["task_id"])
    rows = []
    t0 = time.time()
    with outp.open("a", encoding="utf-8", newline="\n") as fh:
        for i, u in enumerate(units.itertuples(index=False)):
            iid = str(u.source_image_id)
            lid = str(u.lesion_id)
            arm = str(u.arm)
            card_path = H1 / "lesions_cards" / f"{u.perturb_id}.txt"
            ip = img_of.get(f"{iid}__{lid}__{arm}", "")
            img = (ROOT / ip) if ip else (H1 / "overlays" / f"{iid}__{lid}__{arm}.jpg")
            if not card_path.exists() or not img.exists():
                print(f"[d1] MISSING {iid} {lid} {arm}", flush=True)
                continue
            correct_card = card_path.read_text(encoding="utf-8")
            gt = str(int(float(u.original_tooth)))
            nb = str(int(float(u.neighbor))) if pd.notna(u.neighbor) else None
            for grp, prompt in (
                ("D1_wrong", tpl_e2.replace("{CARD}", wrong_card(correct_card, nb)) if nb else None),
                ("D1_nocard", tpl_nc),
            ):
                if prompt is None:
                    continue
                tid = f"{iid}__{lid}__{grp}"
                if tid in done:
                    continue
                meta = backend.run(str(img), prompt, 96)
                pred, perr = parse_output(meta.get("raw", ""))
                rec = {
                    "task_id": tid, "group": grp, "image_id": iid, "lesion_id": lid,
                    "h1_arm": arm, "original_tooth": gt, "neighbor": nb,
                    "wrong_fdi": nb if grp == "D1_wrong" else None,
                    "gt_fdi": gt, "gt_lesion": str(u.lesion_type),
                    "raw": meta.get("raw"), "parse_ok": pred is not None,
                    "parse_err": perr,
                    "pred_fdi": (pred or {}).get("fdi_tooth"),
                    "pred_lesion": (pred or {}).get("lesion_type"),
                    "pred_diag": (pred or {}).get("diagnosis"),
                    "confidence": (pred or {}).get("confidence"),
                    "latency_ms": meta.get("total_ms"), "vram_peak_gb": meta.get("vram_peak_gb"),
                    "correct_fdi": int((pred or {}).get("fdi_tooth") == gt) if pred else 0,
                    "follow_card": int((pred or {}).get("fdi_tooth") == nb) if (pred and nb) else None,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                rows.append(rec)
            if (i + 1) % 10 == 0:
                print(f"[d1] {i + 1}/{len(units)} ({time.time() - t0:.0f}s)", flush=True)
    # 汇总（含从 H1 取的正确卡基线：同图/同单元/交叉标记为 True 的行已有 vlm 输出）
    all_rows = [json.loads(l) for l in outp.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(all_rows)
    summ = {}
    if df.empty:
        (OUT / "summary.json").write_text("{}", encoding="utf-8")
        print("[d1] WARNING: no rows produced (all units missing)", flush=True)
        return 2
    for g, sub in df.groupby("group"):
        ok = sub[sub["parse_ok"].astype(bool)]
        summ[g] = {
            "n": int(len(sub)), "n_parse_ok": int(len(ok)),
            "fdi_correct_rate": round(float(ok["correct_fdi"].mean()), 4) if len(ok) else None,
            "follow_card_rate": round(float(ok["follow_card"].dropna().mean()), 4) if len(ok) and ok["follow_card"].notna().any() else None,
        }
    # 基线：H1 full 中同一张图/同一单元/同一（最小跨界剂量）臂的“正确卡”既有行
    h1 = {}
    for p in sorted((H1 / "vlm_output").glob("*.jsonl")):
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                h1[str(r.get("task_id"))] = r
    base_rows = []
    for u in units.itertuples(index=False):
        tid = f"{u.source_image_id}__{u.lesion_id}__{u.arm}"
        if tid in h1:
            base_rows.append(h1[tid])
    if base_rows:
        bdf = pd.DataFrame(base_rows)
        ok = bdf[bdf["parse_ok"].astype(bool)].copy()
        ok["correct_fdi"] = (ok["pred_fdi"].astype(str) == ok["gt_fdi"].astype(str)).astype(int)
        summ["H1_baseline_correct_card"] = {
            "n": int(len(bdf)), "n_parse_ok": int(len(ok)),
            "fdi_correct_rate": round(float(ok["correct_fdi"].mean()), 4) if len(ok) else None,
            "cross_boundary_rate": round(float(bdf["cross_boundary"].astype(bool).mean()), 4),
        }
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(OUT / "rows.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(summ, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
