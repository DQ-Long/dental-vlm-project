"""阶段 2.2 S1：从 103 图真实数据包生成 50 图小样本清单 + 批量配置。

选样规则（与 docs/PLAN_phase2_2-2-4.md §3.1 一致）：
- 池：results/phase1/cv_output_dentex_wide（103 图 / 683 个已配对病灶单元）
- 分层：四类病灶每类至少 8 张图（按"该图含该类病灶"计）
- 成本：每图最多取 8 个单元（按 lesion_id 排序），并记录被截断数
- seed=2024，抽样可复现

用法：
  python code/pipeline/make_sample50.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "cv"))

CATS = ("caries", "deep_caries", "periapical_lesion", "impacted_tooth")
ALIAS = {
    "periapical_radiolucency": "periapical_lesion",
    "periapical_lesion": "periapical_lesion",
    "caries": "caries",
    "deep_caries": "deep_caries",
    "impacted_tooth": "impacted_tooth",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="results/phase1/cv_output_dentex_wide")
    ap.add_argument("--out-csv", default="data/sample_50/list.csv")
    ap.add_argument("--out-cfg", default="code/pipeline/config_phase2.json")
    ap.add_argument("--n-images", type=int, default=50)
    ap.add_argument("--max-units", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args(argv)

    pkg = ROOT / args.pkg
    det_dir = pkg / "detection"

    units: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(det_dir.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        for les in rec.get("lesions", []):
            if not les.get("tooth_id"):
                continue
            units[rec["image_id"]].append(les)

    info: dict[str, dict] = {}
    for f in sorted(det_dir.glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        iid = rec["image_id"]
        cats = Counter(ALIAS.get(l["category"], l["category"]) for l in units[iid])
        info[iid] = {
            "subset": rec.get("subset", ""),
            "path": rec.get("image_path", ""),
            "n_total": len(units[iid]),
            "cats": cats,
        }

    pool = [i for i in units if units[i]]
    rng = random.Random(args.seed)

    # 1) 分层：每类至少 8 图（取该类单元数最多的图）
    picked: list[str] = []
    for cat in CATS:
        cands = [i for i in pool if info[i]["cats"].get(cat, 0) > 0]
        cands.sort(key=lambda i: (-info[i]["cats"][cat], i))
        for i in cands:
            if len([p for p in picked if info[p]["cats"].get(cat, 0) > 0]) >= 8:
                break
            if i not in picked:
                picked.append(i)
    # 2) 其余随机补足
    rest = [i for i in pool if i not in picked]
    rng.shuffle(rest)
    for i in rest:
        if len(picked) >= args.n_images:
            break
        picked.append(i)
    picked = sorted(picked[: args.n_images])

    rows = []
    for iid in picked:
        used = sorted(units[iid], key=lambda x: x["lesion_id"])[: args.max_units]
        rows.append(
            {
                "image_id": iid,
                "subset": info[iid]["subset"],
                "n_units_total": info[iid]["n_total"],
                "n_units_used": len(used),
                "diagnoses": "|".join(sorted(info[iid]["cats"])),
                "image_path": info[iid]["path"],
                "split": info[iid]["subset"],
            }
        )

    out = ROOT / args.out_csv
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_units = sum(r["n_units_used"] for r in rows)
    cat_img = {c: sum(1 for r in rows if c in r["diagnoses"]) for c in CATS}
    print(f"[s1] 写 {out.relative_to(ROOT)}：{len(rows)} 图 / {n_units} 单元")
    print(f"[s1] 每类覆盖图数 {cat_img}")
    print(f"[s1] 单元数分布 {dict(Counter(r['n_units_used'] for r in rows))}")

    cfg = {
        "seed": args.seed,
        "detect_backend": "gt",
        "detection_dir": f"{args.pkg}/detection",
        "sample_csv": args.out_csv,
        "vlm": {
            "model": "models/qwen2.5-vl-3b-instruct",
            "load_4bit": True,
            "max_pixels": 702464,
            "max_new_tokens": 96,
            "do_sample": False,
        },
        "review_rate": 0.2,
        "translate_basis": "tooth_width",
        "arms": ["ctrl", "tr20", "tr30", "tr40", "sc09", "sc11", "mis_adj", "g1_nocard"],
        "out": "results/phase2/batch_50",
    }
    cfg_path = ROOT / args.out_cfg
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[s1] 写 {cfg_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
