"""构建"自然不确定性分流"基准的输入：检测器漏检的图。

单元定义（部署场景）：
  一张图在部署检测里**没有任何病灶**（卡片会写"阴性/未检出"），但 GT 里确有根尖周病灶
  → 这就是"漏检"单元：卡片不可用，系统必须决定"直接报阴性 / 交人工 / VLM 兜底读片"。

输出：
  results/phase3/triage/vlm_input.jsonl   给 code/vlm/vlm_gate.py 的输入
  results/phase3/triage/units.csv         单元清单（含 GT 牙位集合、最弱牙位框置信度）

用法：python tools/build_triage.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "results" / "phase3" / "natural_detect" / "gt" / "detection"
DEP = ROOT / "results" / "phase3" / "natural_detect" / "deploy" / "detection"
OUT = ROOT / "results" / "phase3" / "triage"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts").mkdir(exist_ok=True)
    units, rows = [], []
    for f in sorted(GT.glob("*.json")):
        gt = json.loads(f.read_text(encoding="utf-8"))
        dep = json.loads((DEP / f.name).read_text(encoding="utf-8"))
        gtl = [l for l in gt.get("lesions", []) if l.get("tooth_id")]
        if not gtl or dep.get("lesions"):
            continue  # 只取"GT 有病灶但部署没检出"的图
        teeth = dep.get("teeth", [])
        fdis = sorted({l["tooth_id"] for l in gtl})
        max_tc = max([t.get("confidence") or 0.0 for t in teeth], default=0.0)
        uid = f"{gt['image_id']}__miss"
        units.append(dict(unit_id=uid, image_id=gt["image_id"], fdi_set="|".join(fdis),
                         n_gt_lesions=len(gtl), n_teeth=len(teeth), max_tooth_conf=round(max_tc, 4)))
        rows.append({
            "task_id": uid, "group": "triage", "image_id": gt["image_id"], "lesion_id": "MISS",
            "gt_fdi": fdis[0], "gt_class": "periapical_lesion",
            "image_path": gt["image_path"],
            "card_text": "未检出明确病灶（自动检测阴性）",
            "prompt_template": str(OUT / "prompts" / "triage.txt"),
            "wrong_fdi": "", "hint_fdi": "",
            "gt_fdi_set": "|".join(fdis),
        })

    with (OUT / "vlm_input.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "units.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(units[0].keys()))
        w.writeheader()
        w.writerows(units)
    print(f"[triage] 漏检单元 {len(units)} 个（GT 病灶 {sum(u['n_gt_lesions'] for u in units)} 个）")
    print("[out]", OUT / "vlm_input.jsonl", OUT / "units.csv")


if __name__ == "__main__":
    main()
