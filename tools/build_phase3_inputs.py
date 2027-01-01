"""3.1 全量扰动生产：不调 VLM，只出病灶卡 + 扰动元数据 + 推理任务列表。

设计要点（与 `docs/PLAN_week3.md` §4 一致）：
- 几何/跨界/配对**全部复用** `code/pipeline/batch_phase2.py` 的 `arm_geometry`，
  保证 3.1 写下的元数据与 3.2 实际推理时逐字段相同（同一份代码路径）。
- 检测结果按清单**过滤病灶类别**（H1 只留 `periapical_lesion`），并写到 out/detection/，
  3.2 直接对这个目录跑 `batch_phase2.py`。
- `perturb_id` 沿用阶段 2 格式并加 `lesion_id`：`{image_id}_{lesion_id}_{type}_{param:02d}`；
  `ctrl` 这类无扰动行用 `{image_id}_{lesion_id}_none_00`。
- `cross_boundary` 只有平移臂有 true/false，其余写 `n/a`（与阶段 2 元数据表同一约定）。

用法：
    python tools/build_phase3_inputs.py --config code/pipeline/config_h1.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))
sys.path.insert(0, str(ROOT / "code" / "vlm"))
sys.path.insert(0, str(ROOT / "code" / "pipeline"))
sys.path.insert(0, str(ROOT))

import batch_phase2 as BP  # noqa: E402
import lesion_card as LC  # noqa: E402
from utils.store import load_json, record_from_json  # noqa: E402

LESION_ALIASES = {
    "periapical_lesion": "periapical_lesion", "periapical_radiolucency": "periapical_lesion",
    "periapical": "periapical_lesion", "caries": "caries", "deep_caries": "deep_caries",
    "impacted_tooth": "impacted_tooth",
}
FIELDS = [
    # 规范 14 列（顺序固定）
    "source_image_id", "perturb_id", "perturb_type", "perturb_param",
    "bbox_original", "bbox_perturbed", "iou_before_after", "center_offset_px",
    "scale_ratio", "cross_boundary", "edge_clip", "original_tooth", "perturbed_tooth",
    "detection_confidence",
    # 扩展列
    "arm", "unit_id", "lesion_id", "lesion_type", "wrong_fdi", "hint_fdi", "neighbor",
    "sign", "image_width", "image_height", "mask_src", "prompt_hash",
]


def _fmt(b) -> str:
    return "[" + ", ".join(f"{float(v):.2f}" for v in b) + "]"


def _pid(image_id: str, lesion_id: str, ptype: str, param: int) -> str:
    return f"{image_id}_{lesion_id}_{ptype}_{int(param):02d}"


def load_items(list_csv: Path, det_dir: Path, allowed: set[str], cap: int):
    rows = list(csv.DictReader(list_csv.open(encoding="utf-8-sig")))
    out = []
    for r in rows:
        src = det_dir / f"{r['image_id']}.json"
        if not src.is_file():
            print(f"[warn] 缺检测 {src.name}，跳过")
            continue
        rec = record_from_json(load_json(src))
        kept = []
        for les in rec.lesions:
            cat = LESION_ALIASES.get(str(getattr(les, "category", "") or "").lower())
            if cat in allowed and les.tooth_id:
                if cat != getattr(les, "category", None):
                    try:
                        les.category = cat
                    except Exception:
                        pass
                kept.append(les)
        kept.sort(key=lambda x: x.lesion_id)
        n = int(r["n_units_used"])
        kept = kept[: min(n, cap)]
        out.append((r, rec, kept))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit-images", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    out = ROOT / cfg["out"]
    det_src = ROOT / cfg["detection_dir"]
    allowed = set(cfg.get("lesion_classes", ["periapical_lesion"]))
    cap = int(cfg.get("cap_per_image", 2))
    arms = cfg["arms"]

    items = load_items(ROOT / cfg["sample_csv"], det_src, allowed, cap)
    if args.limit_images:
        items = items[: args.limit_images]

    for sub in ("detection", "lesions_cards", "metadata", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    tpl_card = (ROOT / "results/phase2/inputs/prompts/E3.txt").read_text(encoding="utf-8")
    tpl_nocard = (ROOT / "results/phase1/abc_gate/prompts/B1.txt").read_text(encoding="utf-8")
    h_card = hashlib.sha1(tpl_card.encode("utf-8")).hexdigest()[:12]
    h_nocard = hashlib.sha1(tpl_nocard.encode("utf-8")).hexdigest()[:12]

    meta_rows, task_rows, skipped = [], [], []
    dist = collections.Counter()
    clip = 0
    cross_by_arm = collections.Counter()

    for r, rec, units in items:
        iid = rec.image_id
        # 过滤后的检测 JSON（3.2 直接用这个目录）
        payload = json.loads((det_src / f"{iid}.json").read_text(encoding="utf-8-sig"))
        keep_ids = {u.lesion_id for u in units}
        payload["lesions"] = [l for l in payload.get("lesions", []) if str(l.get("lesion_id")) in keep_ids]
        (out / "detection" / f"{iid}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        for arm in arms:
            for les in units:
                tooth = rec.tooth_by_id(les.tooth_id)
                if tooth is None:
                    continue
                ptype, param, box, cross, iou, offset, sign, nb_id, clipped = BP.arm_geometry(arm, rec, les, tooth)
                if arm.startswith("tr") and ptype == "none":  # 同牙弓无邻牙 -> 该臂无分界线，跳过并记账
                    skipped.append({"image_id": iid, "lesion_id": les.lesion_id, "arm": arm,
                                    "reason": "no_same_arch_neighbor"})
                    continue
                card = LC.build_card(rec, les)
                card_text = LC.render_card(card)
                wrong = None
                if arm in ("mis_adj", "mis_gap"):
                    wrong = BP.adjacent_fdi(rec, tooth, 1 if arm == "mis_adj" else 2)
                    if wrong is None:
                        wrong = BP.adjacent_fdi(rec, tooth, 1)
                    card = LC.build_card(rec, les, tooth_override=wrong)
                    card_text = LC.render_card(card)
                src_img = ROOT / rec.path if not Path(rec.path).is_absolute() else Path(rec.path)
                if arm == "g1_nocard":
                    img = src_img
                    prompt = tpl_nocard.replace("{CARD}", card_text)
                    ph = h_nocard
                else:
                    img = ROOT / cfg["out"] / "overlays" / f"{iid}__{les.lesion_id}__{arm}.jpg"
                    if not img.exists():
                        BP.draw_overlay(src_img, img, rec,
                                        tuple(les.bbox) if arm in ("mis_adj", "mis_gap") else box)
                    prompt = tpl_card.replace("{CARD}", card_text)
                    ph = h_card

                pid = _pid(iid, les.lesion_id, ptype, param)
                card_dir = out / "lesions_cards"
                card_dir.mkdir(parents=True, exist_ok=True)
                (card_dir / f"{pid}.txt").write_text(
                    card_text if arm != "g1_nocard" else "(no card: ablation arm G1)", encoding="utf-8")
                row = {
                    "source_image_id": iid, "perturb_id": pid,
                    "perturb_type": ptype, "perturb_param": param,
                    "bbox_original": _fmt(les.bbox), "bbox_perturbed": _fmt(box),
                    "iou_before_after": round(float(iou), 4),
                    "center_offset_px": round(float(offset), 1),
                    "scale_ratio": BP.SCALE_RATIO.get(arm, 1.0),
                    "cross_boundary": ("n/a" if ptype != "translate" else str(bool(cross)).lower()),
                    "edge_clip": str(bool(clipped)).lower(),
                    "original_tooth": les.tooth_id, "perturbed_tooth": (wrong or les.tooth_id),
                    "detection_confidence": round(float(getattr(les, "confidence", 1.0) or 1.0), 4),
                    "arm": arm, "unit_id": f"{iid}__{les.lesion_id}", "lesion_id": les.lesion_id,
                    "lesion_type": str(getattr(les, "category", "")),
                    "wrong_fdi": wrong or "", "hint_fdi": wrong or les.tooth_id,
                    "neighbor": nb_id or "", "sign": sign,
                    "image_width": rec.width, "image_height": rec.height,
                    "mask_src": ("none" if arm == "g1_nocard" else
                                 ("lesion" if arm in ("mis_adj", "mis_gap") else "perturbed")),
                    "prompt_hash": ph,
                }
                meta_rows.append(row)
                task_rows.append({
                    "perturb_id": pid, "task_id": f"{iid}__{les.lesion_id}__{arm}",
                    "image_path": str(img.relative_to(ROOT)) if str(img).startswith(str(ROOT)) else str(img),
                    "card_text": card_text, "perturb_type": ptype, "arm": arm,
                    "source_image_id": iid, "prompt_hash": ph,
                })
                dist[(arm, ptype, param)] += 1
                clip += int(bool(clipped))
                if ptype == "translate":
                    cross_by_arm[(arm, str(bool(cross)).lower())] += 1

    mp = out / "full_perturb_metadata.csv"
    with mp.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(meta_rows)
    tp = out / "inference_task_list.csv"
    with tp.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(task_rows[0].keys()) if task_rows else ["perturb_id"])
        w.writeheader()
        w.writerows(task_rows)

    dstat = out / "perturb_distribution.csv"
    with dstat.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "perturb_type", "perturb_param", "n", "share"])
        tot = max(1, len(meta_rows))
        for (arm, ptype, param), n in sorted(dist.items()):
            w.writerow([arm, ptype, param, n, round(n / tot, 4)])

    rep = {
        "config": args.config, "out": cfg["out"],
        "images": len(items), "units": sum(len(u) for _, _, u in items),
        "arms": arms, "rows": len(meta_rows), "edge_clip_rows": clip,
        "cross_by_arm": {f"{a}:{c}": n for (a, c), n in sorted(cross_by_arm.items())},
        "prompt_hash_card": h_card, "prompt_hash_nocard": h_nocard,
        "by_arm": dict(collections.Counter(r["arm"] for r in meta_rows)),
        "skipped_no_neighbor": len(skipped),
        "skipped_by_arm": dict(collections.Counter(x["arm"] for x in skipped)),
    }
    (out / "metadata" / "build_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[3.1] {len(items)} 图 / {rep['units']} 单元 / {len(arms)} 臂 -> {len(meta_rows)} 条")
    if skipped:
        sk = out / "skipped_units.csv"
        with sk.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["image_id", "lesion_id", "arm", "reason"])
            w.writeheader()
            w.writerows(skipped)
    print(f"[3.1] 跨界 {rep['cross_by_arm']}  越界裁剪 {clip} 条  跳过(无同牙弓邻牙) {len(skipped)} 条")
    print(f"[3.1] -> {mp.name} / {tp.name} / perturb_distribution.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
