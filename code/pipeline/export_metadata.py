"""M2：把 batch_50 的逐条结果导出为**规范化的独立元数据表**。

背景：规范（`docs/a/JSON接口规范v1.md` §3）要求 14 个强制字段单独成表，
而 batch_50 之前只有 `metadata/result_batch_50.csv`（16 列，字段名是 B 侧习惯）。
本脚本从**原始 jsonl + 检测结果 + 臂定义**确定性重算几何字段，产出：

    results/phase2/batch_50/metadata/metadata_all.csv      14 强制列在前，扩展列在后
    results/phase2/batch_50/metadata/metadata_diff.json    与 result_batch_50.csv 的核对结果

为什么要重算而不是从 result_batch_50.csv 抄：那张表没有 bbox/edge_clip/detection_confidence，
且其中 `iou` 是"扰动后 IoU"，规范要的是 `iou_before_after`（=扰动后 IoU / 1.0）。

用法：
    python code/pipeline/export_metadata.py
    python code/pipeline/export_metadata.py --arms tr20,tr30 --limit 20
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "pipeline"))
sys.path.insert(0, str(ROOT / "code" / "cv"))

import batch_phase2 as B  # noqa: E402
import utils.geometry as G  # noqa: E402

# 规范 §3 的 14 个强制字段（顺序即输出顺序）
REQUIRED = [
    "source_image_id", "perturb_id", "perturb_type", "perturb_param",
    "bbox_original", "bbox_perturbed", "iou_before_after", "center_offset_px",
    "scale_ratio", "cross_boundary", "edge_clip", "original_tooth",
    "perturbed_tooth", "detection_confidence",
]
EXTRA = [
    "perturb_id_spec", "arm", "unit_id", "lesion_id", "gt_fdi", "wrong_fdi", "hint_fdi", "neighbor_tooth",
    "mislabel_noop", "pred_fdi", "pred_lesion", "pred_diag", "vlm_confidence", "parse_ok", "status",
    "latency_ms", "vram_peak_gb", "image_width", "image_height", "run_seed", "task_id",
]


def _fmt_box(b) -> str:
    return "[" + ",".join(f"{v:.0f}" for v in b) + "]"


def _clipped(orig, new, w, h) -> bool:
    """扰动框是否被图像边界截断：把框夹回画布后与原值比较（容差 0.5 px）。"""
    cx1, cy1 = max(0.0, min(new[0], w)), max(0.0, min(new[1], h))
    cx2, cy2 = max(0.0, min(new[2], w)), max(0.0, min(new[3], h))
    return any(abs(a - b) > 0.5 for a, b in zip((cx1, cy1, cx2, cy2), new))


def unit_index(sample_csv: Path, det_dir: Path) -> dict:
    """(image_id, lesion_id) -> (rec, lesion, tooth)。"""
    idx = {}
    for _row, rec, units in B.load_units(sample_csv, det_dir):
        teeth = {t.tooth_id: t for t in rec.teeth}
        for les in units:
            idx[(rec.image_id, les.lesion_id)] = (rec, les, teeth.get(les.tooth_id))
    return idx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="results/phase2/batch_50")
    ap.add_argument("--sample", default="data/sample_50/list.csv")
    ap.add_argument("--det", default="results/phase1/cv_output_dentex_wide/detection")
    ap.add_argument("--arms", default="", help="逗号分隔；默认全部")
    ap.add_argument("--limit", type=int, default=0, help="只导前 N 行（调试用）")
    ap.add_argument("--seed", type=int, default=42, help="写入 run_seed 列，便于追溯")
    args = ap.parse_args(argv)

    batch, det = ROOT / args.batch, ROOT / args.det
    idx = unit_index(ROOT / args.sample, det)
    arms = [a for a in (args.arms.split(",") if args.arms else []) if a]

    rows, missing, skipped = [], 0, 0
    for f in sorted((batch / "vlm_output").glob("*.jsonl")):
        arm = f.stem
        if arms and arm not in arms:
            continue
        for line in f.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["image_id"], r["unit_id"])
            if key not in idx:
                missing += 1
                continue
            rec, les, tooth = idx[key]
            ptype, param, new_box, cross, iou, offset, sign, neighbor = B.arm_geometry(arm, rec, les, tooth)

            # 文本错配臂：图与框都不变，只改卡里的牙位
            if arm == "mis_adj":
                wrong = B.adjacent_fdi(rec, tooth) if tooth else None
                ptype, param = "mislabel", 1
                rows.append({
                    "source_image_id": rec.image_id,
                    "perturb_id": f"{rec.image_id}_{les.lesion_id}_mislabel_{param:02d}",
                    "perturb_id_spec": f"{rec.image_id}_mislabel_{param:02d}",
                    "perturb_type": ptype, "perturb_param": param,
                    "bbox_original": _fmt_box(les.bbox), "bbox_perturbed": _fmt_box(les.bbox),
                    "iou_before_after": "1.0000", "center_offset_px": "0.0",
                    "scale_ratio": "1.0", "cross_boundary": "n/a", "edge_clip": "false",
                    "original_tooth": tooth.tooth_id if tooth else "",
                    # 裁剪图里只有一颗牙时 adjacent_fdi 返回 None → 卡其实没被改，属于空操作
                    "perturbed_tooth": (wrong or (tooth.tooth_id if tooth else "")),
                    "detection_confidence": f"{les.confidence:.4f}",
                })
            else:
                if ptype == "translate":
                    ratio = "1.0"
                elif ptype == "scale":
                    ratio = f"{param / 100:.2f}"
                else:
                    ratio = "1.0"
                rows.append({
                    "source_image_id": rec.image_id,
                    "perturb_id": f"{rec.image_id}_{les.lesion_id}_{ptype}_{param:02d}",
                    "perturb_id_spec": f"{rec.image_id}_{ptype}_{param:02d}",
                    "perturb_type": ptype, "perturb_param": param,
                    "bbox_original": _fmt_box(les.bbox), "bbox_perturbed": _fmt_box(new_box),
                    "iou_before_after": f"{iou:.4f}",
                    "center_offset_px": f"{offset:.1f}",
                    "scale_ratio": ratio,
                    "cross_boundary": ("n/a" if ptype != "translate" else str(bool(cross)).lower()),
                    "edge_clip": str(_clipped(les.bbox, new_box, rec.width, rec.height)).lower(),
                    "original_tooth": tooth.tooth_id if tooth else "",
                    "perturbed_tooth": tooth.tooth_id if tooth else "",
                    "detection_confidence": f"{les.confidence:.4f}",
                })
            row = rows[-1]
            if row["perturb_type"] == "none":
                row["perturb_id"] = f"{rec.image_id}_{les.lesion_id}_{arm}_00"
            row.update({
                "arm": arm, "unit_id": r["unit_id"], "lesion_id": les.lesion_id,
                "gt_fdi": r.get("gt_fdi") or "", "wrong_fdi": r.get("wrong_fdi") or "",
                "hint_fdi": r.get("hint_fdi") or "",
                "neighbor_tooth": neighbor or "",
                "mislabel_noop": str(row["perturb_type"] == "mislabel"
                                     and row["perturbed_tooth"] == row["original_tooth"]).lower(),
                "pred_fdi": r.get("pred_fdi") or "", "pred_lesion": r.get("pred_lesion") or "",
                "pred_diag": r.get("pred_diag") or "", "vlm_confidence": r.get("confidence"),
                "parse_ok": r.get("parse_ok"), "status": r.get("status"),
                "latency_ms": r.get("latency_ms"), "vram_peak_gb": r.get("vram_peak_gb"),
                "image_width": rec.width, "image_height": rec.height,
                "run_seed": args.seed, "task_id": r.get("task_id"),
            })
            if args.limit and len(rows) >= args.limit:
                break
        if args.limit and len(rows) >= args.limit:
            break

    out = batch / "metadata" / "metadata_all.csv"
    cols = REQUIRED + EXTRA
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # ---- 自检：空值、唯一性、与旧表行数
    empty = sum(1 for r in rows for c in REQUIRED if str(r.get(c, "")).strip() == "")
    na = sum(1 for r in rows for c in REQUIRED if str(r.get(c, "")).strip() == "n/a")
    dup = len(rows) - len({r["perturb_id"] for r in rows})
    by_type = {}
    for r in rows:
        by_type[r["perturb_type"]] = by_type.get(r["perturb_type"], 0) + 1
    old = batch / "metadata" / "result_batch_50.csv"
    rep = {
        "rows": len(rows), "required_empty_cells": empty, "required_na_cells": na, "dup_perturb_id": dup,
        "by_type": by_type, "units_missing_from_index": missing,
        "ctrl_without_perturbation": sum(1 for r in rows if r["perturb_type"] == "none"),
        "old_table_rows": sum(1 for _ in old.open(encoding="utf-8-sig")) - 1 if old.exists() else None,
        "cross_true": sum(1 for r in rows if r["cross_boundary"] == "true"),
    }
    (batch / "metadata" / "metadata_diff.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print(f"[meta] -> {out.relative_to(ROOT)}（{len(rows)} 行 × {len(cols)} 列）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
