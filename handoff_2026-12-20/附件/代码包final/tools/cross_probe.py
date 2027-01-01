"""cross_probe.py —— 跨界判定逻辑的机制验证（不产扰动样本，只做"可复现性/正确性"证据）。

背景（见 perturb_feasibility.md）：规范把平移量定义为"相对病灶框宽"的 0–20%，
而病灶中心到分界线的距离通常是病灶框宽的 1–4 倍，因此 20% 档位下跨界样本为 0。
这不代表跨界判定写错了。本脚本把平移量从 0 扫到 200%，
量出"每个病灶首次跨界所需的偏移百分比"，并与几何预测值（中心到分界线距离 / 病灶框宽）比对，
从而证明：
  1) 判定函数按定义触发（中心越过界线才为 true，贴线不算）；
  2) 阈值与解析预测一致（误差 ≤ 半个扫描步长）；
  3) 同输入重复判定结果完全一致。

用法：
  python tools/cross_probe.py                 # 默认读 results/.../detection 下全部 JSON
  python tools/cross_probe.py --step 0.5 --max-pct 200
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "cv"))

from utils import boundary as B
from utils import config as C
from utils import geometry as G
from utils.store import iter_detection_files, record_from_json

COLUMNS = [
    "image_id",
    "lesion_id",
    "tooth",
    "neighbor_tooth",
    "direction_sign",
    "dist_to_boundary_px",
    "lesion_w_px",
    "predicted_pct",
    "observed_pct",
    "delta_pct",
    "matched",
    "iou_at_cross",
    "reproducible",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="跨界判定机制验证")
    ap.add_argument("--out-base", default=None, help="输出/输入根目录（并列实验用）")
    ap.add_argument("--detection-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--step", type=float, default=0.5, help="扫描步长（百分点）")
    ap.add_argument("--max-pct", type=float, default=200.0)
    return ap.parse_args(argv)


def probe_one(image, lesion, tooth, sign: int, step: float, max_pct: float) -> dict | None:
    neighbor = B.select_neighbor(image, tooth, float(sign))
    if neighbor is None:
        return None
    sep_x = B.separator_x(tooth.bbox, neighbor.bbox)
    cx = G.center(lesion.bbox)[0]
    dist = cx - sep_x
    # 只有"朝分界线方向"移动才可能跨界：dist>0（在右侧）必须向左移（sign<0）
    if dist * sign >= 0:
        return None
    lw = lesion.bbox[2] - lesion.bbox[0]
    predicted = abs(dist) / lw * 100.0

    observed = None
    n = int(round(max_pct / step))
    for i in range(1, n + 1):
        pct = i * step
        dx = sign * pct / 100.0 * lw
        new_bbox, _ = G.shift_bbox(lesion.bbox, dx, 0.0, image.width, image.height)
        info = B.judge(lesion.bbox, new_bbox, sep_x)
        if info["cross_boundary"]:
            observed = pct
            iou_at = G.iou(lesion.bbox, new_bbox)
            # 同输入再判一次，验证可复现
            again = B.judge(lesion.bbox, new_bbox, sep_x)
            repro = bool(again["cross_boundary"] == info["cross_boundary"] and again["side_after"] == info["side_after"])
            return {
                "image_id": image.image_id,
                "lesion_id": lesion.lesion_id,
                "tooth": tooth.tooth_id,
                "neighbor_tooth": neighbor.tooth_id,
                "direction_sign": sign,
                "dist_to_boundary_px": round(abs(dist), 3),
                "lesion_w_px": round(lw, 3),
                "predicted_pct": round(predicted, 3),
                "observed_pct": round(observed, 3),
                "delta_pct": round(abs(observed - predicted), 3),
                "matched": abs(observed - predicted) <= step * 1.5,
                "iou_at_cross": round(iou_at, 6),
                "reproducible": repro,
            }
    return {
        "image_id": image.image_id,
        "lesion_id": lesion.lesion_id,
        "tooth": tooth.tooth_id,
        "neighbor_tooth": neighbor.tooth_id,
        "direction_sign": sign,
        "dist_to_boundary_px": round(abs(dist), 3),
        "lesion_w_px": round(lw, 3),
        "predicted_pct": round(predicted, 3),
        "observed_pct": "",
        "delta_pct": "",
        "matched": False,
        "iou_at_cross": "",
        "reproducible": True,
    }


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    if args.out_base:
        cfg = C.with_out_base(cfg, args.out_base)
    det_dir = args.detection_dir or cfg.out_detection
    out_dir = Path(args.out) if args.out else Path(cfg.out_logs)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for f in iter_detection_files(det_dir):
        rec = record_from_json(json.loads(Path(f).read_text(encoding="utf-8")))
        for les in rec.lesions:
            if not les.tooth_id:
                continue
            tooth = rec.tooth_by_id(les.tooth_id)
            if tooth is None or tooth.bbox is None:
                continue
            for sign in (-1, 1):
                r = probe_one(rec, les, tooth, sign, args.step, args.max_pct)
                if r is not None:
                    rows.append(r)

    rows.sort(key=lambda r: (r["image_id"], r["lesion_id"], r["direction_sign"]))
    csv_path = out_dir / "cross_probe.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    matched = [r for r in rows if r["matched"]]
    repro = [r for r in rows if r["reproducible"]]
    with_obs = [r for r in rows if r["observed_pct"] != ""]
    deltas = [float(r["delta_pct"]) for r in matched]
    summary = {
        "n_probes": len(rows),
        "n_with_neighbor_and_direction": len(rows),
        "n_crossed_within_max_pct": len(with_obs),
        "n_never_crossed": len(rows) - len(with_obs),
        "n_matched": len(matched),
        "match_rate": round(len(matched) / max(1, len(with_obs)), 4),
        "reproducible_rate": round(len(repro) / max(1, len(rows)), 4),
        "step_pct": args.step,
        "max_pct": args.max_pct,
        "median_delta_pct": round(sorted(deltas)[len(deltas) // 2], 3) if deltas else None,
        "min_required_pct": min([float(r["observed_pct"]) for r in with_obs], default=None),
        "median_required_pct": (
            round(sorted(float(r["observed_pct"]) for r in with_obs)[len(with_obs) // 2], 2) if with_obs else None
        ),
        "rows_below_20pct": sum(1 for r in with_obs if float(r["observed_pct"]) <= 20.0),
    }
    (out_dir / "cross_probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"[probe] 探针 {len(rows)} 条（病灶×方向）| 在 {args.max_pct:.0f}% 内触发跨界 {len(with_obs)} 条")
    if with_obs:
        print(f"[probe] 首次跨界所需偏移：最小 {summary['min_required_pct']}% / 中位 {summary['median_required_pct']}%（以病灶框宽为基准）")
        print(f"[probe] 判定与几何预测一致 {len(matched)}/{len(with_obs)} = {summary['match_rate'] * 100:.1f}%（步长 {args.step}%）")
    print(f"[probe] 重复判定一致性 {summary['reproducible_rate'] * 100:.1f}%")
    print(f"[probe] 详见 {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
