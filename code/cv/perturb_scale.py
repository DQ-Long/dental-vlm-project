"""perturb_scale.py —— 缩放扰动生成（0.8/0.9/1.0/1.1/1.2，绕病灶框中心）。

记录缩放前后面积比、IoU 变化；越界自动截断并标 edge_clip。
按提示词 3.4：缩放不计算 cross_boundary（元数据中记 n/a）。
编号：perturb_param = 比例序号 + 1（0.8 -> 01 ... 1.2 -> 05）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import config as C
from utils import geometry as G
from utils import metadata as M
from utils.perturb_common import eligible_lesions, finalize
from utils.store import iter_detection_files, load_json, record_from_json

PTYPE = "scale"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="缩放扰动生成")
    ap.add_argument("--detection-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--perturb-config", default=None)
    ap.add_argument("--ratios", default=None, help="覆盖比例，如 0.8,0.9,1.0,1.1,1.2")
    ap.add_argument("--image-ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    pcfg = C.load_perturb(args.perturb_config)
    C.set_seed(cfg.seed)
    C.ensure_dirs(cfg)
    det_dir = Path(args.detection_dir or cfg.out_detection)
    out_dir = Path(args.out or cfg.out_perturb)
    out_dir.mkdir(parents=True, exist_ok=True)

    ratios = [
        float(x) for x in (args.ratios.split(",") if args.ratios else pcfg.get("scale", {}).get("ratios", [0.8, 0.9, 1.0, 1.1, 1.2]))
    ]

    files = iter_detection_files(str(det_dir), limit=args.limit)
    if args.image_ids:
        want = {s.strip() for s in args.image_ids.split(",") if s.strip()}
        files = [f for f in files if f.stem in want]
    if not files:
        print(f"[scale] 未找到检测结果: {det_dir}")
        return 2

    rows: list[dict] = []
    skipped = 0
    per_ratio: dict[float, list[dict]] = {}
    for f in files:
        rec = record_from_json(load_json(f))
        skipped += len(rec.lesions) - len(eligible_lesions(rec))
        for les in eligible_lesions(rec):
            for ri, ratio in enumerate(ratios):
                new_bbox, clipped = G.scale_bbox_about_center(les.bbox, ratio, rec.width, rec.height)
                res = finalize(
                    rec,
                    les,
                    PTYPE,
                    ri + 1,
                    new_bbox,
                    scale_ratio=ratio,
                    clip_sides=clipped,
                    out_dir=str(out_dir),
                    seed=cfg.seed,
                )
                rows.append(res["row"])
                per_ratio.setdefault(ratio, []).append(res["row"])

    if not rows:
        print("[scale] 没有可扰动的病灶")
        return 2

    csv_path = M.write_csv(rows, out_dir / f"metadata_{PTYPE}.csv")
    with open(out_dir / f"{PTYPE}_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["scale_ratio", "samples", "mean_iou", "mean_area_ratio", "mean_center_offset_px", "edge_clip"])
        for ratio in sorted(per_ratio):
            rs = per_ratio[ratio]
            n = len(rs)
            w.writerow(
                [
                    f"{ratio:g}",
                    n,
                    f"{sum(float(r['iou_before_after']) for r in rs) / n:.4f}",
                    f"{sum(float(r['area_ratio']) for r in rs) / n:.4f}",
                    f"{sum(float(r['center_offset_px']) for r in rs) / n:.4f}",
                    sum(1 for r in rs if r["edge_clip"] == "true"),
                ]
            )

    n_clip = sum(1 for r in rows if r["edge_clip"] == "true")
    print(f"[scale] 生成 {len(rows)} 条（跳过 uncertain 病灶 {skipped} 个）-> {csv_path}")
    print(f"[scale] 越界截断 {n_clip} 条；跨界字段按规范全部为 n/a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
