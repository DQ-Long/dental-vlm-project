"""perturb_translate.py —— 平移扰动生成（5 档 x 3 方向）。

档位：默认 0/5/10/15/20% 相对**病灶框宽度**（`translate.basis: lesion_width`）；
也可设为 `tooth_width`，此时相对**归属牙位框宽度**（方案②，用于放大物理位移以跨过分界线）。
方向：水平 / 垂直 / 斜向 45°。
每档自动记录 IoU、中心点像素偏移、越界截断；水平与斜向（含水平分量）额外判定跨界。

编号：perturb_param = 方向序号*档位数 + 档位序号 + 1（horizontal 01-05、vertical 06-10、diagonal 11-15）。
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

PTYPE = "translate"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="平移扰动生成")
    ap.add_argument("--detection-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--perturb-config", default=None)
    ap.add_argument("--levels", default=None, help="覆盖档位，如 0,5,10,15,20")
    ap.add_argument("--basis", default=None, choices=["lesion_width", "tooth_width"],
                    help="位移基准：lesion_width(默认) 或 tooth_width(方案②)")
    ap.add_argument("--bidirectional", action="store_true",
                    help="水平/斜向同时生成镜像方向（参数编号 16-30，用于另一侧分界线）")
    ap.add_argument("--directions", default=None, help="覆盖方向，如 horizontal,vertical,diagonal_45")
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

    tcfg = pcfg.get("translate", {})
    basis = args.basis or tcfg.get("basis", "lesion_width")
    if basis not in ("lesion_width", "tooth_width"):
        raise SystemExit(f"未知位移基准: {basis}")
    if args.levels:
        levels = [float(x) for x in args.levels.split(",")]
    else:
        by_basis = tcfg.get("levels_pct_by_basis") or {}
        src = by_basis.get(basis) or tcfg.get("levels_pct", [0, 5, 10, 15, 20])
        levels = [float(x) for x in src]
    directions = list(args.directions.split(",")) if args.directions else list(
        tcfg.get("directions", ["horizontal", "vertical", "diagonal_45"])
    )
    for d in directions:
        if d not in ("horizontal", "vertical", "diagonal_45"):
            raise SystemExit(f"未知方向: {d}")

    bidirectional = bool(args.bidirectional or tcfg.get("bidirectional", False))
    base_params = len(directions) * len(levels)   # 镜像方向的编号偏移（16 起）

    files = iter_detection_files(str(det_dir), limit=args.limit)
    if args.image_ids:
        want = {s.strip() for s in args.image_ids.split(",") if s.strip()}
        files = [f for f in files if f.stem in want]
    if not files:
        print(f"[translate] 未找到检测结果: {det_dir}")
        return 2

    rows: list[dict] = []
    skipped = 0
    basis_fallback = 0
    per_cell: dict[tuple[str, float], dict[str, int]] = {}
    for f in files:
        rec = record_from_json(load_json(f))
        skipped += len(rec.lesions) - len(eligible_lesions(rec))
        for les in eligible_lesions(rec):
            lw = G.width(les.bbox)
            tooth = rec.tooth_by_id(les.tooth_id)
            if basis == "tooth_width" and tooth is not None and tooth.bbox is not None:
                shift_w = G.width(tooth.bbox)
            else:
                shift_w = lw
                if basis == "tooth_width":
                    basis_fallback += 1
            for di, direction in enumerate(directions):
                signs = (1, -1) if (bidirectional and direction != "vertical") else (1,)
                for li, level in enumerate(levels):
                    dx0, dy0 = G.offset_vector(direction, level, shift_w)
                    for sign in signs:
                        if sign < 0 and abs(level) < 1e-9:
                            continue          # 0% 档不生成镜像，避免重复行
                        dx, dy = dx0 * sign, dy0 * sign
                        new_bbox, clipped = G.shift_bbox(les.bbox, dx, dy, rec.width, rec.height)
                        param = di * len(levels) + li + 1 + (0 if sign > 0 else base_params)
                        res = finalize(
                            rec,
                            les,
                            PTYPE,
                            param,
                            new_bbox,
                            direction=direction,
                            offset_pct=level,
                            scale_ratio=1.0,
                            dx=dx,
                            clip_sides=clipped,
                            out_dir=str(out_dir),
                            seed=cfg.seed,
                            basis=basis,
                            sign=sign,
                        )
                        rows.append(res["row"])
                        cell = per_cell.setdefault(
                            (direction, sign, level), {"true": 0, "false": 0, "n/a": 0, "edge_clip": 0}
                        )
                        cell[res["row"]["cross_boundary"]] += 1
                        if res["row"]["edge_clip"] == "true":
                            cell["edge_clip"] += 1

    if not rows:
        print("[translate] 没有可扰动的病灶（可能全部 uncertain）")
        return 2

    csv_path = M.write_csv(rows, out_dir / f"metadata_{PTYPE}.csv")
    with open(out_dir / f"{PTYPE}_summary.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["direction", "sign", "offset_pct", "samples", "cross_true", "cross_false", "cross_na", "edge_clip"])
        for (d, sg, lv) in sorted(per_cell, key=lambda x: (directions.index(x[0]), x[1], x[2])):
            c = per_cell[(d, sg, lv)]
            w.writerow([d, sg, f"{lv:g}", c["true"] + c["false"] + c["n/a"],
                        c["true"], c["false"], c["n/a"], c["edge_clip"]])

    total = len(rows)
    n_true = sum(1 for r in rows if r["cross_boundary"] == "true")
    n_false = sum(1 for r in rows if r["cross_boundary"] == "false")
    n_na = sum(1 for r in rows if r["cross_boundary"] == "n/a")
    n_clip = sum(1 for r in rows if r["edge_clip"] == "true")
    print(f"[translate] 生成 {total} 条（跳过 uncertain 病灶 {skipped} 个；基准={basis}；双向={bidirectional}）-> {csv_path}")
    print(f"[translate] 跨界 true={n_true} false={n_false} n/a={n_na}；越界截断 {n_clip} 条"
          + (f"；基准回退 {basis_fallback} 例（缺牙位框）" if basis_fallback else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
