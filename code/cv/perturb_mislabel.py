"""perturb_mislabel.py —— 文本牙位错配扰动（不改图像、不改框坐标）。

轻度（param=01）：替换为同象限 FDI 相邻牙（如 36 -> 37 / 36 -> 35）。
重度（param=02）：替换为跨象限牙位，或同象限间隔 >= 2 个牙位的牙（如 36 -> 46）。

同时输出"扰动后的病灶卡文本 + JSON"（card_json / card_text 字段），
供下游 VLM 直接读取错配后的输入。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesion_card import build_card, render_card
from utils import config as C
from utils import geometry as G
from utils import metadata as M
from utils import toothfdi as F
from utils.perturb_common import eligible_lesions, finalize
from utils.store import iter_detection_files, load_json, record_from_json

PTYPE = "mislabel"
PARAM_MILD = 1
PARAM_SEVERE = 2


def pick_mild(image, lesion, tooth_id: str) -> str | None:
    """同象限 FDI 相邻牙中取水平最近者（确定性：距离同则按牙位号升序）。"""
    present = {t.tooth_id for t in image.teeth}
    cands = F.present_neighbors(tooth_id, present)
    if not cands:
        return None
    lcx = G.center(lesion.bbox)[0]

    def key(cid):
        obj = image.tooth_by_id(cid)
        return (abs(G.center(obj.bbox)[0] - lcx), cid)

    return sorted(cands, key=key)[0]


def pick_severe(image, lesion, tooth_id: str) -> str | None:
    """优先跨中线镜像牙（36->46）；否则同象限间隔>=2；再否则任一跨象限牙。"""
    present = {t.tooth_id for t in image.teeth}
    mirror = F.mirror_across_midline(tooth_id)
    if mirror and mirror in present:
        return mirror
    q = F.quadrant(tooth_id)
    same_q_far = sorted(
        [
            t
            for t in present
            if F.quadrant(t) == q and F.position_gap(tooth_id, t) >= 2 and t != tooth_id
        ],
        key=lambda t: (F.position_gap(tooth_id, t), t),
    )
    if same_q_far:
        return same_q_far[0]
    lcx = G.center(lesion.bbox)[0]
    cross_q = sorted(
        [t for t in present if F.quadrant(t) != q],
        key=lambda t: (abs(G.center(image.tooth_by_id(t).bbox)[0] - lcx), t),
    )
    return cross_q[0] if cross_q else None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="文本牙位错配扰动")
    ap.add_argument("--detection-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--image-ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    C.set_seed(cfg.seed)
    C.ensure_dirs(cfg)
    det_dir = Path(args.detection_dir or cfg.out_detection)
    out_dir = Path(args.out or cfg.out_perturb)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = iter_detection_files(str(det_dir), limit=args.limit)
    if args.image_ids:
        want = {s.strip() for s in args.image_ids.split(",") if s.strip()}
        files = [f for f in files if f.stem in want]
    if not files:
        print(f"[mislabel] 未找到检测结果: {det_dir}")
        return 2

    rows: list[dict] = []
    skipped: list[dict] = []
    counts = {"mild": 0, "severe": 0}
    for f in files:
        rec = record_from_json(load_json(f))
        for les in rec.lesions:
            if not les.tooth_id:
                skipped.append({"image_id": rec.image_id, "lesion_id": les.lesion_id, "reason": "uncertain 无 FDI"})
                continue
            for kind, param, picker in (
                ("mild", PARAM_MILD, pick_mild),
                ("severe", PARAM_SEVERE, pick_severe),
            ):
                target = picker(rec, les, les.tooth_id)
                if not target:
                    skipped.append(
                        {
                            "image_id": rec.image_id,
                            "lesion_id": les.lesion_id,
                            "reason": f"{kind} 无可替换牙位（原 {les.tooth_id}）",
                        }
                    )
                    continue
                sec = F.mislabel_severity(les.tooth_id, target)
                card = build_card(rec, les, tooth_override=target)
                res = finalize(
                    rec,
                    les,
                    PTYPE,
                    param,
                    les.bbox,                     # 不改框
                    scale_ratio=1.0,
                    perturbed_tooth=target,
                    mislabel_type=kind,
                    out_dir=str(out_dir),
                    seed=cfg.seed,
                    extra={"card_json": card, "card_text": render_card(card)},
                )
                res["row"]["mislabel_type"] = kind
                rows.append(res["row"])
                counts[kind] += 1
                if sec != kind:
                    skipped.append(
                        {
                            "image_id": rec.image_id,
                            "lesion_id": les.lesion_id,
                            "reason": f"严重度自检不符: 期望{kind} 实际{sec} ({les.tooth_id}->{target})",
                            "level": "warn",
                        }
                    )

    if not rows:
        print("[mislabel] 没有可错配的病灶")
        return 2

    csv_path = M.write_csv(rows, out_dir / f"metadata_{PTYPE}.csv")
    with open(out_dir / f"{PTYPE}_pairs.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["image_id", "lesion_id", "mislabel_type", "original_tooth", "perturbed_tooth", "fdi_delta"])
        for r in sorted(rows, key=lambda x: (x["source_image_id"], x["lesion_id"], x["perturb_param"])):
            try:
                delta = f"{F.position_gap(r['original_tooth'], r['perturbed_tooth'])}"
                if F.quadrant(r["original_tooth"]) != F.quadrant(r["perturbed_tooth"]):
                    delta = "cross_quadrant"
            except Exception:
                delta = "n/a"
            w.writerow(
                [r["source_image_id"], r["lesion_id"], r["mislabel_type"], r["original_tooth"], r["perturbed_tooth"], delta]
            )

    if skipped:
        import json as _j

        with open(out_dir / f"{PTYPE}_skipped.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for s in skipped:
                fh.write(_j.dumps(s, ensure_ascii=False) + "\n")

    print(f"[mislabel] 生成 {len(rows)} 条（轻度 {counts['mild']} / 重度 {counts['severe']}；跳过 {len(skipped)} 条）-> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
