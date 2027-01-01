"""3.1 产物审计：字段完整性 + 跨界/几何独立复算 + 任务列表一致性。

刻意**不复用** `batch_phase2.arm_geometry`，而是按定义独立重算：
- 跨界：存在另一颗牙，其与归属牙的"间隙中线"sep_x 落在原中心与扰动后中心之间
  （sep_x = 归属牙右边界与右侧邻牙左边界的中点；左侧同理）。
- IoU / 中心偏移 / 尺寸比：本地实现，与产出侧的实现互为对照。

用法：
    python tools/audit_phase3.py --run results/phase3/perturbations_full \
        --detection results/phase3/perturbations_full/detection \
        --report results/phase3/audit_3_1.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))
sys.path.insert(0, str(ROOT))

REQ = ["source_image_id", "perturb_id", "perturb_type", "perturb_param",
       "bbox_original", "bbox_perturbed", "iou_before_after", "center_offset_px",
       "scale_ratio", "cross_boundary", "edge_clip", "original_tooth",
       "perturbed_tooth", "detection_confidence"]
PID_RE = re.compile(r"^[A-Za-z0-9]+_\d+_L\d+_(none|translate|scale|text_mismatch)_\d{2}$")


def parse_box(s: str):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", s)]


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def cx(b):
    return (b[0] + b[2]) / 2.0


def seps(tooths):
    """所有相邻牙的间隙中线 x（按 x 排序后相邻两两取中点）。"""
    ss = []
    for i in range(len(tooths) - 1):
        a, b = tooths[i], tooths[i + 1]
        ss.append((a["tooth_id"], b["tooth_id"], (a["bbox"][2] + b["bbox"][0]) / 2.0))
    return ss


def _cy(b):
    return (b[1] + b[3]) / 2.0


def _same_arch(a, b) -> bool:
    h = min(a["bbox"][3] - a["bbox"][1], b["bbox"][3] - b["bbox"][1])
    ov = min(a["bbox"][3], b["bbox"][3]) - max(a["bbox"][1], b["bbox"][1])
    return ov >= 0.3 * max(1.0, h)


def crossed(tooth_boxes, tooth_id: str, orig_cx: float, new_cx: float) -> bool:
    """独立复算：朝位移方向、同牙弓、间隙中线最近的那颗邻牙的分界线是否被跨过。"""
    if abs(new_cx - orig_cx) < 1e-6:
        return False
    T = next((t for t in tooth_boxes if t["tooth_id"] == tooth_id), None)
    if T is None:
        return False
    sign = 1 if new_cx > orig_cx else -1
    best = None
    cxt = cx(T["bbox"])
    for o in tooth_boxes:
        if o["tooth_id"] == tooth_id or not _same_arch(T, o):
            continue
        if (cx(o["bbox"]) - cxt) * sign <= 0:
            continue
        tb, ob = T["bbox"], o["bbox"]
        if cx(ob) > cxt:
            sep = (tb[2] + ob[0]) / 2.0 if tb[2] <= ob[0] else (cxt + cx(ob)) / 2.0
        else:
            sep = (ob[2] + tb[0]) / 2.0 if ob[2] <= tb[0] else (cxt + cx(ob)) / 2.0
        d = abs(sep - cxt)
        if best is None or d < best[0]:
            best = (d, sep)
    if best is None:
        return False
    sep = best[1]
    return (orig_cx - sep) * (new_cx - sep) < 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="build_phase3_inputs 的 out 目录")
    ap.add_argument("--detection", default="", help="默认用 run/detection")
    ap.add_argument("--report", default="")
    args = ap.parse_args(argv)

    run = ROOT / args.run
    det_dir = ROOT / (args.detection or f"{args.run}/detection")
    rows = list(csv.DictReader((run / "full_perturb_metadata.csv").open(encoding="utf-8-sig")))
    tasks = list(csv.DictReader((run / "inference_task_list.csv").open(encoding="utf-8-sig")))

    rep = {"run": args.run, "rows": len(rows), "tasks": len(tasks), "errors": []}
    err = rep["errors"]

    # 1) 字段
    cols = list(rows[0].keys()) if rows else []
    missing = [c for c in REQ if c not in cols]
    if missing:
        err.append(f"缺少规范字段 {missing}")
    empty = collections.Counter()
    for r in rows:
        for c in REQ:
            if str(r.get(c, "")).strip() == "":
                empty[c] += 1
    rep["empty_by_field"] = {k: v for k, v in empty.items() if v}

    # 2) perturb_id 唯一 + 格式
    ids = [r["perturb_id"] for r in rows]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    rep["unique_perturb_id"] = len(set(ids)) == len(ids)
    if dup:
        err.append(f"perturb_id 重复 {len(dup)} 个，例 {dup[:3]}")
    bad = [i for i in ids if not PID_RE.match(i)]
    if bad:
        err.append(f"perturb_id 格式不符 {len(bad)} 个，例 {bad[:3]}")

    # 3) 几何独立复算
    cache = {}
    iou_bad, off_bad, cross_bad, clip_bad = [], [], [], []
    cross_stat = collections.Counter()
    for r in rows:
        iid = r["source_image_id"]
        if iid not in cache:
            p = det_dir / f"{iid}.json"
            rec = json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {}
            cache[iid] = rec
        rec = cache[iid]
        teeth = [{"tooth_id": t["tooth_id"], "bbox": [float(v) for v in t["bbox"]]}
                 for t in rec.get("teeth", [])]
        teeth.sort(key=lambda t: t["bbox"][0])
        a, b = parse_box(r["bbox_original"]), parse_box(r["bbox_perturbed"])
        if abs(iou(a, b) - float(r["iou_before_after"])) > 5e-3:
            iou_bad.append(r["perturb_id"])
        d = math.hypot(cx(b) - cx(a), (b[1] + b[3]) / 2 - (a[1] + a[3]) / 2)
        if abs(d - float(r["center_offset_px"])) > 0.5 * max(1.0, d):  # 允许 0.5px 或 50%
            off_bad.append((r["perturb_id"], round(d, 1), r["center_offset_px"]))
        if r["perturb_type"] == "translate":
            c = crossed(teeth, r["original_tooth"], cx(a), cx(b))
            cross_stat[(r["perturb_param"], str(c), r["cross_boundary"])] += 1
            if str(c).lower() != r["cross_boundary"].lower():
                cross_bad.append((r["perturb_id"], str(c).lower(), r["cross_boundary"]))
        elif r["cross_boundary"] != "n/a":
            cross_bad.append((r["perturb_id"], "n/a", r["cross_boundary"]))
        w, h = float(r["image_width"]), float(r["image_height"])
        touches = (b[0] <= 0.5 or b[1] <= 0.5 or b[2] >= w - 0.5 or b[3] >= h - 0.5)
        if r["edge_clip"] == "true" and not touches:
            clip_bad.append(r["perturb_id"])

    rep["iou_mismatch"] = len(iou_bad)
    rep["center_offset_mismatch"] = len(off_bad)
    rep["cross_mismatch"] = len(cross_bad)
    rep["cross_stat"] = {f"p{k}:{c}->{v}": n for (k, c, v), n in sorted(cross_stat.items())}
    rep["clip_flag_without_touch"] = len(clip_bad)
    for name, lst in (("iou", iou_bad), ("offset", off_bad), ("cross", cross_bad), ("clip", clip_bad)):
        if lst:
            err.append(f"{name} 不一致 {len(lst)} 条，例 {lst[:3]}")

    # 4) 任务列表一致性
    if len(tasks) != len(rows):
        err.append(f"任务列表行数 {len(tasks)} != 元数据 {len(rows)}")
    task_ids = {t["perturb_id"] for t in tasks}
    if task_ids != set(ids):
        err.append("任务列表与元数据的 perturb_id 集合不一致")
    miss_img = [t["perturb_id"] for t in tasks if not (ROOT / t["image_path"]).is_file()]
    rep["missing_images"] = len(miss_img)
    if miss_img:
        err.append(f"任务图缺失 {len(miss_img)} 张，例 {miss_img[:3]}")

    # 5) 分布表
    dist = collections.Counter((r["arm"], r["perturb_type"], r["perturb_param"]) for r in rows)
    dpath = run / "perturb_distribution.csv"
    if dpath.is_file():
        dl = list(csv.DictReader(dpath.open(encoding="utf-8-sig")))
        if sum(int(d["n"]) for d in dl) != len(rows):
            err.append("分布表合计 != 元数据行数")
    rep["by_arm"] = dict(collections.Counter(r["arm"] for r in rows))
    rep["distribution"] = {f"{a}/{t}/{p}": n for (a, t, p), n in sorted(dist.items())}

    # 6) 数值范围
    badc = [r["perturb_id"] for r in rows if not (0.0 <= float(r["detection_confidence"]) <= 1.0)]
    if badc:
        err.append(f"confidence 越界 {len(badc)} 条")
    badiou = [r["perturb_id"] for r in rows if not (-1e-6 <= float(r["iou_before_after"]) <= 1 + 1e-6)]
    if badiou:
        err.append(f"IoU 越界 {len(badiou)} 条")

    rep["pass"] = not err
    out = ROOT / (args.report or f"{args.run}/metadata/audit_3_1.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in
                      ("rows", "tasks", "unique_perturb_id", "iou_mismatch", "center_offset_mismatch",
                       "cross_mismatch", "clip_flag_without_touch", "missing_images", "pass")},
                     ensure_ascii=False, indent=2))
    if rep["empty_by_field"]:
        print("空值:", rep["empty_by_field"])
    if err:
        print("错误:")
        for e in err:
            print("  -", e)
    print("->", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
