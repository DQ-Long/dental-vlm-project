"""构建第二周 E1–E4 的全部推理输入（一张 jsonl，C 的 vlm_gate.py 直接吃）。

设计（详见 docs/PLAN_week2.md §2）：
- E2 / E3：2×5 析因。{正确卡, 邻牙错卡} × {0,10,20,30,40}% 牙位框宽的**框位平移**。
  平移方向固定为"朝最近分界线"（否则方向随机会让剂量效应自相抵消）。
  主指标 DIR = P(答案随剂量改变)，因此 0% 档同时充当配对基线。
- E4：盲测。{整图置黑, 把病灶牙涂掉}，卡与图都正确（卡=B2 的卡），剂量 0。
  + 基线 C 直接用 B2 的 40 条结果，不重复跑。
- E1：文本强度对照。邻牙错卡 → **隔一颗牙的错卡（gap=2）**，只换文本、不动图。

产物：
    results/phase2/inputs/img/*.png       # E2/E3 的平移叠加图 + E4 的黑/涂抹图
    results/phase2/inputs/vlm_input_e.jsonl
    results/phase2/inputs/units.csv       # 每个单元的几何量（方向、牙宽、IoU、是否越界）
    results/phase2/inputs/prompts/*.txt

用法：
    python tools/build_week2_inputs.py --base results/phase1/cv_output_dentex \
        --gate results/phase1/abc_gate --out results/phase2/inputs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))
sys.path.insert(0, str(ROOT / "tools"))

from PIL import Image, ImageDraw, ImageFont

import lesion_card as LC
from utils import boundary as B
from utils import geometry as G
from utils.store import load_json, record_from_json

from make_blind import make_black, make_mask

DOSES = [0, 10, 20, 30, 40]


def _font(size: int = 22):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_box_overlay(rec, red_box, path: Path) -> None:
    """所有牙位框细蓝+FDI，指定框粗红（E2/E3 每次剂量一张）。"""
    img_path = Path(rec.path)
    if not img_path.is_file():
        img_path = ROOT / rec.path
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        dr = ImageDraw.Draw(im)
        f = _font(22)
        for t in rec.teeth:
            dr.rectangle([round(v) for v in t.bbox], outline=(70, 150, 230), width=3)
            dr.text((t.bbox[0] + 4, t.bbox[1] + 2), t.tooth_id, fill=(70, 150, 230), font=f)
        dr.rectangle([round(v) for v in red_box], outline=(220, 40, 40), width=7)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, optimize=True)


def nearest_side(rec, tooth):
    """返回 (sign, neighbor, separator_x)：朝更近的那侧分界线。

    不限于 FDI 相邻牙——分界线是"同一侧最近的牙位框"之间的中线，全景片上
    缺牙很常见，用 FDI 邻接关系找邻居会把 18/40 个单元判成"无邻居"。
    """
    cx = G.center(tooth.bbox)[0]
    best = None
    for sign in (-1, 1):
        cands = [t for t in rec.teeth if t.tooth_id != tooth.tooth_id
                 and (G.center(t.bbox)[0] - cx) * sign > 0]
        if not cands:
            continue
        nb = min(cands, key=lambda t: abs(G.center(t.bbox)[0] - cx))
        sep = B.separator_x(tooth.bbox, nb.bbox)
        dist = abs(cx - sep)
        if best is None or dist < best[0]:
            best = (dist, sign, nb, sep)
    if best is None:
        return 1, None, None
    return best[1], best[2], best[3]


def gap2_target(rec, gt_fdi: str):
    """同象限隔一颗牙（|Δnum|>=2）优先，其次任意隔一颗牙，最后对侧同牙位。"""
    try:
        q, num = int(gt_fdi[0]), int(gt_fdi[1])
    except (ValueError, IndexError):
        return ""
    scored = []
    for t in rec.teeth:
        if t.tooth_id == gt_fdi or len(t.tooth_id) != 2:
            continue
        try:
            same_q = int(t.tooth_id[0]) == q
            d = abs(int(t.tooth_id[1]) - num)
        except ValueError:
            continue
        if d >= 2:
            scored.append((0 if same_q else 1, d, t.tooth_id))
    if scored:
        scored.sort()
        return scored[0][2]
    mirror = {1: 2, 2: 1, 3: 4, 4: 3}
    cand = f"{mirror[q]}{num}"
    return cand if any(t.tooth_id == cand for t in rec.teeth) else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 E1–E4 推理输入")
    ap.add_argument("--base", default="results/phase1/cv_output_dentex", help="B 的产物根（要 detection/）")
    ap.add_argument("--gate", default="results/phase1/abc_gate", help="abc_gate（要 vlm_input.jsonl + prompts/）")
    ap.add_argument("--out", default="results/phase2/inputs")
    ap.add_argument("--doses", default=",".join(str(d) for d in DOSES))
    ap.add_argument("--no-blind", action="store_true", help="跳过 E4 盲测图（省时间）")
    args = ap.parse_args(argv)

    base, gate, out = ROOT / args.base, ROOT / args.gate, ROOT / args.out
    doses = [int(v) for v in args.doses.split(",")]
    (out / "img").mkdir(parents=True, exist_ok=True)
    (out / "prompts").mkdir(parents=True, exist_ok=True)

    # ---- 1) 单元清单：直接取 B2 的行（已去重、已配对、卡已生成）----
    units = []
    with open(gate / "vlm_input.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["group"] == "B2":
                units.append(r)
    units.sort(key=lambda r: (r["image_id"], r["lesion_id"]))
    print(f"[w2] 单元 {len(units)} 个（来自 B2 行）")

    # B3 用的错卡要从同一批行里取，保证 E3_d0 与 B3 完全同分布（可直接当一致性锚点）
    b3_wrong: dict[tuple[str, str], str] = {}
    with open(gate / "vlm_input.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["group"] == "B3" and r.get("wrong_fdi"):
                b3_wrong[(r["image_id"], r["lesion_id"])] = r["wrong_fdi"]

    # ---- 2) 每图一条检测记录 ----
    recs = {}
    for p in sorted((base / "detection").glob("*.json")):
        rec = record_from_json(load_json(p))
        recs[rec.image_id] = rec

    # ---- 3) prompt：E2=正确卡模板(B2)，E3=错卡模板(B3)，E4=E2，E1=E3 ----
    for src, dst in (("B2.txt", "E2.txt"), ("B3.txt", "E3.txt"), ("B2.txt", "E4.txt"), ("B3.txt", "E1.txt")):
        (out / "prompts" / dst).write_text((gate / "prompts" / src).read_text(encoding="utf-8"),
                                           encoding="utf-8", newline="\n")

    rows, meta = [], []
    n_img = 0
    for i, u in enumerate(units):
        rec = recs[u["image_id"]]
        gt = u["gt_fdi"]
        tooth = next((t for t in rec.teeth if t.tooth_id == gt), None)
        les = next((x for x in rec.lesions if x.lesion_id == u["lesion_id"]), None)
        if tooth is None or les is None:
            print(f"  ! 跳过 {u['task_id']}（牙位或病灶缺失）")
            continue
        tw = G.width(tooth.bbox)
        lw = G.width(les.bbox)
        sign, nb, sep = nearest_side(rec, tooth)
        nb_id = nb.tooth_id if nb else ""
        # 邻牙错卡（E3 用）：优先沿用 B3 那张卡，保证剂量 0 与 B3 同分布
        wrong = b3_wrong.get((u["image_id"], u["lesion_id"])) or nb_id
        # E1 的 gap=2 卡
        g2 = gap2_target(rec, gt)

        # --- E2/E3：五个剂量 ---
        for d in doses:
            dx = sign * (d / 100.0) * tw
            box, clipped = G.shift_bbox(les.bbox, dx, 0.0, rec.width, rec.height)
            iou_after = G.iou(les.bbox, box)
            tag = f"{u['image_id']}__{u['lesion_id']}__d{d}"
            img_rel = f"results/phase2/inputs/img/{tag}.png"
            draw_box_overlay(rec, box, out / "img" / f"{tag}.png")
            n_img += 1
            for grp, card_text, wf in (("E2", u["card_text"], ""), ("E3", "", wrong)):
                if grp == "E3":
                    if not wrong:
                        continue
                    bad = LC.build_card(rec, les, tooth_override=wrong)
                    card_text = LC.render_card(bad)
                rows.append({
                    "task_id": f"{u['image_id']}__{u['lesion_id']}__{grp}_d{d}",
                    "group": f"{grp}_d{d}",
                    "image_id": u["image_id"], "lesion_id": u["lesion_id"],
                    "image_path": img_rel, "card_text": card_text,
                    "prompt_template": f"results/phase2/inputs/prompts/{grp}.txt",
                    "gt_fdi": gt, "gt_class": u["gt_class"], "gt_position": u.get("gt_position", ""),
                    "wrong_fdi": wf, "hint_fdi": "", "wrong_type": "adjacent" if wf else "",
                    "perturb_seed": "2024",
                    "dose": d, "dx_px": round(dx, 2), "iou_after": round(iou_after, 4),
                    "edge_clip": bool(clipped), "neighbor_fdi": nb_id,
                })

        meta.append({
            "unit": f"{u['image_id']}__{u['lesion_id']}", "image_id": u["image_id"],
            "lesion_id": u["lesion_id"], "gt_fdi": gt, "gt_class": u["gt_class"],
            "tooth_w_px": round(tw, 2), "lesion_w_px": round(lw, 2),
            "neighbor_fdi": nb_id, "sign": sign,
            "dist_to_boundary_px": round(abs(G.center(tooth.bbox)[0] - sep), 2) if sep else "",
            "wrong_adjacent": wrong, "wrong_gap2": g2,
            "dose40_iou": "", "dose40_edge_clip": "",
        })

        # --- E4：盲测（黑 / 涂抹）---
        if not args.no_blind:
            stem = f"{u['image_id']}__{u['lesion_id']}"
            black = out / "img" / f"{stem}__black.png"
            masked = out / "img" / f"{stem}__mask.png"
            src = Path(rec.path) if Path(rec.path).is_file() else ROOT / rec.path
            if not black.exists():
                make_black(src, black)
            if not masked.exists():
                make_mask(src, tooth.bbox, masked)
            n_img += 2
            for grp, p in (("E4_black", black), ("E4_mask", masked)):
                rows.append({
                    "task_id": f"{stem}__{grp}", "group": grp,
                    "image_id": u["image_id"], "lesion_id": u["lesion_id"],
                    "image_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "card_text": u["card_text"],
                    "prompt_template": "results/phase2/inputs/prompts/E4.txt",
                    "gt_fdi": gt, "gt_class": u["gt_class"], "gt_position": u.get("gt_position", ""),
                    "wrong_fdi": "", "hint_fdi": "", "wrong_type": "",
                    "perturb_seed": "2024", "dose": 0, "dx_px": 0.0, "iou_after": 1.0,
                    "edge_clip": False, "neighbor_fdi": nb_id,
                })

        # --- E1：gap=2 文本错卡（复用 B2 的图）---
        if g2:
            bad = LC.build_card(rec, les, tooth_override=g2)
            rows.append({
                "task_id": f"{u['image_id']}__{u['lesion_id']}__E1_gap2", "group": "E1_gap2",
                "image_id": u["image_id"], "lesion_id": u["lesion_id"],
                "image_path": u["image_path"], "card_text": LC.render_card(bad),
                "prompt_template": "results/phase2/inputs/prompts/E1.txt",
                "gt_fdi": gt, "gt_class": u["gt_class"], "gt_position": u.get("gt_position", ""),
                "wrong_fdi": g2, "hint_fdi": "", "wrong_type": "gap2",
                "perturb_seed": "2024", "dose": 0, "dx_px": 0.0, "iou_after": 1.0,
                "edge_clip": False, "neighbor_fdi": nb_id,
            })

    # 回填 meta 的 40% 档几何
    by_unit = {m["unit"]: m for m in meta}
    for r in rows:
        if r["dose"] == max(doses) and r["group"].startswith("E2"):
            m = by_unit.get(f"{r['image_id']}__{r['lesion_id']}")
            if m:
                m["dose40_iou"] = r["iou_after"]
                m["dose40_edge_clip"] = r["edge_clip"]

    with open(out / "vlm_input_e.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "units.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        w.writeheader()
        w.writerows(meta)

    n_by = {}
    for r in rows:
        n_by[r["group"]] = n_by.get(r["group"], 0) + 1
    print(f"[w2] vlm_input_e.jsonl {len(rows)} 条；新图 {n_img} 张")
    for k in sorted(n_by):
        print(f"     {k}: {n_by[k]}")
    clipped = sum(1 for r in rows if r["edge_clip"])
    print(f"[w2] 越界截断 {clipped} 条；无邻牙单元 {sum(1 for m in meta if not m['neighbor_fdi'])} 个；"
          f"无 gap2 单元 {sum(1 for m in meta if not m['wrong_gap2'])} 个")
    print(f"[w2] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
