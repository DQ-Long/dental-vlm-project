"""阶段 2.2 S2：50 图 × 8 臂全链路批量（检测→病灶卡→扰动→VLM→汇总）。

设计见 docs/PLAN_phase2_2-2-4.md。要点：
- 8 臂：ctrl / tr20 / tr30 / tr40 / sc09 / sc11 / mis_adj / g1_nocard
- 平移以**牙位框宽**为基准，朝最近邻牙方向（20/30/40%）
- 断点续跑：按 (unit, arm) 的 task_id 去重，重跑自动跳过已完成
- 每 10 图备份一次；单条失败记录后继续，不中断
- 产物：detection/ lesions_cards/ perturbations/ vlm_output/ metadata/ logs/

用法：
  python code/pipeline/batch_phase2.py --limit-images 2 --dry-run   # 冒烟
  python code/pipeline/batch_phase2.py                              # 全量
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "cv"))
sys.path.insert(0, str(ROOT / "code" / "vlm"))
sys.path.insert(0, str(ROOT))

import lesion_card as LC  # noqa: E402
from utils import boundary as B, geometry as G  # noqa: E402
from utils.store import load_json, record_from_json  # noqa: E402

ARMS = ["ctrl", "tr20", "tr30", "tr40", "tr50", "sc09", "sc11", "mis_adj", "mis_gap", "g1_nocard"]
# 缩放臂 -> 比例。arm 名是两位数字，含义是"比例×10"（sc09 = ×0.9），
# 绝不能按 arm[2:]/100 解析（那会得到 0.09，是阶段 2 的缺陷，第三周修正）。
SCALE_RATIO = {"sc09": 0.9, "sc11": 1.1}


# ---------------------------------------------------------------- helpers
def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# 检测 JSON 的类别名与 A 同学规范里的类别名不一致（periapical_lesion vs periapical_radiolucency），
# 配置里统一写规范名，这里做一次别名归一，避免"过滤后 0 单元"（2026-12-09 踩过）。
_CLS_ALIAS = {
    "periapical_lesion": "periapical_radiolucency",
    "periapical": "periapical_radiolucency",
}

def _norm_cls(c):
    return _CLS_ALIAS.get(c, c)


def load_units(sample_csv: Path, det_dir: Path, classes=None, cap: int = 0):
    """按清单里的 n_units_used 取单元。

    ⚠ 必须先用 `lesion_classes` 过滤再截取：清单只给了"这张图用几个单元"，
    不过滤会按 lesion_id 顺序取到龋病/阻生，跑成别的病灶（2026-12-09 曾因此重跑）。
    与 `build_full_perturbations.py` 的选单元口径一致：有牙位归属 → 类别过滤 → 按 id 排序 → 取前 n。
    """
    rows = list(csv.DictReader(sample_csv.open(encoding="utf-8-sig")))
    out = []
    for r in rows:
        rec = record_from_json(load_json(det_dir / f"{r['image_id']}.json"))
        n = int(r["n_units_used"])
        want = {_norm_cls(c) for c in classes} if classes else None
        units = [l for l in rec.lesions if l.tooth_id and (want is None or _norm_cls(l.category) in want)]
        units.sort(key=lambda x: x.lesion_id)
        # 清单的 n_units_used 是"生成清单时的用量"，可能大于配置的每图上限；
        # 2026-12-09 H1 就因此多跑了 9 个单元（152 vs 预注册 143）。这里以配置 cap 为准。
        n = min(n, cap) if cap else n
        out.append((r, rec, units[:n]))
    return out


def same_arch(t1, t2) -> bool:
    """两牙是否在同一牙弓（垂直方向重叠 >= 较矮者高度的 30%）。"""
    h = min(t1.bbox[3] - t1.bbox[1], t2.bbox[3] - t2.bbox[1])
    ov = min(t1.bbox[3], t2.bbox[3]) - max(t1.bbox[1], t2.bbox[1])
    return ov >= 0.3 * max(1.0, h)


def pick_neighbor(rec, tooth):
    """返回 (sign, neighbor, sep_x)；无邻居返回 None。

    只考虑**同一牙弓**的牙（全景片上下颌 x 区间重叠，跨牙弓取"最近"会取到对颌牙）；
    优先 FDI 同象限邻牙（n±1），没有再用同牙弓里间隙中线最近的一颗。
    返回的 sep_x 与后续跨界判定用同一条分界线，保证"方向"与"判据"来自同一邻牙。
    """
    cx = G.center(tooth.bbox)[0]
    present = {t.tooth_id for t in rec.teeth}
    q, n = int(tooth.tooth_id[0]), int(tooth.tooth_id[1])
    fdi_nb = {f"{q}{c}" for c in (n - 1, n + 1) if 1 <= c <= 8 and f"{q}{c}" in present}
    cands = []
    for other in rec.teeth:
        if other.tooth_id == tooth.tooth_id or not same_arch(tooth, other):
            continue
        delta = G.center(other.bbox)[0] - cx
        if abs(delta) < 1:
            continue
        sep = B.separator_x(tooth.bbox, other.bbox)
        cands.append((abs(cx - sep), abs(delta), 1 if delta > 0 else -1, other, sep))
    if not cands:
        return None
    pref = [c for c in cands if c[3].tooth_id in fdi_nb]
    pool = pref or cands
    best = min(pool, key=lambda c: (c[0], c[1], c[3].tooth_id))
    return best[2], best[3], best[4]


def adjacent_fdi(rec, tooth, gap: int = 1):
    """同象限 FDI 相隔 gap 位且图里存在的牙；否则取最近牙。返回 tooth_id 或 None。

    gap=1 → 邻牙（轻度错配）；gap=2 → 隔一颗牙（重度错配）。
    近中/远中两侧都试，先看"更靠中线的那侧"（牙列方向），两侧都不行再退到最近牙。
    """
    present = {t.tooth_id: t for t in rec.teeth}
    q, n = int(tooth.tooth_id[0]), int(tooth.tooth_id[1])
    for cand in (n - gap, n + gap):
        if 1 <= cand <= 8:
            tid = f"{q}{cand}"
            if tid in present and tid != tooth.tooth_id:
                return tid
    best = None
    cx = G.center(tooth.bbox)[0]
    for t in rec.teeth:
        if t.tooth_id == tooth.tooth_id:
            continue
        d = abs(G.center(t.bbox)[0] - cx)
        if best is None or d < best[0]:
            best = (d, t.tooth_id)
    return best[1] if best else None


def draw_overlay(src: Path, dst: Path, rec, red_box, labels=True) -> dict:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        f = ImageFont.load_default()
    if labels:
        for t in rec.teeth:
            x1, y1, x2, y2 = t.bbox
            dr.rectangle([x1, y1, x2, y2], outline=(60, 140, 240), width=3)
            dr.text((x1 + 3, y1 + 2), t.tooth_id, fill=(90, 170, 240), font=f)
    if red_box is not None:
        dr.rectangle(list(red_box), outline=(230, 40, 40), width=5)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=88)
    return {"w": im.width, "h": im.height}


def arm_geometry(arm: str, rec, les, tooth):
    """返回 (perturb_type, param, new_box, cross, iou, offset, sign, neighbor, clipped)。"""
    w, h = rec.width, rec.height
    if arm == "ctrl":
        return "none", 0, tuple(les.bbox), False, 1.0, 0.0, 0, None, False
    if arm == "g1_nocard":  # 无卡消融：影像不扰动，用 none/01 与 ctrl(none/00) 区分
        return "none", 1, tuple(les.bbox), False, 1.0, 0.0, 0, None, False
    if arm in ("mis_adj", "mis_gap"):  # 文本扰动：坐标不动，type=text_mismatch，param 1/2
        return "text_mismatch", (1 if arm == "mis_adj" else 2), tuple(les.bbox), False, 1.0, 0.0, 0, None, False
    if arm.startswith("tr"):
        pct = int(arm[2:])
        nb = pick_neighbor(rec, tooth)
        if nb is None:
            return "none", 0, tuple(les.bbox), False, 1.0, 0.0, 0, None, False
        sign, neighbor, sep = nb
        dx = sign * pct / 100.0 * (tooth.bbox[2] - tooth.bbox[0])
        box, clipped = G.shift_bbox(les.bbox, dx, 0.0, w, h)
        cross = bool(B.judge(les.bbox, box, sep)["cross_boundary"])
        return "translate", pct, box, cross, G.iou(les.bbox, box), abs(dx), sign, neighbor.tooth_id, bool(clipped)
    if arm in SCALE_RATIO:
        ratio = SCALE_RATIO[arm]
        box, clipped = G.scale_bbox_about_center(les.bbox, ratio, w, h)
        return "scale", int(round(ratio * 10)), box, False, G.iou(les.bbox, box), 0.0, 0, None, bool(clipped)
    raise ValueError(arm)


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="code/pipeline/config_phase2.json")
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="只建图与 prompt，不调 VLM")
    ap.add_argument("--arms", default="", help="逗号分隔，覆盖配置")
    ap.add_argument("--shard", default="0/1", help="分片 i/n：按图序号取 i %% n == i 的子集，多进程并行")
    args = ap.parse_args(argv)

    cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    out = ROOT / cfg["out"]
    arms = [a for a in (args.arms.split(",") if args.arms else cfg["arms"]) if a]
    det_dir = ROOT / cfg["detection_dir"]
    items = load_units(ROOT / cfg["sample_csv"], det_dir, cfg.get("lesion_classes"),
                       cap=int(cfg.get("cap_per_image", 0) or 0))
    if args.limit_images:
        items = items[: args.limit_images]
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    if shard_n > 1:
        items = [it for k, it in enumerate(items) if k % shard_n == shard_i]
    sfx = "" if shard_n == 1 else f"__s{shard_i}"

    for sub in ("detection", "lesions_cards", "perturbations", "vlm_output", "metadata", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 断点续跑：收集已完成 task_id
    done: set[str] = set()
    for a in arms:
        f = out / "vlm_output" / f"{a}{sfx}.jsonl"
        if f.exists():
            for line in f.open(encoding="utf-8"):
                try:
                    done.add(json.loads(line)["task_id"])
                except Exception:
                    pass
    print(f"[batch] 图 {len(items)} / 臂 {len(arms)} / 已完成 {len(done)} 条")

    tpl_card = (ROOT / "results/phase2/inputs/prompts/E3.txt").read_text(encoding="utf-8")
    tpl_nocard = (ROOT / "results/phase1/abc_gate/prompts/B1.txt").read_text(encoding="utf-8")

    backend = None
    if not args.dry_run:
        from vlm_gate import QwenBackend, parse_output

        v = cfg["vlm"]
        backend = QwenBackend(str(ROOT / v["model"]), v["max_pixels"], v.get("min_pixels", 100352), v.get("load_4bit", True), v.get("strict_4bit", True))

    per_image = []
    failures = []
    stats = {a: {"n": 0, "ok": 0, "acc": 0, "cross": 0, "judge": 0, "lat": []} for a in arms}
    t_start = time.time()
    n_img_done = 0

    for r, rec, units in items:
        t_img = time.time()
        iid = rec.image_id
        src = ROOT / rec.path if not Path(rec.path).is_absolute() else Path(rec.path)
        shutil.copy2(det_dir / f"{iid}.json", out / "detection" / f"{iid}.json")

        for arm in arms:
            for les in units:
                task_id = f"{iid}__{les.lesion_id}__{arm}"
                if task_id in done:
                    continue
                tooth = rec.tooth_by_id(les.tooth_id)
                try:
                    ptype, param, box, cross, iou, offset, sign, nb_id, clipped = arm_geometry(arm, rec, les, tooth)
                    if arm.startswith("tr") and ptype == "none":
                        failures.append({"task_id": task_id, "stage": "geometry",
                                         "reason": "no_same_arch_neighbor", "ts": now()})
                        continue
                    img = out / "perturbations" / f"{iid}__{les.lesion_id}__{arm}.jpg"
                    if arm == "g1_nocard":
                        shutil.copy2(src, img)
                    else:
                        draw_overlay(src, img, rec,
                                     tuple(les.bbox) if arm in ("mis_adj", "mis_gap") else box)
                    card = LC.build_card(rec, les)
                    card_text = LC.render_card(card)
                    if arm in ("mis_adj", "mis_gap"):
                        wrong = adjacent_fdi(rec, tooth, 1 if arm == "mis_adj" else 2)
                        if wrong is None:
                            wrong = adjacent_fdi(rec, tooth, 1)
                        card = LC.build_card(rec, les, tooth_override=wrong)
                        card_text = LC.render_card(card)
                    else:
                        wrong = None
                    (out / "lesions_cards" / f"{iid}__{les.lesion_id}__{arm}.txt").write_text(
                        card_text, encoding="utf-8")
                    (out / "lesions_cards" / f"{iid}__{les.lesion_id}__{arm}.json").write_text(
                        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")

                    prompt = (tpl_nocard if arm == "g1_nocard" else tpl_card).replace("{CARD}", card_text)
                    if args.dry_run:
                        continue
                    meta = backend.run(str(img), prompt, cfg["vlm"]["max_new_tokens"])
                    pred, err = parse_output(meta["raw"])
                    p_fdi = (pred or {}).get("fdi_tooth")
                    ok = bool(pred) and isinstance(p_fdi, str) and len(p_fdi) == 2 and p_fdi.isdigit()
                    row = {
                        "task_id": task_id, "image_id": iid, "unit_id": les.lesion_id, "arm": arm,
                        "perturb_type": ptype, "perturb_param": param,
                        "gt_fdi": les.tooth_id, "gt_lesion": les.category,
                        "wrong_fdi": wrong, "neighbor": nb_id,
                        "pred_fdi": p_fdi, "pred_lesion": (pred or {}).get("lesion_type"),
                        "pred_diag": (pred or {}).get("diagnosis"),
                        "confidence": (pred or {}).get("confidence"),
                        "parse_ok": 1 if ok else 0, "parse_err": err,
                        "cross_boundary": cross, "edge_clip": bool(clipped),
                        "iou": round(iou, 4), "center_offset_px": round(offset, 1),
                        "sign": sign, "status": "ok" if ok else "parse_fail",
                        "latency_ms": meta["total_ms"], "tokens_in": meta["tokens_in"],
                        "tokens_out": meta["tokens_out"], "vram_peak_gb": meta["vram_peak_gb"],
                        "vlm_model": cfg["vlm"]["model"], "vlm_quant": meta.get("model_quant"),
                        "raw": meta["raw"], "ts": now(),
                    }
                    with (out / "vlm_output" / f"{arm}{sfx}.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    s = stats[arm]
                    s["n"] += 1
                    s["ok"] += row["parse_ok"]
                    s["acc"] += int(p_fdi == les.tooth_id)
                    s["lat"].append(meta["total_ms"])
                    if ptype in ("translate", "scale"):
                        s["judge"] += 1
                        s["cross"] += int(cross)
                except Exception as exc:  # noqa: BLE001
                    failures.append({"task_id": task_id, "stage": "task", "reason": repr(exc)[:200], "ts": now()})
                    continue

        dt = (time.time() - t_img) * 1000
        per_image.append({"image_id": iid, "units": len(units), "arms": len(arms), "ms": round(dt, 1),
                          "ts": now()})
        print(f"[batch] {iid} 单元 {len(units)} × 臂 {len(arms)} -> {dt/1000:.1f}s")
        n_img_done += 1
        if n_img_done % 10 == 0:
            bdir = out / "backup"
            bdir.mkdir(exist_ok=True)
            z = bdir / f"backup_{n_img_done:02d}_{datetime.now():%H%M%S}.zip"
            with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in list((out / "vlm_output").glob("*.jsonl")) + list((out / "metadata").glob("*.csv")):
                    zf.write(f, f.relative_to(out))
            print(f"[backup] -> {z.name}")

    with (out / "logs" / f"per_image{sfx}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "units", "arms", "ms", "ts"])
        w.writeheader()
        w.writerows(per_image)
    if failures:
        with (out / "logs" / f"failures{sfx}.jsonl").open("w", encoding="utf-8") as fh:
            for f in failures:
                fh.write(json.dumps(f, ensure_ascii=False) + "\n")

    print(f"[batch] 完成 {n_img_done} 图，耗时 {(time.time()-t_start)/60:.1f} 分钟")
    for a in arms:
        s = stats[a]
        if not s["n"]:
            continue
        lat = sorted(s["lat"])
        p50 = lat[len(lat) // 2]
        print(f"  {a:<10} n={s['n']:<4} parse={s['ok']/max(1,s['n']):.3f} "
              f"acc={s['acc']/max(1,s['n']):.3f} cross={s['cross']}/{s['judge']} p50={p50:.0f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
