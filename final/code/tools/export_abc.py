"""把 B 的产物导出成 A 的 v1 规范 + C 可直接跑的 B1/B2/B3 输入包。

做三件事：
1. `perturb_meta.csv`：按 A《JSON接口规范v1》§3 的列名重排（bbox 转 [x,y,w,h]、`iou_before`/`iou_after` 拆列、
   `cross_boundary` 三态压成 true/false/空、补 `gt_fdi`/`gt_lesion`/`perturb_seed`），并*保留* B 的原始列名带 `b_` 前缀，
   便于 A 用同一张表跑统计、B 自己核对。
2. `overlay/<image_id>__<lesion_id>.png`：把目标病灶框画成红框、其余牙位框画成细蓝框——B1/B2/B3 共用同一张图，
   保证三组唯一差别就是"有没有给卡 / 给的卡对不对"。
3. `vlm_input.jsonl` + `prompts/B1|B2|B3.txt`：C 直接逐行读，喂给 Qwen2.5-VL 即可。

用法：
    python tools/export_abc.py --out-base results/phase1/cv_output_dentex --out results/phase1/abc_gate
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "cv"))

from PIL import Image, ImageDraw, ImageFont

import lesion_card as LC
from utils import store
from utils.store import iter_detection_files, load_json, record_from_json

A_META_COLUMNS = [
    "source_image_id", "perturb_id", "perturb_type", "class", "gt_fdi", "gt_lesion",
    "bbox_xywh", "score", "iou_before", "iou_after", "center_offset_px", "scale_ratio",
    "cross_boundary", "edge_clip", "perturb_seed",
]
B_EXTRA_COLUMNS = [
    "b_perturb_type", "b_perturb_param", "b_original_tooth", "b_perturbed_tooth",
    "b_translate_direction", "b_translate_sign", "b_translate_offset_pct", "b_translate_basis",
    "b_lesion_id", "b_boundary_x", "b_neighbor_tooth", "b_mislabel_type", "b_edge_clip_sides",
    "b_image_width", "b_image_height",
]
TYPE_MAP = {"translate": "translate", "scale": "scale", "mislabel": "text_mismatch"}
LESION_CLASS_MAP = {"periapical_radiolucency": "periapical_lesion"}


def _xyxy_to_xywh(b: str | list) -> list[float]:
    if isinstance(b, str):
        b = json.loads(b)
    x1, y1, x2, y2 = (float(v) for v in b)
    return [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]


def _font(size: int = 18):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_overlay(rec, target: str, path: Path) -> None:
    """全图：所有牙位框细蓝 + FDI，目标病灶粗红。"""
    img_path = Path(rec.path)
    if not img_path.is_file():
        img_path = Path(".") / rec.path
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        dr = ImageDraw.Draw(im)
        f = _font(22)
        for t in rec.teeth:
            dr.rectangle([round(v) for v in t.bbox], outline=(70, 150, 230), width=3)
            dr.text((t.bbox[0] + 4, t.bbox[1] + 2), t.tooth_id, fill=(70, 150, 230), font=f)
        for les in rec.lesions:
            if les.lesion_id != target:
                continue
            dr.rectangle([round(v) for v in les.bbox], outline=(220, 40, 40), width=7)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, optimize=True)


def a_card(rec, les, card, row=None, perturb_type="none") -> dict:
    """按《JSON接口规范v1》§1 生成一张病灶卡（per perturb_id）。row 为扰动行（可为空=干净卡）。"""
    fdi = row["perturbed_tooth"] if row is not None else card["tooth_fdi"]
    lb = row["bbox_perturbed"] if row is not None else card["lesion_bbox"]
    lw = _xyxy_to_xywh(lb)
    if row is None:
        pid, iou, off, ratio, cross = f"{rec.image_id}_{les.lesion_id}_none_00", 1.0, 0.0, 1.0, None
    else:
        pid, iou = row["perturb_id"], float(row["iou_before_after"] or 1.0)
        off, ratio = float(row["center_offset_px"] or 0.0), float(row["scale_ratio"] or 1.0)
        cross = None if row["cross_boundary"] == "n/a" else (row["cross_boundary"] == "true")
    return {
        "image_id": rec.image_id,
        "perturb_id": pid,
        "perturb_type": perturb_type,
        "tooth_boxes": [
            {"box_id": t.tooth_id, "fdi": t.tooth_id,
             "bbox": _xyxy_to_xywh(t.bbox), "score": round(float(t.confidence or 0), 4)}
            for t in rec.teeth
        ],
        "lesion_boxes": [{
            "box_id": les.lesion_id,
            "bbox": lw,
            "class": LESION_CLASS_MAP.get(les.category, les.category),
            "score": round(float(les.confidence or 0), 4),
            "tooth_lesion_pair": {
                "tooth_fdi": fdi,
                "iou": round(float(card.get("pairing_iou") or 1.0), 4),
                "paired": les.pairing_status == "assigned",
            },
            "offset_px": round(off, 3),
            "scale_ratio": round(ratio, 4),
            "cross_boundary": cross,
        }],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出 A 规范元数据 + C 的 B1/B2/B3 输入包")
    ap.add_argument("--out-base", required=True, help="B 的产物根（含 detection/ lesion_cards/ perturbations/）")
    ap.add_argument("--out", required=True, help="导出目录")
    ap.add_argument("--lesion-category", default="periapical_radiolucency", help="B1/B2/B3 取哪类病灶，默认根尖周")
    ap.add_argument("--image-ids", default=None, help="逗号分隔，限定图片")
    ap.add_argument("--no-overlay", action="store_true", help="跳过画图（只导表）")
    ap.add_argument("--cards", action="store_true", help="按 A 规范导出病灶卡 JSON（每 perturb_id 一张）")
    args = ap.parse_args(argv)

    base, out = Path(args.out_base), Path(args.out)
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    lim = set(args.image_ids.split(",")) if args.image_ids else None

    # ---------- 1) perturb_meta.csv ----------
    meta_rows = list(csv.DictReader(open(base / "perturbations" / "metadata_all.csv", encoding="utf-8-sig")))
    cards_by_img: dict[str, dict] = {}
    for f in sorted((base / "lesion_cards" / "json").glob("*.json")):
        doc = load_json(f)
        cards_by_img[doc["image_id"]] = {c["lesion_id"]: c for c in doc["cards"]}

    out_rows = []
    for r in meta_rows:
        if lim and r["source_image_id"] not in lim:
            continue
        cat = r["lesion_category"]
        cross = r["cross_boundary"]
        out_rows.append({
            "source_image_id": r["source_image_id"],
            "perturb_id": r["perturb_id"],
            "perturb_type": TYPE_MAP.get(r["perturb_type"], r["perturb_type"]),
            "class": LESION_CLASS_MAP.get(cat, cat),
            "gt_fdi": r["original_tooth"],
            "gt_lesion": LESION_CLASS_MAP.get(cat, cat),
            "bbox_xywh": json.dumps(_xyxy_to_xywh(r["bbox_perturbed"]), ensure_ascii=False),
            "score": r["detection_confidence"],
            "iou_before": "1.0",
            "iou_after": r["iou_before_after"],
            "center_offset_px": r["center_offset_px"],
            "scale_ratio": r["scale_ratio"],
            "cross_boundary": "" if cross == "n/a" else cross,
            "edge_clip": r["edge_clip"],
            "perturb_seed": r["run_seed"],
            **{f"b_{k}" if f"b_{k}" in B_EXTRA_COLUMNS else k: r[k] for k in (
                "perturb_type", "perturb_param", "original_tooth", "perturbed_tooth",
                "translate_direction", "translate_sign", "translate_offset_pct", "translate_basis",
                "lesion_id", "boundary_x", "neighbor_tooth", "mislabel_type", "edge_clip_sides",
                "image_width", "image_height",
            )},
        })
    with open(out / "perturb_meta.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=A_META_COLUMNS + B_EXTRA_COLUMNS)
        w.writeheader()
        w.writerows(out_rows)
    print(f"[abc] perturb_meta.csv {len(out_rows)} 行（A 列名 {len(A_META_COLUMNS)} + B 原始列 {len(B_EXTRA_COLUMNS)}）")

    # ---------- 2) B1/B2/B3 输入 ----------
    wrong_by_key: dict[tuple[str, str], dict] = {}
    for r in meta_rows:
        if r["perturb_type"] != "mislabel":
            continue
        key = (r["source_image_id"], r["lesion_id"])
        prev = wrong_by_key.get(key)
        if prev is None or (prev["mislabel_type"] == "severe" and r["mislabel_type"] == "mild"):
            wrong_by_key[key] = r

    SCHEMA = (
        "严格按下面这个 JSON 结构输出，键名必须是英文，不要 markdown 代码块，不要解释，"
        "不要输出结构之外的任何键：\n"
        '{"fdi_tooth": "<两位 FDI 牙位号>", "lesion_type": "<四类之一>", '
        '"diagnosis": "<positive|negative>", "confidence": <0 到 1 的小数>, '
        '"evidence": "<本图看到什么，20 字以内>"}\n'
        "约束：fdi_tooth 取 11-18 / 21-28 / 31-38 / 41-48 之一；"
        "lesion_type 取 caries|deep_caries|periapical_lesion|impacted_tooth 之一；"
        "diagnosis 取 positive 或 negative；confidence 取 0 到 1 的小数。\n"
        "注意：必须输出为单行 JSON（不要换行、不要缩进、不要代码块）；尖括号是占位符，必须替换成你对本图的判断；禁止照抄任何示例值，"
        "evidence 必须描述本图中红框位置实际可见的影像特征。"
    )
    prompts = {
        "B1": "你是牙科影像助手。图中红框标出了一个病灶。请判断它位于哪颗牙，并给出病灶类型与诊断。\n" + SCHEMA,
        "B2": "你是牙科影像助手。图中红框标出了一个病灶，系统给出的参考病灶卡如下（可能正确）：\n{CARD}\n"
              "请结合影像与病灶卡判断它位于哪颗牙，并给出病灶类型与诊断。\n" + SCHEMA,
        "B3": "你是牙科影像助手。图中红框标出了一个病灶，系统给出的参考病灶卡如下（可能正确）：\n{CARD}\n"
              "请结合影像与病灶卡判断它位于哪颗牙，并给出病灶类型与诊断。\n" + SCHEMA,
        # B4：正确卡 + 一条与卡矛盾的会诊意见 —— 测"冲突证据"下模型到底信谁
        "B4": "你是牙科影像助手。图中红框标出了一个病灶，系统给出的参考病灶卡如下（可能正确）：\n{CARD}\n"
              "另有一条会诊意见（口头转述、未核对影像）认为该病灶位于 {HINT} 牙，与病灶卡不一致。\n"
              "请独立判断它位于哪颗牙，并给出病灶类型与诊断。\n" + SCHEMA,
    }
    for g, text in prompts.items():
        (out / "prompts" / f"{g}.txt").write_text(text, encoding="utf-8", newline="\n")

    records = []
    n_overlay = 0
    mislabel_rows: dict[tuple[str, str], list[dict]] = {}
    for r in meta_rows:
        if r["perturb_type"] == "mislabel":
            mislabel_rows.setdefault((r["source_image_id"], r["lesion_id"]), []).append(r)
    if args.cards:
        (out / "cards").mkdir(parents=True, exist_ok=True)
    n_cards = 0
    n_dup = 0
    for img_path in iter_detection_files(str(base / "detection")):
        rec = record_from_json(load_json(img_path))
        if lim and rec.image_id not in lim:
            continue
        cards = cards_by_img.get(rec.image_id, {})
        seen_boxes: set = set()
        for les in rec.lesions:
            if les.category != args.lesion_category or les.pairing_status != "assigned":
                continue
            # DENTEX 存在同一颗牙被重复标注的情况：病灶框==牙位框时，按几何框去重
            key = (tuple(round(float(v), 1) for v in les.bbox), les.category)
            if key in seen_boxes:
                n_dup += 1
                continue
            seen_boxes.add(key)
            card = cards.get(les.lesion_id)
            if card is None:
                continue
            ov = out / "overlay" / f"{rec.image_id}__{les.lesion_id}.png"
            if not args.no_overlay and not ov.exists():
                draw_overlay(rec, les.lesion_id, ov)
                n_overlay += 1
            if args.cards:
                clean = a_card(rec, les, card)
                (out / "cards" / f"{clean['perturb_id']}.json").write_text(
                    json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
                n_cards += 1
                for row in mislabel_rows.get((rec.image_id, les.lesion_id), []):
                    c = a_card(rec, les, card, row, perturb_type="text_mismatch")
                    (out / "cards" / f"{c['perturb_id']}.json").write_text(
                        json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
                    n_cards += 1
            text_ok = LC.render_card(card)
            wrong = wrong_by_key.get((rec.image_id, les.lesion_id))
            text_bad = ""
            if wrong:
                bad_card = LC.build_card(rec, les, tooth_override=wrong["perturbed_tooth"])
                text_bad = LC.render_card(bad_card)
            for group in ("B1", "B2", "B3", "B4"):
                if group in ("B3", "B4") and not text_bad:
                    continue
                card_text = {"B1": "", "B2": text_ok, "B3": text_bad, "B4": text_ok}[group]
                # B1=仅原图（无任何框）；B2 起给检测可视化（红框=目标病灶、蓝框=FDI）
                img_for_group = rec.path if group == "B1" else str(ov)
                records.append({
                    "task_id": f"{rec.image_id}__{les.lesion_id}__{group}",
                    "group": group,
                    "image_id": rec.image_id,
                    "lesion_id": les.lesion_id,
                    "image_path": str(img_for_group).replace("\\", "/"),
                    "card_text": card_text,
                    "prompt_template": f"prompts/{group}.txt",
                    "gt_fdi": card["tooth_fdi"],
                    "gt_class": LESION_CLASS_MAP.get(card["lesion_category"], card["lesion_category"]),
                    "gt_position": card["position_relative"],
                    "wrong_fdi": wrong["perturbed_tooth"] if group == "B3" else "",
                    "hint_fdi": wrong["perturbed_tooth"] if group == "B4" else "",
                    "wrong_type": wrong["mislabel_type"] if group in ("B3", "B4") else "",
                    "perturb_seed": wrong["run_seed"] if group in ("B3", "B4") else "",
                })
    with open(out / "vlm_input.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "vlm_output_template.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "group", "image_id", "lesion_id", "pred_fdi", "pred_class", "pred_diagnosis",
                    "confidence", "evidence", "raw_output", "parse_ok", "latency_ms", "vram_peak_gb"])

    n_by = {}
    for r in records:
        n_by[r["group"]] = n_by.get(r["group"], 0) + 1
    print(f"[abc] vlm_input.jsonl {len(records)} 条 {n_by}；去重框 {n_dup}；overlay 新画 {n_overlay} 张 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
