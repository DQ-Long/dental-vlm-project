"""lesion_card.py —— 结构化病灶卡生成（纯文本版 + JSON 版，一一对应）。

设计要点：
- 卡片内容完全由 JSON 卡片对象渲染（render_card 是唯一模板），
  因此"文本与 JSON 一一对应"可通过 re-render 字符串相等来机器验证；
- 位置判定只用几何规则（相对牙位框的归一化坐标），可复现、可解释；
- 尺寸用"像素 + 相对牙位框比例"，不做 px->mm 换算（无标定，见 PLAN C5）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import config as C
from utils.schema import dump
from utils.store import iter_detection_files, load_json, record_from_json
from utils.types import ImageRecord, Lesion, Tooth

CARD_SCHEMA = "card_v1"

QUADRANT_CN = {1: "右上", 2: "左上", 3: "左下", 4: "右下"}
POSITION_CN = {
    1: "中切牙",
    2: "侧切牙",
    3: "尖牙",
    4: "第一前磨牙",
    5: "第二前磨牙",
    6: "第一磨牙",
    7: "第二磨牙",
    8: "第三磨牙",
}
CATEGORY_CN = {
    "periapical_radiolucency": "根尖周透射影",
    "caries": "龋",
    "deep_caries": "深龋",
}
POSITION_EN = {"apical": "apical", "furcation": "furcation", "coronal": "coronal"}
POSITION_LABEL = {"apical": "根尖区", "furcation": "根分叉区", "coronal": "冠部"}
SIZE_LABEL = {"small": "小", "medium": "中等", "large": "大"}


def tooth_name(fdi: str) -> str:
    try:
        q, p = int(fdi[0]), int(fdi[1])
        return f"{QUADRANT_CN[q]}{POSITION_CN[p]}"
    except Exception:
        return "未知牙位"


def _rel(v: float, lo: float, hi: float) -> float:
    span = max(1e-6, hi - lo)
    return round((v - lo) / span, 3)


# 整牙框级标注（病灶框 == 牙位框）时几何位置无信息量，退回类别先验。
PRIOR_POSITION = {
    "periapical_radiolucency": "apical",
    "periapical_lesion": "apical",
    "caries": "coronal",
    "deep_caries": "coronal",
    "impacted_tooth": "coronal",
}


def _containment(inner, outer) -> float:
    """inner 框被 outer 框覆盖的面积比例（0~1）。"""
    ix = min(inner[2], outer[2]) - max(inner[0], outer[0])
    iy = min(inner[3], outer[3]) - max(inner[1], outer[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return (ix * iy) / area


def classify_position(tooth: Tooth, lesion: Lesion, is_molar: bool) -> tuple[str, float, float]:
    """返回 (position_relative, center_rel_y, center_rel_x)。

    规则（相对牙位框归一化，y 向下为正）：
      - 冠部：中心 y < 0.35（咬合面一侧）
      - 根分叉区：磨牙且 0.35 <= y < 0.70（牙根分叉附近）
      - 根尖区：其余（牙根中下段至根尖）
    """
    tw = max(1e-6, tooth.bbox[2] - tooth.bbox[0])
    th = max(1e-6, tooth.bbox[3] - tooth.bbox[1])
    cx = (lesion.bbox[0] + lesion.bbox[2]) / 2.0
    cy = (lesion.bbox[1] + lesion.bbox[3]) / 2.0
    rel_y = _rel(cy, tooth.bbox[1], tooth.bbox[3])
    rel_x = _rel(cx, tooth.bbox[0], tooth.bbox[2])
    if rel_y < 0.35:
        return "coronal", rel_y, rel_x
    if is_molar and 0.35 <= rel_y < 0.70:
        return "furcation", rel_y, rel_x
    return "apical", rel_y, rel_x


def build_card(
    image: ImageRecord,
    lesion: Lesion,
    tooth_override: str | None = None,
) -> dict:
    """生成病灶卡 JSON；tooth_override 仅用于文本牙位错配扰动（只改牙位字段）。"""
    assert lesion.tooth_id, "uncertain 病灶不生成病灶卡（无 FDI 归属）"
    tooth = image.tooth_by_id(lesion.tooth_id)
    if tooth is None:
        raise ValueError(f"{image.image_id}/{lesion.lesion_id}: 归属牙位 {lesion.tooth_id} 不在检测结果中")
    from utils import toothfdi as F

    is_molar = F.is_molar(lesion.tooth_id)
    pos, rel_y, rel_x = classify_position(tooth, lesion, is_molar)
    position_source = "geometry"
    if _containment(lesion.bbox, tooth.bbox) >= 0.75:
        prior = PRIOR_POSITION.get(lesion.category)
        if prior:
            pos, position_source = prior, "category_prior"

    lw = max(1e-6, lesion.bbox[2] - lesion.bbox[0])
    lh = max(1e-6, lesion.bbox[3] - lesion.bbox[1])
    tw = max(1e-6, tooth.bbox[2] - tooth.bbox[0])
    th = max(1e-6, tooth.bbox[3] - tooth.bbox[1])
    rw, rh = round(lw / tw, 3), round(lh / th, 3)
    rel = max(rw, rh)
    level = "small" if rel < 0.15 else ("medium" if rel < 0.35 else "large")

    fdi = tooth_override or lesion.tooth_id
    size_desc = (
        f"约 {lw:.0f}×{lh:.0f} 像素，占牙位框宽 {rw * 100:.0f}%、高 {rh * 100:.0f}%"
        f"（{SIZE_LABEL[level]}）"
    )
    return {
        "schema_version": CARD_SCHEMA,
        "image_id": image.image_id,
        "lesion_id": lesion.lesion_id,
        "tooth_fdi": fdi,
        "tooth_name": tooth_name(fdi),
        "lesion_category": lesion.category,
        "lesion_category_cn": CATEGORY_CN.get(lesion.category, lesion.category),
        "confidence": round(float(lesion.confidence), 2),
        "confidence_str": f"{float(lesion.confidence):.2f}",
        "position_relative": pos,
        "position_relative_cn": POSITION_LABEL[pos],
        "position_source": position_source,
        "center_rel_y": rel_y,
        "center_rel_x": rel_x,
        "size_px": [int(round(lw)), int(round(lh))],
        "size_ratio": [rw, rh],
        "size_level": level,
        "size_level_cn": SIZE_LABEL[level],
        "size_desc": size_desc,
        "tooth_bbox": [round(float(v), 1) for v in tooth.bbox],
        "lesion_bbox": [round(float(v), 1) for v in lesion.bbox],
    }


def render_card(card: dict) -> str:
    """唯一文本模板；文本与 JSON 的对应关系由此函数定义。"""
    src_note = "" if card.get("position_source", "geometry") == "geometry" else "整牙框级标注，按类别先验；"
    return (
        f"[病灶卡] image_id={card['image_id']} lesion_id={card['lesion_id']}\n"
        f"牙位: {card['tooth_fdi']} ({card['tooth_name']})\n"
        f"类别: {card['lesion_category_cn']} ({card['lesion_category']})\n"
        f"置信度: {card['confidence_str']}\n"
        f"位置: {card['position_relative_cn']} ({card['position_relative']}，"
        f"{src_note}中心相对牙位框 y={card['center_rel_y']:.2f})\n"
        f"尺寸: {card['size_desc']}"
    )


def render_image_block(cards: list[dict]) -> str:
    return "\n\n".join(render_card(c) for c in cards)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="病灶卡生成（文本 + JSON）")
    ap.add_argument("--detection-dir", default=None, help="检测 JSON 目录，默认 results/.../detection")
    ap.add_argument("--out", default=None, help="病灶卡根目录，默认 results/.../lesion_cards")
    ap.add_argument("--image-ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    C.ensure_dirs(cfg)
    det_dir = Path(args.detection_dir or cfg.out_detection)
    out_root = Path(args.out or cfg.out_cards)
    json_dir, text_dir = out_root / "json", out_root / "text"
    json_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    files = iter_detection_files(str(det_dir), limit=args.limit)
    if args.image_ids:
        want = {s.strip() for s in args.image_ids.split(",") if s.strip()}
        files = [f for f in files if f.stem in want]
    if not files:
        print(f"[cards] 未找到检测结果: {det_dir}")
        return 2

    index_rows = []
    skipped = []
    for f in files:
        obj = load_json(f)
        rec = record_from_json(obj)
        cards = []
        for les in rec.lesions:
            if not les.tooth_id:
                skipped.append({"image_id": rec.image_id, "lesion_id": les.lesion_id, "reason": "uncertain 无 FDI"})
                continue
            cards.append(build_card(rec, les))
        cards.sort(key=lambda c: c["lesion_id"])
        payload = {
            "schema_version": CARD_SCHEMA,
            "image_id": rec.image_id,
            "card_count": len(cards),
            "cards": cards,
        }
        dump(payload, json_dir / f"{rec.image_id}.json")
        text = render_image_block(cards)
        (text_dir / f"{rec.image_id}.txt").write_text(text + ("\n" if text else ""), encoding="utf-8", newline="\n")
        for c in cards:
            index_rows.append(
                {
                    "image_id": c["image_id"],
                    "lesion_id": c["lesion_id"],
                    "tooth_fdi": c["tooth_fdi"],
                    "lesion_category": c["lesion_category"],
                    "confidence": c["confidence_str"],
                    "position_relative": c["position_relative"],
                    "size_level": c["size_level"],
                }
            )

    with open(out_root / "cards_index.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["image_id", "lesion_id", "tooth_fdi", "lesion_category", "confidence", "position_relative", "size_level"],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(sorted(index_rows, key=lambda r: (r["image_id"], r["lesion_id"])))

    if skipped:
        with open(out_root / "cards_skipped.jsonl", "w", encoding="utf-8", newline="\n") as f:
            import json as _j

            for s in skipped:
                f.write(_j.dumps(s, ensure_ascii=False) + "\n")

    print(f"[cards] {len(files)} 张图 -> {len(index_rows)} 张病灶卡；跳过 uncertain {len(skipped)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
