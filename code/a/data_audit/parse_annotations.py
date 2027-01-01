# -*- coding: utf-8 -*-
"""
parse_annotations.py —— DENTEX 标注解析与统计（同学A · 阶段1 核心任务1）。

实测 DENTEX 真实结构（training_data/ 下）：
  quadrant/                     train_quadrant.json                    (COCO: images/annotations/categories)
  quadrant_enumeration/         train_quadrant_enumeration.json        (COCO: categories_1/2)
  quadrant-enumeration-disease/ train_quadrant_enumeration_disease.json(COCO: categories_1/2/3)
  各子集图片在 <子集>/xrays/*.png

真实类别映射（id -> name）：
  categories_1(象限): 0->'1',1->'2',2->'3',3->'4'           (象限 = id+1)
  categories_2(牙位): 0->'1'..7->'8'                         (牙位 = id+1)
  categories_3(病灶): 0->'Impacted',1->'Caries',2->'Periapical Lesion',3->'Deep Caries'
  FDI = 象限*10 + 牙位

输出：
  data/parsed/images.csv / annotations.csv
  results/phase1/annotation_stats.{csv,json}
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

from common import (
    DATA_PARSED,
    RES_P1,
    SUBSET_DISEASE,
    SUBSET_ENUMERATION,
    ensure_dirs,
    fdi_of,
    load_json,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------------------
# 类别名归一化（病灶四分类）
# ---------------------------------------------------------------------------
_DIAG_SYNONYMS = {
    "caries": "caries",
    "shallow caries": "caries",
    "deep caries": "deep_caries",
    "deepcaries": "deep_caries",
    "periapical": "periapical_lesion",
    "periapical lesion": "periapical_lesion",
    "periapicallesion": "periapical_lesion",
    "apical lesion": "periapical_lesion",
    "impacted": "impacted_tooth",
    "impacted tooth": "impacted_tooth",
    "impactedtooth": "impacted_tooth",
    "impaction": "impacted_tooth",
}


def norm_diagnosis(name) -> str | None:
    if name is None:
        return None
    s = str(name).strip().lower()
    s = re.sub(r"[_\-\s]+", " ", s).strip()
    if s in _DIAG_SYNONYMS:
        return _DIAG_SYNONYMS[s]
    for key, val in _DIAG_SYNONYMS.items():
        if key in s:
            return val
    return None


def _to_int(name) -> int | None:
    if name is None:
        return None
    if isinstance(name, (int, float)):
        return int(name)
    m = re.search(r"\d+", str(name))
    return int(m.group()) if m else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 目录定位
# ---------------------------------------------------------------------------
def locate_subset(root: Path, candidates: tuple[str, ...]) -> Path | None:
    for p in root.rglob("*"):
        if p.is_dir() and any(p.name.lower() == c.lower() for c in candidates):
            return p
    for p in root.rglob("*"):
        if p.is_dir() and any(c in p.name.lower() for c in candidates):
            return p
    return None


def _load_cmap(data: dict, key: str) -> dict:
    m = {}
    if isinstance(data.get(key), list):
        for c in data[key]:
            if isinstance(c, dict) and "id" in c:
                m[c["id"]] = c.get("name")
    return m


# ---------------------------------------------------------------------------
# 解析（COCO 单文件）
# ---------------------------------------------------------------------------
def parse_subset(root: Path, subset_name: str) -> tuple[list, list]:
    images_rows: list = []
    ann_rows: list = []
    box_counter = 0

    # 找 COCO json（排除 .ipynb_checkpoints）
    jsons = [p for p in sorted(root.rglob("*.json")) if ".ipynb_checkpoints" not in str(p)]

    # 图片按文件名 -> 路径（真实结构在 <子集>/xrays/）
    imgs = sorted([p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS and ".ipynb_checkpoints" not in str(p)])
    img_by_name = {p.name: p for p in imgs}

    for jp in jsons:
        data = load_json(jp)
        if not (isinstance(data, dict) and "annotations" in data):
            continue

        cmap1 = _load_cmap(data, "categories_1") or _load_cmap(data, "categories")
        cmap2 = _load_cmap(data, "categories_2") or _load_cmap(data, "categories")
        cmap3 = _load_cmap(data, "categories_3") or _load_cmap(data, "categories")

        # 数值 id -> 文件名 stem
        id2stem = {}
        for img in data.get("images", []):
            fname = img.get("file_name", "")
            stem = Path(str(fname)).stem
            id2stem[img.get("id")] = stem

        # 图片表
        for img in data.get("images", []):
            fname = img.get("file_name", "")
            stem = Path(str(fname)).stem
            img_path = img_by_name.get(Path(str(fname)).name)
            sha = sha256_file(img_path) if img_path else ""
            images_rows.append({
                "image_id": stem, "subset": subset_name, "sha256": sha,
                "rel_path": str(img_path.relative_to(root)) if img_path else fname,
                "width": img.get("width"), "height": img.get("height"),
            })

        # 标注表
        for ann in data.get("annotations", []):
            if not isinstance(ann, dict):
                continue
            bbox = ann.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                continue
            x, y, w, h = (float(v) for v in bbox[:4])
            stem = id2stem.get(ann.get("image_id"), str(ann.get("image_id", "")))

            # 象限/牙位：优先走 cmap(name->int)，否则回退到原始 id（位置化时 id+1）
            raw_q = ann.get("category_id_1")
            raw_t = ann.get("category_id_2")
            q = _to_int(cmap1.get(raw_q, raw_q)) if cmap1 else (_to_int(raw_q) + 1 if _to_int(raw_q) is not None else None)
            t = _to_int(cmap2.get(raw_t, raw_t)) if cmap2 else (_to_int(raw_t) + 1 if _to_int(raw_t) is not None else None)

            # 病灶（category_id_3 可能为 int 或 list）
            raw_d = ann.get("category_id_3")
            dlist = raw_d if isinstance(raw_d, (list, tuple)) else [raw_d]
            diags_norm = sorted({dd for dd in
                                 (norm_diagnosis(cmap3.get(d, d) if cmap3 else d) for d in dlist) if dd})
            fdi = fdi_of(q, t) if q and t else None

            ann_rows.append({
                "image_id": stem, "subset": subset_name, "box_id": box_counter,
                "bbox_x": x, "bbox_y": y, "bbox_w": w, "bbox_h": h,
                "quadrant": q, "tooth_num": t, "fdi": fdi,
                "fdi_valid": bool(fdi), "diagnosis": "|".join(diags_norm),
                "diagnosis_valid": len(diags_norm) > 0,
            })
            box_counter += 1

    return images_rows, ann_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path("D:/dental-vlm-project/data/raw/dentex/training_data")))
    args = ap.parse_args()
    root = Path(args.root)
    ensure_dirs()

    if not root.exists():
        print(f"[错误] 找不到 {root}")
        sys.exit(2)

    disease_dir = locate_subset(root, (SUBSET_DISEASE, "quadrant-enumeration-disease", "disease"))
    enum_dir = locate_subset(root, (SUBSET_ENUMERATION, "quadrant_enumeration", "enumeration"))
    print(f"[定位] disease子集: {disease_dir}")
    print(f"[定位] enumeration子集: {enum_dir}")

    all_img, all_ann = [], []
    for subset_name, sdir in ((SUBSET_DISEASE, disease_dir), (SUBSET_ENUMERATION, enum_dir)):
        if sdir is None:
            continue
        im, an = parse_subset(sdir, subset_name)
        all_img += im
        all_ann += an
        print(f"[解析] {subset_name}: {len(im)} 图, {len(an)} 框")

    img_df = pd.DataFrame(all_img)
    ann_df = pd.DataFrame(all_ann)

    main_ann = ann_df[ann_df["subset"] == SUBSET_DISEASE]
    main_img = img_df[img_df["subset"] == SUBSET_DISEASE]

    n_img = main_img["image_id"].nunique()
    n_boxes = len(main_ann)
    n_lesion = int(main_ann["diagnosis_valid"].sum())
    fdi_valid_rate = float(main_ann["fdi_valid"].mean()) if len(main_ann) else None

    class_counts = {}
    for d in main_ann["diagnosis"].dropna():
        for c in d.split("|"):
            if c:
                class_counts[c] = class_counts.get(c, 0) + 1
    avg_boxes = round(n_boxes / n_img, 2) if n_img else 0.0

    # 落盘
    img_df.to_csv(DATA_PARSED / "images.csv", index=False)
    ann_df.to_csv(DATA_PARSED / "annotations.csv", index=False)

    with open(RES_P1 / "annotation_stats.json", "w", encoding="utf-8") as f:
        import json
        json.dump({
            "total_images": n_img, "total_tooth_boxes": n_boxes,
            "total_lesion_boxes": n_lesion, "lesion_class_distribution": class_counts,
            "avg_boxes_per_image": avg_boxes, "fdi_valid_rate": fdi_valid_rate,
            "subsets": {"disease": int(len(main_img)), "enumeration": int(len(img_df[img_df['subset'] == SUBSET_ENUMERATION]))},
        }, f, ensure_ascii=False, indent=2)
    with open(RES_P1 / "annotation_stats.csv", "w", encoding="utf-8") as f:
        f.write("指标,数值\n")
        f.write(f"总图数(病灶子集),{n_img}\n")
        f.write(f"牙位框数,{n_boxes}\n")
        f.write(f"病灶框数,{n_lesion}\n")
        f.write(f"每图平均框数,{avg_boxes}\n")
        f.write(f"FDI合法率,{fdi_valid_rate}\n")
        for c, v in sorted(class_counts.items()):
            f.write(f"病灶类别_{c},{v}\n")

    print("\n==== 解析统计 ====")
    print(f"  总图数(病灶子集): {n_img}")
    print(f"  牙位框数: {n_boxes}")
    print(f"  病灶框数: {n_lesion}")
    print(f"  FDI合法率: {fdi_valid_rate}")
    print(f"  每图平均框数: {avg_boxes}")
    print(f"  病灶类别分布: {class_counts}")
    print(f"\n[完成] images.csv / annotations.csv -> {DATA_PARSED}")
    print(f"[完成] 统计 -> {RES_P1 / 'annotation_stats.csv'}")


if __name__ == "__main__":
    main()
