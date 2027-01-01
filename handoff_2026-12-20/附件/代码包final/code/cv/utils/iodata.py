"""数据集加载：COCO JSON 与 YOLO TXT -> 统一内部格式。

原则（对应提示词"标注解析失败：记录失败样本 ID 与原因，输出错误清单，不静默跳过"）：
- 每个无法解析的样本/标注都写入 ImageRecord.errors，并汇总成 errors.jsonl；
- 类别名必须是合法 FDI 两位数（牙位）或已知病灶别名，否则记错误并跳过该标注。
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from . import geometry as G
from .types import LESION_CATEGORY_ALIASES, ImageRecord, Lesion, Tooth

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
LESION_ALIAS_TO_CANON: dict[str, str] = {}
for canon, aliases in LESION_CATEGORY_ALIASES.items():
    LESION_ALIAS_TO_CANON[canon] = canon
    for a in aliases:
        LESION_ALIAS_TO_CANON[a.lower()] = canon


def _classify(name: str) -> tuple[str, str] | None:
    """返回 ("tooth", "36") 或 ("lesion", "periapical_radiolucency")，无法识别返回 None。"""
    raw = str(name).strip()
    if len(raw) == 2 and raw.isdigit() and 1 <= int(raw[0]) <= 4 and 1 <= int(raw[1]) <= 8:
        return ("tooth", raw)
    key = raw.lower().replace("-", "_").replace(" ", "_")
    if key in LESION_ALIAS_TO_CANON:
        return ("lesion", LESION_ALIAS_TO_CANON[key])
    for alias, canon in LESION_ALIAS_TO_CANON.items():
        if alias and alias in key:
            return ("lesion", canon)
    return None


def _image_index(images_dir: str) -> dict[str, str]:
    idx: dict[str, str] = {}
    root = Path(images_dir)
    if not root.is_dir():
        return idx
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            idx[p.stem] = str(p)
    return idx


def _size_of(path: str) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.width, im.height


def load_coco(annotations_dir: str, images_dir: str) -> tuple[dict[str, ImageRecord], list[dict]]:
    """读取 annotations 目录下所有 COCO json（可多文件合并）。"""
    records: dict[str, ImageRecord] = {}
    errors: list[dict] = []
    ann_dir = Path(annotations_dir)
    if not ann_dir.is_dir():
        return records, [{"image_id": None, "reason": f"标注目录不存在: {annotations_dir}"}]

    img_idx = _image_index(images_dir)
    files = sorted(ann_dir.glob("*.json"))
    if not files:
        errors.append({"image_id": None, "reason": f"{annotations_dir} 下无 json 标注"})

    for jf in files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            errors.append({"image_id": None, "reason": f"{jf.name} 解析失败: {exc}"})
            continue
        if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
            errors.append({"image_id": None, "reason": f"{jf.name} 不是 COCO 结构"})
            continue

        cats = {int(c["id"]): str(c.get("name", "")) for c in data.get("categories", [])}
        by_image: dict[int, list[dict]] = {}
        for a in data.get("annotations", []):
            by_image.setdefault(int(a.get("image_id", -1)), []).append(a)

        for im in data["images"]:
            iid_num = int(im.get("id", -1))
            fname = str(im.get("file_name", ""))
            stem = Path(fname).stem
            image_id = stem or f"img{iid_num}"
            path = img_idx.get(stem) or (str(Path(images_dir) / fname) if fname else "")
            if not path or not Path(path).is_file():
                errors.append({"image_id": image_id, "reason": f"图像缺失: {fname}"})
                continue
            try:
                w, h = int(im.get("width") or 0), int(im.get("height") or 0)
                if w <= 0 or h <= 0:
                    w, h = _size_of(path)
            except Exception as exc:
                errors.append({"image_id": image_id, "reason": f"图像无法打开: {exc}"})
                continue

            rec = records.get(image_id) or ImageRecord(image_id=image_id, path=path, width=w, height=h)
            rec.path, rec.width, rec.height = path, w, h

            anns = sorted(by_image.get(iid_num, []), key=lambda a: int(a.get("id", 0)))
            for a in anns:
                cname = cats.get(int(a.get("category_id", -1)), "")
                kind = _classify(cname)
                if kind is None:
                    errors.append(
                        {
                            "image_id": image_id,
                            "annotation_id": a.get("id"),
                            "reason": f"未知类别名 '{cname}'，无法映射到 FDI 牙位或病灶类别",
                        }
                    )
                    continue
                bx = a.get("bbox")
                if not (isinstance(bx, (list, tuple)) and len(bx) == 4):
                    errors.append({"image_id": image_id, "annotation_id": a.get("id"), "reason": "bbox 非 4 元组"})
                    continue
                try:
                    bbox = G.xywh_to_xyxy(*[float(v) for v in bx])
                    bbox, clipped = G.clip_bbox(bbox, w, h)
                except Exception as exc:
                    errors.append({"image_id": image_id, "annotation_id": a.get("id"), "reason": f"bbox 非法: {exc}"})
                    continue
                if clipped:
                    errors.append(
                        {
                            "image_id": image_id,
                            "annotation_id": a.get("id"),
                            "reason": f"bbox 越界已截断: {clipped}",
                            "level": "warn",
                        }
                    )
                conf = float(a.get("score", 1.0))
                if kind[0] == "tooth":
                    if any(t.tooth_id == kind[1] for t in rec.teeth):
                        errors.append(
                            {"image_id": image_id, "annotation_id": a.get("id"), "reason": f"牙位重复标注 {kind[1]}"}
                        )
                        continue
                    rec.teeth.append(Tooth(tooth_id=kind[1], bbox=bbox, confidence=conf, source="gt"))
                else:
                    rec.lesions.append(
                        Lesion(
                            lesion_id=f"L{len(rec.lesions) + 1}",
                            category=kind[1],
                            bbox=bbox,
                            confidence=conf,
                            source="gt",
                        )
                    )
            records[image_id] = rec

    for rec in records.values():
        rec.teeth.sort(key=lambda t: (int(t.tooth_id[0]), int(t.tooth_id[1])))
        rec.errors.extend([e for e in errors if e.get("image_id") == rec.image_id])
    return dict(sorted(records.items())), errors


def load_yolo(labels_dir: str, images_dir: str, classes_file: str | None = None) -> tuple[dict[str, ImageRecord], list[dict]]:
    """读取 YOLO 归一化 TXT（cls cx cy w h）与 classes.txt 获得类别名。"""
    records: dict[str, ImageRecord] = {}
    errors: list[dict] = []
    lab_dir = Path(labels_dir)
    if not lab_dir.is_dir():
        return records, [{"image_id": None, "reason": f"标签目录不存在: {labels_dir}"}]

    cf = Path(classes_file) if classes_file else lab_dir / "classes.txt"
    class_names: list[str] = []
    if cf.is_file():
        class_names = [ln.strip() for ln in cf.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        errors.append({"image_id": None, "reason": f"缺少类别文件: {cf}", "level": "warn"})

    img_idx = _image_index(images_dir)
    for txt in sorted(lab_dir.glob("*.txt")):
        if txt.name == "classes.txt":
            continue
        image_id = txt.stem
        path = img_idx.get(image_id)
        if not path:
            errors.append({"image_id": image_id, "reason": "标签存在但找不到对应图像"})
            continue
        try:
            w, h = _size_of(path)
        except Exception as exc:
            errors.append({"image_id": image_id, "reason": f"图像无法打开: {exc}"})
            continue
        rec = ImageRecord(image_id=image_id, path=path, width=w, height=h)

        for lineno, line in enumerate(txt.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                errors.append({"image_id": image_id, "line": lineno, "reason": f"字段数 {len(parts)} != 5"})
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, bw, bh = (float(v) for v in parts[1:])
            except Exception as exc:
                errors.append({"image_id": image_id, "line": lineno, "reason": f"数值解析失败: {exc}"})
                continue
            if cls < 0 or cls >= len(class_names):
                errors.append({"image_id": image_id, "line": lineno, "reason": f"类别索引 {cls} 越界"})
                continue
            kind = _classify(class_names[cls])
            if kind is None:
                errors.append({"image_id": image_id, "line": lineno, "reason": f"未知类别名 '{class_names[cls]}'"})
                continue
            bbox = G.xywh_to_xyxy((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h)
            bbox, clipped = G.clip_bbox(bbox, w, h)
            if clipped:
                errors.append({"image_id": image_id, "line": lineno, "reason": f"bbox 越界已截断: {clipped}", "level": "warn"})
            if kind[0] == "tooth":
                if any(t.tooth_id == kind[1] for t in rec.teeth):
                    errors.append({"image_id": image_id, "line": lineno, "reason": f"牙位重复标注 {kind[1]}"})
                    continue
                rec.teeth.append(Tooth(tooth_id=kind[1], bbox=bbox, source="gt"))
            else:
                rec.lesions.append(
                    Lesion(lesion_id=f"L{len(rec.lesions) + 1}", category=kind[1], bbox=bbox, source="gt")
                )
        rec.teeth.sort(key=lambda t: (int(t.tooth_id[0]), int(t.tooth_id[1])))
        rec.errors.extend([e for e in errors if e.get("image_id") == rec.image_id])
        records[image_id] = rec
    return dict(sorted(records.items())), errors


def load_dataset(
    fmt: str, images_dir: str, annotations_dir: str, labels_dir: str, classes_file: str | None = None
) -> tuple[dict[str, ImageRecord], list[dict]]:
    fmt = (fmt or "coco").lower()
    if fmt == "coco":
        return load_coco(annotations_dir, images_dir)
    if fmt == "yolo":
        return load_yolo(labels_dir, images_dir, classes_file)
    raise ValueError(f"不支持的标注格式: {fmt}（可选 coco | yolo）")
