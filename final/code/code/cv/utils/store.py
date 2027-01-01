"""检测结果 JSON <-> 内部对象的往返读写。"""
from __future__ import annotations

import json
from pathlib import Path

from .types import ImageRecord, Lesion, Tooth


def iter_detection_files(detection_dir: str, limit: int | None = None, image_id: str | None = None) -> list[Path]:
    files = sorted(Path(detection_dir).glob("*.json"))
    if image_id:
        files = [f for f in files if f.stem == image_id]
    if limit:
        files = files[: int(limit)]
    return files


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def record_from_json(obj: dict) -> ImageRecord:
    """把 v1 检测 JSON 还原成内部对象（含配对结果）。"""
    size = obj.get("image_size") or {}
    rec = ImageRecord(
        image_id=obj["image_id"],
        path=obj.get("image_path", ""),
        width=int(size.get("width", 0)),
        height=int(size.get("height", 0)),
    )
    for t in obj.get("teeth", []):
        rec.teeth.append(
            Tooth(tooth_id=t["tooth_id"], bbox=tuple(t["bbox"]), confidence=float(t.get("confidence", 1.0)))
        )
    for l in obj.get("lesions", []):
        rec.lesions.append(
            Lesion(
                lesion_id=l["lesion_id"],
                category=l["category"],
                bbox=tuple(l["bbox"]),
                confidence=float(l.get("confidence", 1.0)),
                tooth_id=l.get("tooth_id"),
                pairing_status=l.get("pairing_status", "uncertain"),
                distance_px=l.get("distance_px"),
                overlap_ratio=l.get("overlap_ratio"),
            )
        )
    rec.teeth.sort(key=lambda t: (int(t.tooth_id[0]), int(t.tooth_id[1])))
    return rec
