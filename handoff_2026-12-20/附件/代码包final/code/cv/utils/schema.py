"""JSON 接口规范 v1：字段白名单、构造器与严格校验器。

"严格" 的含义：每个对象的键集合必须与白名单**完全相等** —— 多一个字段、少一个字段都判不合格。
白名单同步落在 config/schema_v1.json，供 A/C 同学程序化读取。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "v1"

IMAGE_KEYS = {
    "schema_version",
    "image_id",
    "image_path",
    "image_size",
    "detector",
    "teeth",
    "lesions",
    "timing_ms",
}
IMAGE_SIZE_KEYS = {"width", "height"}
DETECTOR_KEYS = {"backend", "weights", "imgsz", "conf", "iou"}
TOOTH_KEYS = {"tooth_id", "bbox", "confidence"}
LESION_KEYS = {
    "lesion_id",
    "category",
    "bbox",
    "confidence",
    "tooth_id",
    "pairing_status",
    "distance_px",
    "overlap_ratio",
}
TIMING_KEYS = {"preprocess", "inference", "postprocess", "total"}

PAIRING_STATUS = {"assigned", "uncertain"}


def build_detection(
    image_id: str,
    image_path: str,
    width: int,
    height: int,
    teeth: list[dict],
    lesions: list[dict],
    detector: dict,
    timing: dict,
) -> dict[str, Any]:
    """按 v1 白名单组装单图检测结果（只输出白名单字段）。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "image_id": image_id,
        "image_path": str(image_path).replace("\\", "/"),
        "image_size": {"width": int(width), "height": int(height)},
        "detector": {
            "backend": detector.get("backend", "gt"),
            "weights": detector.get("weights", "n/a"),
            "imgsz": int(detector.get("imgsz", 0)),
            "conf": float(detector.get("conf", 0.0)),
            "iou": float(detector.get("iou", 0.0)),
        },
        "teeth": [dict(t) for t in teeth],
        "lesions": [dict(l) for l in lesions],
        "timing_ms": {
            "preprocess": round(float(timing.get("preprocess", 0.0)), 2),
            "inference": round(float(timing.get("inference", 0.0)), 2),
            "postprocess": round(float(timing.get("postprocess", 0.0)), 2),
            "total": round(float(timing.get("total", 0.0)), 2),
        },
    }


def validate_detection(obj: dict[str, Any]) -> list[str]:
    """返回错误列表；空列表 = 合规。"""
    errs: list[str] = []

    def keyset(name: str, d: Any, expected: set[str]) -> None:
        if not isinstance(d, dict):
            errs.append(f"{name}: 不是对象")
            return
        got = set(d.keys())
        if got - expected:
            errs.append(f"{name}: 多余字段 {sorted(got - expected)}")
        if expected - got:
            errs.append(f"{name}: 缺失字段 {sorted(expected - got)}")

    keyset("root", obj, IMAGE_KEYS)
    if not isinstance(obj, dict):
        return errs

    if obj.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version 应为 {SCHEMA_VERSION}")

    iid = obj.get("image_id")
    if not isinstance(iid, str) or not iid:
        errs.append("image_id 必须为非空字符串")

    keyset("image_size", obj.get("image_size", {}), IMAGE_SIZE_KEYS)
    keyset("detector", obj.get("detector", {}), DETECTOR_KEYS)
    keyset("timing_ms", obj.get("timing_ms", {}), TIMING_KEYS)

    teeth = obj.get("teeth", [])
    if not isinstance(teeth, list):
        errs.append("teeth 必须是数组")
        teeth = []
    seen_tooth: set[str] = set()
    for i, t in enumerate(teeth):
        keyset(f"teeth[{i}]", t, TOOTH_KEYS)
        if not isinstance(t, dict):
            continue
        tid = t.get("tooth_id")
        if not (isinstance(tid, str) and len(tid) == 2 and tid.isdigit()):
            errs.append(f"teeth[{i}].tooth_id 非 FDI 两位数: {tid!r}")
        elif tid in seen_tooth:
            errs.append(f"teeth[{i}].tooth_id 重复: {tid}")
        else:
            seen_tooth.add(tid)
        if not _is_bbox(t.get("bbox")):
            errs.append(f"teeth[{i}].bbox 非法")
        if not _is_conf(t.get("confidence")):
            errs.append(f"teeth[{i}].confidence 不在 [0,1]")

    lesions = obj.get("lesions", [])
    if not isinstance(lesions, list):
        errs.append("lesions 必须是数组")
        lesions = []
    seen_lesion: set[str] = set()
    for i, l in enumerate(lesions):
        keyset(f"lesions[{i}]", l, LESION_KEYS)
        if not isinstance(l, dict):
            continue
        lid = l.get("lesion_id")
        if not (isinstance(lid, str) and lid):
            errs.append(f"lesions[{i}].lesion_id 非法")
        elif lid in seen_lesion:
            errs.append(f"lesions[{i}].lesion_id 重复: {lid}")
        else:
            seen_lesion.add(lid)
        if not _is_bbox(l.get("bbox")):
            errs.append(f"lesions[{i}].bbox 非法")
        if not _is_conf(l.get("confidence")):
            errs.append(f"lesions[{i}].confidence 不在 [0,1]")
        if l.get("category") in (None, ""):
            errs.append(f"lesions[{i}].category 为空")
        status = l.get("pairing_status")
        if status not in PAIRING_STATUS:
            errs.append(f"lesions[{i}].pairing_status 非法: {status!r}")
        tid = l.get("tooth_id")
        if status == "assigned":
            if not (isinstance(tid, str) and tid in seen_tooth):
                errs.append(f"lesions[{i}] assigned 但 tooth_id={tid!r} 不在 teeth 中")
        elif status == "uncertain" and tid is not None:
            errs.append(f"lesions[{i}] uncertain 但 tooth_id={tid!r} 非 null")
    return errs


def _is_bbox(v: Any) -> bool:
    return (
        isinstance(v, (list, tuple))
        and len(v) == 4
        and all(isinstance(x, (int, float)) for x in v)
        and v[2] > v[0]
        and v[3] > v[1]
    )


def _is_conf(v: Any) -> bool:
    return isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0


def dump(obj: Any, path: str | Path) -> None:
    """稳定的 JSON 落盘（UTF-8、缩进 2、键顺序保持构造顺序）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_schema_file(path: str | Path) -> None:
    spec = {
        "schema_version": SCHEMA_VERSION,
        "root_keys": sorted(IMAGE_KEYS),
        "image_size_keys": sorted(IMAGE_SIZE_KEYS),
        "detector_keys": sorted(DETECTOR_KEYS),
        "tooth_keys": sorted(TOOTH_KEYS),
        "lesion_keys": sorted(LESION_KEYS),
        "timing_keys": sorted(TIMING_KEYS),
        "pairing_status_enum": sorted(PAIRING_STATUS),
        "rules": [
            "每个对象的键集合必须与白名单完全相等（无多余、无缺失）",
            "teeth[].tooth_id 必须是 FDI 两位数且同一图内唯一",
            "lesions[].tooth_id 为 null 当且仅当 pairing_status == uncertain",
            "lesions[].tooth_id 非 null 时必须出现在同图 teeth 中",
            "confidence 取值 [0,1]；bbox 为 [x1,y1,x2,y2] 且 x2>x1, y2>y1",
        ],
    }
    dump(spec, path)
