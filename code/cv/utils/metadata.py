"""元数据全链路追踪：perturb_id 规则、字段表、确定性 CSV 汇总。

确定性要求（监测点 5："相同输入二次运行结果完全一致"）：
- 行按 (source_image_id, lesion_id, perturb_type, perturb_param, perturb_id) 排序；
- 不写任何墙钟时间戳 / 临时绝对路径 / 随机 id；
- 浮点统一保留 4 位小数再格式化，避免平台差异。
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

# 前 14 列为提示词强制字段，其后为扩展列（便于 H1 统计分析）
COLUMNS: list[str] = [
    "source_image_id",
    "perturb_id",
    "perturb_type",
    "perturb_param",
    "bbox_original",
    "bbox_perturbed",
    "iou_before_after",
    "center_offset_px",
    "scale_ratio",
    "cross_boundary",
    "edge_clip",
    "original_tooth",
    "perturbed_tooth",
    "detection_confidence",
    # --- 扩展列 ---
    "lesion_id",
    "lesion_category",
    "translate_direction",
    "translate_offset_pct",
    "translate_basis",
    "translate_sign",
    "area_ratio",
    "boundary_x",
    "neighbor_tooth",
    "mislabel_type",
    "edge_clip_sides",
    "image_width",
    "image_height",
    "run_seed",
]

# 语义占位符：不适用（而非空值）
NA = "n/a"


def num(value: Any, nd: int = 4) -> str:
    """稳定数值格式：0 -> "0"，0.812345 -> "0.8123"，整数不带小数点。"""
    if value is None:
        return NA
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    v = round(float(value), nd)
    if v == 0:
        return "0"
    s = f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return s or "0"


def boolstr(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return NA
    return str(value)


def make_perturb_id(image_id: str, lesion_id: str, ptype: str, param: int | str) -> str:
    """image_id_lesionId_类型_参数编号，例：case001_L1_translate_03。"""
    p = str(param)
    if p.isdigit():
        p = f"{int(p):02d}"
    return f"{image_id}_{lesion_id}_{ptype}_{p}"


def build_row(**kw: Any) -> dict[str, str]:
    """按 COLUMNS 组装一行；任何字段缺失直接报错（保证 100% 完整率）。"""
    missing = [c for c in COLUMNS if c not in kw]
    if missing:
        raise KeyError(f"元数据缺失字段: {missing}")
    extra = [k for k in kw if k not in COLUMNS]
    if extra:
        raise KeyError(f"元数据存在未知字段: {extra}")
    row: dict[str, str] = {}
    for c in COLUMNS:
        v = kw[c]
        if v is None:
            raise ValueError(f"元数据字段 {c} 为 None（禁止空值，不适用请用 '{NA}'）")
        s = v if isinstance(v, str) else num(v)
        if s == "":
            raise ValueError(f"元数据字段 {c} 为空字符串")
        row[c] = s
    return row


def sort_key(row: dict[str, str]) -> tuple:
    return (
        row.get("source_image_id", ""),
        row.get("lesion_id", ""),
        row.get("perturb_type", ""),
        int(row.get("perturb_param", "0") or 0),
        row.get("perturb_id", ""),
    )


def write_csv(rows: list[dict[str, str]], path: str | Path) -> str:
    """汇总总表；删除旧文件后重写，保证二次运行结果一致。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.unlink()
    rows = sorted(rows, key=sort_key)
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return str(p)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def filter_rows(rows: list[dict[str, str]], image_id: str | None = None, ptype: str | None = None):
    out = rows
    if image_id:
        out = [r for r in out if r["source_image_id"] == image_id]
    if ptype:
        out = [r for r in out if r["perturb_type"] == ptype]
    return out
