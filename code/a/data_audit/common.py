# -*- coding: utf-8 -*-
"""
common.py —— 同学A（数据质控/统计）共用常量与工具函数。

说明：
- 本模块只依赖标准库 + pandas/numpy（本地CPU运行，符合合规红线）。
- 影像与标注只读本地目录，绝不外发；仅纯文本统计结果可交给校内API润色。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Windows 控制台默认 GBK，打印 ✅/❌ 等字符会崩；统一改为 UTF-8（仅影响控制台，文件本就是 UTF-8）
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

# ---------------------------------------------------------------------------
# 路径常量（统一目录规范）
# ---------------------------------------------------------------------------
ROOT = Path("D:/dental-vlm-project")
DATA_RAW = ROOT / "data" / "raw"
DATA_RAW_DENTEX = DATA_RAW / "dentex"        # Zenodo 解压目录
DATA_RAW_DENTEX_HF = DATA_RAW / "dentex_hf"  # HuggingFace 备选目录
ZIP_DIR = DATA_RAW / "_zips"
DATA_SPLITS = ROOT / "data" / "splits"
DATA_PARSED = ROOT / "data" / "parsed"       # 解析后的统一标注表

CODE_AUDIT = ROOT / "code" / "data_audit"
CODE_STATS = ROOT / "code" / "stats"

RES_P1 = ROOT / "results" / "phase1"
RES_P2 = ROOT / "results" / "phase2"
RES_P3 = ROOT / "results" / "phase3"
RES_P4 = ROOT / "results" / "phase4"


def ensure_dirs() -> None:
    for p in (DATA_SPLITS, DATA_PARSED, RES_P1, RES_P2, RES_P3, RES_P4):
        p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# DENTEX 分级子集目录名（可能出现多种命名，逐一探测）
# ---------------------------------------------------------------------------
SUBSET_QUADRANT = "quadrant"                          # (a) 象限分割 693
SUBSET_ENUMERATION = "quadrant_enumeration"           # (b) 象限+牙位 634
SUBSET_DISEASE = "quadrant_enumeration_disease"       # (c) 象限+牙位+病灶 1005
SUBSET_UNLABELLED = "unlabelled"                      # 无标注预训练 1571

# 疾病类别（DENTEX 官方四分类）
LESION_CLASSES = {
    1: "caries",            # 龋齿
    2: "deep_caries",       # 深龋
    3: "periapical_lesion", # 根尖周病变
    4: "impacted_tooth",    # 阻生牙
}
LESION_CLASSES_CN = {
    "caries": "龋齿",
    "deep_caries": "深龋",
    "periapical_lesion": "根尖周病变",
    "impacted_tooth": "阻生牙",
}

# FDI 牙位：象限 1-4 × 牙位 1-8；成人恒牙有效编号 11-48（排除 0 与 >8 的牙位）
QUADRANTS = {1, 2, 3, 4}
TOOTH_POS = {1, 2, 3, 4, 5, 6, 7, 8}
VALID_FDI = {q * 10 + t for q in QUADRANTS for t in TOOTH_POS}


def fdi_of(quadrant: int, tooth: int) -> Optional[int]:
    """由象限与牙位号合成 FDI 编号（两位数字），非法返回 None。"""
    try:
        q, t = int(quadrant), int(tooth)
    except (TypeError, ValueError):
        return None
    fdi = q * 10 + t
    return fdi if fdi in VALID_FDI else None


def is_valid_fdi(fdi: Any) -> bool:
    try:
        return int(fdi) in VALID_FDI
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# JSON 读写
# ---------------------------------------------------------------------------
def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 候选标注字段（解析器据此自适应，避免硬编码官方格式）
# ---------------------------------------------------------------------------
FIELD_BBOX = ("bbox", "box", "boxes")
FIELD_Q = ("category_id_1", "quadrant", "quadrant_id", "q")
FIELD_ENUM = ("category_id_2", "enumeration", "tooth", "tooth_id", "number")
FIELD_DIAG = ("category_id_3", "diagnosis", "disease", "disease_id", "label")


def pick(obj: Dict, candidates: tuple) -> Any:
    for c in candidates:
        if c in obj:
            return obj[c]
    return None
