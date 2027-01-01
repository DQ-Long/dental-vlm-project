"""内部统一数据格式（COCO / YOLO / 检测结果均收敛到这里）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BBox = tuple[float, float, float, float]

LESION_CATEGORY_ALIASES = {
    "periapical_radiolucency": ("periapical", "periapical_lesion", "apical", "根尖周", "透射"),
    "caries": ("caries", "龋"),
    "deep_caries": ("deep_caries", "深龋"),
    "impacted_tooth": ("impacted", "阻生"),
}


@dataclass
class Tooth:
    tooth_id: str                      # FDI 两位数，如 "36"
    bbox: BBox
    confidence: float = 1.0
    source: str = "gt"                 # gt | yolo

    def as_json(self) -> dict[str, Any]:
        return {
            "tooth_id": self.tooth_id,
            "bbox": [round(v, 1) for v in self.bbox],
            "confidence": round(self.confidence, 4),
        }


@dataclass
class Lesion:
    lesion_id: str
    category: str
    bbox: BBox
    confidence: float = 1.0
    tooth_id: str | None = None
    pairing_status: str = "uncertain"  # assigned | uncertain
    distance_px: float | None = None
    overlap_ratio: float | None = None
    pairing_score: float | None = None
    score_margin: float | None = None
    source: str = "gt"

    def as_json(self) -> dict[str, Any]:
        return {
            "lesion_id": self.lesion_id,
            "category": self.category,
            "bbox": [round(v, 1) for v in self.bbox],
            "confidence": round(self.confidence, 4),
            "tooth_id": self.tooth_id,
            "pairing_status": self.pairing_status,
            "distance_px": None if self.distance_px is None else round(self.distance_px, 2),
            "overlap_ratio": None if self.overlap_ratio is None else round(self.overlap_ratio, 4),
        }


@dataclass
class ImageRecord:
    image_id: str
    path: str
    width: int
    height: int
    teeth: list[Tooth] = field(default_factory=list)
    lesions: list[Lesion] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    def tooth_by_id(self, tooth_id: str | None) -> Tooth | None:
        if tooth_id is None:
            return None
        for t in self.teeth:
            if t.tooth_id == tooth_id:
                return t
        return None

    def lesion_by_id(self, lesion_id: str) -> Lesion | None:
        for l in self.lesions:
            if l.lesion_id == lesion_id:
                return l
        return None
