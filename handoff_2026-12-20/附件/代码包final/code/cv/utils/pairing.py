"""病灶 -> 牙位配对。

规则：候选 = 与病灶框有重叠，或中心距 <= ratio*牙位框宽 的牙位框；
打分 = w_overlap*重叠比例 + w_distance*exp(-d / (factor*牙宽))；
最高分不足阈值、或与次高分差距不足 -> uncertain（不强行分配）。
"""
from __future__ import annotations

import math

from . import geometry as G
from .types import BBox, Lesion, Tooth


def _score(lesion_bbox: BBox, tooth_bbox: BBox, pcfg: dict) -> tuple[float, float, float]:
    ov = G.overlap_ratio(lesion_bbox, tooth_bbox)
    d = G.distance_point_to_bbox(G.center(lesion_bbox), tooth_bbox)
    tw = max(1.0, G.width(tooth_bbox))
    decay = math.exp(-d / max(1e-6, float(pcfg.get("dist_norm_factor", 0.5)) * tw))
    score = float(pcfg.get("w_overlap", 0.6)) * ov + float(pcfg.get("w_distance", 0.4)) * decay
    return round(score, 6), round(d, 3), round(ov, 6)


def assign_lesion(
    lesion: Lesion, teeth: list[Tooth], pcfg: dict
) -> dict:
    """返回 {tooth_id, pairing_status, pairing_score, score_margin, distance_px, overlap_ratio, candidates}。"""
    if not teeth:
        return {
            "tooth_id": None,
            "pairing_status": "uncertain",
            "pairing_score": 0.0,
            "score_margin": 0.0,
            "distance_px": None,
            "overlap_ratio": None,
            "candidates": 0,
        }

    max_dist_ratio = float(pcfg.get("candidate_max_dist_ratio", 1.5))
    scored: list[tuple[float, Tooth, float, float]] = []
    for t in teeth:
        tw = max(1.0, G.width(t.bbox))
        d = G.distance_point_to_bbox(G.center(lesion.bbox), t.bbox)
        has_overlap = G.intersection_area(lesion.bbox, t.bbox) > 0
        if not has_overlap and d > max_dist_ratio * tw:
            continue
        s, dd, ov = _score(lesion.bbox, t.bbox, pcfg)
        scored.append((s, t, dd, ov))

    if not scored:
        return {
            "tooth_id": None,
            "pairing_status": "uncertain",
            "pairing_score": 0.0,
            "score_margin": 0.0,
            "distance_px": None,
            "overlap_ratio": None,
            "candidates": 0,
        }

    # 确定性排序：先按分数降序，再按牙位号升序
    scored.sort(key=lambda x: (-x[0], x[1].tooth_id))
    s1, t1, d1, ov1 = scored[0]
    s2 = scored[1][0] if len(scored) > 1 else 0.0
    margin = round(s1 - s2, 6)

    ok = s1 >= float(pcfg.get("min_score", 0.55)) and margin >= float(pcfg.get("min_margin", 0.15))
    return {
        "tooth_id": t1.tooth_id if ok else None,
        "pairing_status": "assigned" if ok else "uncertain",
        "pairing_score": s1,
        "score_margin": margin,
        "distance_px": d1,
        "overlap_ratio": ov1,
        "candidates": len(scored),
        "runner_up": scored[1][1].tooth_id if len(scored) > 1 else None,
        "runner_up_score": s2,
    }


def assign_all(lesions: list[Lesion], teeth: list[Tooth], pcfg: dict) -> list[dict]:
    """就地写回 Lesion 字段，并返回逐条配对诊断信息（写异常清单/日志用）。"""
    diags = []
    for les in lesions:
        info = assign_lesion(les, teeth, pcfg)
        les.tooth_id = info["tooth_id"]
        les.pairing_status = info["pairing_status"]
        les.pairing_score = info["pairing_score"]
        les.score_margin = info["score_margin"]
        les.distance_px = info["distance_px"]
        les.overlap_ratio = info["overlap_ratio"]
        info["lesion_id"] = les.lesion_id
        diags.append(info)
    return diags
