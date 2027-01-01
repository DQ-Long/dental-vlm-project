"""Experimental postprocessing for upright, uncropped DENTEX panoramas only."""
from __future__ import annotations
from dataclasses import replace
from . import geometry as G
from .toothfdi import is_valid, mirror_across_midline
from .types import Lesion, Tooth
from .pairing import assign_all

STRATEGIES = ("legacy", "side", "mirror", "guarded")

def select_teeth(teeth: list[Tooth], width: int, strategy: str) -> list[Tooth]:
    """Apply side constraints *before* keeping one candidate per FDI code.

    side/guarded only use codes actually detected at the location. mirror is a
    comparison which may synthesize an absent contralateral code. Never use
    these side constraints for crops, mirrored images or unknown orientation.
    """
    if strategy not in STRATEGIES or width <= 0:
        raise ValueError("Unknown strategy or invalid full image width")
    kept = {}
    for t in teeth:
        fid = t.tooth_id
        if not is_valid(fid):
            continue
        x = G.center(t.bbox)[0] / width
        if strategy != 'legacy':
            # A fixed guard band avoids guessing side from the image center.
            if abs(x-.5) < .06:
                if strategy == 'guarded':
                    continue
            elif (x < .5) != (fid[0] in "14"):
                if strategy != 'mirror':
                    continue
                fid = mirror_across_midline(fid)
        if fid not in kept or t.confidence > kept[fid].confidence:
            kept[fid] = t if fid == t.tooth_id else replace(t, tooth_id=fid)
    return [kept[fid] for fid in sorted(kept)]


def localize(lesions: list[Lesion], raw: list[Tooth], width: int,
             strategy: str, pcfg: dict) -> tuple[list[Tooth], list[dict]]:
    """Assign independently. Multiple diagnoses can share a tooth."""
    teeth = select_teeth(raw, width, strategy)
    if strategy in ('side','mirror','legacy'):
        return teeth, assign_all(lesions, teeth, pcfg)
    diagnostics = []
    min_iou = float(pcfg.get("guarded_min_iou", .50))
    min_margin = float(pcfg.get("guarded_min_margin", .10))
    for lesion in lesions:
        ranked = sorted(((G.iou(lesion.bbox,t.bbox),t) for t in teeth),
                        key=lambda pair:(-pair[0],pair[1].tooth_id))
        best,t = ranked[0] if ranked else (0.0,None)
        margin = best - (ranked[1][0] if len(ranked)>1 else 0.0)
        ok = t is not None and best >= min_iou and margin >= min_margin
        lesion.tooth_id = t.tooth_id if ok else None
        lesion.pairing_status = 'assigned' if ok else 'uncertain'
        lesion.distance_px = G.distance_point_to_bbox(G.center(lesion.bbox),t.bbox) if t else None
        lesion.overlap_ratio = G.overlap_ratio(lesion.bbox,t.bbox) if t else None
        lesion.pairing_score = best
        lesion.score_margin = round(margin,6)
        diagnostics.append(dict(lesion_id=lesion.lesion_id, tooth_id=lesion.tooth_id,
                                pairing_status=lesion.pairing_status,
                                pairing_score=best,score_margin=lesion.score_margin,
                                candidates=len(ranked)))
    return teeth,diagnostics
