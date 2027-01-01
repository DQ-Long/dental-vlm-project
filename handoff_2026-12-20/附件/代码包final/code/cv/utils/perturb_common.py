"""三类扰动共用的收尾逻辑：算指标 -> 判跨界 -> 组装元数据行 -> 落盘单样本 JSON。

每个扰动样本都同时产出：
1) 一行元数据（进总表 metadata_all.csv）；
2) 一个独立 JSON（results/.../perturbations/<image_id>/<perturb_id>.json），
   字段与 CSV 一致，bbox 保持数组形态，便于下游 VLM/程序按样本读取。
"""
from __future__ import annotations

from pathlib import Path

from . import boundary as B
from . import geometry as G
from .metadata import NA, build_row, make_perturb_id, num
from .schema import dump
from .types import BBox, ImageRecord, Lesion


def sample_json_path(out_dir: str, image_id: str, perturb_id: str) -> Path:
    return Path(out_dir) / image_id / f"{perturb_id}.json"


def finalize(
    image: ImageRecord,
    lesion: Lesion,
    ptype: str,
    param: int,
    new_bbox: BBox,
    *,
    direction: str | None = None,
    offset_pct: float | None = None,
    basis: str | None = None,
    sign: int | None = None,
    scale_ratio: float = 1.0,
    perturbed_tooth: str | None = None,
    mislabel_type: str | None = None,
    dx: float | None = None,
    clip_sides: list[str] | None = None,
    out_dir: str | None = None,
    seed: int = 42,
    write: bool = True,
    extra: dict | None = None,
) -> dict:
    """返回 {row, record, path}；row 已含全部强制字段与扩展字段。"""
    clip_sides = list(clip_sides or [])
    orig = lesion.bbox
    iou_val = G.iou(orig, new_bbox)
    offset_px = G.center_offset_px(orig, new_bbox)
    area_ratio = G.area_ratio(orig, new_bbox)
    original_tooth = lesion.tooth_id or "uncertain"
    row_perturbed_tooth = perturbed_tooth or original_tooth

    # ---- 跨界判定 ----
    cross_disp: str | bool
    boundary_x = NA
    neighbor = "none"
    if ptype != "translate":
        cross_disp = NA                      # 提示词 3.4：缩放与文本错配不计算
    elif direction == "vertical":
        cross_disp = NA                      # 垂直平移不可能跨越竖直分界线
    elif dx is None or abs(dx) < 1e-12:
        cross_disp = False                   # 0% 偏移 = 恒等基线，必然不跨界
    else:
        tooth = image.tooth_by_id(lesion.tooth_id)
        info = None
        if tooth is not None and tooth.bbox is not None:
            info = B.judge_with_neighbor(image, tooth, orig, new_bbox, dx)
        if info is None:
            cross_disp = NA                  # 无合法相邻牙
        else:
            cross_disp = bool(info["cross_boundary"])
            boundary_x = num(info["boundary_x"])
            neighbor = info["neighbor_tooth"]

    perturb_id = make_perturb_id(image.image_id, lesion.lesion_id, ptype, param)
    row = build_row(
        source_image_id=image.image_id,
        perturb_id=perturb_id,
        perturb_type=ptype,
        perturb_param=param,
        bbox_original=G.bbox_to_str(orig),
        bbox_perturbed=G.bbox_to_str(new_bbox),
        iou_before_after=num(iou_val),
        center_offset_px=num(offset_px),
        scale_ratio=num(scale_ratio),
        cross_boundary=("n/a" if cross_disp == NA else ("true" if cross_disp else "false")),
        edge_clip=("true" if clip_sides else "false"),
        original_tooth=original_tooth,
        perturbed_tooth=row_perturbed_tooth,
        detection_confidence=num(lesion.confidence),
        lesion_id=lesion.lesion_id,
        lesion_category=lesion.category,
        translate_direction=(direction if direction else NA),
        translate_offset_pct=(num(offset_pct) if offset_pct is not None else NA),
        translate_basis=(basis or NA),
        translate_sign=(num(sign) if sign is not None else NA),
        area_ratio=num(area_ratio),
        boundary_x=boundary_x,
        neighbor_tooth=neighbor,
        mislabel_type=(mislabel_type or NA),
        edge_clip_sides=(",".join(clip_sides) if clip_sides else "none"),
        image_width=image.width,
        image_height=image.height,
        run_seed=seed,
    )

    record = {
        "perturb_id": perturb_id,
        "source_image_id": image.image_id,
        "lesion_id": lesion.lesion_id,
        "lesion_category": lesion.category,
        "perturb_type": ptype,
        "perturb_param": param,
        "bbox_original": G.round_bbox(orig),
        "bbox_perturbed": G.round_bbox(new_bbox),
        "iou_before_after": round(iou_val, 6),
        "center_offset_px": round(offset_px, 4),
        "scale_ratio": round(float(scale_ratio), 4),
        "area_ratio": round(area_ratio, 6),
        "cross_boundary": (None if cross_disp == NA else bool(cross_disp)),
        "edge_clip": bool(clip_sides),
        "edge_clip_sides": clip_sides,
        "original_tooth": original_tooth,
        "perturbed_tooth": row_perturbed_tooth,
        "detection_confidence": round(float(lesion.confidence), 4),
        "translate": (
            None
            if not direction
            else {"direction": direction, "offset_pct": float(offset_pct or 0.0), "dx": round(float(dx or 0.0), 4)}
        ),
        "boundary": (
            None
            if boundary_x == NA
            else {"x": float(boundary_x), "neighbor_tooth": neighbor}
        ),
        "translate_basis": basis,
        "translate_sign": sign,
        "mislabel_type": mislabel_type,
        "image_width": image.width,
        "image_height": image.height,
        "run_seed": seed,
    }

    if extra:
        record.update(extra)

    path = None
    if write and out_dir:
        path = sample_json_path(out_dir, image.image_id, perturb_id)
        dump(record, path)
    return {"row": row, "record": record, "path": str(path) if path else None}


def eligible_lesions(image: ImageRecord) -> list[Lesion]:
    """只有已分配牙位的病灶才生成几何扰动（uncertain 无法定义归属与分界线）。"""
    return [l for l in image.lesions if l.tooth_id and image.tooth_by_id(l.tooth_id)]
