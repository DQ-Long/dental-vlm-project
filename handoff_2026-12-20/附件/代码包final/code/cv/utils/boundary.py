"""跨界判定（H1 验证用）。

分界线：相邻两颗牙牙位框中心的垂直中线（竖直直线 x = sep_x）。
- 两框水平方向不重叠（真实牙间隙）时，取间隙中点 (T.x2 + N.x1)/2；
- 水平方向重叠时，取两框中心 x 的中点 (cx_T + cx_N)/2。

跨界定：病灶框中心相对 sep_x 的符号在扰动前后发生翻转（贴线不算跨越）。
仅对含水平分量的平移计算；缩放、文本错配、垂直平移 -> n/a。
"""
from __future__ import annotations

from . import geometry as G
from .types import BBox, ImageRecord, Tooth


def separator_x(tooth_bbox: BBox, neighbor_bbox: BBox) -> float:
    """两颗相邻牙之间的竖直分界线 x 坐标。"""
    # 水平不重叠 -> 用间隙中点
    if tooth_bbox[2] <= neighbor_bbox[0]:
        return (tooth_bbox[2] + neighbor_bbox[0]) / 2.0
    if neighbor_bbox[2] <= tooth_bbox[0]:
        return (neighbor_bbox[2] + tooth_bbox[0]) / 2.0
    # 重叠 -> 中心中点
    return (G.center(tooth_bbox)[0] + G.center(neighbor_bbox)[0]) / 2.0


def side_of(point_x: float, sep_x: float) -> int:
    """-1 左 / 0 贴线 / 1 右（浮点容差 1e-9）。"""
    delta = point_x - sep_x
    if abs(delta) <= 1e-9:
        return 0
    return 1 if delta > 0 else -1


def judge(
    lesion_before: BBox, lesion_after: BBox, sep_x: float
) -> dict:
    """返回 {cross_boundary, side_before, side_after, boundary_x, boundary_distance_px}。"""
    cx_before = G.center(lesion_before)[0]
    cx_after = G.center(lesion_after)[0]
    sb = side_of(cx_before, sep_x)
    sa = side_of(cx_after, sep_x)
    cross = bool(sb != 0 and sa != 0 and sb != sa)
    return {
        "cross_boundary": cross,
        "side_before": sb,
        "side_after": sa,
        "boundary_x": round(sep_x, 3),
        "boundary_distance_px": round(abs(cx_before - sep_x), 3),
    }


def select_neighbor(image: ImageRecord, tooth: Tooth, dx: float) -> Tooth | None:
    """在位移方向上找 FDI 相邻牙；找不到则返回 None（该样本 cross_boundary=n/a）。

    方向优先：先看 FDI 相邻牙是否位于位移方向一侧；若有多个取水平最近者。
    """
    if dx == 0:
        return None
    from .toothfdi import present_neighbors  # 局部导入避免循环依赖

    present = {t.tooth_id for t in image.teeth}
    cand_ids = present_neighbors(tooth.tooth_id, present)
    if not cand_ids:
        return None
    cx0 = G.center(tooth.bbox)[0]
    cands = []
    for cid in cand_ids:
        obj = image.tooth_by_id(cid)
        if obj is None:
            continue
        delta = G.center(obj.bbox)[0] - cx0
        if delta * dx > 0:  # 位于位移方向一侧
            cands.append((abs(delta), obj))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1].tooth_id))
    return cands[0][1]


def judge_with_neighbor(
    image: ImageRecord, tooth: Tooth, lesion_before: BBox, lesion_after: BBox, dx: float
) -> dict | None:
    """完整封装：选邻牙 -> 定分界线 -> 判跨界；无合法邻牙返回 None。"""
    neighbor = select_neighbor(image, tooth, dx)
    if neighbor is None:
        return None
    sep_x = separator_x(tooth.bbox, neighbor.bbox)
    out = judge(lesion_before, lesion_after, sep_x)
    out["neighbor_tooth"] = neighbor.tooth_id
    return out
