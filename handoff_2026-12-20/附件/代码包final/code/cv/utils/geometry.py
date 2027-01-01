"""坐标转换、IoU、边界截断、中心点偏移等纯几何函数。

约定：bbox = (x1, y1, x2, y2)，像素坐标，x2/y2 为右下角（不额外 +1）。
所有函数为纯函数（无随机、无全局状态），保证相同输入相同输出。
"""
from __future__ import annotations

import math

BBox = tuple[float, float, float, float]


def to_bbox(values) -> BBox:
    x1, y1, x2, y2 = (float(v) for v in values)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def xyxy_to_xywh(b: BBox) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = b
    return (x1, y1, x2 - x1, y2 - y1)


def xywh_to_xyxy(x: float, y: float, w: float, h: float) -> BBox:
    return (float(x), float(y), float(x + w), float(y + h))


def center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def width(b: BBox) -> float:
    return max(0.0, b[2] - b[0])


def height(b: BBox) -> float:
    return max(0.0, b[3] - b[1])


def area(b: BBox) -> float:
    return width(b) * height(b)


def intersection_area(a: BBox, b: BBox) -> float:
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    if dx <= 0 or dy <= 0:
        return 0.0
    return dx * dy


def iou(a: BBox, b: BBox) -> float:
    """交并比；任一框面积为 0 时返回 0.0（不抛异常）。"""
    inter = intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return round(inter / union, 6) if union > 0 else 0.0


def overlap_ratio(inner: BBox, outer: BBox) -> float:
    """inner 被 outer 覆盖的面积比例（病灶落在牙位框内的比例）。"""
    a = area(inner)
    if a <= 0:
        return 0.0
    return round(intersection_area(inner, outer) / a, 6)


def distance_point_to_bbox(point: tuple[float, float], b: BBox) -> float:
    """点到框的最短距离；点在框内返回 0。"""
    px, py = point
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def bbox_distance(a: BBox, b: BBox) -> float:
    """两框中心距离。"""
    ca, cb = center(a), center(b)
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1])


def clip_bbox(b: BBox, img_w: int, img_h: int) -> tuple[BBox, list[str]]:
    """截断到图像内，返回 (新框, 被截断的边列表)。"""
    x1, y1, x2, y2 = b
    sides: list[str] = []
    if x1 < 0:
        x1 = 0.0
        sides.append("left")
    if y1 < 0:
        y1 = 0.0
        sides.append("top")
    if x2 > img_w:
        x2 = float(img_w)
        sides.append("right")
    if y2 > img_h:
        y2 = float(img_h)
        sides.append("bottom")
    # 退化保护：截断后至少保留 1px
    if x2 <= x1:
        x2 = min(float(img_w), x1 + 1.0)
    if y2 <= y1:
        y2 = min(float(img_h), y1 + 1.0)
    return (x1, y1, x2, y2), sides


def shift_bbox(b: BBox, dx: float, dy: float, img_w: int, img_h: int) -> tuple[BBox, list[str]]:
    """平移后截断到图像边界。"""
    moved = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)
    return clip_bbox(moved, img_w, img_h)


def scale_bbox_about_center(
    b: BBox, ratio: float, img_w: int, img_h: int
) -> tuple[BBox, list[str]]:
    """以框中心为锚点等比缩放，再截断到图像边界。"""
    cx, cy = center(b)
    hw = width(b) * ratio / 2.0
    hh = height(b) * ratio / 2.0
    scaled = (cx - hw, cy - hh, cx + hw, cy + hh)
    return clip_bbox(scaled, img_w, img_h)


def center_offset_px(a: BBox, b: BBox) -> float:
    ca, cb = center(a), center(b)
    return round(math.hypot(ca[0] - cb[0], ca[1] - cb[1]), 4)


def area_ratio(a: BBox, b: BBox) -> float:
    """后框面积 / 前框面积（缩放扰动用）。"""
    aa = area(a)
    if aa <= 0:
        return 0.0
    return round(area(b) / aa, 6)


def round_bbox(b: BBox, ndigits: int = 2) -> list[float]:
    return [round(float(v), ndigits) for v in b]


def bbox_to_str(b: BBox) -> str:
    """CSV 内的 bbox 表达，与提示词写法一致：[x1,y1,x2,y2]。"""
    return "[" + ",".join(f"{round(float(v), 2):g}" for v in b) + "]"


def offset_vector(direction: str, level_pct: float, lesion_w: float) -> tuple[float, float]:
    """把"相对病灶框宽的百分比偏移"转成像素位移。

    horizontal -> (d, 0)；vertical -> (0, d)；diagonal_45 -> (d/√2, d/√2)。
    其中 d = level_pct/100 * lesion_w（垂直方向同样以病灶宽度为基准，保持档位可比）。
    """
    d = level_pct / 100.0 * lesion_w
    if direction == "horizontal":
        return (d, 0.0)
    if direction == "vertical":
        return (0.0, d)
    if direction == "diagonal_45":
        k = d / math.sqrt(2.0)
        return (k, k)
    raise ValueError(f"未知方向: {direction}")
