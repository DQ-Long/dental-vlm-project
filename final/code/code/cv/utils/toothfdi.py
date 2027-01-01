"""FDI 牙位编号体系、邻牙关系与错配严重度判定。

FDI：两位数 = 象限(1-4) + 牙位(1-8)，牙位 1 为中线侧中切牙，8 为第三磨牙。
象限：1=右上 2=左上 3=左下 4=右下。
"""
from __future__ import annotations

VALID_POSITIONS = range(1, 9)
QUADRANTS = (1, 2, 3, 4)


def is_valid(tooth_id: str | None) -> bool:
    if not tooth_id or not isinstance(tooth_id, str) or len(tooth_id) != 2:
        return False
    if not tooth_id.isdigit():
        return False
    q, p = int(tooth_id[0]), int(tooth_id[1])
    return q in QUADRANTS and p in VALID_POSITIONS


def split(tooth_id: str) -> tuple[int, int]:
    return int(tooth_id[0]), int(tooth_id[1])


def quadrant(tooth_id: str) -> int:
    return int(tooth_id[0])


def position(tooth_id: str) -> int:
    return int(tooth_id[1])


def is_molar(tooth_id: str) -> bool:
    """磨牙（含第三磨牙）：用于病灶卡"根分叉区"判定。"""
    return is_valid(tooth_id) and position(tooth_id) in (6, 7, 8)


def adjacent(tooth_id: str) -> list[str]:
    """同象限 FDI 相邻牙（pos-1 / pos+1），按牙位升序返回。"""
    if not is_valid(tooth_id):
        return []
    q, p = split(tooth_id)
    out = []
    for dp in (-1, 1):
        np_ = p + dp
        if np_ in VALID_POSITIONS:
            out.append(f"{q}{np_}")
    return out


def mirror_across_midline(tooth_id: str) -> str | None:
    """跨中线镜像：1<->2、3<->4，牙位不变（如 36 -> 46）。"""
    if not is_valid(tooth_id):
        return None
    q, p = split(tooth_id)
    mq = {1: 2, 2: 1, 3: 4, 4: 3}[q]
    return f"{mq}{p}"


def position_gap(a: str, b: str) -> int:
    """牙位间隔（同象限按牙位差；跨象限返回 99）。"""
    if not (is_valid(a) and is_valid(b)):
        return 99
    qa, pa = split(a)
    qb, pb = split(b)
    if qa != qb:
        return 99
    return abs(pa - pb)


def mislabel_severity(original: str, perturbed: str) -> str:
    """轻度=同象限相邻牙；重度=跨象限或间隔>=2 个牙位。"""
    if not (is_valid(original) and is_valid(perturbed)):
        return "invalid"
    if quadrant(original) == quadrant(perturbed) and position_gap(original, perturbed) == 1:
        return "mild"
    return "severe"


def order_by_position(tooth_ids: list[str]) -> list[str]:
    """按 FDI 牙位升序（确定性排序，避免集合迭代顺序影响输出）。"""
    return sorted([t for t in tooth_ids if is_valid(t)], key=lambda t: (quadrant(t), position(t)))


def present_neighbors(tooth_id: str, present: set[str]) -> list[str]:
    """图像中实际存在的相邻牙位。"""
    return [t for t in adjacent(tooth_id) if t in present]
