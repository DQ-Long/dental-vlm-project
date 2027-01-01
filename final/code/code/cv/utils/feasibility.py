"""可行性分析：跨界 vs 非跨界对照样本的产量、几何匹配与达标判定。

三个问题，逐层回答：
Q1 规范参数（≤20% 病灶框宽）下，跨界样本占比多少？（实际产量）
Q2 在相近 IoU / 相近中心偏移量条件下，跨界样本能否配到非跨界对照？（配对成功率）
Q3 若产量不足，为什么？需要多大的偏移量才能跨界？（分界线距离分布 -> 反事实阈值）
"""
from __future__ import annotations

import math
from pathlib import Path

from . import boundary as B
from . import geometry as G
from .types import ImageRecord

LESION_W = "lesion_w"


def parse_bbox(s: str) -> tuple[float, float, float, float]:
    """解析元数据里的 "[x1,y1,x2,y2]"。"""
    body = s.strip().lstrip("[").rstrip("]")
    parts = [float(v) for v in body.split(",")]
    if len(parts) != 4:
        raise ValueError(f"bbox 解析失败: {s}")
    return tuple(parts)  # type: ignore[return-value]


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    k = (len(sorted_vals) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return round(sorted_vals[lo], 4)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo), 4)


def lesion_boundary_distance(rec: ImageRecord) -> list[dict]:
    """每个已配对病灶：到最近分界线的水平距离、病灶宽、归属牙宽、所需偏移量。"""
    out = []
    for les in rec.lesions:
        if not les.tooth_id:
            continue
        tooth = rec.tooth_by_id(les.tooth_id)
        if tooth is None:
            continue
        lw = max(1e-6, G.width(les.bbox))
        tw = max(1e-6, G.width(tooth.bbox))
        dists = []
        for dx in (-1.0, 1.0):
            nb = B.select_neighbor(rec, tooth, dx)
            if nb is None:
                continue
            sep = B.separator_x(tooth.bbox, nb.bbox)
            dists.append((abs(G.center(les.bbox)[0] - sep), nb.tooth_id))
        if not dists:
            continue
        dists.sort(key=lambda x: (x[0], x[1]))
        d = dists[0][0]
        out.append(
            {
                "image_id": rec.image_id,
                "lesion_id": les.lesion_id,
                "tooth": les.tooth_id,
                "neighbor": dists[0][1],
                "dist_px": round(d, 3),
                "lesion_w": round(lw, 3),
                "tooth_w": round(tw, 3),
                "dist_over_lw": round(d / lw, 4),
                "dist_over_tw": round(d / tw, 4),
                "need_pct_lw": round(100.0 * d / lw, 2),   # 以病灶宽为基准需要的偏移百分比
                "need_pct_tw": round(100.0 * d / tw, 2),   # 以牙位框宽为基准
            }
        )
    return out


def cross_pairs(
    rows: list[dict],
    iou_step: float = 0.05,
    offset_tol_ratio: float = 0.05,
    iou_min: float | None = None,
    iou_max: float | None = None,
) -> dict:
    """在相近 IoU + 相近中心偏移条件下，为每个跨界样本找非跨界对照。

    iou_min/iou_max 为可选的 IoU 准入带：跨界样本天然伴随大位移（方案②下 IoU 低至 0.15），
    因此该带由 profile 指定，默认不做过滤以保持与冻结包一致。
    """
    def _in_band(r: dict) -> bool:
        v = float(r["iou_before_after"])
        if iou_min is not None and v < iou_min:
            return False
        if iou_max is not None and v > iou_max:
            return False
        return True

    cross = [r for r in rows if r.get("cross_boundary") == "true" and _in_band(r)]
    non = [r for r in rows if r.get("cross_boundary") == "false" and _in_band(r)]
    pairs: list[dict] = []
    matched_cross = set()
    for c in cross:
        iou_c = float(c["iou_before_after"])
        off_c = float(c["center_offset_px"])
        lw_c = G.width(parse_bbox(c["bbox_original"]))
        tol = offset_tol_ratio * lw_c
        cands = []
        for n in non:
            if abs(float(n["iou_before_after"]) - iou_c) > iou_step:
                continue
            if abs(float(n["center_offset_px"]) - off_c) > tol:
                continue
            cands.append(n)
        cands.sort(key=lambda r: (abs(float(r["iou_before_after"]) - iou_c), r["perturb_id"]))
        if cands:
            matched_cross.add(c["perturb_id"])
            for n in cands[:3]:  # 每个跨界样本最多取 3 个对照，避免单样本膨胀
                pairs.append(
                    {
                        "cross_perturb_id": c["perturb_id"],
                        "control_perturb_id": n["perturb_id"],
                        "iou_cross": round(iou_c, 4),
                        "iou_control": round(float(n["iou_before_after"]), 4),
                        "offset_cross_px": round(off_c, 3),
                        "offset_control_px": round(float(n["center_offset_px"]), 3),
                    }
                )
    return {
        "n_cross": len(cross),
        "n_non_cross": len(non),
        "matched_cross": len(matched_cross),
        "pairs": pairs,
        "success_rate": (round(len(matched_cross) / len(cross), 4) if cross else None),
        "iou_step": iou_step,
        "offset_tol_ratio": offset_tol_ratio,
        "iou_band": [iou_min, iou_max],
    }


def counterfactual(dist_rows: list[dict], pcts: list[float] | None = None) -> dict:
    """反事实：若偏移量改以"牙位框宽"为基准，多少病灶可被跨过？"""
    pcts = pcts or [5, 10, 15, 20, 30, 50, 100]
    out = {"by_tooth_width": {}, "by_lesion_width": {}}
    for p in pcts:
        out["by_tooth_width"][f"{p}%"] = round(
            sum(1 for r in dist_rows if r["dist_over_tw"] <= p / 100.0) / max(1, len(dist_rows)), 4
        )
        out["by_lesion_width"][f"{p}%"] = round(
            sum(1 for r in dist_rows if r["dist_over_lw"] <= p / 100.0) / max(1, len(dist_rows)), 4
        )
    vals = sorted(r["need_pct_lw"] for r in dist_rows)
    vals_tw = sorted(r["need_pct_tw"] for r in dist_rows)
    out["need_pct_lw"] = {"p10": _pct(vals, 0.10), "p25": _pct(vals, 0.25), "p50": _pct(vals, 0.50),
                          "p75": _pct(vals, 0.75), "p90": _pct(vals, 0.90), "min": _pct(vals, 0.0)}
    out["need_pct_tw"] = {"p10": _pct(vals_tw, 0.10), "p25": _pct(vals_tw, 0.25), "p50": _pct(vals_tw, 0.50),
                          "p75": _pct(vals_tw, 0.75), "p90": _pct(vals_tw, 0.90), "min": _pct(vals_tw, 0.0)}
    out["n_lesions"] = len(dist_rows)
    return out


def analyze(records: list[ImageRecord], rows: list[dict], pcfg: dict, expected_counts: dict | None = None) -> dict:
    """汇总可行性报告。records 为参与本次运行的图像（含配对结果）。"""
    fcfg = pcfg.get("feasibility", {})
    threshold = float(fcfg.get("success_threshold", 0.6))
    min_pairs = int(fcfg.get("min_pairs", 30))

    rows_t = [r for r in rows if r["perturb_type"] == "translate"]
    pairs = cross_pairs(
        rows_t,
        iou_step=float(fcfg.get("iou_bucket", 0.05)),
        offset_tol_ratio=float(fcfg.get("strict_offset_delta_ratio", 0.05)),
        iou_min=(float(fcfg["iou_min"]) if "iou_min" in fcfg else None),
        iou_max=(float(fcfg["iou_max"]) if "iou_max" in fcfg else None),
    )

    dist_rows = []
    for rec in records:
        dist_rows.extend(lesion_boundary_distance(rec))
    cf = counterfactual(dist_rows)

    by_type: dict[str, dict] = {}
    for t in ("translate", "scale", "mislabel"):
        rs = [r for r in rows if r["perturb_type"] == t]
        by_type[t] = {
            "generated": len(rs),
            "expected": (expected_counts or {}).get(t, len(rs)),
            "success_rate": round(len(rs) / expected_counts[t], 4) if expected_counts and expected_counts.get(t) else 1.0,
            "edge_clip": sum(1 for r in rs if r["edge_clip"] == "true"),
            "mean_iou": round(sum(float(r["iou_before_after"]) for r in rs) / len(rs), 4) if rs else None,
            "mean_offset_px": round(sum(float(r["center_offset_px"]) for r in rs) / len(rs), 3) if rs else None,
            "cross_true": sum(1 for r in rs if r["cross_boundary"] == "true"),
            "cross_false": sum(1 for r in rs if r["cross_boundary"] == "false"),
            "cross_na": sum(1 for r in rs if r["cross_boundary"] == "n/a"),
        }

    n_assigned = sum(1 for rec in records for l in rec.lesions if l.tooth_id)
    n_lesions = sum(len(rec.lesions) for rec in records)
    cross_total = by_type["translate"]["cross_true"] + by_type["translate"]["cross_false"]
    cross_share = round(by_type["translate"]["cross_true"] / cross_total, 4) if cross_total else 0.0

    # 判定
    if pairs["n_cross"] == 0:
        verdict = "fail_no_cross_samples"
        verdict_cn = "不达标：规范参数下未产生任何跨界样本，无法构成跨界/非跨界对照"
    elif pairs["success_rate"] is not None and pairs["success_rate"] >= threshold and len(pairs["pairs"]) >= min_pairs:
        verdict = "pass"
        verdict_cn = "达标：可生成足够的跨界/非跨界对照样本"
    elif pairs["success_rate"] is not None and pairs["success_rate"] >= threshold:
        verdict = "fail_insufficient_pairs"
        verdict_cn = f"不达标：配对成功率达标但配对数 {len(pairs['pairs'])} < {min_pairs}"
    else:
        verdict = "fail_low_match_rate"
        verdict_cn = "不达标：跨界样本难以匹配到相近 IoU/偏移的非跨界对照"

    tcfg_rep = pcfg.get("translate", {})
    basis_rep = tcfg_rep.get("basis", "lesion_width")
    levels_rep = (tcfg_rep.get("levels_pct_by_basis") or {}).get(basis_rep) or tcfg_rep.get("levels_pct", [])
    return {
        "translate_basis": basis_rep,
        "translate_levels_pct": [float(x) for x in levels_rep],
        "translate_bidirectional": bool(tcfg_rep.get("bidirectional", False)),
        "n_images": len(records),
        "n_lesions": n_lesions,
        "n_assigned": n_assigned,
        "n_uncertain": n_lesions - n_assigned,
        "assigned_rate": round(n_assigned / n_lesions, 4) if n_lesions else 0.0,
        "by_type": by_type,
        "cross_share": cross_share,
        "pairing": {
            "n_cross": pairs["n_cross"],
            "n_non_cross": pairs["n_non_cross"],
            "matched_cross": pairs["matched_cross"],
            "n_pairs": len(pairs["pairs"]),
            "success_rate": pairs["success_rate"],
            "iou_step": pairs["iou_step"],
            "offset_tol_ratio": pairs["offset_tol_ratio"],
            "pairs_sample": pairs["pairs"][:5],
        },
        "boundary_distance": {
            "n": len(dist_rows),
            "dist_px": {
                "p10": _pct(sorted(r["dist_px"] for r in dist_rows), 0.10),
                "p50": _pct(sorted(r["dist_px"] for r in dist_rows), 0.50),
                "p90": _pct(sorted(r["dist_px"] for r in dist_rows), 0.90),
            },
            "mean_lesion_w_px": round(sum(r["lesion_w"] for r in dist_rows) / max(1, len(dist_rows)), 3),
            "mean_tooth_w_px": round(sum(r["tooth_w"] for r in dist_rows) / max(1, len(dist_rows)), 3),
            "rows": dist_rows,
        },
        "counterfactual": cf,
        "verdict": verdict,
        "verdict_cn": verdict_cn,
        "threshold": threshold,
        "min_pairs": min_pairs,
    }


def render_markdown(rep: dict, meta: dict | None = None) -> str:
    """《扰动可行性判断表》：所有数字均来自本次运行，不手填。"""
    meta = meta or {}
    bt = rep["by_type"]
    cf = rep["counterfactual"]
    bd = rep["boundary_distance"]
    p = rep["pairing"]
    lines = []
    lines.append("# 《扰动可行性判断表》（phase1 / H1 验证前置）\n")
    lines.append("> 本表由 `run_phase1_test.py` 自动生成，数字全部来自本次运行输出，未手工填写。")
    if meta.get("backend"):
        lines.append(
            f"> 检测后端：**{meta['backend']}**"
            + (
                f"（oracle：直接读标注框，非检测精度证据；数据集 {meta.get('dataset', 'n/a')}）"
                if meta["backend"] == "gt"
                else f"（真实推理；数据集 {meta.get('dataset', 'n/a')}）"
            )
        )
    lines.append(f"> 样本：{rep['n_images']} 张图 / {rep['n_lesions']} 个病灶 / 随机种子 {meta.get('seed', 'n/a')}\n")

    lines.append("## 1. 关键结论\n")
    lines.append(f"**判定：{rep['verdict']}** — {rep['verdict_cn']}\n")
    lines.append("| 指标 | 数值 | 阈值 | 结论 |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| 几何跨界/非跨界配对成功率 | {('n/a（无跨界样本）' if p['success_rate'] is None else f'{p['success_rate'] * 100:.1f}%')} "
        f"| ≥{rep['threshold'] * 100:.0f}% | {'不达标' if (p['success_rate'] is None or p['success_rate'] < rep['threshold']) else '达标'} |"
    )
    lines.append(
        f"| 跨界样本占比（平移中） | {rep['cross_share'] * 100:.2f}% | — | 本次 profile 参数下的实际产量 |"
    )
    lines.append(
        f"| 配对数量 | {p['n_cross']} 跨界 / {p['n_non_cross']} 非跨界，成功配对 {p['matched_cross']} 个跨界样本（{p['n_pairs']} 对） | ≥{rep['min_pairs']} 对 | "
        f"{'充足' if p['n_pairs'] >= rep['min_pairs'] else '不足'} |"
    )
    lines.append("")

    lines.append("## 2. 三类扰动生成情况\n")
    lines.append("| 扰动类型 | 生成条数 | 期望条数 | 成功率 | 越界截断 | 平均 IoU | 平均中心偏移(px) | 跨界 true/false/n-a |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for t, cn in (("translate", "平移"), ("scale", "缩放"), ("mislabel", "文本错配")):
        d = bt[t]
        lines.append(
            f"| {cn}({t}) | {d['generated']} | {d['expected']} | {d['success_rate'] * 100:.1f}% | {d['edge_clip']} | "
            f"{d['mean_iou'] if d['mean_iou'] is not None else 'n/a'} | {d['mean_offset_px'] if d['mean_offset_px'] is not None else 'n/a'} | "
            f"{d['cross_true']}/{d['cross_false']}/{d['cross_na']} |"
        )
    lines.append("")

    basis = rep.get("translate_basis", "lesion_width")
    lines.append("## 3. 为什么跨界这么少：分界线距离 vs 偏移量上限\n")
    if basis == "tooth_width":
        lines.append(
            "跨界判定要求病灶框**中心**越过归属牙与邻牙的分界线。本表使用**方案②**：平移量定义为"
            "\"相对**归属牙位框宽度**的百分比\"，档位 "
            f"{', '.join(f'{x:g}%' for x in rep.get('translate_levels_pct', []))}"
            f"{'，并同时生成镜像方向' if rep.get('translate_bidirectional') else ''}。"
            "跨界样本天然落在大位移端（IoU 偏低），准入带已在 profile 中显式放宽。\n"
        )
    else:
        lines.append(
            "跨界判定要求病灶框**中心**越过归属牙与邻牙的分界线。规范把平移量定义为\"相对**病灶框宽度**的 0–20%\"，"
            "而病灶框通常只有十几到几十像素，20% 只有几个像素。\n"
        )
    lines.append("| 统计量 | 病灶中心到分界线的水平距离 |")
    lines.append("|---|---|")
    lines.append(f"| 已配对病灶数 | {bd['n']} |")
    lines.append(f"| 距离 p10 / p50 / p90 (px) | {bd['dist_px']['p10']} / {bd['dist_px']['p50']} / {bd['dist_px']['p90']} |")
    lines.append(f"| 平均病灶框宽 (px) | {bd['mean_lesion_w_px']} |")
    lines.append(f"| 平均牙位框宽 (px) | {bd['mean_tooth_w_px']} |")
    lines.append("")
    lines.append("要达到分界线所需的偏移量（同一批样本，两种基准并列，便于对照）：")
    lines.append("")
    lines.append("| p10 | p25 | p50 | p75 | p90 | 最小 |")
    lines.append("|---|---|---|---|---|---|")
    n = cf["need_pct_lw"]
    nt = cf["need_pct_tw"]
    lines.append(f"| 以**病灶框宽**为基准 | {n['p10']}% | {n['p25']}% | {n['p50']}% | {n['p75']}% | {n['p90']}% | {n['min']}% |")
    lines.append(f"| 以**牙位框宽**为基准 | {nt['p10']}% | {nt['p25']}% | {nt['p50']}% | {nt['p75']}% | {nt['p90']}% | {nt['min']}% |")
    lines.append("")
    lines.append(
        f"即：中位病灶需要约 **{n['p50']:.0f}% × 病灶框宽**（≈ {nt['p50']:.0f}% × 牙位框宽）的位移才能跨界；"
        f"在\"0–20% × 病灶框宽\"的规范档位内，跨界只能发生在\"病灶中心本来就贴着分界线\"的极少数样本上"
        f"（p10 就需 {n['p10']:.0f}% × 病灶框宽）。\n"
    )

    lines.append("### 反事实：把偏移基准换成牙位框宽，能跨界的比例\n")
    lines.append("| 偏移档位 | 以牙位框宽为基准（可跨界比例） | 以病灶框宽为基准（可跨界比例） |")
    lines.append("|---|---|---|")
    for k in cf["by_tooth_width"]:
        lines.append(f"| {k} | {cf['by_tooth_width'][k] * 100:.1f}% | {cf['by_lesion_width'][k] * 100:.1f}% |")
    lines.append("")

    lines.append("## 4. 判断与建议\n")
    if rep["verdict"] == "fail_no_cross_samples" or rep["verdict"].startswith("fail"):
        lines.append("**结论：按当前规范参数，无法生成足够的\"跨界 vs 非跨界\"对照样本**，H1 的几何跨界设计不可行。")
        lines.append("")
        lines.append("原因不是实现缺陷，而是量纲问题：偏移量以病灶框宽为基准（≤20% ≈ 数像素），"
                     "分界线距离以牙位框宽为尺度（数十像素），两者相差一个数量级；"
                     "而\"病灶中心贴近分界线\"的样本本身极少，且更容易被判为 uncertain（如图两侧重叠相近）。\n")
        lines.append("**降级建议（按代价从低到高）**：")
        lines.append("")
        lines.append("1. **保留文本牙位错配扰动作为 H1 主证据**（本已实现，产量稳定：每病灶 2 条轻/重档，本次 "
                     f"{bt['mislabel']['generated']} 条），几何跨界降为探索性分析。")
        lines.append("2. **改偏移基准**：把平移量定义为相对**牙位框宽**的 1–15%（如 5%/10%/15%），"
                     "按上表反事实，20% 档可达 "
                     f"{cf['by_tooth_width'].get('20%', 0) * 100:.0f}% 病灶跨过最近分界线。")
        lines.append("3. **改跨界定义**：把\"跨越分界线\"放宽为\"病灶中心移出归属牙位框\"，"
                     "或在牙位框**重叠**的真实标注上定义分界线（DENTEX 牙位实例框在邻接处存在重叠）。")
        lines.append("4. **改对照构造方式**：不追求几何跨界，改用\"配对确定性\"分层（assigned vs uncertain）"
                     "或\"病灶中心相对牙位框的归一化位置\"连续变量，同样能支撑 H1 的\"位置敏感\"结论。")
    else:
        lines.append("**结论：可生成足够的跨界/非跨界对照样本，几何跨界扰动可继续推进。**")
    lines.append("")
    lines.append(
        f"> 说明：本表基于数据集 `{meta.get('dataset', 'n/a')}` + "
        f"{'oracle(标注框)' if meta.get('backend') == 'gt' else '模型推理'}生成。"
        "换用真实影像与牙科权重后，只需重跑 "
        "`python run_phase1_test.py --data <数据> --backend yolo --weights <权重>`，本表会自动更新。"
    )
    return "\n".join(lines) + "\n"
