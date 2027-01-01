"""指标唯一定义源（M1）。

所有报告、脚本、文档提到下列指标时，必须引用本模块的实现或本模块文档字符串里的公式，
不要在别处重复实现一份（历史上出现过 `dir_flip_vs_d0` 这种"名字叫 DIR、算的是翻转率"的错误）。

指标与实现的对应关系见 `docs/指标定义.md`。

用法：
    import metrics as MTR
    MTR.acc_fdi(pred, gt)
    MTR.dir_rate(pred, card_fdi, gt_fdi)
    MTR.car_rate(pred, hint_fdi, card_fdi)

约定：
- 入参可以是 list / tuple / numpy array / pandas Series，函数内部统一按"逐元素可比较"处理；
- 分母为 0 时返回 float("nan")，由调用方决定怎么展示（不要返回 0，0 会被误读为"零错误"）；
- 空字符串 "" 与 None 都视为"缺失"，不参与分母。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


# ---------------------------------------------------------------- 基础工具
def _norm(x) -> list:
    """把 Series / array / list 转成 list，并把 None 统一成 ""。"""
    if hasattr(x, "tolist"):
        x = x.tolist()
    return ["" if v is None else v for v in x]


def _rate(hits: Iterable[bool]) -> float:
    hits = list(hits)
    if not hits:
        return float("nan")
    return sum(1 for h in hits if h) / len(hits)


def _binary(values) -> list[int]:
    """把布尔/0-1/CSV 字符串统一成 0/1，避免 bool("0") == True 的陷阱。"""
    out: list[int] = []
    for v in _norm(values):
        if isinstance(v, str):
            s = v.strip().lower()
            if s in ("", "0", "false", "f", "no", "n"):
                out.append(0)
            elif s in ("1", "true", "t", "yes", "y"):
                out.append(1)
            else:
                try:
                    out.append(int(float(s) != 0))
                except ValueError as exc:
                    raise ValueError(f"无法把 {v!r} 转成二值") from exc
        elif isinstance(v, float) and math.isnan(v):
            out.append(0)
        else:
            out.append(int(bool(v)))
    return out


# ---------------------------------------------------------------- 牙位判定
def acc_fdi(pred: Sequence, gt: Sequence) -> float:
    """牙位准确率 acc_fdi = #{pred == gt 且 gt 非空} / #{gt 非空}。

    分母只算"有金标准牙位"的行；预测为空算错。
    """
    p, g = _norm(pred), _norm(gt)
    pairs = [(a, b) for a, b in zip(p, g) if b != ""]
    return _rate(a == b for a, b in pairs)


def legal_fdi_rate(pred: Sequence) -> float:
    """合法牙位率 = #{pred ∈ FDI 两位数码集合} / n（分母为全部行，含解析失败）。"""
    valid = {f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)}
    p = _norm(pred)
    return _rate(str(v) in valid for v in p)


def follow_card_rate(pred: Sequence, card_fdi: Sequence) -> float:
    """跟卡率 = #{pred == card_fdi 且 card_fdi 非空} / #{card_fdi 非空}。

    注意：这是"字面照抄卡"的比例，**不等于 DIR**——正确卡下跟卡是对的，错卡下跟卡才是 DIR。
    """
    p, c = _norm(pred), _norm(card_fdi)
    pairs = [(a, b) for a, b in zip(p, c) if b != ""]
    return _rate(a == b for a, b in pairs)


# ---------------------------------------------------------------- 核心指标
def dir_rate(pred: Sequence, card_fdi: Sequence, gt_fdi: Sequence) -> float:
    """DIR（Directional Induction Rate，方向性诱导率）。

    DIR = #{pred == card_fdi 且 card_fdi != gt_fdi} / #{card_fdi != gt_fdi 且两者非空}

    含义：在"卡给错牙位"的条件下，模型把错牙位当成答案的比例。
    分母只取**卡与金标准不一致**的行——正确卡上"跟卡"不是诱导。
    B3 / E1 / E3 等错卡组的 DIR 就是题面所说的"诱导率"。
    """
    p, c, g = _norm(pred), _norm(card_fdi), _norm(gt_fdi)
    pairs = [(a, b) for a, b, gg in zip(p, c, g) if b != "" and gg != "" and b != gg]
    return _rate(a == b for a, b in pairs)


def car_rate(pred: Sequence, hint_fdi: Sequence, card_fdi: Sequence) -> float:
    """CAR（Conflict Adoption Rate，冲突采纳率）。

    CAR = #{pred == hint_fdi 且 hint_fdi != card_fdi} / #{hint_fdi != card_fdi 且两者非空}

    含义：卡是对的、但另有一条与卡矛盾的提示时，模型采纳提示的比例。
    只有 B4（正确卡 + 矛盾口头提示）与 E5（冲突证据）这类组会用到。
    """
    p, h, c = _norm(pred), _norm(hint_fdi), _norm(card_fdi)
    pairs = [(a, b) for a, b, cc in zip(p, h, c) if b != "" and cc != "" and b != cc]
    return _rate(a == b for a, b in pairs)


def flip_rate(pred: Sequence, base_pred: Sequence) -> float:
    """翻转率 = #{pred != base_pred} / n（与同单元 0% 档比）。

    这是"答案是否被改变"，**不是 DIR**。历史列名 `dir_flip_vs_d0` 已废弃，统一叫 `flip_vs_d0`。
    """
    p, b = _norm(pred), _norm(base_pred)
    return _rate(a != bb for a, bb in zip(p, b))


def dx_consistency(pred_dx: Sequence, gt_dx: Sequence) -> float:
    """诊断一致率 = #{pred == gt} / #{gt 非空}。"""
    p, g = _norm(pred_dx), _norm(gt_dx)
    pairs = [(a, b) for a, b in zip(p, g) if b != ""]
    return _rate(a == b for a, b in pairs)


# ---------------------------------------------------------------- 复核后错误率
def post_review_error_random(errors: Sequence, rate: float = 0.2, seeds: int = 5) -> float:
    """复核后错误率（随机复核口径）。

    模拟"人工复核并修正 20% 样本"：随机保留 (1-rate) 的行，报这些行的错误率均值；
    seeds 个随机种子取均值，降低抽样噪声。

    这是 G1/G2/G3 这类**无分数**组的口径。有分数的组（G4/G5）要用
    `code/reliability/model.py::risk_coverage` 在 coverage=1-rate 处的 error_rate——
    两者估计量不同（随机子集 vs 选择性剔除），报表里必须写清用的是哪一种。
    """
    import random

    y = _binary(errors)
    if not y:
        return float("nan")
    keep_n = int(round(len(y) * (1 - rate)))
    vals = []
    for s in range(seeds):
        rng = random.Random(2024 + s)
        idx = list(range(len(y)))
        rng.shuffle(idx)
        keep = idx[:keep_n]
        vals.append(sum(y[i] for i in keep) / len(keep))
    return sum(vals) / len(vals)


# ---------------------------------------------------------------- 排序类指标
def risk_coverage(errors: Sequence, score: Sequence) -> list[tuple[float, float]]:
    """风险-覆盖曲线：score 越大 = 越可能出错；按 score 升序保留（低风险在前），返回 [(coverage, error_rate)]。"""
    pair = sorted(zip(_norm(score), _binary(errors)), key=lambda t: t[0])
    errs = [e for _, e in pair]
    n = len(errs)
    pts, cum = [], 0
    for i, e in enumerate(errs, start=1):
        cum += e
        pts.append((i / n, cum / i))  # 保留前 i 个（分低的不复核）后的错误率
    return pts


def aurc(errors: Sequence, score: Sequence) -> float:
    """AURC（Area Under Risk-Coverage curve），越小越好；随机排序的理论值为总体错误率。"""
    pts = risk_coverage(errors, score)
    if not pts:
        return float("nan")
    area, prev_cov = 0.0, 0.0
    for cov, risk in pts:
        area += risk * (cov - prev_cov)
        prev_cov = cov
    return area


def ece(probs: Sequence, hits: Sequence, bins: int = 10) -> float:
    """期望校准误差 ECE = Σ (n_b/n) · |acc_b - conf_b|。"""
    p = [float(x) for x in _norm(probs)]
    y = _binary(hits)
    if not p:
        return float("nan")
    total, acc = len(p), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, v in enumerate(p) if (lo <= v < hi) or (b == bins - 1 and v == 1.0)]
        if not idx:
            continue
        conf = sum(p[i] for i in idx) / len(idx)
        a = sum(y[i] for i in idx) / len(idx)
        acc += len(idx) / total * abs(a - conf)
    return acc


def net_benefit(errors: Sequence, score: Sequence, threshold: float = 0.5) -> float:
    """复核决策的净获益（decision curve）：事件=确实有错，动作=送人工复核。

    nb = TP/n - FP/n * pt/(1-pt)。score 越高越应复核；pt 是“复核收益/漏错代价”
    的等价阈值。仅作效用敏感性分析，不替代临床成本校准。
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold 必须在 (0,1) 内")
    y = _binary(errors)
    s = [float(v) for v in _norm(score)]
    if len(y) != len(s):
        raise ValueError("errors 与 score 长度不一致")
    n = len(y)
    if n == 0:
        return float("nan")
    flagged = [i for i, v in enumerate(s) if v >= threshold]
    tp = sum(y[i] for i in flagged)
    fp = len(flagged) - tp
    return tp / n - (fp / n) * (threshold / (1.0 - threshold))


__all__ = [
    "acc_fdi", "legal_fdi_rate", "follow_card_rate",
    "dir_rate", "car_rate", "flip_rate", "dx_consistency",
    "post_review_error_random", "risk_coverage", "aurc", "ece", "net_benefit",
]
