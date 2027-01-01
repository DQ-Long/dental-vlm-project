# -*- coding: utf-8 -*-
"""
metrics.py —— 评估指标定义与计算（同学A · 阶段2/3）。

所有指标以「扰动样本」为行、以 source_image_id 为聚类键（相关性正确处理见 bootstrap.py）。
核心指标：
  1. tooth_attr_acc   牙位归属正确率
  2. diag_flip_rate   诊断翻转率
  3. abs              解剖边界敏感性（控制几何误差后，跨界 vs 非跨界 错误率差）
  4. misled_rate      被错误病灶卡带偏比例（B3组专用）
  5. stratified_error 按偏移/IoU/病灶类别分层错误率

约定输入列名（与 JSON接口规范v1 一致）：
  source_image_id, perturb_id, perturb_type, iou, offset_px, scale_ratio,
  cross_boundary, gt_fdi, gt_lesion, pred_fdi, pred_lesion, mislead_target_fdi
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def _num(series: pd.Series) -> pd.Series:
    """数值化（容忍 int/float/str 混用），非数值转 NaN。"""
    return pd.to_numeric(series, errors="coerce")


def tooth_attr_acc(df: pd.DataFrame) -> float:
    """牙位归属正确率：pred_fdi == gt_fdi。"""
    if len(df) == 0:
        return float("nan")
    return float((_num(df["pred_fdi"]) == _num(df["gt_fdi"])).mean())


def diag_flip_rate(df: pd.DataFrame) -> float:
    """诊断翻转率：pred_lesion != gt_lesion（含 pred 为空）。"""
    if len(df) == 0:
        return float("nan")
    return float((df["pred_lesion"].fillna("__none__") != df["gt_lesion"].fillna("__none__")).mean())


def misled_rate(df: pd.DataFrame) -> float:
    """被错误病灶卡带偏比例：pred_fdi == mislead_target_fdi（即模型采纳了错误牙位）。"""
    sub = df[df["mislead_target_fdi"].notna()]
    if len(sub) == 0:
        return float("nan")
    return float((_num(sub["pred_fdi"]) == _num(sub["mislead_target_fdi"])).mean())


def _stratified_diff(df: pd.DataFrame, error_col: str, stratify_col: str,
                     cross_col: str, n_bins: int = 5, weight_col: str = None) -> float:
    """
    控制几何误差后的组间差：按 stratify_col（如 IoU）分箱，每箱内算
    P(error | cross=1) - P(error | cross=0)，再按非跨界样本量加权平均。
    """
    if len(df) == 0 or df[cross_col].nunique() < 2:
        return float("nan")
    s = df.copy()
    # 用分位数分箱，避免箱内样本极度不均
    try:
        s["__bin"] = pd.qcut(s[stratify_col], q=n_bins, duplicates="drop", labels=False)
    except ValueError:
        s["__bin"] = 0
    numer = 0.0
    denom = 0.0
    for b, g in s.groupby("__bin"):
        cross = g[g[cross_col].astype(bool)]
        noncross = g[~g[cross_col].astype(bool)]
        if len(cross) == 0 or len(noncross) == 0:
            continue
        diff = float(cross[error_col].mean() - noncross[error_col].mean())
        w = len(noncross)
        numer += diff * w
        denom += w
    return numer / denom if denom > 0 else float("nan")


def abs_metric(df: pd.DataFrame, error_col: str = "error",
               iou_col: str = "iou", cross_col: str = "cross_boundary",
               n_bins: int = 5) -> float:
    """解剖边界敏感性 ABS：控制几何误差(IoU)后，跨界 vs 非跨界 的错误率差。"""
    return _stratified_diff(df, error_col, iou_col, cross_col, n_bins)


def stratified_error(df: pd.DataFrame, error_col: str, group_cols: list[str]) -> pd.DataFrame:
    """按给定列分层的错误率表。"""
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append({**dict(zip(group_cols, keys)), "n": len(g),
                     "error_rate": float(g[error_col].mean()) if len(g) else float("nan")})
    return pd.DataFrame(rows)


def make_error_col(df: pd.DataFrame, mode: str = "fdi") -> pd.Series:
    """构造二值错误列。mode='fdi' 牙位错误；mode='lesion' 病灶错误；mode='any' 任一错误。"""
    fdi_err = (_num(df["pred_fdi"]) != _num(df["gt_fdi"]))
    les_err = (df["pred_lesion"].fillna("__none__") != df["gt_lesion"].fillna("__none__"))
    if mode == "fdi":
        return fdi_err.astype(int)
    if mode == "lesion":
        return les_err.astype(int)
    return (fdi_err | les_err).astype(int)


def compute_primary(df: pd.DataFrame, error_col: str = "error",
                    cross_col: str = "cross_boundary") -> dict:
    """一次性计算主要终点指标集。"""
    res = {
        "n_samples": int(len(df)),
        "n_images": int(df["source_image_id"].nunique()) if "source_image_id" in df else None,
        "tooth_attr_acc": tooth_attr_acc(df),
        "diag_flip_rate": diag_flip_rate(df),
    }
    if "mislead_target_fdi" in df:
        res["misled_rate"] = misled_rate(df)
    if error_col in df and cross_col in df:
        res["abs"] = abs_metric(df, error_col=error_col, cross_col=cross_col)
    return res
