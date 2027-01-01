# -*- coding: utf-8 -*-
"""
bootstrap.py —— 以「原图」为重采样单元的聚类 bootstrap（同学A · 阶段2 核心任务3）。

关键点（监测点3）：重采样单元 = source_image_id（原图/患者），而不是扰动样本，
避免把同一原图派生出的多个扰动样本当成独立观测，导致置信区间过窄的伪显著。
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def cluster_bootstrap(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    cluster_col: str = "source_image_id",
    n_boot: int = 2000,
    seed: int = 2024,
    alpha: float = 0.05,
) -> dict:
    """
    聚类 bootstrap：
      - 抽取 n_cluster 个 cluster（有放回），拼接其全部样本，重算 metric。
      - 返回 {estimate, ci_lo, ci_hi, n_clusters, n_samples, alpha}。
    """
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].unique()
    n_clusters = len(clusters)

    # 按 cluster 分组，加速
    groups = {cid: g for cid, g in df.groupby(cluster_col)}

    estimate = metric_fn(df)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(clusters, size=n_clusters, replace=True)
        # 拼接所选 cluster 的样本
        parts = [groups[c] for c in chosen]
        sample = pd.concat(parts, ignore_index=True)
        boots[b] = metric_fn(sample)

    ci_lo = np.percentile(boots, 100 * alpha / 2)
    ci_hi = np.percentile(boots, 100 * (1 - alpha / 2))
    return {
        "estimate": float(estimate),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "ci_level": 1 - alpha,
        "n_clusters": int(n_clusters),
        "n_samples": int(len(df)),
        "boot_mean": float(boots.mean()),
        "boot_std": float(boots.std()),
    }


def paired_diff_bootstrap(
    df: pd.DataFrame,
    group_col: str,
    metric_fn: Callable[[pd.DataFrame], float],
    group_a: str,
    group_b: str,
    cluster_col: str = "source_image_id",
    n_boot: int = 2000,
    seed: int = 2024,
) -> dict:
    """
    主要终点：固定复核率下 G5 vs G4 的指标差值（如牙位归属错误率差），
    同样以 cluster 重采样，返回差值及其 95%CI。
    """
    rng = np.random.default_rng(seed)
    da = df[df[group_col] == group_a]
    db = df[df[group_col] == group_b]
    clusters = df[cluster_col].unique()
    n_clusters = len(clusters)
    ga = {cid: g for cid, g in da.groupby(cluster_col)}
    gb = {cid: g for cid, g in db.groupby(cluster_col)}

    def diff_fn(d):
        a = d[d[group_col] == group_a]
        b = d[d[group_col] == group_b]
        return metric_fn(b) - metric_fn(a)  # b - a

    est = metric_fn(db) - metric_fn(da)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.choice(clusters, size=n_clusters, replace=True)
        parts = []
        for c in chosen:
            if c in ga:
                parts.append(ga[c])
            if c in gb:
                parts.append(gb[c])
        if not parts:
            boots[i] = float("nan")
            continue
        sample = pd.concat(parts, ignore_index=True)
        boots[i] = diff_fn(sample)
    boots = boots[~np.isnan(boots)]
    return {
        "diff_estimate": float(est),
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
        "significant": not (np.percentile(boots, 2.5) <= 0 <= np.percentile(boots, 97.5)),
        "n_boot_valid": int(len(boots)),
    }
