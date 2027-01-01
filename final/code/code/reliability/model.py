"""阶段 2.3 模型：按图划分、LR/RF、指标、置换重要性、风险-覆盖率曲线。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

BASE = ["cls_conf", "les_area", "les_aspect", "iou_box"]
GEO = ["iou", "offset_pct", "center_offset_px"]
ANAT = ["neighbor_overlap", "dist_sep_pct", "cross_boundary"]
IMG = ["img_mean", "img_std", "img_contrast"]

SETS = {
    # 全部为 unit 级、与 arm 无关的特征：避免用 offset/iou 这种"扰动剂量"泄露臂身份
    "A0": ["cls_conf"],
    "A1": ["cls_conf", "iou_box", "neighbor_overlap", "dist_sep_pct"],
    "A2": ["cls_conf", "iou_box", "neighbor_overlap", "dist_sep_pct",
           "img_mean", "img_std", "img_contrast"],
    "A3": ["cls_conf", "iou_box", "neighbor_overlap", "dist_sep_pct",
           "img_mean", "img_std", "img_contrast", "les_area", "les_aspect"],
}


def split_by_image(df: pd.DataFrame, seed: int = 2024, ratio: float = 0.7):
    imgs = sorted(df["image_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(imgs)
    k = int(round(len(imgs) * ratio))
    tr, va = set(imgs[:k]), set(imgs[k:])
    train = df[df["image_id"].isin(tr)].copy()
    valid = df[df["image_id"].isin(va)].copy()
    return train, valid


def ece(y, p, bins: int = 10) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() == 0:
            continue
        total += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(total)


def metrics(y, p) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    out = {"n": int(len(y)), "pos_rate": round(float(y.mean()), 4)}
    if len(set(y)) > 1:
        out["auroc"] = round(float(roc_auc_score(y, p)), 4)
        out["auprc"] = round(float(average_precision_score(y, p)), 4)
    else:
        out["auroc"], out["auprc"] = float("nan"), float("nan")
    out["brier"] = round(float(brier_score_loss(y, p)), 4)
    out["ece"] = round(ece(y, p), 4)
    return out


def fit_predict(train: pd.DataFrame, valid: pd.DataFrame, feats: list[str], model: str = "lr", seed: int = 2024):
    Xtr = train[feats].fillna(0.0).to_numpy(float)
    Xva = valid[feats].fillna(0.0).to_numpy(float)
    ytr = train["y"].to_numpy(int)
    if len(set(ytr)) < 2:
        return None, np.full(len(Xva), float(ytr.mean()))
    if model == "lr":
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(Xtr), ytr)
        p = clf.predict_proba(sc.transform(Xva))[:, 1]
    else:
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                     class_weight="balanced", random_state=seed, n_jobs=-1)
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xva)[:, 1]
    return clf, p


def permutation_importance(clf, valid: pd.DataFrame, feats: list[str], seed: int = 2024, n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = valid[feats].fillna(0.0).to_numpy(float)
    y = valid["y"].to_numpy(int)
    if len(set(y)) < 2:
        return pd.DataFrame(columns=["feature", "delta_auroc"])
    base = roc_auc_score(y, clf.predict_proba(X)[:, 1])
    rows = []
    for j, f in enumerate(feats):
        drops = []
        for _ in range(n):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            drops.append(base - roc_auc_score(y, clf.predict_proba(Xp)[:, 1]))
        rows.append({"feature": f, "delta_auroc": round(float(np.mean(drops)), 4)})
    return pd.DataFrame(rows).sort_values("delta_auroc", ascending=False)


def risk_coverage(y, score) -> pd.DataFrame:
    """风险-覆盖曲线（复核口径）。

    `score` 越大 = 越可能出错（越该复核）。人工复核并修正**风险最高的 20%**后，
    剩下的是"最可信的 80%"，报告的是**保留样本**的错误率——这才对应"复核后错误率"。

    返回 coverage 从 0.50 到 1.00、间隔 0.05 的点。
    ⚠ 历史版本曾按 score 降序取前 cov·n（= 最高风险的 cov·n 的错误率），语义相反，已修正。
    """
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    order = np.argsort(s)          # 低分（可信）在前 → 先保留
    ys = y[order]
    rows = []
    n = len(ys)
    for cov in np.arange(1.0, 0.49, -0.05):
        k = max(1, int(round(n * cov)))
        rows.append({"coverage": round(float(cov), 2), "error_rate": round(float(ys[:k].mean()), 4)})
    return pd.DataFrame(rows)


def aurc(y, score) -> float:
    """AURC：风险-覆盖曲线下的面积（越小越好；随机排序 ≈ 总体错误率）。

    与 `risk_coverage` 同口径：coverage=cov 处的风险 = 保留最可信 cov 比例时的错误率。
    """
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    order = np.argsort(s)          # 可信在前
    ys = y[order]
    n = len(ys)
    curve = np.cumsum(ys) / np.arange(1, n + 1)
    return round(float(np.trapezoid(curve, dx=1.0 / n)), 4)


def is_degenerate(score) -> bool:
    """分数为常数（如 oracle 下的 cls_conf 恒为 1.0）时排序无意义，应退回随机复核。"""
    s = np.asarray(score, float)
    if len(s) == 0:
        return True
    s = s[~np.isnan(s)]
    return len(s) == 0 or float(np.nanmax(s) - np.nanmin(s)) < 1e-12
