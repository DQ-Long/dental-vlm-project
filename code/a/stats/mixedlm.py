# -*- coding: utf-8 -*-
"""
mixedlm.py —— 混合效应回归模板（同学A · 阶段2 核心任务4）。

因变量 = 诊断错误（二值）；固定效应 = 扰动类型 / IoU / 偏移 / 缩放 / 是否跨界；
随机效应 = source_image_id（随机截距）。

实现：优先用 statsmodels.MixedLM（若可用）；否则用 numpy + scipy 的剖面似然
实现高斯随机截距 LMM，避免新增依赖（符合「环境不私改」红线）。
注：对二值因变量用线性混合模型是课题要求的「模板/空壳」口径，正式结论若需
    更严谨，可替换为 logistic 混合模型（statsmodels.BinomialBayesMixedGLM），
    本文件保留该接口位。
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    _HAS_STATSMODELS = True
except Exception:  # noqa: BLE001
    _HAS_STATSMODELS = False


def build_design(df: pd.DataFrame, x_cols: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    """构造设计矩阵：数值列原样，对象/类别列 one-hot（去掉首类避免共线）。"""
    X = [np.ones((len(df), 1))]  # intercept
    names = ["intercept"]
    for c in x_cols:
        if c not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            X.append(df[c].to_numpy(dtype=float).reshape(-1, 1))
            names.append(c)
        else:
            dummies = pd.get_dummies(df[c], prefix=c, drop_first=True, dtype=float)
            X.append(dummies.to_numpy(dtype=float))
            names += list(dummies.columns)
    return np.hstack(X), names


def _profile_lmm(y: np.ndarray, X: np.ndarray, sizes: list[int]) -> dict:
    """剖面似然拟合高斯随机截距 LMM。返回系数/SE/z/p 与方差分量。"""
    from scipy.optimize import minimize  # 延迟导入

    N, p = X.shape
    M = len(sizes)
    starts = np.cumsum([0] + sizes)  # 每个 cluster 的行区间

    def neg2ll(logvar):
        su2 = float(np.exp(logvar[0]))
        se2 = float(np.exp(logvar[1]))
        # 计算 Σ⁻¹ 块与 β̂（GLS）
        # 逐块累加 XᵀΣ⁻¹X 与 XᵀΣ⁻¹y，避免构造 N×N
        XtSiX = np.zeros((p, p))
        XtSiy = np.zeros(p)
        logdet_total = 0.0
        r_quad = 0.0
        for m in range(M):
            a, b = starts[m], starts[m + 1]
            ni = b - a
            Xi = X[a:b]
            yi = y[a:b]
            ratio = su2 / (se2 + ni * su2)  # Woodbury 系数
            # Σ⁻¹ = (1/se2)(I - ratio * 11ᵀ)
            # XᵀΣ⁻¹X = (1/se2)(XᵀX - ratio * (Xᵀ1)(1ᵀX))
            Xt1 = Xi.sum(axis=0)          # Xᵀ1
            XtXi = Xi.T @ Xi
            XtSiXi = (XtXi - ratio * np.outer(Xt1, Xt1)) / se2
            XtSiX += XtSiXi
            XtSiy += (Xi.T @ yi - ratio * Xt1 * (yi.sum())) / se2
            logdet_total += ni * logvar[1] + np.log(1 + ni * su2 / se2)
        try:
            beta = np.linalg.solve(XtSiX, XtSiy)
        except np.linalg.LinAlgError:
            return 1e12
        # 残差二次型 Σ rᵢᵀ Σᵢ⁻¹ rᵢ
        for m in range(M):
            a, b = starts[m], starts[m + 1]
            ni = b - a
            Xi = X[a:b]
            ri = y[a:b] - Xi @ beta
            ratio = su2 / (se2 + ni * su2)
            r_quad += (ri @ ri - ratio * (ri.sum()) ** 2) / se2
        return logdet_total + r_quad

    best = minimize(neg2ll, x0=[0.0, 0.0], method="Nelder-Mead",
                    options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8})
    su2, se2 = float(np.exp(best.x[0])), float(np.exp(best.x[1]))

    # 重算 β̂ 与 Cov(β̂) = (XᵀΣ⁻¹X)⁻¹
    XtSiX = np.zeros((p, p))
    XtSiy = np.zeros(p)
    for m in range(M):
        a, b = starts[m], starts[m + 1]
        ni = b - a
        Xi = X[a:b]
        yi = y[a:b]
        ratio = su2 / (se2 + ni * su2)
        Xt1 = Xi.sum(axis=0)
        XtSiX += (Xi.T @ Xi - ratio * np.outer(Xt1, Xt1)) / se2
        XtSiy += (Xi.T @ yi - ratio * Xt1 * (yi.sum())) / se2
    beta = np.linalg.solve(XtSiX, XtSiy)
    cov = np.linalg.inv(XtSiX)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    from scipy.stats import norm
    pvals = 2 * (1 - norm.cdf(np.abs(z)))

    return {
        "beta": beta, "se": se, "z": z, "p": pvals,
        "sigma_u2": su2, "sigma_e2": se2,
        "icc": su2 / (su2 + se2),
        "converged": bool(best.success), "nll": float(best.fun),
    }


def fit_lmm(df: pd.DataFrame, y_col: str, x_cols: Iterable[str],
            cluster_col: str = "source_image_id") -> dict:
    """主入口：拟合随机截距混合模型，返回可打印/落盘的结果 dict。"""
    df = df.dropna(subset=[y_col, cluster_col] + list(x_cols)).reset_index(drop=True)
    y = df[y_col].to_numpy(dtype=float)
    X, names = build_design(df, x_cols)
    sizes = df.groupby(cluster_col, sort=False).size().tolist()

    if _HAS_STATSMODELS:
        try:
            md = smf.mixedlm(f"{y_col} ~ " + " + ".join(x_cols), df, groups=df[cluster_col])
            mdf = md.fit(reml=True, method="lbfgs")
            coef = {}
            for nm in mdf.fe_params.index:
                coef[nm] = float(mdf.fe_params[nm])
            return {
                "engine": "statsmodels", "coef": coef,
                "converged": bool(mdf.converged),
                "re_var": float(mdf.cov_re.iloc[0, 0]),
                "loglike": float(mdf.llf),
                "summary": str(mdf.summary()),
            }
        except Exception as e:  # noqa: BLE001
            # 回退到 numpy/scipy 实现
            pass

    res = _profile_lmm(y, X, sizes)
    coef = {names[i]: {"estimate": float(res["beta"][i]), "se": float(res["se"][i]),
                       "z": float(res["z"][i]), "p": float(res["p"][i])} for i in range(len(names))}
    return {
        "engine": "scipy-profile-likelihood", "coef": coef,
        "converged": res["converged"],
        "re_var": res["sigma_u2"], "res_var": res["sigma_e2"],
        "icc": res["icc"], "nll": res["nll"],
        "summary": None,
    }
