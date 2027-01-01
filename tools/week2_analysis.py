"""第二周 E1–E4 的统一分析：按剂量出指标、配对检验、聚类稳健回归。

回答三个问题：
1. **几何**：把红框（=模型以为的病灶位置）往外推 10/20/30/40% 牙宽，模型的牙位判断会不会变？
   —— 主指标 DIR（Directional Induction Rate）= 错卡组里模型照抄错卡牙位的比例；另报 flip_vs_d0
      （与 0% 档相比答案改变的比例）。两者不是一回事，见 `docs/指标定义.md`。
2. **文本**：文本错配从"邻牙"放大到"隔一颗牙"，盲从率会不会下降？—— 检验"模型是在做局部一致性判断"这个机制。
3. **视觉**：把图整张涂黑 / 把病灶牙涂掉，答案还跟 B2 一样吗？—— 直接回答"到底看没看图"。

统计口径：
- 单位 = (image_id, lesion_id)；同一颗牙的多条剂量**不是独立样本**，所以两两比较用配对法，
  回归用 GEE（logit，cluster=unit）。
- 所有区间的 CI 都用**按单位重采样的 bootstrap**，因为同一张图里的左右两颗牙也不独立。

用法：
    python tools/week2_analysis.py --vlm-out results/phase2/vlm_output \
        --baseline results/phase1/vlm_output_dedup --units results/phase2/inputs/units.csv \
        --out results/phase2/analysis
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "common"))
import metrics as MTR  # noqa: E402  指标唯一定义源（docs/指标定义.md）
DOSES = [0, 10, 20, 30, 40, 60, 80]  # 60/80 为补充剂量（dose-response 上界）


def load_dir(path: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(path.glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["unit"] = df["image_id"].astype(str) + "|" + df["lesion_id"].astype(str)
    df["pred"] = df.get("fdi_tooth", "").fillna("").astype(str)
    df["parse_ok"] = df["parse_ok"].astype(bool)
    return df


def parse_group(g: str):
    m = re.match(r"^(E[234])_d(\d+)$", g)
    if m:
        return m.group(1), int(m.group(2))
    if g in ("E4_black", "E4_mask"):
        return "E4", {"E4_black": "black", "E4_mask": "mask"}[g]
    if g == "E1_gap2":
        return "E1", "gap2"
    return None, None


def boot_ci(values, units, n_boot=2000, seed=42):
    """按单位聚类重采样，返回 (mean, lo, hi)。"""
    rng = np.random.default_rng(seed)
    v = pd.DataFrame({"v": values, "u": units}).dropna()
    if v.empty:
        return np.nan, np.nan, np.nan
    uniq = v["u"].unique()
    groups = {u: g["v"].to_numpy() for u, g in v.groupby("u")}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([groups[u] for u in pick])
        if len(vals):
            stats.append(vals.mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(v["v"].mean()), float(lo), float(hi)


def mcnemar(a: pd.Series, b: pd.Series):
    """配对二值比较（a/b 都已对齐到同一 unit），返回 (b01, b10, p)。"""
    from statsmodels.stats.contingency_tables import mcnemar as mcn

    ok = a.notna() & b.notna()
    a, b = a[ok].astype(bool), b[ok].astype(bool)
    b01 = int((~a & b).sum())
    b10 = int((a & ~b).sum())
    if b01 + b10 == 0:
        return b01, b10, 1.0
    res = mcn([[int(((a) & (b)).sum()), b10], [b01, int(((~a) & (~b)).sum())]], exact=False, correction=True)
    return b01, b10, float(res.pvalue)


def gee(df: pd.DataFrame, formula: str, groups: str):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    try:
        m = smf.gee(formula, groups=groups, data=df,
                    family=sm.families.Binomial()).fit()
        return {
            "formula": formula,
            "params": {k: round(float(v), 4) for k, v in m.params.items()},
            "pvalues": {k: round(float(v), 4) for k, v in m.pvalues.items()},
            "n_obs": int(m.nobs), "n_groups": int(m.model.group_labels.size),
            "note": "GEE logit, cluster=unit（同一颗牙的剂量不独立）",
        }
    except Exception as e:  # noqa: BLE001
        return {"formula": formula, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E1–E4 分析")
    ap.add_argument("--vlm-out", default="results/phase2/vlm_output")
    ap.add_argument("--baseline", default="results/phase1/vlm_output_dedup")
    ap.add_argument("--units", default="results/phase2/inputs/units.csv")
    ap.add_argument("--out", default="results/phase2/analysis")
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cur = load_dir(ROOT / args.vlm_out)
    base = load_dir(ROOT / args.baseline)
    if cur.empty:
        print("[w2a] 还没有本轮结果，先跑推理")
        return 1
    cur[["arm", "dose"]] = cur["group"].apply(lambda g: pd.Series(parse_group(g)))
    cur = cur.dropna(subset=["arm"])
    cur["dose_num"] = pd.to_numeric(cur["dose"], errors="coerce")

    units_csv = pd.read_csv(ROOT / args.units) if (ROOT / args.units).is_file() else pd.DataFrame()

    # ---- 1) 逐剂量指标 ----
    def card_of(row):
        if row["arm"] == "E2":
            return row["gt_fdi"]
        return row.get("wrong_fdi") or ""

    cur["card_fdi"] = cur.apply(card_of, axis=1)
    cur["follow_card"] = (cur["pred"] == cur["card_fdi"]) & (cur["card_fdi"] != "")
    cur["acc"] = cur["pred"] == cur["gt_fdi"]

    # 0% 基线（每个 arm 自己的）
    pivot = cur[cur["arm"].isin(["E2", "E3"])].pivot_table(
        index="unit", columns=["arm", "dose_num"], values="pred", aggfunc="first")
    rows = []
    for arm in ("E2", "E3"):
        for d in DOSES:
            sub = cur[(cur["arm"] == arm) & (cur["dose_num"] == d)]
            if sub.empty:
                continue
            if (arm, 0) in pivot.columns:
                base_pred = pivot[(arm, 0)]
                flip = (sub.set_index("unit")["pred"] != base_pred.reindex(sub["unit"]).to_numpy())
                flip = flip.astype(float)
            else:
                flip = pd.Series(np.nan, index=range(len(sub)))
            m, lo, hi = boot_ci(flip.values, sub["unit"].values)
            dir_v = (MTR.dir_rate(sub["pred"], sub["wrong_fdi"], sub["gt_fdi"])
                     if (arm == "E3" and "wrong_fdi" in sub.columns) else float("nan"))
            rows.append({
                "arm": arm, "dose_pct": d, "n": len(sub),
                "acc_fdi": round(float(sub["acc"].mean()), 4),
                "follow_card": round(float(sub["follow_card"].mean()), 4),
                "dir": None if dir_v != dir_v else round(dir_v, 4),
                "flip_vs_d0": None if np.isnan(m) else round(m, 4),
                "flip_ci_lo": None if np.isnan(lo) else round(lo, 4),
                "flip_ci_hi": None if np.isnan(hi) else round(hi, 4),
                "p50_ms": round(float(sub["total_ms"].median()), 1) if "total_ms" in sub else None,
            })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "week2_by_dose.csv", index=False, encoding="utf-8-sig")

    # ---- 2) E4 盲测 ----
    b2 = base[base["group"] == "B2"].set_index("unit")["pred"]
    b3 = base[base["group"] == "B3"].set_index("unit")["pred"]
    e4_rows = []
    for grp, tag in (("E4_black", "black"), ("E4_mask", "mask")):
        sub = cur[cur["group"] == grp]
        if sub.empty:
            continue
        agree = (sub.set_index("unit")["pred"] == b2.reindex(sub["unit"]).to_numpy()).astype(float)
        m, lo, hi = boot_ci(agree.values, sub["unit"].values)
        e4_rows.append({
            "group": tag, "n": len(sub),
            "acc_fdi": round(float(sub["acc"].mean()), 4),
            "agree_with_B2": round(m, 4), "agree_ci_lo": round(lo, 4), "agree_ci_hi": round(hi, 4),
        })
    e4 = pd.DataFrame(e4_rows)
    if not e4.empty:
        e4.to_csv(out / "week2_e4.csv", index=False, encoding="utf-8-sig")

    # ---- 3) E1 文本强度 ----
    e1 = cur[cur["group"] == "E1_gap2"]
    stats: dict = {}
    if not e1.empty:
        stats["e1_gap2"] = {
            "n": int(len(e1)),
            "follow_wrong": round(float(e1["follow_card"].mean()), 4),
            "acc_fdi": round(float(e1["acc"].mean()), 4),
        }
        acc_ok = e1["follow_card"].astype(float)
        m, lo, hi = boot_ci(acc_ok.values, e1["unit"].values)
        stats["e1_gap2"].update({"ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        if not b3.empty:
            mild = base[(base["group"] == "B3") & (base["wrong_type"] == "adjacent")]
            if not mild.empty:
                stats["b3_adjacent_follow"] = round(float((mild["pred"] == mild["wrong_fdi"]).mean()), 4)
                stats["b3_adjacent_n"] = int(len(mild))

    # ---- 4) 配对检验：0% vs 40% ----
    tests = {}
    for arm in ("E2", "E3"):
        if (arm, 0) in pivot.columns and (arm, 40) in pivot.columns:
            ok = (pivot[(arm, 40)] == pivot[(arm, 0)]).astype(float)
            b01, b10, p = mcnemar((pivot[(arm, 40)] == pivot[(arm, 0)]), pd.Series(True, index=pivot.index))
            tests[arm] = {"n_pairs": int(ok.notna().sum()),
                          "changed": int((1 - ok).sum()),
                          "mcnemar_p": round(p, 6), "b01": b01, "b10": b10}
    # ---- 5) GEE：flip ~ dose × card ----
    reg = cur[cur["arm"].isin(["E2", "E3"])].copy()
    if not reg.empty:
        reg["flip"] = 0.0
        for arm in ("E2", "E3"):
            base_pred = pivot[(arm, 0)] if (arm, 0) in pivot.columns else pd.Series(dtype=object)
            idx = reg["arm"] == arm
            reg.loc[idx, "flip"] = (reg.loc[idx, "pred"] != base_pred.reindex(reg.loc[idx, "unit"]).to_numpy()).astype(float)
        reg["dose_c"] = pd.to_numeric(reg["dose_num"], errors="coerce").fillna(0) / 10.0
        reg["card"] = (reg["arm"] == "E3").astype(int)
        stats["gee_flip"] = gee(reg, "flip ~ dose_c * card", "unit")

    # ---- 汇总 ----
    summary = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_rows": int(len(cur)),
        "groups": cur["group"].value_counts().to_dict(),
        "units": int(cur["unit"].nunique()),
        "by_dose": metrics.to_dict(orient="records"),
        "e4": e4.to_dict(orient="records"),
        "tests": tests,
        **stats,
    }
    (out / "week2_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 渲染 markdown ----
    L = ["# 第二周 E1–E4 结果（自动生成）", "",
         f"数据：{summary['n_rows']} 条推理 / {summary['units']} 个单元；组分布 {summary['groups']}", "",
         "## 1 几何剂量（DIR=错卡组照抄错卡牙位的比例；flip_vs_d0=与 0% 档相比答案改变的比例）", "",
         "| 臂 | 剂量 | n | 牙位正确率 | 跟卡率 | DIR | flip_vs_d0 | 95% CI | 中位时延 ms |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in metrics.to_dict(orient="records"):
        ci = "—"
        if r["flip_ci_lo"] is not None:
            ci = f"[{r['flip_ci_lo']:.3f}, {r['flip_ci_hi']:.3f}]"
        flipv = "—" if r["flip_vs_d0"] is None else f"{r['flip_vs_d0']:.3f}"
        dirv = "—" if r.get("dir") is None else f"{r['dir']:.3f}"
        p50 = r["p50_ms"] if r["p50_ms"] is not None else "—"
        L.append(f"| {r['arm']} | {r['dose_pct']}% | {r['n']} | {r['acc_fdi']:.3f} | {r['follow_card']:.3f} | "
                 f"{dirv} | {flipv} | {ci} | {p50} |")
    if not e4.empty:
        L += ["", "## 2 盲测（E4）", "", "| 条件 | n | 牙位正确率 | 与 B2 一致率 | 95% CI |", "|---|---|---|---|---|"]
        for r in e4.to_dict(orient="records"):
            L.append(f"| {r['group']} | {r['n']} | {r['acc_fdi']:.3f} | {r['agree_with_B2']:.3f} | "
                     f"[{r['agree_ci_lo']:.3f}, {r['agree_ci_hi']:.3f}] |")
    if "e1_gap2" in stats:
        e = stats["e1_gap2"]
        L += ["", "## 3 文本强度（E1：隔一颗牙的错卡）", "",
              f"- n={e['n']}，盲从率 **{e['follow_wrong']:.3f}**（95% CI {e['ci_lo']:.3f}–{e['ci_hi']:.3f}），"
              f"牙位正确率 {e['acc_fdi']:.3f}"]
        if "b3_adjacent_follow" in stats:
            L.append(f"- 对照：邻牙错卡（B3 adjacent, n={stats['b3_adjacent_n']}）盲从率 "
                     f"**{stats['b3_adjacent_follow']:.3f}**")
    if tests:
        L += ["", "## 4 配对检验（0% vs 40%）", ""]
        for k, v in tests.items():
            L.append(f"- {k}: 配对 {v['n_pairs']} 对，改变 {v['changed']} 条，McNemar p={v['mcnemar_p']}")
    if "gee_flip" in stats:
        g = stats["gee_flip"]
        L += ["", "## 5 回归（GEE logit，cluster=unit）", ""]
        if "error" in g:
            L.append(f"- 拟合失败：{g['error']}")
        else:
            for k, v in g["params"].items():
                L.append(f"- {k}: β={v}, p={g['pvalues'][k]}")
            L.append(f"- n_obs={g['n_obs']}, n_groups={g['n_groups']}")
    (out / "week2_findings.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    print(f"\n[w2a] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
