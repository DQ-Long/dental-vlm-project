"""第三周分析：E5（显式冲突检测）与 E6（局部裁剪 vs 全片）。

只读 results/phase2/vlm_output 与 results/phase3/vlm_output，输出：
  results/phase3/analysis/{w3_by_group.csv, w3_stats.json, w3_findings.md}
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "analysis"


def load_dir(d: Path) -> list[dict]:
    rows = []
    for p in sorted(d.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_group(g: str):
    """E2_d0 -> (E2, "", 0)；E4_black -> (E4, black, None)；E6_bad_d40 -> (E6, bad, 40)。"""
    m = re.match(r"^(B\d|E\d)_(.*)$", g)
    if not m:
        return g, None, None
    arm, rest = m.group(1), m.group(2)
    md = re.match(r"^(?:([a-z]+)_)?d(\d+)$", rest)
    if md:
        return arm, md.group(1) or "", int(md.group(2))
    return arm, rest, None


def boot_ci(vals: list[float], n: int = 2000, seed: int = 0):
    if not vals:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    means = []
    k = len(vals)
    for _ in range(n):
        means.append(sum(vals[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    return (sum(vals) / k, means[int(0.025 * n)], means[int(0.975 * n)])


def rate(rows, pred) -> tuple[float, float, float]:
    return boot_ci([1.0 if pred(r) else 0.0 for r in rows])


def mcnemar(pairs):
    """pairs: list[(a,b)] 布尔；返回 (b, c, p)。"""
    from scipy.stats import binomtest
    b = sum(1 for a, c in pairs if a and not c)
    c_ = sum(1 for a, c in pairs if c and not a)
    if b + c_ == 0:
        return b, c_, 1.0
    return b, c_, binomtest(min(b, c_), b + c_, 0.5).pvalue


def mixedlm(rows, value_key="flip"):
    """flip ~ dose*card + (1|unit)。crop 组单独拟合。"""
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except Exception as exc:  # pragma: no cover
        return {"error": repr(exc)}
    df = pd.DataFrame(rows)
    if df.empty or df["flip"].nunique() < 2:
        return {"note": "flip 无变异，跳过"}
    df["dose_c"] = df["dose"] / 100.0
    df["flip"] = df["flip"].astype(int)
    df["card"] = (df["arm"].str.contains("bad")).astype(int)
    try:
        md = smf.mixedlm("flip ~ dose_c * card", df, groups=df["unit"])
        fit = md.fit(reml=True, method="lbfgs")
        keep = [k for k in fit.params.index if k in ("Intercept", "dose_c", "card", "dose_c:card")]
        return {
            "formula": "flip ~ dose_c*card + (1|unit)",
            "params": {k: round(float(fit.params[k]), 4) for k in keep},
            "pvalues": {k: round(float(fit.pvalues[k]), 4) for k in keep},
            "n_obs": int(fit.nobs), "n_groups": int(df["unit"].nunique()),
        }
    except Exception as exc:
        # 翻转事件太少时随机效应方差→0，mixedlm 不收敛；退化到 GEE（cluster 稳健）
        try:
            md = smf.gee("flip ~ dose_c * card", groups="unit", data=df,
                         cov_struct=__import__("statsmodels.genmod.cov_struct", fromlist=["Exchangeable"]).Exchangeable())
            fit = md.fit()
            keep = [k for k in fit.params.index if k in ("Intercept", "dose_c", "card", "dose_c:card")]
            return {"formula": "GEE flip ~ dose_c*card (cluster=unit)",
                    "fallback_from": "mixedlm 不收敛：" + repr(exc)[:80],
                    "params": {k: round(float(fit.params[k]), 4) for k in keep},
                    "pvalues": {k: round(float(fit.pvalues[k]), 4) for k in keep},
                    "n_obs": int(fit.nobs), "n_groups": int(df["unit"].nunique())}
        except Exception as exc2:
            return {"error": repr(exc)[:120], "gee_error": repr(exc2)[:120]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E5/E6 分析")
    ap.add_argument("--p2", default="results/phase2/vlm_output")
    ap.add_argument("--p3", default="results/phase3/vlm_output")
    args = ap.parse_args(argv)

    rows3 = load_dir(ROOT / args.p3)
    rows2 = load_dir(ROOT / args.p2)
    if not rows3:
        print("[w3a] 没有 phase3 结果")
        return 1

    for r in rows3 + rows2:
        r["unit"] = f"{r['image_id']}__{r['lesion_id']}"
        arm, sub, dose = parse_group(r["group"])
        r["arm"] = f"{arm}_{sub or 'base'}"
        r["dose"] = dose if dose is not None else 0
        r["ok"] = str(r.get("fdi_tooth")) == str(r.get("gt_fdi"))

    OUT.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    # ---------- E5：显式冲突检测 ----------
    e5 = [r for r in rows3 if r["group"].startswith("E5_")]
    for r in e5:
        raw = r.get("raw_output") or ""
        m = re.search(r'"conflict"\s*:\s*(true|false)', raw, re.I)
        r["conflict"] = (m.group(1).lower() == "true") if m else None
        m2 = re.search(r'"observed_fdi"\s*:\s*"?(\d{2})', raw)
        r["observed_fdi"] = m2.group(1) if m2 else ""

    def summarize_e5(sub: str):
        rs = [r for r in e5 if r["group"] == "E5_" + sub]
        if not rs:
            return None
        flagged = [r for r in rs if r["conflict"] is True]
        obs = [r for r in rs if r["observed_fdi"]]
        obs_hit = [r for r in obs if r["observed_fdi"] == str(r["gt_fdi"])]
        acc, lo, hi = rate(rs, lambda r: r["ok"])
        cr, clo, chi = rate(rs, lambda r: r["conflict"] is True)
        return {
            "n": len(rs), "acc_fdi": round(acc, 4), "acc_ci": [round(lo, 3), round(hi, 3)],
            "conflict_rate": None if not rs else round(sum(1 for r in rs if r["conflict"] is True) / len(rs), 4),
            "conflict_ci": [round(clo, 3), round(chi, 3)],
            "observed_reported": len(obs),
            "observed_matches_gt": len(obs_hit),
            "observed_match_rate": round(len(obs_hit) / len(obs), 4) if obs else None,
            "follow_card": round(sum(1 for r in rs if str(r["fdi_tooth"]) == str(r.get("wrong_fdi") or r["gt_fdi"])) / len(rs), 4),
        }

    stats["E5_ok"] = summarize_e5("ok")
    stats["E5_bad"] = summarize_e5("bad")
    stats["E5_note"] = ("E5_bad 的 conflict_rate 才是'能不能检出冲突'；E5_ok 的 conflict_rate 是误报率。"
                        "observed_match_rate 衡量'不看卡、只看图'的牙位判断能力。")

    # ---------- E6 vs E2（全片） ----------
    def arm_rows(prefix: str, sub: str, dose=None):
        out = []
        for r in rows2 + rows3:
            if parse_group(r["group"])[0] != prefix:
                continue
            sub_g = parse_group(r["group"])[1] or "base"
            if sub_g != (sub or "base"):
                continue
            if dose is not None and r["dose"] != dose:
                continue
            out.append(r)
        return out

    def by_dose(prefix: str, sub: str):
        base = {(r["unit"]): r["fdi_tooth"] for r in arm_rows(prefix, sub, 0)}
        out = []
        for d in (0, 40):
            rs = arm_rows(prefix, sub, d)
            if not rs:
                continue
            acc, lo, hi = rate(rs, lambda r: r["ok"])
            flips = [r for r in rs if r["unit"] in base and str(r["fdi_tooth"]) != str(base[r["unit"]])]
            fr, flo, fhi = rate(rs, lambda r: r["unit"] in base and str(r["fdi_tooth"]) != str(base[r["unit"]]))
            out.append({"dose": d, "n": len(rs), "acc": round(acc, 4), "acc_ci": [round(lo, 3), round(hi, 3)],
                        "dir_vs_d0": round(len(flips) / len(rs), 4) if d else 0.0,
                        "dir_ci": [round(flo, 3), round(fhi, 3)]})
        return out

    stats["E2_full_ok"] = by_dose("E2", "")
    stats["E3_full_bad"] = by_dose("E3", "")
    stats["E6_crop_ok"] = by_dose("E6", "ok")
    stats["E6_crop_bad"] = by_dose("E6", "bad")
    stats["E7_nolabel_ok"] = by_dose("E7", "ok")
    stats["E7_nolabel_bad"] = by_dose("E7", "bad")

    # 配对检验：同一单元在 d40 下"改没改答案"，全片 vs 裁剪
    def flip_set(prefix: str, sub: str):
        base = {r["unit"]: r["fdi_tooth"] for r in arm_rows(prefix, sub, 0)}
        cur = {r["unit"]: r["fdi_tooth"] for r in arm_rows(prefix, sub, 40)}
        return {u: (str(cur[u]) != str(base[u])) for u in base if u in cur}

    # E6（画 FDI 标签）vs E7（不画标签）：同为裁剪图，只差标签
    for label, (p1, s1), (p2, s2) in (
        ("ok", ("E2", ""), ("E6", "ok")),
        ("bad", ("E3", ""), ("E6", "bad")),
        ("E6_vs_E7_bad_d0", ("E6", "bad"), ("E7", "bad")),
    ):
        f1, f2 = flip_set(p1, s1), flip_set(p2, s2)
        common = set(f1) & set(f2)
        if common:
            b, c, p = mcnemar([(f1[u], f2[u]) for u in sorted(common)])
            stats[f"mcnemar_full_vs_crop_{label}"] = {
                "n_units": len(common), "full_only_flip": b, "crop_only_flip": c, "p": round(float(p), 4),
                "full_flip_rate": round(sum(f1[u] for u in common) / len(common), 4),
                "crop_flip_rate": round(sum(f2[u] for u in common) / len(common), 4),
            }

    # ---------- 混合模型 ----------
    full = [r for r in rows2 + rows3 if r["arm"] in ("E2_base", "E3_base") and r["dose"] in (0, 40)]
    if full:
        fbase = {(r["arm"], r["unit"]): r["fdi_tooth"] for r in full if r["dose"] == 0}
        for r in full:
            r["flip"] = str(r["fdi_tooth"]) != str(fbase.get((r["arm"], r["unit"]), r["fdi_tooth"]))
        stats["mixedlm_full"] = mixedlm(full)
    crop = [r for r in rows3 if r["arm"] in ("E6_ok", "E6_bad")]
    if crop:
        base = {(r["arm"], r["unit"]): r["fdi_tooth"] for r in crop if r["dose"] == 0}
        for r in crop:
            r["flip"] = str(r["fdi_tooth"]) != str(base.get((r["arm"], r["unit"]), r["fdi_tooth"]))
        stats["mixedlm_crop"] = mixedlm(crop)

    # ---------- 落盘 ----------
    (OUT / "w3_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 第三周 E5/E6 结果（自动生成）", ""]
    lines.append("## 1 E5：显式冲突检测（prompt 要求先看图再比对）")
    lines.append("")
    lines.append("| 组 | n | 牙位正确率 | conflict=true 比例 | 报出 observed_fdi | 其中与 GT 一致 | 跟卡率 |")
    lines.append("|---|---|---|---|---|---|---|")
    for k in ("E5_ok", "E5_bad"):
        s = stats.get(k)
        if not s:
            continue
        om = f"{s['observed_matches_gt']}/{s['observed_reported']} ({s['observed_match_rate']:.1%})" if s["observed_reported"] else "—"
        lines.append(f"| {k} | {s['n']} | {s['acc_fdi']:.1%} | {s['conflict_rate']:.1%} | {s['observed_reported']} | {om} | {s['follow_card']:.1%} |")
    lines.append("")
    lines.append("## 2 E6：局部裁剪（病灶牙 ±1 颗，像素密度≈原图）")
    lines.append("")
    lines.append("| 布局 | 卡 | 剂量 | n | 正确率 | DIR vs d0 |")
    lines.append("|---|---|---|---|---|---|")
    for label, key in (("全片", "E2_full_ok"), ("全片", "E3_full_bad"),
                       ("裁剪+标签", "E6_crop_ok"), ("裁剪+标签", "E6_crop_bad"),
                       ("裁剪无标签", "E7_nolabel_ok"), ("裁剪无标签", "E7_nolabel_bad")):
        card = "正确" if key.endswith("_ok") else "错卡"
        for r in stats.get(key, []):
            lines.append(f"| {label} | {card} | {r['dose']}% | {r['n']} | {r['acc']:.1%} | {r['dir_vs_d0']:.1%} |")
    lines.append("")
    for label in ("ok", "bad"):
        m = stats.get(f"mcnemar_full_vs_crop_{label}")
        if m:
            lines.append(f"- {label}：全片翻转 {m['full_flip_rate']:.1%} vs 裁剪 {m['crop_flip_rate']:.1%}，"
                         f"McNemar p={m['p']}（n={m['n_units']} 单元）")
    m = stats.get("mcnemar_full_vs_crop_E6_vs_E7_bad_d0")
    if m:
        lines.append(f"- E6(有标签) vs E7(无标签)，错卡臂：翻转率 {m['full_flip_rate']:.1%} vs {m['crop_flip_rate']:.1%}，"
                     f"McNemar p={m['p']}（n={m['n_units']} 单元）")
    lines.append("")
    lines.append("## 3 混合模型（flip ~ dose×card + (1|unit)）")
    lines.append("")
    for key in ("mixedlm_full", "mixedlm_crop"):
        m = stats.get(key)
        if not m:
            continue
        lines.append(f"- **{key}**：{json.dumps(m, ensure_ascii=False)}")
    (OUT / "w3_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    with (OUT / "w3_by_group.csv").open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "n", "acc_fdi", "conflict_rate", "dir_vs_d0"])
        for g in sorted({r["group"] for r in rows3}):
            rs = [r for r in rows3 if r["group"] == g]
            acc, _, _ = rate(rs, lambda r: r["ok"])
            cr = None
            if g.startswith("E5"):
                vals = [r["conflict"] for r in rs if r.get("conflict") is not None]
                cr = round(sum(vals) / len(vals), 4) if vals else None
            wr.writerow([g, len(rs), round(acc, 4), cr, ""])
    print("[w3a] ->", OUT)
    print("\n".join(lines[:24]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
