# -*- coding: utf-8 -*-
"""R3 H2: 把 7B VLM 自身 token 置信度并入 H2 可靠性特征（臂盲口径）。

复用 analyze_h2.load_batch 的特征，合并 results/phase3/vlm_logprob/*.jsonl 的 token 特征，
在 train 上拟合、test 上只评一次，输出 results/phase4/r3_7b/stats_h2/。

用法: python tools/analyze_h2_r2.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code" / "reliability"))
sys.path.insert(0, str(ROOT / "code" / "common"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analyze_h2 as A  # noqa: E402
import model as M  # noqa: E402

SEED = 2026
BASE_BLIND = ["yolo_conf", "les_area", "les_aspect", "img_mean", "img_std", "img_contrast"]
CARD_DEPLOY = ["card_pos_match", "pos_apical", "card_fdi_dup"]
TOK = ["mean_logprob", "min_logprob", "mean_entropy", "fdi_logprob", "fdi_missing"]
OUT = ROOT / "results" / "phase3" / "stats_h2_r2"


def load_lp(path: Path) -> pd.DataFrame:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[~df.get("error", pd.Series([None] * len(df))).notna()].copy() if "error" in df.columns else df
    df = df.drop_duplicates("task_id")
    keep = ["task_id", "n_prompt_tokens", "n_answer_tokens", "mean_logprob", "sum_logprob", "min_logprob",
            "mean_entropy", "max_entropy", "mean_prob", "fdi_char_found", "fdi_logprob", "fdi_prob",
            "fdi_n_tokens", "fwd_ms"]
    return df[[k for k in keep if k in df.columns]]


def prepare(bdir: Path, lp_path: Path, cache: dict) -> pd.DataFrame:
    d = A.load_batch(bdir, cache)
    d = d[d["status"].astype(str) != "geometry/no_same_arch_neighbor"].copy()
    d["card_fdi_dup"] = (d.groupby(["image_id", "arm"])["card_fdi"]
                         .transform(lambda s: s.astype(str).duplicated(keep=False)).astype(int))
    lp = load_lp(lp_path)
    if not lp.empty:
        d = d.merge(lp, on="task_id", how="left")
    d["fdi_missing"] = d["fdi_logprob"].isna().astype(int) if "fdi_logprob" in d.columns else 1
    return d


def rev_err(y, s, rate=0.20):
    return A._review_error(y, s, rate)


def boot_diff(y, s1, s2, images, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    imgs = np.array(sorted(set(images)))
    idx_by = {i: np.where(np.asarray(images) == i)[0] for i in imgs}
    diffs = []
    for _ in range(n):
        pick = rng.choice(imgs, size=len(imgs), replace=True)
        idx = np.concatenate([idx_by[i] for i in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(rev_err(y[idx], s1[idx]) - rev_err(y[idx], s2[idx]))
    return np.percentile(diffs, [2.5, 50, 97.5])


def boot_metric(y, score, fn, images, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    imgs = np.array(sorted(set(images)))
    idx_by = {i: np.where(np.asarray(images) == i)[0] for i in imgs}
    vals = []
    for _ in range(n):
        pick = rng.choice(imgs, size=len(imgs), replace=True)
        idx = np.concatenate([idx_by[i] for i in pick])
        try:
            vals.append(fn(y[idx], score[idx]))
        except Exception:
            pass
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)) if vals else (None, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="results/phase3/h2_test_full")
    ap.add_argument("--train", default="results/phase3/h2_train_full")
    ap.add_argument("--lp", default="results/phase3/vlm_logprob")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    tr = prepare(ROOT / args.train, ROOT / args.lp / "h2_train_full.jsonl", cache)
    te = prepare(ROOT / args.test, ROOT / args.lp / "h2_test_full.jsonl", cache)
    # token 特征缺失插补：用 train 中位数，避免 fillna(0) 把缺失当成"最自信"
    for c in TOK:
        if c not in tr.columns:
            tr[c] = np.nan
        if c not in te.columns:
            te[c] = np.nan
    for c in ("mean_logprob", "min_logprob", "mean_entropy", "fdi_logprob"):
        med = float(np.nanmedian(tr[c])) if tr[c].notna().any() else 0.0
        tr[c] = tr[c].fillna(med)
        te[c] = te[c].fillna(med)
    tr["fdi_missing"] = tr["fdi_missing"].fillna(1).astype(int)
    te["fdi_missing"] = te["fdi_missing"].fillna(1).astype(int)

    y = te["y"].to_numpy(int)
    base_err = float(y.mean())
    print(f"[r2] train={len(tr)} rows / {tr['image_id'].nunique()} imgs | test={len(te)} rows / "
          f"{te['image_id'].nunique()} imgs | base_err={base_err:.4f}", flush=True)

    feats4 = BASE_BLIND
    feats5 = BASE_BLIND + CARD_DEPLOY
    groups_def = {
        "G4_blind_lr": (feats4, "lr"),
        "G5_blind_lr": (feats5, "lr"),
        "G4_blind_rf": (feats4, "rf"),
        "G5_blind_rf": (feats5, "rf"),
        "G4_tok_lr": (feats4 + TOK, "lr"),
        "G5_tok_lr": (feats5 + TOK, "lr"),
        "G4_tok_rf": (feats4 + TOK, "rf"),
        "G5_tok_rf": (feats5 + TOK, "rf"),
    }
    res = {}
    for name, (feats, kind) in groups_def.items():
        clf, p = M.fit_predict(tr, te, feats, model=kind, seed=SEED)
        res[name] = (clf, p, feats, kind)
    g = pd.DataFrame({"group": ["base_err"] + list(groups_def),
                      "reviewed_error": [base_err] + [rev_err(y, res[n][1]) for n in groups_def]})
    g["review_rate"] = [0.0] + [0.20] * len(groups_def)
    g["rel_reduction"] = (base_err - g["reviewed_error"]) / base_err
    g.to_csv(out / "groups.csv", index=False, encoding="utf-8-sig")

    disc = []
    for name, (_, p, feats, kind) in res.items():
        m = M.metrics(y, p)
        disc.append({"model": name, "n_feats": len(feats), **m, "aurc": M.aurc(y, p),
                     "degenerate": bool(M.is_degenerate(p)),
                     "aurc_null_mean": round(float(np.mean([M.aurc(y, np.random.default_rng(SEED).permutation(p))
                                                            for _ in range(200)])), 4)})
    discdf = pd.DataFrame(disc)
    discdf.to_csv(out / "discrimination.csv", index=False, encoding="utf-8-sig")

    # 消融：在 G5_blind 上逐步加 token 特征
    abl = []
    for nm, fs, kind in (
        ("B0_base_blind", BASE_BLIND, "lr"),
        ("B1_+card_deploy", feats5, "lr"),
        ("B2_+token(no card)", BASE_BLIND + TOK, "lr"),
        ("B3_+card+token", feats5 + TOK, "lr"),
        ("B0_base_blind_rf", BASE_BLIND, "rf"),
        ("B3_+card+token_rf", feats5 + TOK, "rf"),
    ):
        _, p = M.fit_predict(tr, te, fs, model=kind, seed=SEED)
        abl.append({"features": nm, "n_feats": len(fs), "kind": kind,
                    "auroc": M.metrics(y, p)["auroc"], "reviewed_error": rev_err(y, p), "aurc": M.aurc(y, p)})
    pd.DataFrame(abl).to_csv(out / "ablation.csv", index=False, encoding="utf-8-sig")

    # CI：单元级 bootstrap（seed 2026，1000 次）
    ci_rows = []
    imgs = te["image_id"].to_numpy()
    for name in ("G5_blind_lr", "G5_tok_lr", "G4_blind_lr", "G5_tok_rf"):
        lo, hi = boot_metric(y, res[name][1], lambda yy, ss: rev_err(yy, ss), imgs)
        au_lo, au_hi = boot_metric(y, res[name][1], lambda yy, ss: M.metrics(yy, ss)["auroc"], imgs)
        ci_rows.append({"group": name, "reviewed_error_ci_lo": lo, "reviewed_error_ci_hi": hi,
                        "auroc_ci_lo": au_lo, "auroc_ci_hi": au_hi})
    # 配对差：tok − 无tok；tok − G4_blind
    for a, b in (("G5_tok_lr", "G5_blind_lr"), ("G5_tok_lr", "G4_blind_lr"), ("G5_tok_rf", "G5_blind_rf")):
        lo, mid, hi = boot_diff(y, res[a][1], res[b][1], imgs)
        ci_rows.append({"group": f"{a} - {b}", "reviewed_error_ci_lo": round(float(lo), 4),
                        "reviewed_error_ci_hi": round(float(hi), 4), "reviewed_error_mid": round(float(mid), 4)})
    pd.DataFrame(ci_rows).to_csv(out / "ci.csv", index=False, encoding="utf-8-sig")

    # 重要性（G5_tok_rf）
    clf, _, fs, _ = res["G5_tok_rf"]
    imp = M.permutation_importance(clf, te, fs, seed=SEED)
    imp.to_csv(out / "importance.csv", index=False, encoding="utf-8-sig")

    te["score_G5_tok_lr"] = res["G5_tok_lr"][1]
    te["score_G5_blind_lr"] = res["G5_blind_lr"][1]
    te.to_csv(out / "feature_table.csv", index=False, encoding="utf-8-sig")

    # 报告
    def row(n):
        return g[g.group == n].iloc[0]

    lines = [
        "# R3 H2：Qwen2.5-VL-7B-4bit token 置信度 → H2 可靠性（臂盲，test 一次性）", "",
        f"- 训练 {len(tr)} 行 / {tr['image_id'].nunique()} 图；测试 {len(te)} 行 / {te['image_id'].nunique()} 图；"
        f"基错误率 **{base_err:.2%}**",
        f"- 基线 G5_blind_lr：复核后错误率 {row('G5_blind_lr')['reviewed_error']:.2%}，相对降幅 "
        f"{row('G5_blind_lr')['rel_reduction']:.1%}",
        f"- **新 G5_tok_lr**：复核后错误率 {row('G5_tok_lr')['reviewed_error']:.2%}，相对降幅 "
        f"{row('G5_tok_lr')['rel_reduction']:.1%}",
        f"- **新 G5_tok_rf**：复核后错误率 {row('G5_tok_rf')['reviewed_error']:.2%}，相对降幅 "
        f"{row('G5_tok_rf')['rel_reduction']:.1%}",
        "",
        "## 分组（复核 20%）", "",
        "| 组 | 复核后错误率 | 相对降幅 |", "|---|---|---|",
    ]
    for _, r in g.iterrows():
        lines.append(f"| {r['group']} | {r['reviewed_error']:.2%} | {r['rel_reduction']:.1%} |")
    lines += ["", "## 区分度", "", "| 模型 | 特征数 | AUROC | AUPRC | ECE | AURC | 退化 |", "|---|---|---|---|---|---|---|"]
    for _, r in discdf.iterrows():
        lines.append(f"| {r['model']} | {int(r['n_feats'])} | {r['auroc']} | {r['auprc']} | {r['ece']} | "
                     f"{r['aurc']} | {r['degenerate']} |")
    lines += ["", "## 消融", "", "| 特征组 | 分类器 | AUROC | 复核后错误率 | AURC |", "|---|---|---|---|---|"]
    for r in abl:
        lines.append(f"| {r['features']} | {r['kind']} | {r['auroc']} | {r['reviewed_error']:.2%} | {r['aurc']} |")
    lines += ["", "## 95% CI（图级 bootstrap，1000 次，seed 2026）", "", "| 比较 | 复核后错误率 CI | AUROC CI |",
              "|---|---|---|"]
    for r in ci_rows:
        c1 = (f"[{r.get('reviewed_error_ci_lo')}, {r.get('reviewed_error_ci_hi')}]"
              if r.get("reviewed_error_ci_lo") is not None else "—")
        c2 = (f"[{r.get('auroc_ci_lo')}, {r.get('auroc_ci_hi')}]"
              if r.get("auroc_ci_lo") is not None else "—")
        lines.append(f"| {r['group']} | {c1} | {c2} |")
    lines += ["", "## 置换重要性（G5_tok_rf）", "", imp.to_string(index=False), "",
              "## 判据", "", "- 目标：G5 口径相对降幅 ≥20% 且 AUROC ≥0.65（test 一次性）。",
              f"- 实测 G5_tok_lr：rel {row('G5_tok_lr')['rel_reduction']:.1%}，AUROC "
              f"{discdf[discdf.model == 'G5_tok_lr'].iloc[0]['auroc']}；"
              f"G5_tok_rf：rel {row('G5_tok_rf')['rel_reduction']:.1%}，AUROC "
              f"{discdf[discdf.model == 'G5_tok_rf'].iloc[0]['auroc']}。",
              "- 负结果如实报告；token 特征来自 teacher-forcing，部署时需一次额外前向（成本另算）。"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]), flush=True)
    print(f"-> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
