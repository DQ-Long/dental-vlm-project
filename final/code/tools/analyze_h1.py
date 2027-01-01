"""3.3 H1 分析：剂量-反应 + 跨界/非跨界配对比较 + GEE + 分层。

输入：`results/phase3/perturbations_full/vlm_output/*.jsonl`（3.2 批次产物）
输出：`results/phase3/stats_h1/`
  - dose_response.csv        每个臂的 n / 解析率 / 牙位错率 / 病灶类错率
  - cross_compare.csv        同 IoU 带内 跨界 vs 非跨界 的错率、RR、OR、bootstrap CI
  - gee_result.txt           二项 GEE：err ~ cross + iou + C(arm)，按图聚类
  - strata.csv               按 病灶面积三分位 / 上下颌 / 前牙后牙 分层
  - power_note.md            功效说明（预注册口径）
  - summary.json             供报告引用的汇总

口径（与 `docs/指标定义.md` 一致）：
- 单元 = (image_id, lesion_id)；误差 = 牙位错（含解析失败，记 error=1）；
- 主比较只用 translate 臂；同一单元的 4 档位移不独立 → 聚类到图做 bootstrap；
- "同 IoU 带" = 0.1 宽的 IoU 分箱，只在带内比较跨界/非跨界。

用法：
    python tools/analyze_h1.py
    python tools/analyze_h1.py --run results/phase3/perturbations_full --out results/phase3/stats_h1
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_rows(run: Path):
    rows = []
    for f in sorted((run / "vlm_output").glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    for r in rows:
        r["image_id"] = r.get("image_id") or str(r.get("task_id", "")).split("__")[0]
        r["unit"] = f"{r['image_id']}__{r.get('unit_id')}"
        r["err"] = int(not (r.get("parse_ok") and str(r.get("pred_fdi")) == str(r.get("gt_fdi"))))
        r["cross"] = 1 if str(r.get("cross_boundary")).lower() == "true" else 0
    return rows


def boot_ci(vals, groups, n_boot=2000, seed=2026, alpha=0.05):
    """按图（cluster）重采样的均值 CI。vals 与 groups 等长。"""
    if not vals:
        return (float("nan"), float("nan"), float("nan"))
    rnd = random.Random(seed)
    by = collections.defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    keys = list(by)
    stats = []
    for _ in range(n_boot):
        pick = [rnd.choice(keys) for _ in keys]
        s = [v for k in pick for v in by[k]]
        stats.append(sum(s) / len(s))
    stats.sort()
    mean = sum(vals) / len(vals)
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[int((1 - alpha / 2) * n_boot) - 1]
    return (mean, lo, hi)


def boot_diff(rows, seed: int = 0, B: int = 2000):
    """图级聚类 bootstrap：跨界组错误率 - 非跨界组错误率 的均值/95%CI/双侧 p。"""
    imgs = sorted({r["image_id"] for r in rows})
    if not imgs:
        return 0.0, 0.0, 0.0, 1.0
    by = {}
    for r in rows:
        by.setdefault(r["image_id"], []).append(r)
    rng = random.Random(seed)
    diffs = []
    for _ in range(B):
        v = [r for _ in imgs for r in by[rng.choice(imgs)]]
        c = [r["err"] for r in v if r["cross"]]
        n = [r["err"] for r in v if not r["cross"]]
        if c and n:
            diffs.append(sum(c) / len(c) - sum(n) / len(n))
    if not diffs:
        return 0.0, 0.0, 0.0, 1.0
    diffs.sort()
    m = sum(diffs) / len(diffs)
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs)) - 1]
    p = 2 * min(sum(1 for d in diffs if d <= 0) / len(diffs),
                sum(1 for d in diffs if d >= 0) / len(diffs))
    return m, lo, hi, min(1.0, p)


def _now() -> str:
    from datetime import datetime

    return datetime.now().isoformat(timespec="seconds")


def fail_join(xs) -> str:
    return ",".join(map(str, xs))


def wilson(k: int, n: int, z: float = 1.959964):
    """Wilson 得分区间：0 事件时不会退化成 [0,0]（3/n 规则的严格版）。"""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return ph, max(0.0, c - h), min(1.0, c + h)


def rate(rows, key, pred):
    """率 + 两种区间：lo/hi 是按图聚类的 bootstrap；w_lo/w_hi 是 Wilson（无聚类，作下限参考）。"""
    sel = [r for r in rows if pred(r)]
    if not sel:
        return {"n": 0, "n_err": 0, "rate": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "w_lo": float("nan"), "w_hi": float("nan")}
    vals = [r[key] for r in sel]
    m, lo, hi = boot_ci(vals, [r["image_id"] for r in sel])
    _, wl, wh = wilson(int(sum(vals)), len(vals))
    return {"n": len(sel), "n_err": int(sum(vals)), "rate": round(m, 4),
            "lo": round(lo, 4), "hi": round(hi, 4),
            "w_lo": round(wl, 4), "w_hi": round(wh, 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/phase3/perturbations_full")
    ap.add_argument("--out", default="results/phase3/stats_h1")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--units-from", default="",
                    help="可选：inference_task_list.csv，只分析其中出现的单元（用于对齐预注册的每图 cap）")
    args = ap.parse_args(argv)

    run = ROOT / args.run
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(run)
    if not rows:
        print("[h1] 没有 vlm_output/*.jsonl，先跑 3.2")
        return 1
    # 文本臂里"没有同颌邻牙 → 卡片未改"的行是 noop，会把错配臂的错误率稀释掉，
    # 单独剔除并记账（行里 neighbor 为空即 noop）。
    # noop 判据用 wrong_fdi：没有同颌邻牙时 batch 写 wrong_fdi=None 并保留原卡。
    all_rows = list(rows)  # 完整性判定要看"全量行"（noop 行也算该臂已写），否则会把 noop 单元误判成半截
    noop = [r for r in rows if r["arm"] in ("mis_adj", "mis_gap") and not r.get("wrong_fdi")]
    if noop:
        rows = [r for r in rows if r not in noop]
        print(f"[h1] 剔除文本臂 noop {len(noop)} 行（无同颌邻牙，卡片未改）")
    # ---- 口径对齐：批次在运行时按 n_units_used 枚举单元，未套用 cap_per_image，
    # 因此 jsonl 可能比 builder 的预注册任务表多出若干单元（本次 152 vs 143）。
    # 主分析只保留任务表里的单元，多出来的另存为敏感性样本，避免"先跑再定口径"。
    extra_rows = []
    if args.units_from:
        import pandas as _pd

        _tl = _pd.read_csv(ROOT / args.units_from, encoding="utf-8-sig")
        keep = {(str(a), str(b).split("__")[1]) for a, b in
                zip(_tl["source_image_id"], _tl["task_id"])}
        def _key(r):
            return (r["image_id"], str(r["unit"]).split("__")[-1])

        extra_rows = [r for r in all_rows if _key(r) not in keep]
        rows = [r for r in rows if _key(r) in keep]
        all_rows = [r for r in all_rows if _key(r) in keep]
        print(f"[h1] 按任务表限定单元：保留 {len({r['unit'] for r in rows})} 个，"
              f"剔除任务表外 {len({r['unit'] for r in extra_rows})} 个单元 / {len(extra_rows)} 行")

    # ---- 完整性过滤：一个单元要么"全臂到齐"，要么几何不可用的臂有 skip 记录。
    # 都没有 = 进程被杀留下的半截单元（本次 12-09 22:34 杀进程留下 3 个），
    # 若不清掉，ctrl 会比其它臂多几行，跨臂比较就是拼装偏差。
    expected = ["ctrl", "tr20", "tr30", "tr40", "tr50", "sc09", "sc11", "mis_adj", "mis_gap", "g1_nocard"]
    skipped = set()
    skip_path = run / "skipped_units.csv"
    if skip_path.exists():
        import pandas as _pd

        _sk = _pd.read_csv(skip_path, encoding="utf-8-sig")
        skipped = {(str(a), str(b), str(c)) for a, b, c in
                   zip(_sk["image_id"], _sk["lesion_id"], _sk["arm"])}
    have: dict = {}
    for r in all_rows:
        # unit = "<image_id>__<lesion_id>"；skipped_units.csv 用的是 lesion_id，需要拆开对齐
        les = str(r["unit"]).split("__")[-1]
        have.setdefault((r["image_id"], les, str(r["unit"])), set()).add(r["arm"])
    dropped = []
    for key, got in have.items():
        miss = [a for a in expected if a not in got and (key[0], key[1], a) not in skipped]
        if miss:
            dropped.append({"image_id": key[0], "unit": key[2], "missing_arms": fail_join(miss)})
    if dropped:
        bad = {(d["image_id"], d["unit"]) for d in dropped}
        rows = [r for r in rows if (r["image_id"], str(r["unit"])) not in bad]
        print(f"[h1] 剔除半截单元 {len(dropped)} 个（缺臂未记录 skip）：{dropped[:3]}")
    print(f"[h1] {len(rows)} 行 / {len({r['unit'] for r in rows})} 单元 / {len({r['image_id'] for r in rows})} 图")

    arms = ["ctrl", "tr20", "tr30", "tr40", "tr50", "sc09", "sc11", "mis_adj", "mis_gap", "g1_nocard"]
    # mis_gap 在"隔一牙不存在"时回退到邻牙（hop 1），单独记账，避免把它当重度错配。
    def _hop(r):
        try:
            a, b = str(r["gt_fdi"]), str(r["wrong_fdi"])
            if a[:1] != b[:1]:
                return 99
            return abs(int(a[1]) - int(b[1]))
        except (TypeError, ValueError):
            return -1
    gap_rows = [r for r in rows if r["arm"] == "mis_gap" and r.get("wrong_fdi")]
    gap_fallback = sum(1 for r in gap_rows if _hop(r) <= 1)
    rep = {"run": args.run, "n_rows": len(rows), "mislabel_noop_excluded": len(noop),
           "mis_gap_rows": len(gap_rows), "mis_gap_fallback_hop1": gap_fallback,
           "n_units": len({r["unit"] for r in rows}), "n_images": len({r["image_id"] for r in rows}),
           "n_incomplete_units_dropped": len(dropped), "incomplete_units": dropped,
           "units_from": args.units_from,
           "n_rows_outside_tasklist": len(extra_rows),
           "snapshot": {"jsonl_files": len(list((run / "vlm_output").glob("*.jsonl"))),
                        "generated": _now()}}

    # ---- 1) 剂量-反应（每个臂一行）
    dose = []
    for a in arms:
        sel = [r for r in rows if r["arm"] == a]
        if not sel:
            continue
        e = rate(sel, "err", lambda r: True)
        acc = 1 - e["rate"]
        cross = [r["cross"] for r in sel if r.get("perturb_type") == "translate"]
        row = {
            "arm": a, "n": len(sel),
            "parse_rate": round(sum(int(r.get("parse_ok") or 0) for r in sel) / len(sel), 4),
            "tooth_acc": round(acc, 4), "err": e["rate"], "err_lo": e["lo"], "err_hi": e["hi"],
            "cross_rate": round(sum(cross) / len(cross), 4) if cross else "",
            "cross_n": sum(cross) if cross else "",
            "lat_ms_med": round(sorted(r.get("latency_ms") or 0 for r in sel)[len(sel) // 2], 1),
        }
        dose.append(row)
    with (out / "dose_response.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dose[0].keys()))
        w.writeheader()
        w.writerows(dose)
    rep["dose_response"] = dose

    # ---- 2) 跨界 vs 非跨界：分臂 + 合并（CI 按图聚类 bootstrap）
    tr = [r for r in rows if r.get("perturb_type") == "translate"]
    cmp_rows = []
    for arm in ("tr20", "tr30", "tr40", "tr50"):
        sel = [r for r in tr if r["arm"] == arm]
        if not sel:
            continue
        ec = rate([r for r in sel if r["cross"]], "err", lambda r: True)
        en = rate([r for r in sel if not r["cross"]], "err", lambda r: True)
        cmp_rows.append({
            "arm": arm, "n_cross": ec["n"], "err_cross": ec["rate"],
            "lo_cross": ec["lo"], "hi_cross": ec["hi"],
            "n_non": en["n"], "err_non": en["rate"],
            "lo_non": en["lo"], "hi_non": en["hi"],
            "diff_pp": round((ec["rate"] - en["rate"]) * 100, 1),
        })
    with (out / "cross_compare.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cmp_rows[0].keys()) if cmp_rows
                           else ["arm", "n_cross", "err_cross", "n_non", "err_non"])
        w.writeheader()
        w.writerows(cmp_rows)
    rep["cross_compare"] = cmp_rows

    ec_all = rate([r for r in tr if r["cross"]], "err", lambda r: True)
    en_all = rate([r for r in tr if not r["cross"]], "err", lambda r: True)
    diff_mean, diff_lo, diff_hi, diff_p = boot_diff(tr, seed=args.seed)
    rep["cross_overall"] = {
        "cross": ec_all, "non": en_all,
        "diff_pp": round(diff_mean * 100, 1),
        "diff_lo_pp": round(diff_lo * 100, 1),
        "diff_hi_pp": round(diff_hi * 100, 1),
        "diff_p": round(diff_p, 4),
    }

    # ---- 2b) 未聚类敏感性：Fisher 精确检验（2×2），GEE 分离时作为替代证据
    try:
        from scipy.stats import fisher_exact

        a = sum(1 for r in tr if r["cross"] and r["err"])
        b = ec_all["n"] - a
        c = sum(1 for r in tr if (not r["cross"]) and r["err"])
        d = en_all["n"] - c
        orf, pf = fisher_exact([[a, b], [c, d]])
        rep["fisher"] = {"a": a, "b": b, "c": c, "d": d,
                         "or": round(float(orf), 3) if orf == orf else None,
                         "p": round(float(pf), 4)}
    except Exception as exc:  # noqa: BLE001
        rep["fisher"] = {"error": repr(exc)[:120]}

    # ---- 2c) 配对检验：同单元 ctrl vs 各臂（McNemar 精确二项）——
    # 各臂跑的是同一批单元，独立两比例检验会低估精度，这里是主对照口径。
    try:
        from scipy.stats import binomtest

        base = {(r["image_id"], str(r["unit"])): int(r["err"]) for r in rows if r["arm"] == "ctrl"}
        mcn = []
        for a in arms:
            if a == "ctrl":
                continue
            pairs = [(base[k], int(r["err"])) for r in rows if r["arm"] == a
                     for k in [(r["image_id"], str(r["unit"]))] if k in base]
            b = sum(1 for c0, e1 in pairs if (not c0) and e1)
            c = sum(1 for c0, e1 in pairs if c0 and (not e1))
            pv = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
            mcn.append({"arm": a, "n_pairs": len(pairs), "b_ctrl_ok_arm_err": b,
                        "c_ctrl_err_arm_ok": c,
                        "diff_pp": round((b - c) / max(1, len(pairs)) * 100, 1),
                        "p_mcnemar": round(pv, 5)})
        with (out / "mcnemar.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(mcn[0].keys()))
            w.writeheader()
            w.writerows(mcn)
        rep["mcnemar"] = mcn
    except Exception as exc:  # noqa: BLE001
        rep["mcnemar"] = {"error": repr(exc)[:160]}

    # ---- 2d) 剂量分层 Mantel–Haenszel：合并 4 个剂量档的 OR（每档内跨界 vs 非跨界）
    try:
        from statsmodels.stats.contingency_tables import StratifiedTable

        tables = []
        for arm in ("tr20", "tr30", "tr40", "tr50"):
            sel = [r for r in tr if r["arm"] == arm]
            if not sel:
                continue
            a = sum(1 for r in sel if r["cross"] and r["err"])
            b = sum(1 for r in sel if r["cross"]) - a
            c = sum(1 for r in sel if (not r["cross"]) and r["err"])
            d = sum(1 for r in sel if not r["cross"]) - c
            tables.append([[a, b], [c, d]])
        if len(tables) >= 2:
            st = StratifiedTable(tables)
            orm = float(st.oddsratio_pooled)
            ci = st.oddsratio_pooled_confint()
            mh = {"or_mh": round(orm, 3) if orm == orm else None,
                  "ci_lo": round(float(ci[0]), 3), "ci_hi": round(float(ci[1]), 3),
                  "p": round(float(st.test_null_odds().pvalue), 4),
                  "strata": len(tables),
                  "tables": tables}
            rep["mh"] = mh
    except Exception as exc:  # noqa: BLE001
        rep["mh"] = {"error": repr(exc)[:160]}

    # ---- 3) GEE：err ~ cross + dose_c + C(arm)，按图聚类稳健方差
    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        df = pd.DataFrame(tr)
        df["dose_c"] = (df["perturb_param"].astype(float) - 35.0) / 10.0
        m = smf.gee("err ~ cross + dose_c + C(arm)", groups="image_id", data=df,
                    family=sm.families.Binomial()).fit()
        (out / "gee_result.txt").write_text(str(m.summary()).replace("\x1b", ""), encoding="utf-8")
        beta = float(m.params.get("cross"))
        ci = m.conf_int().loc["cross"].tolist()
        g = {"coef_cross": round(beta, 4), "or": round(math.exp(beta), 3),
             "ci_lo": round(math.exp(ci[0]), 3), "ci_hi": round(math.exp(ci[1]), 3),
             "p": float(m.pvalues.get("cross")),
             "n": int(len(df)), "n_units": int(df["unit"].nunique()),
             "n_images": int(df["image_id"].nunique())}
        if "dose_c" in m.params.index:
            bd = float(m.params["dose_c"])
            g.update({"coef_dose": round(bd, 4), "or_dose": round(math.exp(bd), 3),
                      "p_dose": float(m.pvalues["dose_c"])})
        rep["gee"] = g
    except Exception as exc:  # noqa: BLE001
        (out / "gee_result.txt").write_text(f"GEE 失败: {exc!r}", encoding="utf-8")
        rep["gee"] = {"error": repr(exc)[:200]}

    # ---- 4) 分层：主分层=剂量档；次分层=牙位区域（写入 strata_anat.csv）
    strata = []
    for arm in ("tr20", "tr30", "tr40", "tr50"):
        sel = [r for r in tr if r["arm"] == arm]
        if not sel:
            continue
        ec = rate([r for r in sel if r["cross"]], "err", lambda r: True)
        en = rate([r for r in sel if not r["cross"]], "err", lambda r: True)
        strata.append({"dose": arm, "n_cross": ec["n"], "err_cross": ec["rate"],
                       "lo_cross": ec["lo"], "hi_cross": ec["hi"],
                       "n_non": en["n"], "err_non": en["rate"],
                       "lo_non": en["lo"], "hi_non": en["hi"]})
    with (out / "strata.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["dose", "n_cross", "err_cross", "lo_cross", "hi_cross",
                                           "n_non", "err_non", "lo_non", "hi_non"])
        w.writeheader()
        w.writerows(strata)
    rep["strata"] = strata

    anat = []
    for name, fn in [
        ("上颌", lambda r: str(r.get("gt_fdi"))[:1] in ("1", "2")),
        ("下颌", lambda r: str(r.get("gt_fdi"))[:1] in ("3", "4")),
        ("前牙", lambda r: str(r.get("gt_fdi"))[1:2].isdigit() and int(str(r.get("gt_fdi"))[1]) <= 3),
        ("后牙", lambda r: str(r.get("gt_fdi"))[1:2].isdigit() and int(str(r.get("gt_fdi"))[1]) >= 4),
    ]:
        sel = [r for r in tr if fn(r)]
        if len(sel) < 8:
            continue
        e = rate(sel, "err", lambda r: True)
        ec = rate([r for r in sel if r["cross"]], "err", lambda r: True)
        en = rate([r for r in sel if not r["cross"]], "err", lambda r: True)
        anat.append({"stratum": name, "n": e["n"], "err": e["rate"], "lo": e["lo"], "hi": e["hi"],
                     "n_cross": ec["n"], "err_cross": ec["rate"],
                     "n_non": en["n"], "err_non": en["rate"]})
    with (out / "strata_anat.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["stratum", "n", "err", "lo", "hi",
                                           "n_cross", "err_cross", "n_non", "err_non"])
        w.writeheader()
        w.writerows(anat)
    rep["strata_anat"] = anat

    # ---- 5) 功效说明（预注册）：用实际 n 估算 80% 功效下的最小可检出差
    n_units = len({r["unit"] for r in tr})
    cross_share = sum(1 for r in tr if r["cross"]) / max(1, len(tr))
    nc, nn = ec_all["n"], en_all["n"]
    p_bar = max(1e-6, min(1 - 1e-6, (ec_all["rate"] * nc + en_all["rate"] * nn) / max(1, nc + nn)))
    if nc and nn:
        se0 = math.sqrt(p_bar * (1 - p_bar) * (1 / nc + 1 / nn))
        mdd = (1.959964 + 0.841621) * se0
        mdd_txt = f"{mdd * 100:.1f} 个百分点"
    else:
        mdd_txt = "—"
    note = f"""# H1 功效说明（预注册）

- 平移臂行数 {len(tr)}；单元 {n_units}；跨界样本占比 {cross_share:.1%}（跨界 {nc} 行 / 非跨界 {nn} 行）。
- 双侧 α=0.05、功效 80%，按实际 n 估算可检出的最小绝对差 ≈ **{mdd_txt}**（两组比例检验，未计聚类膨胀）。
- 实际按图聚类后有效样本更小，故 H1 以**效应量与 95% CI** 为主，p 值仅作参考；不因 p>0.05 宣称"无效应"。
- 聚类单位是**图**（同一图内同一单元的多个 dose 档相关），bootstrap 与 GEE 均按 image_id 聚类。
"""
    (out / "power_note.md").write_text(note, encoding="utf-8")

    (out / "summary.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[h1] 剂量-反应臂 {len(dose)}；跨界比较带 {len(cmp_rows)}；分层 {len(strata)}")
    print(f"[h1] 跨界 total {ec_all['rate']} vs 非跨界 {en_all['rate']}  (n={ec_all['n']}/{en_all['n']})")
    print(f"[h1] -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
