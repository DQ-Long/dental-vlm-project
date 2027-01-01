"""自然不确定性分流基准：三种策略的成本-收益（漏检单元，卡片为阴性）。

策略（同一批 61 个漏检单元）：
  P0_accept      直接接受"卡片阴性" → 正确率 0（漏检被当成正常）
  P1_human       全部交人工复核 → 正确率 1.0，成本 = N×T_human
  P2_vlm         全部走 VLM 读片兜底 → 正确率 = VLM 命中率，成本 = N×T_vlm
  P3_routed(τ)   仅当"牙位框最弱置信度 < τ"时走 VLM，否则交人工（选择性兜底）
  P4_vlm_human   VLM 答 uncertain/解析失败 → 转人工，其余采信 VLM

成本口径：T_human=60 s（一次人工复核，按周报口径），T_vlm = 本批实测 p50；
正确 = VLM 给出的牙位 ∈ GT 牙位集合，且 lesion_type=periapical_lesion、diagnosis=positive。

用法：python tools/score_triage.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRI = ROOT / "results" / "phase3" / "triage"
T_HUMAN = 60.0


def main():
    units = {r["unit_id"]: r for r in csv.DictReader((TRI / "units.csv").open(encoding="utf-8-sig"))}
    f = TRI / "vlm_output" / "triage.jsonl"
    rows = [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]
    if not rows:
        print("no rows"); return

    def hit(r):
        if not r.get("parse_ok"):
            return False
        if r.get("fdi_tooth") in (None, "", "uncertain", "不确定"):
            return False
        if (r.get("lesion_type") or "") != "periapical_lesion":
            return False
        if (r.get("diagnosis") or "").lower() != "positive":
            return False
        return str(r["fdi_tooth"]) in str(units[r["task_id"]]["fdi_set"]).split("|")

    hit_r = {r["task_id"]: hit(r) for r in rows}
    lat = [float(r.get("total_ms") or 0) / 1000.0 for r in rows]
    lat.sort()
    t_vlm = lat[len(lat) // 2]
    n = len(rows)
    acc_vlm = sum(hit_r.values()) / n
    unc = sum(1 for r in rows if (r.get("fdi_tooth") or "") in ("uncertain", "不确定", ""))
    best = {r["task_id"]: r for r in sorted(rows, key=lambda x: -(x.get("confidence") or 0))}
    # 置信度校准：高置信里多少是对的、低置信里漏掉多少对的
    hi = [r for r in rows if float(r.get("confidence") or 0) >= 0.5]
    lo = [r for r in rows if float(r.get("confidence") or 0) < 0.5]
    hi_hit = sum(1 for r in hi if hit_r[r["task_id"]])
    lo_hit = sum(1 for r in lo if hit_r[r["task_id"]])
    print(f"[conf] >=0.5: {len(hi)} 条, 命中 {hi_hit}; <0.5: {len(lo)} 条, 命中 {lo_hit}")
    cost_per_fix = t_vlm / acc_vlm if acc_vlm else float("inf")
    print(f"[cost] 每修正 1 例漏检: VLM {cost_per_fix:.1f}s vs 人工 {T_HUMAN:.0f}s")

    print(f"[units] n={n}  GT 病灶={sum(int(u['n_gt_lesions']) for u in units.values())}")
    print(f"[vlm ] 命中 {sum(hit_r.values())}/{n} = {acc_vlm*100:.1f}%  uncertain={unc}  p50={t_vlm:.2f}s")

    # ---- P3 路由：τ 越低越少走 VLM
    rows_by_tau = []
    for tau in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.01):
        route = [r for r in rows if float(units[r["task_id"]]["max_tooth_conf"]) < tau]
        n_route = len(route)
        # 走的：VLM 命中率；没走的：交人工（全对）
        acc = (sum(hit_r[r["task_id"]] for r in route) + (n - n_route)) / n
        cost = n_route * t_vlm + (n - n_route) * T_HUMAN
        rows_by_tau.append(dict(tau=tau, n_vlm=n_route, acc=round(acc, 4),
                                human=n - n_route,
                                sec_per_100=round(cost / n * 100, 1)))
        print(f"[P3] τ={tau:.2f} VLM {n_route:2d}/{n} acc={acc*100:5.1f}% 人工{n-n_route:2d} 每百例{cost/n*100:7.1f}s")

    out = [
        dict(policy="P0_accept", acc=0.0, n_vlm=0, n_human=0,
             sec_per_100=0.0, note="卡片阴性直接采信"),
        dict(policy="P1_human", acc=1.0, n_vlm=0, n_human=n,
             sec_per_100=round(T_HUMAN * 100, 1), note="全部交人工"),
        dict(policy="P2_vlm", acc=round(acc_vlm, 4), n_vlm=n, n_human=0,
             sec_per_100=round(t_vlm * 100, 1), note=f"VLM p50 {t_vlm:.2f}s"),
        dict(policy="P5_vlm_conf_human", acc=round((hi_hit + len(lo)) / n, 4),
             n_vlm=n, n_human=len(lo),
             sec_per_100=round((t_vlm * n + T_HUMAN * len(lo)) / n * 100, 1),
             note="VLM 置信>=0.5 采信，其余转人工"),
        dict(policy="P4_vlm_then_human", acc=round((sum(1 for r in rows if hit_r[r["task_id"]]) + unc) / n, 4),
             n_vlm=n, n_human=unc, sec_per_100=round((t_vlm * n + T_HUMAN * unc) / n * 100, 1),
             note="VLM 答不确定则转人工"),
    ]
    with (TRI / "cost_benefit.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["policy", "acc", "n_vlm", "n_human", "sec_per_100", "note"])
        w.writeheader()
        w.writerows(out)
        for r in rows_by_tau:
            w.writerow(dict(policy=f"P3_routed_tau{r['tau']:.2f}", acc=r["acc"], n_vlm=r["n_vlm"],
                            n_human=r["human"], sec_per_100=r["sec_per_100"], note="选择性 VLM 兜底"))
    print("[out]", TRI / "cost_benefit.csv")


if __name__ == "__main__":
    main()
