"""collect_metrics.py —— 第四周冻结主数字（唯一数字源）。

从 results/phase3/ 与少量上游文件汇总生成 final/report/metrics.json；
报告（md/docx）与答辩 PPT 的所有主数字只允许引用该文件，不手抄。

用法：python tools/collect_metrics.py [--out final/report/metrics.json]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "results" / "phase3"


def _j(rel: str):
    with open(ROOT / rel, encoding="utf-8") as f:
        return json.load(f)


def _csv(rel: str):
    with open(ROOT / rel, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _row(rows, key, val):
    for r in rows:
        if r.get(key) == val:
            return r
    return None


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "final" / "report" / "metrics.json"))
    args = ap.parse_args()

    h1 = _j("results/phase3/stats_h1/summary.json")
    h1_dose = _csv("results/phase3/stats_h1/dose_response.csv")
    h1_cross = _csv("results/phase3/stats_h1/cross_compare.csv")
    h1_strata = _csv("results/phase3/stats_h1/strata.csv")
    h1_strata_anat = _csv("results/phase3/stats_h1/strata_anat.csv")
    h1_mcnemar = _csv("results/phase3/stats_h1/mcnemar.csv")

    h2_groups = _csv("results/phase3/stats_h2/groups.csv")
    h2_ci = _csv("results/phase3/stats_h2/ci.csv")
    h2_gci = _csv("results/phase3/stats_h2/groups_ci.csv")
    h2_ablation = _csv("results/phase3/stats_h2/ablation.csv")
    h2_bycat = _csv("results/phase3/stats_h2/by_category.csv")
    h2_mcnemar = _csv("results/phase3/stats_h2/mcnemar.csv")
    h2_disc = _csv("results/phase3/stats_h2/discrimination.csv")
    h2_imp = _csv("results/phase3/stats_h2/importance.csv")
    h2_prev = _csv("results/phase3/stats_h2/prevalence.csv")

    e8 = _csv("results/phase3/analysis/e8_curve.csv")
    w3 = _csv("results/phase3/analysis/w3_by_group.csv")
    w3s = _j("results/phase3/analysis/w3_stats.json")

    det = _j("results/phase3/detector_eval.json")
    det_low = _j("results/phase3/detector_eval_lowconf.json")
    audit = _j("results/phase3/perturbations_full/metadata/audit_3_1.json")
    build = _j("results/phase3/perturbations_full/metadata/build_report.json")
    lists = _j("data/final/lists_report.json")
    ann = _j("results/a/phase1/annotation_stats.json")
    split_meta = _j("data/source_a/splits/split_meta.json")
    serve = _j("results/phase2/single_test_serve/serve_report.json")
    blind = _j("results/phase3/blind_review/_key/design.json")
    nat = _csv("results/phase3/natural_run/natural_summary.csv")
    triage = _j("results/phase3/triage/vlm_output/triage_summary.json")
    triage_hi = _j("results/phase3/triage/vlm_output_hi/triage_summary.json")
    triage_cost = _csv("results/phase3/triage/cost_benefit.csv")
    vlm_meta = _j("results/phase2/single_test/train_105_20261208_142825/vlm_meta.json")

    def grp(name):
        r = _row(h2_groups, "group", name)
        ci = _row(h2_gci, "group", name)
        return {"reviewed_error": _f(r["reviewed_error"]), "review_rate": _f(r["review_rate"]),
                "rel_reduction": _f(r["rel_reduction"]),
                "ci": [_f(ci["lo"]), _f(ci["hi"])] if ci else None}

    metrics = {
        "meta": {
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "seed": 2026,
            "note": "唯一数字源：报告/PPT 引用本文件；改数先改源文件再重跑本脚本。",
            "project": "牙科全景片 CV+VLM 误差传播研究（单青龙 / 孔祥湘湘 / 张锦柯）",
        },
        "dataset": {
            "dentex_source_a": {
                "parsed_images": 1339,
                "annotations": 21624,
                "diagnosis_valid_boxes": ann["total_tooth_boxes"],
                "disease_images": ann["total_images"],
                "avg_boxes_per_image": ann["avg_boxes_per_image"],
                "fdi_valid_rate": ann["fdi_valid_rate"],
                "lesions_by_class": ann["lesion_class_distribution"],
                "unique_tooth_sites": 3456,
            },
            "split": {k: split_meta[k]["n"] for k in ("train", "val", "test")},
            "phase3_lists": lists,
            "h1_used": {"n_images": h1["n_images"], "n_units": h1["n_units"], "n_rows": h1["n_rows"],
                        "mislabel_noop_excluded": h1["mislabel_noop_excluded"]},
            "h2_used": {"test_rows": 740, "test_units": 191, "test_images": 103,
                        "train_rows": 1171, "train_units": 303, "train_images": 160},
        },
        "h1": {
            "cross_overall": h1["cross_overall"],
            "fisher": h1["fisher"],
            "mh": {k: h1["mh"][k] for k in ("or_mh", "ci_lo", "ci_hi", "p", "strata")},
            "gee_error": h1.get("gee", {}).get("error") if isinstance(h1.get("gee"), dict) else h1.get("gee"),
            "dose_response": h1_dose,
            "cross_compare": h1_cross,
            "mcnemar": h1_mcnemar,
            "strata": h1_strata,
            "strata_anat": h1_strata_anat,
            "e8_curve": e8,
            "w3_by_group": w3,
            "w3_stats": w3s,
        },
        "h2": {
            "groups": {r["group"]: grp(r["group"]) for r in h2_groups},
            "ci_g5_g4": h2_ci[0] if h2_ci else None,
            "ablation": h2_ablation,
            "by_category": h2_bycat,
            "mcnemar": h2_mcnemar,
            "discrimination": h2_disc,
            "importance": h2_imp,
            "prevalence_first": h2_prev[:3],
        },
        "natural_and_triage": {
            "natural": nat,
            "triage": {k: triage[k] for k in ("n", "parse_ok", "acc_fdi", "acc_dx", "latency_ms")},
            "triage_hi": {k: triage_hi[k] for k in ("n", "acc_fdi")},
            "triage_cost": triage_cost,
            "vlm_constant_prior": "61/61 答 36；命中 11/61=18.03%；confidence 恒 0.8",
        },
        "deploy": {
            "detector_conf_0.5": {"lesion_recall": det["lesion"]["recall@0.5"],
                                  "tooth_recall": det["tooth"]["recall@0.5"],
                                  "fdi_match": det["fdi_match_rate"],
                                  "conf_mean": det["conf"]["lesion"]["mean"],
                                  "conf_sd": det["conf"]["lesion"]["sd"]},
            "detector_conf_0.25": {"lesion_recall": det_low["lesion"]["recall@0.5"],
                                   "tooth_recall": det_low["tooth"]["recall@0.5"],
                                   "fdi_match": det_low["fdi_match_rate"],
                                   "conf_mean": det_low["conf"]["lesion"]["mean"],
                                   "conf_sd": det_low["conf"]["lesion"]["sd"]},
            "upper_bound_estimate": 0.723 * 0.483,
        },
        "performance": {
            "serve_n": serve["n"],
            "cold_ms": serve["cold_ms"],
            "warm_p50_ms": serve["warm_p50_ms"],
            "warm_max_ms": serve["warm_max_ms"],
            "amortized_ms": serve["amortized_ms"],
            "vlm_single_ms": vlm_meta["total_ms"],
            "vlm_single_vram_gb": vlm_meta["vram_peak_gb"],
        },
        "audit": {
            "perturb_rows": audit["rows"],
            "pass": audit["pass"],
            "unique_perturb_id": audit["unique_perturb_id"],
            "by_arm": audit["by_arm"],
            "build": build,
        },
        "blind_review": blind,
        "sources": {
            "h1": "results/phase3/stats_h1/summary.json + *.csv",
            "h2": "results/phase3/stats_h2/*.csv + report.md",
            "analysis": "results/phase3/analysis/*",
            "deploy": "results/phase3/detector_eval*.json, docs/PHASE3_3.4_系统评估.md",
            "performance": "results/phase2/single_test_serve/serve_report.json",
            "audit": "results/phase3/perturbations_full/metadata/audit_3_1.json",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[collect_metrics] -> {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
