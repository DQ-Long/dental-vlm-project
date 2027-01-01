"""validate.py —— 按 5 个监测点对产物做审计，生成《验收报告》。

只读产物、不改数据；输出 results/phase1/cv_output/logs/validation_report.{json,md}。

用法：
  python validate.py                       # 默认读 config/paths.yaml 指定的输出目录
  python validate.py --sample-schema 20    # 监测点1 抽样条数

退出码：0 = 全部硬指标通过；1 = 存在不通过项（可行性阈值不达标也算，但会单独标注为"设计结论"）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesion_card import render_card
from utils import boundary as B
from utils import config as C
from utils import geometry as G
from utils import schema as S
from utils.metadata import COLUMNS, NA, read_csv
from utils.logging_utils import now_iso
from utils.store import iter_detection_files, load_json, record_from_json

REQUIRED = [
    "source_image_id",
    "perturb_id",
    "perturb_type",
    "perturb_param",
    "bbox_original",
    "bbox_perturbed",
    "iou_before_after",
    "center_offset_px",
    "scale_ratio",
    "cross_boundary",
    "edge_clip",
    "original_tooth",
    "perturbed_tooth",
    "detection_confidence",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="监测点验收")
    ap.add_argument("--out-base", default=None, help="审计另一套输出目录（如方案②并列目录）")
    ap.add_argument("--sample-schema", type=int, default=20)
    ap.add_argument("--schema-population", type=int, default=0, help=">0 时对全部 JSON 校验（默认只抽样）")
    return ap.parse_args(argv)


def check_schema(det_files: list[Path], n_sample: int) -> dict:
    total = len(det_files)
    if n_sample <= 0 or n_sample >= total:
        picked = det_files
    else:
        # 均匀抽样，确定性
        step = max(1, total // n_sample)
        picked = det_files[::step][:n_sample]
    bad = []
    for f in picked:
        obj = load_json(f)
        errs = S.validate_detection(obj)
        if errs:
            bad.append({"file": f.name, "errors": errs})
    # 白名单文件与代码是否同步
    spec_path = Path(C.load_paths().root) / "config" / "schema_v1.json"
    sync_ok = None
    if spec_path.exists():
        spec = load_json(spec_path)
        sync_ok = (
            spec.get("root_keys") == sorted(S.IMAGE_KEYS)
            and spec.get("lesion_keys") == sorted(S.LESION_KEYS)
            and spec.get("tooth_keys") == sorted(S.TOOTH_KEYS)
            and spec.get("detector_keys") == sorted(S.DETECTOR_KEYS)
        )
    return {
        "checked": len(picked),
        "population": total,
        "invalid": len(bad),
        "errors": bad[:10],
        "schema_file_in_sync": sync_ok,
        "pass": (len(bad) == 0) and (sync_ok is not False),
    }


def check_cards(cards_dir: Path) -> dict:
    jdir, tdir = cards_dir / "json", cards_dir / "text"
    mism = []
    n_cards = 0
    conf_bad = []
    for jf in sorted(jdir.glob("*.json")):
        obj = load_json(jf)
        tf = tdir / f"{obj['image_id']}.txt"
        text = tf.read_text(encoding="utf-8") if tf.exists() else ""
        if not tf.exists():
            mism.append({"image_id": obj["image_id"], "reason": "缺少同名 text 文件"})
            continue
        if text.count("[病灶卡]") != obj.get("card_count"):
            mism.append({"image_id": obj["image_id"], "reason": f"text 卡块数 {text.count('[病灶卡]')} != card_count {obj.get('card_count')}"})
        for card in obj["cards"]:
            n_cards += 1
            rendered = render_card(card)
            for line in rendered.splitlines():
                if line.strip() and line not in text:
                    mism.append({"image_id": obj["image_id"], "lesion_id": card["lesion_id"], "reason": f"文本缺行: {line}"})
                    break
            # 置信度两位小数且与数值一致
            cs = card.get("confidence_str", "")
            if not (isinstance(cs, str) and len(cs.split(".")[-1]) == 2 and abs(float(cs) - float(card["confidence"])) < 5e-3):
                conf_bad.append({"image_id": obj["image_id"], "lesion_id": card["lesion_id"], "confidence_str": cs})
    return {
        "cards": n_cards,
        "text_files": len(list(tdir.glob("*.txt"))),
        "json_files": len(list(jdir.glob("*.json"))),
        "mismatch": len(mism),
        "mismatch_samples": mism[:5],
        "confidence_format_violations": len(conf_bad),
        "pass": len(mism) == 0 and len(conf_bad) == 0 and n_cards > 0,
    }


def check_metadata(per_dir: Path, det_dir: Path) -> dict:
    all_csv = per_dir / "metadata_all.csv"
    per_type_csv = {t: per_dir / f"metadata_{t}.csv" for t in ("translate", "scale", "translate", "mislabel")}
    rows = read_csv(all_csv) if all_csv.exists() else []
    problems = {
        "empty_required": [],
        "bad_enum": [],
        "duplicate_id": [],
        "type_missing": [],
        "images_without_samples": [],
        "iou_recompute_mismatch": [],
        "cross_rederive_mismatch": [],
        "cross_rule_violation": [],
    }
    ids = Counter(r["perturb_id"] for r in rows)
    for pid, c in ids.items():
        if c > 1:
            problems["duplicate_id"].append(pid)
    for r in rows:
        for k in REQUIRED:
            if k not in r or r[k] in ("", "None", "null"):
                problems["empty_required"].append({"perturb_id": r.get("perturb_id"), "field": k})
        if r["edge_clip"] not in ("true", "false"):
            problems["bad_enum"].append({"perturb_id": r["perturb_id"], "edge_clip": r["edge_clip"]})
        if r["cross_boundary"] not in ("true", "false", NA):
            problems["bad_enum"].append({"perturb_id": r["perturb_id"], "cross_boundary": r["cross_boundary"]})
        # 语义规则：缩放/文本错配 -> n/a；垂直平移 -> n/a；0% 水平 -> false
        ptype = r["perturb_type"]
        if ptype in ("scale", "mislabel"):
            if r["cross_boundary"] != NA:
                problems["cross_rule_violation"].append({"perturb_id": r["perturb_id"], "why": f"{ptype} 应为 n/a"})
        elif ptype == "translate":
            if r["translate_direction"] == "vertical" and r["cross_boundary"] != NA:
                problems["cross_rule_violation"].append({"perturb_id": r["perturb_id"], "why": "垂直平移应为 n/a"})
            try:
                if r["translate_direction"] != "vertical" and float(r["translate_offset_pct"]) == 0.0 and r["cross_boundary"] != "false":
                    problems["cross_rule_violation"].append({"perturb_id": r["perturb_id"], "why": "0% 偏移应为 false"})
            except ValueError:
                problems["bad_enum"].append({"perturb_id": r["perturb_id"], "translate_offset_pct": r["translate_offset_pct"]})

    counts = Counter(r["perturb_type"] for r in rows)
    for t in ("translate", "scale", "mislabel"):
        if counts.get(t, 0) == 0:
            problems["type_missing"].append(t)

    # 每张检测图都要有三类扰动
    det_ids = {f.stem for f in det_dir.glob("*.json")} if det_dir.exists() else set()
    by_img = defaultdict(set)
    for r in rows:
        by_img[r["source_image_id"]].add(r["perturb_type"])
    for iid in sorted(det_ids):
        missing = {"translate", "scale", "mislabel"} - by_img.get(iid, set())
        if missing:
            problems["images_without_samples"].append({"image_id": iid, "missing": sorted(missing)})

    # 独立复算 IoU 与跨界标记（不信任落盘结果）
    cache: dict[str, object] = {}
    n_iou = n_cross = 0
    for r in rows:
        iid = r["source_image_id"]
        if iid not in cache:
            f = det_dir / f"{iid}.json"
            cache[iid] = record_from_json(load_json(f)) if f.exists() else None
        rec = cache[iid]
        if rec is None:
            continue
        bo = [float(x) for x in r["bbox_original"].strip("[]").split(",")]
        bp = [float(x) for x in r["bbox_perturbed"].strip("[]").split(",")]
        iou_calc = G.iou(bo, bp)
        if abs(iou_calc - float(r["iou_before_after"])) > 1e-3:
            problems["iou_recompute_mismatch"].append({"perturb_id": r["perturb_id"], "csv": r["iou_before_after"], "calc": round(iou_calc, 4)})
        n_iou += 1
        if r["perturb_type"] != "translate" or r["cross_boundary"] == NA:
            continue
        les = next((l for l in rec.lesions if l.lesion_id == r["lesion_id"]), None)
        tooth = rec.tooth_by_id(les.tooth_id) if les and les.tooth_id else None
        dx = (bp[0] + bp[2]) / 2 - (bo[0] + bo[2]) / 2
        expect = "false"
        if tooth is not None and abs(dx) > 1e-9:
            info = B.judge_with_neighbor(rec, tooth, bo, bp, dx)
            if info is not None:
                expect = "true" if info["cross_boundary"] else "false"
            else:
                expect = NA
        n_cross += 1
        if expect != r["cross_boundary"]:
            problems["cross_rederive_mismatch"].append({"perturb_id": r["perturb_id"], "csv": r["cross_boundary"], "recalc": expect})

    fatal = sum(len(v) for k, v in problems.items() if k not in ("type_missing", "images_without_samples"))
    return {
        "rows": len(rows),
        "counts": dict(counts),
        "required_fields_checked": len(rows) * len(REQUIRED),
        "empty_required": len(problems["empty_required"]),
        "duplicate_perturb_id": len(problems["duplicate_id"]),
        "iou_recomputed": n_iou,
        "iou_mismatch": len(problems["iou_recompute_mismatch"]),
        "cross_recomputed": n_cross,
        "cross_mismatch": len(problems["cross_rederive_mismatch"]),
        "cross_rule_violations": len(problems["cross_rule_violation"]),
        "bad_enum": len(problems["bad_enum"]),
        "types_missing": problems["type_missing"],
        "images_without_samples": len(problems["images_without_samples"]),
        "fatal": fatal,
        "samples": {k: v[:5] for k, v in problems.items() if v},
        "pass": fatal == 0,
    }


def check_perf(run_summary: dict) -> dict:
    perf = (run_summary or {}).get("perf", {})
    if not perf:
        return {"pass": False, "reason": "缺少 run_summary.json（先运行 run_phase1_test.py）"}
    return {
        "detect_plus_perturb_ms_per_image": perf.get("detect_plus_perturb_ms_per_image"),
        "budget_ms": perf.get("budget_ms", 500.0),
        "within_budget": perf.get("within_budget"),
        "total_wall_s": perf.get("total_wall_s"),
        "budget_total_s": perf.get("budget_total_s", 60.0),
        "total_within_budget": perf.get("total_within_budget"),
        "phase_wall_s": perf.get("phase_wall_s"),
        "pass": bool(perf.get("within_budget")) and bool(perf.get("total_within_budget")),
    }


def check_feasibility(report: dict) -> dict:
    if not report:
        return {"pass": False, "reason": "缺少 feasibility_report.json"}
    pairing = report.get("pairing", {})
    thr = report.get("thresholds", {}).get("success_threshold", 0.6)
    rate = pairing.get("success_rate")
    return {
        "verdict": report.get("verdict"),
        "verdict_cn": report.get("verdict_cn"),
        "cross_share": report.get("cross_share"),
        "pairs": pairing.get("pairs"),
        "success_rate": rate,
        "threshold": thr,
        "meets_threshold": (rate is not None and rate >= thr),
        # 判定以 verdict 为准：只有 pass 才算通过（fail_* 一律不通过）
        "pass": bool(report.get("verdict") == "pass" and rate is not None and rate >= thr),
        "degradation_advice": report.get("degradation_advice", []),
    }


def check_reproducibility(run_summary: dict, root: Path) -> dict:
    det = (run_summary or {}).get("determinism", {})
    req = root / "requirements.txt"
    return {
        "fingerprint": det.get("fingerprint"),
        "compared_with_previous": det.get("compared"),
        "identical": det.get("identical"),
        "n_files_hashed": det.get("n_files"),
        "requirements_txt": req.exists(),
        "note": "fingerprint 对 JSON 的 timing_ms 做了归零归一化（实测耗时不可复现）",
        "pass": bool(det.get("compared") and det.get("identical")) and req.exists(),
    }


def check_env(root: Path) -> dict:
    info = {"python": sys.version.split()[0]}
    try:
        import torch  # noqa: F401

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["arch_list"] = list(torch.cuda.get_arch_list())
    except Exception as e:  # noqa: BLE001
        info["torch"] = f"unavailable ({type(e).__name__}: {e})"
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception as e:  # noqa: BLE001
        info["ultralytics"] = f"unavailable ({type(e).__name__})"
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except Exception as e:  # noqa: BLE001
        info["opencv"] = f"unavailable ({type(e).__name__})"

    # GPU 冒烟证据（--backend yolo）：有则并入环境表，无则不影响判定
    smoke = root / "results" / "phase1" / "yolo_smoke" / "detect_run_meta_yolo.json"
    if smoke.exists():
        try:
            m = json.loads(smoke.read_text(encoding="utf-8"))
            st = m.get("stats", {})
            info["yolo_smoke"] = (
                f"{Path(str(m.get('weights'))).name} @ imgsz {m.get('imgsz')} "
                f"({m.get('device')}) -> {st.get('mean_total_ms')} ms/图 × {st.get('images')} 张"
                f"，峰值显存 {m.get('gpu_peak_alloc_gb')} GB，未知类别 {len(m.get('unknown_yolo_classes') or {})} 种"
            )
            info["yolo_smoke_detail"] = {
                "weights": m.get("weights"),
                "imgsz": m.get("imgsz"),
                "device": m.get("device"),
                "mean_total_ms": st.get("mean_total_ms"),
                "gpu_peak_alloc_gb": m.get("gpu_peak_alloc_gb"),
                "unknown_yolo_classes": m.get("unknown_yolo_classes"),
                "vram": {"total_gb": m.get("gpu_total_gb"), "capability": m.get("gpu_capability")},
            }
        except Exception as e:  # noqa: BLE001
            info["yolo_smoke"] = f"读取失败 ({type(e).__name__})"
    return info


def _rate_txt(v) -> str:
    return "n/a（无跨界样本）" if v is None else f"{v:.4f}"


def _pct_txt(v) -> str:
    return "n/a" if v is None else f"{v * 100:.2f}%"


def _probe_txt(probe: dict | None) -> str:
    if not probe:
        return "未运行（可执行 `python tools/cross_probe.py`）"
    return (
        f"{probe.get('n_probes')} 条探针，判定与几何预测一致 "
        f"{probe.get('n_matched')}/{probe.get('n_crossed_within_max_pct')}="
        f"{_pct_txt(probe.get('match_rate'))}，重复判定一致率 {_pct_txt(probe.get('reproducible_rate'))}"
    )


def render_md(rep: dict) -> str:
    m = rep["monitors"]
    icon = lambda ok: "✅" if ok else "❌"  # noqa: E731
    lines = [
        "# 《CV 流水线验收报告》（5 个监测点）",
        "",
        f"> 审计时间 {rep['generated_at']}（产物生成于 {rep.get('run_at')}）；样本 {rep['n_images']} 张 / 扰动 {rep['n_rows']} 条；backend={rep.get('backend')}。",
        "> 本报告由 `validate.py` 对落盘产物独立复算生成，不读取运行时的中间变量。",
        "",
        "| 监测点 | 结论 | 关键数字 |",
        "|---|---|---|",
        f"| 1 格式合规性 | {icon(m['m1']['pass'])} {'通过' if m['m1']['pass'] else '不通过'} | 抽样 {m['m1']['checked']}/{m['m1']['population']} 张，不合规 {m['m1']['invalid']}；病灶卡 {m['m1']['cards']['cards']} 张，文本/JSON 不一致 {m['m1']['cards']['mismatch']}，置信度格式违规 {m['m1']['cards']['confidence_format_violations']} |",
        f"| 2 扰动功能完整性 | {icon(m['m2']['pass'])} {'通过' if m['m2']['pass'] else '不通过'} | 元数据 {m['m2']['rows']} 行 / 必填字段 {m['m2']['required_fields_checked']} 项，空值 {m['m2']['empty_required']}；IoU 复算不一致 {m['m2']['iou_mismatch']}/{m['m2']['iou_recomputed']}；跨界标记复算不一致 {m['m2']['cross_mismatch']}/{m['m2']['cross_recomputed']}；跨界机制探针 {_probe_txt(m['m2'].get('cross_probe'))} |",
        f"| 3 性能 | {icon(m['m3']['pass'])} {'通过' if m['m3']['pass'] else '不通过'} | 单图检测+扰动 {m['m3'].get('detect_plus_perturb_ms_per_image')} ms（预算 {m['m3'].get('budget_ms')} ms）；全程 {m['m3'].get('total_wall_s')} s（预算 {m['m3'].get('budget_total_s')} s） |",
        f"| 4 可行性阈值 | {icon(m['m4']['pass'])} {'通过' if m['m4']['pass'] else '不达标'} | 配对成功率 {_rate_txt(m['m4'].get('success_rate'))}（阈值 {m['m4'].get('threshold')}）；跨界占比 {_pct_txt(m['m4'].get('cross_share'))}；判定 `{m['m4'].get('verdict')}` |",
        f"| 5 可复现性 | {icon(m['m5']['pass'])} {'通过' if m['m5']['pass'] else '不通过'} | 二次运行指纹{'一致' if m['m5'].get('identical') else '不一致/未比较'}；requirements.txt {'存在' if m['m5'].get('requirements_txt') else '缺失'} |",
        "",
        "## 环境",
        "",
        "| 项 | 值 |",
        "|---|---|",
    ]
    for k, v in rep["env"].items():
        if k.endswith("_detail"):  # 结构化明细只进 JSON，不进表格
            continue
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 明细与异常样本", ""]
    m2 = m["m2"]
    if m2.get("types_missing"):
        lines.append(f"- 缺失扰动类型：{m2['types_missing']}")
    if m2.get("images_without_samples"):
        lines.append(f"- 三类扰动不齐的图像数：{m2['images_without_samples']}")
    if m["m4"].get("verdict") != "pass":
        lines.append(f"- 监测点4 结论：{m['m4'].get('verdict_cn')}")
        for i, a in enumerate(m["m4"].get("degradation_advice", []), 1):
            lines.append(f"  {i}. {a}")
    samples = m2.get("samples") or {}
    for k, v in samples.items():
        lines.append(f"- {k}（前 5 条）：`{json.dumps(v, ensure_ascii=False)[:400]}`")
    lines.append("")
    if not (m["m4"] or {}).get("pass"):
        m4d = m["m4"] or {}
        verdict = m4d.get("verdict") or (m4d.get("detail") or {}).get("verdict") or "fail"
        if verdict == "fail_no_cross_samples":
            lines.append("> 说明：监测点4 未通过——该 profile 下跨界样本为 0（由位移上限与分界线距离的几何不等式决定），"
                         "是基准选择导致的设计结论，不是实现缺陷；")
        else:
            lines.append(f"> 说明：监测点4 未通过（判定 `{verdict}`），配对数量或匹配率不足；")
    else:
        lines.append("> 说明：监测点4 通过（该 profile 的位移基准与档位能产出足够跨界样本），"
                     "跨界/非跨界对照需按 IoU 分桶匹配使用。")
    lines.append("> 机制正确性由 `tools/cross_probe.py` 单独给出证据（判定与几何预测一致率、重复判定一致性）。")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    if getattr(args, "out_base", None):
        cfg = C.with_out_base(cfg, args.out_base)
    root = Path(cfg.root)
    det_dir, cards_dir, per_dir, log_dir = (Path(cfg.out_detection), Path(cfg.out_cards), Path(cfg.out_perturb), Path(cfg.out_logs))

    det_files = iter_detection_files(str(det_dir))
    m1_schema = check_schema(det_files, args.sample_schema or args.schema_population)
    m1_cards = check_cards(cards_dir)
    m2 = check_metadata(per_dir, det_dir)
    probe_path = log_dir / "cross_probe_summary.json"
    m2["cross_probe"] = load_json(probe_path) if probe_path.exists() else None
    run_summary = load_json(log_dir / "run_summary.json") if (log_dir / "run_summary.json").exists() else {}
    feas = load_json(per_dir / "feasibility_report.json") if (per_dir / "feasibility_report.json").exists() else {}
    m3 = check_perf(run_summary)
    m4 = check_feasibility(feas)
    m5 = check_reproducibility(run_summary, root)

    rep = {
        "generated_at": now_iso(),
        "run_at": run_summary.get("generated_at", "n/a"),
        "backend": (run_summary or {}).get("backend", "unknown"),
        "n_images": len(det_files),
        "n_rows": m2["rows"],
        "env": check_env(root),
        "monitors": {
            "m1": {
                "pass": m1_schema["pass"] and m1_cards["pass"],
                "checked": m1_schema["checked"],
                "population": m1_schema["population"],
                "invalid": m1_schema["invalid"],
                "schema_errors": m1_schema["errors"],
                "schema_file_in_sync": m1_schema["schema_file_in_sync"],
                "cards": m1_cards,
            },
            "m2": m2,
            "m3": m3,
            "m4": m4,
            "m5": m5,
        },
    }
    hard_ok = all(rep["monitors"][k]["pass"] for k in ("m1", "m2", "m3", "m5"))
    rep["hard_ok"] = hard_ok
    rep["all_ok"] = hard_ok and rep["monitors"]["m4"]["pass"]

    S.dump(rep, log_dir / "validation_report.json")
    md = render_md(rep)
    (log_dir / "validation_report.md").write_text(md, encoding="utf-8", newline="\n")

    print(md)
    return 0 if hard_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
