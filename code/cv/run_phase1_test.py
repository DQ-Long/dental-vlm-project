"""run_phase1_test.py —— 一键跑通小样本全流程（检测 -> 配对 -> 病灶卡 -> 三类扰动 -> 元数据 -> 可行性表）。

流程：
  1) 选择样本：先在全量数据上跑一次检测（临时目录），从中挑选 N 张"至少含 1 个可配对病灶"的片子
     固定种子随机抽取（可复现），再对选中的 N 张正式跑一遍检测；
  2) 生成病灶卡（文本 + JSON）；
  3) 依次生成平移 / 缩放 / 文本错配三类扰动；
  4) 合并元数据总表 metadata_all.csv；
  5) 输出异常样本清单；
  6) 计算可行性指标并渲染《扰动可行性判断表》；
  7) 记录耗时与"同输入二次运行"指纹（用于监测点5）。

用法：
  python run_phase1_test.py --data data/demo --format coco --backend gt
  python run_phase1_test.py --data F:/dental-vlm-project/data/dentex --backend yolo --weights weights/best.pt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import detect as detect_mod
import lesion_card as cards_mod
import perturb_mislabel as mislabel_mod
import perturb_scale as scale_mod
import perturb_translate as translate_mod
from utils import config as C
from utils import feasibility as FEAS
from utils import metadata as M
from utils import schema as S
from utils.logging_utils import now_iso
from utils.schema import dump
from utils.store import load_json, record_from_json
REQUIRED_META = [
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


def _sha256(path: Path) -> str:
    """内容哈希；JSON 里的 timing_ms 是实测耗时（本质不可复现），校验时归零。"""
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and isinstance(obj.get("timing_ms"), dict):
            obj["timing_ms"] = {k: 0.0 for k in obj["timing_ms"]}
        blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(paths: list[Path]) -> str:
    """对一组输出文件做稳定指纹：按相对路径排序后拼接 路径+内容哈希。"""
    items = []
    for p in sorted(paths, key=lambda x: str(x).lower()):
        if p.is_file():
            items.append(f"{p.name}:{_sha256(p)}")
    return hashlib.sha256("|".join(items).encode("utf-8")).hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="phase1 全流程小样本测试")
    ap.add_argument("--data", default=None)
    ap.add_argument("--format", default="coco", choices=["coco", "yolo"])
    ap.add_argument("--backend", default="gt", choices=["gt", "yolo"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--n", type=int, default=30, help="小样本张数")
    ap.add_argument("--seed", type=int, default=None, help="默认取 config 的 seed")
    ap.add_argument("--perturb-config", default=None)
    ap.add_argument("--out-base", default=None, help="输出根目录覆盖（方案②写并列目录，避免覆盖冻结包）")
    ap.add_argument("--image-ids", default=None, help="跳过随机抽取，直接用这些 image_id")
    ap.add_argument("--ids-file", default=None,
                    help="从文件读 image_id（逗号或换行分隔），便于复现固定样本集")
    ap.add_argument("--no-vram-check", action="store_true")
    ap.add_argument("--skip-determinism", action="store_true")
    return ap.parse_args(argv)


def purge_outputs(cfg) -> None:
    """清空上一次的输出（保证 30 张结果包与重跑结果干净、可复现）。"""
    det, cards, per, logs = (Path(cfg.out_detection), Path(cfg.out_cards), Path(cfg.out_perturb), Path(cfg.out_logs))
    for d, pats in (
        (det, ["*.json", "*.csv"]),
        (cards, ["json/*.json", "text/*.txt", "*.csv", "*.jsonl"]),
        (per, ["*/", "*.csv", "*.json", "*.jsonl", "*.md"]),
    ):
        if not d.exists():
            continue
        for pat in pats:
            for p in d.glob(pat):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
    (logs / "detect_errors.jsonl").unlink(missing_ok=True)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    if args.out_base:
        cfg = C.with_out_base(cfg, args.out_base)
    pcfg = C.load_perturb(args.perturb_config)
    seed = args.seed if args.seed is not None else cfg.seed
    C.set_seed(seed)
    C.ensure_dirs(cfg)
    S.write_schema_file(Path(cfg.root) / "config" / "schema_v1.json")  # 白名单随代码同步落盘
    out_det, out_cards, out_per, out_logs = (
        Path(cfg.out_detection),
        Path(cfg.out_cards),
        Path(cfg.out_perturb),
        Path(cfg.out_logs),
    )
    run_t0 = time.perf_counter()
    timings: dict[str, float] = {}
    PCFG = (["--perturb-config", args.perturb_config] if args.perturb_config else [])

    if args.ids_file and not args.image_ids:
        raw = Path(args.ids_file).read_text(encoding="utf-8")
        args.image_ids = ",".join(x.strip() for x in raw.replace("\n", ",").split(",") if x.strip())
    os_args = args.image_ids
    if not os_args:
        # ---- 1) 选样：临时目录全量跑一次，挑出含可配对病灶的片子 ----
        tmp = Path(cfg.out_base) / "_select_tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        base = ["--data", args.data] if args.data else []
        rc = detect_mod.main(base + PCFG + ["--format", args.format, "--backend", args.backend, "--out", str(tmp),
                                            "--no-vram-check"] + (["--weights", args.weights] if args.weights else []))
        if rc != 0:
            print(f"[run] 预扫描检测失败 rc={rc}")
            return rc
        eligible = []
        for f in sorted(tmp.glob("*.json")):
            obj = load_json(f)
            rec = record_from_json(obj)
            if any(l.tooth_id for l in rec.lesions):
                eligible.append(rec.image_id)
        if not eligible:
            print("[run] 没有任何图像含可配对病灶（assigned），无法继续")
            return 2
        if len(eligible) <= args.n:
            chosen = eligible
        else:
            chosen = sorted(random.Random(seed).sample(eligible, args.n))
        shutil.rmtree(tmp)
        os_args = ",".join(chosen)
        print(f"[run] 可配对样本 {len(eligible)} 张 -> 随机抽取 {len(chosen)} 张（seed={seed}，按 image_id 排序）")

    purge_outputs(cfg)
    ids_list = os_args.split(",")
    t0 = time.perf_counter()
    IO = ["--detection-dir", str(out_det), "--out", str(out_per)]
    rc = detect_mod.main(
        (["--data", args.data] if args.data else [])
        + PCFG + ["--format", args.format, "--backend", args.backend, "--image-ids", os_args,
                  "--no-vram-check", "--out", str(out_det)]
        + (["--weights", args.weights] if args.weights else [])
    )
    if rc not in (0,):
        print(f"[run] 检测阶段 rc={rc}")
    timings["detect_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    cards_mod.main(["--image-ids", os_args, "--detection-dir", str(out_det), "--out", str(out_cards)])
    timings["cards_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    translate_mod.main(["--image-ids", os_args] + PCFG + IO)
    scale_mod.main(["--image-ids", os_args] + PCFG + IO)
    mislabel_mod.main(["--image-ids", os_args] + IO)
    timings["perturb_s"] = round(time.perf_counter() - t0, 3)

    # ---- 4) 合并元数据总表 ----
    rows: list[dict] = []
    per_csv = {}
    for t in ("translate", "scale", "mislabel"):
        p = out_per / f"metadata_{t}.csv"
        per_csv[t] = p
        if p.exists():
            with open(p, encoding="utf-8-sig", newline="") as f:
                rows.extend(list(csv.DictReader(f)))
    rows.sort(key=lambda r: (r["source_image_id"], r["perturb_type"], int(r["perturb_param"]), r["lesion_id"]))
    all_csv = M.write_csv(rows, out_per / "metadata_all.csv")
    # 回读校验：总表条数与各分表一致
    with open(all_csv, encoding="utf-8-sig", newline="") as f:
        n_all = sum(1 for _ in csv.DictReader(f))
    assert n_all == len(rows), f"metadata_all.csv 条数 {n_all} != {len(rows)}"

    # ---- 5) 异常样本清单 ----
    exc: list[dict] = []

    def _pull(path: Path, source: str):
        if not path.exists():
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                exc.append(
                    {
                        "source": source,
                        "level": d.get("level", "error"),
                        "image_id": d.get("image_id", ""),
                        "lesion_id": d.get("lesion_id", ""),
                        "reason": str(d.get("reason", ""))[:200],
                    }
                )

    _pull(out_logs / "detect_errors.jsonl", "detect")
    _pull(out_cards / "cards_skipped.jsonl", "lesion_card")
    _pull(out_per / "mislabel_skipped.jsonl", "perturb_mislabel")
    with open(out_logs / "exception_samples.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "level", "image_id", "lesion_id", "reason"], lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(exc, key=lambda r: (r["source"], r["image_id"], r["lesion_id"])))

    # ---- 6) 可行性 ----
    records = []
    for f in sorted(out_det.glob("*.json")):
        obj = load_json(f)
        if obj.get("image_id") in set(ids_list):
            records.append(record_from_json(obj))
    tcfg_x = pcfg.get("translate", {})
    _basis_x = tcfg_x.get("basis", "lesion_width")
    _levels_x = (tcfg_x.get("levels_pct_by_basis") or {}).get(_basis_x) or tcfg_x.get("levels_pct", [0, 5, 10, 15, 20])
    _dirs_x = tcfg_x.get("directions", ["horizontal", "vertical", "diagonal_45"])
    _bidir_x = bool(tcfg_x.get("bidirectional", False))
    # 双向时：正向 dirs×levels + 镜像 (非垂直方向)×(levels-1)（0% 档不生成镜像）
    _per_lesion = len(_levels_x) * len(_dirs_x) + (
        (len(_dirs_x) - (1 if "vertical" in _dirs_x else 0)) * (len(_levels_x) - 1) if _bidir_x else 0
    )
    expected = {
        "translate": sum(1 for r in records for l in r.lesions if l.tooth_id) * _per_lesion,
        "scale": sum(1 for r in records for l in r.lesions if l.tooth_id)
        * len(pcfg.get("scale", {}).get("ratios", [0.8, 0.9, 1.0, 1.1, 1.2])),
        "mislabel": sum(1 for r in records for l in r.lesions if l.tooth_id) * 2,
    }
    rep = FEAS.analyze(records, rows, pcfg, expected)
    dump(rep, out_per / "feasibility_report.json")

    # 单图耗时
    det_timing = []
    with open(out_det / "detection_summary.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            det_timing.append(float(r["total_ms"]))
    n = max(1, len(records))
    detect_ms_mean = round(sum(det_timing) / max(1, len(det_timing)), 3)
    perturb_ms_per_img = round(timings["perturb_s"] * 1000.0 / n, 3)
    combined_ms = round(detect_ms_mean + perturb_ms_per_img, 3)

    perf = {
        "n_images": len(records),
        "detect_total_ms_mean": detect_ms_mean,
        "cards_ms_per_image": round(timings["cards_s"] * 1000.0 / n, 3),
        "perturb_ms_per_image": perturb_ms_per_img,
        "detect_plus_perturb_ms_per_image": combined_ms,
        "budget_ms": 500.0,
        "within_budget": combined_ms <= 500.0,
        "phase_wall_s": {k: v for k, v in timings.items()},
        "total_wall_s": round(time.perf_counter() - run_t0, 3),
        "budget_total_s": 60.0,
        "total_within_budget": round(time.perf_counter() - run_t0, 3) <= 60.0,
    }

    # ---- 7) 指纹 ----
    det_meta = load_json(out_logs / "detect_run_meta.json") if (out_logs / "detect_run_meta.json").exists() else {}
    doc_meta = {
        "backend": det_meta.get("backend", args.backend),
        "weights": det_meta.get("weights"),
        "imgsz": det_meta.get("imgsz"),
        "truth_source": "oracle(annotation)" if args.backend == "gt" else "model_inference",
        "dataset": "synthetic_panoramic_demo" if "demo" in str(args.data or cfg.data_root) else str(args.data or cfg.data_root),
        "seed": seed,
        "n_images": len(records),
    }
    md = FEAS.render_markdown(rep, doc_meta)
    doc_path = out_per / "perturb_feasibility.md"
    doc_path.write_text(md, encoding="utf-8", newline="\n")

    fp_files = (
        [out_det / f"{i}.json" for i in ids_list]
        + [out_cards / "json" / f"{i}.json" for i in ids_list]
        + [per_csv["translate"], per_csv["scale"], per_csv["mislabel"], Path(all_csv), doc_path]
    )
    fp = fingerprint([p for p in fp_files if p.exists()])
    fp_path = out_logs / "run_fingerprint.json"
    prev = load_json(fp_path) if fp_path.exists() and not args.skip_determinism else None
    determinism = {
        "fingerprint": fp,
        "previous": (prev or {}).get("fingerprint"),
        "identical": (prev is not None and prev.get("fingerprint") == fp),
        "compared": prev is not None,
        "n_files": len([p for p in fp_files if p.exists()]),
    }

    summary = {
        "generated_at": now_iso(),
        "seed": seed,
        "image_ids": ids_list,
        "n_images": len(records),
        "backend": args.backend,
        "format": args.format,
        "data": str(args.data or cfg.data_root),
        "counts": {t: rep["by_type"][t]["generated"] for t in rep["by_type"]},
        "feasibility_verdict": rep["verdict"],
        "cross_share": rep["cross_share"],
        "pair_success_rate": rep["pairing"]["success_rate"],
        "perf": perf,
        "determinism": determinism,
        "exception_rows": len(exc),
        "outputs": {
            "detection": str(out_det),
            "lesion_cards": str(out_cards),
            "perturbations": str(out_per),
            "metadata_all": str(all_csv),
            "feasibility_report": str(doc_path),
        },
    }
    dump(summary, out_logs / "run_summary.json")
    dump({"fingerprint": fp, "generated_at": summary["generated_at"]}, fp_path)

    print("=" * 78)
    print(f"[run] 样本 {len(records)} 张 | 检测 {timings['detect_s']}s | 病灶卡 {timings['cards_s']}s | 扰动 {timings['perturb_s']}s")
    print(f"[run] 生成: 平移 {rep['by_type']['translate']['generated']} / 缩放 {rep['by_type']['scale']['generated']} / 文本错配 {rep['by_type']['mislabel']['generated']} 条")
    print(f"[run] 跨界占比 {rep['cross_share'] * 100:.2f}% | 配对数 {rep['pairing']['n_pairs']} | 成功率 {rep['pairing']['success_rate']}")
    print(f"[run] 单图 检测+扰动 {combined_ms:.1f}ms (预算 500ms, {'达标' if perf['within_budget'] else '超标'}) | 全程 {perf['total_wall_s']}s (预算 60s, {'达标' if perf['total_within_budget'] else '超标'})")
    print(f"[run] 可行性判定: {rep['verdict']} — {rep['verdict_cn']}")
    print(f"[run] 可行性表: {doc_path}")
    print(f"[run] 元数据总表: {all_csv} ({n_all} 行) | 异常样本 {len(exc)} 条 -> {out_logs / 'exception_samples.csv'}")
    if determinism["compared"]:
        print(f"[run] 复现性: 与上次运行指纹{'完全一致' if determinism['identical'] else '不一致'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
