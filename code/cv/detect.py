"""detect.py —— YOLOv8（或 gt oracle）批量检测 + 病灶-牙位配对 + 单图 JSON 落盘。

用法：
  python detect.py --data data/demo --format coco --backend gt
  python detect.py --data data/demo --format yolo --backend gt
  python detect.py --data data/demo --backend yolo --weights weights/yolov8x_dental.pt

输出（严格遵循《JSON接口规范v1》）：
  results/phase1/cv_output/detection/<image_id>.json
  results/phase1/cv_output/detection/detection_summary.csv
  results/phase1/cv_output/logs/detect_errors.jsonl
  results/phase1/cv_output/logs/detect_run_meta.json
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import config as C
from utils import schema as S
from utils.detector import build_detector
from utils.iodata import load_dataset
from utils.logging_utils import ErrorSink, get_logger
from utils.pairing import assign_all
from utils.fdi_localization import STRATEGIES as FDI_STRATEGIES, localize as localize_teeth
from utils.store import iter_detection_files

SUMMARY_COLUMNS = [
    "image_id",
    "teeth",
    "lesions",
    "assigned",
    "uncertain",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "total_ms",
    "schema_errors",
    "backend",
    "imgsz",
    "conf",
    "fdi_strategy",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="YOLOv8 批量检测 + 牙位配对")
    ap.add_argument("--data", default=None, help="数据根目录（含 images/annotations/labels），默认取 config 的 data.root")
    ap.add_argument("--format", default="coco", choices=["coco", "yolo"], help="标注格式")
    ap.add_argument("--backend", default="gt", choices=["gt", "yolo"], help="gt=oracle(读标注)，yolo=真实推理")
    ap.add_argument("--weights", default=None, help="YOLO 权重路径（backend=yolo 必填）")
    ap.add_argument("--log-dir", default=None, help="日志目录，默认 <--out 的父目录>/logs")
    ap.add_argument("--out", default=None, help="输出目录，默认 results/phase1/cv_output/detection")
    ap.add_argument("--perturb-config", default=None, help="扰动/配对参数 yaml")
    ap.add_argument("--image-ids", default=None, help="逗号分隔的 image_id 白名单")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 张")
    ap.add_argument("--no-vram-check", action="store_true")
    ap.add_argument("--device", default=None, help="覆盖 config 的设备，如 cuda:0 / cpu")
    ap.add_argument("--conf", type=float, default=None, help="覆盖置信度阈值")
    ap.add_argument("--imgsz", type=int, default=None, help="覆盖推理分辨率")
    ap.add_argument("--fdi-strategy", default="guarded", choices=list(FDI_STRATEGIES),
                    help="牙位-病灶配对策略：guarded=组员标准（侧别过滤+IoU≥0.50且margin≥0.10）；legacy=冻结旧流程；side/mirror=消融")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    C.setup_stdout()
    args = parse_args(argv)
    cfg = C.load_paths()
    pcfg = C.load_perturb(args.perturb_config)
    C.set_seed(cfg.seed)
    C.ensure_dirs(cfg)
    out_dir = Path(args.out or cfg.out_detection)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else (out_dir.parent / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("detect", log_dir / "detect.log")
    errs = ErrorSink(log_dir / "detect_errors.jsonl")

    if args.conf is not None:
        cfg.conf = float(args.conf)
    if args.imgsz is not None:
        cfg.imgsz = int(args.imgsz)
        cfg.imgsz_fallback = [s for s in getattr(cfg, "imgsz_fallback", []) if s < int(args.imgsz)]
    if args.device:
        cfg.device = args.device
        log_dev = args.device
    else:
        log_dev = cfg.device

    if not args.no_vram_check:
        if args.backend == "yolo":
            if str(log_dev) == "cpu":
                log.info("device=cpu：跳过显存校验")
            else:
                C.check_vram(cfg)
        else:
            log.info("backend=gt（oracle 后端，不调用 GPU）")

    src = C.resolve_data(args.format, cfg, args.data)
    log.info(f"data_root={src['root']} format={args.format} backend={args.backend}")
    records, load_errors = load_dataset(
        args.format, src["images"], src["annotations"], src["labels"], str(Path(src["labels"]) / "classes.txt")
    )
    if load_errors:
        errs.extend("load", load_errors)
        log.warning(f"标注解析异常 {len(load_errors)} 条（已写入 {errs.path}）")
    if not records:
        log.error("没有任何可用样本，退出")
        errs.flush()
        return 2

    # 选择子集
    ids = sorted(records)
    if args.image_ids:
        want = [s.strip() for s in args.image_ids.split(",") if s.strip()]
        ids = [i for i in want if i in records]
        missing = [i for i in want if i not in records]
        if missing:
            errs.extend("select", [{"image_id": m, "reason": "白名单 image_id 不存在"} for m in missing])
    if args.limit:
        ids = ids[: args.limit]
    log.info(f"待处理 {len(ids)} 张（数据集共 {len(records)} 张）")

    det = build_detector(args.backend, cfg, args.weights,
                         dedupe_teeth=(args.fdi_strategy == "legacy"))
    if args.backend == "yolo":
        log.info(f"预热检测器 weights={det.weights}")
        det.warmup()

    rows: list[dict] = []
    schema_bad = 0
    for n, iid in enumerate(ids, 1):
        rec = records[iid]
        try:
            teeth, lesions, timing = det.detect(rec)
        except Exception as exc:
            errs.add("detect", f"推理失败: {exc}", image_id=iid)
            log.error(f"[{n}/{len(ids)}] {iid} 推理失败: {exc}")
            continue

        if args.fdi_strategy == "legacy":
            diags = assign_all(lesions, teeth, pcfg.get("pairing", {}))
        else:
            teeth, diags = localize_teeth(lesions, teeth, rec.width, args.fdi_strategy, pcfg.get("pairing", {}))
        for d in diags:
            if d["pairing_status"] == "uncertain":
                errs.add(
                    "pairing",
                    f"无法明确归属，标记 uncertain（score={d['pairing_score']}, margin={d['score_margin']}）",
                    image_id=iid,
                    lesion_id=d["lesion_id"],
                    level="warn",
                )

        obj = S.build_detection(
            image_id=iid,
            image_path=rec.path,
            width=rec.width,
            height=rec.height,
            teeth=[t.as_json() for t in teeth],
            lesions=[l.as_json() for l in lesions],
            detector=det.info,
            timing=timing,
        )
        problems = S.validate_detection(obj)
        if problems:
            schema_bad += 1
            errs.extend("schema", [{"image_id": iid, "reason": p} for p in problems])
            log.error(f"{iid} JSON 不合规: {problems[:3]}")
        S.dump(obj, out_dir / f"{iid}.json")

        rows.append(
            {
                "image_id": iid,
                "teeth": len(teeth),
                "lesions": len(lesions),
                "assigned": sum(1 for l in lesions if l.pairing_status == "assigned"),
                "uncertain": sum(1 for l in lesions if l.pairing_status == "uncertain"),
                "preprocess_ms": round(timing["preprocess"], 2),
                "inference_ms": round(timing["inference"], 2),
                "postprocess_ms": round(timing["postprocess"], 2),
                "total_ms": round(timing["preprocess"] + timing["inference"] + timing["postprocess"], 2),
                "schema_errors": len(problems),
                "backend": det.info["backend"],
                "imgsz": det.info["imgsz"],
                "conf": det.info["conf"],
                "fdi_strategy": args.fdi_strategy,
            }
        )

    # 汇总表
    if rows:
        with open(out_dir / "detection_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    total_ms = [r["total_ms"] for r in rows]
    stats = {
        "images": len(rows),
        "teeth": sum(r["teeth"] for r in rows),
        "lesions": sum(r["lesions"] for r in rows),
        "assigned": sum(r["assigned"] for r in rows),
        "uncertain": sum(r["uncertain"] for r in rows),
        "schema_invalid_images": schema_bad,
        "mean_total_ms": round(sum(total_ms) / len(total_ms), 2) if total_ms else 0.0,
        "max_total_ms": round(max(total_ms), 2) if total_ms else 0.0,
        "p95_total_ms": round(sorted(total_ms)[max(0, int(len(total_ms) * 0.95) - 1)], 2) if total_ms else 0.0,
    }
    vram = C.vram_status(cfg.device)
    peak_gb = None
    if args.backend == "yolo":
        try:  # 峰值显存（OOM 预算依据）
            import torch

            if torch.cuda.is_available():
                peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        except Exception:
            peak_gb = None
    meta = {
        "backend": det.info["backend"],
        "weights": det.info["weights"],
        "imgsz": det.info["imgsz"],
        "conf": det.info["conf"],
        "iou": det.info["iou"],
        "device": cfg.device,
        "gpu": vram.get("device_name"),
        "gpu_capability": vram.get("capability"),
        "gpu_total_gb": vram.get("total_gb"),
        "gpu_peak_alloc_gb": peak_gb,
        "python": platform.python_version(),
        "seed": cfg.seed,
        "data_root": src["root"].replace("\\", "/"),
        "annotation_format": args.format,
        "stats": stats,
        "unknown_yolo_classes": getattr(det, "unknown_classes", {}),
        "note": (
            "backend=gt 为 oracle（直接用标注框当检测结果），仅用于验证流水线正确性与扰动可行性，"
            "不可作为检测精度证据；牙科检测精度需在 DENTEX/PanoraDent 上以 backend=yolo 复测。"
            if det.info["backend"] == "gt"
            else "backend=yolo 真实推理"
        ),
    }
    S.dump(meta, log_dir / "detect_run_meta.json")
    errs.flush()

    log.info(
        f"完成 {stats['images']} 张 | 牙位框 {stats['teeth']} 病灶框 {stats['lesions']} "
        f"(assigned {stats['assigned']} / uncertain {stats['uncertain']}) | "
        f"单图均值 {stats['mean_total_ms']}ms | JSON 不合规 {schema_bad} 张"
    )
    if getattr(det, "unknown_classes", None):
        log.warning(f"未知类别（未映射到 FDI/病灶别名）: {det.unknown_classes}")
    return 0 if schema_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
