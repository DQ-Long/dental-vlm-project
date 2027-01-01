"""M4：阶段 2 记录（jsonl）与元数据表（csv）的 schema —— 生成 + 校验。

背景：`config/schema_v1.json` 只覆盖**CV 检测 JSON**（30 图的 detection/*.json）。
阶段 2 的 VLM 记录是多出来的超集（arm/status/sign/neighbor/tokens_* 等），
下游若拿 v1 做严格校验会报"多余字段"。本工具把"实际产物的字段集合"固化为 v2，
并提供校验入口，保证"声明 == 实际"。

用法：
    # 从现有产物生成/刷新 schema（幂等）
    python code/common/check_schema.py --emit
    # 校验（严格：缺字段或多字段都报错）
    python code/common/check_schema.py --check results/phase2/batch_50
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "config" / "schema_v2.json"

# 一次记录里"必须有"的字段（缺了就是 bug，不能静默）
RECORD_REQUIRED = [
    "task_id", "image_id", "unit_id", "arm", "perturb_type", "perturb_param",
    "gt_fdi", "cross_boundary", "iou", "center_offset_px", "pred_fdi", "pred_lesion",
    "pred_diag", "confidence", "parse_ok", "status", "latency_ms", "tokens_in",
    "tokens_out", "vram_peak_gb", "raw", "ts",
]
# 只有部分臂/组才有的字段（允许缺失，但出现时必须在此声明）
RECORD_OPTIONAL = ["wrong_fdi", "hint_fdi", "neighbor", "sign", "parse_err", "group", "card_fdi"]

METADATA_REQUIRED = [  # 规范 §3 的 14 个强制列
    "source_image_id", "perturb_id", "perturb_type", "perturb_param",
    "bbox_original", "bbox_perturbed", "iou_before_after", "center_offset_px",
    "scale_ratio", "cross_boundary", "edge_clip", "original_tooth",
    "perturbed_tooth", "detection_confidence",
]


def collect(root: Path) -> dict:
    """扫描产物，返回 {字段名: 出现次数} 与文件数。"""
    fields, files = {}, 0
    for f in sorted((root / "vlm_output").glob("*.jsonl")):
        files += 1
        for line in f.open(encoding="utf-8"):
            if not line.strip():
                continue
            for k in json.loads(line).keys():
                fields[k] = fields.get(k, 0) + 1
    return {"fields": fields, "jsonl_files": files}


def emit(root: Path) -> dict:
    info = collect(root)
    seen = set(info["fields"])
    undeclared = sorted(seen - set(RECORD_REQUIRED) - set(RECORD_OPTIONAL))
    meta = root / "metadata" / "metadata_all.csv"
    cols = []
    if meta.exists():
        with meta.open(encoding="utf-8-sig") as f:
            cols = next(csv.reader(f))
    schema = {
        "schema_version": "2.0",
        "generated_from": root.relative_to(ROOT).as_posix(),
        "generated_at_note": "由 code/common/check_schema.py --emit 生成，勿手改",
        "record": {
            "applies_to": f"{root.relative_to(ROOT).as_posix()}/vlm_output/*.jsonl",
            "required": RECORD_REQUIRED,
            "optional": RECORD_OPTIONAL,
            "undeclared_in_code": undeclared,
            "observed_keys": sorted(seen),
        },
        "metadata_table": {
            "path": f"{root.relative_to(ROOT).as_posix()}/metadata/metadata_all.csv",
            "required": METADATA_REQUIRED,
            "all_columns": cols,
        },
        "notes": [
            "v1 只覆盖 CV detection/*.json；v2 覆盖阶段 2 的 VLM 记录与元数据表，两者并存、互不替代。",
            "cross_boundary 的取值：true/false 表示已判定；n/a 表示该扰动类型不适用（缩放/错配/无扰动）。",
            "perturb_id 在阶段 2 为 image_id + lesion_id + 类型 + 参数（一图多病灶，规范 v1 的单病灶格式不够唯一），"
            "规范原格式保留在 perturb_id_spec 列。",
            "mislabel_noop=true 表示该单元图上只有一颗牙、找不到相邻牙，卡实际未被改动——统计 DIR 时必须剔除。",
        ],
    }
    OUT.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"[schema] -> {OUT.relative_to(ROOT)}（记录字段 {len(seen)} 个，未声明 {len(undeclared)} 个；元数据 {len(cols)} 列）")
    if undeclared:
        print("[schema] ⚠ 代码里出现了未声明字段：", undeclared)
    return schema


def check(root: Path) -> int:
    if not OUT.exists():
        print("[schema] 先运行 --emit 生成 schema_v2.json")
        return 2
    schema = json.loads(OUT.read_text(encoding="utf-8"))
    req, opt = set(schema["record"]["required"]), set(schema["record"]["optional"])
    bad = 0
    for f in sorted((root / "vlm_output").glob("*.jsonl")):
        for i, line in enumerate(f.open(encoding="utf-8"), start=1):
            if not line.strip():
                continue
            keys = set(json.loads(line).keys())
            miss, extra = req - keys, keys - req - opt
            if miss or extra:
                bad += 1
                if bad <= 10:
                    print(f"[schema] {f.name}:{i} 缺 {sorted(miss)} 多 {sorted(extra)}")
    meta = root / "metadata" / "metadata_all.csv"
    if meta.exists():
        with meta.open(encoding="utf-8-sig") as fh:
            cols = next(csv.reader(fh))
        miss = [c for c in schema["metadata_table"]["required"] if c not in cols]
        extra = [c for c in cols if c not in schema["metadata_table"]["all_columns"]]
        if miss:
            print(f"[schema] metadata_all.csv 缺强制列 {miss}")
            bad += 1
        if extra:
            print(f"[schema] metadata_all.csv 有未声明列 {extra}")
            bad += 1
    print(f"[schema] {'✅ 全部合规' if bad == 0 else f'❌ {bad} 处不合规'}")
    return 0 if bad == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/phase2/batch_50")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    root = ROOT / args.root
    if args.emit:
        emit(root)
    if args.check or not args.emit:
        return check(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
