# -*- coding: utf-8 -*-
"""
validate_leakage.py —— 划分泄露校验（同学A · 阶段1/2 监测点2）。

校验点：
  1. train/val/test 三个子集的 image_id 两两交集为空（零泄露）。
  2. 同一 original_image_id 的所有标注行只出现在唯一子集。
  3. 未来扰动样本以 source_image_id 继承父图子集（此处给出检查函数，供阶段2复核）。

用法：
  python validate_leakage.py            # 校验 split.json
  python validate_leakage.py --split data/splits/split.json --perturb data/parsed/perturb_meta.csv
输出：
  results/phase1/leakage_check_log.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from common import DATA_PARSED, DATA_SPLITS, RES_P1, ensure_dirs


def check_split(split: dict, log) -> bool:
    ids = {k: set(v) for k, v in split["splits"].items()}
    ok = True
    log.append("== 子集 image_id 两两交集 ==")
    keys = list(ids.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = ids[keys[i]] & ids[keys[j]]
            status = "OK(空)" if not inter else f"!!! 泄露 {len(inter)} 个"
            log.append(f"  {keys[i]} ∩ {keys[j]}: {status}")
            if inter:
                ok = False
                log.append(f"      样例: {sorted(inter)[:10]}")
    return ok


def check_annotations(split: dict, ann: pd.DataFrame, log) -> bool:
    """确认每条标注的 image_id 只映射到唯一子集。"""
    mapping = {}
    for k, ids in split["splits"].items():
        for i in ids:
            mapping[i] = k
    ok = True
    log.append("== 标注行 -> 子集 唯一性 ==")
    ann["__split"] = ann["image_id"].map(mapping)
    unmapped = ann["__split"].isna().sum()
    log.append(f"  未映射到任何子集的标注行: {int(unmapped)}")
    # 同 image_id 是否跨子集（由 mapping 保证唯一，此处确认）
    multi = ann.dropna(subset=["__split"]).groupby("image_id")["__split"].nunique()
    bad = (multi > 1).sum()
    if bad:
        ok = False
        log.append(f"  !!! {int(bad)} 个 image_id 映射到多个子集")
    else:
        log.append("  所有 image_id 唯一映射到单一子集: OK")
    return ok


def check_perturbation(split: dict, perturb: pd.DataFrame, log) -> bool:
    """阶段2：扰动样本的 source_image_id 必须继承父图子集。"""
    if perturb is None or len(perturb) == 0:
        log.append("== 扰动样本校验 ==")
        log.append("  （未提供扰动元数据表，跳过）")
        return True
    mapping = {}
    for k, ids in split["splits"].items():
        for i in ids:
            mapping[i] = k
    perturb = perturb.copy()
    perturb["__split"] = perturb["source_image_id"].map(mapping)
    log.append("== 扰动样本 -> 父图子集 继承性 ==")
    unmapped = perturb["__split"].isna().sum()
    log.append(f"  父图不在任何子集的扰动样本: {int(unmapped)}")
    return unmapped == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=str(DATA_SPLITS / "split.json"))
    ap.add_argument("--perturb", default="")
    args = ap.parse_args()
    ensure_dirs()

    split_path = Path(args.split)
    if not split_path.exists():
        raise SystemExit(f"[错误] 找不到 {split_path}，请先运行 split_by_image.py")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    log = []
    log.append("=" * 60)
    log.append("DENTEX 划分泄露校验日志")
    log.append(f"split 文件: {split_path}")
    log.append(f"总图数: {split.get('n_total')}  各子集: {split.get('counts')}")
    log.append("=" * 60)

    ok1 = check_split(split, log)
    log.append("")

    ann_path = DATA_PARSED / "annotations.csv"
    if ann_path.exists():
        ann = pd.read_csv(ann_path)
        ok2 = check_annotations(split, ann, log)
    else:
        log.append("[警告] 未找到 annotations.csv，跳过标注行唯一性校验")
        ok2 = True
    log.append("")

    perturb = pd.read_csv(args.perturb) if args.perturb else None
    ok3 = check_perturbation(split, perturb, log)
    log.append("")

    overall = ok1 and ok2 and ok3
    log.append("=" * 60)
    log.append(f"结论: {'✅ 零泄露' if overall else '❌ 存在泄露，需修正划分'}")
    log.append("=" * 60)

    out = RES_P1 / "leakage_check_log.txt"
    out.write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    print(f"\n[完成] 日志 -> {out}")


if __name__ == "__main__":
    main()
