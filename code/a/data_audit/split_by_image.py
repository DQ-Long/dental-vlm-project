# -*- coding: utf-8 -*-
"""
split_by_image.py —— 按原图ID划分 train/val/test（同学A · 阶段1 核心任务5）。

原则：以 original_image_id（= 病灶子集内的 image_id，DENTEX 一张全景片≈一名患者）为
      最小划分单元；同一原图的所有标注/未来扰动样本必须落在同一子集，杜绝数据泄露。
      分层依据：病灶类别组合 + 是否有病灶，保证各子集类别分布接近。

输出：
  data/splits/split.json           {split: {image_id: [...]}} 及元信息
  data/splits/train_images.csv / val_images.csv / test_images.csv
  data/splits/split_meta.json      各子集数量与类别分布
  results/phase1/split_log.txt     划分日志（比例、类别分布、随机种子）
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from common import DATA_PARSED, DATA_SPLITS, RES_P1, SUBSET_DISEASE, ensure_dirs

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def _stratum_label(ann_of_img: pd.DataFrame) -> str:
    """类别组合标签；无标注 -> 'none'。"""
    diags = set()
    for d in ann_of_img["diagnosis"].dropna():
        for c in d.split("|"):
            if c:
                diags.add(c)
    return "|".join(sorted(diags)) if diags else "none"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--ratios", default="0.70,0.15,0.15")
    args = ap.parse_args()
    ensure_dirs()
    random.seed(args.seed)

    ratios = {k: float(v) for k, v in zip(("train", "val", "test"), args.ratios.split(","))}

    ann = pd.read_csv(DATA_PARSED / "annotations.csv")
    img = pd.read_csv(DATA_PARSED / "images.csv")

    ann_main = ann[ann["subset"] == SUBSET_DISEASE]
    img_main = img[img["subset"] == SUBSET_DISEASE].copy()

    # 每张图的层级标签
    strata = {}
    for iid, g in ann_main.groupby("image_id"):
        strata[iid] = _stratum_label(g)
    img_main["stratum"] = img_main["image_id"].map(strata).fillna("none")

    # 按层级分组后整组洗牌，保证同层样本分散
    groups = img_main.groupby("stratum")["image_id"].apply(list).to_dict()
    all_ids = list(img_main["image_id"])
    random.shuffle(all_ids)

    # 贪心按层配额分配（尽量保持各子集层级比例一致）
    split_ids = {"train": [], "val": [], "test": []}
    n_total = len(all_ids)
    # 目标数量
    target = {k: round(v * n_total) for k, v in ratios.items()}
    target["test"] = n_total - target["train"] - target["val"]

    # 逐层分配
    assigned = set()
    for sid, ids in groups.items():
        ids = [i for i in ids if i in img_main["image_id"].values]
        random.shuffle(ids)
        n_train = max(0, round(len(ids) * ratios["train"]))
        n_val = max(0, round(len(ids) * ratios["val"]))
        n_test = len(ids) - n_train - n_val
        split_ids["train"] += ids[:n_train]
        split_ids["val"] += ids[n_train:n_train + n_val]
        split_ids["test"] += ids[n_train + n_val:]
        assigned.update(ids)

    # 兜底：未被分配（理论上不会）的全部归 train
    leftover = [i for i in all_ids if i not in assigned]
    split_ids["train"] += leftover

    # 去重校验
    for k in split_ids:
        split_ids[k] = list(dict.fromkeys(split_ids[k]))

    # 落盘
    (DATA_SPLITS).mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": args.seed,
        "ratios": ratios,
        "n_total": n_total,
        "counts": {k: len(v) for k, v in split_ids.items()},
        "splits": split_ids,
    }
    with open(DATA_SPLITS / "split.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    for k in ("train", "val", "test"):
        img_main[img_main["image_id"].isin(split_ids[k])][["image_id", "rel_path", "stratum"]] \
            .to_csv(DATA_SPLITS / f"{k}_images.csv", index=False)

    # 分布统计
    meta = {}
    for k in ("train", "val", "test"):
        ids = set(split_ids[k])
        sub = img_main[img_main["image_id"].isin(ids)]
        meta[k] = {"n": len(ids), "stratum_dist": sub["stratum"].value_counts().to_dict()}

    lines = []
    lines.append("=" * 60)
    lines.append("DENTEX 数据划分日志（按原图ID，无泄露）")
    lines.append(f"随机种子: {args.seed}  目标比例: {ratios}")
    lines.append(f"总图数(病灶子集): {n_total}")
    lines.append("-" * 60)
    for k in ("train", "val", "test"):
        lines.append(f"[{k}] n={len(split_ids[k])}  占比={len(split_ids[k]) / n_total:.3f}")
        for s, c in sorted(meta[k]["stratum_dist"].items(), key=lambda x: -x[1]):
            lines.append(f"       {s or 'none'}: {c}")
    lines.append("-" * 60)
    lines.append("泄露自检：待运行 validate_leakage.py 确认（应输出 0 交集）。")
    (RES_P1 / "split_log.txt").write_text("\n".join(lines), encoding="utf-8")

    with open(DATA_SPLITS / "split_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n".join(lines))
    print(f"\n[完成] split.json / *_images.csv -> {DATA_SPLITS}")
    print(f"[完成] 日志 -> {RES_P1 / 'split_log.txt'}")


if __name__ == "__main__":
    main()
