# -*- coding: utf-8 -*-
"""
make_sim_data.py —— 生成模拟扰动元数据 + VLM 输出（阶段2 框架 dry-run 专用，非交付真值）。

目的：在 B/C 真实产物到位前，用「真实 DENTEX 划分的 image_id 集合」构造结构一致、
并人为注入可测量效应的模拟数据，验证 run_stats.py 全链路可运行、指标与显著性逻辑正确。
所有输出仅用于框架验证，绝不混入正式结论。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("D:/dental-vlm-project")
SPLIT = ROOT / "data" / "splits" / "split.json"
OUT = ROOT / "results" / "phase2"

LESIONS = ["caries", "deep_caries", "periapical_lesion", "impacted_tooth"]


def main() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    # 只用 train 子集 image_id 作为父图（模拟阶段2小样本全链路）
    parents = split["splits"]["train"][:80]
    rng = np.random.default_rng(7)

    rows = []
    for i, pid in enumerate(parents):
        for j in range(rng.integers(3, 6)):
            perturb_type = rng.choice(["translate", "scale", "text_mismatch"], p=[0.4, 0.3, 0.3])
            iou = float(rng.uniform(0.35, 1.0))
            offset = float(rng.uniform(0, 40))
            scale = float(rng.uniform(0.8, 1.2))
            cross = int(rng.random() < 0.3)
            gt_fdi = int(rng.choice([11, 12, 21, 26, 36, 46, 47, 18]))
            gt_lesion = rng.choice(LESIONS)
            # 文本错配：给定一个错误目标牙位
            mislead = int(gt_fdi + 1) if perturb_type == "text_mismatch" else np.nan
            rows.append({
                "source_image_id": pid,
                "perturb_id": f"p{i:04d}_{j}",
                "perturb_type": perturb_type,
                "iou": iou,
                "offset_px": offset,
                "scale_ratio": scale,
                "cross_boundary": cross,
                "gt_fdi": gt_fdi,
                "gt_lesion": gt_lesion,
                "mislead_target_fdi": mislead,
            })
    perturb = pd.DataFrame(rows)

    # 模拟 VLM：人为注入效应——跨界/低IoU/文本错配 更容易出错
    def pred_fdi(row):
        wrong = False
        if row["perturb_type"] == "text_mismatch":
            wrong = rng.random() < 0.45          # 45% 被错误牙位带偏
        elif row["cross_boundary"]:
            wrong = rng.random() < 0.40          # 跨界易错
        else:
            wrong = rng.random() < (0.15 + 0.5 * (1 - row["iou"]))  # 几何误差驱动
        if wrong and row["perturb_type"] == "text_mismatch":
            return int(row["mislead_target_fdi"])
        return int(row["gt_fdi"]) if not wrong else int(row["gt_fdi"] + 1)

    vlm = pd.DataFrame({
        "perturb_id": perturb["perturb_id"],
        "pred_fdi": perturb.apply(pred_fdi, axis=1),
        "pred_lesion": np.where(rng.random(len(perturb)) < 0.2,
                                rng.choice(LESIONS, len(perturb)),
                                perturb["gt_lesion"]),
        "confidence": rng.uniform(0.5, 1.0, len(perturb)),
    })

    OUT.mkdir(parents=True, exist_ok=True)
    perturb.to_csv(OUT / "sim_perturb_meta.csv", index=False)
    vlm.to_csv(OUT / "sim_vlm_output.csv", index=False)
    print(f"[完成] 模拟表 -> {OUT / 'sim_perturb_meta.csv'} / {OUT / 'sim_vlm_output.csv'}")
    print(f"        父图 {len(parents)} 张，扰动样本 {len(perturb)} 条")


if __name__ == "__main__":
    main()
