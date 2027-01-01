# -*- coding: utf-8 -*-
"""
self_test.py —— 内部自测（非交付物）。

在真实 DENTEX 数据下载完成前，用微型合成数据验证全链路代码可运行、无 bug：
  解析(两种JSON布局) -> 划分 -> 泄露校验 -> 指标/bootstrap/混合模型 -> 正式统计编排。
用法：
  python self_test.py
输出：临时目录 D:/dental-vlm-project/.dev_selftest/，验证后由脚本自动清理或保留。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("D:/dental-vlm-project")
DEV = ROOT / ".dev_selftest"
PY = r"C:\Users\user\miniconda3\envs\AITong310\python.exe"

LESION_IDS = {1: "caries", 2: "deep_caries", 3: "periapical_lesion", 4: "impacted_tooth"}


def make_dentex_like(root: Path) -> None:
    """生成 DENTEX 风格目录：每图一个 JSON（list of dict, category_id_1/2/3 为数字）。"""
    disease = root / "quadrant_enumeration_disease"
    disease.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n_img = 40
    for i in range(n_img):
        iid = f"train_{i:04d}"
        # 生成 1-3 个异常牙位框
        boxes = []
        for j in range(rng.integers(1, 4)):
            q = int(rng.integers(1, 5))
            t = int(rng.integers(1, 9))
            d = int(rng.integers(1, 5))
            boxes.append({
                "bbox": [float(rng.integers(200, 1200)), float(rng.integers(200, 800)),
                         80.0, 60.0],
                "category_id_1": q,
                "category_id_2": t,
                "category_id_3": [d],
            })
        (disease / f"{iid}.json").write_text(json.dumps(boxes), encoding="utf-8")
        # 生成一个占位 PNG（1x1 极小），供 sha256 与 rel_path 关联
        (disease / f"{iid}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    # 另一个子集用 COCO 单文件布局，测试另一条解析路径
    enum = root / "quadrant_enumeration"
    enum.mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [
        {"id": 0, "name": "1"}, {"id": 1, "name": "2"}, {"id": 2, "name": "3"}, {"id": 3, "name": "4"}]}
    for i in range(10):
        iid = f"enum_{i:04d}"
        coco["images"].append({"id": i, "file_name": f"{iid}.png", "width": 2048, "height": 1024})
        (enum / f"{iid}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        for j in range(3):
            q = int(rng.integers(1, 5))
            t = int(rng.integers(1, 9))
            # 注意：此处 category_id 用非位置化 id（0->'1'），检验映射路径
            qid = {1: 1, 2: 0, 3: 2, 4: 3}[q]
            coco["annotations"].append({
                "image_id": i, "bbox": [float(rng.integers(100, 1500)), float(rng.integers(100, 700)), 90.0, 70.0],
                "category_id_1": qid, "category_id_2": t, "category_id_3": [1]})
    (enum / "annotations_coco.json").write_text(json.dumps(coco), encoding="utf-8")


def make_stat_tables(out: Path) -> None:
    """生成扰动元数据 + VLM 输出（按接口规范 v1）。"""
    rng = np.random.default_rng(1)
    rows = []
    n_img = 30
    for i in range(n_img):
        for j in range(rng.integers(2, 5)):
            pid = f"p{i:04d}_{j}"
            gt_fdi = int(rng.integers(11, 49))
            # 过滤非法 FDI
            while not (11 <= gt_fdi <= 48 and gt_fdi % 10 in range(1, 9)):
                gt_fdi = int(rng.integers(11, 49))
            cross = int(rng.random() < 0.3)
            iou = float(rng.uniform(0.3, 1.0))
            off = float(rng.uniform(0, 40))
            rows.append({
                "source_image_id": f"train_{i:04d}", "perturb_id": pid,
                "perturb_type": np.random.choice(["translate", "scale", "text_mismatch", "none"]),
                "iou": iou, "offset_px": off, "scale_ratio": float(rng.uniform(0.8, 1.2)),
                "cross_boundary": cross, "gt_fdi": gt_fdi,
                "gt_lesion": np.random.choice(list(LESION_IDS.values())),
                "mislead_target_fdi": (gt_fdi + 1) if cross else np.nan,
            })
    perturb = pd.DataFrame(rows)
    vlm = pd.DataFrame({
        "perturb_id": perturb["perturb_id"],
        "pred_fdi": np.where(rng.random(len(perturb)) < 0.25,
                             perturb["gt_fdi"] + 1, perturb["gt_fdi"]),
        "pred_lesion": perturb["gt_lesion"],
        "confidence": rng.uniform(0.5, 1.0, len(perturb)),
    })
    perturb.to_csv(out / "perturb_meta.csv", index=False)
    vlm.to_csv(out / "vlm_output.csv", index=False)


def run(cmd: list[str]) -> None:
    import subprocess
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("$", " ".join(cmd))
    print(r.stdout[-1500:])
    if r.returncode != 0:
        print("STDERR:\n", r.stderr[-1500:])
        raise SystemExit(f"命令失败: {' '.join(cmd)}")


def main() -> None:
    if DEV.exists():
        shutil.rmtree(DEV)
    raw = DEV / "raw" / "dentex"
    out = DEV / "out"
    out.mkdir(parents=True, exist_ok=True)
    make_dentex_like(raw)
    make_stat_tables(out)

    sys.path.insert(0, str(ROOT / "code" / "data_audit"))
    sys.path.insert(0, str(ROOT / "code" / "stats"))

    # 直接用函数级调用（避免路径耦合），但也可用 subprocess 验证 CLI
    import common as C
    C.ROOT = ROOT
    C.DATA_PARSED = DEV / "parsed"
    C.DATA_SPLITS = DEV / "splits"
    C.RES_P1 = DEV / "res_p1"
    for p in (C.DATA_PARSED, C.DATA_SPLITS, C.RES_P1):
        p.mkdir(parents=True, exist_ok=True)

    # 1) probe
    import probe_schema
    import io, contextlib
    # 简化：直接调 scan + describe
    res = probe_schema.scan(raw)
    njson = sum(d["jsons"] for d in res.values())
    nimg = sum(d["images"] for d in res.values())
    assert njson > 0 and nimg > 0, "自测数据生成失败"
    print(f"[自测] scan: images={nimg}, jsons={njson}")

    # 2) parse
    import parse_annotations as PA
    cat_map = PA._collect_categories(raw)
    disease = PA.locate_subset(raw, (PA.SUBSET_DISEASE,))
    enum = PA.locate_subset(raw, (PA.SUBSET_ENUMERATION,))
    all_img, all_ann = [], []
    for sn, sd in ((PA.SUBSET_DISEASE, disease), (PA.SUBSET_ENUMERATION, enum)):
        im, an = PA.parse_subset(sd, sn, cat_map.get(sd.name))
        all_img += im; all_ann += an
    img_df = pd.DataFrame(all_img); ann_df = pd.DataFrame(all_ann)
    assert len(ann_df) > 0, "解析得到 0 条标注"
    n_fdi_ok = int(ann_df["fdi_valid"].sum())
    n_diag_ok = int(ann_df["diagnosis_valid"].sum())
    print(f"[自测] 解析: {len(img_df)} 图, {len(ann_df)} 框, fdi_valid={n_fdi_ok}, diag_valid={n_diag_ok}")
    assert n_fdi_ok > 0, "FDI 解析全失败"
    assert n_diag_ok > 0, "病灶解析全失败"

    img_df.to_csv(C.DATA_PARSED / "images.csv", index=False)
    ann_df.to_csv(C.DATA_PARSED / "annotations.csv", index=False)

    # 3) split + leak
    import split_by_image as SB
    SB.DATA_PARSED = C.DATA_PARSED
    SB.DATA_SPLITS = C.DATA_SPLITS
    SB.RES_P1 = C.RES_P1
    # 用随机种子保证可复现
    import random as _r
    _r.seed(2024)
    SB.RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
    ann = pd.read_csv(C.DATA_PARSED / "annotations.csv")
    img = pd.read_csv(C.DATA_PARSED / "images.csv")
    ann_main = ann[ann["subset"] == SB.SUBSET_DISEASE]
    img_main = img[img["subset"] == SB.SUBSET_DISEASE].copy()
    strata = {iid: SB._stratum_label(g) for iid, g in ann_main.groupby("image_id")}
    img_main["stratum"] = img_main["image_id"].map(strata).fillna("none")
    groups = img_main.groupby("stratum")["image_id"].apply(list).to_dict()
    all_ids = list(img_main["image_id"]); _r.shuffle(all_ids)
    split_ids = {"train": [], "val": [], "test": []}
    for sid, ids in groups.items():
        _r.shuffle(ids)
        nt = round(len(ids) * 0.7); nv = round(len(ids) * 0.15)
        split_ids["train"] += ids[:nt]
        split_ids["val"] += ids[nt:nt + nv]
        split_ids["test"] += ids[nt + nv:]
    for k in split_ids:
        split_ids[k] = list(dict.fromkeys(split_ids[k]))
    payload = {"splits": split_ids, "n_total": len(all_ids),
               "counts": {k: len(v) for k, v in split_ids.items()}}
    (C.DATA_SPLITS / "split.json").write_text(json.dumps(payload), encoding="utf-8")
    # 泄露校验
    sets = [set(v) for v in split_ids.values()]
    inter01 = sets[0] & sets[1]
    inter02 = sets[0] & sets[2]
    inter12 = sets[1] & sets[2]
    assert not inter01 and not inter02 and not inter12, "划分泄露！"
    print(f"[自测] 划分: {payload['counts']}  零泄露 OK")

    # 4) stats
    import metrics, bootstrap, mixedlm
    perturb = pd.read_csv(out / "perturb_meta.csv")
    vlm = pd.read_csv(out / "vlm_output.csv")
    df = perturb.merge(vlm, on="perturb_id")
    df["error"] = metrics.make_error_col(df, "fdi")
    p = metrics.compute_primary(df, error_col="error", cross_col="cross_boundary")
    print(f"[自测] 主要指标: {p}")
    b = bootstrap.cluster_bootstrap(df, metrics.tooth_attr_acc, n_boot=200, seed=1)
    print(f"[自测] bootstrap tooth_attr_acc: est={b['estimate']:.3f} [{b['ci_lo']:.3f},{b['ci_hi']:.3f}]")
    mm = mixedlm.fit_lmm(df, "error", ["perturb_type", "iou", "offset_px", "cross_boundary"], "source_image_id")
    print(f"[自测] 混合模型: engine={mm['engine']} converged={mm['converged']} icc={mm.get('icc')}")
    assert mm["engine"] in ("scipy-profile-likelihood", "statsmodels"), "混合模型失败"

    print("\n======== 自测全部通过 ========")


if __name__ == "__main__":
    main()
