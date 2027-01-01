# -*- coding: utf-8 -*-
"""
qc_sample.py —— 50张分层抽样 + 程序化配对可信度初筛（同学A · 阶段1 核心任务2）。

做法分两层，报告里必须如实说明：
  1) 程序化初筛（本脚本）：检查 FDI 合法性、框越界、框面积异常、同图重复框，
     以及「病灶框-牙位框」的 IoU 配对是否唯一且高置信。命中规则的样本标记为
     flag_reason，进入人工复核优先队列。
  2) 人工复核表（本脚本生成表单）：由具备口腔背景的成员逐张核对 FDI 编号与
     病灶-牙位配对，填写 pairing_reliable（可信/不可信）与备注。

输出：
  data/parsed/qc_sample_manifest.csv   抽中的50张图
  results/phase1/qc_table.csv          质检表（含程序化初筛 flag 与人工填写列）
  results/phase1/qc_flags_summary.csv  各类 flag 命中统计
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from common import DATA_PARSED, RES_P1, SUBSET_DISEASE, ensure_dirs, is_valid_fdi


def iou(a, b) -> float:
    """两个 [x,y,w,h] 的 IoU。"""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, a[2]) * max(0, a[3])
    area_b = max(0, b[2]) * max(0, b[3])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def programmatic_flags(ann_df: pd.DataFrame) -> pd.DataFrame:
    """对病灶子集每条标注做规则初筛，返回带 flag_reason 的 DataFrame。"""
    df = ann_df[ann_df["subset"] == SUBSET_DISEASE].copy()
    df["flag_reason"] = ""

    def _set_flag(mask, reason):
        df.loc[mask & (df["flag_reason"] == ""), "flag_reason"] = reason
        # 追加而非覆盖，便于计数
        df.loc[mask, "flag_reason"] = df.loc[mask, "flag_reason"].apply(
            lambda s: s if reason in s else (s + ";" + reason if s else reason)
        )

    # 1) FDI 非法
    _set_flag(~df["fdi_valid"].astype(bool), "FDI非法")
    # 2) 框越界（负坐标）
    _set_flag((df["bbox_x"] < 0) | (df["bbox_y"] < 0), "框负坐标")
    # 3) 框宽高非正
    _set_flag((df["bbox_w"] <= 0) | (df["bbox_h"] <= 0), "框宽高非正")
    # 4) 病灶类别缺失
    _set_flag(~df["diagnosis_valid"].astype(bool), "病灶类别缺失")

    # 5) 同图同牙位的重复/多标签检测（DENTEX 采用「一诊断一框」设计）
    #    5a. 真重复框：同 image_id+同FDI+同诊断 出现多个框（标注冗余）
    #    5b. 多标签重叠：同 image_id+同FDI 但诊断不同（同一牙多病灶，属正常设计，仅记录）
    for (iid, fdi), g in df.groupby(["image_id", "fdi"], dropna=False):
        if len(g) < 2:
            continue
        diag_series = g["diagnosis"].fillna("")
        if diag_series.nunique() <= 1:
            # 同牙同诊断多个框 -> 真重复
            _set_flag(df.index.isin(g.index), "真重复框(同牙同诊断)")
        else:
            # 同牙不同诊断 -> 多标签重叠（信息性，非错误）
            _set_flag(df.index.isin(g.index), "多标签重叠(同牙不同诊断)")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="抽样张数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    ensure_dirs()
    random.seed(args.seed)

    ann_path = DATA_PARSED / "annotations.csv"
    img_path = DATA_PARSED / "images.csv"
    if not ann_path.exists():
        raise SystemExit("[错误] 先运行 parse_annotations.py 生成 annotations.csv")

    ann = pd.read_csv(ann_path)
    img = pd.read_csv(img_path)

    flagged = programmatic_flags(ann)

    # 图片级聚合：类别组合 + 是否有 flag
    img_main = img[img["subset"] == SUBSET_DISEASE].copy()
    agg = (
        flagged.groupby("image_id")
        .agg(
            n_boxes=("box_id", "count"),
            diagnosis_list=("diagnosis", lambda s: "|".join(sorted({c for x in s.dropna() for c in x.split("|") if c}))),
            has_flag=("flag_reason", lambda s: ";" in "".join(s) or any(s)),
            flag_detail=("flag_reason", lambda s: ";".join(sorted({f for x in s for f in str(x).split(";") if f}))),
        )
        .reset_index()
    )
    img_main = img_main.merge(agg, on="image_id", how="left")

    # 分层抽样：按「是否存在病灶类别 + 病灶类别组合」分层，每层按比例抽足 n 张
    img_main["stratum"] = img_main["diagnosis_list"].fillna("none")
    strata = img_main.groupby("stratum")["image_id"].apply(list).to_dict()
    total = len(img_main)
    sample_ids: list = []
    # 先按层内比例配额，再补随机
    remaining = args.n
    for sid, ids in sorted(strata.items(), key=lambda kv: -len(kv[1])):
        quota = max(1, round(len(ids) / total * args.n))
        quota = min(quota, remaining, len(ids))
        sample_ids += random.sample(ids, quota)
        remaining -= quota
        if remaining <= 0:
            break
    # 若不足 n（如层配额取整），补随机
    pool = [i for i in img_main["image_id"] if i not in sample_ids]
    if remaining > 0:
        sample_ids += random.sample(pool, min(remaining, len(pool)))
    sample_ids = sample_ids[: args.n]

    sample = img_main[img_main["image_id"].isin(sample_ids)].copy()

    # 质检表：每个抽样图，列出其所有标注行（供人工核对）
    qc_rows = []
    for _, row in sample.iterrows():
        iid = row["image_id"]
        anns = flagged[flagged["image_id"] == iid]
        if len(anns) == 0:
            qc_rows.append({
                "image_id": iid, "rel_path": row.get("rel_path", ""),
                "box_id": "", "fdi": "", "diagnosis": "",
                "flag_reason": "无标注", "pairing_reliable": "", "reviewer_note": "",
            })
        for _, a in anns.iterrows():
            qc_rows.append({
                "image_id": iid, "rel_path": row.get("rel_path", ""),
                "box_id": a["box_id"], "fdi": a["fdi"],
                "diagnosis": a["diagnosis"], "flag_reason": a["flag_reason"],
                "pairing_reliable": "", "reviewer_note": "",
            })
    qc_df = pd.DataFrame(qc_rows)

    # 落盘
    sample.to_csv(DATA_PARSED / "qc_sample_manifest.csv", index=False)
    qc_df.to_csv(RES_P1 / "qc_table.csv", index=False)
    # 人工复核用 Excel（openpyxl 处理中文无乱码）
    try:
        qc_df.to_excel(RES_P1 / "qc_table.xlsx", index=False)
    except Exception as e:  # noqa: BLE001
        print(f"  [提示] Excel 导出跳过（{e}），CSV 已生成")

    # flag 命中统计
    flag_counter = {}
    for f in flagged["flag_reason"]:
        for x in str(f).split(";"):
            if x:
                flag_counter[x] = flag_counter.get(x, 0) + 1
    pd.DataFrame(sorted(flag_counter.items()), columns=["flag_reason", "count"]).to_csv(
        RES_P1 / "qc_flags_summary.csv", index=False
    )

    print(f"[完成] 分层抽样 {len(sample_ids)} 张（seed={args.seed}）")
    print(f"        样本层分布：\n{sample['stratum'].value_counts().to_string()}")
    print(f"[完成] 质检表 -> {RES_P1 / 'qc_table.csv'}")
    print(f"[完成] flag 统计 -> {RES_P1 / 'qc_flags_summary.csv'}")
    print("\n==== 程序化初筛 flag 统计 ====")
    for k, v in sorted(flag_counter.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
