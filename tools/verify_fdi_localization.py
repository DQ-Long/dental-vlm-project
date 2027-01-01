"""独立复核组员 fdi_localization.py 的牙位定位优化实验（验证/测试集原始候选重算）。

流程：
1) --infer: 用本地 YOLOv8n 权重对 test 集（103 张有标注图）重新推理，保存**去重前**的原始候选
   （牙框 + 病灶框，conf=0.05），缓存为 results/verification_fdi_localization/raw_test.jsonl。
2) 默认: 读取原始候选缓存，按策略重建牙框/病灶候选并计算与源标注（annotations.csv）的一对一匹配指标：
   legacy（旧主流程：先按 FDI 保首个框、assign_all 旧打分配对）
   guarded（组员标准：side/guard 过滤 + IoU>=0.50 且 margin>=0.10）
   side / mirror（组员消融：侧别过滤后沿用旧配对；mirror 允许合成对侧 FDI）
   expanded（牙框 conf>=0.05，病灶 0.25）
   conservative（牙框 0.05，病灶 >=0.45）
   匹配协议：每图在忽略类别/牙号下取 IoU>=0.50 的最大一对一匹配（先最大化匹配数，再最大化总 IoU）；
   定位=已匹配，类别正确，三项全对=定位+类别+FDI 同时正确；分母=测试集全部 540 条源疾病标注。
   同时输出按图配对 bootstrap 5000 次的差值 95% 区间（以同病灶阈值 0.25 的 legacy 为参照）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "cv"))
from utils.fdi_localization import localize, select_teeth  # noqa: E402
from utils.pairing import assign_all  # noqa: E402
from utils.types import Lesion, Tooth  # noqa: E402

OUT = ROOT / "results" / "verification_fdi_localization"
DEBUG = False


def _norm_cat(c: str) -> str:
    """预测类别沿接口 v1 用 periapical_radiolucency，源标注用 periapical_lesion。"""
    return "periapical_lesion" if c == "periapical_radiolucency" else c


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_split_gt(split="test"):
    ann = pd.read_csv(ROOT / "data/source_a/parsed/annotations.csv")
    ids = list(pd.read_csv(ROOT / f"data/source_a/splits/{split}_images.csv")["image_id"])
    gt = {}
    for iid in ids:
        sub = ann[(ann["image_id"] == iid) & (ann["diagnosis_valid"] == True)].reset_index(drop=True)  # noqa: E712
        gt[iid] = sub
    return ann, ids, gt


def infer_raw(split_ids, split="test", imgsz=1024, conf=0.05, device="cpu", weights=None):
    from ultralytics import YOLO
    from utils.iodata import _classify

    weights = weights or str(ROOT / "models/runs/dentex_yolov8n/weights/best.pt")
    model = YOLO(weights)
    names = {int(k): str(v) for k, v in model.names.items()}
    # 图像路径来源：已有检测 JSON 的 image_path（相对项目根）
    det_dir = ROOT / "results/phase1/cv_output_yolo_test/detection"
    other = {p.stem: str(ROOT / "data/dentex/images" / f"{p.stem}.png") for p in det_dir.glob("*.json")}
    ann = pd.read_csv(ROOT / "data/source_a/parsed/annotations.csv")
    image_info = pd.read_csv(ROOT / "data/source_a/parsed/images.csv")
    imap = dict(zip(image_info["image_id"], image_info["rel_path"]))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"raw_{split}.jsonl"
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for iid in split_ids:
            if iid not in other and not (iid in imap):
                # 无推理结果的图（4 张无病灶标注图）跳过
                continue
            img_path = None
            if iid in other and Path(other[iid]).exists():
                img_path = other[iid]
            elif iid in imap:
                cand = ROOT / "data/dentex/images" / Path(imap[iid]).name
                if cand.exists():
                    img_path = str(cand)
            if img_path is None:
                continue
            res = model.predict(img_path, imgsz=imgsz, conf=conf, iou=0.7, device=device,
                                half=(device != "cpu"), max_det=300, verbose=False)[0]
            W, H = int(res.orig_shape[1]), int(res.orig_shape[0])
            teeth, lesions = [], []
            for xyxy, cf, ci in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                    res.boxes.cls.cpu().numpy().astype(int)):
                kind = _classify(names.get(int(ci), str(ci)))
                if kind is None:
                    continue
                bx = [float(min(max(xyxy[0], 0), W)), float(min(max(xyxy[1], 0), H)),
                      float(min(max(xyxy[2], 0), W)), float(min(max(xyxy[3], 0), H))]
                rec = {"bbox": bx, "confidence": round(float(cf), 6)}
                if kind[0] == "tooth":
                    rec["tooth_id"] = kind[1]
                    teeth.append(rec)
                else:
                    rec["category"] = kind[1]
                    lesions.append(rec)
            f.write(json.dumps({"image_id": iid, "width": W, "height": H,
                                "teeth": teeth, "lesions": lesions}, ensure_ascii=False) + "\n")
            n += 1
            if n % 20 == 0:
                print(f"inferred {n}", flush=True)
    print("raw cache ->", out, "images", n)


def load_raw(split="test"):
    raw = {}
    for l in (OUT / f"raw_{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            j = json.loads(l)
            raw[j["image_id"]] = j
    return raw


def make_items(j, pcfg, strategy, tooth_thr=0.25, lesion_thr=0.25):
    """按策略构造 Tooth/Lesion 候选，返回 lesions（就地已设 tooth_id）。"""
    teeth = [Tooth(t["tooth_id"], tuple(t["bbox"]), float(t["confidence"]))
             for t in j["teeth"] if float(t["confidence"]) >= tooth_thr]
    lesions = [Lesion(f"L{i+1}", l["category"], tuple(l["bbox"]), float(l["confidence"]))
               for i, l in enumerate(j["lesions"]) if float(l["confidence"]) >= lesion_thr]
    if strategy == "legacy":
        # 旧主流程：先按 FDI 保首个框（YOLO 输出按 conf 降序），再 assign_all 旧配对
        seen = {}
        for t in teeth:
            if t.tooth_id not in seen:
                seen[t.tooth_id] = t
        teeth = sorted(seen.values(), key=lambda t: (int(t.tooth_id[0]), int(t.tooth_id[1])))
        assign_all(lesions, teeth, pcfg)
    elif strategy == "guarded":
        localize(lesions, teeth, j["width"], "guarded", pcfg)
    elif strategy in ("side", "mirror"):
        teeth = select_teeth(teeth, j["width"], strategy)
        assign_all(lesions, teeth, pcfg)
    else:
        raise ValueError(strategy)
    return lesions


def match_image(gt, lesions):
    """返回 matched: {gt_row: lesion_index}（最大化匹配数，其次总 IoU）。"""
    if len(gt) == 0 or len(lesions) == 0:
        return {}
    W = np.zeros((len(gt), len(lesions)))
    M = 1000.0
    for a in range(len(gt)):
        gb = (gt.loc[a, "bbox_x"], gt.loc[a, "bbox_y"],
              gt.loc[a, "bbox_x"] + gt.loc[a, "bbox_w"], gt.loc[a, "bbox_y"] + gt.loc[a, "bbox_h"])
        for b, l in enumerate(lesions):
            v = iou(gb, l.bbox)
            if v >= 0.5:
                W[a, b] = M + v
    ri, ci = linear_sum_assignment(-W)
    return {int(a): int(b) for a, b in zip(ri, ci) if W[a, b] > 0}


def evaluate(raw, gt, pcfg, strategy, tooth_thr, lesion_thr):
    rows = []
    for iid, j in raw.items():
        g = gt.get(iid)
        if g is None:
            continue
        lesions = make_items(j, pcfg, strategy, tooth_thr, lesion_thr)
        matched = match_image(g, lesions)
        loc = len(matched)
        cls = joint = fdi_ok = fdi_wrong = fdi_none = 0
        for a, b in matched.items():
            l = lesions[b]
            cc = _norm_cat(l.category) == g.loc[a, "diagnosis"]
            gt_fdi = str(int(g.loc[a, "fdi"]))
            fc = l.tooth_id == gt_fdi
            cls += cc
            joint += cc and fc
            if l.tooth_id is None:
                fdi_none += 1
            elif fc:
                fdi_ok += 1
            else:
                fdi_wrong += 1
        assigned = sum(1 for l in lesions if l.tooth_id is not None)
        matched_pred = {b for b in matched.values() if lesions[b].tooth_id is not None}
        aun = assigned - len(matched_pred)
        rows.append(dict(image_id=iid, n_gt=len(g), n_pred=len(lesions), loc=loc, cls=cls,
                         joint=joint, fdi_ok=fdi_ok, fdi_wrong=fdi_wrong, fdi_none=fdi_none,
                         assigned=assigned, assigned_unmatched=aun))
    return pd.DataFrame(rows)


def boot_ci(df_a, df_b, n=5000, seed=2026):
    """按图配对 bootstrap：df_a 与 df_b 均含 image_id,joint,n_gt。返回 delta_pp 的 95% CI。"""
    ids = sorted(set(df_a.image_id) | set(df_b.image_id))
    A = df_a.set_index("image_id").reindex(ids).fillna(0)
    B = df_b.set_index("image_id").reindex(ids).fillna(0)
    base_den = A["n_gt"].sum() or 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n, len(ids)))
    deltas = (A["joint"].to_numpy()[idx].sum(1) - B["joint"].to_numpy()[idx].sum(1)) / base_den * 100
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--out", default=None, help="输出目录（默认 results/verification_fdi_localization）")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)

    ann, split_ids, gt = load_split_gt(args.split)
    n_den = int(sum(len(g) for g in gt.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.infer or not (OUT / f"raw_{args.split}.jsonl").exists():
        infer_raw(split_ids, split=args.split, imgsz=args.imgsz, device=args.device, weights=args.weights)
    raw = load_raw(args.split)
    pcfg = yaml.safe_load((ROOT / "config/perturb.yaml").read_text(encoding="utf-8")).get("pairing", {})

    configs = [
        ("legacy", "旧配对", 0.25, 0.25, "legacy"),
        ("guarded", "标准", 0.25, 0.25, "guarded"),
        ("side", "只筛侧别", 0.25, 0.25, "side"),
        ("mirror", "镜像补充", 0.25, 0.25, "mirror"),
        ("expanded", "扩展", 0.05, 0.25, "guarded"),
        ("conservative", "保守", 0.05, 0.45, "guarded"),
    ]
    summary, details = [], {}
    legacy_df_025 = None
    for key, label, tthr, lthr, strat in configs:
        df = evaluate(raw, gt, pcfg, strat, tthr, lthr)
        details[key] = df
        s = df[["n_pred", "loc", "cls", "joint", "assigned", "assigned_unmatched",
                "fdi_ok", "fdi_wrong", "fdi_none"]].sum().to_dict()
        row = dict(strategy=key, label=label, tooth_thr=tthr, lesion_thr=lthr,
                   n_pred=int(s["n_pred"]), loc=int(s["loc"]), cls=int(s["cls"]), joint=int(s["joint"]),
                   joint_rate=round(100 * s["joint"] / n_den, 2),
                   assigned=int(s["assigned"]), assigned_unmatched=int(s["assigned_unmatched"]),
                   fdi_ok=int(s["fdi_ok"]), fdi_wrong=int(s["fdi_wrong"]), fdi_none=int(s["fdi_none"]))
        assert abs(s["fdi_ok"] + s["fdi_wrong"] + s["fdi_none"] - s["loc"]) < 1
        if key == "legacy":
            legacy_df_025 = df
        summary.append(row)
        print(row)
    # bootstrap vs 同病灶阈值 0.25 的 legacy
    for row in summary:
        if row["strategy"] in ("legacy", "side", "mirror"):
            row["delta_pp_vs_legacy"] = 0.0
            row["ci95_lo"] = row["ci95_hi"] = 0.0
            continue
        key = row["strategy"]
        lo, hi = boot_ci(details[key], legacy_df_025, n=args.bootstrap)
        delta = row["joint_rate"] - summary[0]["joint_rate"]
        row["delta_pp_vs_legacy"] = round(delta, 2)
        row["ci95_lo"], row["ci95_hi"] = round(lo, 2), round(hi, 2)
    summ = pd.DataFrame(summary)
    summ.to_csv(OUT / f"{args.split}_summary.csv", index=False, encoding="utf-8-sig")

    # 病种分层（与组员表口径一致：分母=该病种全部源标注；joint=定位+类别+FDI 同时正确）
    by_diag = []
    for key in ("legacy", "guarded", "expanded"):
        for diag in ("caries", "deep_caries", "impacted_tooth", "periapical_lesion"):
            n_gt = joint = loc = cls = 0
            for iid, j in raw.items():
                g = gt.get(iid)
                if g is None or len(g) == 0:
                    continue
                n_gt += int((g["diagnosis"] == diag).sum())
                tooth_thr = 0.25 if key != "expanded" else 0.05
                lesions = make_items(j, pcfg, "guarded" if key != "legacy" else "legacy",
                                     tooth_thr, 0.25)
                matched = match_image(g, lesions)
                for a, b in matched.items():
                    if g.loc[a, "diagnosis"] == diag:
                        loc += 1
                        cc = _norm_cat(lesions[b].category) == diag
                        cls += cc
                        joint += cc and lesions[b].tooth_id == str(int(g.loc[a, "fdi"]))
            by_diag.append(dict(strategy=key, diagnosis=diag, n_gt=n_gt, loc=loc, cls=cls, joint=joint))
    pd.DataFrame(by_diag).to_csv(OUT / f"{args.split}_by_diagnosis.csv", index=False, encoding="utf-8-sig")

    # 逐图明细
    with pd.ExcelWriter(OUT / f"per_strategy_rows_{args.split}.xlsx") as xw:
        for k, df in details.items():
            df.to_excel(xw, sheet_name=k[:31], index=False)

    # 与组员 md 的对照
    report = {
        "note": "独立复核：使用本地 YOLOv8n 权重 CPU/FP32/imgsz=1024/conf>=0.05 重新推理，缓存去重前原始候选；"
                f"协议与《牙位定位优化实验.md》一致（IoU>=0.50 最大一对一匹配；分母=该 split 全部源疾病标注 {n_den}）",
        "split": args.split,
        "n_gt": n_den,
        "n_images": len(raw),
        "summary": summary,
    }
    (OUT / f"{args.split}_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
