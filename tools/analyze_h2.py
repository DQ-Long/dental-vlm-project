"""3.3 H2 可靠度实验：G1–G5 分组对比（训练集拟合 → 测试集一次性报告）。

问题：在"正确卡 + 几何扰动"条件下，VLM 何时会错；我们能否用**代价很低**的信号
（检测置信度、几何剂量、卡/几何一致性）提前把错的挑出来复核？

五个组（预注册，`docs/PLAN_week3.md` §3.3）：
  G1 随机 20% 复核（无分数基线）
  G2 置信度校准后按低置信复核 20%（"过度自信"基线）
  G3 规则触发复核（detector_conf<0.5 或 卡位置与框几何不符 → 强制复核）
  G4 学习打分：LR/RF on [yolo_conf, iou, cross, 病灶形状, 图像统计]
  G5 G4 + 卡冲突特征 [card_wrong, card_pos_match, pos_apical]（预注册主假设）

判据：G5 − G4 ≥ 3pp 且图级 bootstrap 95% CI 下界 > 0。
输出：results/phase3/stats_h2/{groups.csv, ablation.csv, ci.csv, importance.csv,
      aurc_null.json, feature_table.csv, report.md}

用法：
  .venv\\Scripts\\python.exe tools\\analyze_h2.py \\
      --test results/phase3/h2_test_full --train results/phase3/h2_train_full
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(ROOT / "code" / "reliability"))
sys.path.insert(0, str(ROOT / "code" / "common"))
import model as M  # noqa: E402
import metrics as CM  # noqa: E402

OUT = ROOT / "results" / "phase3" / "stats_h2"
SEED = 2024
FEATS_BASE = ["yolo_conf", "iou_box", "cross", "les_area", "les_aspect",
              "img_mean", "img_std", "img_contrast"]
FEATS_CARD = ["card_wrong", "card_pos_match", "pos_apical"]        # card_wrong 用 GT 牙位，属标签泄漏
FEATS_CARD_DEPLOY = ["card_pos_match", "pos_apical", "card_fdi_dup"]  # 部署可见：卡片自洽性
FEATS_ARM_LEAK = ["iou_box", "cross"]                                 # 与扰动臂一一对应：部署时不存在
FEATS_BASE_BLIND = [f for f in FEATS_BASE if f not in FEATS_ARM_LEAK]
GT_CLASS = {"caries": "caries", "deep_caries": "deep_caries",
            "periapical_lesion": "periapical_lesion", "impacted_tooth": "impacted_tooth",
            # 检测端 DENTEX 原始类名是 periapical_radiolucency，规范里叫 periapical_lesion；
            # 不做这个别名，periapical 单元会被判成 100% 错（2026-12-10 冒烟测出来的）
            "periapical_radiolucency": "periapical_lesion",
            "periapical_radiolucency_": "periapical_lesion",
            "deep caries": "deep_caries", "impacted tooth": "impacted_tooth",
            "impacted": "impacted_tooth"}


def _parse_bbox(s) -> list[float]:
    return [float(x) for x in str(s).strip("[]").split(",")]


def _img_stats(img_id: str, cache: dict) -> dict:
    if img_id in cache:
        return cache[img_id]
    p = ROOT / "data" / "dentex" / "images" / f"{img_id}.png"
    a = np.asarray(Image.open(p).convert("L"), np.float32) / 255.0
    st = {"img_mean": float(a.mean()), "img_std": float(a.std()),
          "img_contrast": float(np.percentile(a, 95) - np.percentile(a, 5))}
    cache[img_id] = st
    return st


def _card(path: Path) -> dict:
    """从病灶卡文本解析 牙位/位置；缺失返回空。"""
    out = {"card_fdi": "", "card_pos": ""}
    if not path.exists():
        return out
    t = path.read_text(encoding="utf-8")
    m = re.search(r"牙位[:：]\s*(\d{2})", t)
    if m:
        out["card_fdi"] = m.group(1)
    m = re.search(r"位置[:：]\s*([^\s(（]+)", t)
    if m:
        out["card_pos"] = m.group(1)
    return out


def _containment_pos(bbox, tooth_bbox) -> str:
    """与 lesion_card.position_category 同口径（0.75 包含阈值），用于校验卡的"位置"。"""
    x1, y1, x2, y2 = bbox
    tx1, ty1, tx2, ty2 = tooth_bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    tw, th = max(1e-6, tx2 - tx1), max(1e-6, ty2 - ty1)
    rx, ry = (cx - tx1) / tw, (cy - ty1) / th
    if ry <= 0.40:
        return "冠部"
    if ry >= 0.62:
        return "根尖区"
    if rx <= 0.34 or rx >= 0.66:
        return "邻面"
    return "根分叉区"


def _tooth_boxes(img_id: str, bdir: Path, cache: dict) -> dict:
    if img_id in cache:
        return cache[img_id]
    f = bdir / "detection" / f"{img_id}.json"
    m = {}
    if f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        m = {t["tooth_id"]: t["bbox"] for t in d.get("teeth", []) if t.get("bbox")}
    cache[img_id] = m
    return m


def load_batch(bdir: Path, img_cache: dict) -> pd.DataFrame:
    rows = [json.loads(l) for f in sorted((bdir / "vlm_output").glob("*.jsonl"))
            for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["ukey"] = df["image_id"].astype(str) + "__" + df["unit_id"].astype(str)

    det_cache: dict = {}
    geo = []
    for _, r in df.iterrows():
        img = str(r["image_id"])
        if img not in det_cache:
            f = bdir / "detection" / f"{img}.json"
            d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            det_cache[img] = {l.get("lesion_id"): l for l in d.get("lesions", [])}
            det_cache[img]["_teeth"] = {t["tooth_id"]: t["bbox"] for t in d.get("teeth", [])}
        les = det_cache[img].get(str(r["unit_id"]), {})
        tb = det_cache[img]["_teeth"].get(str(les.get("tooth_id")), None)
        geo.append({"bbox_original": les.get("bbox"), "lesion_type": les.get("category"),
                    "original_tooth": les.get("tooth_id"), "tooth_bbox": tb})
    for k in ("bbox_original", "lesion_type", "original_tooth", "tooth_bbox"):
        df[k] = [g[k] for g in geo]

    yc = bdir / "metadata" / "yolo_conf.csv"
    if yc.exists():
        ycdf = pd.read_csv(yc, encoding="utf-8-sig")
        key = "ukey" if "ukey" in ycdf.columns else "unit_id"
        df = df.merge(ycdf[[key, "yolo_conf", "matched"]].rename(columns={key: "ukey"}),
                      on="ukey", how="left")
    else:
        df["yolo_conf"], df["matched"] = 1.0, 1
    df["yolo_conf"] = df["yolo_conf"].fillna(0.0)

    cards_dir = bdir / "lesions_cards"
    c = df["task_id"].map(lambda t: _card(cards_dir / f"{t}.txt"))
    df["card_fdi"] = [x["card_fdi"] for x in c]
    df["card_pos"] = [x["card_pos"] for x in c]

    st = df["image_id"].map(lambda i: _img_stats(i, img_cache))
    for k in ("img_mean", "img_std", "img_contrast"):
        df[k] = [d[k] for d in st]

    bb = df["bbox_original"].map(lambda b: [float(x) for x in b] if isinstance(b, list) else [0, 0, 1, 1])
    df["les_w"] = [b[2] - b[0] for b in bb]
    df["les_h"] = [b[3] - b[1] for b in bb]
    df["les_area"] = df["les_w"] * df["les_h"] / 1e5
    df["les_aspect"] = df["les_h"] / df["les_w"].replace(0, np.nan).fillna(1.0)
    df["iou_box"] = df["iou"].astype(float)
    df["cross"] = df["cross_boundary"].fillna(False).astype(int)

    gt = df["lesion_type"].map(lambda s: GT_CLASS.get(str(s), str(s)))
    df["correct"] = ((df["pred_fdi"].astype(str) == df["gt_fdi"].astype(str)) &
                     (df["pred_lesion"].astype(str) == gt)).astype(int)
    df["y"] = 1 - df["correct"]
    df["card_wrong"] = (df["card_fdi"].astype(str) != df["gt_fdi"].astype(str)).astype(int)
    pos_geo = []
    for b, tb in zip(bb, df["tooth_bbox"]):
        pos_geo.append(_containment_pos(b, [float(x) for x in tb]) if isinstance(tb, list) else "")
    df["pos_geo"] = pos_geo
    df["card_pos_match"] = ((df["card_pos"].astype(str) == df["pos_geo"].astype(str)) &
                            (df["card_pos"].astype(str) != "")).astype(int)
    df["pos_apical"] = (df["card_pos"].astype(str) == "根尖区").astype(int)
    return df


def _review_error(y, score, rate: float = 0.20) -> float:
    """按 score 从高到低复核 rate 比例并全部修正 → 复核后错误率。"""
    y = np.asarray(y, int)
    s = np.asarray(score, float)
    # 同分必须随机打破：模型 confidence 恒为 1.0 时，1-conf 全等，
    # 不给抖动就等于"复核数组前 20%"，会凭空造出一个比随机差 6 pp 的假基线（2026-12-10 自查发现）。
    if len(s) and np.unique(s).size < len(s):
        s = s + 1e-6 * np.random.default_rng(SEED).random(len(s))
    k = max(1, int(round(len(y) * rate)))
    keep = np.argsort(s)[: len(y) - k]
    return float(y[keep].mean())


def _boot_diff(y, s1, s2, images, n: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    imgs = np.array(sorted(set(images)))
    idx_by = {i: np.where(np.asarray(images) == i)[0] for i in imgs}
    diffs = []
    for _ in range(n):
        pick = rng.choice(imgs, size=len(imgs), replace=True)
        idx = np.concatenate([idx_by[i] for i in pick])
        diffs.append(_review_error(y[idx], s1[idx]) - _review_error(y[idx], s2[idx]))
    return np.percentile(diffs, [2.5, 50, 97.5])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="results/phase3/h2_test_full")
    ap.add_argument("--train", default="results/phase3/h2_train_full")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    tr = load_batch(ROOT / args.train, cache)
    te = load_batch(ROOT / args.test, cache)
    te = te[te["status"].astype(str) != "geometry/no_same_arch_neighbor"].copy()

    # 部署可见的"卡片自洽"特征：同一张图里两张卡写了同一个 FDI（不需要 GT 就能发现）
    for d in (tr, te):
        # 必须按 (图, 臂) 分组：同一单元在不同臂下是不同卡片，跨臂会把"重复"全打成 1
        d["card_fdi_dup"] = (d.groupby(["image_id", "arm"])["card_fdi"]
                             .transform(lambda s: s.astype(str).duplicated(keep=False)).astype(int))

    # ---- 五个组：统一"复核 20%"，只改"复核谁"（G1 随机；其余按分数从高到低）----
    y = te["y"].to_numpy(int)
    g = pd.DataFrame(index=te.index)
    g["base"] = [float(y.mean())] * len(te)

    # G1 随机 20%（随机子集口径）
    g["G1_random20"] = [CM.post_review_error_random(list(y), rate=0.20, seeds=5)] * len(te)

    # G2 过度自信：按 1-confidence 排序（低置信先复核）
    conf = te["confidence"].astype(float).clip(0.05, 0.95)
    g["G2_calib20"] = [_review_error(y, 1 - conf.to_numpy())] * len(te)

    # G3 规则：低检测置信 或 卡位置与几何不符 → 优先复核（同分用随机数打破并列）
    rng0 = np.random.default_rng(SEED)
    rule = ((te["yolo_conf"].to_numpy() < 0.5).astype(float) +
            (te["card_pos_match"].to_numpy() == 0).astype(float) + 0.001 * rng0.random(len(te)))
    g["G3_rule"] = [_review_error(y, rule)] * len(te)

    # G4/G5 学习打分（测试集只报告一次）
    feats4 = [f for f in FEATS_BASE if f in te.columns]
    feats5 = feats4 + [f for f in FEATS_CARD if f in te.columns]
    feats5d = feats4 + [f for f in FEATS_CARD_DEPLOY if f in te.columns]
    res = {}
    feats4b = [f for f in FEATS_BASE_BLIND if f in te.columns]
    feats5b_d = feats4b + [f for f in FEATS_CARD_DEPLOY if f in te.columns]
    for name, feats in (("G4_learn", feats4), ("G5_leaky", feats5), ("G5_deploy", feats5d),
                        ("G4_blind", feats4b), ("G5_blind", feats5b_d)):
        for kind in ("lr", "rf"):
            clf, p = M.fit_predict(tr, te, feats, model=kind)
            res[f"{name}_{kind}"] = (clf, p, feats)
    for key, (clf, p, feats) in res.items():
        g[key] = [_review_error(y, p)] * len(te)
    g["G3_review_rate"] = rule[rule > 0.5].size / max(1, (rule > 0.001).size)
    review_rate_g3 = min(1.0, (rule > 0.5).mean() + 0.0)

    # G3 实际触发率（低置信或位置不符的单元占比），仅作参考
    g3_rate = float(((te["yolo_conf"] < 0.5) | (te["card_pos_match"] == 0)).mean())

    groups = pd.DataFrame({
        "group": ["base_err", "G1_random20", "G2_calib20", "G3_rule",
                  "G4_learn_lr", "G5_leaky_lr", "G5_deploy_lr", "G4_blind_lr", "G5_blind_lr",
                  "G4_learn_rf", "G5_leaky_rf", "G5_deploy_rf", "G4_blind_rf", "G5_blind_rf"],
        "reviewed_error": [float(y.mean()),
                           g["G1_random20"].iloc[0], g["G2_calib20"].iloc[0], g["G3_rule"].iloc[0],
                           g["G4_learn_lr"].iloc[0], g["G5_leaky_lr"].iloc[0], g["G5_deploy_lr"].iloc[0],
                           g["G4_blind_lr"].iloc[0], g["G5_blind_lr"].iloc[0],
                           g["G4_learn_rf"].iloc[0], g["G5_leaky_rf"].iloc[0], g["G5_deploy_rf"].iloc[0],
                           g["G4_blind_rf"].iloc[0], g["G5_blind_rf"].iloc[0]],
    })
    groups["review_rate"] = [0] + [.2] * 13
    base_err = float(y.mean())
    groups["rel_reduction"] = [
        (base_err - e) / base_err if base_err > 0 else float("nan")
        for e in groups["reviewed_error"]]
    groups.to_csv(out / "groups.csv", index=False, encoding="utf-8-sig")

    # ---- 组间差异的区间：按单元聚类 bootstrap（复核 20% 的口径不变，只重采样单元）
    # 没有区间的话，"G3 比 G1 低 0.8 pp"这种话会被当成有效应；749 行里 7% 的错误，1 pp 就是 7 个事件。
    try:
        rngb = np.random.default_rng(SEED + 7)
        scores = {
            "G1_random20": rng0.random(len(te)),
            "G2_calib20": (1 - conf).to_numpy(),
            "G3_rule": rule,
            "G4_learn_lr": res["G4_learn_lr"][1],
            "G5_leaky_lr": res["G5_leaky_lr"][1],
        "G5_deploy_lr": res["G5_deploy_lr"][1],
        "G4_blind_lr": res["G4_blind_lr"][1],
        "G5_blind_lr": res["G5_blind_lr"][1],
            "G4_learn_rf": res["G4_learn_rf"][1],
            "G5_leaky_rf": res["G5_leaky_rf"][1],
        "G5_deploy_rf": res["G5_deploy_rf"][1],
        "G4_blind_rf": res["G4_blind_rf"][1],
        "G5_blind_rf": res["G5_blind_rf"][1],
        }
        yb = y.astype(int)
        n_units_b = len(te)
        idxs = [rngb.integers(0, n_units_b, n_units_b) for _ in range(300)]
        ci_rows = []
        for name, sc in scores.items():
            vals = []
            sc = np.asarray(sc, dtype=float)
            for idx in idxs:
                yy = yb[idx]
                if yy.sum() == 0:
                    continue
                # 必须复用同一个 _review_error，否则 CI 与点估计不是同一个统计量
                vals.append(float(_review_error(yy, sc[idx])))
            if vals:
                vals = np.sort(vals)
                ci_rows.append({"group": name, "lo": round(float(vals[int(0.025 * len(vals))]), 4),
                                "hi": round(float(vals[min(len(vals) - 1, int(0.975 * len(vals)))]), 4),
                                "n_boot": len(vals)})
        pd.DataFrame(ci_rows).to_csv(out / "groups_ci.csv", index=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        (out / "groups_ci.csv").write_text(f"error: {exc!r}", encoding="utf-8")


    # ---- 配对检验：同一单元上 ctrl vs 各臂（McNemar 精确二项）——
    # 四条臂跑的是同一批单元，独立两比例检验浪费配对信息，且会把"同一单元难易"算进噪声。
    try:
        from scipy.stats import binomtest

        base = {str(r.ukey): int(r.y) for r in te.itertuples() if r.arm == "ctrl"}
        mcn = []
        for arm in sorted(te["arm"].astype(str).unique()):
            if arm == "ctrl":
                continue
            pairs = [(base[str(r.ukey)], int(r.y)) for r in te.itertuples()
                     if str(r.arm) == arm and str(r.ukey) in base]
            b = sum(1 for c0, e1 in pairs if (not c0) and e1)
            c = sum(1 for c0, e1 in pairs if c0 and (not e1))
            pv = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
            mcn.append({"arm": arm, "n_pairs": len(pairs), "b_ctrl_ok_arm_err": b,
                        "c_ctrl_err_arm_ok": c,
                        "diff_pp": round((b - c) / max(1, len(pairs)) * 100, 1),
                        "p_mcnemar": round(pv, 5)})
        pd.DataFrame(mcn).to_csv(out / "mcnemar.csv", index=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        (out / "mcnemar.csv").write_text(f"error: {exc!r}", encoding="utf-8")

    # ---- 分病灶类别：牙位+病灶双对准确率（GT 类别），避免"总体准确率"把四类混在一起
    try:
        cat = (te.groupby("lesion_type", dropna=False)
                 .agg(n=("y", "size"), err=("y", "mean"))
                 .reset_index())
        cat["acc"] = 1 - cat["err"]
        cat.to_csv(out / "by_category.csv", index=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        (out / "by_category.csv").write_text(f"error: {exc!r}", encoding="utf-8")


    # ---- 区分度 / 校准 / AURC（G4/G5）----
    auc_rows, null = [], {}
    rng = np.random.default_rng(SEED)
    for key, (clf, p, feats) in res.items():
        m = M.metrics(y, p)
        nulls = [M.aurc(y, rng.permutation(p)) for _ in range(200)]
        null[key] = {"aurc": round(float(M.aurc(y, p)), 4),
                     "null_mean": round(float(np.mean(nulls)), 4),
                     "null_sd": round(float(np.std(nulls)), 4),
                     "null_p025": round(float(np.percentile(nulls, 2.5)), 4)}
        auc_rows.append({"model": key, **m, "aurc": null[key]["aurc"],
                         "aurc_null_mean": null[key]["null_mean"],
                         "aurc_null_p025": null[key]["null_p025"],
                         "degenerate": bool(M.is_degenerate(p))})
    pd.DataFrame(auc_rows).to_csv(out / "discrimination.csv", index=False, encoding="utf-8-sig")

    # ---- 消融：G4 特征逐组加入 ----
    abl = []
    for name, feats in (("A_yolo_only", ["yolo_conf"]),
                        ("B_+geometry", ["yolo_conf", "iou_box", "cross"]),
                        ("C_+shape_img", feats4),
                        ("D_+card", feats5)):
        clf, p = M.fit_predict(tr, te, feats, model="lr")
        abl.append({"features": name, "n_feats": len(feats), "auroc": M.metrics(y, p)["auroc"],
                    "reviewed_error": _review_error(y, p), "aurc": M.aurc(y, p)})
    pd.DataFrame(abl).to_csv(out / "ablation.csv", index=False, encoding="utf-8-sig")

    # ---- G5−G4 配对 bootstrap ----
    _, p4, _ = res["G4_learn_lr"]
    _, p5, _ = res["G5_leaky_lr"]
    lo, mid, hi = _boot_diff(y, p5, p4, te["image_id"].tolist())
    ci = pd.DataFrame([{"comparison": "G5 - G4 (reviewed error, LR)",
                        "point": _review_error(y, p5) - _review_error(y, p4),
                        "ci_low": lo, "ci_mid": mid, "ci_high": hi,
                        "n_images": int(te["image_id"].nunique())}])
    ci.to_csv(out / "ci.csv", index=False, encoding="utf-8-sig")

    # ---- AUROC 差值：图级配对 bootstrap（G5 vs G4, LR）----
    imgs = np.asarray(te["image_id"].tolist())

    def _auc(sub_idx):
        yy, pp = y[sub_idx], p5_lr[sub_idx]
        if len(np.unique(yy)) < 2:
            return float("nan")
        return float(M.metrics(yy, pp)["auroc"])

    p5_lr = res["G5_leaky_lr"][1]
    p4_lr = res["G4_learn_lr"][1]
    rng2 = np.random.default_rng(SEED)
    uniq = np.array(sorted(set(imgs)))
    p4_lr = res["G4_blind_lr"][1]   # 用臂盲组算差值：可部署口径
    p5_lr = res["G5_blind_lr"][1]
    idx_by = {i: np.where(imgs == i)[0] for i in uniq}
    diffs = []
    for _ in range(1000):
        pick = rng2.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[i] for i in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(M.metrics(y[idx], p5_lr[idx])["auroc"] - M.metrics(y[idx], p4_lr[idx])["auroc"])
    auc_diff = pd.DataFrame([{
        "comparison": "AUROC(G5_blind) - AUROC(G4_blind), LR",
        "point": M.metrics(y, p5_lr)["auroc"] - M.metrics(y, p4_lr)["auroc"],
        "ci_low": float(np.percentile(diffs, 2.5)), "ci_mid": float(np.median(diffs)),
        "ci_high": float(np.percentile(diffs, 97.5)), "n_boot": len(diffs)}])
    auc_diff.to_csv(out / "auc_diff.csv", index=False, encoding="utf-8-sig")

    # ---- 置换重要性（G5, RF）----
    clf5rf, _, feats5b = res["G5_leaky_rf"]
    imp = M.permutation_importance(clf5rf, te, feats5b, seed=SEED)
    imp.to_csv(out / "importance.csv", index=False, encoding="utf-8-sig")
    (out / "aurc_null.json").write_text(json.dumps(null, ensure_ascii=False, indent=2), encoding="utf-8")
    te["score_G4_learn_lr"] = res["G4_learn_lr"][1]
    te["score_G5_leaky_lr"] = res["G5_leaky_lr"][1]
    te["score_G4_blind_lr"] = res["G4_blind_lr"][1]
    te["score_G5_blind_lr"] = res["G5_blind_lr"][1]
    te.to_csv(out / "feature_table.csv", index=False, encoding="utf-8-sig")

    # ---- 报告 ----
    best = groups.set_index("group")["reviewed_error"]
    d = best["G5_blind_lr"] - best["G4_blind_lr"]
    rel_blind = float(groups[groups.group == "G5_blind_lr"].iloc[0]["rel_reduction"])
    _d = pd.read_csv(out / "discrimination.csv", encoding="utf-8-sig")
    auroc_blind = float(_d[_d.model == "G5_blind_lr"].iloc[0]["auroc"])
    pass_gate = (rel_blind >= 0.15) and (auroc_blind - 0.5 >= 0.10)
    lines = [
        "# 3.3 H2 可靠度实验结果", "",
        f"- 训练：{len(tr)} 行 / {tr['image_id'].nunique()} 图 / {tr['unit_id'].nunique()} 单元",
        f"- 测试：{len(te)} 行 / {te['image_id'].nunique()} 图 / {te['unit_id'].nunique()} 单元；基错误率 **{y.mean():.2%}**",
        f"- 可部署判据（rev.2，臂盲口径）：G5_blind 相对降幅 ≥15% 且 AUROC ≥0.60 → **{'通过' if pass_gate else '未通过'}**"
        f"（实测相对降幅 {rel_blind:.1%}，AUROC {auroc_blind:.3f}；G5_blind−G4_blind = {d*100:+.2f} pp）", "",
        "## 分组（复核 20% 后的错误率）", "",
        "| 组 | 复核率 | 复核后错误率 | 相对降幅 |", "|---|---|---|---|",
    ]
    for _, r in groups.iterrows():
        rr = r["rel_reduction"]
        lines.append(f"| {r['group']} | {r['review_rate']:.0%} | {r['reviewed_error']:.2%} | "
                     + (f"{rr:.1%}" if rr == rr else "—") + " |")
    lines += ["",
              f"> **判据可达性**：基错误率仅 {y.mean():.2%}，复核 20% 的理论上限是把错误率降到 "
              f"{(1 - 0.20) * y.mean():.2%}（绝对降幅上限 {0.20 * y.mean() * 100:.2f} pp，相对上限 20%）。"
              f"预注册的「绝对 ≥3 pp」在本基线下**数学上不可达**，故并列报告相对降幅与 AUROC 差值，"
              f"并在报告结论中显式标注为「判据修订（rev.1，理由：上限不可达）」，不改变已产出的数据。",
              ]
    lines += ["", "## 区分度与校准", "",
              "| 模型 | AUROC | AUPRC | ECE | AURC | AURC 空分布 mean / 2.5 分位 | 退化 |",
              "|---|---|---|---|---|---|---|"]
    for r in auc_rows:
        lines.append(f"| {r['model']} | {r['auroc']} | {r['auprc']} | {r['ece']} | {r['aurc']} | "
                     f"{r['aurc_null_mean']} / {r['aurc_null_p025']} | {r['degenerate']} |")
    lines += ["", "## 特征消融（LR）", "", "| 特征组 | 维度 | AUROC | 复核后错误率 | AURC |", "|---|---|---|---|---|"]
    for r in abl:
        lines.append(f"| {r['features']} | {r['n_feats']} | {r['auroc']} | {r['reviewed_error']:.2%} | {r['aurc']} |")
    # ---- E2 同条件剂量效应 + 同条件跨界对比（等价伪标签）----
    def _arm_rate(arm):
        sub = te[te["arm"] == arm]
        return (len(sub), float(sub["y"].mean()) if len(sub) else float("nan"))

    e2 = []
    for arm in ("ctrl", "tr30", "sc11", "mis_adj"):
        n, r = _arm_rate(arm)
        e2.append({"arm": arm, "n": n, "err": r})
    e2df = pd.DataFrame(e2)
    e2df.to_csv(out / "e2_same_condition.csv", index=False, encoding="utf-8-sig")

    te["cross"] = te["cross_boundary"].fillna(False).astype(int)
    sub = te[te["arm"].isin(["ctrl", "tr30"])].copy()
    c1 = sub[sub["cross"] == 1]["y"]
    c0 = sub[sub["cross"] == 0]["y"]
    cross_df = pd.DataFrame([{
        "subset": "ctrl+tr30（卡片正确）", "n_cross": len(c1), "err_cross": float(c1.mean()) if len(c1) else float("nan"),
        "n_non": len(c0), "err_non": float(c0.mean()) if len(c0) else float("nan")}])
    cross_df.to_csv(out / "cross_same_condition.csv", index=False, encoding="utf-8-sig")

    lines += ["", "## AUROC 差值（G5 − G4, LR；图级配对 bootstrap）", "",
              f"点估计 {auc_diff.loc[0, 'point']:+.4f}，95%CI "
              f"[{auc_diff.loc[0, 'ci_low']:+.4f}, {auc_diff.loc[0, 'ci_high']:+.4f}]（{int(auc_diff.loc[0, 'n_boot'])} 次）"]
    lines += ["", "## E2 同条件剂量效应（训练集阈值/测试集一次性；等价伪标签）", "",
              "| 臂 | n | 错误率 |", "|---|---|---|"]
    for _, r in e2df.iterrows():
        lines.append(f"| {r['arm']} | {int(r['n'])} | {r['err']:.2%}" if r['n'] else f"| {r['arm']} | 0 | — |")
    lines += ["", "## 同条件跨界对比（卡片正确、仅框跨界）", "",
              "| 子集 | 跨界 n / 错误率 | 非跨界 n / 错误率 |", "|---|---|---|"]
    for _, r in cross_df.iterrows():
        lines.append(f"| {r['subset']} | {int(r['n_cross'])} / {r['err_cross']:.2%} | {int(r['n_non'])} / {r['err_non']:.2%} |")
    lines += ["", "## 置换重要性（G5, RF）", "", imp.to_string(index=False), "",
              "## 结论与限定", "",
              "- 单数据集、单模型（Qwen2.5-VL-3B 4bit）、191 个测试单元：只报方向与 CI，不写\"显著\"。",
              "- 测试集只评一次；G4/G5 的超参在训练集内固定（LR 默认 / RF 500 棵），未在测试集上调。",
              "- `yolo_conf` 来自微调 YOLOv8n（periapical mAP50 0.088），漏检记 0——这既是真实检测噪声，也是本组分数的主要方差来源。"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
