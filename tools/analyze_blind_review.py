"""双盲阅片回收后的分析：阅片者 vs GT + 阅片者间一致性 + 组内一致性 + 与系统比对。

输入：一位或两位阅片者填好的评价表（xlsx/csv，每组一个文件也可多文件），列名与空白表一致。
输出：results/phase3/blind_review/analysis/
  - agreement.json / agreement.md   （与 GT 的一致率/敏感度/特异度/Kappa、两人一致率、重复图组内一致率）
  - reader_vs_gt.csv                （逐图：GT / 阅片者 / 是否判对 / 把握度）
  - system_vs_reader.csv            （逐图：系统牙位 vs 阅片者牙位、是否命中、把握度）
  - summary.md                      （可直接贴进论文/汇报的结论段）

系统侧"答案"取 _key/mapping.csv 的 GT牙位（= 自动流水线实际使用的牙位来源）。

用法：
  python tools/analyze_blind_review.py --r1 阅片者_组1.xlsx 阅片者_组2.xlsx 阅片者_组3.xlsx
  python tools/analyze_blind_review.py --r1 阅片者_A.xlsx --r2 阅片者_B_组1.xlsx 阅片者_B_组2.xlsx 阅片者_B_组3.xlsx
  （--r1 / --r2 都可给多个文件；同序号以先出现的为准并提示重复）
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "phase3" / "blind_review"
KEY = BASE / "_key" / "mapping.csv"


def read_sheet(path: Path) -> dict[str, dict]:
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    else:
        wb = openpyxl.load_workbook(path, data_only=True)
        ws = wb.active
        head = [c.value for c in ws[1]]
        rows = []
        for r in ws.iter_rows(min_row=2, values_only=True):
            if not r or not r[0]:
                continue
            rows.append({head[i]: r[i] for i in range(len(head))})
    out = {}
    for r in rows:
        tag = str(r.get("序号") or "").strip()
        if not tag:
            continue
        out[tag] = dict(
            pos=str(r.get("有无根尖周透射影(有/无)") or "").strip(),
            fdi1=str(r.get("病灶1牙位(FDI)") or "").strip(),
            loc1=str(r.get("病灶1位置") or "").strip(),
            fdi2=str(r.get("病灶2牙位(FDI)") or "").strip(),
            loc2=str(r.get("病灶2位置") or "").strip(),
            conf=str(r.get("把握度(1-5)") or "").strip(),
            note=str(r.get("备注") or "").strip(),
        )
    return out


def read_many(paths: list[str]) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    dups = 0
    for p in paths:
        part = read_sheet(Path(p))
        for k, v in part.items():
            if k in merged:
                dups += 1
                print(f"[blind] 重复序号 {k}（{p}），保留先出现的")
                continue
            merged[k] = v
        print(f"[blind] +{len(part):3d} 条 <- {Path(p).name}")
    return merged


def norm_fdi(v: str) -> str:
    v = "".join(ch for ch in str(v) if ch.isdigit())
    return v.ljust(2, "0")[:2] if v else ""


def set_of(r: dict) -> set[str]:
    s = {norm_fdi(r["fdi1"]), norm_fdi(r["fdi2"])}
    return {x for x in s if x}


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r1", required=True, nargs="+", help="阅片者 1 的表（可多文件：三组三张）")
    ap.add_argument("--r2", nargs="+", help="阅片者 2 的表（可多文件）")
    ap.add_argument("--system-mapping", default=str(KEY))
    args = ap.parse_args()
    base_map = {r["序号"]: r for r in csv.DictReader(Path(args.system_mapping).open(encoding="utf-8-sig"))}

    r1 = read_many(args.r1)
    r2 = read_many(args.r2) if args.r2 else None
    out = BASE / "analysis"
    out.mkdir(exist_ok=True)

    items = sorted(set(base_map) & set(r1), key=lambda x: int(x[1:]))
    res: dict = {"n_sheets": len(items), "readers": {}}

    def summarize(sheet: dict):
        pos = [1 if v["pos"] == "有" else 0 for v in (sheet.get(t) for t in items) if v]
        confs = [int(v["conf"]) for v in (sheet.get(t) for t in items) if v and str(v["conf"]).isdigit()]
        n_pos = sum(pos)
        return dict(n=len(pos), n_positive=n_pos, pos_rate=round(n_pos / max(1, len(pos)), 4),
                    mean_conf=round(sum(confs) / len(confs), 2) if confs else None)

    def vs_gt(sheet: dict):
        """与 GT 比对：有无准确率、敏感度、特异度、牙位命中率、Kappa。"""
        tp = fp = tn = fn = 0
        fdi_n = fdi_hit = 0
        conf_ok, conf_bad = [], []
        rows = []
        for t in items:
            m = base_map[t]
            gt_pos = (m["是否阳性"] == "1")
            rd_pos = (sheet[t]["pos"] == "有")
            if gt_pos and rd_pos:
                tp += 1
            elif gt_pos and not rd_pos:
                fn += 1
            elif (not gt_pos) and rd_pos:
                fp += 1
            else:
                tn += 1
            gt = {x for x in (m["GT牙位"] or "").split("|") if x}
            rd = set_of(sheet[t])
            hit = None
            if gt_pos and gt:
                fdi_n += 1
                hit = bool(gt & rd)
                fdi_hit += 1 if hit else 0
            rows.append(dict(序号=t, image_id=m["image_id"], 是否阳性=("1" if gt_pos else "0"),
                             GT牙位="|".join(sorted(gt)), 阅片结论=sheet[t]["pos"],
                             阅片牙位="|".join(sorted(rd)),
                             有无判对=int(gt_pos == rd_pos),
                             牙位命中=("na" if hit is None else ("1" if hit else "0")),
                             把握度=sheet[t]["conf"], 备注=sheet[t]["note"]))
            c = str(sheet[t]["conf"])
            if c.isdigit():
                (conf_ok if gt_pos == rd_pos else conf_bad).append(int(c))
        n = max(1, len(items))
        rec = dict(n=len(items), accuracy=round((tp + tn) / n, 4), tp=tp, fn=fn, fp=fp, tn=tn,
                   sensitivity=round(tp / max(1, tp + fn), 4), specificity=round(tn / max(1, tn + fp), 4),
                   kappa=round(kappa([1 if base_map[t]["是否阳性"] == "1" else 0 for t in items],
                                     [1 if sheet[t]["pos"] == "有" else 0 for t in items]), 4),
                   fdi_hit_n=fdi_n, fdi_hit=round(fdi_hit / max(1, fdi_n), 4),
                   mean_conf_ok=round(sum(conf_ok) / len(conf_ok), 2) if conf_ok else None,
                   mean_conf_wrong=round(sum(conf_bad) / len(conf_bad), 2) if conf_bad else None)
        return rec, rows

    res["readers"]["R1"] = summarize(r1)
    if r2:
        res["readers"]["R2"] = summarize(r2)

    gt1, rows1 = vs_gt(r1)
    res["r1_vs_gt"] = gt1
    with (out / "reader_vs_gt.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows1[0].keys()))
        w.writeheader()
        w.writerows(rows1)

    # 1) 两人一致性（有无 + 牙位集合）
    if r2:
        common = [t for t in items if t in r2]
        a = [1 if r1[t]["pos"] == "有" else 0 for t in common]
        b = [1 if r2[t]["pos"] == "有" else 0 for t in common]
        pos_agree = sum(1 for x, y in zip(a, b) if x == y) / max(1, len(common))
        res["inter_rater"] = dict(n=len(common), pos_agreement=round(pos_agree, 4),
                                  pos_kappa=round(kappa(a, b), 4))
        both = [t for t in common if r1[t]["pos"] == "有" and r2[t]["pos"] == "有"]
        exact = sum(1 for t in both if set_of(r1[t]) == set_of(r2[t])) / max(1, len(both))
        res["inter_rater"].update(n_both_positive=len(both),
                                  fdi_exact_agreement=round(exact, 4))

    # 2) 组内一致性（重复图）
    by_img: dict[str, list[str]] = {}
    for t, m in base_map.items():
        by_img.setdefault(m["image_id"], []).append(t)
    intra = []
    for img, tags in by_img.items():
        if len(tags) < 2:
            continue
        orig = next((t for t in tags if base_map[t]["是否重复"] == "0"), None)
        t2 = next((t for t in tags if base_map[t]["是否重复"] == "1"), None)
        if not orig or not t2:
            continue
        same_pos = (r1[orig]["pos"] == r1[t2]["pos"]) if orig in r1 and t2 in r1 else None
        same_fdi = (set_of(r1[orig]) == set_of(r1[t2])) if orig in r1 and t2 in r1 else None
        intra.append(dict(image_id=img, orig=orig, repeat=t2, same_pos=same_pos, same_fdi=same_fdi))
    res["intra_rater"] = dict(
        n_pairs=len(intra),
        same_pos_rate=round(sum(1 for x in intra if x["same_pos"]) / max(1, len([x for x in intra if x["same_pos"] is not None])), 4) if intra else None,
        pairs=intra,
    )

    # 3) 系统 vs 阅片者（以 GT 牙位代表系统所用牙位）
    rows = []
    for t in items:
        m = base_map[t]
        gt = set(x for x in (m["GT牙位"] or "").split("|") if x)
        rd = set_of(r1[t])
        hit = ("1" if (gt and rd and gt & rd) else ("0" if gt else "na")) if m["是否阳性"] == "1" else "na"
        rows.append(dict(序号=t, 系统牙位="|".join(sorted(gt)), 阅片者牙位="|".join(sorted(rd)),
                         有无=m["是否阳性"], 阅片结论=r1[t]["pos"], 命中=hit,
                         把握度=r1[t]["conf"], 备注=r1[t]["note"]))
    with (out / "system_vs_reader.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    valid = [r for r in rows if r["命中"] in ("0", "1")]
    res["system_vs_reader"] = dict(n_scored=len(valid), n_hit=sum(1 for r in valid if r["命中"] == "1"),
                                   accuracy=round(sum(1 for r in valid if r["命中"] == "1") / max(1, len(valid)), 4))

    (out / "agreement.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 双盲阅片分析", ""]
    for k, v in res["readers"].items():
        md.append(f"- {k}: n={v['n']}, 阳性 {v['n_positive']} ({v['pos_rate']:.1%}), 平均把握度 {v['mean_conf']}")
    md.append(f"- R1 vs GT：有无准确率 {gt1['accuracy']:.1%}（TP {gt1['tp']} / FN {gt1['fn']} / FP {gt1['fp']} / TN {gt1['tn']}），"
              f"敏感度 {gt1['sensitivity']:.1%}，特异度 {gt1['specificity']:.1%}，Kappa {gt1['kappa']:.3f}；"
              f"阳性牙位命中 {gt1['fdi_hit']:.1%}（n={gt1['fdi_hit_n']}）")
    if "inter_rater" in res:
        ir = res["inter_rater"]
        md.append(f"- 阅片者间一致率 {ir['pos_agreement']:.1%}（Kappa {ir['pos_kappa']:.3f}），"
                  f"双阳性 {ir['n_both_positive']} 例中牙位完全一致 {ir['fdi_exact_agreement']:.1%}")
    if res["intra_rater"]["n_pairs"]:
        md.append(f"- 组内一致（{res['intra_rater']['n_pairs']} 对重复图）：有无一致 {res['intra_rater']['same_pos_rate']:.1%}")
    sr = res["system_vs_reader"]
    md.append(f"- 系统 vs 阅片者：{sr['n_scored']} 例可评，命中 {sr['n_hit']} ({sr['accuracy']:.1%})")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"[blind] -> {out}")


if __name__ == "__main__":
    main()
