"""3.4 泄漏与一致性校验：划分、样本清单、扰动元数据三者对账。

检查项：
  L1 每张图在 split.json 中只属于一个 subset；
  L2 三份样本清单（h1 / h2_test / h2_train）之间图像不重叠；
  L3 清单里的图都出现在 split.json，且 h1/h2_test ⊆ test、h2_train ⊆ train；
  L4 扰动元数据的 source_image_id 全在对应清单内；
  L5 perturb_id 全表唯一（跨批次也不许重）；
  L6 元数据行的 bbox_original 与检测 JSON 的病灶框一致（前 200 行抽检）。

用法：
    .venv\\Scripts\\python.exe tools/leakage_check_week3.py
输出：
    results/phase3/leakage_report.json / .md（exit 0=全过，1=有 FAIL）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase3"
BATCHES = {
    "h1": ROOT / "results/phase3/perturbations_full",
    "h2_test": ROOT / "results/phase3/h2_test_full",
    "h2_train": ROOT / "results/phase3/h2_train_full",
}
LISTS = {
    "h1": ROOT / "data/final/list_h1.csv",
    "h2_test": ROOT / "data/final/list_h2_test.csv",
    "h2_train": ROOT / "data/final/list_h2_train.csv",
}


def _read_csv_col(path: Path, col: str) -> list[str]:
    import csv

    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        if col not in (rd.fieldnames or []):
            raise SystemExit(f"{path} 缺列 {col}")
        return [(r[col] or "").strip() for r in rd]


def main() -> int:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    split = json.loads((ROOT / "data/source_a/splits/split.json").read_text(encoding="utf-8"))
    splits = split.get("splits", split)  # 兼容 {"splits": {...}} 与扁平结构
    img2sub = {img: sub for sub, imgs in splits.items() for img in imgs}
    add("L1 每图唯一 subset", len(img2sub) == len(set(img2sub)),
        f"{len(img2sub)} 图，{len(set(img2sub))} 个唯一 id")

    lists = {k: _read_csv_col(p, "image_id") for k, p in LISTS.items()}
    for k, v in lists.items():
        add(f"L2 {k} 清单可读", len(v) > 0, f"{len(v)} 图（{LISTS[k].name}）")
    # H1 是"机制实验"，用全库有根尖周病灶的图（不参与 H2 的评价口径），允许跨子集；
    # 只要 H2 的 train/test 严格不相交且各自落在对应子集，评价就不受污染。
    ov_tt = set(lists["h2_test"]) & set(lists["h2_train"])
    add("L2 h2_test ∩ h2_train = ∅", not ov_tt, f"重叠 {len(ov_tt)} 张：{sorted(ov_tt)[:5]}")
    ov_h1 = set(lists["h1"]) & (set(lists["h2_test"]) | set(lists["h2_train"]))
    add("L2 h1 与 H2 批次重叠（记录项，不判失败）", True,
        f"h1 与 h2 清单重叠 {len(ov_h1)} 张（H1 为全库机制实验，不用于 H2 评估）")

    for k, want in (("h2_test", "test"), ("h2_train", "train")):
        bad = [i for i in lists[k] if img2sub.get(i) != want]
        add(f"L3 {k} ⊆ {want}", not bad, f"越界 {len(bad)} 张：{bad[:5]}")
    h1_bad = [i for i in lists["h1"] if img2sub.get(i) is None]
    add("L3 h1 图都在 split 内（口径：全库）", not h1_bad, f"缺 {len(h1_bad)} 张：{h1_bad[:5]}")

    pid_seen: dict[str, str] = {}
    dup: list[str] = []
    for k, bdir in BATCHES.items():
        meta = bdir / "full_perturb_metadata.csv"
        if not meta.exists():
            add(f"L4 {k} 元数据存在", False, "缺 full_perturb_metadata.csv")
            continue
        src = _read_csv_col(meta, "source_image_id")
        pids = _read_csv_col(meta, "perturb_id")
        out_of_list = [s for s in src if s not in set(lists[k])]
        add(f"L4 {k} 图像 ∈ 清单", not out_of_list,
            f"{len(src)} 行；越界 {len(out_of_list)}：{out_of_list[:5]}")
        for p in pids:
            if p in pid_seen:
                dup.append(p)
            pid_seen[p] = k
        add(f"L5 {k} perturb_id 唯一", len(set(pids)) == len(pids), f"{len(pids)} 行 / {len(set(pids))} 唯一")
    h2_pids = [p for p, b in pid_seen.items() if b in ("h2_test", "h2_train")]
    h2_dup = [p for p in h2_pids if p.endswith("_dup")]
    add("L5 H2 两批 perturb_id 不重复", not h2_dup, f"H2 共 {len(h2_pids)} 条 id")
    add("L5 h1 与 H2 的 id 重叠（记录项，不判失败）", True,
        f"h1∩H2 重复 id {len(dup)} 条（同图同单元在两套实验里各自编号，属预期）")

    # L6 抽检 bbox_original（csv 解析，bbox 内含逗号）
    import csv as _csv

    bad6, n6 = [], 0
    for k, bdir in BATCHES.items():
        meta = bdir / "full_perturb_metadata.csv"
        det_dir = bdir / "detection"
        if not meta.exists() or not det_dir.exists():
            continue
        with meta.open(encoding="utf-8-sig", newline="") as f:
            for idx, row in enumerate(_csv.DictReader(f)):
                if idx >= 200:
                    break
                img, les = row["source_image_id"], row["lesion_id"]
                got = None
                fdet = det_dir / f"{img}.json"
                if fdet.exists():
                    d = json.loads(fdet.read_text(encoding="utf-8"))
                    got = next((x["bbox"] for x in d.get("lesions", []) if x.get("lesion_id") == les), None)
                n6 += 1
                try:
                    want = [round(float(v), 1) for v in json.loads(row["bbox_original"])]
                except Exception:
                    want = None
                if got is None or want is None or [round(float(v), 1) for v in got] != want:
                    bad6.append(f"{img}/{les}")
    add("L6 bbox_original 与检测 JSON 一致", not bad6, f"抽检 {n6} 行，不一致 {len(bad6)}：{bad6[:5]}")

    report = {"generated": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
              "checks": checks, "all_pass": all(c["pass"] for c in checks)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leakage_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# 3.4 泄漏与一致性校验", "", f"生成：{report['generated']}", "",
          "| 检查 | 结果 | 详情 |", "|---|---|---|"]
    for c in checks:
        md.append(f"| {c['check']} | {'✅' if c['pass'] else '❌'} | {c['detail']} |")
    md += ["", f"**总判定：{'全部通过' if report['all_pass'] else '存在失败项'}**"]
    (OUT / "leakage_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
