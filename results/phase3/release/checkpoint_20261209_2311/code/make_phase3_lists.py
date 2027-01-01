"""第三周正式实验清单（3.1 的输入）。

三张清单，各管一件事：

| 文件 | 图 | 用途 | 单元口径 |
|---|---|---|---|
| `data/final/list_h1.csv` | 116 | H1 主分析（误差传播 + 边界效应）——**不需要训练/测试划分**，因为 H1 不训练任何模型 | 全部 `periapical_lesion` 框（158 个） |
| `data/final/list_h2_test.csv` | 107 | H2 模块的最终评价集（官方 test 划分，只用一次） | 全部病灶框，每图最多 2 个单元 |
| `data/final/list_h2_train.csv` | 160 | H2 模块的训练/验证侧（官方 train 划分里分层抽样） | 每图最多 2 个单元 |

为什么 H1 用全部 116 张、不切测试集：H1 检验的是"框位置跨过牙间分界线后答案是否变"，
是一组**配对测量**，没有模型训练、没有调参，不存在选择偏差；切分只会把 158 个单元砍成 28 个。
H2 要训练分类器，必须按图切分，且测试集只用一次。

用法：
    python tools/make_phase3_lists.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LESION_KEYS = {
    "caries": "caries", "deep_caries": "deep_caries",
    "impacted_tooth": "impacted_tooth", "periapical_lesion": "periapical_lesion",
    "periapical_radiolucency": "periapical_lesion", "periapical": "periapical_lesion",
}


def load_dataset(coco_path: Path, split_path: Path):
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    splits = json.loads(split_path.read_text(encoding="utf-8"))["splits"]
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    stem = {im["id"]: im["image_id"] for im in coco["images"]}
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        name = cat[a["category_id"]]
        by_img[stem[a["image_id"]]].append(name)
    split_of = {s: set(v) for s, v in splits.items()}
    return by_img, split_of


def write_list(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "subset", "n_units_total", "n_units_used", "diagnoses", "image_path", "split"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return sum(int(r["n_units_used"]) for r in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default="data/dentex/annotations/dentex_all.json")
    ap.add_argument("--split", default="data/source_a/splits/split.json")
    ap.add_argument("--images", default="data/dentex/images")
    ap.add_argument("--out", default="data/final")
    ap.add_argument("--cap-h2", type=int, default=2, help="H2 清单每图最多取几个单元")
    ap.add_argument("--n-h2-train", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    by_img, split_of = load_dataset(ROOT / args.coco, ROOT / args.split)
    out = ROOT / args.out
    rnd = random.Random(args.seed)

    def row(stem: str, subset: str, used: int) -> dict:
        names = [LESION_KEYS.get(n, n) for n in by_img[stem] if n in LESION_KEYS]
        return {
            "image_id": stem, "subset": subset,
            "n_units_total": len(names), "n_units_used": used,
            "diagnoses": "|".join(sorted(set(names))),
            "image_path": f"data/dentex/images/{stem}.png",
            "split": [s for s, ids in split_of.items() if stem in ids][0],
        }

    # ---- H1：所有含根尖周病灶的图，单元 = 根尖周框
    h1 = []
    for stem in sorted(by_img):
        n_peri = sum(1 for n in by_img[stem] if LESION_KEYS.get(n) == "periapical_lesion")
        if n_peri:
            h1.append(row(stem, "h1", n_peri))
    n_h1 = write_list(out / "list_h1.csv", h1)

    # ---- H2 test：官方 test 划分里所有含病灶的图
    h2t = []
    for stem in sorted(split_of.get("test", [])):
        names = [LESION_KEYS[n] for n in by_img.get(stem, []) if n in LESION_KEYS]
        if names:
            h2t.append(row(stem, "h2_test", min(len(names), args.cap_h2)))
    n_h2t = write_list(out / "list_h2_test.csv", h2t)

    # ---- H2 train：官方 train 划分里分层抽样（每类病灶至少覆盖）
    cand = []
    for stem in sorted(split_of.get("train", [])):
        names = [LESION_KEYS[n] for n in by_img.get(stem, []) if n in LESION_KEYS]
        if names:
            cand.append((stem, names))
    buckets = collections.defaultdict(list)
    for stem, names in cand:
        buckets[names[0]].append(stem)
    picked = []
    per_class = max(1, args.n_h2_train // max(1, len(buckets)))
    for cls in sorted(buckets):
        pool = buckets[cls][:]
        rnd.shuffle(pool)
        picked.extend(pool[:per_class])
    rest = [s for s, _ in cand if s not in set(picked)]
    rnd.shuffle(rest)
    picked = (picked + rest)[: args.n_h2_train]
    h2r = [row(s, "h2_train", min(len([n for n in by_img[s] if n in LESION_KEYS]), args.cap_h2))
           for s in sorted(picked)]
    n_h2r = write_list(out / "list_h2_train.csv", h2r)

    rep = {
        "h1": {"images": len(h1), "units": n_h1},
        "h2_test": {"images": len(h2t), "units": n_h2t},
        "h2_train": {"images": len(h2r), "units": n_h2r, "by_class": dict(collections.Counter(
            [LESION_KEYS[[n for n in by_img[s] if n in LESION_KEYS][0]] for s in picked]))},
        "seed": args.seed,
        "note": "H1 不切分（配对测量）；H2 严格按官方图级划分；同一张图的所有单元只属于一个子集",
    }
    (out / "lists_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[lists] H1 {len(h1)} 图 / {n_h1} 单元 -> {out/'list_h1.csv'}")
    print(f"[lists] H2-test {len(h2t)} 图 / {n_h2t} 单元")
    print(f"[lists] H2-train {len(h2r)} 图 / {n_h2r} 单元")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
