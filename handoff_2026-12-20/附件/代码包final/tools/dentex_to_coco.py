"""把 A 同学解析好的 DENTEX 表（data/parsed/*.csv）转成本项目检测器可吃的 COCO。

DENTEX 的标注是"牙位级整牙框 + 该牙的疾病标签"，没有独立的病灶框。
为了让 B 的流水线（需要 牙位框 + 病灶框）能跑真实数据，这里对每个有效标注**同时**输出两条：
    1) category = FDI 两位数码  -> 牙位框
    2) category = 疾病名         -> 病灶框（与牙位框同坐标）
这等价于"把整牙框既当作牙位框又当作病灶框"，与 A 在报告里的口径一致（牙位级整牙框），
但**不能**用来论证病灶级别的定位精度 —— 输出里必须标 backend=gt。

用法：
    python tools/dentex_to_coco.py --parsed "<A>/data/parsed" --out data/dentex \\
        --split test --periapical-only --limit 30
    python detect.py --data data/dentex --format coco --backend gt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

DISEASE_SUBSET = "quadrant_enumeration_disease"
CATS_FDI = [f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)]
CATS_LESION = ["caries", "deep_caries", "impacted_tooth", "periapical_lesion"]


def read_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f)]


def truthy(v: str | None) -> bool:
    return str(v).strip().lower() in {"true", "1", "yes", "y", "t"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_images(raw_root: Path, wanted: dict[str, str], dest: Path, errors: list[dict]) -> dict[str, str]:
    """把选中的图按 sha256 精确挑出来，硬链接（失败则复制）成 <image_id>.png。

    必须按 sha256 精确匹配：DENTEX 的 train_NNN 在 quadrant / quadrant_enumeration /
    unlabelled 等子集里是**不同**的图，同名不同内容，按文件名索引会张冠李戴。
    """
    dest.mkdir(parents=True, exist_ok=True)
    by_name: dict[str, list[Path]] = {}
    for p in raw_root.rglob("*.png"):
        by_name.setdefault(p.name, []).append(p)

    staged: dict[str, str] = {}
    for iid, want in wanted.items():
        target = dest / f"{iid}.png"
        if target.is_file() and sha256_of(target) == want:
            staged[iid] = str(target)
            continue
        hit = None
        for cand in by_name.get(f"{iid}.png", []):
            if sha256_of(cand) == want:
                hit = cand
                break
        if hit is None:
            errors.append({"image_id": iid, "reason": "raw 目录里找不到 sha256 匹配的文件"})
            continue
        if target.exists():
            target.unlink()
        try:
            os.link(hit, target)
        except OSError:
            shutil.copy2(hit, target)
        staged[iid] = str(target)
    return staged



def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DENTEX 解析表 -> COCO（牙位框 + 同坐标病灶框）")
    p.add_argument("--parsed", required=True, help="A 同学的 data/parsed 目录（含 images.csv / annotations.csv）")
    p.add_argument("--out", default="data/dentex", help="输出根目录（会写 annotations/、images/ 与 manifest.csv）")
    p.add_argument("--raw", default=None, help="DENTEX 原始目录（默认 <parsed>/../raw/dentex），用于按 sha256 精确取图")
    p.add_argument("--split-file", default=None, help="A 的 data/splits/split.json；缺省则从 parsed 同级的 splits/ 推断")
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p.add_argument("--periapical-only", action="store_true", help="只保留至少含 1 个根尖周病灶的图")
    p.add_argument("--limit", type=int, default=0, help="最多导出多少张图（0=不限）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    parsed = Path(args.parsed)
    out = Path(args.out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)

    split_file = Path(args.split_file) if args.split_file else parsed.parent / "splits" / "split.json"
    split_of: dict[str, str] = {}
    if split_file.is_file():
        sp = json.loads(split_file.read_text(encoding="utf-8"))
        for name, ids in sp.get("splits", {}).items():
            for iid in ids:
                split_of[str(iid)] = name
    else:
        print(f"[warn] 找不到 split.json（{split_file}），不做划分过滤")

    images = read_csv(parsed / "images.csv")
    anns = read_csv(parsed / "annotations.csv")

    by_image: dict[str, list[dict]] = {}
    for a in anns:
        if str(a.get("subset")) != DISEASE_SUBSET or not truthy(a.get("diagnosis_valid")):
            continue
        if not truthy(a.get("fdi_valid")):
            continue
        by_image.setdefault(str(a["image_id"]), []).append(a)

    meta = {str(r["image_id"]): r for r in images if str(r.get("subset")) == DISEASE_SUBSET}
    rows = []
    for iid, meta_row in meta.items():
        items = by_image.get(iid, [])
        if not items:
            continue
        rows.append({"image_id": iid, "meta": meta_row, "anns": items, "split": split_of.get(iid, "unknown")})
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if args.periapical_only:
        rows = [r for r in rows if any(a["diagnosis"] == "periapical_lesion" for a in r["anns"])]
    rows.sort(key=lambda r: r["image_id"])
    if args.limit:
        rows = rows[: args.limit]

    coco = {
        "info": {"description": "DENTEX quadrant_enumeration_disease -> COCO (tooth box == lesion box)", "split": args.split},
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CATS_FDI)]
        + [{"id": len(CATS_FDI) + i + 1, "name": c} for i, c in enumerate(CATS_LESION)],
        "images": [],
        "annotations": [],
    }
    cat_id = {c["name"]: c["id"] for c in coco["categories"]}
    ann_id = 0
    raw_root = Path(args.raw) if args.raw else parsed.parent / "raw" / "dentex"
    want = {r["image_id"]: str(r["meta"]["sha256"]) for r in rows}
    errors: list[dict] = []
    staged = stage_images(raw_root, want, out / "images", errors)
    if errors:
        print(f"[warn] {len(errors)} 张图未能按 sha256 精确取到，已从导出中剔除")
        rows = [r for r in rows if r["image_id"] in staged]

    manifest = []
    for idx, r in enumerate(rows, start=1):
        m = r["meta"]
        coco["images"].append(
            {
                "id": idx,
                "file_name": f"{r['image_id']}.png",
                "width": int(float(m["width"])),
                "height": int(float(m["height"])),
                "image_id": r["image_id"],
                "split": r["split"],
            }
        )
        for a in r["anns"]:
            box = [float(a["bbox_x"]), float(a["bbox_y"]), float(a["bbox_w"]), float(a["bbox_h"])]
            fdi, diag = str(a["fdi"]), str(a["diagnosis"])
            for name in (fdi, diag):
                if name not in cat_id:
                    print(f"[warn] 未知类别 {name}（{r['image_id']} box {a['box_id']}），跳过")
                    continue
                ann_id += 1
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": idx,
                        "category_id": cat_id[name],
                        "bbox": [round(v, 2) for v in box],
                        "area": round(box[2] * box[3], 2),
                        "iscrowd": 0,
                        "box_id": a["box_id"],
                    }
                )
        manifest.append(
            {
                "image_id": r["image_id"],
                "split": r["split"],
                "n_boxes": len(r["anns"]),
                "n_periapical": sum(1 for a in r["anns"] if a["diagnosis"] == "periapical_lesion"),
                "file_name": f"{r['image_id']}.png",
                "width": m["width"],
                "height": m["height"],
                "sha256": m["sha256"],
            }
        )

    target = out / "annotations" / f"dentex_{args.split}.json"
    target.write_text(json.dumps(coco, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]) if manifest else ["image_id"])
        w.writeheader()
        w.writerows(manifest)
    if errors:
        (out / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=1), encoding="utf-8")

    n_peri = sum(1 for r in manifest if r["n_periapical"] > 0)
    print(f"[coco] 图像 {len(coco['images'])} 张 / 框 {len(coco['annotations'])} 条（牙位框与病灶框各一半）")
    print(f"[coco] 含根尖周病灶的图 {n_peri} 张；split={args.split}；-> {target}")
    print(f"[coco] images -> {out / 'images'}（按 sha256 精确复制，避免同名不同图）")
    print(f"[coco] manifest -> {out / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
