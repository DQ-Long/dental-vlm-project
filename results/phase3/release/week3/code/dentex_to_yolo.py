"""DENTEX COCO → YOLO 数据集（第三周 E10：让检测置信度有方差）。

类目：32 个 FDI 牙位类（'11'…'48'，按数值排序）+ 4 个病灶类
      （caries / deep_caries / impacted_tooth / periapical_lesion），共 36 类。
划分：严格按 `data/source_a/splits/split.json` 的**图级**划分，不重新划分、不做增强。

产物：
    data/yolo_dentex/
        images/{train,val,test}/<stem>.png     # 硬链接，不占空间
        labels/{train,val,test}/<stem>.txt     # cx cy w h（归一化）
        data.yaml, classes.json
    tools/../results/phase3/yolo_dataset_report.json

用法：
    python tools/dentex_to_yolo.py
    python tools/dentex_to_yolo.py --link copy      # 跨卷时用
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FDI = [f"{q}{t}" for q in (1, 2, 3, 4) for t in range(1, 9)]     # 11..18,21..28,31..38,41..48
LESIONS = ["caries", "deep_caries", "impacted_tooth", "periapical_lesion"]
CLASSES = FDI + LESIONS                                          # 36 类
NAME2ID = {n: i for i, n in enumerate(CLASSES)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default="data/dentex/annotations/dentex_all.json")
    ap.add_argument("--images", default="data/dentex/images")
    ap.add_argument("--split", default="data/source_a/splits/split.json")
    ap.add_argument("--out", default="data/yolo_dentex")
    ap.add_argument("--link", choices=["hardlink", "copy", "none"], default="hardlink")
    args = ap.parse_args(argv)

    coco = json.loads((ROOT / args.coco).read_text(encoding="utf-8"))
    splits = json.loads((ROOT / args.split).read_text(encoding="utf-8"))["splits"]
    stem2split = {s: set(v) for s, v in splits.items()}

    out = ROOT / args.out
    for sub in ("images", "labels"):
        for s in ("train", "val", "test"):
            (out / sub / s).mkdir(parents=True, exist_ok=True)

    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    img_meta = {im["id"]: im for im in coco["images"]}
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)

    stats = collections.Counter()
    missing_labels = []
    n_boxes = 0
    for iid, im in img_meta.items():
        stem = im["image_id"]
        split = None
        for s, ids in stem2split.items():
            if stem in ids:
                split = s
                break
        if split is None:                     # 27 张"不可用"图不在划分里
            stats["skip_no_split"] += 1
            continue
        src = ROOT / args.images / im["file_name"]
        if not src.is_file():
            stats["skip_no_image"] += 1
            continue
        dst_img = out / "images" / split / f"{stem}.png"
        if not dst_img.exists():
            if args.link == "hardlink":
                try:
                    os.link(src, dst_img)
                except OSError:
                    shutil.copy2(src, dst_img)
            elif args.link == "copy":
                shutil.copy2(src, dst_img)

        W, H = float(im["width"]), float(im["height"])
        lines = []
        for a in by_img.get(iid, []):
            name = cat_name[a["category_id"]]
            cid = NAME2ID.get(name)
            if cid is None:
                stats[f"skip_class_{name}"] += 1
                continue
            x, y, w, h = [float(v) for v in a["bbox"]]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                stats["skip_tiny"] += 1
                continue
            lines.append(f"{cid} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                         f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            n_boxes += 1
        if not lines:
            missing_labels.append(stem)
            (out / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")
            continue
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[f"ok_{split}"] += 1

    yaml_text = (
        f"path: {out.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASSES)}\n"
        "names:\n" + "".join(f"  {i}: '{n}'\n" for i, n in enumerate(CLASSES))
    )
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "classes.json").write_text(json.dumps({"classes": CLASSES, "name2id": NAME2ID},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")

    rep = {"images": dict(stats), "boxes": n_boxes, "classes": len(CLASSES),
           "empty_label_images": len(missing_labels), "empty_sample": missing_labels[:10]}
    rp = ROOT / "results" / "phase3" / "yolo_dataset_report.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[yolo-ds] 图 {dict(stats)} / 框 {n_boxes} / 类 {len(CLASSES)} / 空标签 {len(missing_labels)}")
    print(f"[yolo-ds] -> {out}  (data.yaml / classes.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
