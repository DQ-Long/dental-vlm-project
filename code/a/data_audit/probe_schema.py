# -*- coding: utf-8 -*-
"""
probe_schema.py —— 数据schema探测（下载后第一步运行）。

目的：
  不靠记忆/猜测，直接扫描 DENTEX 原始目录，打印真实目录结构、JSON 顶层类型、
  字段名、样本内容与类别映射，输出到 results/phase1/schema_probe.txt。
  后续 parse_annotations.py 依赖本探测结果确认字段。

用法：
  python probe_schema.py [--root D:/dental-vlm-project/data/raw/dentex]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from common import ROOT, RES_P1, ensure_dirs, load_json

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def scan(root: Path) -> dict:
    """按子目录统计图片/JSON，返回 {相对目录: {'images':n,'jsons':n,'files':[paths]}}"""
    result: dict = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        rel = str(p.relative_to(root).parent)
        d = result.setdefault(rel, {"images": 0, "jsons": 0, "images_f": [], "jsons_f": []})
        if ext in IMAGE_EXTS:
            d["images"] += 1
            d["images_f"].append(p)
        elif ext == ".json":
            d["jsons"] += 1
            d["jsons_f"].append(p)
    return result


def describe_json(path: Path, max_samples: int = 3) -> list:
    """返回一个 JSON 文件的结构描述行列表。"""
    lines = [f"  JSON: {path.name}"]
    try:
        data = load_json(path)
    except Exception as e:  # noqa: BLE001
        lines.append(f"    !! 解析失败: {e}")
        return lines

    if isinstance(data, list):
        lines.append(f"    顶层类型: list, 长度={len(data)}")
        for i, item in enumerate(data[:max_samples]):
            if isinstance(item, dict):
                lines.append(f"      [{i}] 字段: {sorted(item.keys())}")
                lines.append(f"          样例: {_mini(item)}")
            else:
                lines.append(f"      [{i}] 类型 {type(item).__name__}: {str(item)[:200]}")
    elif isinstance(data, dict):
        lines.append(f"    顶层类型: dict, 字段: {sorted(data.keys())}")
        for k in ("images", "annotations", "categories", "info"):
            if k in data:
                v = data[k]
                lines.append(f"    [{k}] 类型 {type(v).__name__}, 长度 {len(v) if hasattr(v,'__len__') else '-'}")
        if "annotations" in data and data["annotations"]:
            ann = data["annotations"][0]
            lines.append(f"     annotations[0] 字段: {sorted(ann.keys()) if isinstance(ann, dict) else type(ann).__name__}")
            lines.append(f"     样例: {_mini(ann)}")
        if "categories" in data and data["categories"]:
            cats = data["categories"]
            lines.append("     categories 样例（id -> name）:")
            for c in cats[:40]:
                if isinstance(c, dict):
                    lines.append(f"       id={c.get('id')}  name={c.get('name')!r}  supercategory={c.get('supercategory')}")
        if "images" in data and data["images"]:
            img = data["images"][0]
            lines.append(f"     images[0] 字段: {sorted(img.keys()) if isinstance(img, dict) else type(img).__name__}")
            lines.append(f"     样例: {_mini(img)}")
    else:
        lines.append(f"    顶层类型: {type(data).__name__}")
    return lines


def _mini(obj) -> str:
    if not isinstance(obj, dict):
        return str(obj)[:300]
    # 精简展示，避免 bbox 大列表刷屏
    show = {}
    for k, v in obj.items():
        if isinstance(v, list) and len(v) > 8:
            show[k] = f"[len={len(v)}] {v[:6]}..."
        else:
            show[k] = v
    return str(show)[:400]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "raw" / "dentex"))
    ap.add_argument("--sample", type=int, default=3, help="每个含JSON目录抽样展示的JSON文件数")
    args = ap.parse_args()

    root = Path(args.root)
    ensure_dirs()
    out = RES_P1 / "schema_probe.txt"
    if not root.exists():
        print(f"[错误] 找不到目录 {root}，请先下载并解压 DENTEX 数据。")
        sys.exit(2)

    lines: list = []
    lines.append("=" * 70)
    lines.append("DENTEX 数据 schema 探测报告")
    lines.append(f"根目录: {root}")
    lines.append("=" * 70)

    scan_result = scan(root)
    lines.append("\n[1] 目录与文件统计（图片/JSON）")
    total_img = total_json = 0
    for rel in sorted(scan_result):
        d = scan_result[rel]
        if d["images"] or d["jsons"]:
            total_img += d["images"]
            total_json += d["jsons"]
            lines.append(f"  {rel or '<root>'} : images={d['images']}, jsons={d['jsons']}")
    lines.append(f"  ---- 合计 images={total_img}, jsons={total_json}")

    lines.append("\n[2] JSON 结构抽样")
    for rel in sorted(scan_result):
        d = scan_result[rel]
        if not d["jsons_f"]:
            continue
        lines.append(f"\n  目录: {rel or '<root>'}  (共 {d['jsons']} 个JSON)")
        for jp in d["jsons_f"][: args.sample]:
            lines.extend(describe_json(jp))

    # 类别 id -> name 的一致性统计（若为COCO式 categories）
    lines.append("\n[3] 类别映射一致性（如存在 categories 字段）")
    cat_map: Counter = Counter()
    for rel in sorted(scan_result):
        for jp in scan_result[rel]["jsons_f"]:
            try:
                data = load_json(jp)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(data, dict) and isinstance(data.get("categories"), list):
                for c in data["categories"]:
                    if isinstance(c, dict):
                        cat_map[(c.get("id"), c.get("name"))] += 1
    if cat_map:
        for (cid, name), cnt in sorted(cat_map.items(), key=lambda x: (x[0][0] is None, x[0][0], str(x[0][1]))):
            lines.append(f"  id={cid!r} name={name!r} 出现次数={cnt}")
    else:
        lines.append("  （未发现 COCO 式 categories 字段，说明类别映射需在解析脚本中按约定或实测确定）")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[完成] 探测报告已写入 {out}")
    print("\n".join(lines[:120]))


if __name__ == "__main__":
    main()
