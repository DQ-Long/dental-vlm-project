# -*- coding: utf-8 -*-
"""交接包清单：生成 SHA256/大小清单，并做 --check 校验。
用法：
  python tools/handoff_manifest.py            # 生成 handoff_2026-12-20/08_材料清单.csv
  python tools/handoff_manifest.py --check    # 校验清单与文件一致（忽略清单自身与 zip）
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# 从项目根运行（tools/…）时 ROOT 是项目根；从包内 附件/工具/… 运行时 ROOT 的父级就是包目录
PKG = ROOT.parent if ROOT.name == "附件" else ROOT / "handoff_2026-12-20"
MANIFEST = PKG / "08_材料清单.csv"

CATS = [
    ("00_", "总说明", "给下一个模型必读"),
    ("01_", "总说明", "工作图谱"),
    ("02_", "总说明", "工作进程核对与核验清单"),
    ("03_", "总说明", "下一步工作计划"),
    ("04_", "总说明", "方向性文件（研究定位与边界）"),
    ("05_", "初稿", "论文初稿（未定稿）"),
    ("06_", "初稿", "答辩PPT初稿（未定稿）"),
    ("07_", "总说明", "给新模型操作手册"),
    ("08_", "清单", "本材料清单"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(rel: str):
    name = rel.split("/")[0]
    for pref, cat, desc in CATS:
        if name.startswith(pref):
            return cat, desc
    if rel.startswith("附件/"):
        parts = rel.split("/")
        sub = parts[1] if len(parts) > 2 else parts[1]
        return sub, f"附件/{sub}"
    return "其他", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = sorted(p for p in PKG.rglob("*") if p.is_file() and p != MANIFEST)
    if args.check:
        if not MANIFEST.exists():
            print("缺少清单", MANIFEST)
            return 1
        rows = {r["相对路径"]: r for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig"))}
        bad = []
        for rel, r in rows.items():
            p = PKG / rel
            if not p.exists():
                bad.append((rel, "missing"))
                continue
            if sha256(p) != r["sha256"] or str(p.stat().st_size) != r["字节"]:
                bad.append((rel, "changed"))
        print(f"清单 {len(rows)} 条，问题 {len(bad)} 条")
        for b in bad[:20]:
            print("  !", b)
        return 1 if bad else 0
    with open(MANIFEST, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["相对路径", "类别", "字节", "sha256", "说明"])
        for p in files:
            rel = p.relative_to(PKG).as_posix()
            cat, desc = classify(rel)
            w.writerow([rel, cat, p.stat().st_size, sha256(p), desc])
    print(f"写入 {MANIFEST}（{len(files)} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
