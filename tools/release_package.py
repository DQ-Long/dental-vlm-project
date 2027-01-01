"""3.4 发布包：把第三周的代码、配置、统计产物、报告打成一个可校验的 zip。

只打包「结论需要复现」的东西：
  code/    —— 本阶段用到的脚本（带 sha256 清单）
  configs/ —— 三个批次配置 + 接口 schema
  stats/   —— stats_h1 / stats_h2 / 检测评测 / 泄漏校验
  docs/    —— 三份阶段报告 + 计划
  env/     —— requirements.txt + 版本快照
不打包模型权重、图像、逐行推理日志（体积大、可重跑）。

用法：
    .venv\\Scripts\\python.exe tools/release_package.py [--tag week3]
产物：
    results/phase3/release/week3/…、results/phase3/release/week3_code_manifest.csv
    results/phase3/release/phase3_week3.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CODE = [
    "code/pipeline/batch_phase2.py",
    "code/pipeline/pipeline.py",
    "code/pipeline/config_h1.json",
    "code/pipeline/config_h2_test.json",
    "code/pipeline/config_h2_train.json",
    "code/pipeline/export_metadata.py",
    "code/common/metrics.py",
    "code/common/check_schema.py",
    "code/cv/detect.py",
    "code/cv/lesion_card.py",
    "code/cv/perturb_translate.py",
    "code/cv/perturb_scale.py",
    "code/cv/perturb_mislabel.py",
    "code/cv/utils/boundary.py",
    "code/cv/utils/geometry.py",
    "code/cv/utils/pairing.py",
    "config/schema_v2.json",
    "tools/analyze_h1.py",
    "tools/report_h1.py",
    "tools/analyze_h2.py",
    "tools/report_h2.py",
    "tools/eval_detector.py",
    "tools/yolo_conf.py",
    "tools/leakage_check_week3.py",
    "tools/dentex_to_yolo.py",
    "tools/audit_phase3.py",
    "tools/build_week3_inputs.py",
    "tools/make_phase3_lists.py",
    "tools/seed_manifest.py",
    "tools/run_h2_chain.py",
    "requirements.txt",
]

STATS = [
    "results/phase3/stats_h1",
    "results/phase3/stats_h2",
    "results/phase3/analysis",
    "results/phase3/leakage_report.md",
    "results/phase3/leakage_report.json",
    "results/phase3/seed_manifest.json",
    "results/phase3/perturbations_full/metadata/audit_3_1.json",
    "results/phase3/h2_test_full/metadata/audit_3_1.json",
]

DOCS = [
    "docs/PLAN_week3.md",
    "docs/PHASE3_3.1_扰动生产.md",
    "docs/PHASE3_3.2_H1报告.md",
    "docs/PHASE3_3.3_H2报告.md",
    "docs/PHASE3_3.4_系统评估.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="week3")
    ap.add_argument("--out", default="results/phase3/release")
    args = ap.parse_args(argv)
    out = ROOT / args.out
    dest = out / args.tag
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "code").mkdir(parents=True)
    (dest / "stats").mkdir()
    (dest / "docs").mkdir()
    (dest / "env").mkdir()

    manifest, missing = [], []
    for rel in CODE:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        tgt = dest / "code" / Path(rel).name
        shutil.copy2(src, tgt)
        manifest.append({"path": rel, "sha256": sha256(src), "bytes": src.stat().st_size})
    import pandas as pd

    pd.DataFrame(manifest).to_csv(out / f"{args.tag}_code_manifest.csv", index=False, encoding="utf-8-sig")

    for rel in STATS:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        tgt = dest / "stats" / Path(rel).name
        if src.is_dir():
            shutil.copytree(src, tgt)
        else:
            shutil.copy2(src, tgt)
    for rel in DOCS:
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, dest / "docs" / src.name)
        else:
            missing.append(rel)
    for rel in ("requirements.txt",):
        if (ROOT / rel).exists():
            shutil.copy2(ROOT / rel, dest / "env" / rel)
    snap = {"generated": datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0],
            "gpu": "RTX 5070 Laptop 8 GiB", "torch": "2.5.1+cu121", "transformers": "4.57.6",
            "bitsandbytes": "0.50.2", "ultralytics": "8.3.x", "model": "Qwen2.5-VL-3B-Instruct (NF4)"}
    (dest / "env" / "env_snapshot.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = [
        f"# 第三周发布包（{args.tag}）", "",
        f"生成：{snap['generated']}", "",
        "## 内容", "",
        "| 目录 | 内容 |", "|---|---|",
        "| `code/` | 跑出本周结果的脚本与配置（清单见 `../week3_code_manifest.csv`，含 sha256） |",
        "| `stats/` | H1/H2 统计产物、检测器评测、泄漏校验、随机种子清单 |",
        "| `docs/` | 3.1–3.4 四份阶段报告 + 周计划 |",
        "| `env/` | requirements 与版本快照 |", "",
        "## 复现三步", "",
        "```powershell",
        "pip install -r env/requirements.txt",
        "# 1) 两个机制/可靠度批次（各 2 分片）",
        ".venv\\Scripts\\python.exe code\\batch_phase2.py --config code\\config_h1.json --shard 0/2",
        ".venv\\Scripts\\python.exe code\\batch_phase2.py --config code\\config_h1.json --shard 1/2",
        "# 2) 分析（统计口径与报告一致）",
        ".venv\\Scripts\\python.exe code\\analyze_h1.py --run results/phase3/perturbations_full --out results/phase3/stats_h1",
        ".venv\\Scripts\\python.exe code\\analyze_h2.py --test results/phase3/h2_test_full --train results/phase3/h2_train_full",
        "```", "",
        "## 不打包", "",
        "模型权重（`models/`，7.3 GB）、原始图像（`data/`）、逐行推理日志（`*/vlm_output/`）：体积大且可由上述脚本重跑。",
        "", f"缺失（未生成或路径不同）：{missing if missing else '无'}",
    ]
    (dest / "README.md").write_text("\n".join(readme), encoding="utf-8")

    zpath = out / f"phase3_{args.tag}.zip"
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in dest.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(out))
    print(f"[release] {zpath}  ({zpath.stat().st_size / 1e6:.1f} MB)  缺失 {len(missing)} 项 {missing[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
