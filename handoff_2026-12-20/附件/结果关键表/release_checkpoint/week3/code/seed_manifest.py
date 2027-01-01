"""生成第三周实验的"种子清单"：固定随机种子 + 输入文件哈希，供复现与审计。

输出：results/phase3/seed_manifest.json

内容：
- seed（全局随机种子，2026）
- files：{相对路径: {sha256, bytes}}，覆盖划分、样本清单、配置、提示词模板、schema
- counts：划分/清单规模（与文档里的数字对账）
- env：python/关键包版本

用法：
    .venv\\Scripts\\python.exe tools\\seed_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase3" / "seed_manifest.json"
SEED = 2026

FILES = [
    "data/dentex/splits/split.json",
    "data/dentex/splits/split_meta.json",
    "data/final/list_h1.csv",
    "data/final/list_h2_test.csv",
    "data/final/list_h2_train.csv",
    "code/pipeline/config_h1.json",
    "code/pipeline/config_h2_test.json",
    "code/pipeline/config_h2_train.json",
    "config/schema_v2.json",
    "code/vlm/prompt.py",
    "code/vlm/postprocess.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = {}
    for rel in FILES:
        p = ROOT / rel
        if p.exists():
            files[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
        else:
            files[rel] = {"missing": True}

    counts = {}
    split = ROOT / "data/dentex/splits/split.json"
    if split.exists():
        d = json.loads(split.read_text(encoding="utf-8"))
        counts["split"] = {k: (len(v) if isinstance(v, list) else v) for k, v in d.items()}
    import csv

    for name in ("list_h1", "list_h2_test", "list_h2_train"):
        p = ROOT / "data/final" / f"{name}.csv"
        if p.exists():
            rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
            counts[name] = {
                "images": len(rows),
                "units_cap": sum(int(r.get("n_units_used", 0) or 0) for r in rows),
                "split": sorted({r.get("split", "") for r in rows}),
            }

    env = {"python": platform.python_version(), "executable": sys.executable}
    for mod in ("torch", "transformers", "ultralytics", "bitsandbytes", "pandas"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception as exc:  # noqa: BLE001
            env[mod] = f"missing ({exc.__class__.__name__})"

    payload = {"seed": SEED, "files": files, "counts": counts, "env": env,
               "note": "固定种子 2026；文件哈希用于确认第二/三周实验用的是同一份输入。"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[seed] seed={SEED} files={len(files)} -> {OUT.relative_to(ROOT)}")
    for k, v in counts.items():
        print(f"[seed] {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
