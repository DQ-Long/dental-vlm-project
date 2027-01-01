# -*- coding: utf-8 -*-
"""把 results/phase3/r2_metrics.json 合并进 final/report/metrics.json 的 `r2` 键（保持旧键不变）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "phase3" / "r2_metrics.json"
DST = ROOT / "final" / "report" / "metrics.json"


def main() -> int:
    m = json.loads(DST.read_text(encoding="utf-8"))
    r2 = json.loads(SRC.read_text(encoding="utf-8"))
    m["r2"] = r2
    DST.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[merge] r2 merged into {DST} ({DST.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
