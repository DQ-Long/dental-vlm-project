from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "demo_portable"
ZIP = ROOT / "课堂演示_可运行包.zip"

if ZIP.exists():
    ZIP.unlink()
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(SRC.rglob("*")):
        if p.is_file():
            z.write(p, Path("demo_portable") / p.relative_to(SRC))
with zipfile.ZipFile(ZIP) as z:
    bad = z.testzip()
    print("entries:", len(z.namelist()), "| corrupt:", bad, "| MB:", round(ZIP.stat().st_size / 1e6, 2))
