# -*- coding: utf-8 -*-
"""Download PerioXrays val2017 images and extract (resumable via HF cache)."""
from pathlib import Path
import time
import zipfile
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "data" / "perioxrays"
DST.mkdir(parents=True, exist_ok=True)
t0 = time.time()
z = hf_hub_download("XiaochengFang/PerioXrays", "val2017.zip", repo_type="dataset", local_dir=str(DST))
print("downloaded", z, f"{time.time()-t0:.1f}s", flush=True)
out = DST / "images" / "val2017"
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(z) as zf:
    zf.extractall(DST / "images")
print("extracted ->", DST / "images", flush=True)
print("files", len(list(out.glob("*"))), f"{time.time()-t0:.1f}s", flush=True)
