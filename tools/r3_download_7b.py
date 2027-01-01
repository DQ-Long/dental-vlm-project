# -*- coding: utf-8 -*-
"""Download Qwen2.5-VL-7B-Instruct safetensors weights for R3 (resumable)."""
from pathlib import Path
import time
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "models" / "qwen2.5-vl-7b-instruct"
DST.mkdir(parents=True, exist_ok=True)
t0 = time.time()
snapshot_download(
    "Qwen/Qwen2.5-VL-7B-Instruct",
    local_dir=str(DST),
    allow_patterns=[
        "*.json", "*.txt", "*.safetensors", "*.model", "*.py",
    ],
    ignore_patterns=["*.bin", "*.pth", "*.gguf", "*.onnx", "*.h5", ".gitattributes"],
    max_workers=4,
)
print(f"download done in {time.time()-t0:.1f}s -> {DST}", flush=True)
