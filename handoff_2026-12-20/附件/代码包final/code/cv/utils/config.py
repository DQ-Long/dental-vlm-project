"""配置加载与运行期公共能力（路径解析、目录创建、随机种子、显存预检）。

所有路径均以 F:/dental-vlm-project 为根，禁止系统盘临时目录。
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

def find_project_root(start: Path) -> Path:
    """从任意层级向上找含 config/paths.yaml 的目录（代码搬到 code/ 下后仍能定位项目根）。"""
    for cand in [start, *start.parents]:
        if (cand / "config" / "paths.yaml").exists():
            return cand
    return start


ROOT = find_project_root(Path(__file__).resolve().parent)
DEFAULT_PATHS = ROOT / "config" / "paths.yaml"
DEFAULT_PERTURB = ROOT / "config" / "perturb.yaml"


def _abs(base: Path, value: str) -> str:
    p = Path(value)
    return str(p) if p.is_absolute() else str((base / value).resolve())


def load_paths(path: str | os.PathLike | None = None) -> SimpleNamespace:
    """读取 paths.yaml，返回带绝对路径的命名空间。"""
    cfg_path = Path(path) if path else DEFAULT_PATHS
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    root = Path(raw.get("root", ROOT))
    data = raw.get("data", {})
    out = raw.get("out", {})
    rt = raw.get("runtime", {})

    cfg = SimpleNamespace(
        root=str(root),
        config_path=str(cfg_path),
        data_root=_abs(root, data.get("root", "data")),
        images=_abs(root, data.get("images", "data/images")),
        annotations=_abs(root, data.get("annotations", "data/annotations")),
        labels=_abs(root, data.get("labels", "data/labels")),
        demo_root=_abs(root, data.get("demo_root", "data/demo")),
        out_base=_abs(root, out.get("base", "results/phase1/cv_output")),
        out_detection=_abs(root, out.get("detection", "results/phase1/cv_output/detection")),
        out_perturb=_abs(root, out.get("perturbations", "results/phase1/cv_output/perturbations")),
        out_cards=_abs(root, out.get("lesion_cards", "results/phase1/cv_output/lesion_cards")),
        out_logs=_abs(root, out.get("logs", "results/phase1/cv_output/logs")),
        weights_dir=_abs(root, raw.get("weights_dir", "weights")),
        device=rt.get("device", "cuda:0"),
        batch_size=int(rt.get("batch_size", 1)),
        imgsz=int(rt.get("imgsz", 1024)),
        half=bool(rt.get("half", True)),
        conf=float(rt.get("conf", 0.25)),
        iou=float(rt.get("iou", 0.7)),
        seed=int(rt.get("seed", 42)),
        max_det=int(rt.get("max_det", 300)),
        min_free_vram_gb=float(rt.get("min_free_vram_gb", 5.0)),
        imgsz_fallback=rt.get("imgsz_fallback", [1024, 896, 768]),
    )
    cfg.demo_images = os.path.join(cfg.demo_root, "images")
    cfg.demo_annotations = os.path.join(cfg.demo_root, "annotations")
    cfg.demo_labels = os.path.join(cfg.demo_root, "labels")
    return cfg


def load_perturb(path: str | os.PathLike | None = None) -> dict:
    """读取 perturb.yaml（扰动档位、配对阈值、可行性判定参数）。"""
    with open(Path(path) if path else DEFAULT_PERTURB, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def with_out_base(cfg: SimpleNamespace, base: str | os.PathLike) -> SimpleNamespace:
    """复制一份 cfg，把输出根目录替换为 base（子目录名保持不变，用于方案②等并列实验）。"""
    import copy

    b = Path(base).resolve()
    c = copy.copy(cfg)
    c.out_base = str(b)
    c.out_detection = str(b / "detection")
    c.out_perturb = str(b / "perturbations")
    c.out_cards = str(b / "lesion_cards")
    c.out_logs = str(b / "logs")
    return c


def ensure_dirs(cfg: SimpleNamespace, *extra: str) -> None:
    """强制输出目录规范：检测/扰动/病灶卡/日志。"""
    for d in (
        cfg.out_base,
        cfg.out_detection,
        cfg.out_perturb,
        cfg.out_cards,
        cfg.out_logs,
        *extra,
    ):
        Path(d).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    """固定随机种子；同一输入二次运行必须完全一致。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover - numpy 必然存在
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def vram_status(device: str = "cuda:0") -> dict:
    """返回 {available, total_gb, free_gb, device_name, capability}。"""
    info = {
        "available": False,
        "total_gb": 0.0,
        "free_gb": 0.0,
        "device_name": "cpu",
        "capability": None,
    }
    try:
        import torch
    except Exception:
        return info
    if not torch.cuda.is_available():
        return info
    try:
        idx = torch.device(device).index or 0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        info.update(
            available=True,
            total_gb=round(total_b / 1024**3, 2),
            free_gb=round(free_b / 1024**3, 2),
            device_name=torch.cuda.get_device_name(idx),
            capability=".".join(map(str, torch.cuda.get_device_capability(idx))),
        )
    except Exception as exc:  # pragma: no cover
        info["error"] = str(exc)
    return info


def check_vram(cfg: SimpleNamespace, verbose: bool = True) -> dict:
    """运行前强制校验：显存空闲门槛 + CUDA 可用性。不满足则给出可执行建议。"""
    st = vram_status(cfg.device)
    if verbose:
        print(
            f"[vram] device={st['device_name']} cap={st['capability']} "
            f"total={st['total_gb']}GB free={st['free_gb']}GB "
            f"threshold={cfg.min_free_vram_gb}GB"
        )
    if not st["available"]:
        print("[vram] WARN: CUDA 不可用，将回退 CPU（性能监测点 3 无法达标）")
        return st
    if st["free_gb"] < cfg.min_free_vram_gb:
        print(
            f"[vram] WARN: 空闲显存 {st['free_gb']}GB < 阈值 {cfg.min_free_vram_gb}GB；"
            "建议关闭占卡进程，或用 --imgsz 896 降档（禁止改模型结构）"
        )
    return st


def setup_stdout() -> None:
    """Windows 控制台中文输出。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def resolve_data(backend: str, cfg: SimpleNamespace, data_root: str | None = None) -> dict:
    """根据 --data 目录推断 images/annotations/labels 位置。

    data_root 结构约定：
        <data_root>/images/*.png
        <data_root>/annotations/*.json   (COCO)
        <data_root>/labels/*.txt + classes.txt (YOLO)
    """
    root = Path(data_root) if data_root else Path(cfg.data_root)
    return {
        "root": str(root),
        "images": str(root / "images"),
        "annotations": str(root / "annotations"),
        "labels": str(root / "labels"),
        "backend": backend,
    }
