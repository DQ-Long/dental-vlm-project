"""检测后端抽象：yolo（真实推理）与 gt（oracle，直接用标注做检测结果）。

gt 后端存在的原因：仓库内既无 DENTEX 牙科权重也无数据集时，仍要验证
"检测 -> 配对 -> 病灶卡 -> 三类扰动 -> 元数据 -> 可行性表" 全链路是否正确。
凡使用 gt 后端产出的结果，报告首行标注 backend=gt，不可作为论文证据。
"""
from __future__ import annotations

import time
from typing import Any

from . import geometry as G
from .iodata import _classify
from .types import ImageRecord, Lesion, Tooth


class BaseDetector:
    name = "base"
    weights = "n/a"

    def detect(self, record: ImageRecord) -> tuple[list[Tooth], list[Lesion], dict[str, float]]:
        raise NotImplementedError

    def warmup(self) -> None:  # pragma: no cover - 可选
        return

    @property
    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "weights": self.weights, "imgsz": 0, "conf": 0.0, "iou": 0.0}


class GTDetector(BaseDetector):
    """oracle：把标注框直接当检测结果（置信度取标注自带 score，默认 1.0）。"""

    name = "gt"
    weights = "n/a"

    def __init__(self, imgsz: int = 0, conf: float = 0.0, iou: float = 0.0):
        self._imgsz, self._conf, self._iou = imgsz, conf, iou

    def detect(self, record: ImageRecord):
        t0 = time.perf_counter()
        teeth = [
            Tooth(tooth_id=t.tooth_id, bbox=t.bbox, confidence=t.confidence, source="gt")
            for t in record.teeth
        ]
        lesions = [
            Lesion(lesion_id=l.lesion_id, category=l.category, bbox=l.bbox, confidence=l.confidence, source="gt")
            for l in record.lesions
        ]
        dt = (time.perf_counter() - t0) * 1000.0
        return teeth, lesions, {"preprocess": 0.0, "inference": 0.0, "postprocess": dt}

    @property
    def info(self):
        return {"backend": self.name, "weights": "n/a", "imgsz": self._imgsz, "conf": self._conf, "iou": self._iou}


class YoloDetector(BaseDetector):
    """ultralytics YOLOv8 推理；类别名必须是 FDI 两位数或已知病灶别名。"""

    name = "yolo"

    def __init__(
        self,
        weights: str,
        device: str = "cuda:0",
        imgsz: int = 1024,
        conf: float = 0.25,
        iou: float = 0.7,
        half: bool = True,
        max_det: int = 300,
        imgsz_fallback: list[int] | None = None,
        root: str | None = None,
        dedupe_teeth: bool = True,
    ):
        from ultralytics import YOLO  # 延迟导入，gt 后端无需 ultralytics

        self.weights = str(weights)
        self.device = device
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.half = bool(half)
        self.max_det = int(max_det)
        self.imgsz_fallback = list(imgsz_fallback or [])
        # legacy 流程在推理端按 FDI 保首个牙框；guarded/side/mirror 需要去重前的原始候选
        self.dedupe_teeth = bool(dedupe_teeth)
        from pathlib import Path

        self.root = Path(root).resolve() if root else Path.cwd()
        self.model = YOLO(self.weights)
        self.names = {int(k): str(v) for k, v in (self.model.names or {}).items()}
        self.unknown_classes: dict[str, int] = {}

    def warmup(self) -> None:
        """预热一次，避免首图含 cuDNN 自动调优导致耗时虚高。"""
        import numpy as np

        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            self.model.predict(dummy, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               device=self.device, half=self.half, verbose=False)
        except Exception as exc:  # pragma: no cover
            print(f"[warmup] 预热失败（不影响主流程）: {exc}")

    def detect(self, record: ImageRecord):
        t0 = time.perf_counter()
        results = None
        last_exc: Exception | None = None
        from pathlib import Path

        img = Path(record.path)
        if not img.is_absolute():  # 检测 JSON 里存相对路径；推理前按项目根解析
            img = self.root / img
        for sz in [self.imgsz] + [s for s in self.imgsz_fallback if s < self.imgsz]:
            try:
                results = self.model.predict(
                    str(img),
                    imgsz=sz,
                    conf=self.conf,
                    iou=self.iou,
                    device=self.device,
                    half=self.half,
                    max_det=self.max_det,
                    verbose=False,
                )
                self.imgsz = sz
                break
            except Exception as exc:  # OOM 降档，不改模型结构
                msg = str(exc).lower()
                last_exc = exc
                if "invalid cuda" in msg or "no cuda" in msg or "not compiled with cuda" in msg:
                    raise RuntimeError(
                        f"设备不可用（device={self.device}）：{exc}\n"
                        "  提示：torch 是否为 CUDA 版？用 `python -c \"import torch;print(torch.cuda.is_available())\"` 检查；"
                        "CPU 机器请加 --device cpu。"
                    ) from exc
                if "out of memory" in msg or "cuda" in msg:
                    print(f"[oom] imgsz={sz} 失败，降档重试: {exc}")
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    continue
                raise
        if results is None:
            raise RuntimeError(f"推理失败（已尝试降档 {self.imgsz_fallback}）: {last_exc}")

        t1 = time.perf_counter()
        teeth: list[Tooth] = []
        lesions: list[Lesion] = []
        seen: set[str] = set()
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), cf, ci in zip(xyxy, confs, clss):
                cname = self.names.get(int(ci), str(ci))
                kind = _classify(cname)
                if kind is None:
                    self.unknown_classes[cname] = self.unknown_classes.get(cname, 0) + 1
                    continue
                bbox, _ = G.clip_bbox((float(x1), float(y1), float(x2), float(y2)), record.width, record.height)
                if kind[0] == "tooth":
                    if self.dedupe_teeth and kind[1] in seen:
                        continue
                    seen.add(kind[1])
                    teeth.append(Tooth(tooth_id=kind[1], bbox=bbox, confidence=float(cf), source="yolo"))
                else:
                    lesions.append(
                        Lesion(
                            lesion_id=f"L{len(lesions) + 1}",
                            category=kind[1],
                            bbox=bbox,
                            confidence=float(cf),
                            source="yolo",
                        )
                    )
        t2 = time.perf_counter()
        teeth.sort(key=lambda t: (int(t.tooth_id[0]), int(t.tooth_id[1])))
        return teeth, lesions, {
            "preprocess": (t1 - t0) * 1000.0 * 0.6,
            "inference": (t1 - t0) * 1000.0 * 0.4,
            "postprocess": (t2 - t1) * 1000.0,
        }

    @property
    def info(self):
        return {
            "backend": self.name,
            "weights": self.weights,
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
        }


def build_detector(kind: str, cfg, weights: str | None = None, dedupe_teeth: bool = True) -> BaseDetector:
    kind = (kind or "gt").lower()
    if kind == "gt":
        return GTDetector(imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou)
    if kind == "yolo":
        if not weights:
            raise ValueError("--backend yolo 需要 --weights 指定 .pt 权重")
        return YoloDetector(
            weights=weights,
            device=cfg.device,
            imgsz=cfg.imgsz,
            conf=cfg.conf,
            iou=cfg.iou,
            half=cfg.half,
            max_det=cfg.max_det,
            imgsz_fallback=cfg.imgsz_fallback,
            root=getattr(cfg, "root", None),
            dedupe_teeth=dedupe_teeth,
        )
    raise ValueError(f"未知后端: {kind}（可选 gt | yolo）")
