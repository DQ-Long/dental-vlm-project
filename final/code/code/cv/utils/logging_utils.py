"""运行日志与异常样本清单（错误不静默：全部落 jsonl）。"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# 固定时区偏移（Asia/Shanghai, UTC+8），避免机器时区差异导致产物不同
TZ_OFFSET_HOURS = 8


def now_iso() -> str:
    """本地（UTC+8）带偏移的时间戳，固定格式，便于产物对比。"""
    from datetime import timedelta

    tz = timezone(timedelta(hours=TZ_OFFSET_HOURS))
    return datetime.now(tz).strftime("%Y-%m-%dT%H:%M:%S%z")


def get_logger(name: str, logfile: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if logfile:
        p = Path(logfile)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(p, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class ErrorSink:
    """异常样本清单：每行一个 JSON，字段固定，便于后续统计。"""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []

    def add(self, stage: str, reason: str, **extra) -> None:
        rec = {"stage": stage, "reason": str(reason)}
        rec.update({k: v for k, v in extra.items() if v is not None})
        self.items.append(rec)

    def extend(self, stage: str, rows: list[dict]) -> None:
        for r in rows:
            self.add(stage, r.get("reason", ""), **{k: v for k, v in r.items() if k != "reason"})

    def flush(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            for r in self.items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)
