"""H2 串行链：等 test 批次结束 → 跑 train 批次（2 分片）→ yolo_conf → analyze_h2。

为什么用链而不是人盯着：H2 两个批次共约 2000 行推理，按本机 ~17 行/分约 2 小时。
链式执行避免"等 test 完再手动起 train"的空档，也让失败点留下日志。

用法（后台）：
    .venv\\Scripts\\python.exe tools\\run_h2_chain.py
产物：
    results/phase3/h2_chain.log       全链日志
    results/phase3/h2_train_full/     训练批次
    results/phase3/stats_h2/          分析产物
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "results" / "phase3" / "h2_chain.log"


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def running_batches(tag: str) -> int:
    """统计命令行里含 tag 的 python 进程数（Windows: wmic 已废弃，用 tasklist+psutil 不可靠）。"""
    try:
        import psutil  # type: ignore

        n = 0
        for p in psutil.process_iter(["name", "cmdline"]):
            if (p.info["name"] or "").lower().startswith("python"):
                cmd = " ".join(p.info["cmdline"] or [])
                if tag in cmd:
                    n += 1
        return n
    except Exception:
        return -1


def wait_idle(tag: str, timeout_h: float = 4.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_h * 3600:
        n = running_batches(tag)
        if n == 0:
            return True
        if n < 0:  # psutil 不可用：退化为固定等待
            log("psutil 不可用，无法精确等待；按 90 分钟固定等待")
            time.sleep(5400)
            return True
        time.sleep(30)
    return False


def run(cmd: list[str], log_name: str) -> int:
    with (LOG.parent / log_name).open("a", encoding="utf-8") as f:
        log(f"$ {' '.join(str(c) for c in cmd)}")
        return subprocess.call([str(c) for c in cmd], cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)


def main() -> int:
    log("=== H2 chain start ===")
    log("等待 test 批次结束…")
    wait_idle("config_h2_test")
    log("test 批次进程已退出")

    rows = sum(1 for f in (ROOT / "results/phase3/h2_test_full/vlm_output").glob("*.jsonl")
               for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
    log(f"test 批次行数 {rows}")

    log("启动 train 批次（2 分片）…")
    procs = []
    for shard in (0, 1):
        f = (LOG.parent / f"h2_train_shard{shard}.log").open("a", encoding="utf-8")
        procs.append(subprocess.Popen(
            [str(PY), "code/pipeline/batch_phase2.py", "--config", "code/pipeline/config_h2_train.json",
             "--shard", f"{shard}/2"],
            cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT))
    log(f"train 分片 PID {[p.pid for p in procs]}")
    for p in procs:
        log(f"shard 退出码 {p.wait()}")

    log("跑 yolo_conf（真实检测器置信度）…")
    rc = run([PY, "tools/yolo_conf.py", "--batch",
              str(ROOT / "results/phase3/h2_test_full"), str(ROOT / "results/phase3/h2_train_full")],
             "yolo_conf_h2.log")
    log(f"yolo_conf exit {rc}")

    log("跑 analyze_h2 …")
    rc = run([PY, "tools/analyze_h2.py",
              "--test", "results/phase3/h2_test_full", "--train", "results/phase3/h2_train_full"],
             "analyze_h2.log")
    log(f"analyze_h2 exit {rc}")

    (LOG.parent / "H2_chain_done.txt").write_text(
        f"finished {datetime.now():%Y-%m-%d %H:%M:%S}\n", encoding="utf-8")
    log("=== H2 chain done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
