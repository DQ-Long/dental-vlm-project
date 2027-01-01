"""批次完整性核对：期望 (unit×arm) 任务 vs 实际输出行，逐项列出缺失/重复/异常状态。

用法：
    python tools/check_batch.py --batch results/phase3/h2_test_full
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

ARMS_DEFAULT = ["ctrl", "tr20", "tr30", "tr40", "tr50", "sc09", "sc10", "sc11", "mis_adj", "mis_gap"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    a = ap.parse_args()
    b = Path(a.batch)
    tasks = list(csv.DictReader(open(b / "inference_task_list.csv", encoding="utf-8-sig")))
    want = len(tasks)
    rows = [json.loads(l) for f in sorted((b / "vlm_output").glob("*.jsonl"))
            for l in open(f, encoding="utf-8") if l.strip()]
    cnt = collections.Counter(r["task_id"] for r in rows)
    dup = {k: v for k, v in cnt.items() if v > 1}
    got = set(cnt)
    missing = [t["task_id"] for t in tasks if t["task_id"] not in got]
    extra = sorted(got - {t["task_id"] for t in tasks})
    bad = collections.Counter()
    for r in rows:
        if not r.get("parse_ok"):
            bad["parse_fail"] += 1
        if r.get("status") != "ok":
            bad[f"status_{r.get('status')}"] += 1
    units = {t["task_id"].rsplit("__", 1)[0] for t in tasks}
    arms_have = sorted({t["arm"] for t in tasks})
    per_arm = collections.Counter(t["arm"] for t in tasks if t["task_id"] in got)
    print(f"[{b.name}] 任务 {want} / 行 {len(rows)} / 唯一 {len(got)} / 单元 {len(units)}")
    print(f"  重复 {len(dup)}  缺失 {len(missing)}  额外 {len(extra)}")
    print("  各臂: " + "  ".join(f"{k}={per_arm[k]}/{sum(1 for t in tasks if t['arm']==k)}" for k in arms_have))
    if bad:
        print("  异常: " + "  ".join(f"{k}={v}" for k, v in bad.items()))
    if missing:
        print("  缺失样例: " + ", ".join(missing[:10]))
    if dup:
        print("  重复样例: " + ", ".join(f"{k}×{v}" for k, v in list(dup.items())[:5]))
    ok = not missing and not dup and not bad
    print("  结论:", "完整 ✅" if ok else "不完整 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
