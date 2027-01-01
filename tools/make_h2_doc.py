"""把 H2 报告拼成正式文档：preamble（手写，定义/指标）+ report.md（脚本生成，全部数字）。

用法：
    python tools/make_h2_doc.py --report results/phase3/stats_h2/report.md --out docs/PHASE3_3.3_H2报告.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default="results/phase3/stats_h2/report.md")
    ap.add_argument("--preamble", default="docs/_h2_preamble.md")
    ap.add_argument("--out", default="docs/PHASE3_3.3_H2报告.md")
    a = ap.parse_args()
    pre = (HERE / a.preamble).read_text(encoding="utf-8")
    body = (HERE / a.report).read_text(encoding="utf-8")
    # report.md 自带标题，去掉重复的一级标题；把它的 ## 降为 ###，避免与前言章节重号
    body = body.split("\n", 1)[1] if body.startswith("# ") else body
    body = "\n".join(("###" + ln[2:]) if ln.startswith("## ") else
                      ("####" + ln[3:]) if ln.startswith("### ") else ln
                      for ln in body.splitlines())
    body = "### 附录 A：report_h2.py 生成的原始报告（全部数字的唯一来源）\n\n" + body
    out = HERE / a.out
    out.write_text(pre + "\n" + body, encoding="utf-8")
    print(f"[h2doc] -> {out} ({len((pre + body).splitlines())} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
