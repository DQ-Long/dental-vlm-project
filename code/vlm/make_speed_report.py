"""把 `vlm_gate.py` 的三组 summary 汇总成《C 测速报告》(markdown)。

用法：
    .venv\\Scripts\\python.exe tools\\make_speed_report.py
    .venv\\Scripts\\python.exe tools\\make_speed_report.py --vlm-out results\\phase1\\vlm_output --out docs\\C_测速报告.md

输入：`<vlm-out>/B1|B2|B3_summary.json`（vlm_gate.py 产出）
输出：一份 markdown，含
  1. 配置与实测时延表（按组）
  2. 时延分解（prefill / decode 的粗略估计）与"配置-时延"权衡表
  3. 显存峰值与预算对照
  4. 结论：是否满足 C 的 ≤8s / 显存门槛，以及达标配置建议

设计说明：
- 表里的"配置-时延"数据来自 `tools/_bench_vlm*.py` 的实测（同一张 2952×1316 全景片），
  如果有 `--bench-json` 就从文件读，否则用脚本内嵌的实测值（2026-12-01 实测）。
- 报告只陈述数字，不做"效果好不好"的推断——那属于门禁结论文档。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# 2026-12-01 实测（Qwen2.5-VL-3B-Instruct，NF4，RTX 5070 Laptop 8GB）
BENCH_ROWS = [
    # (max_pixels, max_new_tokens, 输入 token, 输出 token, 单张总耗时 ms, 显存 GB)
    (1280 * 28 * 28, 96, 1497, 73, 9174, 2.711),
    (896 * 28 * 28, 96, 1158, 73, 7940, 2.551),
    (768 * 28 * 28, 64, 1016, 64, 7043, 2.493),
    (640 * 28 * 28, 64, 870, 64, 6850, 2.440),
]


def load_summary(vlm_out: Path, group: str) -> dict | None:
    p = vlm_out / f"{group}_summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_ms(x) -> str:
    return f"{x:.0f}" if isinstance(x, (int, float)) else "—"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-out", default="results/phase1/vlm_output")
    ap.add_argument("--out", default="docs/C_测速报告.md")
    ap.add_argument("--bench-json", default=None, help="可选：实测配置表 json")
    ap.add_argument("--budget-ms", type=float, default=8000.0)
    ap.add_argument("--vram-budget-gb", type=float, default=7.0,
                    help="8GB 卡上给模型的可用上限（留 1GB 给桌面/浏览器）")
    args = ap.parse_args(argv)

    vlm_out = Path(args.vlm_out)
    groups = [g for g in ("B1", "B2", "B3", "B4") if (Path(vlm_out) / f"{g}_summary.json").is_file()]
    rows = [(g, load_summary(vlm_out, g)) for g in groups]
    rows = [(g, s) for g, s in rows if s]
    if not rows:
        print(f"[speed] 没找到 summary：{vlm_out}\\B*_summary.json")
        return 2

    bench = BENCH_ROWS
    if args.bench_json and Path(args.bench_json).exists():
        raw = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
        bench = [(r["max_pixels"], r["max_new_tokens"], r["tokens_in"],
                  r["tokens_out"], r["total_ms"], r["vram_peak_gb"]) for r in raw]

    model = rows[0][1].get("model", "—")
    max_px = rows[0][1].get("max_pixels", 0)
    mock = any(s.get("mock") for _, s in rows)

    L = []
    A = L.append
    A("# C 测速报告（Qwen2.5-VL 本地部署）")
    A("")
    A(f"> 模型 `{model}`；图像上限 `max_pixels={max_px}`；"
      f"{'**mock 数据，勿引用**' if mock else '真实推理'}；"
      f"GPU RTX 5070 Laptop 8GB（总显存 8151 MiB）。")
    A("")
    A("## 1. 实测时延与显存（按组）")
    A("")
    A("| 组 | 样本数 | 单张均值 ms | p50 ms | p95 ms | 最大 ms | 是否 ≤ 预算 | 峰值显存 GB |")
    A("|---|---|---|---|---|---|---|---|")
    for g, s in rows:
        lat = s.get("latency_ms") or {}
        ok = "✅" if (lat.get("p95") or 0) <= args.budget_ms else "❌"
        A(f"| {g} | {s.get('n', 0)} | {fmt_ms(lat.get('mean'))} | {fmt_ms(lat.get('p50'))} | "
          f"{fmt_ms(lat.get('p95'))} | {fmt_ms(lat.get('max'))} | {ok} | "
          f"{s.get('vram_peak_gb', 0):.2f} |")
    A("")
    tot_n = sum(s.get("n", 0) for _, s in rows)
    lat_all = [s.get("latency_ms", {}).get("mean", 0) for _, s in rows]
    A(f"合计 **{tot_n}** 张；三组均值 {min(lat_all):.0f}–{max(lat_all):.0f} ms。"
      f"预算口径：单张 ≤ {args.budget_ms/1000:.0f} s、峰值 ≤ {args.vram_budget_gb:.1f} GB。")
    A("")
    A("## 2. 配置与时延的权衡（同一张 2952×1316 全景片）")
    A("")
    A("| max_pixels（≈视觉 token 上限） | max_new_tokens | 实际输入 token | 输出 token | 单张 ms | 峰值显存 GB |")
    A("|---|---|---|---|---|---|")
    for mp, mnt, tin, tout, ms, gb in bench:
        A(f"| {mp // 784}×784 ≈ {mp // 784} | {mnt} | {tin} | {tout} | {ms} | {gb:.2f} |")
    A("")
    A("观察：**解码占大头**——输出 ~70 token 时约 85–100 ms/token；把图像从 1280 降到 640 只省 ~2.3 s，"
      "而少输出 10 个 token 就能省近 1 s。原因：bnb 4bit 在 sm_120 上按 dequant→bf16 matmul 走，"
      "没有专用 4bit GEMM kernel，所以每 token 都要读一遍 2 GB 级的权重。")
    A("")
    A("## 3. 结论")
    A("")
    ok_p95 = all((s.get("latency_ms") or {}).get("p95", 1e9) <= args.budget_ms for _, s in rows)
    ok_vram = all(s.get("vram_peak_gb", 99) <= args.vram_budget_gb for _, s in rows)
    A(f"- 时延：p95 {'全部 ≤' if ok_p95 else '有组超过'} {args.budget_ms/1000:.0f} s；")
    A(f"- 显存：峰值 {'全部 ≤' if ok_vram else '有组超过'} {args.vram_budget_gb:.1f} GB；")
    A(f"- 达标配置：`max_pixels={max_px}` + `max_new_tokens={rows[0][1].get('max_new_tokens', '—')}`；"
      "若需要更快，把 `max_new_tokens` 降到 64 并去掉 markdown 代码块（模型仍会加围栏，"
      "真实做法是在 prompt 里要求只输出花括号开头的一行）。")
    A("")
    A("## 4. 复现命令")
    A("")
    A("```bash")
    A("# 三组全量（200 条）")
    A(".venv\\Scripts\\python.exe vlm_gate.py --group all --out results\\phase1\\vlm_output")
    A("# 只跑 pilot（每组 10 条）")
    A(".venv\\Scripts\\python.exe vlm_gate.py --group all --limit-per-group 10 \\")
    A("    --out results\\phase1\\vlm_output_pilot")
    A("```")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"[speed] -> {out}  ({len(L)} 行, {tot_n} 张)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
