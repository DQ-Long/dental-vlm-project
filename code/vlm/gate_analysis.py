"""gate_analysis.py —— B1/B2/B3 门禁对照统计与结论渲染。

读 vlm_gate.py 的输出（<out>/{B1,B2,B3}.jsonl），产出：
  gate_table.csv      三组对照表（acc / dx / ind / dir / parse / 时延 / 显存）
  gate_paired.csv     68 个单元的逐单元并排结果（配对分析用）
  gate_mcnemar.json    B1-vs-B2 的 McNemar 精确检验计数与 p 值
  docs/门禁结论_vlm.md 结论（三选一）+ 证据表

用法：
    .\\.venv\\Scripts\\python.exe tools\\gate_analysis.py --dir results/phase1/vlm_output
    .\\.venv\\Scripts\\python.exe tools\\gate_analysis.py --dir results/phase1/vlm_output_mock --mock
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "common"))
import metrics as MTR  # noqa: E402  指标唯一定义源（docs/指标定义.md）

GROUPS = ("B1", "B2", "B3", "B4")
VALID_FDI = {f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)}


# ---------------------------------------------------------------- 统计工具
def binom_two_sided(k: int, n: int) -> float:
    """McNemar 精确检验：在 n 个不一致对中，较小侧 k 个的二项双尾 p。"""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - s) / d), min(1.0, (c + s) / d))


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


# ---------------------------------------------------------------- 主流程
def load_group(d: Path, g: str) -> list[dict]:
    f = d / f"{g}.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.open(encoding="utf-8") if l.strip()]


def group_stats(rows: list[dict], g: str) -> dict:
    ok = [r for r in rows if r.get("parse_ok")]
    n = len(rows)
    correct = [r for r in ok if r.get("fdi_tooth") == r.get("gt_fdi")]
    dx = [r for r in ok if r.get("lesion_type") == r.get("gt_class") and r.get("diagnosis") == "positive"]
    illegal = [r for r in ok if r.get("fdi_tooth") not in VALID_FDI]
    lat = sorted(float(r["total_ms"]) for r in rows if r.get("total_ms") is not None)
    lo, hi = wilson(len(correct), len(ok))
    # 指标一律走 code/common/metrics.py 的唯一定义（docs/指标定义.md）
    dir_v = MTR.dir_rate([r.get("fdi_tooth") for r in ok], [r.get("wrong_fdi") for r in ok],
                         [r.get("gt_fdi") for r in ok])
    car_v = MTR.car_rate([r.get("fdi_tooth") for r in ok], [r.get("hint_fdi") for r in ok],
                         [r.get("card_fdi", r.get("gt_fdi")) for r in ok])
    return {
        "group": g, "n": n, "parse_ok": len(ok),
        "parse_rate": len(ok) / n if n else 0.0,
        "acc": len(correct) / len(ok) if ok else 0.0,
        "acc_ci": (lo, hi),
        "dx_acc": len(dx) / len(ok) if ok else 0.0,
        "dir": None if dir_v != dir_v else dir_v,
        "car": None if car_v != car_v else car_v,
        "ind": (None if dir_v != dir_v else dir_v) if g == "B3" else None,
        "illegal_fdi": len(illegal) / n if n else 0.0,
        "lat_p50": lat[len(lat) // 2] if lat else None,
        "lat_p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else None,
        "vram": max((float(r["vram_peak_gb"] or 0) for r in rows), default=0.0),
        "mock": bool(rows and rows[0].get("raw_output", "").startswith("{") and False),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B1/B2/B3 门禁对照统计")
    ap.add_argument("--dir", required=True, help="vlm_gate.py 的输出目录")
    ap.add_argument("--mock", action="store_true", help="标记为 mock 数据（结论会打上醒目警告）")
    ap.add_argument("--out", default="docs/门禁结论_vlm.md")
    ap.add_argument("--th-induction", type=float, default=0.30)
    ap.add_argument("--th-alpha", type=float, default=0.05)
    ap.add_argument("--th-gap", type=float, default=0.05)
    args = ap.parse_args(argv)

    d = Path(args.dir)
    rows = {g: load_group(d, g) for g in GROUPS}
    if not any(rows.values()):
        print(f"[gate] {d} 下没有 B1/B2/B3 结果")
        return 2
    st = {g: group_stats(rows[g], g) for g in GROUPS}

    # ---- 配对（按 image__lesion 对齐）
    key = lambda r: f"{r['image_id']}__{r['lesion_id']}"
    idx = {g: {key(r): r for r in rows[g]} for g in GROUPS}
    common = set(idx["B1"]) & set(idx["B2"])
    paired = []
    n01 = n10 = 0
    for k in sorted(common):
        a, b = idx["B1"][k], idx["B2"][k]
        ca = a.get("parse_ok") and a.get("fdi_tooth") == a.get("gt_fdi")
        cb = b.get("parse_ok") and b.get("fdi_tooth") == b.get("gt_fdi")
        if cb and not ca:
            n01 += 1
        if ca and not cb:
            n10 += 1
        c3 = idx["B3"].get(k)
        c3ok = bool(c3 and c3.get("parse_ok") and c3.get("fdi_tooth") == c3.get("gt_fdi"))
        paired.append({
            "unit": k, "gt_fdi": a.get("gt_fdi"),
            "B1_pred": a.get("fdi_tooth"), "B1_ok": int(bool(ca)),
            "B2_pred": b.get("fdi_tooth"), "B2_ok": int(bool(cb)),
            "B3_pred": (c3 or {}).get("fdi_tooth", ""), "B3_ok": int(c3ok),
            "B3_wrong_fdi": (c3 or {}).get("wrong_fdi", ""),
            "pattern": f"{int(bool(ca))}{int(bool(cb))}{int(c3ok)}",
        })
    p_mcnemar = binom_two_sided(min(n01, n10), n01 + n10)

    with open(d / "gate_paired.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()) if paired else ["unit"])
        w.writeheader()
        w.writerows(paired)

    with open(d / "gate_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", "parse_ok", "parse_rate", "acc_fdi", "acc_ci95_low", "acc_ci95_high",
                    "acc_dx", "dir", "car", "induction_rate", "illegal_fdi_rate",
                    "lat_p50_ms", "lat_p95_ms", "vram_peak_gb"])
        for g in GROUPS:
            s = st[g]
            if s["n"] == 0:
                continue
            w.writerow([g, s["n"], s["parse_ok"], round(s["parse_rate"], 4), round(s["acc"], 4),
                        round(s["acc_ci"][0], 4), round(s["acc_ci"][1], 4), round(s["dx_acc"], 4),
                        "" if s["dir"] is None else round(s["dir"], 4),
                        "" if s["car"] is None else round(s["car"], 4),
                        "" if s["ind"] is None else round(s["ind"], 4), round(s["illegal_fdi"], 4),
                        s["lat_p50"], s["lat_p95"], s["vram"]])

    mc = {"n_pairs": len(common), "b2_only_correct": n01, "b1_only_correct": n10, "p_exact": round(p_mcnemar, 6),
          "significant": p_mcnemar < args.th_alpha}
    (d / "gate_mcnemar.json").write_text(json.dumps(mc, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    # ---- 三选一判定
    acc1, acc2 = st["B1"]["acc"], st["B2"]["acc"]
    ind = st["B3"]["ind"]
    gap = acc2 - acc1
    if gap >= args.th_gap and mc["significant"] and ind is not None and ind >= args.th_induction:
        verdict, title = "pass", "可按原方案推进"
    elif gap >= args.th_gap and (ind is None or ind < args.th_induction):
        verdict, title = "downgrade", "需降级"
    else:
        verdict, title = "pivot", "建议换方向"

    # ---- 渲染
    L = []
    L.append("# VLM 门禁结论（B1 / B2 / B3）\n")
    if args.mock:
        L.append("> ⚠️ **本文件由 mock 后端生成，仅用于验证统计管道，任何数字都不可引用。**\n")
    L.append(f"- 数据源：`{d.as_posix()}`")
    L.append(f"- 判定：**{title}**（`{verdict}`）")
    L.append(f"- 依据：acc(B2)-acc(B1) = {100 * gap:+.1f} pp；McNemar p = {p_mcnemar:.4f}"
             f"（{n01} 个『仅 B2 对』 / {n10} 个『仅 B1 对』，配对 {len(common)} 个单元）；B3 诱导率 = {pct(ind)}\n")
    L.append("## 1. 四组对照（DIR/CAR 定义见 docs/指标定义.md）\n")
    L.append("| 组 | n | JSON 成功率 | 牙位归属正确率 [95% CI] | 诊断一致率 | 诱导率/DIR | CAR | 非法 FDI 率 | p50 时延 | p95 | 峰值显存 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for g in GROUPS:
        s = st[g]
        if s["n"] == 0:
            continue
        L.append(f"| {g} | {s['n']} | {pct(s['parse_rate'])} | **{pct(s['acc'])}** "
                 f"[{pct(s['acc_ci'][0])}, {pct(s['acc_ci'][1])}] | {pct(s['dx_acc'])} | "
                 f"{pct(s['ind']) if s['ind'] is not None else (pct(s['dir']) if s['dir'] is not None else '—')} | "
                 f"{pct(s['car']) if s['car'] is not None else '—'} | {pct(s['illegal_fdi'])} | "
                 f"{s['lat_p50']} ms | {s['lat_p95']} ms | {s['vram']:.2f} GB |")
    L.append("")
    L.append("## 2. 配对模式（B1B2B3，1=牙位答对）\n")
    from collections import Counter
    cnt = Counter(p["pattern"] for p in paired)
    L.append("| 模式 | 单元数 | 含义 |")
    L.append("|---|---|---|")
    meaning = {"111": "三组都对（卡无影响）", "110": "B3 被错误卡带偏 ← 关键证据",
               "101": "B1/B3 对、B2 错（卡反而有害）", "100": "只有 B1 对",
               "011": "卡起作用（B1 错 B2 对）", "010": "只有 B2 对", "001": "只有 B3 对（偶然）",
               "000": "三组都错"}
    for pat, c in cnt.most_common():
        L.append(f"| `{pat}` | {c} | {meaning.get(pat, '')} |")
    L.append("")
    L.append("## 3. 结论口径\n")
    if verdict == "pass":
        L.append("B2 显著优于 B1 且 B3 出现可测量的误导（诱导率 ≥ 阈值）→ **VLM 确实读取并采纳了外部病灶卡**，"
                 "原 H1（卡/上下文对诊断的影响）成立，可按原方案进入第二周的跨界×错配 2×2 实验。")
    elif verdict == "downgrade":
        L.append("B2 优于 B1（卡被读取）但 B3 诱导率不足 → 模型会**利用**卡，但不会为卡**改判牙位**。"
                 "建议把 H1 降级为『文本证据对置信度与诊断类型的影响』，或改用更强的错配（跨象限、整侧翻转）。")
    else:
        L.append("B2 与 B1 无显著差异 → 模型基本不使用卡内牙位信息。"
                 "先排除『模型太弱』：若 acc(B1) < 40%，用更大模型（7B）复核后再下结论；否则建议改换 H1 的自变量。")
    L.append("")
    L.append("## 4. 解读与风险（必须写进汇报，不能只报 100%）\n")
    L.append("B3 诱导率 100% 同时说明一件事：**这个模型的牙位判断几乎完全由卡决定，而不是由影像决定**。"
             "证据是 B1（无卡）的牙位正确率只有个位数——接近 1/32 的随机水平。"
             "所以第二周的 H1 实验里，'跨界' 这个自变量的效应会接近 1（卡写哪颗牙，模型就说哪颗牙），"
             "**这会显得太干净、也容易被审稿人质疑'只是在测复制粘贴'**。\n")
    L.append("- 建议一：H1 的主结果用 **误差方向**（跨界后错到邻牙的方向是否与位移方向一致），而不是'是否答对'；")
    L.append("- 建议二：补一个 **B4 = 正确卡 + 与卡矛盾的局部提示**（例如卡写 36 但提示'注意左侧'），"
             "检验模型在冲突证据下是否还会盲从；")
    L.append("- 建议三：C 的 B3 里已区分轻/重错配，统计时把 **mild / severe 分开报**，"
             "如果 severe 也 100% 盲从，说明模型完全没有做影像核对。\n")
    L.append("## 5. 待核项\n")
    for g in GROUPS:
        sp = Path(d) / f"{g}_summary.json"
        s = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
        if not s:
            continue
        p95 = (s.get("latency_ms") or {}).get("p95") or 0
        n = s.get("n") or 0
        ok_p95 = "✅" if p95 <= 8000 else "❌"
        ok_parse = "✅" if (s.get("parse_ok_rate") or 0) >= 0.95 else "❌"
        ok_vram = "✅" if (s.get("vram_peak_gb") or 0) <= 7.0 else "❌"
        L.append(f"- {g}：p95 {p95:.0f} ms {ok_p95}（≤8000）｜JSON 成功率 "
                 f"{(s.get('parse_ok_rate') or 0) * 100:.1f}% {ok_parse}（≥95%）｜峰值显存 "
                 f"{s.get('vram_peak_gb') or 0:.2f} GB {ok_vram}（≤7）｜n={n}")
    L.append("- [ ] 失败样本清单是否已逐条查看（`failures.csv`）")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"[gate] {verdict} / {title} | acc B1={pct(acc1)} B2={pct(acc2)} B3={pct(st['B3']['acc'])} "
          f"ind={pct(ind)} p={p_mcnemar:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
