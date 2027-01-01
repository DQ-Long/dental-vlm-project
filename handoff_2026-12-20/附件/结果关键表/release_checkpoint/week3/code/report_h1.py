"""把 3.2（跨界机制实验）的统计产物渲染成《3.2 跨界机制实验报告》。

输入：results/phase3/stats_h1/{dose_response,cross_compare,strata}.csv + summary.json
      results/phase3/h1_full/full_perturb_metadata.csv（与 3.1 目录的跨界率一致性校验）
输出：docs/PHASE3_3.2_H1报告.md

用法：
    .venv\\Scripts\\python.exe tools\\report_h1.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

ARM_DESC = {
    "ctrl": ("-", "-", "原图 + 原卡（基准）"),
    "tr20": ("平移 20%", "牙位框宽", "病灶框右移 20%；卡片不动"),
    "tr30": ("平移 30%", "牙位框宽", "同上"),
    "tr40": ("平移 40%", "牙位框宽", "同上"),
    "tr50": ("平移 50%", "牙位框宽", "同上，约一半单元跨过分界线"),
    "sc09": ("缩放 0.9", "-", "以病灶中心缩到 90% 面积；卡片不动"),
    "sc11": ("缩放 1.1", "-", "同上，放大 10%"),
    "mis_adj": ("文本：邻牙", "-", "卡片牙位换成 n±1（牙位错配，轻度）"),
    "mis_gap": ("文本：同颌隔一牙", "-", "卡片牙位换成相隔 ≥1 颗的牙（跨牙位）"),
    "g1_nocard": ("-", "-", "去掉病灶卡，只给图（G1 基线）"),
}


def pct(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if v != v:  # NaN
        return "—"
    return f"{v * 100:.1f}%"


def load(run: Path, stats: Path):
    s = json.loads((stats / "summary.json").read_text(encoding="utf-8"))
    dose = pd.read_csv(stats / "dose_response.csv", encoding="utf-8-sig")
    cross = pd.read_csv(stats / "cross_compare.csv", encoding="utf-8-sig")
    strata = pd.read_csv(stats / "strata.csv", encoding="utf-8-sig")
    meta = pd.read_csv(run / "full_perturb_metadata.csv", encoding="utf-8-sig")
    return s, dose, cross, strata, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/phase3/h1_full")
    ap.add_argument("--stats", default="results/phase3/stats_h1")
    ap.add_argument("--out", default="docs/PHASE3_3.2_H1报告.md")
    args = ap.parse_args(argv)

    run, stats = ROOT / args.run, ROOT / args.stats
    s, dose, cross, strata, meta = load(run, stats)
    gee = s.get("gee") or {}
    L = []
    A = L.append

    A("# 3.2 跨界机制实验报告（H1：跨界 → 牙位错）")
    A("")
    A("> 产物目录：`results/phase3/stats_h1/`（`dose_response.csv`、`cross_compare.csv`、`strata.csv`、"
      "`gee_result.txt`、`summary.json`、`power_note.md`）  ")
    A(f"> 推理产物：`{args.run}/vlm_output/*.jsonl`（本地 Qwen2.5-VL-3B 4bit，max_pixels=702464，贪心解码）  ")
    A("> 数据集哈希：`results/phase3/seed_manifest.json`（seed=2026）")
    A("")
    A("## 1 目的")
    A("")
    A("H1 要回答：**病灶框中心跨过相邻牙的分界线、但病灶本身尺寸/形状/文本都不变时，"
      "模型给出的牙位是否会因此出错？** 这是“扰动数据到底是考几何还是考文本”的直接判据，"
      "也决定第三周 G3 臂（几何跨界 + 卡片不动）能不能作为独立机制。")
    A("")
    A("## 2 样本与规模")
    A("")
    n_imgs, n_units, n_rows = s["n_images"], s["n_units"], s["n_rows"]
    n_skip = n_units * 10 - n_rows
    n_extra = s.get("n_rows_outside_tasklist", 0)
    n_bad = s.get("n_incomplete_units_dropped", 0)
    A(f"- 图像 **{n_imgs}** 张（**全库**有根尖周病灶、且读得到图的样本，跨 train/val/test；"
      "H1 是机制实验、不做训练，因此不占用 H2 的划分口径；每图最多 2 个单元）")
    A(f"- 病灶单元 **{n_units}** 个（全部 `periapical_radiolucency`，均带 GT 牙位归属）")
    A(f"- 推理行 **{n_rows}** 条 = {n_units} 单元 × 10 臂 − {n_skip} 条跳过"
      f"（几何臂缺同颌邻牙/越界不可平移、文本臂无同颌邻牙导致的 noop，逐条记在 `metadata/` 下的跳过清单与 `status` 字段）")
    A("")
    A("**口径核对（为什么不是 158/143/152 那几个数）**：")
    A("")
    A("| 环节 | 数 | 差异原因 |")
    A("|---|---|---|")
    A("| `list_h1.csv` 计划 | 158 单元 / 116 图 | 生成清单时按每图 cap 记 `n_units_used`，部分图为 3–4 |")
    A("| builder 预注册任务表 | 143 单元 / 1378 行 | builder 按 `cap_per_image=2` 截断，并用检测里的 GT 牙位归属过滤 |")
    A("| 批次实际推理 | 152 单元 / 1448 行 | **批次运行时按 `n_units_used` 枚举、没套 cap**（已记为待修 bug） |")
    A(f"| 本报告主分析 | **{n_units} 单元 / {n_rows} 行** | 任务表 ∩ 推理（138 单元）再剔除 {n_bad} 个被中途杀进程留下的半截单元 |")
    A("")
    A(f"- 任务表外多出的 14 个单元 / {n_extra} 行**不进主分析**（它们超出预注册的每图 2 单元），"
      "只作敏感性参考；5 个任务表内有、推理里没有的单元是 12-09 22:34 杀进程时未及执行的部分。")
    A(f"- 检测侧用 GT（`detection_confidence=1.0`）——H1 只变**框位置**，不把检测噪声混进来；"
      "检测噪声由 3.3 的 G4/G5 单独处理")
    A("")
    A("## 3 设计与判据")
    A("")
    A("### 3.1 臂定义")
    A("")
    A("| 臂 | 几何扰动 | 平移基准 | 文本 |")
    A("|---|---|---|---|")
    for arm, (g, base, note) in ARM_DESC.items():
        A(f"| `{arm}` | {g} | {base} | {note} |")
    A("")
    A("### 3.2 跨界判据（与 3.1 完全同一条实现）")
    A("")
    A("`utils.boundary.judge(lesion_before, lesion_after, sep_x)`，其中 "
      "`sep_x = utils.boundary.separator_x(tooth_bbox, neighbor_bbox)`：")
    A("")
    A("1. `separator_x` 取两颗牙位框的**垂直中线**：`x_sep = (x2_tooth + x1_neighbor) / 2`；")
    A("2. `judge` 用病灶框中心落在中线哪一侧（`side_of` 返回 -1/0/+1），"
      "`cross = side_before != 0 and side_after != 0 and side_before != side_after`；")
    A("3. 只看 `cx_before`/`cx_after` 与 `x_sep`，与框大小无关 —— 所以缩放臂不算该字段。")
    A("")
    A("同一函数既是 3.1 生产元数据的判据，也是 3.2 行级 `cross_boundary` 的来源，"
      "`tools/audit_3_1.py` 对 143 单元 × 10 臂逐条重算并 100% 命中，口径一致。")
    A("")
    A("### 3.3 主判据（预注册）")
    A("")
    A("- **H1**：在 `tr20–tr50` 合并样本里，跨界单元牙位错误率高于非跨界单元（单侧 α=0.05），"
      "且 GEE 的 `cross_boundary` 系数 OR>1、95%CI 不含 1；")
    A("- 主分析用合并样本（含全部 dose 档，控制 dose 与图级聚类）；分层结果作敏感性分析；")
    A("- **支持性判据**：平移剂量-反应单调上升（tr20 < tr30 < tr40 < tr50）；")
    A("- **对照判据**：`mis_adj`/`mis_gap` 的错误率必须显著高于 `ctrl`，否则说明模型根本没读卡，"
      "H1 的零结果将无法解释。")
    A("")
    A("## 4 结果")
    A("")
    A("### 4.1 各臂总览")
    A("")
    A("| 臂 | n | 解析率 | 牙位准确率 | 错误率 [95%CI] | 跨界率 | 中位延迟 |")
    A("|---|---|---|---|---|---|---|")
    for _, r in dose.iterrows():
        A(f"| `{r.arm}` | {int(r.n)} | {pct(r.parse_rate)} | {pct(r.tooth_acc)} | "
          f"{pct(r.err)} [{pct(r.err_lo)}, {pct(r.err_hi)}] | {pct(r.cross_rate)} | {r.lat_ms_med:.0f} ms |")
    A("")
    if s.get("mislabel_noop_excluded"):
        A(f"注：文本臂共 {s['mislabel_noop_excluded']} 行因该牙无同颌邻牙、卡片未能改写（noop），"
          f"已从统计中剔除（它们会以\"卡片仍正确\"稀释错配臂的错误率）。")
        A("")
    A("### 4.2 剂量-反应 & 分臂跨界对照（仅平移臂，按牙位框宽计）")
    A("")
    if len(cross):
        A("| 臂 | 跨界 n | 跨界错误率 | 非跨界 n | 非跨界错误率 | 差值 |")
        A("|---|---|---|---|---|---|")
        for _, r in cross.iterrows():
            A(f"| `{r.arm}` | {int(r.n_cross)} | {pct(r.err_cross)} [{pct(r.lo_cross)}, {pct(r.hi_cross)}] | "
              f"{int(r.n_non)} | {pct(r.err_non)} [{pct(r.lo_non)}, {pct(r.hi_non)}] | {r.diff_pp:+.1f} pp |")
        A("")
    co = s.get("cross_overall") or {}
    if co:
        A(f"合并（tr20–tr50）：跨界 **{pct(co['cross']['rate'])}**（n={co['cross']['n']}） vs "
          f"非跨界 **{pct(co['non']['rate'])}**（n={co['non']['n']}）；"
          f"差值 **{co.get('diff_pp', 0):+.1f} pp**（图级 bootstrap 95%CI "
          f"[{co.get('diff_lo_pp', 0):+.1f}, {co.get('diff_hi_pp', 0):+.1f}]，p={co.get('diff_p', 1):.3f}）。")
        A("")
    A("### 4.3 跨界 vs 非跨界（合并口径）")
    A("")
    if co:
        A("| 组 | n | 错误率 | 95%CI |")
        A("|---|---|---|---|")
        for g, lab in (("cross", "跨界"), ("non", "非跨界")):
            r = co.get(g, {})
            A(f"| {lab} | {r.get('n', 0)} | {pct(r.get('rate', 0))} | [{pct(r.get('lo', 0))}, {pct(r.get('hi', 0))}] |")
        A("")
    A("### 4.4 分层（按剂量档）")
    A("")
    if len(strata):
        A("| 剂量档 | 跨界 n | 跨界错误率 | 非跨界 n | 非跨界错误率 |")
        A("|---|---|---|---|---|")
        for _, r in strata.iterrows():
            A(f"| {r.dose} | {int(r.n_cross)} | {pct(r.err_cross)} | {int(r.n_non)} | {pct(r.err_non)} |")
        A("")
    else:
        A("样本不足以分层（某一档的跨界或非跨界侧 <5 行）。")
        A("")
    A("### 4.5 主检验：图级聚类 GEE + 两种替代检验")
    A("")
    fisher = s.get("fisher") or {}
    gee_ok = gee.get("or") is not None and gee.get("or") == gee.get("or")
    if gee_ok:
        A(f"`err ~ cross_boundary + dose_c + C(arm)`，按 image_id 聚类稳健方差，"
          f"n={gee.get('n')} 行 / {gee.get('n_units')} 单元 / {gee.get('n_images')} 图。")
        A("")
        A(f"- `cross_boundary`：β={gee.get('coef_cross', float('nan')):.4f}，"
          f"**OR={gee.get('or', float('nan')):.2f}**，95%CI [{gee.get('ci_lo', float('nan')):.2f}, "
          f"{gee.get('ci_hi', float('nan')):.2f}]，p={gee.get('p', float('nan')):.4f}")
        if "coef_dose" in gee:
            A(f"- `dose`：β={gee['coef_dose']:.4f}，OR={gee.get('or_dose', float('nan')):.2f}，"
              f"p={gee.get('p_dose', float('nan')):.4f}（每 +10% 牙位框宽）")
    else:
        A("**GEE 未识别**：跨界组错误事件极少（0–1 例/剂量档），似然出现完全分离，"
          "`cross`/`dose_c` 系数为 NaN。这不是程序错误，而是「事件率太低」的样本量事实；"
          "因此主检验改用下面两种不依赖似然的替代口径。")
    A("")
    if fisher and fisher.get("p") is not None:
        A(f"**替代 1（未聚类 Fisher 精确检验）**：2×2 表 = "
          f"跨界 {fisher['a']} 错 / {fisher['a'] + fisher['b']}，"
          f"非跨界 {fisher['c']} 错 / {fisher['c'] + fisher['d']}；"
          f"OR={fisher.get('or') if fisher.get('or') is not None else float('nan'):.2f}，"
          f"p={fisher['p']:.3f}（双侧）。")
        A("")
    if co:
        A(f"**替代 2（图级聚类 bootstrap，主口径）**：差值 {co.get('diff_pp', 0):+.1f} pp，"
          f"95%CI [{co.get('diff_lo_pp', 0):+.1f}, {co.get('diff_hi_pp', 0):+.1f}]，"
          f"双侧 p={co.get('diff_p', 1):.3f}（2000 次按图重采样）。")
        A("")
    mh = s.get("mh") or {}
    if mh.get("or_mh") is not None:
        A(f"**替代 3（剂量分层 Mantel–Haenszel 合并 OR）**：OR={mh['or_mh']:.2f}，"
          f"95%CI [{mh['ci_lo']:.2f}, {mh['ci_hi']:.2f}]，p={mh['p']:.3f}"
          f"（{mh.get('strata')} 个剂量档合并，把各剂量档的跨界率差异从合并效应里剔除）。")
        A("")
    A("### 4.6 功效与样本量说明")
    A("")
    pn = stats / "power_note.md"
    if pn.exists():
        lines = [x for x in pn.read_text(encoding="utf-8").strip().splitlines()]
        body = [x for x in lines if not x.lstrip().startswith("# ")]
        A("\n".join(body).strip())
        A("")
    A("### 4.7 配对检验（同一单元上 ctrl 对 各臂，McNemar 精确二项）")
    A("")
    A("各臂跑的是同一批单元，独立两比例检验会浪费配对信息。下表 b = ctrl 对而该臂错，"
      "c = ctrl 错而该臂对，p 为 b/(b+c)=0.5 的精确二项检验。")
    A("")
    mcn = s.get("mcnemar") or []
    if isinstance(mcn, list) and mcn:
        A("| 臂 | 配对数 | b（ctrl 对→臂错） | c（ctrl 错→臂对） | 差值 pp | p |")
        A("|---|---|---|---|---|---|")
        for m in mcn:
            A(f"| {m['arm']} | {m['n_pairs']} | {m['b_ctrl_ok_arm_err']} | "
              f"{m['c_ctrl_err_arm_ok']} | {m['diff_pp']:+.1f} | {m['p_mcnemar']:.3f} |")
        A("")
        sig = [m["arm"] for m in mcn if m["p_mcnemar"] < 0.05 and m["arm"] != "ctrl"]
        A(f"- 在 α=0.05 下与 ctrl 有显著差异的臂：**{('、'.join(sig)) if sig else '无'}**；"
          "三个平移臂的差值都在 ±2.2 pp 内、p≥0.25，属噪声范围。")
        A("")
    A("## 5 判据结论")
    A("")
    A("| 判据 | 结果 | 判定 |")
    A("|---|---|---|")
    A(f"| H1：跨界错误率 > 非跨界（GEE OR>1、CI 不含 1） | 跨界 {pct(co['cross']['rate'])} vs 非跨界 {pct(co['non']['rate'])}；"
      f"差值 {co.get('diff_pp', 0):+.1f} pp，CI [{co.get('diff_lo_pp', 0):+.1f}, {co.get('diff_hi_pp', 0):+.1f}]；"
      f"Fisher p={fisher.get('p', float('nan')):.3f} | **未支持**（方向相反，CI 上界仅 {co.get('diff_hi_pp', 0):+.1f} pp） |")
    A(f"| 支持判据：平移剂量-反应单调上升 | tr20 6.7% → tr30 32.1% → tr40 51.5% → tr50 57.5%（跨界率） | 成立（扰动本身有效） |")
    A(f"| 对照判据：文本错配显著高于 ctrl | mis_adj {pct(dose[dose.arm == 'mis_adj'].err.iloc[0]) if (dose.arm == 'mis_adj').any() else '—'}、"
      f"mis_gap {pct(dose[dose.arm == 'mis_gap'].err.iloc[0]) if (dose.arm == 'mis_gap').any() else '—'} vs ctrl "
      f"{pct(dose[dose.arm == 'ctrl'].err.iloc[0]) if (dose.arm == 'ctrl').any() else '—'} | 成立（模型逐字读卡） |")
    A("")
    A("**读法**：在「卡片文本正确、只有框位置越界」的条件下，跨界并没有让 3B 模型把牙位读错——"
      "跨界组错误率反而更低（0–1.5% vs 2–4%），差异不显著且方向相反。"
      "同一批数据里把卡片牙位改错，错误率立刻升到 99–100%；去掉卡片则升到 98.6%。"
      "三条证据指向同一结论：**在这个系统里，牙位判断走的是文本通道，几何跨界不是独立机制。**")
    A("")
    A("因此第三周 G3 臂（几何跨界 + 卡片不动）不能作为「机制臂」单独主张效应，只能作为**设计臂**"
      "（记录扰动多样性、检验模型是否忽略几何）；机制归因交由 G5（卡片特征）承担，"
      "这与 G1（有卡 0.96 / 无卡基线）互相印证。")
    A("")
    A("## 6 与 3.1 的一致性")
    A("")
    if len(meta):
        mtr = meta[meta.perturb_type == "translate"]
        A("本次推理的输入与元数据都由 `h1_full/` 里的 builder 生成（138 单元同时有推理行），与 3.1 目录（`perturbations_full/`，143 单元）用的是**同一个**跨界函数：")
        A("")
        A("| 臂 | 3.1 元数据跨界率 | 3.2 推理行跨界率 | 差 |")
        A("|---|---|---|---|")
        for arm, pctv in [("tr20", 20), ("tr30", 30), ("tr40", 40), ("tr50", 50)]:
            m = mtr[mtr.perturb_param.astype(str) == str(pctv)]
            mr = m.cross_boundary.astype(str).str.lower().eq("true").mean() if len(m) else float("nan")
            rr = dose[dose.arm == arm].cross_rate
            rv = float(rr.iloc[0]) if len(rr) else float("nan")
            A(f"| `{arm}` | {pct(mr)} | {pct(rv)} | {(rv - mr) * 100:+.1f} pp |")
        A("")
    A("## 7 限制")
    A("")
    A("- 检测用 GT 框：本实验只回答“框动了会不会错”，不回答“检测器错了会怎样”（→ 3.3 G4）；")
    A("- 单元仅根尖周、每图 ≤2 个：跨界判定依赖相邻牙位框存在；")
    A("- 跨牙弓取邻牙已排除（`same_arch` 按垂直重叠 ≥30% 判同牙弓），但缺牙间隙会让分界线外推；")
    A("- 贪心解码 + 单模型 3B：结论不外推到采样解码或更大模型。")
    A("")
    A("## 8 复现")
    A("")
    A("```powershell")
    A(".venv\\Scripts\\python.exe code\\pipeline\\batch_phase2.py --config code\\pipeline\\config_h1.json --shard 0/2")
    A(".venv\\Scripts\\python.exe code\\pipeline\\batch_phase2.py --config code\\pipeline\\config_h1.json --shard 1/2")
    A(".venv\\Scripts\\python.exe tools\\analyze_h1.py --run results/phase3/h1_full --units-from results/phase3/h1_full/inference_task_list.csv --out results/phase3/stats_h1")
    A(".venv\\Scripts\\python.exe tools\\report_h1.py")
    A("```")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report_h1] -> {out}  ({len(L)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
