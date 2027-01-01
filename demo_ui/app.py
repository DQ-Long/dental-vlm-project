"""牙科全景片 CV+VLM 误差传播研究 · 课堂演示界面。

回放 `results/phase2/single_test/` 中已保存的真实运行输出（检测→病灶卡→扰动→VLM），
不现场加载 3B 模型，保证课堂演示零等待、结果可复现。
运行：
    .venv\\Scripts\\python.exe -m streamlit run demo_ui/app.py --server.port 8501
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
# 便携包布局：app.py 与 data/ 同目录；仓库布局：app.py 在 demo_ui/ 下
if (BASE / "data" / "single_test").is_dir() and (BASE / "data" / "metrics.json").is_file():
    ROOT = BASE
    CASE_ROOT = BASE / "data" / "single_test"
    METRICS_PATH = BASE / "data" / "metrics.json"
else:
    ROOT = BASE.parent
    CASE_ROOT = ROOT / "results" / "phase2" / "single_test"
    METRICS_PATH = ROOT / "final" / "report" / "metrics.json"


def _clean_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    return json.loads(t)


@st.cache_data(show_spinner=False)
def load_cases() -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for d in sorted(CASE_ROOT.glob("*")):
        need = ("detection.json", "card.json", "perturbation.json", "vlm_raw.txt", "overlay.png")
        if not all((d / n).exists() for n in need):
            continue
        det = json.loads((d / "detection.json").read_text(encoding="utf-8"))
        card = json.loads((d / "card.json").read_text(encoding="utf-8"))
        per = json.loads((d / "perturbation.json").read_text(encoding="utf-8"))["meta"]
        vlm_raw = (d / "vlm_raw.txt").read_text(encoding="utf-8")
        vlm = _clean_json(vlm_raw)
        vlm_meta = {}
        vm = d / "vlm_meta.json"
        if vm.exists():
            vlm_meta = json.loads(vm.read_text(encoding="utf-8"))
        meta = per.get("perturb_type", "none")
        label = f"{per.get('source_image_id', '?')} · {meta} {per.get('perturb_param', '')} · 卡片牙位 {card.get('tooth_fdi', '?')}"
        cases[label] = {
            "dir": str(d),
            "overlay": str(d / "overlay.png"),
            "det": det,
            "card": card,
            "per": per,
            "vlm": vlm,
            "vlm_meta": vlm_meta,
            "card_text": (d / "card.txt").read_text(encoding="utf-8"),
            "card_perturbed": (d / "card_perturbed.txt").read_text(encoding="utf-8") if (d / "card_perturbed.txt").exists() else "",
        }
    return cases


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


st.set_page_config(
    page_title="牙科全景片 CV+VLM 误差传播研究 · 演示",
    layout="wide",
)

cases = load_cases()
metrics = load_metrics()

st.title("牙科全景片 CV+VLM 误差传播研究 · 演示")
st.caption("CV 检测 → 病灶卡 → 受控扰动 → Qwen2.5-VL 推理；全部数字来自 `final/report/metrics.json`，界面回放真实保存的运行输出。")

with st.sidebar:
    st.header("演示控制")
    case_label = st.selectbox("选择演示案例", list(cases.keys()), key="case")
    st.caption("案例来自 `results/phase2/single_test/`，是已保存的真实运行输出回放（非现场推理）。")
    st.divider()
    st.markdown("**项目结论（一句话）**")
    st.markdown("几何扰动不改变 VLM 牙位判断；**错卡会使 VLM 跟着错**（DIR=1.0）；小样本可学习复核未过盲化门槛。")

case = cases[case_label]
per = case["per"]
card = case["card"]
vlm = case["vlm"]
det = case["det"]

tab_demo, tab_result, tab_method = st.tabs(["① 单例演示", "② 实验结果", "③ 方法路线与定位"])

with tab_demo:
    col_img, col_info = st.columns([1.35, 1], gap="large")
    with col_img:
        st.image(
            case["overlay"],
            alt=f"{det.get('image_id')} 全景片叠加图：蓝框为牙位、红/绿框为病灶及其扰动后位置",
            width="stretch",
        )
        st.caption("蓝框=牙位检测框；绿框=原始病灶框；红框=扰动后病灶框（本案例的扰动类型见右栏）。")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "牙位(FDI)": t.get("tooth_id"),
                        "框 [x1,y1,x2,y2]": [round(v, 1) for v in t.get("bbox", [])],
                    }
                    for t in det.get("teeth", [])
                ]
            ),
            hide_index=True,
            alt="该全景片的牙位检测框坐标表",
        )

    with col_info:
        with st.card("病灶卡（喂给 VLM 的结构化输入）", icon=":material/description:"):
            st.markdown(f"**FDI 牙位**：`{card.get('tooth_fdi', '?')}`（{card.get('tooth_name', '')}）")
            st.markdown(
                f"**病灶类别**：{card.get('lesion_category_cn', card.get('lesion_category', '?'))}　"
                f"**置信度**：{card.get('confidence_str', '?')}　"
                f"**位置**：{card.get('position_relative_cn', card.get('position_relative', '?'))}"
            )
            st.markdown(f"**尺寸**：{card.get('size_desc', '?')}")
            with st.expander("查看病灶卡全文"):
                st.text(case["card_text"])

        with st.card("扰动与几何元数据", icon=":material/tune:"):
            m1, m2, m3 = st.columns(3)
            m1.metric("扰动类型", f"{per.get('perturb_type', '-')} {per.get('perturb_param', '')}".strip())
            m2.metric("与原始框 IoU", f"{per.get('iou_before_after', 0):.2f}")
            m3.metric("中心偏移(px)", f"{per.get('center_offset_px', 0):.1f}")
            st.markdown(
                f"- 原始牙位 → 扰动后牙位：`{per.get('original_tooth', '?')}` → `{per.get('perturbed_tooth', '?')}`\n"
                f"- 跨界 cross_boundary：`{per.get('cross_boundary', 'n/a')}`　边缘截断 edge_clip：`{per.get('edge_clip', False)}`"
            )
            b1, b2 = st.columns(2)
            b1.metric("检测/卡片置信度", f"{per.get('detection_confidence', 0):.2f}")
            b2.metric("VLM 自报置信度", f"{float(vlm.get('confidence', 0)):.2f}")

        with st.card("VLM 输出（Qwen2.5-VL-3B，4bit）", icon=":material/psychology:"):
            st.markdown(
                f"**牙位**：`{vlm.get('fdi_tooth', '?')}`　"
                f"**类别**：`{vlm.get('lesion_type', '?')}`　"
                f"**诊断**：`{vlm.get('diagnosis', '?')}`"
            )
            st.markdown(f"**证据**：{vlm.get('evidence', '（空）')}")
            same = str(vlm.get("fdi_tooth")) == str(card.get("tooth_fdi"))
            if same:
                st.success(f"VLM 牙位 = 卡片牙位（{card.get('tooth_fdi')}）；原始牙位 {per.get('original_tooth')}", icon=":material/check_circle:")
            else:
                st.error(
                    f"VLM 牙位 {vlm.get('fdi_tooth')} ≠ 卡片牙位 {card.get('tooth_fdi')}；原始牙位 {per.get('original_tooth')}",
                    icon=":material/error:",
                )
            if case["vlm_meta"]:
                vm = case["vlm_meta"]
                c1, c2, c3 = st.columns(3)
                c1.metric("VLM 耗时", f"{vm.get('total_ms', 0) / 1000:.1f} s")
                c2.metric("显存峰值", f"{vm.get('vram_peak_gb', 0):.2f} GB")
                c3.metric("输出 tokens", f"{vm.get('tokens_out', 0)}")

with tab_result:
    st.subheader("关键数字（全部取自 metrics.json 与 detector_eval.json）")
    with st.container(horizontal=True):
        st.metric("数据", "1,339 张 / 21,624 框", border=True, help="source A 可解析 DENTEX 全景片与标注框")
        st.metric("VLM", "Qwen2.5-VL-3B", border=True, help="4bit NF4 量化，本项目中未做微调")
        st.metric("单图端到端", "9.1 s（稳态）", border=True, help="检测+建卡+扰动 2.1s + VLM 7.0s；100 图摊薄 13.1s/图")
        st.metric("显存峰值", "2.6 GB", border=True)
        st.metric("检测器病灶召回", "72.3%", border=True, help="source B test 103 张，conf≥0.25，@IoU0.5")

    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        with st.card("H1：几何跨界不导致牙位错（阴性结果）", icon=":material/science:"):
            h1 = metrics["h1"]["cross_overall"]
            st.markdown(
                f"- 跨界组错误率 **{pct(h1['cross']['rate'])}**（{h1['cross']['n_err']}/{h1['cross']['n']}） vs "
                f"非跨界组 **{pct(h1['non']['rate'])}**（{h1['non']['n_err']}/{h1['non']['n']}）\n"
                f"- 差值 **{h1['diff_pp']:.1f} 个百分点**，95% CI [{h1['diff_lo_pp']:.1f}, {h1['diff_hi_pp']:.1f}]，p = {h1['diff_p']}\n"
                f"- 结论：统计上无法证明跨界增加错误 → H1 不成立（按预先登记的阴性结果报告）"
            )
        with st.card("文本错配：VLM 跟随错卡", icon=":material/fact_check:"):
            w3 = metrics["h1"]["w3_stats"]
            st.markdown(
                f"- 卡片错误时 FDI 准确率 **{pct(w3['E5_bad']['acc_fdi'])}**，跟随卡片比例 **{pct(w3['E5_bad']['follow_card'])}**\n"
                f"- 卡片正确时 FDI 准确率 **{pct(w3['E5_ok']['acc_fdi'])}**\n"
                f"- 说明：VLM 读取的是卡片文字，而不是自己从图像判断牙位"
            )
    with c2:
        with st.card("H2：复核方案（复核率固定 20%）", icon=":material/bar_chart:"):
            groups = metrics["h2"]["groups"]
            order = ["base_err", "G1_random20", "G2_calib20", "G3_rule", "G4_learn_lr", "G4_blind_lr", "G5_deploy_lr", "G5_blind_lr", "G5_leaky_lr"]
            names = {
                "base_err": "基线(不复核)",
                "G1_random20": "G1 随机",
                "G2_calib20": "G2 定标",
                "G3_rule": "G3 规则",
                "G4_learn_lr": "G4 学习(泄漏)",
                "G4_blind_lr": "G4 学习(盲化)",
                "G5_deploy_lr": "G5 混用置信(泄漏)",
                "G5_blind_lr": "G5 盲化",
                "G5_leaky_lr": "G5 泄漏对照",
            }
            df = pd.DataFrame(
                [
                    {
                        "组": names[g],
                        "复核后错误率(%)": round(groups[g]["reviewed_error"] * 100, 1),
                    }
                    for g in order
                    if g in groups
                ]
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": df},
                    "grid": {"left": 8, "right": 16, "top": 24, "bottom": 64, "containLabel": True},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 35, "fontSize": 10}},
                    "yAxis": {"type": "value", "name": "%"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "组", "y": "复核后错误率(%)"},
                            "itemStyle": {"color": "#3b6fd4"},
                            "label": {"show": True, "position": "top", "fontSize": 10},
                        }
                    ],
                },
                alt="H2 复核方案复核后错误率：基线 26.5%，盲化后 G4 24.8%、G5 22.6%，泄漏版 8.1%",
            )
            st.caption(
                "泄漏版（8.1%）来自研究期间发现的特征/标签泄漏；盲化重评后 G4 6.25%、G5 14.5%，均未过预设门槛。"
                "该图是“泄漏自查”的公开证据。"
            )
    st.info(
        "部署口径上界：病灶召回 72.3% × FDI 归属正确率 48.3% ≈ 0.35（GT-oracle 口径为 0.95+）；"
        "检测器是 40 epoch 小样本微调 YOLOv8n（val mAP50 0.20 / 病灶 mAP50 0.13），**不是 SOTA**。",
        icon=":material/info:",
        title="当前系统定位：研究原型，不是临床产品",
    )
    r2 = metrics.get("r2")
    if r2:
        st.subheader("R2 显著性冲刺（2026-12-28 优化，全部写入 metrics.json → r2）")
        a = r2.get("A_roi", {}) or {}
        it = (a.get("integration_test") or {}).get("summary", [])
        roi_row = next((x for x in it if str(x.get("strategy", "")).startswith("roi_t0.05_l0.1")), None)
        base_row = next((x for x in it if str(x.get("strategy", "")).startswith("noflip_t0.05_l0.1")), None)
        b = r2.get("B_token", {}) or {}
        bgr = {x.get("group"): x for x in b.get("groups", [])}
        c = r2.get("C_yolov8s", {}) or {}
        ctest = c.get("test", {}) if isinstance(c, dict) else {}
        d = r2.get("D_conflict", {}) or {}
        cc = st.columns(4)
        if roi_row:
            cc[0].metric(
                "A 根尖周二阶段 ROI",
                f"AUROC {a.get('roi_auroc', 0):.2f}",
                delta=f"定位后类别召回 {roi_row.get('per_cls')}/{roi_row.get('per_gt')}",
                help="ResNet18 ROI 分数只在已定位根尖周病灶上判定类别；AUROC 目标 ≥0.85 达成",
            )
        if "G5_tok_rf" in bgr:
            cc[1].metric(
                "B VLM token 置信度（RF）",
                f"复核后错误率 {bgr['G5_tok_rf']['reviewed_error']*100:.1f}%",
                delta=f"相对降幅 {bgr['G5_tok_rf']['rel_reduction']*100:.1f}%",
                help="臂盲口径，test 一次性；G5 门槛：相对降幅 ≥20% 且 AUROC ≥0.65",
            )
        if ctest:
            cc[2].metric(
                "C YOLOv8s noflip",
                f"test mAP50 {ctest.get('mAP50', 0):.3f}",
                delta=f"病灶 AP50 {(ctest.get('per_class', {}).get('periapical_lesion', {}) or {}).get('ap50', 0):.3f}",
                help="60 epoch, 960, seed 2026; 目标 test mAP50 ≥0.35",
            )
        if d.get("D1_wrong") or d.get("D1_nocard"):
            wrong = d.get("D1_wrong", {}) or {}
            nc = d.get("D1_nocard", {}) or {}
            cc[3].metric(
                "D 自然跨界冲突臂（n=72 单元）",
                f"错卡跟随 {wrong.get('follow_card_rate', 0)*100:.0f}%",
                delta=f"无卡 FDI 正确率 {nc.get('fdi_correct_rate', 0)*100:.0f}%",
                help="H1 自然跨界单元上，错卡是否仍被照抄、无卡时牙位判断如何",
            )
        st.caption(
            "优化前后对照：A 类别召回 0/28 → 8/28（ROI AUROC 0.921；目标 10/28 未达，per_loc 上限 10/28）；"
            "B G5_blind_rf 13.3% → G5_tok_rf 24.1%（AUROC 0.6608，过 20%/0.65 门槛）；"
            "C 检测器由 YOLOv8n val mAP50 0.200 升级为 YOLOv8s（见右）；D 冲突臂检验“文本主导”是否在自然跨界单元上成立。"
        )

with tab_method:
    st.subheader("方法路线")
    st.markdown(
        """
        1. **CV 检测**：DENTEX 全景片 → YOLOv8 检测牙位框 + 病灶框 → 牙位-病灶空间配对（IoU/中心距离）→ 标记 uncertain。
        2. **结构化病灶卡**：固定模板（FDI / 类别 / 置信度 / 相对位置 / 尺寸），同时输出纯文本与 JSON，供 VLM 读取。
        3. **三类扰动**：平移（水平/垂直/45°、5 档）、缩放（0.8–1.2）、文本牙位错配（邻牙/跨牙位）；全过程写元数据与 perturb_id。
        4. **VLM 推理**：Qwen2.5-VL-3B（4bit NF4）+ 固定提示词；解析 JSON 输出，失败写日志不静默。
        5. **误差传播审计**：H1 跨界 vs 非跨界配对；H2 可靠性复核 G1–G5 + 消融；发现泄漏后做盲化重评与人工/自然对照。
        """
    )
    with st.card("与文献的定位（详细对比见最终报告）", icon=":material/library_books:"):
        st.markdown(
            """
            - 文献 [1,8,9,10] 报告牙科 AI / 牙科多模态模型的**性能与基准**；本项目没有在它们的数据/榜单上刷分，也不宣称 SOTA。
            - 文献 [11,12] 关注医学 VLM 的**幻觉与误读**（提示/检索/解码侧缓解）；本项目补充的是**输入侧结构化误差**：
              当上游卡片写错时，VLM 会忠实放大错误（DIR=1.0，E5_bad 跟随卡片 94.6%）。
            - 文献 [4,13,14] 的选择性分类/共形/拒识给出了可靠性理论；本项目把它们落到“复核率 20%”的固定预算上，
              并用**盲化重评**给出泄漏修正后的真实收益（G4 24.8%、G5 22.6%，未过门槛）。
            - 因此本项目的进步性在**机制与证据链**：端到端可复现流水线 + 双口径评估 + 负结果 + 泄漏审计，
              而不是“比文献准确率更高”。
            """
        )
    st.warning(
        "使用边界：所有 VLM 结论仅在 source A/B 的 103–110 张研究样本、固定提示词下成立；"
        "检测器指标低（FDI 匹配 22.7%@0.5 / 48.3%@0.25），不能作为临床诊断依据。",
        icon=":material/warning:",
        title="边界与免责声明",
    )
    st.markdown("完整报告与文献对比文档路径：`final/report/最终研究报告.md`、`final/report/与文献对比_进步性说明.md`")
