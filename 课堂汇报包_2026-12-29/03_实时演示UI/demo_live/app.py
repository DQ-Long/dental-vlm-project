# -*- coding: utf-8 -*-
"""口腔全景片 · 误差传播研究 现场演示 UI（Streamlit）

真实链路：YOLOv8s 牙位/病灶检测 → 根尖周 ROI 复核（可选）→ 牙位-病灶配对
→ 结构化病灶卡 → 可控扰动 → Qwen2.5-VL-3B(4bit) 推理 → 结构化输出。

启动（项目根目录）：
  .venv\\Scripts\\streamlit.exe run demo_live\\app.py --server.port 8502
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "code" / "cv", ROOT / "code" / "vlm", ROOT / "code" / "pipeline", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import yaml  # noqa: E402
from PIL import ImageOps  # noqa: E402

from utils import boundary as B  # noqa: E402
from utils import geometry as G  # noqa: E402
from utils.detector import YoloDetector  # noqa: E402
from utils.fdi_localization import localize  # noqa: E402
from utils.types import ImageRecord, Lesion, Tooth  # noqa: E402
import lesion_card as LC  # noqa: E402
from vlm_gate import QwenBackend, parse_output  # noqa: E402

# pipeline.py 与标准库/第三方 pipeline 重名，用 importlib 显式加载
_spec = importlib.util.spec_from_file_location("phase_pipeline", ROOT / "code" / "pipeline" / "pipeline.py")
PL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PL)

YOLO_WEIGHTS = ROOT / "models" / "runs_ablation" / "yolov8s_noflip_seed2026" / "weights" / "best.pt"
VLM_MODEL = ROOT / "models" / "qwen2.5-vl-3b-instruct"
PROMPT_TEMPLATE = ROOT / "results" / "phase1" / "abc_gate" / "prompts" / "B2.txt"
ROI_CKPT = ROOT / "models" / "roi" / "resnet18_periapical_best.pt"
ROI_THR = 0.1
DEMO_DIR = ROOT / "demo_live"
CACHE_DIR = DEMO_DIR / "cache"
UPLOAD_DIR = DEMO_DIR / "uploads"
SAMPLE_IDS = ["train_105", "train_137", "train_147", "train_148", "train_162"]
P_PERTURB = yaml.safe_load((ROOT / "config" / "perturb.yaml").read_text(encoding="utf-8")).get("pairing", {})

# 界面中文对照（只影响显示，不改变导出字段名与接口规范）
CATEGORY_CN = {
    "caries": "龋齿", "deep_caries": "深龋", "impacted_tooth": "阻生牙",
    "periapical_lesion": "根尖周病灶", "periapical_radiolucency": "根尖周透射影",
}
DIRECTION_CN = {"horizontal": "水平", "vertical": "垂直", "diagonal_45": "斜向 45°"}
PAIR_CN = {"assigned": "已归属", "uncertain": "不确定", "none": "未归属"}
META_CN = {
    "source_image_id": "源图像编号", "perturb_id": "扰动样本编号",
    "perturb_type": "扰动类型", "perturb_param": "扰动参数",
    "bbox_original": "原始病灶框坐标", "bbox_perturbed": "扰动后病灶框坐标",
    "iou_before_after": "扰动前后 IoU（框重叠比例）", "center_offset_px": "中心点偏移（像素）",
    "scale_ratio": "缩放比例", "cross_boundary": "是否越过邻牙分界线",
    "edge_clip": "是否被图像边界截断", "original_tooth": "原始牙位（FDI 编号）",
    "perturbed_tooth": "扰动后牙位（FDI 编号）", "detection_confidence": "检测置信度",
    "translate_basis": "平移基准（病灶框宽/牙位框宽）", "translate_sign": "平移方向符号（+/-）",
    "lesion_id": "病灶编号", "vlm_total_ms": "视觉语言模型推理耗时（毫秒）",
    "vram_peak_gb": "显存峰值（GB）", "total_wall_ms": "本步总耗时（毫秒）",
}
VLM_FIELD_CN = {
    "fdi_tooth": "牙位（FDI 编号）", "lesion_type": "病灶类别",
    "diagnosis": "诊断（阳性/阴性）", "confidence": "置信度", "evidence": "判断依据",
}
GROUP_CN = {
    "G5_tok_rf": "随机森林 + 词级置信度（达到门槛）",
    "G5_tok_lr": "逻辑回归 + 词级置信度",
    "G5_blind_lr": "盲化基线（逻辑回归，仅输入可见特征）",
    "G5_blind_rf": "盲化基线（随机森林，仅输入可见特征）",
    "G4_blind_lr": "盲化 G4（逻辑回归）",
    "G4_blind_rf": "盲化 G4（随机森林）",
}

st.set_page_config(page_title="牙科全景片 · 误差传播研究演示", page_icon="🦷", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1400px;}
    .hero {background: linear-gradient(120deg,#0f3b5c,#1b6b8f 55%,#2e8b8b); color:#fff;
           border-radius:16px; padding:22px 28px; margin-bottom:14px;}
    .hero h1 {margin:0; font-size:30px; letter-spacing:.5px;}
    .hero p {margin:6px 0 0; color:#dff3ff; font-size:15px;}
    .kpi {background:#f4f8fb; border:1px solid #d9e6ef; border-radius:12px; padding:12px 14px;}
    .kpi .v {font-size:26px; font-weight:700; color:#0f3b5c;}
    .kpi .l {font-size:13px; color:#5a6b78;}
    .ok {color:#1f7a4d; font-weight:700;}
    .warn {color:#a86b00; font-weight:700;}
    .bad {color:#b23a34; font-weight:700;}
    code {font-size: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _font(size: int = 20):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "simhei.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_paths() -> dict:
    return yaml.safe_load((ROOT / "config" / "paths.yaml").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_detector(conf: float = 0.05) -> YoloDetector:
    det = YoloDetector(
        weights=str(YOLO_WEIGHTS),
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        imgsz=1024,
        conf=conf,
        iou=0.7,
        half=torch.cuda.is_available(),
        max_det=300,
        root=str(ROOT),
        dedupe_teeth=False,
    )
    try:
        det.warmup()
    except Exception:
        pass
    return det


@st.cache_resource(show_spinner=False)
def get_vlm() -> QwenBackend:
    return QwenBackend(str(VLM_MODEL), 702464, 200704, use_4bit=True)


class RoiScorer:
    """根尖周 ROI ResNet18（与训练时一致的 preprocess + hflip TTA）。"""

    def __init__(self, ckpt: Path, size: int = 384):
        import torchvision.models as models
        st_ = torch.load(ckpt, map_location="cpu", weights_only=False)
        size = int(st_.get("size", size))
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(m.fc.in_features, 1)
        m.load_state_dict(st_["state_dict"])
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = m.to(self.dev).eval()
        self.size = size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _batch(self, crops: list[np.ndarray], flip: bool) -> torch.Tensor:
        xs = []
        for c in crops:
            im = Image.fromarray(c, mode="L").convert("RGB").resize((self.size, self.size), Image.BILINEAR)
            if flip:
                im = ImageOps.mirror(im)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = (arr - self.mean) / self.std
            xs.append(torch.from_numpy(arr).permute(2, 0, 1))
        return torch.stack(xs).to(self.dev)

    @torch.no_grad()
    def score(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros(0, dtype=np.float32)
        ps = []
        for flip in (False, True):
            xs = self._batch(crops, flip)
            out = []
            for i in range(0, len(xs), 64):
                out.append(torch.sigmoid(self.model(xs[i:i + 64]).squeeze(1)))
            ps.append(torch.cat(out).cpu().numpy())
        return (0.5 * (ps[0] + ps[1])).astype(np.float32)


@st.cache_resource(show_spinner=False)
def get_roi() -> RoiScorer | None:
    if not ROI_CKPT.exists():
        return None
    try:
        return RoiScorer(ROI_CKPT)
    except Exception as exc:  # noqa: BLE001
        print(f"[roi] load failed: {exc}")
        return None


def square_crop(img: np.ndarray, box: tuple[float, float, float, float],
                margin: float = 0.15, size: int = 384) -> np.ndarray:
    H, W = img.shape[:2]
    x, y, w, h = box
    side = max(w, h) * (1.0 + 2 * margin)
    side = max(side, 8.0)
    cx, cy = x + w / 2.0, y + h / 2.0
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    side_i = int(round(side))
    canvas = np.zeros((side_i, side_i), dtype=np.uint8)
    sx1, sy1 = max(x1, 0), max(y1, 0)
    sx2, sy2 = min(x1 + side_i, W), min(y1 + side_i, H)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - y1: sy2 - y1, sx1 - x1: sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return np.asarray(Image.fromarray(canvas, mode="L").resize((size, size), Image.BILINEAR))


def run_detection(img_path: Path, tooth_thr: float, lesion_thr: float, use_roi: bool) -> dict:
    with Image.open(img_path) as im:
        W, H = im.size
        gray = np.asarray(im.convert("L"))
    rec = ImageRecord(image_id=Path(img_path).stem, path=str(img_path), width=W, height=H)
    det = get_detector(0.05)
    t0 = time.perf_counter()
    teeth_raw, lesions_raw, timing = det.detect(rec)
    teeth = [t for t in teeth_raw if t.confidence >= tooth_thr]
    lesions = [l for l in lesions_raw if l.confidence >= lesion_thr]
    roi_probs: list[float] = []
    if use_roi and lesions:
        roi = get_roi()
        if roi is not None:
            crops = [square_crop(gray, (l.bbox[0], l.bbox[1], l.bbox[2] - l.bbox[0], l.bbox[3] - l.bbox[1]))
                     for l in lesions]
            probs = roi.score(crops)
            roi_probs = [float(p) for p in probs]
            for l, p in zip(lesions, probs):
                if p >= ROI_THR:
                    l.category = "periapical_lesion"
    teeth_s, diags = localize(lesions, teeth, W, "guarded", P_PERTURB)
    rec.teeth, rec.lesions = teeth_s, lesions
    cards = []
    for l in lesions:
        if not l.tooth_id:
            continue
        try:
            cards.append(LC.build_card(rec, l))
        except Exception:
            continue
    return {
        "rec": rec, "diags": diags, "timing": timing, "roi_probs": roi_probs,
        "cards": cards, "det_ms": round((time.perf_counter() - t0) * 1000, 1),
        "img_path": str(img_path),
    }


def draw_boxes(rec: ImageRecord, path: Path, target_bbox=None, show_all_lesions: bool = True,
               orig_bbox=None) -> None:
    with Image.open(rec.path) as im:
        im = im.convert("RGB")
        dr = ImageDraw.Draw(im)
        f = _font(20)
        for t in rec.teeth:
            dr.rectangle([round(v) for v in t.bbox], outline=(60, 150, 230), width=3)
            dr.text((t.bbox[0] + 3, max(0, t.bbox[1] - 22)), f"{t.tooth_id}", fill=(40, 130, 220), font=f)
        if show_all_lesions:
            for l in rec.lesions:
                if target_bbox is not None and tuple(round(float(v), 1) for v in l.bbox) == tuple(
                        round(float(v), 1) for v in target_bbox):
                    continue
                dr.rectangle([round(v) for v in l.bbox], outline=(30, 170, 90), width=3)
                dr.text((l.bbox[0] + 3, l.bbox[1] + 3), f"{l.lesion_id} {l.category} {l.confidence:.2f}",
                        fill=(20, 150, 70), font=f)
        if orig_bbox is not None:
            dr.rectangle([round(v) for v in orig_bbox], outline=(230, 170, 20), width=4)
            dr.text((orig_bbox[0] + 3, max(0, orig_bbox[1] - 22)), "original", fill=(200, 140, 10), font=f)
        if target_bbox is not None:
            dr.rectangle([round(v) for v in target_bbox], outline=(220, 40, 40), width=6)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, optimize=True)


def lesion_label(l: Lesion) -> str:
    cat = f"{CATEGORY_CN.get(l.category, l.category)}（{l.category}）"
    tooth = f"{l.tooth_id} 号牙" if l.tooth_id else "未明确归属（uncertain）"
    return f"{l.lesion_id} · {cat} · {tooth} · 置信度 {l.confidence:.2f}"


def render_kpi(col, value: str, label: str) -> None:
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


# ------------------------------------------------------------------ 页头
st.markdown(
    '<div class="hero"><h1>🦷 牙科全景片 · 检测误差传播研究</h1>'
    '<p>计算机视觉（CV）检测 → 病灶卡 → 可控扰动（平移 / 缩放 / 文本牙位错配）→ 视觉语言大模型（VLM，Qwen2.5-VL-3B 4bit）→ 结构化输出与元数据</p></div>',
    unsafe_allow_html=True,
)

tab_demo, tab_result, tab_method = st.tabs(["📷 现场推理（真实模型）", "📊 实验结果", "🧪 方法与可靠性"])

# ------------------------------------------------------------------ Tab 1
with tab_demo:
    with st.expander("📖 中文术语小抄（看不懂英文缩写时展开）", expanded=False):
        st.markdown("""
- **YOLOv8s**：检测模型，在图上找出牙齿框和病灶框。
- **FDI 牙位**：国际通用的两位数字牙位编号，如 36 = 左下第一恒磨牙。
- **ROI**：感兴趣区域，这里指病灶周围裁出的小块，用来做二次复核。
- **置信度 / 阈值**：模型有多确定；低于阈值的结果会被丢掉。
- **VLM（Qwen2.5-VL）**：能看图并回答问题的大模型。
- **IoU**：两个框的重叠比例，越大越重合。
- **cross_boundary（跨界）**：病灶框中心越过两颗牙的分界线（也叫中线）。
- **JSON**：程序可读的结构化结果；键名保留英文是为和上下游接口对齐，界面会显示中文对照。
""")
    left, right = st.columns([0.34, 0.66], gap="large")
    with left:
        st.markdown("#### 1️⃣ 选择图像")
        sample_paths = [ROOT / "data" / "dentex" / "images" / f"{sid}.png" for sid in SAMPLE_IDS]
        sample_paths = [p for p in sample_paths if p.exists()]
        sample_names = [p.name for p in sample_paths]
        choice = st.selectbox("示例图像（DENTEX test）", sample_names, index=0, key="sample_choice")
        up = st.file_uploader("或上传一张全景片（png/jpg）", type=["png", "jpg", "jpeg"], key="uploader")
        if up is not None:
            up_path = UPLOAD_DIR / up.name
            up_path.write_bytes(up.getvalue())
            img_path = up_path
        else:
            img_path = ROOT / "data" / "dentex" / "images" / choice
        with st.expander("检测阈值 / ROI 复核", expanded=False):
            tooth_thr = st.slider("牙位置信度阈值", 0.05, 0.5, 0.05, 0.05, key="tooth_thr")
            lesion_thr = st.slider("病灶置信度阈值", 0.05, 0.5, 0.10, 0.025, key="lesion_thr")
            use_roi = st.checkbox("启用根尖周 ROI 复核（ResNet18）", value=True, key="use_roi")
            st.caption(f"ROI 阈值 = {ROI_THR}（验证集 val 上选出的 best-f1 冻结阈值；测试集 test 不参与调参）")
        detect_clicked = st.button("① 运行 CV 检测", type="primary", use_container_width=True)

        if detect_clicked:
            with st.spinner("YOLOv8s 推理 + 牙位-病灶配对中…"):
                try:
                    st.session_state["demo"] = run_detection(img_path, tooth_thr, lesion_thr, use_roi)
                except Exception as exc:  # noqa: BLE001
                    st.session_state["demo"] = None
                    st.error(f"检测失败：{exc}")

        demo = st.session_state.get("demo")
        if demo is not None and Path(demo["img_path"]).resolve() != img_path.resolve():
            demo = None
        sel_lesion = None
        sel_card = None
        sel_idx = None

        if demo is not None:
            rec: ImageRecord = demo["rec"]
            lesions = rec.lesions
            assigned = [l for l in lesions if l.tooth_id]
            if assigned:
                sel_idx = st.selectbox(
                    "2️⃣ 选择病灶（用于生成病灶卡）",
                    options=list(range(len(assigned))),
                    format_func=lambda i: lesion_label(assigned[i]),
                    key="lesion_sel",
                )
            else:
                sel_idx = None
                st.warning("未检测到可归属到牙位的病灶。可调低病灶阈值，或换一张图。")

            if sel_idx is not None:
                sel_lesion = assigned[sel_idx]
                sel_card = next((c for c in demo["cards"] if c["lesion_id"] == sel_lesion.lesion_id), None)
                if sel_card is None:
                    sel_card = LC.build_card(rec, sel_lesion)

                st.markdown("#### 3️⃣ 选择扰动")
                ptype_cn = st.selectbox(
                    "扰动类型",
                    ["无扰动（原图 + 原卡）", "平移扰动", "缩放扰动", "文本牙位错配"],
                    key="ptype",
                )
                ptype = {"无扰动（原图 + 原卡）": "none", "平移扰动": "translate",
                         "缩放扰动": "scale", "文本牙位错配": "mislabel"}[ptype_cn]
                direction, offset_pct, ratio, mis_mode = "horizontal", 10.0, 1.0, "gap2"
                if ptype == "translate":
                    direction = st.selectbox("方向", ["horizontal", "vertical", "diagonal_45"],
                                        format_func=lambda d: f"{DIRECTION_CN.get(d, d)}（{d}）", key="direction")
                    offset_pct = float(st.selectbox("相对病灶框宽度偏移", [0, 5, 10, 15, 20], index=2,
                                                    format_func=lambda v: f"{v}%", key="offset"))
                elif ptype == "scale":
                    ratio = float(st.selectbox("缩放比例（中心锚点）", [0.8, 0.9, 1.0, 1.1, 1.2], index=3,
                                               key="ratio"))
                elif ptype == "mislabel":
                    mis_cn = st.selectbox("错配类型", ["邻牙（轻度）", "跨牙位（重度）"], key="mis")
                    mis_mode = "adjacent" if mis_cn.startswith("邻牙") else "gap2"
                run_vlm_clicked = st.button("② 生成扰动 + 调用 Qwen2.5-VL", type="primary",
                                            use_container_width=True, key="run_vlm")
            else:
                ptype, direction, offset_pct, ratio, mis_mode = "none", "horizontal", 10.0, 1.0, "gap2"
                run_vlm_clicked = False
        else:
            run_vlm_clicked = False
            ptype, direction, offset_pct, ratio, mis_mode = "none", "horizontal", 10.0, 1.0, "gap2"
            sel_lesion = None

    with right:
        if demo is None:
            st.info("在左侧选择图像后点击 **① 运行 CV 检测**。第一次加载模型约需数十秒；之后同会话内已缓存。")
            st.image(str(img_path), caption="待检测图像", width="stretch")
        else:
            rec = demo["rec"]
            sel_lesion = sel_lesion if sel_idx is not None else None
            overlay_path = CACHE_DIR / f"{rec.image_id}_det.png"
            draw_boxes(rec, overlay_path, target_bbox=(sel_lesion.bbox if sel_lesion else None))
            top_cols = st.columns(4)
            render_kpi(top_cols[0], str(len(rec.teeth)), "检出牙位")
            render_kpi(top_cols[1], str(len(rec.lesions)), "检出病灶")
            render_kpi(top_cols[2], f"{demo['det_ms']:.0f} ms", "CV 耗时")
            render_kpi(top_cols[3], "YOLOv8s + ROI", "检测器")
            st.image(str(overlay_path), caption="CV 检测结果：蓝=牙位框，绿=病灶框，红=当前选中病灶",
                     width="stretch")
            if sel_lesion is not None:
                st.markdown("##### 📝 结构化病灶卡（文本版 / JSON 版一一对应）")
                c1, c2 = st.columns(2)
                with c1:
                    st.code(LC.render_card(sel_card), language="text")
                with c2:
                    st.json(sel_card, expanded=False)
                st.markdown("##### 检测详情（中文列名，括号里是接口英文字段）")
                rows = [{"病灶编号（lesion_id）": l.lesion_id,
                         "类别（category）": f"{CATEGORY_CN.get(l.category, l.category)}（{l.category}）",
                         "归属牙位（fdi_tooth）": l.tooth_id if l.tooth_id else "不确定",
                         "置信度（confidence）": round(float(l.confidence), 3),
                         "配对状态（pairing_status）": PAIR_CN.get(l.pairing_status, l.pairing_status),
                         "配对得分（pairing_score）": None if l.pairing_score is None else round(float(l.pairing_score), 3),
                         "ROI 根尖周概率（roi_p）": (round(demo["roi_probs"][i], 3) if i < len(demo["roi_probs"]) else None)}
                        for i, l in enumerate(rec.lesions)]
                st.dataframe(rows, width="stretch", hide_index=True)
                st.caption("字段说明：配对状态 assigned=已归属 / uncertain=不确定；ROI 根尖周概率越接近 1，越可能是根尖周病灶。")

        if demo is not None and sel_lesion is not None and run_vlm_clicked:
            rec = demo["rec"]
            cfg = {"perturb": {"type": ptype, "direction": direction, "offset_pct": offset_pct,
                               "scale_ratio": ratio, "mislabel_to": mis_mode}}
            try:
                with st.spinner("生成扰动并调用 Qwen2.5-VL（4bit）推理中…首次可能需要加载模型 ~20s"):
                    t0 = time.perf_counter()
                    row, new_card, new_text, new_bbox = PL.apply_perturb(rec, sel_lesion, sel_card, cfg,
                                                                         rec.width, rec.height)
                    pert_img = CACHE_DIR / f"{rec.image_id}_{ptype}_{int(time.time())}.png"
                    draw_boxes(rec, pert_img, target_bbox=new_bbox, orig_bbox=sel_lesion.bbox)
                    prompt = PL.build_prompt(PROMPT_TEMPLATE, new_text, "")
                    backend = get_vlm()
                    out = backend.run(str(pert_img), prompt, max_new_tokens=96)
                    raw = out["raw"]
                    parsed, err = parse_output(raw)
                    total_ms = round((time.perf_counter() - t0) * 1000, 1)
                st.session_state["vlm_result"] = {
                    "row": row, "old_text": LC.render_card(sel_card), "new_text": new_text,
                    "new_card": new_card, "bbox": new_bbox, "pert_img": str(pert_img), "raw": raw,
                    "parsed": parsed, "parse_err": err, "backend": out, "total_ms": total_ms,
                    "img_path": demo["img_path"],
                }
            except Exception as exc:  # noqa: BLE001
                st.session_state["vlm_result"] = None
                st.error(f"扰动/VLM 阶段失败（已记录，不中断）：{exc}")

        vres = st.session_state.get("vlm_result")
        if demo is not None and vres is not None and vres.get("img_path") == demo["img_path"]:
            st.divider()
            st.markdown("#### 🤖 视觉语言模型（VLM）推理结果")
            v1, v2 = st.columns([0.55, 0.45], gap="large")
            with v1:
                st.image(vres["pert_img"], caption="扰动后的图（红框 = 扰动后病灶框；这是视觉语言模型实际看到的图）",
                         width="stretch")
                st.markdown("**扰动后病灶卡（文本）**")
                st.code(vres["new_text"], language="text")
            with v2:
                ok = vres["parsed"] is not None
                status_html = '<span class="ok">成功</span>' if ok else '<span class="bad">失败</span>'
                st.markdown(f"**JSON 解析结果**：{status_html}", unsafe_allow_html=True)
                if ok:
                    parsed = vres["parsed"]
                    field_rows = []
                    for k, v in parsed.items():
                        val = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                        field_rows.append({"字段（接口英文名）": k,
                                           "中文含义": VLM_FIELD_CN.get(k, "（未登记字段）"),
                                           "本次回答": val})
                    st.dataframe(field_rows, width="stretch", hide_index=True)
                    with st.expander("原始 JSON（英文键名，程序对接用）", expanded=False):
                        st.json(parsed, expanded=True)
                    st.caption("键名是《JSON 接口规范 v1》定的，不能改成中文；中文含义见上表。")
                else:
                    st.code(vres["raw"], language="text")
                st.caption(f"解析错误（parse_err）= {vres['parse_err']}｜生成词数（tokens）= {vres['backend']['tokens_out']}")
                st.markdown("**元数据（中文列名，括号里是接口英文字段）**")
                meta_raw = {k: v for k, v in vres["row"].items()}
                meta_raw["vlm_total_ms"] = vres["backend"]["total_ms"]
                meta_raw["vram_peak_gb"] = vres["backend"]["vram_peak_gb"]
                meta_raw["total_wall_ms"] = vres["total_ms"]
                meta = {f"{META_CN.get(k, k)}（{k}）": v for k, v in meta_raw.items()}
                st.dataframe([meta], width="stretch", hide_index=True)
                st.caption("括号内是导出 CSV/JSON 时的固定英文字段名；中文列名只用于屏幕展示。")

# ------------------------------------------------------------------ Tab 2
with tab_result:
    st.markdown("### 核心结果（第一轮 R1 冻结数字 + 第二轮 R2 增量优化）")
    try:
        M = json.loads((ROOT / "final" / "report" / "metrics.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        M = {}
        st.warning(f"metrics.json 读取失败：{exc}")

    r2 = M.get("r2", {})
    bs = r2.get("baseline", {})
    A = r2.get("A_roi", {})
    Bt = r2.get("B_token", {})
    groups = Bt.get("groups", [])
    disc = {d["model"]: d for d in Bt.get("discrimination", []) if "model" in d}
    g5_row = next((g for g in groups if g.get("group") == "G5_tok_rf"), {})
    g5_disc = disc.get("G5_tok_rf", {})
    blind_row = next((g for g in groups if g.get("group") == "G5_blind_lr"), {})
    blind_disc = disc.get("G5_blind_lr", {})
    c_metrics = r2.get("C_yolov8s", {}).get("test", {})
    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, f"{float(bs.get('detector_test_lesion_recall_025', 0))*100:.1f}%", "YOLOv8n 病灶召回率（置信度阈值 0.25，基线）")
    render_kpi(c2, f"{float(A.get('roi_auroc', 0))*100:.1f}%", "根尖周 ROI 分类 AUROC（测试集 n=540）")
    render_kpi(c3, f"{float(g5_disc.get('auroc', 0))*100:.1f}%", "G5 词级置信度特征 AUROC（测试集）")
    render_kpi(c4, f"{float(g5_row.get('reviewed_error', 0))*100:.1f}%",
               "复核后错误率（只人工复核 20%，G5_tok_rf）")
    st.caption(
        f"词级特征：Qwen2.5-VL-3B 4bit 对 1911 条历史输出逐词（token）重新打分（740 条测试 / 1171 条训练）。"
        f" G5_blind 盲化基线（不用词级特征）AUROC = {float(blind_disc.get('auroc', 0))*100:.1f}%，"
        f"复核后错误率 = {float(blind_row.get('reviewed_error', 0))*100:.1f}%；"
        f"加入词级置信度后 AUROC = {float(g5_disc.get('auroc', 0))*100:.1f}%，"
        f"复核后错误率 = {float(g5_row.get('reviewed_error', 0))*100:.1f}%。"
    )
    with st.expander("📖 指标与英文缩写小抄", expanded=False):
        st.markdown("""
- **AUROC**：把“容易错”的样本排在前面、把“不容易错”的排在后面的能力；0.5 = 抛硬币，1.0 = 全排对。
- **AP / mAP50**：检测/分类的平均精度；mAP50 是“预测框和真值框重叠 IoU ≥ 0.5 才算命中”时的综合分。
- **token**：大模型输出时的一个个词 / 子词；这里用模型给每个词的概率和熵（不确定性）当特征。
- **G5_tok_rf**：最终版本——随机森林（一种集成树模型）+ 词级置信度特征；“复核后错误率”指只人工复核风险最高的 20% 后，剩余样本的错误率。
- **joint 命中**：同一颗牙的“牙位”和“病灶类别”同时答对才算命中。
- **R1 / R2**：第一轮冻结结论 / 第二轮增量优化结论。
""")


    c5, c6, c7, c8 = st.columns(4)
    render_kpi(c5, f"{float(A.get('roi_auroc', 0)):.3f} / {float(A.get('roi_ap', 0)):.3f}",
               "ROI AUROC / AP（ResNet18 分类器，测试集）")
    render_kpi(c6, "7/28", "根尖周联合命中（牙位+类别都对，测试集；noflip 基线 0/28）")
    render_kpi(c7, "10/28", "根尖周定位命中（测试集，保守口径，未达标 ≥10/28）")
    render_kpi(c8, f"{float(c_metrics.get('mAP50', 0)):.3f}",
               "YOLOv8s 测试集 mAP50（验证集 0.390）")
    st.markdown(
        f"**R2 优化结果**：A 根尖周 ROI（AUROC {float(A.get('roi_auroc', 0)):.3f}，AP {float(A.get('roi_ap', 0)):.3f}）｜"
        f"B token 置信度（G5_tok_rf：复核后错误率 {float(g5_row.get('reviewed_error', 0))*100:.1f}%，"
        f"相对降幅 {float(g5_row.get('rel_reduction', 0))*100:.1f}%）｜"
        f"C YOLOv8s（test mAP50 {float(c_metrics.get('mAP50', 0)):.3f}，val 0.390）｜"
        f"D 冲突机制（D1 无卡 vs 错卡 FDI 正确率 20.8% vs 1.4%）"
    )
    st.divider()
    st.markdown("#### 关键图表")

    def _show_fig(name: str, caption: str) -> None:
        p = ROOT / "final" / "report" / "figures" / name
        if p.exists():
            st.image(str(p), caption=caption, width="stretch")
        else:
            st.caption(f"（缺少图 {name}）")

    f1, f2 = st.columns(2)
    with f1:
        _show_fig("fig1_h1_arms.png", "H1（假设1）：各扰动组的错误率 / 跨边界率")
    with f2:
        _show_fig("fig3_h2_groups.png", "H2（假设2）：可靠性门控各组复核后错误率")
    f3, f4 = st.columns(2)
    with f3:
        _show_fig("fig2_e8_curve.png", "E8：病灶卡字号 → 大模型响应曲线")
    with f4:
        _show_fig("fig4_deploy_funnel.png", "部署漏斗：检测阈值 → 召回率")
    with st.expander("H2 可靠性分组表（测试集 test）"):
        rows = []
        for g in groups:
            gname = g.get("group")
            rows.append({"组别（group）": gname,
                         "组别说明": GROUP_CN.get(gname, "（其他对照/消融组）"),
                         "复核后错误率 %（reviewed_error_pct）": round(100 * g.get("reviewed_error", 0), 2),
                         "复核比例（review_rate）": g.get("review_rate", 0),
                         "相对降幅 %（rel_reduction_pct）": round(100 * g.get("rel_reduction", 0), 2)})
        st.dataframe(rows, width="stretch", hide_index=True)
        st.caption("复核后错误率 = 只人工复核风险最高的 20% 后，剩余样本的错误率；相对降幅 = 相对基线的下降比例。")
    st.caption("完整指标以《R2_优化成果报告.md》《与文献对比_进步性说明.md》与 final/report/metrics.json 为准。")

# ------------------------------------------------------------------ Tab 3
with tab_method:
    st.markdown("### 方法路线：误差如何传播，怎样度量并抑制")
    st.markdown(
        """
**1️⃣ CV 检测（YOLOv8s，noflip 微调）**
- DENTEX 多类标注转 YOLO：32 个 FDI 牙位 + 4 类病灶（龋齿 caries / 深龋 deep_caries / 阻生牙 impacted_tooth / 根尖周病灶 periapical_lesion）
- 测试集 103 张、mAP50 = 0.321（val 0.390）；病灶召回 @conf0.25 = 72.3%，@conf0.5 = 40.8%
- 根尖周 ROI 二阶段：ResNet18 对候选框做二次复核（测试集 AUROC 0.921 / AP 0.648）
- 牙位-病灶配对：`guarded`（带中线守卫的配对策略）；拿不准标 `uncertain`（不确定），不强行归属

**2️⃣ 可控扰动与元数据（第三周冻结）**
- 平移（相对于病灶框宽度 0/5/10/15/20%，水平/垂直/45°）、缩放（0.8–1.2 中心锚点）、文本牙位错配（邻牙/跨牙位）
- 每样本输出 14 字段元数据 + `perturb_id`（扰动样本唯一编号）；跨边界判定用牙位框垂直中线（相邻牙分界线），固定规则可复现

**3️⃣ H1（扰动→错误率）与 H2（可靠性门控）**
- H1：跨边界是否增加错误（跨边界率与错误率随扰动剂量上升；Fisher/MH 检验 + 分层）
- H2：用 7 个盲区几何/图像特征 + 词级置信度（token logprob/entropy，即每个词的概率与不确定性）学习"错误风险"，按 20% 复核率比较
- token（词级）特征组：`G5_tok_rf` 测试集 AUROC 0.6608 / 复核后错误率 20.10%（相对降 24.1%）；v3 扩展特征为负结果，如实报告

**关键限制（直接写进报告，不回避）**
- 检测器规模小、数据有限：测试集 mAP50 0.321 尚不能与文献最优（SOTA）相比；本工作贡献是**误差传播机制与度量/控制方法**，不是新的 SOTA 模型
- 根尖周测试集阳性仅 28 例，置信区间宽；A 目标的"召回 ≥10/28"存在 3 个阈值口径差异，论文中按保守口径报告（8/28）
- 人工盲评（让人独立读片判断有无根尖周病灶）未回收，人工正确性基线缺失；后续需完成盲评才能闭合"人工 vs 模型"的对照
        """
    )
    st.info("想复现：见 `docs/运行手册.md` 与 `README.md`；UI 现场推理使用冻结权重，不改变任何实验结论。")

st.markdown("---")
st.caption("演示界面（Demo UI）· 模型权重与数据均为本地文件，推理离线运行 · 结果自动写入 demo_live/cache")
