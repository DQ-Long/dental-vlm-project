"""端到端单图流水线：一张全景片 → 检测 → 病灶卡 → 扰动 → Qwen2.5-VL → 解析 → 落盘。

设计原则（对齐《JSON接口规范v1》与 C 的推理脚本，见 docs/接口对齐问题清单.md）：

1. **一次只处理一张图**，但每一步都单独落盘：出问题时能定位到"检测错了"还是"卡错了"还是"模型错了"，
   不会像批量脚本那样只剩一个失败计数。
2. **检测后端可换**（`detect.backend`）：
   - `gt`：读 B 已产出的 `detection/<image_id>.json`（数据集内图片，可复现、可对账）；
   - `none`：不做检测，直接用配置里给的 `tooth_fdi` / `lesion_bbox`（外部图片或人工指定）；
   - `yolo`：现场跑 YOLOv8 权重（目前是 COCO 权重，只证明链路通，不产出牙科语义）。
3. **失败不吞**：每个阶段用 `_stage()` 包一层，异常写进 `meta.json.failures` 和 `run.log`，
   退出码 4，但已经产出的文件全部保留。
4. **字段名一次写对**：输出直接复用接口规范里的名字（`bbox` 用 `[x,y,w,h]`、`fdi_tooth`、
   `perturb_id`），下游 A 统计 / C 复核都不需要再改名。

用法：
    python code/pipeline/pipeline.py --image data/dentex/images/train_162.png
    python code/pipeline/pipeline.py --image data/dentex/images/train_162.png \
        --config code/pipeline/config.json --perturb-type scale --scale-ratio 0.8
    python code/pipeline/pipeline.py --image ... --no-vlm        # 只跑到扰动，省显存
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "cv"))
sys.path.insert(0, str(ROOT / "code" / "vlm"))

from PIL import Image, ImageDraw, ImageFont

import lesion_card as LC
from utils import boundary as B
from utils import geometry as G
from utils.metadata import make_perturb_id
from utils.store import load_json, record_from_json

META_FIELDS = [
    "source_image_id", "perturb_id", "perturb_type", "perturb_param",
    "bbox_original", "bbox_perturbed", "iou_before_after", "center_offset_px",
    "scale_ratio", "cross_boundary", "edge_clip", "original_tooth", "perturbed_tooth",
    "detection_confidence",
]


def _font(size: int = 22):
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _xywh(b) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in b)
    return [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Run:
    """一次单图运行的上下文：收集阶段耗时、失败与日志。"""

    def __init__(self, out_dir: Path):
        self.out = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.stages: list[dict] = []
        self.failures: list[dict] = []
        self.log_lines: list[str] = []
        self.t0 = time.perf_counter()

    def log(self, msg: str) -> None:
        line = f"[{_now()}] {msg}"
        self.log_lines.append(line)
        print(line)

    def stage(self, name: str, fn, *a, **kw):
        """跑一个阶段；成功记耗时，失败记 traceback 并返回 None。"""
        t = time.perf_counter()
        try:
            val = fn(*a, **kw)
            ms = (time.perf_counter() - t) * 1000
            self.stages.append({"stage": name, "ok": True, "ms": round(ms, 1)})
            return val
        except Exception as e:  # noqa: BLE001 - 流水线必须记录而不是崩
            ms = (time.perf_counter() - t) * 1000
            self.stages.append({"stage": name, "ok": False, "ms": round(ms, 1)})
            self.failures.append({
                "stage": name, "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=3),
            })
            self.log(f"!! 阶段 {name} 失败：{type(e).__name__}: {e}")
            return None

    def finish(self) -> None:
        self.total_ms = round((time.perf_counter() - self.t0) * 1000, 1)

    def write_log(self) -> None:
        (self.out / "run.log").write_text("\n".join(self.log_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 各阶段
def load_detection(iid: str, cfg: dict):
    """gt 后端：直接读 B 的检测 JSON。"""
    path = ROOT / cfg["paths"]["detection_dir"] / f"{iid}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"没有检测结果 {path}；如果这张图不在数据集里，请把 detect.backend 设为 'none'")
    return record_from_json(load_json(path))


def detect_yolo(image_path: Path, cfg: dict):
    """yolo 后端：现跑权重（COCO 权重只用于证明链路通）。"""
    from ultralytics import YOLO

    d = cfg["detect"]
    model = YOLO(str(ROOT / d["weights"]))
    res = model.predict(str(image_path), imgsz=int(d["imgsz"]), conf=float(d["conf"]),
                        device=d["device"], verbose=False)[0]
    with Image.open(image_path) as im:
        w, h = im.size
    rec = record_from_json({
        "image_id": image_path.stem, "path": str(image_path), "width": w, "height": h,
        "teeth": [], "lesions": [], "errors": [],
    })
    names = res.names
    for i, bx in enumerate(res.boxes):
        xyxy = [float(v) for v in bx.xyxy[0].tolist()]
        conf = float(bx.conf[0])
        cls = names[int(bx.cls[0])]
        rec.lesions.append(_mk_lesion(f"L{i + 1}", cls, xyxy, conf))
    rec.errors.append({"stage": "detect_yolo",
                       "note": "COCO 权重，类别不是牙科语义；仅证明链路"})
    return rec


def _mk_lesion(lid, cat, bbox, conf):
    from utils.types import Lesion

    return Lesion(lesion_id=lid, category=cat, bbox=G.to_bbox(bbox), confidence=conf)


def pick_lesion(rec, cfg: dict):
    """选目标病灶：配置指定 > 有牙位归属的根尖周 > 任意有归属的 > 第一个。"""
    want = (cfg.get("perturb") or {}).get("lesion_id")
    if want:
        for les in rec.lesions:
            if les.lesion_id == want:
                return les
        raise KeyError(f"配置里指定的 lesion_id={want} 不在本图检测结果中")
    if not rec.lesions:
        raise ValueError("检测结果里没有病灶框")
    pool = [l for l in rec.lesions if l.pairing_status == "assigned"] or rec.lesions
    peri = [l for l in pool if "periapical" in l.category]
    return (peri or pool)[0]


def make_card(rec, les):
    card = LC.build_card(rec, les)
    return card, LC.render_card(card)


def apply_perturb(rec, les, card, cfg: dict, image_w: int, image_h: int):
    """返回 (perturb_row, new_card, new_text, new_bbox)。"""
    p = cfg.get("perturb") or {}
    ptype = p.get("type", "translate")
    bbox = list(les.bbox)
    new_bbox = bbox
    iou_after, offset, ratio = 1.0, 0.0, 1.0
    cross = "n/a"
    clipped: list[str] = []
    tooth = card["tooth_fdi"]
    new_tooth = tooth
    param = 0

    if ptype == "translate":
        direction = p.get("direction", "horizontal")
        pct = float(p.get("offset_pct", 10))
        lw = G.width(bbox)
        dx, dy = G.offset_vector(direction, pct, lw)
        new_bbox, clipped = G.shift_bbox(bbox, dx, dy, image_w, image_h)
        iou_after = G.iou(bbox, new_bbox)
        offset = G.center_offset_px(bbox, new_bbox)
        sign = 1 if dx > 0 else (-1 if dx < 0 else 0)
        tooth_obj = rec.tooth_by_id(tooth)
        judged = B.judge_with_neighbor(rec, tooth_obj, bbox, new_bbox, sign) if (sign and tooth_obj) else None
        cross = "n/a" if judged is None else ("true" if judged.get("cross_boundary") else "false")
        param = int(pct)
    elif ptype == "scale":
        ratio = float(p.get("scale_ratio", 1.1))
        box, dirs = G.scale_bbox_about_center(bbox, ratio, image_w, image_h)
        new_bbox, clipped = box, dirs
        iou_after = G.iou(bbox, new_bbox)
        offset = G.center_offset_px(bbox, new_bbox)
        param = int(round(ratio * 100))
    elif ptype == "mislabel":
        mode = p.get("mislabel_to", "adjacent")
        sys.path.insert(0, str(ROOT / "tools"))
        from build_week2_inputs import gap2_target, nearest_side

        tooth_obj = rec.tooth_by_id(tooth)
        if mode == "gap2":
            target = gap2_target(rec, tooth)
        else:
            _sign, nb, _sep = nearest_side(rec, tooth_obj) if tooth_obj else (1, None, None)
            target = nb.tooth_id if nb else ""
        if not target:
            raise ValueError(f"牙位 {tooth} 找不到可替换的邻牙（mode={mode}）")
        new_tooth = target
        param = 2 if mode == "gap2" else 1
    else:  # none
        ptype, param = "none", 0

    new_les = type(les)(lesion_id=les.lesion_id, category=les.category, bbox=G.to_bbox(new_bbox),
                        confidence=les.confidence, tooth_id=les.tooth_id,
                        pairing_status=les.pairing_status, distance_px=les.distance_px,
                        overlap_ratio=les.overlap_ratio, pairing_score=les.pairing_score,
                        score_margin=les.score_margin, source=les.source)
    new_card = LC.build_card(rec, new_les, tooth_override=new_tooth if new_tooth != tooth else None)
    new_text = LC.render_card(new_card)
    row = {
        "source_image_id": rec.image_id,
        "perturb_id": make_perturb_id(rec.image_id, les.lesion_id, ptype, param),
        "perturb_type": ptype,
        "perturb_param": param,
        "bbox_original": [round(float(v), 1) for v in bbox],
        "bbox_perturbed": [round(float(v), 1) for v in new_bbox],
        "iou_before_after": round(float(iou_after), 4),
        "center_offset_px": round(float(offset), 3),
        "scale_ratio": round(float(ratio), 4),
        "cross_boundary": cross,
        "edge_clip": bool(clipped),
        "edge_clip_sides": ",".join(clipped) if clipped else "",
        "original_tooth": tooth,
        "perturbed_tooth": new_tooth,
        "detection_confidence": round(float(les.confidence or 0), 4),
    }
    return row, new_card, new_text, new_bbox


def draw_overlay(rec, box, path: Path) -> None:
    src = Path(rec.path) if Path(rec.path).is_file() else ROOT / rec.path
    with Image.open(src) as im:
        im = im.convert("RGB")
        dr = ImageDraw.Draw(im)
        f = _font(22)
        for t in rec.teeth:
            dr.rectangle([round(v) for v in t.bbox], outline=(70, 150, 230), width=3)
            dr.text((t.bbox[0] + 4, t.bbox[1] + 2), t.tooth_id, fill=(70, 150, 230), font=f)
        dr.rectangle([round(v) for v in box], outline=(220, 40, 40), width=7)
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, optimize=True)


def build_prompt(template_path: Path, card_text: str, hint: str = "") -> str:
    tpl = template_path.read_text(encoding="utf-8")
    return tpl.replace("{CARD}", card_text.strip()).replace("{HINT}", hint)


def infer(backend, image_path: Path, prompt: str, cfg: dict) -> dict:
    v = cfg.get("vlm") or {}
    return backend.run(str(image_path), prompt, max_new_tokens=int(v.get("max_new_tokens", 96)))


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CV→VLM 单图端到端流水线")
    ap.add_argument("--image", default=None, help="全景片路径")
    ap.add_argument("--serve", default=None,
                    help="服务化模式：从样本清单（csv，需含 image_path 列）连续处理多张，模型只加载一次")
    ap.add_argument("--serve-n", type=int, default=6, help="服务化模式处理多少张（默认 6）")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--out", default=None, help="覆盖 config 里的 output 目录")
    ap.add_argument("--perturb-type", default=None, choices=["none", "translate", "scale", "mislabel"])
    ap.add_argument("--offset-pct", type=float, default=None)
    ap.add_argument("--scale-ratio", type=float, default=None)
    ap.add_argument("--lesion-id", default=None)
    ap.add_argument("--no-vlm", action="store_true", help="跳过 VLM（只验 CV 链路，省显存）")
    ap.add_argument("--model", default=None, help="覆盖 VLM 权重目录")
    ap.add_argument("--detection-dir", default=None, help="覆盖 paths.detection_dir（gt 后端用）")
    ap.add_argument("--cards-dir", default=None, help="覆盖 paths.cards_dir")
    args = ap.parse_args(argv)

    if args.serve:
        return _serve(args)
    if not args.image:
        print("[pipeline] 需要 --image 或 --serve", file=sys.stderr)
        return 2

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg.setdefault("perturb", {})
    if args.perturb_type:
        cfg["perturb"]["type"] = args.perturb_type
    if args.offset_pct is not None:
        cfg["perturb"]["offset_pct"] = args.offset_pct
    if args.scale_ratio is not None:
        cfg["perturb"]["scale_ratio"] = args.scale_ratio
    if args.lesion_id:
        cfg["perturb"]["lesion_id"] = args.lesion_id
    if args.detection_dir:
        cfg["paths"]["detection_dir"] = args.detection_dir
    if args.cards_dir:
        cfg["paths"]["cards_dir"] = args.cards_dir

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = (Path.cwd() / image_path).resolve()
    if not image_path.is_file():
        print(f"[pipeline] 图片不存在：{image_path}", file=sys.stderr)
        return 2
    iid = image_path.stem

    out_root = ROOT / (args.out or cfg["paths"]["out_dir"])
    run_dir = out_root / f"{iid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run = Run(run_dir)
    run.log(f"== {iid} | perturb={cfg['perturb'].get('type')} | backend={cfg['detect']['backend']}")

    # 1) 检测
    backend_name = cfg["detect"]["backend"]
    t = time.perf_counter()
    if backend_name == "gt":
        rec = run.stage("detect", load_detection, iid, cfg)
    elif backend_name == "none":
        rec = run.stage("detect", _rec_from_config, iid, image_path, cfg)
    elif backend_name == "yolo":
        rec = run.stage("detect", detect_yolo, image_path, cfg)
    else:
        run.log(f"!! 未知 detect.backend={backend_name}")
        return 2
    if rec is None:
        return _bail(run, out_root, iid, 3)

    with Image.open(image_path if Path(rec.path).is_file() else ROOT / rec.path) as im:
        img_w, img_h = im.size
    rec.width, rec.height = img_w, img_h
    run.log(f"检测完成：牙位 {len(rec.teeth)} 个、病灶 {len(rec.lesions)} 个（{img_w}x{img_h}）")
    (run_dir / "detection.json").write_text(
        json.dumps({"image_id": rec.image_id, "image_path": rec.path, "width": img_w, "height": img_h,
                    "teeth": [{"tooth_id": t.tooth_id, "bbox": list(t.bbox)} for t in rec.teeth],
                    "lesions": [{"lesion_id": l.lesion_id, "category": l.category, "bbox": list(l.bbox),
                                 "confidence": l.confidence, "tooth_id": l.tooth_id,
                                 "pairing_status": l.pairing_status} for l in rec.lesions]},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) 病灶卡
    les = run.stage("pick_lesion", pick_lesion, rec, cfg)
    if les is None:
        return _bail(run, out_root, iid, 3)
    built = run.stage("card", make_card, rec, les)
    if built is None:
        return _bail(run, out_root, iid, 3)
    card, card_text = built
    (run_dir / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "card.txt").write_text(card_text + "\n", encoding="utf-8")
    run.log(f"病灶卡：{les.lesion_id} → {card['tooth_fdi']} / {card['lesion_category']}")

    # 3) 扰动
    pert = run.stage("perturb", apply_perturb, rec, les, card, cfg, img_w, img_h)
    if pert is None:
        return _bail(run, out_root, iid, 3)
    row, new_card, new_text, new_bbox = pert
    (run_dir / "perturbation.json").write_text(json.dumps(
        {"meta": row, "card_perturbed_text": new_text}, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "card_perturbed.txt").write_text(new_text + "\n", encoding="utf-8")
    run.log(f"扰动：{row['perturb_type']} #{row['perturb_param']} iou={row['iou_before_after']} "
            f"cross={row['cross_boundary']} clip={row['edge_clip']}")

    # 4) 叠加图（红框=扰动后框，蓝框=牙位）
    overlay = run_dir / "overlay.png"
    if cfg.get("export", {}).get("overlay", True):
        run.stage("overlay", draw_overlay, rec, new_bbox, overlay)

    # 5) VLM
    vlm_raw, parsed, parse_err = "", None, "skipped"
    if not args.no_vlm:
        model_path = ROOT / (args.model or cfg["paths"]["vlm_model"])
        if not model_path.is_dir():
            run.log(f"!! 权重目录不存在：{model_path}")
            run.failures.append({"stage": "vlm", "error": f"model_missing: {model_path}"})
        else:
            v = cfg.get("vlm") or {}
            backend = run.stage("load_model", _load_backend, str(model_path), v)
            if backend is not None:
                tpl = ROOT / cfg["paths"]["prompt_template"]
                prompt = build_prompt(tpl, new_text)
                (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
                res = run.stage("vlm", infer, backend, overlay, prompt, cfg)
                if res is not None:
                    vlm_raw = res["raw"]
                    (run_dir / "vlm_raw.txt").write_text(vlm_raw, encoding="utf-8")
                    from vlm_gate import parse_output

                    parsed, parse_err = parse_output(vlm_raw)
                    run.log(f"VLM：{res['total_ms']}ms tokens_in={res['tokens_in']} "
                            f"out={res['tokens_out']} vram={res['vram_peak_gb']}GB parse={parse_err or 'ok'}")
                    (run_dir / "vlm_meta.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                           encoding="utf-8")

    # 6) 汇总
    run.finish()
    meta = {
        "schema": "pipeline_run_v1",
        "image_id": iid,
        "image_path": str(image_path),
        "image_size": [img_w, img_h],
        "config": cfg,
        "lesion_id": les.lesion_id,
        "perturb": row,
        "card": card,
        "vlm": {
            "raw": vlm_raw,
            "parsed": parsed,
            "parse_error": parse_err,
            "correct_fdi": bool(parsed and parsed.get("fdi_tooth") == row["perturbed_tooth"]),
        },
        "stages": run.stages,
        "total_ms": run.total_ms,
        "failures": run.failures,
        "finished_at": _now(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    run.write_log()

    _append_summary(out_root, {
        "run_id": run_dir.name, "image_id": iid, "perturb_type": row["perturb_type"],
        "perturb_param": row["perturb_param"], "parsed_ok": parsed is not None,
        "pred_fdi": (parsed or {}).get("fdi_tooth", ""), "pred_class": (parsed or {}).get("lesion_type", ""),
        "pred_diag": (parsed or {}).get("diagnosis", ""), "total_ms": run.total_ms,
        "vlm_ms": next((s["ms"] for s in run.stages if s["stage"] == "vlm"), ""),
        "failures": len(run.failures),
    })

    print(f"[pipeline] 完成 {run.total_ms} ms -> {run_dir}")
    return 0 if not run.failures else 4


def _rec_from_config(iid: str, image_path: Path, cfg: dict):
    """none 后端：外部图/人工指定，不跑检测器。"""
    from utils.types import Tooth

    d = cfg.get("detect") or {}
    fdi = str(d.get("tooth_fdi") or "").strip()
    bbox = d.get("lesion_bbox")
    if not fdi or not bbox:
        raise KeyError("detect.backend='none' 时必须在 config 里给 detect.tooth_fdi 和 detect.lesion_bbox")
    with Image.open(image_path) as im:
        w, h = im.size
    rec = record_from_json({"image_id": iid, "path": str(image_path), "width": w, "height": h,
                            "teeth": [], "lesions": [], "errors": []})
    tb = d.get("tooth_bbox") or bbox
    rec.teeth.append(Tooth(tooth_id=fdi, bbox=G.to_bbox(tb), confidence=1.0, source="manual"))
    les = _mk_lesion("L1", d.get("lesion_category", "periapical_radiolucency"), bbox, 1.0)
    les.tooth_id, les.pairing_status = fdi, "assigned"
    rec.lesions.append(les)
    return rec


_BACKEND_CACHE: dict = {}


def _load_backend(model_path: str, v: dict):
    """加载 VLM 后端。**同进程内按 (权重, 分辨率, 量化) 缓存**——服务化模式下这是"冷启动只付一次"的关键。"""
    from vlm_gate import QwenBackend

    key = (model_path, int(v.get("max_pixels", 702464)), int(v.get("min_pixels", 200704)),
           bool(v.get("use_4bit", True)))
    if key in _BACKEND_CACHE:
        return _BACKEND_CACHE[key]
    be = QwenBackend(model_path, max_pixels=key[1], min_pixels=key[2], use_4bit=key[3])
    _BACKEND_CACHE[key] = be
    return be


def _bail(run: Run, out_root: Path, iid: str, code: int) -> int:
    run.finish()
    run.write_log()
    (run.out / "meta.json").write_text(json.dumps(
        {"schema": "pipeline_run_v1", "image_id": iid, "stages": run.stages,
         "total_ms": run.total_ms, "failures": run.failures, "aborted": True,
         "finished_at": _now()}, ensure_ascii=False, indent=2), encoding="utf-8")
    _append_summary(out_root, {"run_id": run.out.name, "image_id": iid, "perturb_type": "",
                               "perturb_param": "", "parsed_ok": False, "pred_fdi": "", "pred_class": "",
                               "pred_diag": "", "total_ms": run.total_ms, "vlm_ms": "",
                               "failures": len(run.failures)})
    print(f"[pipeline] 中止（退出码 {code}），见 {run.out / 'run.log'}")
    return code


def _append_summary(out_root: Path, row: dict) -> None:
    import csv

    path = out_root / "summary.csv"
    new = not path.exists()
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def _serve(args) -> int:
    """服务化模式（M5）：模型只加载一次，连续处理 N 张，输出冷/热时延对照。

    单次调用 `--image` 时，每次进程重启都要重付 ~18–19 s 的权重加载（显存 2.6 GB 也是每次重占）；
    演示或"演示+批量"混合场景下这会直接撞 15 s 预算。本模式把加载摊到 N 张上，
    并在 `serve_report.json` 里分开记录 cold（第 1 张，含加载）与 warm（后续）时延。
    """
    import csv as _csv

    man = Path(args.serve)
    if not man.is_absolute():
        man = (Path.cwd() / man).resolve()
    if not man.is_file():
        print(f"[serve] 清单不存在：{man}", file=sys.stderr)
        return 2
    rows = list(_csv.DictReader(man.open(encoding="utf-8-sig")))
    rows = rows[: max(1, args.serve_n)]
    if not rows:
        print("[serve] 清单为空", file=sys.stderr)
        return 2

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_root = ROOT / (args.out or cfg["paths"]["out_dir"])
    extra = []
    if args.model:
        extra += ["--model", args.model]
    if args.perturb_type:
        extra += ["--perturb-type", args.perturb_type]
    if args.no_vlm:
        extra += ["--no-vlm"]
    if args.detection_dir:
        extra += ["--detection-dir", args.detection_dir]
    if args.cards_dir:
        extra += ["--cards-dir", args.cards_dir]
    out_dir = str(ROOT / (args.out or cfg["paths"]["out_dir"]))
    extra += ["--out", out_dir]

    recs, worst = [], 0
    t_all = time.perf_counter()
    for i, r in enumerate(rows, start=1):
        p = r.get("image_path") or r.get("image") or ""
        t0 = time.perf_counter()
        rc = main(["--image", p, "--config", args.config] + extra)
        dt = (time.perf_counter() - t0) * 1000
        recs.append({"i": i, "image_id": Path(p).stem, "rc": rc,
                     "wall_ms": round(dt, 1), "cold": i == 1})
        worst = max(worst, rc)
        print(f"[serve] {i}/{len(rows)} {Path(p).stem} {dt:.0f} ms rc={rc}")

    warm = sorted(x["wall_ms"] for x in recs if not x["cold"])
    rep = {
        "n": len(recs),
        "cold_ms": recs[0]["wall_ms"],
        "warm_p50_ms": warm[len(warm) // 2] if warm else None,
        "warm_max_ms": warm[-1] if warm else None,
        "amortized_ms": round(sum(x["wall_ms"] for x in recs) / len(recs), 1),
        "total_s": round(time.perf_counter() - t_all, 1),
        "backend_instances": len(_BACKEND_CACHE),
        "worst_rc": worst,
        "per_image": recs,
        "note": "cold 含权重加载；warm 为同进程内后续图片；amortized = 全部/张数",
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "serve_report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"[serve] cold={rep['cold_ms']} ms, warm_p50={rep['warm_p50_ms']} ms, "
          f"摊销={rep['amortized_ms']} ms/张 -> {out_root / 'serve_report.json'}")
    return 0 if worst in (0, 4) else worst


if __name__ == "__main__":
    raise SystemExit(main())
