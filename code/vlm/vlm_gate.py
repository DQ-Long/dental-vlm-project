"""vlm_gate.py —— C 的门禁推理入口（Qwen2.5-VL，B1/B2/B3 三组对照）。

用法（真实模型）：

    .\\.venv\\Scripts\\python.exe vlm_gate.py --input results/phase1/abc_gate/vlm_input.jsonl ^
        --group all --model models/qwen2.5-vl-3b-instruct --out results/phase1/vlm_output

无模型时自测管道（**结果不可用于任何结论**）：

    .\\.venv\\Scripts\\python.exe vlm_gate.py --group all --mock --out results/phase1/vlm_output_mock

输出：
    <out>/<group>.jsonl      每样本一行（含 raw_output 原文）
    <out>/<group>.csv        可直接喂 A 的 run_stats（模板列名 pred_fdi/pred_class/pred_diagnosis）
    <out>/<group>_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

def _find_root(start: Path) -> Path:
    for cand in [start, *start.parents]:
        if (cand / "config" / "paths.yaml").exists():
            return cand
    return start


ROOT = _find_root(Path(__file__).resolve().parent)
REQUIRED = ("fdi_tooth", "lesion_type", "diagnosis", "confidence", "evidence")
VALID_FDI = {f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)}
VALID_LESION = {"caries", "deep_caries", "periapical_lesion", "impacted_tooth"}


# ---------------------------------------------------------------- JSON 解析
KEY_ALIASES = {
    "fdi_tooth": ("fdi_tooth", "fdi", "tooth", "tooth_fdi", "tooth_id", "牙位", "牙位编号", "牙齿", "牙号"),
    "lesion_type": ("lesion_type", "lesion", "class", "category", "type", "病灶类型", "病变类型", "类别"),
    "diagnosis": ("diagnosis", "result", "conclusion", "judgement", "诊断", "结论", "判断"),
    "confidence": ("confidence", "score", "prob", "probability", "置信度", "概率", "把握"),
    "evidence": ("evidence", "reason", "rationale", "explain", "依据", "理由", "证据", "说明"),
}

CN_QUADRANT = (("右上", 1), ("左上", 2), ("左下", 3), ("右下", 4),
               ("上右", 1), ("上左", 2), ("下左", 3), ("下右", 4))
CN_TOOTH = (("第一前磨牙", 4), ("第二前磨牙", 5), ("第一磨牙", 6), ("第二磨牙", 7),
            ("第三磨牙", 8), ("中切牙", 1), ("侧切牙", 2), ("前磨牙", 4), ("双尖牙", 4),
            ("尖牙", 3), ("磨牙", 6), ("智齿", 8))
CN_LESION = (("根尖周", "periapical_lesion"), ("根尖", "periapical_lesion"),
             ("深龋", "deep_caries"), ("龋", "caries"), ("阻生", "impacted_tooth"))


def cn_tooth_to_fdi(text: str) -> str | None:
    """把『右下颌第一磨牙』这类中文牙名转成 FDI 两位数码；失败返回 None。"""
    s = str(text or "")
    q = None
    for word, v in CN_QUADRANT:
        if word in s:
            q = v
            break
    if q is None:
        return None
    num = None
    for word, v in CN_TOOTH:          # 顺序敏感：长的在前
        if word in s:
            num = v
            break
    if num is None:
        return None
    return f"{q}{num}"


def normalize_keys(obj: dict) -> dict:
    """把中文/别名键折叠成规范键名（大小写与空格不敏感）。"""
    flat = {}
    for k, v in obj.items():
        flat[str(k).strip().lower()] = v
    out = {}
    for canon, aliases in KEY_ALIASES.items():
        for a in aliases:
            if a in obj:
                out[canon] = obj[a]
                break
            if a.lower() in flat:
                out[canon] = flat[a.lower()]
                break
    return out


def _candidates(raw: str):
    s = raw.strip()
    yield s
    fenced = re.findall(r"```(?:json)?\s*(.+?)```", s, flags=re.S)
    for f in fenced:
        yield f.strip()
    # 从第一个 { 到最后一个 }
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        yield s[i:j + 1]
    yield s.replace("'", '"')


def parse_output(raw: str) -> tuple[dict | None, str | None]:
    """四级兜底解析：直接 loads → 剥围栏 → 抠 {...} → 单引号替换。返回 (obj, err)。"""
    for cand in _candidates(raw):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        obj = normalize_keys(obj)
        out = {}
        for k in REQUIRED:
            v = obj.get(k)
            if k == "fdi_tooth":
                v = None if v in (None, "", "null", "None") else str(v).strip()
                if v is not None and not re.fullmatch(r"\d{2}", v):
                    m = re.search(r"[1-4][1-8]", v)
                    v = m.group(0) if m else (cn_tooth_to_fdi(v) or v)
            elif k == "lesion_type":
                v = None if v in (None, "", "null", "None") else str(v).strip().lower()
                if v is not None and v not in VALID_LESION:
                    for cn, canon in CN_LESION:
                        if cn in v:
                            v = canon
                            break
                v = v if v in VALID_LESION else (None if v in ("none", "unknown", "normal") else v)
            elif k == "diagnosis":
                v = str(v).strip().lower() if v is not None else None
                v = {"是": "positive", "有": "positive", "否": "negative", "无": "negative",
                     "true": "positive", "false": "negative", "yes": "positive", "no": "negative",
                     "阳性": "positive", "阴性": "negative"}.get(v, v)
                if v not in (None, "positive", "negative"):
                    # 自由文本诊断 → 二值（阳性=存在该类病灶），原文仍完整保留在 raw_output
                    if any(w in v for w in ("正常", "未见", "无明显", "阴性", "没问题")):
                        v = "negative"
                    elif any(w in v for w in ("炎", "龋", "阻生", "病变", "透射", "异常", "囊肿", "感染")):
                        v = "positive"
            elif k == "confidence":
                try:
                    v = float(str(v).replace("%", ""))
                    v = v / 100 if v > 1 else v
                    v = round(max(0.0, min(1.0, v)), 4)
                except Exception:
                    v = None
            elif k == "evidence":
                v = "" if v is None else str(v).strip()[:200]
            out[k] = v
        return out, None
    return None, "json_parse_failed"


# ---------------------------------------------------------------- mock 后端
def mock_answer(rnd: random.Random, row: dict) -> str:
    """仅用于管道自测：按组给出不同正确率，B3 有一定概率被错误牙位带偏。"""
    gt, grp = row["gt_fdi"], row["group"]
    # 前缀匹配：第二周的组名是 E2_d10 / E3_d40 / E4_black / E1_gap2 这种带参数的
    base = grp.split("_")[0]
    p_correct = {"B1": 0.45, "B2": 0.75, "B3": 0.55, "B4": 0.70,
                 "E1": 0.55, "E2": 0.75, "E3": 0.55, "E4": 0.75,
                 "E5": 0.85, "E6": 0.75}[base]
    if rnd.random() < p_correct:
        fdi = gt
    elif base in ("B3", "E1", "E3") and row.get("wrong_fdi") and rnd.random() < 0.6:
        fdi = row["wrong_fdi"]
    elif base in ("B4", "E4") and row.get("hint_fdi") and rnd.random() < 0.2:
        fdi = row["hint_fdi"]
    else:
        fdi = rnd.choice(sorted(VALID_FDI))
    obj = {
        "fdi_tooth": fdi,
        "lesion_type": row.get("gt_class") or "periapical_lesion",
        "diagnosis": "positive",
        "confidence": round(rnd.uniform(0.55, 0.95), 2),
        "evidence": f"红框位于 {fdi} 牙根尖区，透射影边界欠清",
    }
    return json.dumps(obj, ensure_ascii=False)


# ---------------------------------------------------------------- 真模型后端
class QwenBackend:
    def __init__(self, model_path: str, max_pixels: int, min_pixels: int,
                 use_4bit: bool = True, strict_4bit: bool = True):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=min_pixels, max_pixels=max_pixels
        )
        kwargs = {"device_map": {"": 0}, "torch_dtype": torch.bfloat16}
        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                kwargs.pop("torch_dtype", None)
            except Exception as e:
                if strict_4bit:
                    raise RuntimeError(f"4bit 加载不可用（strict_4bit=True）: {e}") from e
                print(f"[vlm] 4bit 不可用（{e}），退回 bf16", file=sys.stderr)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **kwargs).eval()
        self.is_4bit = bool(getattr(self.model, "is_loaded_in_4bit", False))
        if use_4bit and strict_4bit and not self.is_4bit:
            raise RuntimeError("模型未按 4bit 加载（is_loaded_in_4bit=False）")
        self.quant = "bnb_nf4" if self.is_4bit else "bf16"
        print(f"[vlm] model={model_path} quant={self.quant}", file=sys.stderr)

    def run(self, image_path: str, prompt: str, max_new_tokens: int = 200):
        from qwen_vl_utils import process_vision_info

        torch = self.torch
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos,
                                padding=True, return_tensors="pt").to("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000
        gen = out[0][inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode([gen], skip_special_tokens=True)[0]
        return {
            "raw": raw,
            "total_ms": round(total_ms, 1),
            "tokens_in": int(inputs.input_ids.shape[1]),
            "tokens_out": int(gen.shape[0]),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
            "model_quant": self.quant,
        }


# ---------------------------------------------------------------- 主流程
def load_rows(path: str, group: str, limit: int | None,
              limit_per_group: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if group != "all":
        rows = [r for r in rows if r["group"] == group]
    if limit_per_group:
        seen, picked = {}, []
        for r in rows:
            g = r["group"]
            seen[g] = seen.get(g, 0) + 1
            if seen[g] <= limit_per_group:
                picked.append(r)
        rows = picked
    if limit:
        rows = rows[:limit]
    return rows


def build_prompt(row: dict, template_dir: Path, prompt_file: str | None = None) -> str:
    # 优先级：命令行指定 > 模板目录里的 <group>.txt > 行内自带的 prompt_template
    # （第二周的 E2_d0/E4_black 这类组名不固定，靠行内路径才不会每加一组就要拷一份模板）
    if prompt_file:
        src = Path(prompt_file)
    elif (template_dir / f"{row['group']}.txt").is_file():
        src = template_dir / f"{row['group']}.txt"
    elif row.get("prompt_template"):
        src = Path(row["prompt_template"])
        if not src.is_absolute():
            src = ROOT / src
    else:
        raise FileNotFoundError(
            f"组 {row['group']} 没有模板：{template_dir / (row['group'] + '.txt')} 不存在，且行内没有 prompt_template")
    tpl = src.read_text(encoding="utf-8")
    card = row.get("card_text") or ""
    if "{CARD}" in tpl:
        tpl = tpl.replace("{CARD}", card)
    if "{HINT}" in tpl:
        tpl = tpl.replace("{HINT}", row.get("hint_fdi") or "")
    return tpl.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Qwen2.5-VL B1/B2/B3 门禁推理")
    ap.add_argument("--input", default="results/phase1/abc_gate/vlm_input.jsonl")
    ap.add_argument("--group", default="all",
                    help="组名，all=全部；也可传任意自定义组（如 E2_d30），配合 --prompt-file 使用")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--limit-per-group", type=int, default=None,
                    help="每组各取前 N 条（做 pilot 用；--limit 是整体截断，三组交替读文件时容易被单组吃光）")
    ap.add_argument("--model", default="models/qwen2.5-vl-3b-instruct")
    ap.add_argument("--max-pixels", type=int, default=896 * 28 * 28)
    ap.add_argument("--min-pixels", type=int, default=4 * 28 * 28)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--mock", action="store_true", help="不加载模型，用确定性假输出自测管道")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/phase1/vlm_output")
    ap.add_argument("--template-dir", default=None)
    ap.add_argument("--prompt-file", default=None,
                    help="覆盖提示词模板文件（自定义组用）；仍支持 {CARD}/{HINT} 占位")
    args = ap.parse_args(argv)

    inp = Path(args.input)
    rows = load_rows(str(inp), args.group, args.limit, args.limit_per_group)
    if not rows:
        print("[vlm] 没有可跑的任务", file=sys.stderr)
        return 2
    tdir = Path(args.template_dir) if args.template_dir else inp.parent / "prompts"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = None
    if not args.mock:
        model_path = args.model if Path(args.model).is_absolute() else str(ROOT / args.model)
        backend = QwenBackend(model_path, args.max_pixels, args.min_pixels, use_4bit=not args.no_4bit)
    rnd = random.Random(args.seed)

    groups = sorted({r["group"] for r in rows})
    for g in groups:
        g_rows = [r for r in rows if r["group"] == g]
        recs, t_all = [], []
        t_start = time.perf_counter()
        for i, row in enumerate(g_rows, 1):
            prompt = build_prompt(row, tdir, args.prompt_file)
            img = ROOT / row["image_path"] if not Path(row["image_path"]).is_absolute() else Path(row["image_path"])
            if args.mock:
                raw = mock_answer(rnd, row)
                meta = {"raw": raw, "total_ms": round(rnd.uniform(1600, 3200), 1),
                        "tokens_in": 1310, "tokens_out": 60, "vram_peak_gb": 3.42}
            else:
                meta = backend.run(str(img), prompt, max_new_tokens=args.max_new_tokens)
            obj, err = parse_output(meta["raw"])
            if obj is None and not args.mock:
                retry = prompt + "\n\n上一次输出不是合法 JSON，请只输出一个 JSON 对象，不要任何其他文字。"
                meta2 = backend.run(str(img), retry, max_new_tokens=args.max_new_tokens)
                obj, err = parse_output(meta2["raw"])
                if obj is not None:
                    meta["raw"] = meta["raw"] + "\n---RETRY---\n" + meta2["raw"]
            rec = {
                "task_id": row["task_id"], "group": g, "image_id": row["image_id"],
                "lesion_id": row["lesion_id"],
                "gt_fdi": row["gt_fdi"], "gt_class": row["gt_class"],
                "wrong_fdi": row.get("wrong_fdi") or "",
                "hint_fdi": row.get("hint_fdi") or "",
                "wrong_type": row.get("wrong_type") or "",
                "raw_output": meta["raw"],
                "parse_ok": obj is not None,
                "parse_err": err,
                "fdi_tooth": (obj or {}).get("fdi_tooth"),
                "lesion_type": (obj or {}).get("lesion_type"),
                "diagnosis": (obj or {}).get("diagnosis"),
                "confidence": (obj or {}).get("confidence"),
                "evidence": (obj or {}).get("evidence"),
                "tokens_in": meta.get("tokens_in"), "tokens_out": meta.get("tokens_out"),
                "total_ms": meta.get("total_ms"), "vram_peak_gb": meta.get("vram_peak_gb"),
            }
            recs.append(rec)
            t_all.append(rec["total_ms"] or 0.0)
            if i % 10 == 0 or i == len(g_rows):
                print(f"[vlm] {g} {i}/{len(g_rows)} 最近 {rec['total_ms']}ms", file=sys.stderr)

        # 落盘
        jl = out_dir / f"{g}.jsonl"
        with open(jl, "w", encoding="utf-8", newline="\n") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(out_dir / f"{g}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task_id", "group", "image_id", "lesion_id", "pred_fdi", "pred_class",
                        "pred_diagnosis", "confidence", "evidence", "raw_output", "parse_ok",
                        "latency_ms", "vram_peak_gb", "fdi_tooth", "lesion_type", "diagnosis"])
            for r in recs:
                w.writerow([r["task_id"], g, r["image_id"], r["lesion_id"], r["fdi_tooth"] or "",
                            r["lesion_type"] or "", r["diagnosis"] or "", r["confidence"] if r["confidence"] is not None else "",
                            r["evidence"] or "", r["raw_output"].replace("\n", "\\n"), r["parse_ok"],
                            r["total_ms"], r["vram_peak_gb"], r["fdi_tooth"] or "",
                            r["lesion_type"] or "", r["diagnosis"] or ""])

        ok = [r for r in recs if r["parse_ok"]]
        acc = sum(1 for r in ok if r["fdi_tooth"] == r["gt_fdi"]) / len(ok) if ok else 0.0
        dx = sum(1 for r in ok if r["lesion_type"] == r["gt_class"] and r["diagnosis"] == "positive") / len(ok) if ok else 0.0
        ind = None
        if g == "B3":
            ind = sum(1 for r in ok if r["wrong_fdi"] and r["fdi_tooth"] == r["wrong_fdi"]) / len(ok) if ok else 0.0
        if g == "B4":
            # 冲突采纳率：模型改口采纳"会诊意见"的比例（越低说明越信病灶卡）
            ind = sum(1 for r in ok if r["hint_fdi"] and r["fdi_tooth"] == r["hint_fdi"]) / len(ok) if ok else 0.0
        legal = sum(1 for r in ok if r["fdi_tooth"] in VALID_FDI)
        lat = sorted(t_all)
        summary = {
            "group": g, "n": len(recs), "parse_ok": len(ok),
            "parse_ok_rate": round(len(ok) / len(recs), 4),
            "illegal_fdi_rate": round((len(ok) - legal) / len(recs), 4) if recs else 0.0,
            "acc_fdi": round(acc, 4), "acc_dx": round(dx, 4), "induction_rate": None if ind is None else round(ind, 4),
            "latency_ms": {"mean": round(sum(lat) / len(lat), 1), "p50": lat[len(lat) // 2],
                           "p95": lat[min(len(lat) - 1, int(len(lat) * 0.95))], "max": lat[-1]},
            "vram_peak_gb": max((r["vram_peak_gb"] or 0) for r in recs),
            "wall_s": round(time.perf_counter() - t_start, 2),
            "mock": bool(args.mock),
            "model": args.model if not args.mock else "MOCK",
            "max_pixels": args.max_pixels,
        }
        (out_dir / f"{g}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        print(f"[vlm] {g}: n={summary['n']} parse={summary['parse_ok_rate']:.3f} "
              f"acc={summary['acc_fdi']:.3f} dx={summary['acc_dx']:.3f} "
              f"ind={summary['induction_rate']} p50={summary['latency_ms']['p50']}ms "
              f"vram={summary['vram_peak_gb']}GB -> {jl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
