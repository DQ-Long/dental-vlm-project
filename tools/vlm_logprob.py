# -*- coding: utf-8 -*-
"""B1: 对 H2 已生成的输出做 teacher-forcing，提取 token logprob（不重新生成）。

用法:
  python tools/vlm_logprob.py --limit 5                 # 冒烟
  python tools/vlm_logprob.py                            # h2_test + h2_train 全部
  python tools/vlm_logprob.py --dirs h2_test_full        # 只跑 test
输出:
  results/phase3/vlm_logprob/{dir}.jsonl  （可断点续跑：按 task_id 跳过）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "vlm"))
from vlm_gate import QwenBackend  # noqa: E402

TEMPLATE = ROOT / "results" / "phase2" / "inputs" / "prompts" / "E3.txt"
FDI_RE = re.compile(r'fdi_tooth\\?"\s*:\s*\\?"?\s*([1-4][1-8])')


def build_prompt(row: dict, batch_dir: Path) -> str:
    card = (batch_dir / "lesions_cards" / f"{row['image_id']}__{row['unit_id']}__{row['arm']}.txt")
    tpl = TEMPLATE.read_text(encoding="utf-8")
    return tpl.replace("{CARD}", card.read_text(encoding="utf-8")).strip()


def score_one(backend, row: dict, batch_dir: Path) -> dict:
    from qwen_vl_utils import process_vision_info

    torch = backend.torch
    img = batch_dir / "perturbations" / f"{row['image_id']}__{row['unit_id']}__{row['arm']}.jpg"
    prompt = build_prompt(row, batch_dir)
    messages = [{"role": "user", "content": [{"type": "image", "image": str(img)},
                                             {"type": "text", "text": prompt}]}]
    text = backend.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = backend.processor(text=[text], images=images, videos=videos,
                               padding=True, return_tensors="pt").to("cuda")
    tok = backend.processor.tokenizer
    enc = tok(row["raw"], add_special_tokens=False, return_offsets_mapping=True)
    ans_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if not ans_ids:
        return {"error": "empty_answer"}
    L = int(inputs.input_ids.shape[1])
    A = len(ans_ids)
    full_ids = torch.cat([inputs.input_ids, torch.tensor([ans_ids], device=inputs.input_ids.device)], dim=1)
    full_mask = torch.ones_like(full_ids)
    fwd = {k: v for k, v in inputs.items() if k in ("pixel_values", "image_grid_thw", "pixel_values_videos",
                                                    "video_grid_thw", "second_per_grid_ts")}
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = backend.model(input_ids=full_ids, attention_mask=full_mask, **fwd)
        logits = out.logits[0, L - 1: L - 1 + A].float()
        logp_all = torch.log_softmax(logits, dim=-1)
        ans = torch.tensor(ans_ids, device=logits.device)
        lp = logp_all.gather(1, ans.unsqueeze(1)).squeeze(1).cpu().numpy().astype(np.float64)
        ent = -(logp_all.exp() * logp_all).sum(-1).cpu().numpy().astype(np.float64)
        del out, logits, logp_all
    ms = (time.perf_counter() - t0) * 1000
    raw = row["raw"]
    fdi_feat = {"fdi_char_found": False, "fdi_logprob": None, "fdi_prob": None, "fdi_n_tokens": 0}
    m = FDI_RE.search(raw)
    if m:
        s, e = m.start(1), m.end(1)
        idx = [i for i, (a, b) in enumerate(offsets) if b > s and a < e]
        if idx:
            fdi_feat = {"fdi_char_found": True, "fdi_logprob": float(lp[idx].sum()),
                        "fdi_prob": float(np.exp(lp[idx].sum())), "fdi_n_tokens": len(idx)}
    return {
        "task_id": row["task_id"], "image_id": row["image_id"], "unit_id": row["unit_id"], "arm": row["arm"],
        "pred_fdi": row.get("pred_fdi"), "pred_lesion": row.get("pred_lesion"),
        "pred_diag": row.get("pred_diag"), "confidence": row.get("confidence"),
        "gt_fdi": row.get("gt_fdi"), "gt_lesion": row.get("gt_lesion"),
        "wrong_fdi": row.get("wrong_fdi"), "neighbor": row.get("neighbor"), "sign": row.get("sign"),
        "cross_boundary": row.get("cross_boundary"), "iou": row.get("iou"),
        "parse_ok": row.get("parse_ok"), "status": row.get("status"),
        "n_prompt_tokens": L, "n_answer_tokens": A,
        "mean_logprob": float(lp.mean()), "sum_logprob": float(lp.sum()), "min_logprob": float(lp.min()),
        "mean_entropy": float(ent.mean()), "max_entropy": float(ent.max()),
        "mean_prob": float(np.exp(lp).mean()),
        "vlm_quant": getattr(backend, "quant", None),
        **fdi_feat,
        "fwd_ms": round(ms, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="h2_test_full,h2_train_full")
    ap.add_argument("--batch-root", default="results/phase3", help="批处理结果根目录（R3 用 results/phase4/r3_7b）")
    ap.add_argument("--out", default="results/phase3/vlm_logprob")
    ap.add_argument("--limit", type=int, default=0, help="每个 batch 最多处理多少条（冒烟用）")
    ap.add_argument("--model", default="models/qwen2.5-vl-3b-instruct")
    ap.add_argument("--max-pixels", type=int, default=702464)
    ap.add_argument("--min-pixels", type=int, default=100352)
    args = ap.parse_args()

    out_root = ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    backend = QwenBackend(str(ROOT / args.model), args.max_pixels, args.min_pixels, use_4bit=True)
    t_all = time.time()
    for name in [d.strip() for d in args.dirs.split(",") if d.strip()]:
        batch_dir = ROOT / args.batch_root / name
        outp = out_root / f"{name}.jsonl"
        done: set[str] = set()
        if outp.exists():
            for line in outp.open(encoding="utf-8"):
                try:
                    done.add(json.loads(line)["task_id"])
                except Exception:
                    pass
        rows = []
        for f in sorted((batch_dir / "vlm_output").glob("*.jsonl")):
            for line in f.open(encoding="utf-8"):
                if line.strip():
                    rows.append(json.loads(line))
        # 去重，保持首现顺序
        uniq, seen = [], set()
        for r in rows:
            if r["task_id"] not in seen:
                seen.add(r["task_id"])
                uniq.append(r)
        todo = [r for r in uniq if r["task_id"] not in done]
        if args.limit:
            todo = todo[: args.limit]
        print(f"[logprob] {name}: total={len(uniq)} done={len(done)} todo={len(todo)}", flush=True)
        with outp.open("a", encoding="utf-8", newline="\n") as fh:
            for i, r in enumerate(todo, 1):
                try:
                    rec = score_one(backend, r, batch_dir)
                    rec["batch"] = name
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                except Exception as e:  # noqa: BLE001
                    fh.write(json.dumps({"task_id": r["task_id"], "error": repr(e)[:300], "batch": name},
                                        ensure_ascii=False) + "\n")
                    fh.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"[logprob] {name} {i}/{len(todo)} ({time.time() - t_all:.0f}s)", flush=True)
    print(f"[logprob] done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
