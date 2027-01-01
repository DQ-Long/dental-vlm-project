"""开工前探针：确定性 / 盲测可行性 / 样本去重规模。全部只读，不产出正式实验。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("code/vlm")))
sys.path.insert(0, str(Path("code/cv")))

ROOT = Path(".").resolve()
rows = [json.loads(l) for l in open("results/phase1/abc_gate/vlm_input.jsonl", encoding="utf-8")]
b2 = [r for r in rows if r["group"] == "B2"]
print(f"[1] gate 单元 {len(b2)}，唯一(图,框) {len({(r['image_id'], r['lesion_id'].split('_')[0]) for r in b2})}")

# 宽包去重规模
import collections

wide = Path("results/phase1/cv_output_dentex_wide/detection")
uniq, per = set(), collections.Counter()
for f in wide.glob("*.json"):
    d = json.load(open(f, encoding="utf-8"))
    for les in d["lesions"]:
        if les["category"] != "periapical_radiolucency":
            continue
        uniq.add((d["image_id"], tuple(les["bbox"])))
        per[d["image_id"]] += 1
print(f"[2] 宽包 periapical 病灶 {sum(per.values())}，唯一(图,框) {len(uniq)}，图数 {len(per)}")

# 确定性 + 盲测可行性
import vlm_gate as V

card = b2[0]["card_text"]
img = str(ROOT / b2[0]["image_path"])
backend = V.QwenBackend("models/qwen2.5-vl-3b-instruct", 896 * 28 * 28, 4 * 28 * 28, use_4bit=True)
prompt = (Path("results/phase1/abc_gate/prompts/B2.txt").read_text(encoding="utf-8")
          .replace("{CARD}", card))
a1 = backend.run(img, prompt, max_new_tokens=96)
a2 = backend.run(img, prompt, max_new_tokens=96)
print(f"[3] 确定性：{'SAME' if a1['raw'] == a2['raw'] else 'DIFF'} | {a1['raw'][:80]!r}")

# 整图贴黑（E4-A）：只给卡，看看是否仍答卡
from PIL import Image

blank = ROOT / "results" / "_probe_blank.png"
im = Image.open(img).convert("RGB")
Image.new("RGB", im.size, (0, 0, 0)).save(blank)
b1 = backend.run(str(blank), prompt, max_new_tokens=96)
print(f"[4] 贴黑图回答 {b1['raw'][:80]!r}")
print(f"    gt={b2[0]['gt_fdi']}（若答案仍是 gt，说明纯文本即可复现）")

# 病灶牙涂抹（E4-B）
rec = json.load(open(ROOT / "results/phase1/cv_output_dentex/detection" / f"{b2[0]['image_id']}.json", encoding="utf-8"))
les = [l for l in rec["lesions"] if l["lesson_id" if False else "lesion_id"] == b2[0]["lesion_id"]][0]
x1, y1, x2, y2 = [int(v) for v in les["bbox"]]
im2 = im.copy()
from PIL import ImageDraw

ImageDraw.Draw(im2).rectangle([x1, y1, x2, y2], fill=(30, 30, 30))
masked = ROOT / "results" / "_probe_masked.png"
im2.save(masked)
b2r = backend.run(str(masked), prompt, max_new_tokens=96)
print(f"[5] 病灶牙涂抹后回答 {b2r['raw'][:80]!r}")
for p in (blank, masked):
    p.unlink(missing_ok=True)
