"""方案2 可行性预估（只读现有产物，不改任何生产代码）。"""
import statistics as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "cv"))
from utils import boundary as B, store as S

det = "results/phase1/cv_output/detection"
rows = []
for f in S.iter_detection_files(det):
    rec = S.record_from_json(S.load_json(f))
    for les in rec.lesions:
        if not les.tooth_id:
            continue
        tooth = next(t for t in rec.teeth if t.tooth_id == les.tooth_id)
        cx = (les.bbox[0] + les.bbox[2]) / 2
        best = None
        for dx in (1, -1):
            nb = B.select_neighbor(rec, tooth, dx)
            if nb is None:
                continue
            sep = B.separator_x(tooth.bbox, nb.bbox)
            d = abs(cx - sep)
            if best is None or d < best[0]:
                best = (d, dx)
        if best is None:
            continue
        rows.append(dict(iid=rec.image_id, lid=les.lesion_id,
                         lw=les.bbox[2]-les.bbox[0],
                         tw=tooth.bbox[2]-tooth.bbox[0],
                         dist=best[0], sign=best[1]))

print("病灶数(可判定) =", len(rows))
print(f"牙位框宽 中位 {st.median(r['tw'] for r in rows):.0f}px | 病灶框宽 中位 {st.median(r['lw'] for r in rows):.0f}px")
print(f"到分界线距离 中位 {st.median(r['dist'] for r in rows):.0f}px | 最小 {min(r['dist'] for r in rows):.0f}px")
print()
print("档位 | 位移px(中位) | 占病灶宽%(中位) | 可跨界病灶 | 占比")
for pct in (1,2,3,4,5,6,8,10,12,15,20):
    sh = [pct/100*r['tw'] for r in rows]
    cross = sum(1 for r,s in zip(rows,sh) if s >= r['dist'])
    print(f"{pct:>3}% | {st.median(sh):>9.1f} | {st.median([s/r['lw']*100 for r,s in zip(rows,sh)]):>13.1f} | {cross:>10} | {cross/len(rows)*100:>5.1f}%")
