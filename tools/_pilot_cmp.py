import json, glob
from pathlib import Path
pilot=[json.loads(l) for l in open('results/phase4/r3_7b/pilot/vlm_output/pilot.jsonl',encoding='utf-8') if l.strip()]
base={}
for d in ['results/phase3/h1_full/vlm_output','results/phase3/h2_test_full/vlm_output']:
    for p in glob.glob(d+'/*.jsonl'):
        for l in open(p,encoding='utf-8'):
            if not l.strip(): continue
            r=json.loads(l); base[r['task_id']]=r
rows=[]
for r in pilot:
    b=base.get(r['task_id'])
    rows.append((r['group'],r['image_id'],r['gt_fdi'],(r['parsed'] or {}).get('fdi_tooth'), None if b is None else b.get('pred_fdi'), r['fdi_correct'], None if b is None else (b.get('pred_fdi')==r['gt_fdi'])))
print('{'*0)
for x in rows: print(x)
print('matched',sum(1 for x in rows if x[4] is not None))
print('7B',sum(bool(x[5]) for x in rows),'3B',sum(bool(x[6]) for x in rows if x[6] is not None))
