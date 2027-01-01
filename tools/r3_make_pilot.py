import json
from pathlib import Path
ROOT=Path(r'F:/dental-vlm-project')
H1=ROOT/'results/phase3/h1_full'
PROD=ROOT/'results/phase3/perturbations_full'
rows=[]
for f in sorted((H1/'vlm_output').glob('*.jsonl')):
    for line in f.open(encoding='utf-8'):
        if line.strip(): rows.append(json.loads(line))
print('h1 rows',len(rows))
def pick(pred, n=5, group=''):
    out=[]; seen=set()
    for r in rows:
        if not pred(r): continue
        if r['image_id'] in seen: continue
        tid=r['task_id']
        if not (PROD/'perturbations'/f'{tid}.jpg').exists() or not (PROD/'lesions_cards'/f'{tid}.txt').exists():
            continue
        out.append({'task_id':tid,'group':group,'image_id':r['image_id'],'lesion_id':r['unit_id'],
            'gt_fdi':r['gt_fdi'],'gt_class':r['gt_lesion'],'wrong_fdi':r.get('wrong_fdi') or '',
            'hint_fdi':'','wrong_type':'',
            'image_path':str((PROD/'perturbations'/f'{tid}.jpg').relative_to(ROOT)),
            'card_text':(PROD/'lesions_cards'/f'{tid}.txt').read_text(encoding='utf-8'),
            'source_arm':r['arm'],'cross_boundary':bool(r.get('cross_boundary')),
            'iou':r.get('iou'),'center_offset_px':r.get('center_offset_px'),
            'prompt_template':'results/phase2/inputs/prompts/E3.txt'})
        seen.add(r['image_id'])
        if len(out)>=n: break
    return out
sets={}
sets['correct_card']=pick(lambda r:r['arm']=='ctrl',5,'correct_card')
sets['wrong_card']=pick(lambda r:r['arm']=='mis_adj',5,'wrong_card')
sets['h1_cross']=pick(lambda r:r['arm'].startswith('tr') and r.get('cross_boundary'),5,'h1_cross')
sets['h1_nocross']=pick(lambda r:r['arm'].startswith('tr') and not r.get('cross_boundary'),5,'h1_nocross')
allrows=[]
for k,v in sets.items():
    print(k,len(v))
    allrows+=v
out=ROOT/'results/phase4/r3_7b/pilot'; out.mkdir(parents=True,exist_ok=True)
with (out/'pilot_input.jsonl').open('w',encoding='utf-8',newline='\n') as fh:
    for r in allrows: fh.write(json.dumps(r,ensure_ascii=False)+'\n')
print('total',len(allrows),'->',out)
