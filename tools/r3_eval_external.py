"""Evaluate YOLOv8 lesion predictions on PerioXrays eval100 against COCO GT (AP50 / AP50-95)."""
import json, glob
from pathlib import Path
import numpy as np

def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.0

root=Path('.')
gt=json.load(open(root/'data/perioxrays/eval100/annotations/instances_eval100.json',encoding='utf-8'))
imgs={int(im['id']):im for im in gt['images']}
anns_by={}
for a in gt['annotations']:
    a=dict(a); b=a.get('bbox',[0,0,0,0]); a['bbox']=[b[0],b[1],b[0]+b[2],b[1]+b[3]]
    anns_by.setdefault(int(a['image_id']),[]).append(a)
preds=[]; gt_total=0; n_img=0
for im in gt['images']:
    n_img+=1
    stem=Path(im['file_name']).stem
    p=root/f'results/phase4/external_detect/{stem}.json'
    if p.exists():
        d=json.load(open(p,encoding='utf-8'))
        for les in d.get('lesions',[]):
            preds.append({'image':stem,'bbox':les['bbox'],'score':float(les.get('confidence',0))})
    gt_total+=len(anns_by.get(int(im['id']),[]))
preds.sort(key=lambda x:-x['score'])

def ap_at(thr):
    matched={k:[False]*len(v) for k,v in anns_by.items()}
    tp=[]; fp=[]
    for pr in preds:
        stem=pr['image']; iid=None
        for im in gt['images']:
            if Path(im['file_name']).stem==stem: iid=int(im['id']); break
        gts=anns_by.get(iid,[])
        best=-1; bi=-1
        for j,a in enumerate(gts):
            if matched[iid][j]: continue
            v=iou(pr['bbox'],a['bbox'])
            if v>=thr and v>best: best=v; bi=j
        if bi>=0:
            matched[iid][bi]=True; tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tp=np.array(tp); fp=np.array(fp)
    ctp=np.cumsum(tp); cfp=np.cumsum(fp)
    rec=ctp/max(gt_total,1); prec=ctp/np.maximum(ctp+cfp,1e-9)
    mrec=np.linspace(0,1,101)
    ap=0.0
    for r in mrec:
        m=rec>=r-1e-12
        ap += (prec[m].max() if m.any() else 0.0)/101
    return float(ap), float(rec[-1]) if len(rec) else 0.0, float(prec[-1]) if len(prec) else 0.0

aps={}
for thr in [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]:
    aps[str(thr)]=ap_at(thr)
res={
 'dataset':'PerioXrays val eval100',
 'n_images':n_img,'gt_boxes':gt_total,'pred_boxes':len(preds),
 'ap50':aps['0.5'][0],
 'ap50_95':float(np.mean([aps[str(t)][0] for t in [0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]])),
 'per_iou':aps,
 'note':'AP 101-point interpolation, single class periapical lesion; predictions from YOLOv8s noflip R2 detector.',
}
out=root/'results/phase4/external_eval_metrics.json'
json.dump(res,open(out,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False,indent=1))
