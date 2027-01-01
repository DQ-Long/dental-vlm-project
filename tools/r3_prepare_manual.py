import json, random, shutil, hashlib, csv
from pathlib import Path
from collections import defaultdict
import pandas as pd
ROOT=Path(r'F:/dental-vlm-project')
VAL=ROOT/'data/perioxrays/images/val2017'
ANN=ROOT/'data/perioxrays/annotations/instances_val2017.json'
OUT=ROOT/'data/manual_fdi'
(OUT/'images').mkdir(parents=True, exist_ok=True)
d=json.load(open(ANN,encoding='utf-8'))
imgs={im['id']:im for im in d['images']}
les=defaultdict(list)
for a in d['annotations']:
    x,y,w,h=a['bbox']
    les[a['image_id']].append({'x1':round(float(x),1),'y1':round(float(y),1),'x2':round(float(x+w),1),'y2':round(float(y+h),1),'source_ann_id':a['id']})
rids=sorted(les)
random.seed(2026)
sel=sorted(random.sample(rids, 100))
mans=[]; rows=[]; missing=[]
for iid in sel:
    im=imgs[iid]; src=VAL/im['file_name']
    if not src.exists():
        missing.append(im['file_name']); continue
    dst=OUT/'images'/im['file_name']
    if not dst.exists(): shutil.copy2(src,dst)
    sha=hashlib.sha256(src.read_bytes()).hexdigest()
    mans.append({'image_id':f'perio_{iid:04d}','periox_id':iid,'file_name':im['file_name'],'width':im['width'],'height':im['height'],'n_lesions':len(les[iid]),'sha256':sha,'selected_seed':2026})
    for k,b in enumerate(sorted(les[iid], key=lambda z:(z['y1'],z['x1'])),1):
        rows.append({'image_id':f'perio_{iid:04d}','file_name':im['file_name'],'lesion_no':k,
            'lesion_bbox_x1':b['x1'],'lesion_bbox_y1':b['y1'],'lesion_bbox_x2':b['x2'],'lesion_bbox_y2':b['y2'],
            'source_ann_id':b['source_ann_id'],
            'true_fdi':'','lesion_tooth_x1':'','lesion_tooth_y1':'','lesion_tooth_x2':'','lesion_tooth_y2':'',
            'left_neighbor_fdi':'','left_neighbor_x1':'','left_neighbor_y1':'','left_neighbor_x2':'','left_neighbor_y2':'',
            'right_neighbor_fdi':'','right_neighbor_x1':'','right_neighbor_y1':'','right_neighbor_x2':'','right_neighbor_y2':'',
            'ambiguous(y/n)':'','reviewer':'','notes':''})
man=pd.DataFrame(mans); ann=pd.DataFrame(rows)
man.to_csv(OUT/'external_100_manifest.csv',index=False,encoding='utf-8-sig')
ann.to_csv(OUT/'annotation_template.csv',index=False,encoding='utf-8-sig')
with pd.ExcelWriter(OUT/'annotation_template.xlsx', engine='openpyxl') as w:
    man.to_excel(w,sheet_name='选图清单',index=False)
    ann.to_excel(w,sheet_name='病灶标注',index=False)
    pd.DataFrame({'填写说明':[
        '1. 本表为 100 张 PerioXrays external test 的病灶标注模板；每行一个病灶（病灶框已由源数据给出）。',
        '2. true_fdi：该病灶归属牙位的 FDI 两位数（如 36）；不确定填 uncertain。',
        '3. 请为每个病灶画出“病灶所属牙”的牙位框 lesion_tooth_x1..y2（原图像素坐标）。',
        '4. 建议同时画出左右邻牙框与 FDI，便于后续 H1 跨界/邻牙错配；没有邻牙可留空。',
        '5. 图像在 data/manual_fdi/images/ 下，文件名与 file_name 一致。',
        '6. 坐标原点为图像左上角，x 向右、y 向下；框为左上/右下角。',
        '7. 只填能确定的；不确定填 uncertain 并在 notes 说明，不要猜。',
        '8. 完成后把文件另存为 annotation_done.xlsx 或 annotation_done.csv 发回。']}).to_excel(w,sheet_name='填写说明',index=False)
# instructions md
(OUT/'README.md').write_text(f'''# PerioXrays 100 张人工 FDI 标注包

- 选图：从官方 val2017 的 673 张 AP 阳性图中，seed=2026 随机抽 {len(man)} 张，共 {len(ann)} 个病灶框。
- 图像：`images/`（原图，未改动）
- 源框：`annotation_template.xlsx` 的“病灶标注”表，`lesion_bbox_*` 列已预填 PerioXrays 源标注框。
- 待填：每行的 `true_fdi`、`lesion_tooth_*` 四个坐标；建议填左右邻牙 FDI/框。
- 输出文件名：`annotation_done.xlsx` 或 `annotation_done.csv`。
- 坐标约定：原图像素，左上角原点，x 向右、y 向下，框 = x1,y1,x2,y2。
- 不确定的病灶：`true_fdi` 填 `uncertain`，并在 notes 写原因，不要强行猜。
- 源数据只提供 AP 病灶框，不提供 FDI 与牙位框；牙位框需人工补。
- 这些 100 张图冻结为 external test，不用作训练。
''',encoding='utf-8')
print('images',len(man),'lesions',len(ann),'missing',missing)
print(man['n_lesions'].value_counts().sort_index().to_dict())
