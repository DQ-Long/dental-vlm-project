import json
from pathlib import Path
ROOT=Path(r'F:/dental-vlm-project')
base=ROOT/'code/pipeline'
for src,dst,out,name in [
    ('config_h1.json','config_r3_h1.json','results/phase4/r3_7b/h1','R3 H1 机制（Qwen2.5-VL-7B-4bit）'),
    ('config_h2_test.json','config_r3_h2_test.json','results/phase4/r3_7b/h2_test','R3 H2 test（Qwen2.5-VL-7B-4bit）'),
    ('config_h2_train.json','config_r3_h2_train.json','results/phase4/r3_7b/h2_train','R3 H2 train（Qwen2.5-VL-7B-4bit）')]:
    c=json.loads((base/src).read_text(encoding='utf-8'))
    c['vlm']['model']='models/qwen2.5-vl-7b-instruct'
    c['vlm']['load_4bit']=True
    c['out']=out; c['name']=name
    c['note']='R3: 7B 4bit NF4 严格量化；复用 R2 数据/扰动/prompt/评测口径；3B 为主结果，7B 为稳健性检验'
    (base/dst).write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(dst)
