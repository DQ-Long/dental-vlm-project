import json
from pathlib import Path
p=Path('results/phase4/r3_7b/pilot/pilot_input.jsonl')
rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
for r in rows: r['group']='E3'
Path('results/phase4/r3_7b/pilot/pilot_input_mock.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n',encoding='utf-8')
