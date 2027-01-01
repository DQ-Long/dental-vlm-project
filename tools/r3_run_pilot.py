import sys, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'/'vlm'))
from vlm_gate import QwenBackend, parse_output
rows=[json.loads(l) for l in (ROOT/'results/phase4/r3_7b/pilot/pilot_input.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
outdir=ROOT/'results/phase4/r3_7b/pilot/vlm_output'; outdir.mkdir(parents=True,exist_ok=True)
outf=outdir/'pilot.jsonl'
if outf.exists(): outf.unlink()
backend=QwenBackend(str(ROOT/'models/qwen2.5-vl-7b-instruct'),702464,100352,use_4bit=True,strict_4bit=True)
print('loaded',backend.quant,flush=True)
t0=time.time()
for i,r in enumerate(rows,1):
    tpl=(ROOT/r['prompt_template']).read_text(encoding='utf-8')
    prompt=tpl.replace('{CARD}',r.get('card_text') or '')
    t=time.time(); res=backend.run(str(ROOT/r['image_path']),prompt,max_new_tokens=96); obj,err=parse_output(res['raw'])
    rec=dict(r); rec.update({'parse_ok':obj is not None,'parse_error':err,'parsed':obj,
        'fdi_correct': (obj or {}).get('fdi_tooth')==r.get('gt_fdi') if obj else None,
        'raw':res['raw'],'total_ms':res['total_ms'],'tokens_in':res['tokens_in'],
        'tokens_out':res['tokens_out'],'vram_peak_gb':res['vram_peak_gb'],'model_quant':res['model_quant']})
    with outf.open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(f"{i}/{len(rows)} {r['group']} {r['image_id']} ok={rec['parse_ok']} fdi={rec['fdi_correct']} {res['total_ms']}ms vram={res['vram_peak_gb']}GB",flush=True)
print('done',round(time.time()-t0,1),'s ->',outf,flush=True)
