import sys, pandas as pd, numpy as np
from pathlib import Path
sys.path.insert(0,'tools'); sys.path.insert(0,'code/reliability'); sys.path.insert(0,'code/common')
import analyze_h2_r2 as R
ROOT=Path('.').resolve()
cache={}
tr=R.prepare(ROOT/'results/phase3/h2_train_full', ROOT/'results/phase3/vlm_logprob/h2_train_full.jsonl', cache)
te=R.prepare(ROOT/'results/phase3/h2_test_full', ROOT/'results/phase3/vlm_logprob/h2_test_full.jsonl', cache)
print('train',tr.shape,'test',te.shape)
print('cols:',list(te.columns))
print('train y rate',tr.y.mean(),'test y rate',te.y.mean())
for c in ['confidence','parse_ok','y','fdi_logprob','mean_logprob','fdi_prob','sum_logprob','max_entropy','mean_prob','fdi_n_tokens','n_answer_tokens','fwd_ms']:
    if c in te.columns: print(c, te[c].notna().mean(), te[c].describe().loc[['mean','std','min','max']].round(3).to_dict())
print('LP cols present:', [c for c in R.keep if c in te.columns])
