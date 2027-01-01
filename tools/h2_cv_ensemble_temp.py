import sys, warnings, itertools, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0,'tools'); sys.path.insert(0,'code/reliability'); sys.path.insert(0,'code/common')
import analyze_h2_r2 as R, model as M
warnings.filterwarnings('ignore'); SEED=2026
cache={}
tr=R.prepare(Path('results/phase3/h2_train_full'),Path('results/phase3/vlm_logprob/h2_train_full.jsonl'),cache)
for d in (tr,):
    d['entropy_gap']=d['max_entropy']-d['mean_entropy']; d['fdi_lp_gap']=d['fdi_logprob']-d['mean_logprob']
    d['fdi_prob_gap']=d['fdi_prob']-d['mean_prob']; d['lp_per_tok']=d['sum_logprob']/d['n_answer_tokens'].clip(lower=1)
    d['pred_card_agree']=(d['pred_fdi'].astype(str)==d['card_fdi'].astype(str)).astype(int)
    d['pred_diag_pos']=(d['pred_diag'].astype(str).str.lower().isin(['positive','pos','1'])).astype(int)
BASE=R.BASE_BLIND; CARD=R.CARD_DEPLOY; TOK=R.TOK
TOK2=['mean_logprob','sum_logprob','min_logprob','mean_entropy','max_entropy','mean_prob','fdi_logprob','fdi_prob','fdi_char_found','fdi_n_tokens','n_answer_tokens','entropy_gap','fdi_lp_gap','fdi_prob_gap','lp_per_tok','fdi_missing']
CARD2=CARD+['pred_card_agree','pred_diag_pos']
sets={'G5_tok2_card2':BASE+CARD2+TOK2,'G5_tok2':BASE+CARD+TOK2,'G5_tok5':BASE+CARD+TOK}
def clf(kind):
    if kind=='lr': return StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced')
    if kind=='lr_l1': return StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',C=0.3,penalty='l1',solver='liblinear')
    if kind=='rf': return None,RandomForestClassifier(n_estimators=800,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=-1)
    if kind=='et': return None,ExtraTreesClassifier(n_estimators=800,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=-1)
    if kind=='hgb': return None,HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,min_samples_leaf=10,random_state=SEED)
gk=GroupKFold(n_splits=5); imgs=tr['image_id'].to_numpy(); y=tr['y'].to_numpy(int)
cfgs=[('G5_tok2_card2','lr'),('G5_tok2_card2','et'),('G5_tok2_card2','rf'),('G5_tok2_card2','hgb'),('G5_tok2','lr'),('G5_tok5','rf'),('G5_tok5','lr')]
oof={}
for fs,kind in cfgs:
    p=np.zeros(len(tr))
    for ti,vi in gk.split(tr,tr['y'],imgs):
        a,b=tr.iloc[ti],tr.iloc[vi]; sc,c=clf(kind); X=a[sets[fs]].fillna(a[sets[fs]].median()).to_numpy(float); Xv=b[sets[fs]].fillna(a[sets[fs]].median()).to_numpy(float)
        if sc is not None: X=sc.fit_transform(X); Xv=sc.transform(Xv)
        c.fit(X,a['y'].to_numpy(int)); p[vi]=c.predict_proba(Xv)[:,1]
    oof[(fs,kind)]=p
    print(fs,kind,'auroc',round(roc_auc_score(y,p),4),'ap',round(average_precision_score(y,p),4),'rev',round(R.rev_err(y,p),4),'aurc',round(M.aurc(y,p),4),flush=True)
# ensembles
combos=[ [('G5_tok2_card2','lr'),('G5_tok2_card2','et')], [('G5_tok2_card2','lr'),('G5_tok2_card2','et'),('G5_tok2_card2','rf')], [('G5_tok2_card2','lr'),('G5_tok2_card2','et'),('G5_tok2_card2','rf'),('G5_tok2_card2','hgb')], [('G5_tok2_card2','lr'),('G5_tok2','lr'),('G5_tok5','rf')], [('G5_tok2_card2','lr'),('G5_tok2_card2','et'),('G5_tok2_card2','hgb'),('G5_tok2','lr'),('G5_tok5','rf')] ]
for combo in combos:
    p=np.mean([oof[c] for c in combo],axis=0)
    print('ENS',combo,'auroc',round(roc_auc_score(y,p),4),'ap',round(average_precision_score(y,p),4),'rev',round(R.rev_err(y,p),4),'aurc',round(M.aurc(y,p),4),flush=True)
