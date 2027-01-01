# -*- coding: utf-8 -*-
"""B3: 仅用 train 做按图 GroupKFold CV，选择特征/模型；test 在冻结后评一次。"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools')); sys.path.insert(0, str(ROOT/'code'/'reliability')); sys.path.insert(0, str(ROOT/'code'/'common'))
import analyze_h2_r2 as R
import model as M
warnings.filterwarnings('ignore')
SEED=2026; OUT=ROOT/'results/phase3/stats_h2_r3'; OUT.mkdir(parents=True, exist_ok=True)
cache={}
tr=R.prepare(ROOT/'results/phase3/h2_train_full', ROOT/'results/phase3/vlm_logprob/h2_train_full.jsonl', cache)
te=R.prepare(ROOT/'results/phase3/h2_test_full', ROOT/'results/phase3/vlm_logprob/h2_test_full.jsonl', cache)
for d in (tr,te):
    d['entropy_gap']=d['max_entropy']-d['mean_entropy']
    d['fdi_lp_gap']=d['fdi_logprob']-d['mean_logprob']
    d['fdi_prob_gap']=d['fdi_prob']-d['mean_prob']
    d['lp_per_tok']=d['sum_logprob']/d['n_answer_tokens'].clip(lower=1)
    d['pred_card_agree']=(d['pred_fdi'].astype(str)==d['card_fdi'].astype(str)).astype(int)
    d['pred_card_disagree']=1-d['pred_card_agree']
    d['card_apical']=d['card_pos_match'].astype(int) if 'card_pos_match' in d else 0
    d['pred_diag_pos']=(d['pred_diag'].astype(str).str.lower().isin(['positive','pos','1'])).astype(int)
BASE=R.BASE_BLIND; CARD=R.CARD_DEPLOY; TOK=R.TOK
TOK2=['mean_logprob','sum_logprob','min_logprob','mean_entropy','max_entropy','mean_prob','fdi_logprob','fdi_prob','fdi_char_found','fdi_n_tokens','n_answer_tokens','entropy_gap','fdi_lp_gap','fdi_prob_gap','lp_per_tok','fdi_missing']
CARD2=CARD+['pred_card_agree','pred_diag_pos']
featsets={
 'G5_base': BASE+CARD,
 'G5_tok5': BASE+CARD+TOK,
 'G5_tok2': BASE+CARD+TOK2,
 'G5_tok2_card2': BASE+CARD2+TOK2,
 'G5_tok2_nocard': BASE+TOK2,
 'G4_tok2': BASE+TOK2,
}
print('y train',tr.y.mean(),'test',te.y.mean(),'n_train',len(tr),'n_test',len(te),'imgs',tr.image_id.nunique(),te.image_id.nunique())
# handle missing
for c in set(sum(featsets.values(),[])):
    for d in (tr,te):
        if c not in d.columns: d[c]=np.nan
        if d[c].dtype.kind in 'biu': d[c]=d[c].astype(float)
print('nan cols', {f: int(tr[f].isna().sum()) for f in set(sum(featsets.values(),[])) if tr[f].isna().any()})
def make(kind):
    if kind=='lr': return ('lr',StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',C=1.0))
    if kind=='lr_l1': return ('lr_l1',StandardScaler(),LogisticRegression(max_iter=3000,class_weight='balanced',C=0.3,penalty='l1',solver='liblinear'))
    if kind=='rf': return ('rf',None,RandomForestClassifier(n_estimators=800,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=-1))
    if kind=='rf_leaf5': return ('rf_leaf5',None,RandomForestClassifier(n_estimators=800,min_samples_leaf=5,class_weight='balanced',random_state=SEED,n_jobs=-1))
    if kind=='et': return ('et',None,ExtraTreesClassifier(n_estimators=800,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=-1))
    if kind=='hgb': return ('hgb',None,HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,l2_regularization=1.0,min_samples_leaf=10,random_state=SEED))
    if kind=='gb': return ('gb',None,GradientBoostingClassifier(n_estimators=300,learning_rate=0.05,subsample=0.8,random_state=SEED))
    raise ValueError(kind)
def fitpred(trn,val,feats,kind):
    name,sc,clf=make(kind)
    X=trn[feats].fillna(trn[feats].median()).to_numpy(float); Xv=val[feats].fillna(trn[feats].median()).to_numpy(float)
    y=trn['y'].to_numpy(int)
    if sc is not None: X=sc.fit_transform(X); Xv=sc.transform(Xv)
    clf.fit(X,y); return clf, clf.predict_proba(Xv)[:,1]
gk=GroupKFold(n_splits=5); images=tr['image_id'].to_numpy(); y=tr['y'].to_numpy(int)
res=[]
for fs,fl in featsets.items():
    for kind in ['lr','lr_l1','rf','rf_leaf5','et','hgb','gb']:
        oof=np.zeros(len(tr)); folds=[]
        for trn_i,val_i in gk.split(tr,tr['y'],images):
            trn,val=tr.iloc[trn_i],tr.iloc[val_i]
            try:
                _,p=fitpred(trn,val,fl,kind); oof[val_i]=p; folds.append(roc_auc_score(val['y'],p))
            except Exception as e:
                folds.append(float('nan'))
        try:
            auc=roc_auc_score(y,oof); ap=average_precision_score(y,oof); re=R.rev_err(y,oof); aurc=M.aurc(y,oof)
        except Exception as e: auc=ap=re=aurc=float('nan')
        res.append(dict(fs=fs,kind=kind,auroc=round(float(auc),4),auprc=round(float(ap),4),rev_err=round(float(re),4),aurc=round(float(aurc),4),folds=','.join(f'{x:.3f}' for x in folds)))
rdf=pd.DataFrame(res).sort_values('auroc',ascending=False)
rdf.to_csv(OUT/'cv_train_only.csv',index=False,encoding='utf-8-sig')
print(rdf.head(25).to_string(index=False))
