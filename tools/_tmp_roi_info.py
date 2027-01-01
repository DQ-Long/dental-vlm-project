import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'tools'); sys.path.insert(0,'code/cv')
import verify_fdi_localization as V
from sklearn.metrics import roc_auc_score, average_precision_score
from pathlib import Path
# load test_predictions ROI to compare TTA quickly on test? NO - use val only
tr=pd.read_csv('data/roi/roi_splits.csv')
print(tr.columns.tolist()); print(tr.groupby('split')['label'].agg(['count','sum']))
