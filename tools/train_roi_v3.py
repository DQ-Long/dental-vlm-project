# -*- coding: utf-8 -*-
"""A3c: ROI 分类器 v3（只训练+val，不碰 test）；可选 ResNet18/34，保存到 models/roi_v3/。"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
ROOT=Path(__file__).resolve().parents[1]
CSV=ROOT/'data/roi/roi_splits.csv'; MEAN=[0.485,0.456,0.406]; STD=[0.229,0.224,0.225]
class RoiDS(Dataset):
    def __init__(self, df, train, size):
        self.df=df.reset_index(drop=True); self.imgs=[Image.open(ROOT/p).convert('L') for p in self.df['crop_path']]
        geo=[transforms.RandomResizedCrop(size,scale=(0.75,1.0),ratio=(0.85,1.15)),transforms.RandomHorizontalFlip(0.5),
             transforms.RandomApply([transforms.ColorJitter(brightness=0.25,contrast=0.25)],p=0.5),transforms.RandomRotation(10)] if train else [transforms.Resize((size,size))]
        self.tf=transforms.Compose(geo+[transforms.Grayscale(3),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    def __len__(self): return len(self.df)
    def __getitem__(self,i): return self.tf(self.imgs[i]), torch.tensor(self.df.loc[i,'label'],dtype=torch.float32)
def build(backbone):
    fn={'resnet18':models.resnet18,'resnet34':models.resnet34}[backbone]; wts={'resnet18':models.ResNet18_Weights.IMAGENET1K_V1,'resnet34':models.ResNet34_Weights.IMAGENET1K_V1}[backbone]
    try: m=fn(weights=wts); print('[roi3] pretrained',backbone,flush=True)
    except Exception as e: print('[roi3] fallback random init:',e,flush=True); m=fn(weights=None)
    m.fc=nn.Linear(m.fc.in_features,1); return m
@torch.no_grad()
def predict(model,loader,device,tta=True):
    model.eval(); ys,ps=[],[]
    for x,y in loader:
        x=x.to(device,non_blocking=True); p=torch.sigmoid(model(x).squeeze(1))
        if tta: p=(p+torch.sigmoid(model(torch.flip(x,dims=[3])).squeeze(1)))/2
        ps.extend(p.cpu().numpy().tolist()); ys.extend(y.numpy().tolist())
    return np.asarray(ps), np.asarray(ys)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--backbone',default='resnet18'); ap.add_argument('--epochs',type=int,default=16)
    ap.add_argument('--batch',type=int,default=32); ap.add_argument('--size',type=int,default=384); ap.add_argument('--lr',type=float,default=2e-4)
    ap.add_argument('--seed',type=int,default=2027); ap.add_argument('--out-dir',default='models/roi_v3'); ap.add_argument('--device',default='cuda')
    a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev=a.device if torch.cuda.is_available() else 'cpu'; out=ROOT/a.out_dir; out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(CSV); tr,va=(df[df.split==s].reset_index(drop=True) for s in ('train','val'))
    ds_tr,ds_va=RoiDS(tr,True,a.size),RoiDS(va,False,a.size)
    cc=tr['label'].value_counts().to_dict(); w=tr['label'].map(lambda y:1.0/cc[y]).to_numpy()
    dl_tr=DataLoader(ds_tr,batch_size=a.batch,sampler=WeightedRandomSampler(torch.tensor(w,dtype=torch.double),num_samples=len(tr),replacement=True),num_workers=0,pin_memory=True)
    dl_va=DataLoader(ds_va,batch_size=a.batch,shuffle=False,num_workers=0,pin_memory=True)
    model=build(a.backbone).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs); loss_fn=nn.BCEWithLogitsLoss(binary_logits=True) if False else nn.BCEWithLogitsLoss()
    t0=time.time(); best=(-1.0,-1,None)
    for ep in range(1,a.epochs+1):
        model.train(); tot=0.0
        for x,y in dl_tr:
            x,y=x.to(dev,non_blocking=True),y.to(dev,non_blocking=True); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x).squeeze(1),y); loss.backward(); opt.step(); tot+=float(loss.item())*len(y)
        sched.step(); pv,yv=predict(model,dl_va,dev,tta=False); auc=float(roc_auc_score(yv,pv))
        print(f'[roi3] ep {ep:02d}/{a.epochs} loss={tot/len(tr):.4f} val_auroc={auc:.4f} val_ap={average_precision_score(yv,pv):.4f} ({time.time()-t0:.0f}s)',flush=True)
        if auc>best[0]: best=(auc,ep,{k:v.clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]); ck=out/f'{a.backbone}_seed{a.seed}_best.pt'
    torch.save({'state_dict':model.state_dict(),'epoch':best[1],'val_auroc':best[0],'size':a.size,'seed':a.seed,'backbone':a.backbone},ck)
    pv,yv=predict(model,dl_va,dev,tta=True); print('[roi3] best_ep',best[1],'val_auroc_tta',float(roc_auc_score(yv,pv)),'val_ap_tta',float(average_precision_score(yv,pv)),'saved',ck,flush=True)
if __name__=='__main__': main()
