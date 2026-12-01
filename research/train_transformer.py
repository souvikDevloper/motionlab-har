"""Matched-split comparison on Daphnet: patch transformer versus Extra Trees."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
import torch
from torch import nn

from early_warning import WINDOW, HZ, MIN_LEAD, HORIZON, BUDGET, alerts, summarize, choose, recording, fitted

PATCH, WIDTH, HEADS, EPOCHS, BATCH, SEED = 8, 24, 3, 5, 192, 207
MAX_POS = 1200
MODEL_NAMES = ("extra_trees", "transformer")

class GaitTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(PATCH * 3, WIDTH)
        self.positions = nn.Parameter(torch.empty(1, WINDOW // PATCH, WIDTH))
        nn.init.normal_(self.positions, std=.02)
        self.block = nn.TransformerEncoderLayer(WIDTH, HEADS, 48, .1, "gelu", batch_first=True, norm_first=True)
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))

    def forward(self, x):
        x = self.project(x.reshape(-1, WINDOW // PATCH, PATCH * 3)) + self.positions
        return self.output(self.block(x).mean(1)).squeeze(-1)

def load_runs(root):
    paths = [p for p in sorted(root.rglob("S*R*.txt")) if re.fullmatch(r"S\d{2}R\d{2}", p.stem)]
    if len(paths) != 17 or len({p.stem for p in paths}) != 17 or len({p.stem[:3] for p in paths}) != 10:
        raise ValueError("expected the 17 unique official Daphnet recordings from 10 participants")
    results=[]
    for p in paths:
        a=np.loadtxt(p)
        r=recording(a,p.stem)
        mag=np.linalg.norm(a[:, 1:10].reshape(-1, 3, 3), axis=2).astype("float32")/1000
        # Each model read stops just before the decision index. No target samples enter.
        idx=r["cut"][:,None] + np.arange(-WINDOW,0)
        r["signals"]=mag[idx]
        results.append(r)
    return results

def fit_network(runs, device, seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    x=np.concatenate([r["signals"] for r in runs])
    y=np.concatenate([r["hit"] >= 0 for r in runs])
    mu=x.mean((0,1), keepdims=True, dtype=np.float64).astype("float32")
    sd=np.maximum(x.std((0,1),keepdims=True,dtype=np.float64),.01).astype("float32")
    x=torch.from_numpy((x-mu)/sd).to(device)
    target=torch.from_numpy(y.astype("float32")).to(device)
    net=GaitTransformer().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    pos,neg=np.flatnonzero(y),np.flatnonzero(~y)
    if not len(pos) or not len(neg):
        raise ValueError("training fold must contain both labels")
    take=min(MAX_POS,2*len(pos))
    for _ in range(EPOCHS):
        positive=rng.choice(pos,take,replace=take>len(pos))
        negative=rng.choice(neg,min(len(neg),5*take),replace=False)
        batches=rng.permutation(np.r_[positive,negative])
        net.train()
        for start in range(0,len(batches),BATCH):
            idx=torch.as_tensor(batches[start:start+BATCH],device=device)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx]),target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    return net.eval(), mu, sd

@torch.inference_mode()
def infer_network(bundle,r,device):
    net,mu,sd=bundle
    out=[]
    for start in range(0,len(r["cut"]),768):
        x=torch.from_numpy((r["signals"][start:start+768]-mu)/sd).to(device)
        out.append(net(x).sigmoid().cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)

def predict(name,train,test,device,seed):
    if name=="extra_trees":
        model=fitted(name,train)
        return [(r,model.predict_proba(r["x"])[:,1] if len(r["cut"]) else np.empty(0)) for r in test]
    bundle=fit_network(train,device,seed)
    return [(r,infer_network(bundle,r,device)) for r in test]

def evaluate(runs, device):
    people=sorted({r["subject"] for r in runs})
    metrics={n:{"counts":defaultdict(int),"leads":[],"y":[],"p":[],"folds":[]} for n in MODEL_NAMES}
    for outer,test_person in enumerate(people,1):
        start=perf_counter()
        train=[r for r in runs if r["subject"]!=test_person]
        test=[r for r in runs if r["subject"]==test_person]
        subjects=np.array([r["subject"] for r in train])
        splits=list(GroupKFold(3).split(train,groups=subjects))
        for name in MODEL_NAMES:
            valid=[]
            for inner,(a,b) in enumerate(splits,1):
                v_train,v_test=[train[i] for i in a],[train[i] for i in b]
                assert not {r["subject"] for r in v_train} & {r["subject"] for r in v_test}
                assert test_person not in {r["subject"] for r in v_train+v_test}
                valid.extend(predict(name,v_train,v_test,device,SEED+10*outer+inner))
            threshold=choose(valid)
            pred=predict(name,train,test,device,SEED+10*outer)
            c,lead=alerts(pred,threshold)
            s=metrics[name]
            for k,v in c.items():
                s["counts"][k]+=v
            s["leads"].extend(lead)
            s["y"].extend(r["hit"]>=0 for r,_ in pred)
            s["p"].extend(scores for _,scores in pred)
            s["folds"].append({"fold":outer,"threshold":threshold,**summarize(c,lead)})
            print(f"{outer:02d}/10 {name}: {c['warned_onsets']}/{c['evaluable_onsets']} events, {c['false_alerts']} false alerts",flush=True)
        print(f"fold completed in {perf_counter()-start:.1f} s",flush=True)
    for n,s in list(metrics.items()):
        y,p=np.concatenate(s["y"]),np.concatenate(s["p"])
        metrics[n]={**summarize(s["counts"],s["leads"]),
                    "window_average_precision":float(average_precision_score(y,p)),
                    "window_roc_auc":float(roc_auc_score(y,p)), "window_positive_rate":float(y.mean()),
                    "folds":s["folds"]}
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--threads",type=int,default=2)
    opt=p.parse_args()
    torch.set_num_threads(opt.threads)
    if opt.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA was requested but is unavailable")
    device=torch.device(opt.device)
    torch.use_deterministic_algorithms(True)
    if opt.device=="cuda":
        torch.backends.cudnn.benchmark=False
    models=evaluate(load_runs(opt.dataset),device)
    archive=None
    if opt.archive:
        with opt.archive.open("rb") as f:
            archive=hashlib.file_digest(f,"sha256").hexdigest()
    out={"dataset":"Daphnet Freezing of Gait (UCI)","archive_sha256":archive,
         "participants":10,"recordings":17,"device":opt.device,"torch":torch.__version__,
         "window_seconds":WINDOW/HZ,"minimum_lead_seconds":MIN_LEAD/HZ,"maximum_lead_seconds":HORIZON/HZ,
         "threshold_selection":"3 group-held-out inner folds, identical for both models",
         "validation_false_alert_budget_per_minute":BUDGET,
         "transformer":{"parameters":sum(t.numel() for t in GaitTransformer().parameters()),
         "patch_size":PATCH,"width":WIDTH,"heads":HEADS,"epochs":EPOCHS,"batch_size":BATCH,
         "seed":SEED,"max_positive_draws_per_epoch":MAX_POS,"negative_to_positive_draw_ratio":5},
         "models":models}
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({n:{k:v for k,v in m.items() if k!="folds"} for n,m in models.items()},indent=2))

if __name__=="__main__":
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    main()
