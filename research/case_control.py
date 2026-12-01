"""Study-held-out binary case/control benchmark; not prospective or phone data."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier

HZ, START, SAMPLES = 100, 300, 2000
PATTERN = re.compile(r"(Ga|Ju|Si)(Pt|Co)\d{2}_01\.txt")

def gait_features(a):
    if a.ndim!=2 or a.shape[1]!=19 or len(a)<START+SAMPLES:
        raise ValueError("insufficient samples or wrong schema")
    a=a[START:START+SAMPLES]
    if not np.isfinite(a).all() or not np.allclose(np.diff(a[:,0]),1/HZ,atol=.002):
        raise ValueError("non-finite or irregular 100 Hz signal")
    force = np.maximum(a[:,17:19],0)
    load = np.median(force.sum(1))
    if load <= 0:
        raise ValueError("no force")
    force /= load
    feat = []
    side = []
    for f in force.T:
        on = f > .08
        starts=np.flatnonzero(~on[:-1] & on[1:])+1
        stops=np.flatnonzero(on[:-1] & ~on[1:])+1
        duration = [(stops[j]-i)/HZ for i in starts if (j:=np.searchsorted(stops,i))<len(stops) and .2 <= (stops[j]-i)/HZ <= 2]
        stride=np.diff(starts)/HZ
        stride=stride[(stride>=.4)&(stride<=3)]
        if len(stride)<6 or len(duration)<6:
            raise ValueError("insufficient interpretable gait cycles")
        desc=np.array([np.median(stride),np.std(stride)/np.mean(stride),np.median(duration),
                       np.std(duration)/np.mean(duration),np.mean(on),np.mean(f),np.std(f),np.quantile(f,.95)])
        side.append(desc)
    feat=np.r_[np.mean(side,axis=0),np.abs(side[0]-side[1])]
    return feat

def wilson(successes, total):
    p = successes / total
    z = 1.95996398454
    d = 1 + z*z/total
    c = (p+z*z/(2*total))/d
    h = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/d
    return [float(max(0,c-h)),float(min(1,c+h))]

def run(root):
    checksum_file=root/"SHA256SUMS.txt"
    hashes={f:h for h,f in (line.split() for line in checksum_file.read_text().splitlines() if line.strip())}
    def checked(path):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[path.name]:
            raise ValueError(f"checksum mismatch: {path.name}")
        return path
    with checked(root/"demographics.txt").open() as f:
        labels={r["ID"]:(r["Study"],{"1":1,"2":0}[r["Group"]], float(r["HoehnYahr"] or "nan")) for r in csv.DictReader(f,delimiter="\t") if r["Group"] in {"1","2"}}
    available={f for f in hashes if PATTERN.fullmatch(f)}
    records, skipped = [], {}
    for subject,(study,label,stage) in sorted(labels.items()):
        if subject+"_01.txt" not in available:
            skipped[subject]="no first recording listed"
            continue
        path=checked(root/(subject+"_01.txt"))
        try:
            feat=gait_features(np.loadtxt(path))
        except ValueError as e:
            skipped[subject]=str(e)
            continue
        records.append((study,label,feat,stage))
    groups,y,x,stage=zip(*records)
    groups,y,x,stage=np.array(groups),np.array(y),np.stack(x),np.array(stage)
    out={"task":"Retrospective known Parkinson’s cases vs controls; insole force, not phone IMU",
         "dataset":"PhysioNet Gait in Parkinson’s Disease v1.0.0", "doi":"10.13026/C24H3N",
         "metadata_subjects":len(labels),"evaluable_subjects":len(y),"known_parkinsons":int(y.sum()),"controls":int((y==0).sum()),
         "exclusions":dict(sorted(Counter(skipped.values()).items())),
         "available_case_stage_counts":dict(sorted(Counter(str(v[2]) for v in labels.values() if v[1] == 1).items())),
         "checksum_manifest_sha256":hashlib.sha256(checksum_file.read_bytes()).hexdigest(),"fixed_recording_seconds":20,"models":{}}
    for name in ("logistic","extra_trees"):
        folds=[]
        oof=np.empty(len(y),dtype=bool)
        for s in sorted(set(groups)):
            train=groups!=s
            m=(make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight="balanced",max_iter=1000))
               if name=="logistic" else ExtraTreesClassifier(n_estimators=200,min_samples_leaf=4,max_depth=8,
               random_state=73,class_weight="balanced"))
            m.fit(x[train],y[train])
            p=m.predict_proba(x[~train])[:,1]
            yt=y[~train]; pred=p>=.5; oof[~train]=pred
            tn,fp,fn,tp=map(int,confusion_matrix(yt,pred,labels=[0,1]).ravel())
            folds.append({"held_out_protocol":s,"subjects":len(yt),"cases":int(yt.sum()),
                          "roc_auc":float(roc_auc_score(yt,p)),
                          "average_precision":float(average_precision_score(yt,p)),
                          "balanced_accuracy":float(balanced_accuracy_score(yt,pred)),
                          "tn":tn,"fp":fp,"fn":fn,"tp":tp})
        stage_rows=[]
        for h in sorted(set(stage[(y==1)&np.isfinite(stage)])):
            at=(y==1)&(stage==h)
            total, tp = int(at.sum()), int(oof[at].sum())
            stage_rows.append({"hoehn_yahr":float(h),"cases":total,"predicted_positive":tp,
                               "sensitivity":tp/total,"wilson_ci":wilson(tp,total)})
        out["models"][name]={"macro_study_auroc":float(np.mean([f["roc_auc"] for f in folds])),
                             "folds":folds,"stage_audit":stage_rows}
    return out

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path); p.add_argument("--out",required=True,type=Path)
    opt=p.parse_args()
    result=run(opt.dataset)
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
