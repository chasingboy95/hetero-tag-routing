"""Exploratory G0.5-D audit. No fitting, test-label tuning or GPU required."""
import argparse, ast, csv, itertools, json, warnings
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from scipy.special import log_softmax, expit
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

EPS=(.01,.05,.1)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="results/g05_full/DBLP/screen")
    p.add_argument("--out",default="results/g05_diagnostics/DBLP")
    p.add_argument("--permutations",type=int,default=4999)
    p.add_argument("--bootstrap",type=int,default=2000)
    a=p.parse_args()
    root=Path(a.input); out=Path(a.out)
    meta=json.loads((root/"meta.json").read_text())
    seeds=meta["seeds"]; full=tuple(range(len(meta["groups"])))
    if meta["smoke"] or len(seeds)<3: raise ValueError("Need >=3 formal seeds")
    rng=np.random.default_rng(20261204)
    models={}; ids=y=cov=None
    for mode,masked in [("coupled",0),("coupled",1),("independent",0),("independent",1),("mlp",0)]:
        for s in seeds:
            file=root/f"{mode}_{masked}_{s}.npz"
            if mode=="independent" and not file.exists(): continue
            with np.load(file,allow_pickle=False) as f:
                order=np.argsort(f["test_ids"]); ii=f["test_ids"][order]
                yy=f["y"][order]; cc=f["coverage"][:,order].astype(bool)
                if ids is None: ids,y,cov=ii,yy,cc
                if len(np.unique(ii))!=len(ii) or not(np.array_equal(ids,ii) and np.array_equal(y,yy) and np.array_equal(cov,cc)): raise ValueError("Node/label/coverage mismatch")
                masks=[tuple(ast.literal_eval(str(m))) for m in f["masks"]]
                z=f["logits"][:,order].astype(float)
                if len(set(masks))!=len(masks) or z.shape[:2]!=(len(masks),len(y)) or not np.isfinite(z).all(): raise ValueError("Invalid logits/masks")
                if mode!="mlp" and set(masks)!=set(itertools.chain.from_iterable(itertools.combinations(full,k) for k in range(len(full)+1))) and len(full)<=3: raise ValueError("Missing masks")
                if y.ndim==1:
                    lp=log_softmax(z,axis=-1); pr=np.exp(lp); pred=z.argmax(-1)
                    loss=-lp[:,np.arange(len(y)),y]; correct=pred==y
                    entropy=-(pr*lp).sum(-1); sortedp=np.sort(pr,axis=-1)
                    confidence=pr.max(-1); margin=sortedp[:,:,-1]-sortedp[:,:,-2]
                elif y.ndim==2:
                    if not np.isin(y,[0,1]).all(): raise ValueError("Invalid multilabel targets")
                    pr=expit(z); pred=(z>=0).astype(int)
                    loss=(np.logaddexp(0,z)-z*y[None]).mean(-1)
                    correct=(pred==y).all(-1)
                    entropy=(np.logaddexp(0,z)-pr*z).mean(-1)
                    confidence=np.maximum(pr,1-pr).mean(-1)
                    margin=np.abs(2*pr-1).mean(-1)
                else: raise ValueError("Unsupported label shape")
                models[mode,masked,s]=dict(masks=masks,z=z,loss=loss,correct=correct,pred=pred,confidence=confidence,entropy=entropy,margin=margin)
    out.mkdir(parents=True,exist_ok=False)
    rows={}; tests=[]
    def add(name,**kw): rows.setdefault(name,[]).append(kw)
    def rho(x,b):
        return float(spearmanr(x,b).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(b)>0 else float("nan")
    def auc(t,v):
        return (float(roc_auc_score(t,v)),float(average_precision_score(t,v))) if len(np.unique(t))==2 else (float("nan"),float("nan"))
    def ci(x):
        if not len(x): return (float("nan"),)*2
        means=[x[rng.integers(len(x),size=len(x))].mean() for _ in range(a.bootstrap)]
        return tuple(np.quantile(means,[.025,.975]))
    def stability(tag,sets,eligible,values=None,**kw):
        eligible=np.asarray(eligible,bool); B=np.stack(sets)[:,eligible]; n=B.shape[1]
        if not n: return
        counts=B.sum(0); strata=y if y.ndim==1 else np.unique(y,axis=0,return_inverse=True)[1]
        groups=[np.flatnonzero(strata[eligible]==c) for c in np.unique(strata[eligible])]
        # One reference run fixed; independently shuffle other runs within class.
        observed=int((counts==len(B)).sum()); null=[]
        for _ in range(a.permutations):
            perm=B.copy()
            for j in range(1,len(B)):
                for g in groups: perm[j,g]=rng.permutation(B[j,g])
            null.append(int(perm.all(0).sum()))
        pv=(1+sum(v>=observed for v in null))/(1+len(null))
        js=[]; rs=[]
        for i,j in itertools.combinations(range(len(B)),2):
            union=(B[i]|B[j]).sum()
            if union: js.append((B[i]&B[j]).sum()/union)
            if values is not None: rs.append(rho(np.asarray(values[i])[eligible],np.asarray(values[j])[eligible]))
        row=dict(tag=tag,**kw,n=n,runs=len(B),sizes=json.dumps(B.sum(1).tolist()),intersection=observed,random_mean=float(np.mean(null)),p=pv,jaccard=float(np.mean(js)) if js else float("nan"),spearman=float(np.nanmean(rs)) if rs and np.isfinite(rs).any() else float("nan"),support_hist=json.dumps(np.bincount(counts,minlength=len(B)+1).tolist()))
        if values is not None:
            V=np.stack(values)[:,eligible]; row["sign_agreement"]=float(((V>0).all(0)|(V<0).all(0)|(V==0).all(0)).mean())
        rows.setdefault("stability",[]).append(row); tests.append(row)
        for i,v in enumerate(ids[eligible]): add("node_support",tag=tag,**kw,node=int(v),support=int(counts[i]),runs=len(B))
    allnodes=np.ones(len(y),bool)
    for direction in (["I_correct_C_wrong","C_correct_I_wrong"] if all(("independent",0,s) in models for s in seeds) else []):
        sets=[]
        for s in seeds:
            C=models["coupled",0,s]; I=models["independent",0,s]
            c=C["correct"][C["masks"].index(full)]; i=I["correct"][I["masks"].index(full)]
            sets.append(i&~c if direction.startswith("I") else c&~i)
        stability("D1",sets,allnodes,direction=direction)
    for masked in (0,1):
        oracle=[]
        for s in seeds:
            d=models["coupled",masked,s]; f=d["masks"].index(full)
            oracle.append(~d["correct"][f]&d["correct"].any(0))
        stability("D3",oracle,allnodes,masked=masked)
    for r in full:
        eligible=cov[r]; hard={}; soft={}
        for masked in (0,1):
            hard[masked]=[]; soft[masked]=[]
            for s in seeds:
                d=models["coupled",masked,s]; f=d["masks"].index(full); k=d["masks"].index(tuple(i for i in full if i!=r))
                delta=d["loss"][f]-d["loss"][k]; rescue=~d["correct"][f]&d["correct"][k]; damage=d["correct"][f]&~d["correct"][k]
                hard[masked].append(rescue); soft[masked].append(delta)
                lo,hi=ci(delta[eligible])
                add("loro",masked=masked,seed=s,r=r,n=int(eligible.sum()),mean_delta=float(delta[eligible].mean()),ci_low=lo,ci_high=hi,rescue=int((rescue&eligible).sum()),damage=int((damage&eligible).sum()))
                scores={"confidence":d["confidence"][k]-d["confidence"][f],"entropy":d["entropy"][f]-d["entropy"][k],"margin":d["margin"][k]-d["margin"][f]}
                for eps in EPS:
                    harmful=delta>eps; helpful=delta< -eps
                    for name,score in scores.items():
                        t=harmful[eligible]; v=score[eligible]; au,ap=auc(t,v)
                        chosen=score>0; tp=int((chosen&harmful&eligible).sum()); fp=int((chosen&~harmful&eligible).sum()); fn=int((~chosen&harmful&eligible).sum())
                        add("proxy",masked=masked,seed=s,r=r,epsilon=eps,proxy=name,n=len(t),prevalence=float(t.mean()),auroc=au,auprc=ap,spearman=rho(delta[eligible],v),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,inversion_harm=float((score[harmful&eligible]<0).mean()) if (harmful&eligible).any() else None,inversion_help=float((score[helpful&eligible]>0).mean()) if (helpful&eligible).any() else None,harm_subset_rho=rho(delta[harmful&eligible],score[harmful&eligible]),hard_auroc=auc(rescue[eligible],v)[0])
                    add("soft_counts",masked=masked,seed=s,r=r,epsilon=eps,harm=int((harmful&eligible).sum()),benefit=int((helpful&eligible).sum()),neutral=int((~harmful&~helpful&eligible).sum()))
            stability("D2_hard",hard[masked],eligible,masked=masked,r=r)
            for eps in EPS:
                stability("D2_soft",[v>eps for v in soft[masked]],eligible,soft[masked],masked=masked,r=r,epsilon=eps)
        stability("D8_hard",hard[0]+hard[1],eligible,r=r)
        for eps in EPS: stability("D8_soft",[v>eps for v in soft[0]+soft[1]],eligible,soft[0]+soft[1],r=r,epsilon=eps)
        for j,s in enumerate(seeds):
            for eps in EPS:
                for kind,A,B in [("hard",hard[0][j],hard[1][j]),("soft",soft[0][j]>eps,soft[1][j]>eps)]:
                    add("cross_training",seed=s,r=r,epsilon=eps,kind=kind,intersection=int((A&B&eligible).sum()),union=int(((A|B)&eligible).sum()),spearman=rho(soft[0][j][eligible],soft[1][j][eligible]))
    for masked in (0,1):
        for r,sr in itertools.permutations(full,2):
            for eps in EPS:
                bth=[]; htb=[]
                for s in seeds:
                    d=models["coupled",masked,s]; L=lambda m:d["loss"][d["masks"].index(m)]
                    x=L((r,))-L(()); z=L(tuple(sorted((r,sr))))-L((sr,))
                    bth.append((x< -eps)&(z>eps)); htb.append((x>eps)&(z< -eps))
                for direction,sets in [("benefit_to_harm",bth),("harm_to_benefit",htb)]:
                    stability("D7",sets,cov[r]&cov[sr],masked=masked,r=r,context=sr,epsilon=eps,direction=direction)
        for s in seeds:
            d=models["coupled",masked,s]; f=d["masks"].index(full)
            candidates=[f]+[d["masks"].index(tuple(i for i in full if i!=r)) for r in full]
            scores={"confidence":d["confidence"],"entropy":-d["entropy"],"margin":d["margin"]}
            choices={name:np.array(candidates)[v[candidates].argmax(0)] for name,v in scores.items()}
            choices["full"]=np.full(len(y),f)
            choices["oracle_loro"]=np.array(candidates)[d["loss"][candidates].argmin(0)]
            choices["random_one"]=rng.choice(candidates,size=len(y))
            # Budget-matched random controls preserve number of switched nodes.
            for name in list(scores):
                choice=choices[name]; n=int((choice!=f).sum()); c=np.full(len(y),f)
                if n: c[rng.choice(len(y),n,replace=False)]=rng.choice(candidates[1:],size=n)
                choices["random_matched_"+name]=c
            for name,k in choices.items():
                pred=d["pred"][k,np.arange(len(y))]; correct=(pred==y) if y.ndim==1 else (pred==y).all(-1); old=d["correct"][f]
                add("policy",masked=masked,seed=s,policy=name,macro=float(f1_score(y,pred,average="macro",zero_division=0)),accuracy=float(correct.mean()),micro=float(f1_score(y,pred,average="micro",zero_division=0)),switches=int((k!=f).sum()),rescue=int((correct&~old).sum()),damage=int((~correct&old).sum()))
    # BH across all reported overlap tests; exploratory, not independent replicates.
    ordered=sorted(tests,key=lambda r:r["p"]); q=1.
    for j in range(len(ordered)-1,-1,-1):
        q=min(q,ordered[j]["p"]*len(ordered)/(j+1)); ordered[j]["q_bh"]=q
    for name,rr in rows.items():
        with (out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r))); w.writeheader(); w.writerows(rr)
    (out/"protocol.json").write_text(json.dumps(dict(input=str(root),dataset=meta["dataset"],seeds=seeds,n=len(y),groups=meta["groups"],eps=EPS,permutations=a.permutations,bootstrap=a.bootstrap,rng=20261204,multilabel=bool(y.ndim==2),hard_metric="exact_match" if y.ndim==2 else "accuracy",limitations=["fixed split","test-only exploratory diagnostics","class-stratified null not difficulty-adjusted","node bootstrap assumes exchangeability","LORO is model-dependent","no learned attention or mask audited","random policy single draw"]),indent=2))
    print("Finished",out, "tables:",", ".join(rows))
if __name__=="__main__": main()
