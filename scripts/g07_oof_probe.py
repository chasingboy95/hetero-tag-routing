"""OOF feasibility probe: fixed backbone protocol, no outer-test label tuning.
Uses full-batch transductive features/topology, not held-out labels.
"""
import argparse, csv, json, itertools
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax, expit
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from g05_screen import load_graph, Diagnostic, seed_all, lossvec, metrics

def fit(graph, train_ids, seed, masked, epochs):
    xs,dims,edges,groups,idx,y,split,c,_,_=graph
    seed_all(seed)
    model=Diagnostic(dims,edges,groups,64,c,.3,"coupled").to(y.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0005)
    rng=np.random.default_rng(seed)
    full=tuple(range(len(groups)))
    tr=torch.as_tensor(train_ids,device=y.device)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        mask=full
        if masked and rng.random()<.5:
            r=rng.integers(len(full)); mask=tuple(i for i in full if i!=r)
        loss=lossvec(model(xs,idx,mask)[tr],y[tr]).mean()
        if not torch.isfinite(loss): raise ValueError("nonfinite loss")
        loss.backward(); opt.step()
    model.eval()
    return model

def stats(z,multi):
    if multi:
        p=expit(z); ent=(np.logaddexp(0,z)-p*z).mean(-1)
        return np.stack([np.maximum(p,1-p).mean(-1),-ent,np.abs(2*p-1).mean(-1)],-1),p
    p=softmax(z,axis=-1); a=np.sort(p,axis=-1)
    return np.stack([a[:,-1],(p*np.log(np.clip(p,1e-15,1))).sum(-1),a[:,-1]-a[:,-2]],-1),p

def collect(graph, model, nodes):
    xs,dims,edges,groups,idx,y,split,c,cov,meta=graph
    full=tuple(range(len(groups))); multi=y.ndim==2
    ids=torch.as_tensor(nodes,device=y.device)
    with torch.no_grad():
        z0=model(xs,idx,full)[ids]; l0=lossvec(z0,y[ids]).cpu().numpy()
        target=meta["target"]; attr=xs[target][ids].cpu().numpy()
        s0,p0=stats(z0.cpu().numpy(),multi)
        deg=[]
        for edge in edges:
            ix=edge.coalesce().indices()
            d=torch.bincount(ix[0],minlength=edge.shape[0])
            deg.append(torch.log1p(d[idx[ids]].float()).cpu().numpy())
        structure=np.stack(deg,-1)
        h=torch.cat([torch.relu(p(x)) for p,x in zip(model.proj,xs.values())],dim=0)
        features=[]; deltas=[]; eligible=[]; zs=[z0.cpu().numpy()]
        for r in full:
            zr=model(xs,idx,tuple(i for i in full if i!=r))[ids]
            delta=l0-lossvec(zr,y[ids]).cpu().numpy()
            sr,pr=stats(zr.cpu().numpy(),multi)
            one=np.tile(np.eye(len(full))[r],(len(nodes),1))
            # Immediate incoming relation alignment; absent paths recorded by coverage.
            agg=sum((torch.sparse.mm(edges[i],h) for i in groups[r]),torch.zeros_like(h))
            cos=torch.nn.functional.cosine_similarity(h[idx[ids]],agg[idx[ids]],dim=-1).cpu().numpy()[:,None]
            static=np.concatenate([attr,structure,one,cov[:,nodes].T],1)
            response=np.concatenate([sr-s0,np.abs(pr-p0),np.abs(zr.cpu().numpy()-z0.cpu().numpy())],1)
            features.append(dict(proxy=sr-s0,static=static,full=np.concatenate([static,s0,cos],1),response=np.concatenate([static,s0,cos,response],1)))
            deltas.append(delta);eligible.append(cov[r,nodes]);zs.append(zr.cpu().numpy())
    return dict(X={k:np.stack([f[k] for f in features],1) for k in features[0]},delta=np.stack(deltas,1),eligible=np.stack(eligible,1),logits=np.stack(zs,1),y=y[ids].cpu().numpy())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["DBLP","ACM","IMDB"],default="DBLP")
    p.add_argument("--root",default="data/hgb"); p.add_argument("--out",default="results/g07_probe")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44]);p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--masked",type=int,choices=[0,1],default=1)
    a=p.parse_args();torch.set_num_threads(min(8,torch.get_num_threads()))
    graph=load_graph(a.dataset,Path(a.root),torch.device(a.device)); tr,va,te=graph[6]
    y=graph[5].cpu().numpy(); out=Path(a.out)/a.dataset;out.mkdir(parents=True,exist_ok=False)
    rows=[]; policies=[]
    def score(t,s):
        return (float(roc_auc_score(t,s)),float(average_precision_score(t,s))) if np.unique(t).size==2 else (None,None)
    def flatten(d,k):return d["X"][k][d["eligible"]]
    def labels(d):return (d["delta"]>.05)[d["eligible"]].astype(int)
    def policy(d,s,threshold):
        shape=d["eligible"].shape; mat=np.full(shape,-np.inf);mat[d["eligible"]]=s
        choice=mat.argmax(1)+1;choice[mat.max(1)<=threshold]=0
        z=d["logits"][np.arange(len(choice)),choice]; yy=d["y"];pred=z.argmax(-1) if yy.ndim==1 else z>=0
        return float(f1_score(yy,pred,average="macro",zero_division=0)),float(f1_score(yy,pred,average="micro",zero_division=0)),int((choice>0).sum())
    for seed in a.seeds:
        cv=StratifiedKFold(5,shuffle=True,random_state=seed) if y.ndim==1 else KFold(5,shuffle=True,random_state=seed)
        folds=list(cv.split(tr,y[tr] if y.ndim==1 else None)); pieces=[]; order=[]
        for j,(fit_i,hold_i) in enumerate(folds):
            model=fit(graph,tr[fit_i],seed*10+j,a.masked,a.epochs)
            pieces.append(collect(graph,model,tr[hold_i])); order.extend(tr[hold_i].tolist())
        if sorted(order)!=sorted(tr.tolist()) or len(set(order))!=len(tr):raise ValueError("OOF coverage failure")
        oof={k:np.concatenate([d[k] for d in pieces]) for k in ("delta","eligible","logits","y")}
        oof["X"]={k:np.concatenate([d["X"][k] for d in pieces]) for k in pieces[0]["X"]}
        model=fit(graph,tr,seed,a.masked,a.epochs)
        v=collect(graph,model,va);t=collect(graph,model,te)
        train_y=labels(oof)
        if np.unique(train_y).size<2:raise ValueError("OOF lacks both utility classes")
        candidates={}
        for j,name in enumerate(("confidence","entropy","margin")):
            candidates[name]=(flatten(v,"proxy")[:,j],flatten(t,"proxy")[:,j],False)
        for k in ("proxy","static","full","response"):
            for kind,clf in [("lr",make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))),("gbdt",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=seed))]:
                clf.fit(flatten(oof,k),train_y)
                candidates[k+"_"+kind]=(clf.predict_proba(flatten(v,k))[:,1],clf.predict_proba(flatten(t,k))[:,1],True)
        for name,(sv,st,learned) in candidates.items():
            au,ap=score(labels(t),st);av,pv=score(labels(v),sv)
            rows.append(dict(seed=seed,method=name,val_auroc=av,val_auprc=pv,test_auroc=au,test_auprc=ap,test_prevalence=float(labels(t).mean()),oof_prevalence=float(train_y.mean())))
            thresholds=[np.inf]+list(np.unique(np.quantile(sv,[0,.25,.5,.75,.9,.95]))) if len(sv) else [np.inf]
            if not learned:thresholds.append(0.)
            tau=max(thresholds,key=lambda x:policy(v,sv,x)[0])
            macro,micro,n=policy(t,st,tau)
            policies.append(dict(seed=seed,method=name,threshold=tau,val_macro=policy(v,sv,tau)[0],test_macro=macro,test_micro=micro,switches=n))
        for name,ds in [("val",v),("test",t)]:
            z=ds["logits"][:,0]; yy=ds["y"];pred=z.argmax(-1) if yy.ndim==1 else z>=0
            print(seed,name,"full",f1_score(yy,pred,average="macro",zero_division=0),flush=True)
        macro,micro,n=policy(t,np.zeros(t["eligible"].sum()),np.inf)
        policies.append(dict(seed=seed,method="full",threshold=np.inf,val_macro=policy(v,np.zeros(v["eligible"].sum()),np.inf)[0],test_macro=macro,test_micro=micro,switches=n))
        np.savez_compressed(out/f"oof_{seed}.npz",nodes=np.asarray(order),delta=oof["delta"],eligible=oof["eligible"],test_ids=te,test_delta=t["delta"],test_eligible=t["eligible"],**{"test_"+k:v[1] for k,v in candidates.items()})
    for name,rr in [("probe",rows),("policy",policies)]:
        with (out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    (out/"protocol.json").write_text(json.dumps(dict(dataset=a.dataset,seeds=a.seeds,epochs=a.epochs,masked=a.masked,folds=5,epsilon=.05,limitations=["fixed epochs without early stopping","full-train transfer only, no OOF ensemble","transductive graph","single fixed outer split","no paired bootstrap yet","full features include model-dependent alignment","no separate single-view disagreement features","no MLP probe yet"]),indent=2))
    print("Finished",out)
if __name__=="__main__":main()
