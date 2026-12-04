"""G0.5 exploratory, matched parameter diagnostics; NOT official SOTA."""
import argparse, csv, itertools, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def split_labels(y, trusted, split_seed=2026):
    ids=np.flatnonzero(trusted)
    strat=y[ids] if y.ndim==1 else None
    tr, rem=train_test_split(ids,test_size=.30,random_state=split_seed,stratify=strat)
    va,te=train_test_split(rem,test_size=.5,random_state=split_seed,
                            stratify=y[rem] if y.ndim==1 else None)
    for ix in (tr,va,te):
        if y.ndim==1 and len(np.unique(y[ix]))!=len(np.unique(y[ids])):
            raise ValueError("Missing class in split")
        if y.ndim==2 and ((y[ix].sum(0)==0).any() or (y[ix].sum(0)==len(ix)).any()):
            raise ValueError("Missing positive or negative multilabel support")
    return tr,va,te

def load_graph(name,root,device,*,split_seed=2026):
    from torch_geometric.datasets import HGBDataset
    from prepare_hgb_offline import install_hgb
    install_hgb(root, name)
    data=HGBDataset(str(root),name=name)[0]
    target=[t for t in data.node_types if "y" in data[t] and "train_mask" in data[t]]
    if len(target)!=1: raise ValueError(f"Unexpected targets {target}")
    target=target[0]; types=list(data.node_types); offsets={}; dims={}; xs={}; n=0
    for t in types:
        store=data[t]; count=int(store.num_nodes); offsets[t]=n; n+=count
        x=store.x.float() if "x" in store else torch.ones(count,1)
        if x.shape[0]!=count or not torch.isfinite(x).all(): raise ValueError(f"Invalid features {t}")
        xs[t]=F.normalize(x,p=2,dim=1).to(device); dims[t]=x.shape[1]
    edges=[]; etypes=list(data.edge_types); keys=[]
    for et in etypes:
        src,_,dst=et; e=data[et].edge_index.long()
        w=data[et].get("edge_weight")
        if w is not None and not torch.allclose(w,torch.ones_like(w)):
            raise ValueError(f"Non-unit edge weights: {et}")
        if e.numel()==0: raise ValueError(f"Empty relation: {et}")
        a=e[0]+offsets[src]; b=e[1]+offsets[dst]
        keys.append((torch.sort(a*n+b).values,torch.sort(b*n+a).values))
        deg=torch.bincount(b,minlength=n).float()
        adj=torch.sparse_coo_tensor(torch.stack([b,a]),1/deg[b],(n,n)).coalesce().to(device)
        edges.append(adj)
    groups=[]
    for i in range(len(edges)):
        matches=[j for j in range(i) if torch.equal(keys[i][0],keys[j][1])]
        prior=[g for g in groups if any(j in g for j in matches)]
        if len(prior)>1: raise ValueError("Ambiguous inverse mapping; inspect schema")
        if prior: prior[0].append(i)
        else: groups.append([i])
    if len(groups)>8: raise ValueError("More than eight relation groups; pre-register subset")
    y=data[target].y.cpu().numpy().copy(); trusted=data[target].train_mask.cpu().numpy().astype(bool)
    # Erase all potentially randomized official test labels before any analysis.
    y[~trusted]=-1
    if y.ndim==1 and (y[trusted]<0).any(): raise ValueError("Invalid trusted labels")
    split=split_labels(y,trusted,split_seed)
    if y.ndim==1 and not np.array_equal(np.unique(y[trusted]),np.arange(len(np.unique(y[trusted])))):
        raise ValueError("Non-contiguous class labels")
    c=y.shape[1] if y.ndim==2 else len(np.unique(y[trusted]))
    yy=torch.as_tensor(y,device=device,dtype=torch.float32 if y.ndim==2 else torch.long)
    idx=torch.arange(offsets[target],offsets[target]+len(y),device=device)
    # Reachable via an incoming edge of group, followed by at most one arbitrary edge.
    cov=[]
    for g in groups:
        a=torch.zeros(n,1,device=device)
        for i in g: a[edges[i].indices()[0]]=1
        b=a.clone()
        for adj in edges: b+=torch.sparse.mm(adj,a)
        cov.append((b[idx,0]>0).cpu().numpy())
    meta=dict(dataset=name,target=target,nodes={t:int(data[t].num_nodes) for t in types},
              feature_dims=dims,featureless=[t for t in types if "x" not in data[t]],
              groups=[[list(etypes[i]) for i in g] for g in groups],
              edge_counts=[int(data[e].edge_index.shape[1]) for e in etypes],
              edge_types=[list(e) for e in etypes],split_sizes=[len(i) for i in split],
              trusted=int(trusted.sum()),multilabel=y.ndim==2,classes=c,
              split_class_support=[(np.bincount(y[i],minlength=c) if y.ndim==1 else y[i].sum(0)).tolist() for i in split])
    return xs,dims,edges,groups,idx,yy,split,c,np.stack(cov),meta

class Diagnostic(nn.Module):
    def __init__(self,dims,edges,groups,h,c,drop,mode):
        super().__init__(); self.edges=edges;self.groups=groups;self.drop=drop;self.mode=mode
        self.proj=nn.ModuleList(nn.Linear(d,h) for d in dims.values())
        self.selfs=nn.ModuleList(nn.Linear(h,h) for _ in range(2))
        self.rels=nn.ModuleList(nn.ModuleList(nn.Linear(h,h,bias=False) for _ in edges) for _ in range(2))
        self.out=nn.Linear(h,c)
    def path(self,h,active):
        for layer in range(2):
            z=self.selfs[layer](h)
            for i in active:
                z=z+self.rels[layer][i](torch.sparse.mm(self.edges[i],h))
            h=F.dropout(F.relu(z),self.drop,training=self.training)
        return self.out(h)
    def forward(self,xs,idx,mask):
        h=torch.cat([F.relu(p(x)) for p,x in zip(self.proj,xs.values())],dim=0)
        if self.mode=="mlp": return self.path(h,[])[idx]
        if self.mode=="coupled":
            return self.path(h,[i for g in mask for i in self.groups[g]])[idx]
        # Fixed denominator; inactive views receive the same self-only branch.
        empty=None; outs=[]
        for g in range(len(self.groups)):
            if g in mask: outs.append(self.path(h,self.groups[g])[idx])
            else:
                if empty is None: empty=self.path(h,[])[idx]
                outs.append(empty)
        return torch.stack(outs).mean(0)

def lossvec(z,y):
    return F.cross_entropy(z,y,reduction="none") if y.ndim==1 else F.binary_cross_entropy_with_logits(z,y,reduction="none").mean(1)
def pred(z,y): return z.argmax(1) if y.ndim==1 else (z>=0).long()
def metrics(z,y):
    p=pred(z,y).detach().cpu().numpy(); yy=y.cpu().numpy()
    return dict(macro=float(f1_score(yy,p,average="macro",zero_division=0)),
                micro=float(f1_score(yy,p,average="micro",zero_division=0)),
                accuracy=float(np.mean(p==yy) if yy.ndim==1 else np.mean(np.all(p==yy,axis=1))))
def correct(z,y):
    eq=pred(z,y)==y
    return eq if y.ndim==1 else eq.all(1)

def masks_for(m):
    full=tuple(range(m))
    return sorted(set([(),full]+[(i,) for i in full]+[tuple(j for j in full if j!=i) for i in full]+list(itertools.combinations(full,2))),key=lambda x:(len(x),x))
def train(graph,mode,masked,seed,h,lr,drop,epochs,patience,*,model_factory=Diagnostic):
    xs,dims,edges,groups,idx,y,split,c,_,_=graph
    tr,va,_=map(lambda x:torch.as_tensor(x,device=y.device),split)
    seed_all(seed); model=model_factory(dims,edges,groups,h,c,drop,mode).to(y.device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0005)
    full=tuple(range(len(groups))); best=-1; state=None; wait=0; best_epoch=0
    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        mask=full
        # Sample exactly one removed group (not a new random group per element).
        if masked and random.random()<.5:
            removed=random.randrange(len(full));mask=tuple(i for i in full if i!=removed)
        loss=lossvec(model(xs,idx,mask)[tr],y[tr]).mean()
        if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss")
        loss.backward();opt.step()
        model.eval()
        with torch.no_grad(): v=metrics(model(xs,idx,full)[va],y[va])["macro"]
        if v>best+1e-9:
            best=v;best_epoch=epoch+1;state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()};wait=0
        else: wait+=1
        if wait>=patience:break
    model.load_state_dict(state);model.eval()
    return model,best,best_epoch

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def evaluate(graph,model,mode,masked,seed,base):
    xs,_,_,groups,idx,y,split,_,coverage,meta=graph
    va,te=map(lambda x:torch.as_tensor(x,device=y.device),split[1:])
    full=tuple(range(len(groups))); masks=masks_for(len(groups)) if mode!="mlp" else [full]
    with torch.no_grad():
        logits={m:model(xs,idx,m) for m in masks}
    yte=y[te]; l={m:lossvec(z[te],yte).cpu().numpy() for m,z in logits.items()}
    corr={m:correct(z[te],yte).cpu().numpy() for m,z in logits.items()}
    val={m:metrics(z[va],y[va])["macro"] for m,z in logits.items()}
    global_mask=max(masks,key=lambda m:val[m])
    ls=np.stack([l[m] for m in masks]); best=ls.argmin(0)
    stack=torch.stack([logits[m][te] for m in masks])
    oracle=stack[torch.as_tensor(best,device=y.device),torch.arange(len(te),device=y.device)]
    b=dict(dataset=meta["dataset"],mode=mode,masked=masked,seed=seed)
    perf=[dict(**b,policy="full",**metrics(logits[full][te],yte)),
          dict(**b,policy="validation_global",mask=str(global_mask),**metrics(logits[global_mask][te],yte)),
          dict(**b,policy="oracle_min_loss",**metrics(oracle,yte),any_correct=float(np.stack(list(corr.values())).any(0).mean()))]
    harms=[]; pairs=[]
    if mode!="mlp":
        for r in full:
            m=tuple(i for i in full if i!=r); d=l[full]-l[m]; eligible=coverage[r,split[2]]
            for eps in (.01,.05,.1):
                harms.append(dict(**b,r=r,epsilon=eps,n=len(d),eligible=int(eligible.sum()),
                    global_delta=float(d.mean()),eligible_delta=float(d[eligible].mean()) if eligible.any() else None,
                    harm=float((d[eligible]>eps).mean()) if eligible.any() else None,
                    wrong_to_correct=float((~corr[full][eligible]&corr[m][eligible]).mean()) if eligible.any() else None,
                    correct_to_wrong=float((corr[full][eligible]&~corr[m][eligible]).mean()) if eligible.any() else None))
        for r,s in itertools.permutations(full,2):
            eligible=coverage[r,split[2]]&coverage[s,split[2]]
            d0=l[(r,)]-l[()];d1=l[tuple(sorted((r,s)))]-l[(s,)]
            for eps in (.01,.05,.1):
                pairs.append(dict(**b,r=r,s=s,epsilon=eps,eligible=int(eligible.sum()),
                    benefit_to_harm=float(((d0[eligible]<-eps)&(d1[eligible]>eps)).mean()) if eligible.any() else None,
                    harm_to_benefit=float(((d0[eligible]>eps)&(d1[eligible]<-eps)).mean()) if eligible.any() else None))
    np.savez_compressed(base/f"{mode}_{int(masked)}_{seed}.npz",
        test_ids=split[2], y=yte.cpu().numpy(), masks=np.array([str(m) for m in masks]),
        logits=np.stack([logits[m][te].cpu().numpy() for m in masks]),coverage=coverage[:,split[2]])
    return perf,harms,pairs

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=["DBLP","ACM","IMDB"],default="DBLP")
    p.add_argument("--root",default="data/hgb");p.add_argument("--out",default="results/g05")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--inspect",action="store_true");p.add_argument("--smoke",action="store_true")
    p.add_argument("--core-only",action="store_true",help="Skip path-deficient independent baselines")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    a=p.parse_args(); torch.set_num_threads(min(8,torch.get_num_threads()))
    graph=load_graph(a.dataset,Path(a.root),torch.device(a.device));meta=graph[-1]
    print(json.dumps(meta,indent=2),flush=True)
    if a.inspect:return
    base=Path(a.out)/a.dataset/("smoke" if a.smoke else "screen")
    base.mkdir(parents=True,exist_ok=False)
    (base/"meta.json").write_text(json.dumps(dict(**meta,device=a.device,torch=torch.__version__,
        split_seed=2026,seeds=a.seeds,smoke=a.smoke),indent=2))
    np.savez_compressed(base/"split.npz",train=graph[6][0],val=graph[6][1],test=graph[6][2])
    ps=[];hs=[];rs=[];trials=[]
    grid=list(itertools.product([64,128],[.005,.01],[.3,.5])) if not a.smoke else [(32,.01,.3)]
    configs=[("mlp",False),("coupled",False),("independent",False),("coupled",True),("independent",True)]
    if a.core_only: configs=[x for x in configs if x[0]!="independent"]
    for seed in a.seeds:
        for mode,masked in configs:
            best=-1; chosen=None; t0=time.perf_counter()
            for h,lr,drop in grid:
                model,v,ep=train(graph,mode,masked,seed,h,lr,drop,3 if a.smoke else 150,25)
                trials.append(dict(seed=seed,mode=mode,masked=masked,h=h,lr=lr,drop=drop,val_macro=v,epoch=ep))
                if v>best: best=v;chosen=model
            perf,harms,pairs=evaluate(graph,chosen,mode,masked,seed,base)
            for r in perf:r.update(val_macro=best,params=sum(p.numel() for p in chosen.parameters()),seconds=time.perf_counter()-t0)
            ps+=perf;hs+=harms;rs+=pairs
            for name,rows in [("performance.csv",ps),("harm.csv",hs),("reversals.csv",rs),("trials.csv",trials)]:write_csv(base/name,rows)
            print(perf[0],flush=True)
    print("Finished",base)
if __name__=="__main__":main()
