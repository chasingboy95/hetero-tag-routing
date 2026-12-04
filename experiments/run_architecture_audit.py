"""Decision audit: ACM reference-style adapters and separated NoSem ablations.

ACM formulas based on SitaoLuan/ACM-GNN commit
75b4853f29b2ce0844283e4a64c4b1120feb295c, ACM-Pytorch/models/layers.py
and models.py. This is an independent sparse adaptation, NOT a claim of
bitwise official reproduction. Shared TAG X, masks, CE/Adam, val selection.
No test labels are used for hyperparameter selection.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.datasets import load_graph_dataset
from src.models import ACMGCN, SemanticRoutedGNN
from src.experiment_utils import DATASETS, write_csv, atomic_json
from src.utils import build_norm_adj, set_seed

# Equal bounded search for every primary family. Fixed before test evaluation.
GRID = ((.01, .0005, .5), (.005, .0005, .5), (.01, .0005, .3))
PRIMARY = ("acm_reference_l2", "acmii_reference_l2", "acm_reference_l4",
           "acm_reference_l4_sym", "ours_l2", "ours_l4")
ABLATIONS = ("no_channel_ln", "no_layer_residual", "no_anchor", "no_residual_anchor")
VARIANTS = ("acm_legacy",) + PRIMARY + ABLATIONS


class ACMReferenceLayer(nn.Module):
    """Three active channels, official attention and initialization bounds."""
    def __init__(self, din, dout, variant=False):
        super().__init__()
        self.variant = variant
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(din,dout)) for _ in range(3)])
        self.att = nn.ParameterList([nn.Parameter(torch.empty(dout,1)) for _ in range(3)])
        self.mix = nn.Parameter(torch.empty(3,3))
        for w in self.weights:
            nn.init.uniform_(w,-1/math.sqrt(dout),1/math.sqrt(dout))
        for a in self.att:
            nn.init.uniform_(a,-1.,1.)
        nn.init.uniform_(self.mix,-1/math.sqrt(3),1/math.sqrt(3))

    def forward(self,x,a):
        low,high,ego=[x@w for w in self.weights]
        if self.variant:  # ACMII: activation before propagation
            low,high=F.relu(low),F.relu(high)
            low=torch.sparse.mm(a,low)
            high=high-torch.sparse.mm(a,high)
        else:
            low=F.relu(torch.sparse.mm(a,low))
            high=F.relu(high-torch.sparse.mm(a,high))
        ego=F.relu(ego)
        views=(low,high,ego)
        scores=torch.cat([v@w for v,w in zip(views,self.att)],dim=1)
        gate=torch.softmax(torch.sigmoid(scores)@self.mix/3.,dim=1)
        return 3.*sum(gate[:,i:i+1]*v for i,v in enumerate(views))


class ACMReference(nn.Module):
    """Two-layer reference-style ACM; L4 is our depth extension, not official."""
    def __init__(self,din,dout,h,layers,dropout,variant=False):
        super().__init__()
        self.dropout=dropout
        dims=[din]+[h]*(layers-1)+[dout]
        self.layers=nn.ModuleList([ACMReferenceLayer(a,b,variant) for a,b in zip(dims[:-1],dims[1:])])

    def forward(self,x,adj_orig=None,**kwargs):
        x=F.dropout(x,p=self.dropout,training=self.training)
        for i,layer in enumerate(self.layers):
            x=layer(x,adj_orig)
            if i<len(self.layers)-1:
                x=F.dropout(F.relu(x),p=self.dropout,training=self.training)
        return x


def row_adj(edges,n):
    # Official-style D^-1(A+I); sparse, no N*N allocation.
    ids=torch.arange(n,device=edges.device)
    e=torch.cat([edges,torch.stack([ids,ids])],dim=1)
    a=torch.sparse_coo_tensor(e,torch.ones(e.size(1),device=e.device),(n,n)).coalesce()
    row,col=a.indices()
    w=a.values()
    deg=torch.zeros(n,device=e.device).scatter_add_(0,row,w)
    return torch.sparse_coo_tensor(a.indices(),w/deg[row].clamp_min(1),(n,n)).coalesce()


def build(name,din,c,h,dropout):
    if name=="acm_legacy":
        return ACMGCN(din,h,c,dropout=dropout)
    if name.startswith("acm"):
        return ACMReference(din,c,h,4 if "_l4" in name else 2,dropout,name.startswith("acmii"))
    depth=2 if name=="ours_l2" else 4
    m=SemanticRoutedGNN(din,h,c,num_layers=depth,dropout=dropout,
                        use_sem=False,use_orig=True,use_hp=True,use_routing=True,use_residual=True)
    # All variants start with exactly the same full-model draws (same seed).
    # Only the requested module is changed; anchor slice retains H_L weights.
    if name=="no_channel_ln":
        for layer in m.layers:
            for attr in ("norm_id","norm_lp","norm_hp"):
                setattr(layer,attr,nn.Identity())
    if name in ("no_layer_residual","no_residual_anchor"):
        for layer in m.layers:
            layer.use_residual=False
    if name in ("no_anchor","no_residual_anchor"):
        old=m.cls
        new=nn.Linear(h,c)
        with torch.no_grad():
            new.weight.copy_(old.weight[:,h:])
            new.bias.copy_(old.bias)
        m.cls=new
        m.use_residual=False
    return m


def candidate(name,data,c,adj,tr,va,args,seed,hp):
    lr,wd,dropout=hp
    set_seed(seed)
    # Preserve the same post-construction RNG for the anchor-only interventions.
    model=build(name,data.x.size(1),c,args.hidden_dim,dropout).to(data.x.device)
    if name in ("no_anchor","no_residual_anchor"):
        set_seed(seed)
        ref=build("ours_l4",data.x.size(1),c,args.hidden_dim,dropout)
        del ref
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    best=-1.; best_epoch=0; state=None
    start=time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits=model(data.x,adj_orig=adj)
        loss=F.cross_entropy(logits[tr],data.y[tr])
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss: {name} seed={seed} hp={hp}")
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred=model(data.x,adj_orig=adj)[va].argmax(-1)
            acc=(pred==data.y[va]).float().mean().item()
        if acc>best:
            best,best_epoch,state=acc,epoch+1,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if data.x.is_cuda:torch.cuda.synchronize(data.x.device)
    elapsed=time.perf_counter()-start
    model.load_state_dict(state)
    model.eval()
    info=dict(lr=lr,wd=wd,dropout=dropout,val_acc_pct=100*best,best_epoch=best_epoch,
              params=sum(p.numel() for p in model.parameters() if p.requires_grad),train_sec=elapsed)
    return model,info


def aggregate(rows):
    out=[]
    for d,v in dict.fromkeys((r["dataset"],r["variant"]) for r in rows):
        rs=[r for r in rows if r["dataset"]==d and r["variant"]==v]
        a=np.array([r["test_acc_pct"] for r in rs])
        delta=np.array([r["delta_vs_ours_l4_pp"] for r in rs])
        out.append(dict(dataset=d,variant=v,n_splits=len(rs),mean_acc_pct=float(a.mean()),
                        std_acc_pp=float(a.std()),delta_vs_ours_l4_pp=float(delta.mean()),
                        delta_std_pp=float(delta.std()),wins_vs_ours_l4=int((delta>1e-8).sum()),
                        ties_vs_ours_l4=int((abs(delta)<=1e-8).sum()),
                        losses_vs_ours_l4=int((delta< -1e-8).sum()),
                        mean_val_acc_pct=float(np.mean([r["val_acc_pct"] for r in rs])),
                        params=rs[0]["params"],mean_train_sec=float(np.mean([r["train_sec"] for r in rs]))))
    return out


def save(out,rows,trials):
    write_csv(out/"splits.csv",rows)
    write_csv(out/"summary.csv",aggregate(rows))
    write_csv(out/"validation_trials.csv",trials)
    contrasts=[]
    for d,s in dict.fromkeys((r["dataset"],r["split"]) for r in rows):
        a={r["variant"]:r["test_acc_pct"] for r in rows if r["dataset"]==d and r["split"]==s}
        if not all(v in a for v in VARIANTS):continue
        # Validation-selected family, not best test accuracy.
        candidates=[r for r in rows if r["dataset"]==d and r["split"]==s and r["variant"].startswith("acm") and r["variant"]!="acm_legacy"]
        winner=max(candidates,key=lambda r:r["val_acc_pct"])
        contrasts.append(dict(dataset=d,split=s,acm_selected_by_val=winner["variant"],
            ours_vs_selected_acm_pp=a["ours_l4"]-winner["test_acc_pct"],
            ours_depth_gain_pp=a["ours_l4"]-a["ours_l2"],
            channel_ln_gain_pp=a["ours_l4"]-a["no_channel_ln"],
            layer_residual_gain_pp=a["ours_l4"]-a["no_layer_residual"],
            anchor_gain_pp=a["ours_l4"]-a["no_anchor"],
            combined_residual_anchor_gain_pp=a["ours_l4"]-a["no_residual_anchor"]))
    write_csv(out/"contrasts_splits.csv",contrasts)
    summaries=[]
    for d in dict.fromkeys(r["dataset"] for r in contrasts):
        rs=[r for r in contrasts if r["dataset"]==d]
        row=dict(dataset=d,n_splits=len(rs))
        for k in rs[0]:
            if k in ("dataset","split","acm_selected_by_val"):continue
            a=np.array([r[k] for r in rs])
            row[k]=float(a.mean());row[k+"_std"]=float(a.std());row[k+"_wins"]=int((a>1e-8).sum())
        summaries.append(row)
    write_csv(out/"contrasts_summary.csv",summaries)


def run_dataset(d,args,device,out,rows,trials):
    root=out/"completed"/d
    root.mkdir(parents=True,exist_ok=True)
    paths=[root/f"split_{i:02d}.json" for i in range(args.num_splits)]
    if all(p.exists() for p in paths):
        for p in paths:
            obj=json.loads(p.read_text());rows.extend(obj["rows"]);trials.extend(obj["trials"])
        print(f"{d}: all splits already complete",flush=True)
        return
    data,c,tr,va,te=load_graph_dataset(d,data_dir=args.data_dir,num_splits=max(10,args.num_splits),
                                      cstag_dir=str(Path(args.data_dir)/"tag_cstag"))
    data.x=torch.load(Path(args.emb_dir)/f"{DATASETS[d]}_qwen3_0.6b_task.pt",map_location="cpu",weights_only=False)
    if data.x.ndim!=2 or data.x.size(0)!=data.num_nodes or data.y.ndim!=1:
        raise ValueError("feature/label shape mismatch")
    if min(m.size(1) for m in (tr,va,te))<args.num_splits:raise ValueError("insufficient masks")
    data=data.to(device)
    tr,va,te=[m.to(device).bool() for m in (tr,va,te)]
    sym=build_norm_adj(data.edge_index,data.num_nodes)
    row=row_adj(data.edge_index,data.num_nodes)
    for split,p in enumerate(paths):
        if p.exists():
            obj=json.loads(p.read_text());rows.extend(obj["rows"]);trials.extend(obj["trials"])
            continue
        train,val,test=[m[:,split] & (data.y>=0) for m in (tr,va,te)]
        masks=(train,val,test)
        if not all(bool(m.any()) for m in masks) or any(bool((masks[i]&masks[j]).any()) for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError("invalid masks")
        seed=args.seed+split
        sr,st=[],[]
        selected=None
        for name in VARIANTS:
            adj=row if name.startswith(("acm_reference","acmii_reference")) and not name.endswith("_sym") else sym
            grid=(GRID[0],) if name=="acm_legacy" else ((selected,) if name in ABLATIONS else GRID[:args.grid_size])
            best_model=None;best_info=None
            for hp in grid:
                m,info=candidate(name,data,c,adj,train,val,args,seed,hp)
                st.append(dict(dataset=d,split=split,variant=name,**info))
                if best_info is None or info["val_acc_pct"]>best_info["val_acc_pct"]:
                    if best_model is not None:del best_model
                    best_model,best_info=m,info
                del m
            if name=="ours_l4":
                selected=(best_info["lr"],best_info["wd"],best_info["dropout"])
            # Only the validation-winning candidate is evaluated on test.
            with torch.no_grad():
                pred=best_model(data.x,adj_orig=adj)[test].argmax(-1)
                acc=100*(pred==data.y[test]).float().mean().item()
            sr.append(dict(dataset=d,split=split,seed=seed,variant=name,n_test=int(test.sum()),test_acc_pct=acc,
                           adjacency="row" if adj is row else "symmetric",**best_info))
            print(f"{d} split={split+1} {name}: val={best_info['val_acc_pct']:.3f}% test={acc:.3f}% hp={best_info['lr']}/{best_info['dropout']}",flush=True)
            del best_model
        base=next(r["test_acc_pct"] for r in sr if r["variant"]=="ours_l4")
        for r in sr:r["delta_vs_ours_l4_pp"]=r["test_acc_pct"]-base
        atomic_json(p,{"rows":sr,"trials":st})
        rows.extend(sr);trials.extend(st);save(out,rows,trials)
    del data,sym,row
    if device.type=="cuda":torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets",nargs="+",choices=list(DATASETS),default=["Roman-Empire","Amazon-Ratings"])
    p.add_argument("--num_splits",type=int,default=3)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--hidden_dim",type=int,default=128)
    p.add_argument("--grid_size",type=int,choices=(1,2,3),default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--data_dir",default="data")
    p.add_argument("--emb_dir",default="data/embeddings")
    p.add_argument("--device",default="cuda")
    p.add_argument("--out_dir",default="logs/architecture_audit")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if min(args.num_splits,args.epochs,args.hidden_dim)<1 or len(set(args.datasets))!=len(args.datasets):
        p.error("positive sizes and unique datasets required")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():p.error("CUDA unavailable")
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    cp=out/"config.json"
    cfg={k:v for k,v in vars(args).items() if k!="resume"}
    cfg.update(version=1,grid=[list(x) for x in GRID[:args.grid_size]],variants=list(VARIANTS),
        official_source="SitaoLuan/ACM-GNN@75b4853f29b2ce0844283e4a64c4b1120feb295c",
        protocol="shared raw X and masks, Adam CE, val accuracy checkpoint and hyperparameter selection; reference-style sparse ACM, not official end-to-end reproduction",
        ablations="reuse selected ours_l4 hp; separate channel LN, layer residual and final anchor")
    if cp.exists():
        if not args.resume or json.loads(cp.read_text())!=cfg:p.error("use --resume with identical settings or new output directory")
    else:
        if any(out.iterdir()):p.error("nonempty output without config")
        atomic_json(cp,cfg)
    rows=[];trials=[]
    for d in args.datasets:
        run_dataset(d,args,device,out,rows,trials);save(out,rows,trials)
    print(f"Saved: {out}/summary.csv and contrasts_summary.csv",flush=True)


if __name__=="__main__":
    main()
