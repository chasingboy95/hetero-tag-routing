"""Validation-calibrated prediction-space routing for heterophilic TAGs.

Transductive graph access, but disjoint train / checkpoint-val / router-fit /
router-select / test labels. No test labels used by model or router selection.
Run from repository root. Each completed split is saved atomically.
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from run_semantic_residual_v2 import DATASETS, make_model, match_initial_weights, write_csv
from src.datasets import load_graph_dataset
from src.models import SemanticRoutedGNN
from src.utils import build_norm_adj, build_semantic_knn_graph, set_seed

PAIRS = ("semantic_gnn", "v2_node", "struct_second")
# Fixed search spaces; ties prefer conservative / simpler settings.
WEIGHTS = (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)
THRESHOLDS = (float("inf"), .4, .3, .2, .1, .05, 0., -.05, -.1, -.2, -.3)
CUTOFFS = (0., .2, .4, .6, .8, 1.)
REGS = (1., .1, .01, .001)
UTILITY_THRESHOLDS = (float("inf"), .4, .3, .2, .1, .05, 0.)


def accuracy(p, y):
    return float(np.mean(p == y))


def entropy(p):
    return -(p*np.log(np.clip(p, 1e-12, 1.))).sum(1)


def margin(p):
    a = np.sort(p, axis=1)
    return a[:,-1] - a[:,-2]


def partition_val(val, y, seed):
    """Random label-independent partition of original validation indices.
    1/2 checkpoint, 1/4 router fit, 1/4 router selection.
    """
    ids = np.flatnonzero(val)
    ids = np.random.default_rng(seed + 17001).permutation(ids)
    a, b = len(ids)//2, 3*len(ids)//4
    parts = [ids[:a], ids[a:b], ids[b:]]
    if min(map(len, parts)) < 2:
        raise ValueError("validation partition too small")
    return parts


def mask_from(ids, n, device):
    m = torch.zeros(n, dtype=torch.bool, device=device)
    m[torch.as_tensor(ids, device=device)] = True
    return m


def train_base(model, data, kwargs, train, val, args, label):
    """Same optimizer / validation-accuracy checkpoint rule as V1/V2,
    without reading test labels at all.
    """
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    best, state, best_epoch = -1., None, 0
    for epoch in tqdm(range(args.epochs), desc=label, leave=False, disable=args.no_pbar):
        model.train()
        opt.zero_grad()
        logits = model(data.x, **kwargs)
        loss = F.cross_entropy(logits[train], data.y[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(data.x, **kwargs)[val].argmax(-1)
            acc = (pred == data.y[val]).float().mean().item()
        if acc > best:
            best, best_epoch = acc, epoch+1
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits = model(data.x, **kwargs)
        probs = logits.softmax(-1).cpu().numpy()
    return probs, best, best_epoch


def matched_model(name, data, classes, args, initial, rng, seed, device):
    if name == "struct_second":
        # Independent initialization and dropout; otherwise same architecture/budget.
        set_seed(seed + 100003)
        model = make_model("no_sem", data.x.size(1), classes, args).to(device)
        return model
    if name == "semantic_gnn":
        model = SemanticRoutedGNN(data.x.size(1), args.hidden_dim, classes,
            num_layers=4, dropout=.5, use_orig=False, use_sem=True,
            use_hp=False, use_residual=True, use_routing=True)
        st, d = model.state_dict(), args.hidden_dim
        for k, v in st.items():
            if k in initial and initial[k].shape == v.shape:
                v.copy_(initial[k])
            elif k.endswith("router.weight"):
                v.copy_(torch.cat([initial[k][[0,3], :d],
                                    initial[k][[0,3], 3*d:4*d]], dim=1))
            elif k.endswith("router.bias"):
                v.copy_(initial[k][[0,3]])
        model.load_state_dict(st)
    else:
        model = make_model(name, data.x.size(1), classes, args)
        match_initial_weights(model, initial, name, args.hidden_dim)
    model = model.to(device)
    torch.set_rng_state(rng[0])
    if rng[1] is not None:
        torch.cuda.set_rng_state_all(rng[1])
    return model


def graph_stats(edges, sims, n):
    """No labels: use unique directed non-self edges, row -> column."""
    e = edges.detach().cpu().numpy().astype(np.int64)
    w = sims.detach().cpu().numpy().astype(np.float64) if sims is not None else np.ones(e.shape[1])
    keep = e[0] != e[1]
    row, col, w = e[0,keep], e[1,keep], w[keep]
    keys = row*n+col
    _, idx = np.unique(keys, return_index=True)
    row, col, w = row[idx], col[idx], w[idx]
    deg = np.bincount(row,minlength=n).astype(float)
    mean_sim = np.bincount(row,weights=w,minlength=n)/np.maximum(deg,1)
    return row,col,deg,mean_sim


def neighbor_features(p, graph):
    row,col,deg,sim = graph
    n,c = p.shape
    denom = np.maximum(deg,1)
    agg = np.zeros((n,c),dtype=np.float64)
    np.add.at(agg,row,p[col])
    agg /= denom[:,None]
    # For isolates use zero features plus explicit missing-neighbor indicator.
    ent = entropy(agg)/np.log(c)
    agree = np.bincount(row,weights=(p.argmax(1)[row]==p.argmax(1)[col]),minlength=n)/denom
    edge_js = entropy((p[row]+p[col])/2)-(entropy(p[row])+entropy(p[col]))/2
    js = np.bincount(row,weights=edge_js,minlength=n)/denom
    valid = deg>0
    return np.column_stack([agree, np.where(valid,1-ent,0), js, agg.max(1)])


def features(p,q,orig,sem):
    cp,cq = p.max(1),q.max(1)
    mp,mq = margin(p),margin(q)
    ep,eq = entropy(p),entropy(q)
    js = entropy((p+q)/2)-(ep+eq)/2
    base = np.column_stack([cp,cq,cq-cp,mp,mq,mq-mp,ep,eq,ep-eq,js])
    # Structural second model control receives exactly the same graph covariates;
    # isolates are not artificially prevented from using its predictions.
    graph = np.column_stack([base,
        np.log1p(orig[2]), np.log1p(sem[2]), sem[3],
        orig[2]>0, sem[2]>0,
        neighbor_features(p,orig),neighbor_features(q,orig),
        neighbor_features(p,sem),neighbor_features(q,sem)])
    if not np.isfinite(graph).all():
        raise ValueError("nonfinite router features")
    return base,graph


def softmax(z):
    z=z-z.max(1,keepdims=True)
    e=np.exp(z)
    return e/e.sum(1,keepdims=True)


def fit_utility(x, u, reg):
    """Regularized multinomial logistic regression on {-1,0,+1}.
    Fit on disagreement nodes only. Expected utility P(+1)-P(-1).
    No sklearn dependency; CPU torch LBFGS in float64.
    """
    mean=x.mean(0)
    scale=x.std(0)
    scale[scale<1e-8]=1.
    xx=np.column_stack([(x-mean)/scale,np.ones(len(x))])
    xt=torch.from_numpy(xx).double()
    yt=torch.from_numpy((u+1).astype(np.int64))
    w=torch.zeros((xx.shape[1],3),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w],lr=1.,max_iter=100,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss=F.cross_entropy(xt@w,yt)+.5*reg*w[:-1].square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return mean,scale,w.detach().numpy()


def utility_score(x,fit):
    mean,scale,w=fit
    z=np.column_stack([(x-mean)/scale,np.ones(len(x))])@w
    p=softmax(z)
    return p[:,2]-p[:,0]


def pick_best(candidates, select, y):
    """Candidates ordered conservative first. Only router-select labels used."""
    best=None
    for setting,pred in candidates:
        acc=accuracy(pred[select],y[select])
        if best is None or acc>best[0]+1e-12:
            best=(acc,setting,pred)
    return best


def choose_routes(p,q,orig,sem,y,fit_ids,select,valid_sem):
    sp,qp=p.argmax(1),q.argmax(1)
    disagree=sp!=qp
    methods={"base":(sp,{}),"other":(qp,{}),
             "mean_ensemble":(((p+q)/2).argmax(1),{"weight":.5})}
    global_best=pick_best((({"weight":w},((1-w)*p+w*q).argmax(1)) for w in WEIGHTS),select,y)
    methods["global_ensemble"]=(global_best[2],global_best[1])
    # Same selection budget for semantic and structure-structure controls.
    for name, score in (("confidence_router",q.max(1)-p.max(1)),
                        ("margin_router",margin(q)-margin(p))):
        best=pick_best((({"threshold":None if np.isinf(t) else t,"max_struct_conf":c},
                       np.where(disagree & (score>t) & (p.max(1)<=c),qp,sp))
                      for t in THRESHOLDS for c in CUTOFFS),select,y)
        methods[name]=(best[2],best[1])
    f0,f1=features(p,q,orig,sem)
    fit=fit_ids[disagree[fit_ids]]
    u=(qp[fit]==y[fit]).astype(int)-(sp[fit]==y[fit]).astype(int)
    for name, x in (("logistic_router",f0),("graph_router",f1),
                    ("graph_router_masked",f1)):
        eligible=disagree & (valid_sem if name=="graph_router_masked" else True)
        if len(fit)<5 or len(np.unique(u))<2:
            methods[name]=(sp.copy(),{"fallback":"insufficient utility classes"})
            continue
        best=(accuracy(sp[select],y[select]),{"threshold":None},sp.copy())
        for reg in REGS:
            params=fit_utility(x[fit],u,reg)
            score=utility_score(x,params)
            if not np.isfinite(score).all():
                raise ValueError("nonfinite logistic score")
            for t in UTILITY_THRESHOLDS:
                pred=np.where(eligible & (score>t),qp,sp)
                acc=accuracy(pred[select],y[select])
                if acc>best[0]+1e-12:
                    best=(acc,{"reg":reg,"threshold":None if np.isinf(t) else t},pred)
        methods[name]=(best[2],best[1])
    return methods


def evaluate(dataset,split,pair,method,pred,base,y,test,select,setting):
    s=base[test]==y[test]
    c=pred[test]==y[test]
    r,d=(~s&c).sum(),(s&~c).sum()
    n=len(test)
    return dict(dataset=dataset,split=split,pair=pair,method=method,
                n_test=n,acc_pct=100*c.mean(),base_acc_pct=100*s.mean(),
                net_pp=100*(r-d)/n,rescue_pp=100*r/n,damage_pp=100*d/n,
                rescue_count=int(r),damage_count=int(d),
                changed_pct=100*np.mean(pred[test]!=base[test]),
                select_acc_pct=100*accuracy(pred[select],y[select]) if method!="oracle" else None,
                settings=json.dumps(setting,sort_keys=True))


def summarize(rows):
    groups={}
    for r in rows:
        groups.setdefault((r["dataset"],r["pair"],r["method"]),[]).append(r)
    out=[]
    for (d,p,m),rs in groups.items():
        a=np.array([r["acc_pct"] for r in rs])
        delta=np.array([r["net_pp"] for r in rs])
        out.append(dict(dataset=d,pair=p,method=m,n_splits=len(rs),
            mean_acc_pct=a.mean(),std_acc_pp=a.std(),mean_net_pp=delta.mean(),
            net_std_pp=delta.std(),wins=int((delta>1e-9).sum()),
            ties=int((abs(delta)<=1e-9).sum()),losses=int((delta< -1e-9).sum()),
            mean_rescue_pp=np.mean([r["rescue_pp"] for r in rs]),
            mean_damage_pp=np.mean([r["damage_pp"] for r in rs]),
            mean_changed_pct=np.mean([r["changed_pct"] for r in rs])))
    return out


def save(out,rows,base_rows):
    write_csv(out/"splits.csv",rows)
    write_csv(out/"summary.csv",summarize(rows))
    write_csv(out/"base_training.csv",base_rows)


def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def run_dataset(name,args,device,out,rows,base_rows):
    root=out/"completed"/name
    root.mkdir(parents=True,exist_ok=True)
    paths=[root/f"split_{i:02d}.json" for i in range(args.num_splits)]
    if all(p.exists() for p in paths):
        for p in paths:
            obj=json.loads(p.read_text())
            rows.extend(obj["rows"]);base_rows.extend(obj["base"])
        print(f"{name}: all splits already complete",flush=True)
        return
    data,classes,tr,va,te=load_graph_dataset(name,data_dir=args.data_dir,
        num_splits=max(10,args.num_splits),cstag_dir=str(Path(args.data_dir)/"tag_cstag"))
    data.x=torch.load(Path(args.emb_dir)/f"{DATASETS[name]}_qwen3_0.6b_task.pt",
                      map_location="cpu",weights_only=False)
    if data.x.ndim!=2 or data.x.size(0)!=data.num_nodes or data.y.ndim!=1:
        raise ValueError("feature/label shape mismatch")
    if min(m.size(1) for m in (tr,va,te))<args.num_splits:
        raise ValueError("insufficient masks")
    data=data.to(device)
    y=data.y.cpu().numpy()
    tr,va,te=[m.cpu().numpy().astype(bool) for m in (tr,va,te)]
    with torch.no_grad():
        edges,sim=build_semantic_knn_graph(data.x,k=min(args.knn_k,data.num_nodes-1),
            min_sim=args.min_sim,keep_ratio=args.keep_ratio)
        ao=build_norm_adj(data.edge_index,data.num_nodes)
        ase=build_norm_adj(edges,data.num_nodes)
        orig=graph_stats(data.edge_index,None,data.num_nodes)
        sem=graph_stats(edges,sim,data.num_nodes)
    del edges,sim
    for split,path in enumerate(paths):
        if path.exists():
            obj=json.loads(path.read_text())
            rows.extend(obj["rows"]);base_rows.extend(obj["base"])
            continue
        seed=args.seed+split
        train,val,test=[m[:,split] & (y>=0) for m in (tr,va,te)]
        if not all(m.any() for m in (train,val,test)) or (train&val).any() or (train&test).any() or (val&test).any():
            raise ValueError("invalid masks")
        checkpoint,fit_ids,select=partition_val(val,y,seed)
        test_ids=np.flatnonzero(test)
        train_mask=mask_from(np.flatnonzero(train),len(y),device)
        ck_mask=mask_from(checkpoint,len(y),device)
        set_seed(seed)
        ref=make_model("full",data.x.size(1),classes,args)
        initial={k:v.detach().clone() for k,v in ref.state_dict().items()}
        rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all() if device.type=="cuda" else None)
        del ref
        probs,bs={},[]
        for model_name in ("no_sem",)+PAIRS:
            model=matched_model(model_name,data,classes,args,initial,rng,seed,device)
            kwargs=dict(adj_orig=None if model_name=="semantic_gnn" else ao,
                adj_sem=ase if model_name in ("semantic_gnn","v2_node") else None)
            if device.type=="cuda":torch.cuda.synchronize(device)
            start=time.perf_counter()
            pr,va_acc,best_epoch=train_base(model,data,kwargs,train_mask,ck_mask,args,f"{name} {split+1} {model_name}")
            if device.type=="cuda":torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-start
            probs[model_name]=pr.astype(np.float64)
            bs.append(dict(dataset=name,split=split,model=model_name,
                n_train=int(train.sum()),n_checkpoint=len(checkpoint),n_router_fit=len(fit_ids),
                n_router_select=len(select),n_test=len(test_ids),best_epoch=best_epoch,
                checkpoint_acc_pct=100*va_acc,train_sec=elapsed,
                params=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            print(f"{name} split={split+1} {model_name} checkpoint={100*va_acc:.2f}% ({elapsed:.1f}s)",flush=True)
            del model,pr
        sr=[]
        base=probs["no_sem"].argmax(1)
        # Only router-fit and router-select labels enter choose_routes; enforce
        # that test labels are unavailable to that function.
        route_y=np.full_like(y,-1)
        route_y[fit_ids]=y[fit_ids]
        route_y[select]=y[select]
        for pair in PAIRS:
            p,q=probs["no_sem"],probs[pair]
            methods=choose_routes(p,q,orig,sem,route_y,fit_ids,select,sem[2]>0)
            for method,(pred,setting) in methods.items():
                sr.append(evaluate(name,split,pair,method,pred,base,y,test_ids,select,setting))
            other=q.argmax(1)
            oracle=base.copy()
            oracle[test_ids]=np.where(base[test_ids]==y[test_ids],base[test_ids],other[test_ids])
            sr.append(evaluate(name,split,pair,"oracle",oracle,base,y,test_ids,select,
                               {"posthoc_only":True}))
        # JSON supports plain Python scalars only.
        atomic_json(path,{"rows":sr,"base":bs})
        rows.extend(sr);base_rows.extend(bs)
        save(out,rows,base_rows)
        for r in sr:
            if r["method"] in ("base","other","global_ensemble","logistic_router","graph_router"):
                print(f"{name} split={split+1} {r['pair']} {r['method']}: {r['acc_pct']:.2f}% ({r['net_pp']:+.3f} pp)",flush=True)
    del data,ao,ase
    if device.type=="cuda":torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets",nargs="+",choices=list(DATASETS),default=["Roman-Empire","Amazon-Ratings","Children"])
    p.add_argument("--num_splits",type=int,default=3)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--hidden_dim",type=int,default=128)
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--knn_k",type=int,default=10)
    p.add_argument("--min_sim",type=float,default=.75)
    p.add_argument("--keep_ratio",type=float,default=.5)
    p.add_argument("--gate_bias",type=float,default=-3.)
    p.add_argument("--data_dir",default="data")
    p.add_argument("--emb_dir",default="data/embeddings")
    p.add_argument("--device",default="cuda")
    p.add_argument("--out_dir",default="logs/reliability_routing")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--no_pbar",action="store_true")
    args=p.parse_args()
    if min(args.num_splits,args.epochs,args.hidden_dim,args.knn_k)<1 or len(set(args.datasets))!=len(args.datasets):
        p.error("positive sizes and unique datasets required")
    if not 0<args.keep_ratio<=1 or not -1<=args.min_sim<=1:
        p.error("invalid graph settings")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    # CPU router optimization is small; avoid excessive BLAS threads.
    torch.set_num_threads(min(4,torch.get_num_threads()))
    out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    cp=out/"config.json"
    cfg={k:v for k,v in vars(args).items() if k not in ("resume","no_pbar")}
    cfg.update(version=1,num_layers=4,dropout=.5,weight_decay=5e-4,
               validation_partition="50% checkpoint / 25% router fit / 25% router select",
               second_seed_offset=100003,
               protocol="transductive; no test labels used in selection or fit")
    if cp.exists():
        if not args.resume or json.loads(cp.read_text())!=cfg:
            p.error("existing output: use --resume with identical settings or a new directory")
    else:
        if any(out.iterdir()):p.error("nonempty output without config")
        atomic_json(cp,cfg)
    rows,base_rows=[],[]
    for name in args.datasets:
        run_dataset(name,args,device,out,rows,base_rows)
        save(out,rows,base_rows)
    print(f"Saved: {out}/summary.csv",flush=True)


if __name__=="__main__":
    main()
