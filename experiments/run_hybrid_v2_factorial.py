"""Matched 2x2 semantic graph x fusion factorial experiment (L4).

Cross original/hybrid graph with V1/V2 fusion; all GNNs propagate raw X.
The learned graph projection is fit on train labels only, checkpointed on val.
Test labels are used only for final accuracy and descriptive graph diagnostics.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.experiment_utils import DATASETS, make_model, match_initial_weights, write_csv, atomic_json
from src.training import train_and_eval
from src.graph_builder import fit_projection, topk_scores, balanced_degrees, edges_from_degrees
from src.metrics import pct, graph_metrics
from src.datasets import load_graph_dataset
from src.utils import build_norm_adj, build_semantic_knn_graph, set_seed

VARIANTS = ("no_sem", "v1_original", "v1_hybrid", "v2_original", "v2_hybrid")



@torch.no_grad()
def predict(model, data, kwargs, test):
    model.eval()
    return model(data.x,**kwargs)[test].argmax(-1)



def aggregate(rows):
    result=[]
    for key in dict.fromkeys((r["dataset"],r["variant"]) for r in rows):
        rs=[r for r in rows if (r["dataset"],r["variant"])==key]
        row=dict(dataset=key[0],variant=key[1],n_splits=len(rs))
        for k in rs[0]:
            if k in ("dataset","variant","split","seed"):
                continue
            x=np.asarray([r[k] for r in rs],float)
            x=x[np.isfinite(x)]
            row[k]=float(x.mean()) if len(x) else float("nan")
            row[k+"_std"]=float(x.std()) if len(x) else float("nan")
        d=np.asarray([r["net_vs_no_sem_pp"] for r in rs])
        row.update(wins_vs_no_sem=int((d>1e-8).sum()),
                   ties_vs_no_sem=int((abs(d)<=1e-8).sum()),
                   losses_vs_no_sem=int((d< -1e-8).sum()))
        result.append(row)
    return result


def save(out,rows):
    write_csv(out/"splits.csv",rows)
    write_csv(out/"summary.csv",aggregate(rows))
    contrasts=[]
    for dataset,split in dict.fromkeys((r["dataset"],r["split"]) for r in rows):
        a={r["variant"]:r["acc_pct"] for r in rows if r["dataset"]==dataset and r["split"]==split}
        if not all(v in a for v in VARIANTS):
            continue
        v1=a["v1_hybrid"]-a["v1_original"]
        v2=a["v2_hybrid"]-a["v2_original"]
        contrasts.append(dict(dataset=dataset,split=split,
            hybrid_gain_v1_pp=v1,hybrid_gain_v2_pp=v2,
            v2_gain_original_pp=a["v2_original"]-a["v1_original"],
            v2_gain_hybrid_pp=a["v2_hybrid"]-a["v1_hybrid"],
            interaction_pp=v2-v1,
            v2_hybrid_vs_base_pp=a["v2_hybrid"]-a["no_sem"]))
    write_csv(out/"contrasts_splits.csv",contrasts)
    summaries=[]
    for dataset in dict.fromkeys(r["dataset"] for r in contrasts):
        rs=[r for r in contrasts if r["dataset"]==dataset]
        row=dict(dataset=dataset,n_splits=len(rs))
        for k in rs[0]:
            if k in ("dataset","split"):continue
            x=np.array([r[k] for r in rs])
            row[k]=float(x.mean())
            row[k+"_std"]=float(x.std())
            row[k+"_wins"]=int((x>1e-8).sum())
        summaries.append(row)
    write_csv(out/"contrasts_summary.csv",summaries)


def run_dataset(name,args,device,out,rows):
    root=out/"completed"/name
    root.mkdir(parents=True,exist_ok=True)
    paths=[root/f"split_{i:02d}.json" for i in range(args.num_splits)]
    if all(p.exists() for p in paths):
        for p in paths:
            rows.extend(json.loads(p.read_text()))
        print(f"{name}: all splits already complete",flush=True)
        return
    data,classes,tr,va,te=load_graph_dataset(name,data_dir=args.data_dir,
        num_splits=max(10,args.num_splits),cstag_dir=str(Path(args.data_dir)/"tag_cstag"))
    data.x=torch.load(Path(args.emb_dir)/f"{DATASETS[name]}_qwen3_0.6b_task.pt",
                      map_location="cpu",weights_only=False)
    if data.x.ndim!=2 or data.x.size(0)!=data.num_nodes or data.y.ndim!=1:
        raise ValueError("invalid feature/label shapes")
    if min(m.size(1) for m in (tr,va,te))<args.num_splits:
        raise ValueError("insufficient masks")
    data=data.to(device)
    y=data.y
    tr,va,te=[m.to(device).bool() for m in (tr,va,te)]
    n=data.num_nodes
    k=min(args.knn_k,n-1)
    if k<1:
        raise ValueError("graph needs at least two nodes")
    # Reuse repository's exact original graph recipe.
    with torch.no_grad():
        start=time.perf_counter()
        original,_=build_semantic_knn_graph(data.x,k=k,min_sim=args.min_sim,
            keep_ratio=args.keep_ratio,chunk_size=args.chunk_size)
        budget=int(original.size(1))
        ao=build_norm_adj(data.edge_index,n)
        original_adj=build_norm_adj(original,n)
        orig_row,orig_col=data.edge_index
        keep=orig_row!=orig_col
        orig_keys=torch.unique(orig_row[keep]*n+orig_col[keep])
        text_scores,text_ids=topk_scores(data.x,None,k,0.,args.chunk_size)
        deg=balanced_degrees(text_scores,budget)
        if device.type=="cuda":torch.cuda.synchronize(device)
        shared_sec=time.perf_counter()-start
    del text_scores,text_ids
    print(f"{name}: N={n}, semantic budget={budget}, fixed shared preprocessing={shared_sec:.2f}s",flush=True)
    for split,path in enumerate(paths):
        if path.exists():
            rows.extend(json.loads(path.read_text()))
            continue
        masks=[m[:,split] & (y>=0) for m in (tr,va,te)]
        train,val,test=masks
        if not all(bool(m.any()) for m in masks) or any(bool((masks[i]&masks[j]).any()) for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError("invalid masks")
        seed=args.seed+split
        # Construct learned graphs independently per split; no test labels.
        if device.type=="cuda":torch.cuda.synchronize(device)
        t=time.perf_counter()
        z,proj_acc,proj_epoch=fit_projection(data.x,y,train,val,classes,args,seed)
        if device.type=="cuda":torch.cuda.synchronize(device)
        proj_sec=time.perf_counter()-t
        learned={}
        build_times={}
        for variant,mix in (("hybrid",args.hybrid_mix),):
            t=time.perf_counter()
            _,ids=topk_scores(data.x,z,k,mix,args.chunk_size)
            e=edges_from_degrees(ids,deg)
            adj=build_norm_adj(e,n)
            if device.type=="cuda":torch.cuda.synchronize(device)
            build_times[variant]=time.perf_counter()-t
            learned[variant]=(e,adj)
            del ids
        del z
        graphs={"original":(original,original_adj),**learned}
        for v,(e,adj) in graphs.items():
            if e.size(1)!=budget:
                raise RuntimeError(f"{v}: edge budget mismatch")
        set_seed(seed)
        ref=make_model("full",data.x.size(1),classes,args)
        initial={k:v.detach().clone() for k,v in ref.state_dict().items()}
        rng=torch.get_rng_state()
        cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else None
        del ref
        sr=[]
        for variant in VARIANTS:
            kind="no_sem" if variant=="no_sem" else ("v2_node" if variant.startswith("v2_") else "full")
            graph_name=variant.split("_",1)[1] if variant!="no_sem" else None
            model=make_model(kind,data.x.size(1),classes,args)
            match_initial_weights(model,initial,kind,args.hidden_dim)
            model=model.to(device)
            torch.set_rng_state(rng)
            if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
            kwargs=dict(adj_orig=ao,adj_sem=None if variant=="no_sem" else graphs[graph_name][1])
            if device.type=="cuda":torch.cuda.synchronize(device)
            t=time.perf_counter()
            train_and_eval(model,data,kwargs,*masks,epochs=args.epochs,lr=args.lr,
                show_epoch_pbar=not args.no_pbar,pbar_desc=f"{name} {split+1} {variant}")
            pred=predict(model,data,kwargs,test)
            if device.type=="cuda":torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-t
            c=pred==y[test]
            if variant=="no_sem":
                base=c.clone()
                hard=test.clone()
                hard[test]=~base
                easy=test.clone()
                easy[test]=base
            rescue=~base&c
            damage=base&~c
            empty=torch.empty((2,0),dtype=torch.long,device=device)
            gm=graph_metrics(empty if variant=="no_sem" else graphs[graph_name][0],
                             orig_keys,y,test,hard,easy)
            row=dict(dataset=name,split=split,seed=seed,variant=variant,n_test=int(test.sum()),
                n_hard=int(hard.sum()),acc_pct=pct(c),base_acc_pct=pct(base),
                net_vs_no_sem_pp=pct(rescue)-pct(damage),
                rescue_pp=pct(rescue),damage_pp=pct(damage),
                rescue_rate_pct=pct(c[~base]),damage_rate_pct=pct((~c)[base]),
                params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                train_sec=elapsed,shared_graph_preprocess_sec=shared_sec,
                projection_val_acc_pct=100*proj_acc if graph_name in learned else float("nan"),
                projection_best_epoch=proj_epoch if graph_name in learned else float("nan"),
                projection_sec=proj_sec if graph_name in learned else 0.,
                extra_graph_build_sec=build_times.get(graph_name,0.),**gm)
            sr.append(row)
            print(f"{name} split={split+1} {variant}: {row['acc_pct']:.3f}% net={row['net_vs_no_sem_pp']:+.3f} pp hard_h={row['hard_node_homophily_pct']:.2f}% coverage={row['hard_coverage_pct']:.2f}%",flush=True)
            del model,pred,kwargs
        old=next(r for r in sr if r["variant"]=="v1_original")
        for r in sr:
            r["net_vs_original_pp"]=r["acc_pct"]-old["acc_pct"]
            r["hard_h_gain_vs_original_pp"]=r["hard_node_homophily_pct"]-old["hard_node_homophily_pct"]
        atomic_json(path,sr)
        rows.extend(sr)
        save(out,rows)
        del learned,graphs,initial
    del data,ao,original_adj
    if device.type=="cuda":torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets",nargs="+",choices=list(DATASETS),default=["Roman-Empire","Amazon-Ratings","Children"])
    p.add_argument("--num_splits",type=int,default=3)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--projection_epochs",type=int,default=100)
    p.add_argument("--projection_dim",type=int,default=128)
    p.add_argument("--hidden_dim",type=int,default=128)
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--knn_k",type=int,default=10)
    p.add_argument("--min_sim",type=float,default=.75)
    p.add_argument("--keep_ratio",type=float,default=.5)
    p.add_argument("--hybrid_mix",type=float,default=.5)
    p.add_argument("--gate_bias",type=float,default=-3.)
    p.add_argument("--chunk_size",type=int,default=2048)
    p.add_argument("--data_dir",default="data")
    p.add_argument("--emb_dir",default="data/embeddings")
    p.add_argument("--device",default="cuda")
    p.add_argument("--out_dir",default="logs/hybrid_v2_factorial")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--no_pbar",action="store_true")
    args=p.parse_args()
    if min(args.num_splits,args.epochs,args.projection_epochs,args.projection_dim,args.hidden_dim,args.knn_k,args.chunk_size)<1:
        p.error("positive sizes required")
    if not 0<args.keep_ratio<=1 or not -1<=args.min_sim<=1 or not 0<args.hybrid_mix<1:
        p.error("invalid graph settings")
    if len(set(args.datasets))!=len(args.datasets):
        p.error("duplicate datasets")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    cp=out/"config.json"
    cfg={k:v for k,v in vars(args).items() if k not in ("resume","no_pbar")}
    cfg.update(version=1,num_layers=4,dropout=.5,weight_decay=5e-4,
        graph_budget="exact original directed non-self edge count; hybrid balanced row degrees",
        experiment="2x2 fusion by graph construction plus no_sem",
        projection="train-only CE, validation checkpoint, raw X propagation",
        hybrid="fixed weighted sum of text and projected cosine")
    if cp.exists():
        if not args.resume or json.loads(cp.read_text())!=cfg:
            p.error("existing output: use --resume with identical settings or new directory")
    else:
        if any(out.iterdir()):p.error("nonempty output without config")
        atomic_json(cp,cfg)
    rows=[]
    for name in args.datasets:
        run_dataset(name,args,device,out,rows)
        save(out,rows)
    print(f"Saved: {out}/summary.csv",flush=True)
    for r in aggregate(rows):
        print(f"{r['dataset']:15s} {r['variant']:10s} {r['acc_pct']:.3f} +/- {r['acc_pct_std']:.3f} | net {r['net_vs_no_sem_pp']:+.3f} pp")


if __name__=="__main__":
    main()
