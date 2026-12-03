"""Offline reliability diagnosis on strong-complementarity test predictions.

No training, no fitted thresholds, no CUDA. AUROC is directional: larger
scores are hypothesized to favor semantic replacement (or V2 rescue).
Labels and label-filtered neighbor statistics are post-hoc diagnostics only.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

DATASETS = ("Roman-Empire", "Amazon-Ratings", "History", "Children")
SEMANTIC = ("semantic_linear", "semantic_mlp", "semantic_gnn")


def auc(y, score):
    """Mann-Whitney AUROC with average ranks for ties; drop nonfinite scores."""
    valid = np.isfinite(score)
    y, score = np.asarray(y, bool)[valid], np.asarray(score, float)[valid]
    pos, neg = int(y.sum()), int((~y).sum())
    if not pos or not neg:
        return float("nan"), pos, neg
    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0)+1, len(score)]
    ranks = np.repeat((cuts[:-1]+1+cuts[1:])/2., np.diff(cuts))
    rank_sum = ranks[y[order]].sum()
    return float((rank_sum-pos*(pos+1)/2)/(pos*neg)), pos, neg


def entropy(p):
    return -(p*np.log(np.clip(p, 1e-12, 1))).sum(axis=1)


def signals(a, other):
    p = np.asarray(a["no_sem_prob"], dtype=np.float64)
    q = np.asarray(a[other+"_prob"], dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("incompatible probability shapes")
    for name, x in (("structural", p), (other, q)):
        if not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x.sum(1), 1, atol=1e-4):
            raise ValueError(f"invalid {name} probabilities")
    cp, cq = p.max(1), q.max(1)
    mp, mq = np.diff(np.sort(p, axis=1)[:, -2:], axis=1)[:, 0], np.diff(np.sort(q, axis=1)[:, -2:], axis=1)[:, 0]
    ep, eq = entropy(p), entropy(q)
    js = entropy((p+q)/2)-(ep+eq)/2
    degree = np.asarray(a["degree_sem"], float)
    result = {
        "struct_low_conf": (-cp, "prediction"),
        "sem_high_conf": (cq, "prediction"),
        "relative_conf": (cq-cp, "prediction"),
        "struct_low_margin": (-mp, "prediction"),
        "sem_high_margin": (mq, "prediction"),
        "relative_margin": (mq-mp, "prediction"),
        "struct_entropy": (ep, "prediction"),
        "sem_low_entropy": (-eq, "prediction"),
        "entropy_difference": (ep-eq, "prediction"),
        "js_divergence": (js, "prediction"),
        "prediction_disagreement": ((p.argmax(1)!=q.argmax(1)).astype(float), "prediction"),
        "v2_gate": (a["v2_node_gate"], "v2_model"),
        # These saved degrees exclude unlabeled endpoints. Do not use them
        # as deployable features without recomputing purely from graph edges.
        "sem_labeled_degree": (degree, "posthoc_graph"),
        "sem_has_labeled_neighbor": ((degree>0).astype(float), "posthoc_graph"),
        "h_sem": (a["h_sem"], "label_oracle"),
        "delta_h": (a["delta_h"], "label_oracle"),
        "orig_low_h": (-a["h_orig"], "label_oracle"),
    }
    if "v2_node_gate_layers" in a:
        g = a["v2_node_gate_layers"]
        for l in range(g.shape[1]):
            result[f"v2_gate_layer_{l+1}"] = (g[:,l,3], "v2_model")
    return result


def mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def diagnose(dataset, split, a):
    y = a["y"]
    if y.ndim != 1 or not len(y) or len(np.unique(a["node_id"])) != len(y):
        raise ValueError("invalid node ids or labels")
    s = a["no_sem_pred"] == y
    v = a["v2_node_pred"] == y
    rows, counts, bins = [], [], []
    for model in SEMANTIC + ("v2_node",):
        c = a[model+"_pred"] == y
        rescue, damage = ~s & c, s & ~c
        disagree = a["no_sem_pred"] != a[model+"_pred"]
        # Three distinct questions: choose on one-correct disagreements;
        # identify rescue among all wrong structural predictions; and predict
        # safe replacement among all disagreements, including both wrong.
        tasks = {
            "rescue_vs_damage": (rescue | damage, rescue),
            "rescue_among_struct_errors": (~s, rescue),
            "damage_among_struct_correct": (s, damage),
            "rescue_among_disagreements": (disagree, rescue),
        }
        counts.append(dict(dataset=dataset, split=split, model=model, n_test=len(y),
            struct_acc_pct=100*s.mean(), other_acc_pct=100*c.mean(),
            disagreement_pct=100*disagree.mean(),
            rescue_count=int(rescue.sum()), damage_count=int(damage.sum()),
            both_wrong_disagree_count=int((disagree & ~s & ~c).sum()),
            rescue_pp=100*rescue.mean(), damage_pp=100*damage.mean(),
            net_pp=100*(rescue.mean()-damage.mean())))
        sig = signals(a, model)
        for task, (mask, target) in tasks.items():
            for name, (score, kind) in sig.items():
                score = np.asarray(score, float)
                if score.shape != y.shape:
                    raise ValueError(f"invalid score shape: {name}")
                # Larger scores always favor semantic use; for damage task
                # reverse the sign to score risk of harm, not benefit.
                direction = -1 if task == "damage_among_struct_correct" else 1
                raw = score[mask]*direction
                yy = target[mask]
                val, pos, neg = auc(yy, raw)
                rows.append(dict(dataset=dataset, split=split, model=model, task=task,
                    signal=name, signal_type=kind, direction=direction, auc=val,
                    n_pos=pos, n_neg=neg, n_missing=int((~np.isfinite(raw)).sum()),
                    positive_mean=mean(raw[yy]), negative_mean=mean(raw[~yy])))
        # Fixed confidence bins, not fitted to test outcomes. Report count and
        # contribution to net accuracy if every node in a bin were switched.
        conf = a["no_sem_confidence"]
        for j in range(5):
            mask = (conf >= j/5) & ((conf < (j+1)/5) if j<4 else (conf<=1))
            n = int(mask.sum())
            r, d = int((mask&rescue).sum()), int((mask&damage).sum())
            bins.append(dict(dataset=dataset,split=split,model=model,bin=f"{j/5:.1f}-{(j+1)/5:.1f}",
                n=n,share_pct=100*n/len(y),rescue_count=r,damage_count=d,
                rescue_pct_in_bin=100*r/n if n else float("nan"),
                damage_pct_in_bin=100*d/n if n else float("nan"),
                net_pp_all_test=100*(r-d)/len(y)))
    return rows, counts, bins


def aggregate(rows, keys, numeric):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    result=[]
    for key, rs in groups.items():
        row=dict(zip(keys,key), n_splits=len(rs))
        for k in numeric:
            x=np.asarray([r[k] for r in rs],float)
            x=x[np.isfinite(x)]
            row[k]=mean(x)
            row[k+"_std"]=float(x.std()) if len(x) else float("nan")
            row[k+"_valid_splits"]=len(x)
        result.append(row)
    return result


def write(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS[:2])+["Children"])
    p.add_argument("--num_splits",type=int,default=3)
    p.add_argument("--logs_dir",default="logs")
    p.add_argument("--input_dir",help="Override input directory for a single dataset; must contain nodes/<dataset>/")
    p.add_argument("--out_dir",default="logs/reliability_diagnosis")
    p.add_argument("--overwrite",action="store_true",help="Replace diagnosis outputs, not source NPZ files")
    args=p.parse_args()
    if args.num_splits<1 or len(set(args.datasets))!=len(args.datasets):
        p.error("positive split count and unique datasets required")
    if args.input_dir and len(args.datasets)!=1:
        p.error("--input_dir requires one dataset")
    out=Path(args.out_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        p.error("output exists; use --overwrite or a new --out_dir")
    paths=[]
    for d in args.datasets:
        root=Path(args.input_dir) if args.input_dir else Path(args.logs_dir)/f"strong_comp_{d}"
        for split in range(args.num_splits):
            path=root/"nodes"/d/f"split_{split:02d}.npz"
            if not path.is_file():
                p.error(f"missing prediction file: {path}")
            paths.append((d,split,path))
    # Unit sanity checks for perfect, inverted and tied ranking.
    assert auc(np.array([0,1]),np.array([0.,1.]))[0]==1.
    assert auc(np.array([0,1]),np.array([1.,0.]))[0]==0.
    assert auc(np.array([0,1]),np.array([1.,1.]))[0]==.5
    out.mkdir(parents=True,exist_ok=True)
    rows, counts, bins=[],[],[]
    for d,split,path in paths:
        with np.load(path,allow_pickle=False) as a:
            r,c,b=diagnose(d,split,a)
        rows.extend(r); counts.extend(c); bins.extend(b)
        print(f"{d} split={split+1}: analyzed {len(r)} AUROC rows",flush=True)
    summary=aggregate(rows,["dataset","model","task","signal","signal_type","direction"],
                      ["auc","n_pos","n_neg","n_missing","positive_mean","negative_mean"])
    # Preserve prespecified direction, never flip AUROC to maximize test score.
    write(out/"auc_splits.csv",rows)
    write(out/"auc_summary.csv",summary)
    write(out/"counts_splits.csv",counts)
    write(out/"counts_summary.csv",aggregate(counts,["dataset","model"],
          [k for k in counts[0] if k not in ("dataset","model","split")]))
    write(out/"confidence_bins_splits.csv",bins)
    write(out/"confidence_bins_summary.csv",aggregate(bins,["dataset","model","bin"],
          [k for k in bins[0] if k not in ("dataset","model","split","bin")]))
    (out/"config.json").write_text(json.dumps({**vars(args),"sources":[str(x[2]) for x in paths],
         "note":"Test-only descriptive diagnosis; do not select deployment thresholds on these results."},indent=2))
    fixed=("relative_conf","relative_margin","entropy_difference","js_divergence","v2_gate")
    for d in args.datasets:
        print("\n"+d+" | semantic_gnn | rescue_vs_damage")
        for r in summary:
            if r["dataset"]==d and r["model"]=="semantic_gnn" and r["task"]=="rescue_vs_damage" and r["signal"] in fixed:
                print(f"  {r['signal']:22s} {r['auc']:.4f} +/- {r['auc_std']:.4f}")
    print(f"Saved: {out}/auc_summary.csv and confidence_bins_summary.csv",flush=True)


if __name__=="__main__":
    main()
