"""Refit only each selected IMDB attention configuration and lock proxy policies on validation."""
import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from g05_screen import load_graph, train, write_csv
from run_relation_audit import TypedAttention, utilities


def proxy_scores(logits, attention):
    probability = expit(logits.astype(float))
    entropy = np.logaddexp(0, logits) - probability * logits
    probabilities = {
        "confidence": np.maximum(probability, 1 - probability).mean(-1),
        "negative_entropy": -entropy.mean(-1),
        "margin": np.abs(logits).mean(-1),
    }
    scores = {name: value[1:] - value[0] for name, value in probabilities.items()}
    scores["low_attention_mass"] = -attention[..., 0].mean(axis=(0, 3))
    scores["high_attention_entropy"] = attention[..., 1].mean(axis=(0, 3))
    return scores


def choice_and_score(scores, coverage):
    eligible = np.where(coverage & np.isfinite(scores), scores, -np.inf)
    return eligible.argmax(0) + 1, eligible.max(0)


def locked_policies(val_logits, val_labels, val_att, val_cov, test_logits, test_labels, test_att, test_cov):
    val_scores = proxy_scores(val_logits, val_att)
    test_scores = proxy_scores(test_logits, test_att)
    val_utility, test_utility = utilities(val_logits, val_labels), utilities(test_logits, test_labels)
    val_idx, test_idx = np.arange(len(val_labels)), np.arange(len(test_labels))
    for target in ("sample_f1", "hamming_accuracy"):
        for name in val_scores:
            picks, strongest = choice_and_score(val_scores[name], val_cov)
            values = strongest[np.isfinite(strongest)]
            # Include all attainable cutoffs. Put no switches first and prefer
            # fewer switches if two thresholds have equal validation utility.
            thresholds = [np.inf, *sorted(set(values), reverse=True), -np.inf]
            def select(p, s, threshold):
                return np.where(s > threshold, p, 0)
            threshold = max(thresholds, key=lambda tau: val_utility[target][select(picks, strongest, tau), val_idx].mean())
            val_choice = select(picks, strongest, threshold)
            test_choice = select(*choice_and_score(test_scores[name], test_cov), threshold)
            gain = test_utility[target][test_choice, test_idx].astype(float) - test_utility[target][0]
            row = dict(objective=target, proxy=name, threshold=threshold,
                       val_switches=int(np.count_nonzero(val_choice)),
                       test_switches=int(np.count_nonzero(test_choice)),
                       val_gain=float((val_utility[target][val_choice, val_idx]-val_utility[target][0]).mean()),
                       test_positive=int((gain>0).sum()), test_negative=int((gain<0).sum()))
            for metric, score in test_utility.items():
                row[metric+"_gain"] = float(score[test_choice, test_idx].mean()-score[0].mean())
            yield row


def q5(logits, labels, attention, coverage):
    loss = (np.logaddexp(0, logits.astype(float)) - logits * labels).mean(-1)
    delta = loss[0] - loss[1:]
    scores = proxy_scores(logits, attention)
    for proxy in ("low_attention_mass", "high_attention_entropy"):
        for r in range(len(coverage)):
            score = scores[proxy][r]
            eligible = coverage[r] & np.isfinite(score)
            d, x = delta[r, eligible], score[eligible]
            harmful, helpful = d > .05, d < -.05
            for_mask = harmful | helpful
            sign_label = harmful[for_mask]
            rankable = sign_label.any() and (~sign_label).any()
            positive = int(harmful.sum())
            # A sign inversion requires a neutral threshold. Center each
            # relation's mass at the node's mean mass across present groups;
            # entropy is centered at 0.5 on its normalized scale.
            if proxy == "low_attention_mass":
                mass = attention[...,0].mean(axis=(0,3))
                present = (attention[...,2] > 0).any(axis=(0,3)).sum(0)
                reference = np.divide(mass.sum(0), present, out=np.zeros_like(mass[0]), where=present>0)
                signed = (reference - mass[r])[eligible]
            else:
                signed = x - .5
            yield dict(proxy=proxy, relation=r, eligible=len(d), harmful=positive, helpful=int(helpful.sum()),
                       spearman=float(spearmanr(x,d).statistic) if len(d)>1 and np.ptp(x)>0 and np.ptp(d)>0 else None,
                       harm_vs_help_auroc=roc_auc_score(sign_label,x[for_mask]) if rankable else None,
                       harm_auprc=average_precision_score(harmful,x) if positive else None,
                       harm_inversion=float((signed[harmful]<0).mean()) if positive else None,
                       helpful_inversion=float((signed[helpful]>0).mean()) if helpful.any() else None)


def replay(graph, original, out, masked, seed, epochs, patience, atol, rtol):
    with (original / "trials.csv").open(newline="") as handle:
        best = max(csv.DictReader(handle), key=lambda x: float(x["val_macro"]))
    chosen = (int(best["hidden"]), float(best["lr"]), float(best["dropout"]))
    model, val_best, best_epoch = train(graph, "typed_attention", masked, seed, *chosen,
                                       epochs, patience, model_factory=TypedAttention)
    xs, _, _, groups, idx, y, (_, val, test), _, cov, _ = graph
    full = tuple(range(len(groups)))
    masks = [full] + [tuple(i for i in full if i != r) for r in full]
    with torch.inference_mode():
        full_logits, attention = model(xs, idx, full, attention=True)
        all_logits = torch.stack([full_logits] + [model(xs, idx, mask) for mask in masks[1:]])
        v, t = [torch.as_tensor(i, device=y.device) for i in (val, test)]
        val_logits, test_logits = all_logits[:, v].cpu().numpy(), all_logits[:, t].cpu().numpy()
        val_att, test_att = attention[:, :, v].cpu().numpy(), attention[:, :, t].cpu().numpy()
        val_y, test_y = y[v].cpu().numpy(), y[t].cpu().numpy()
    with np.load(original / "predictions.npz", allow_pickle=False) as previous:
        for key, expected in (("val_ids",val),("test_ids",test),("y",test_y),
                              ("coverage",cov[:,test]),("masks",[str(m) for m in masks])):
            if not np.array_equal(previous[key], expected):
                raise ValueError(f"{original}: {key} differs")
        old = previous["logits"]
        report = dict(logits_allclose=bool(np.allclose(test_logits, old, atol=atol, rtol=rtol)),
                      max_absolute_logit_error=float(np.abs(test_logits-old).max()),
                      mean_absolute_logit_error=float(np.abs(test_logits-old).mean()),
                      changed_binary_predictions=int(((test_logits>=0)!=(old>=0)).sum()),
                      original_best_epoch=int(best["epoch"]), replay_best_epoch=best_epoch,
                      original_val_macro=float(best["val_macro"]), replay_val_macro=val_best,
                      atol=atol,rtol=rtol)
    policies = list(locked_policies(val_logits,val_y,val_att,cov[:,val],
                                   test_logits,test_y,test_att,cov[:,test]))
    for objective in ("sample_f1", "hamming_accuracy"):
        best_policy = max(
            (row for row in policies if row["objective"] == objective and row["proxy"] != "validation_selected"),
            key=lambda row: (row["val_gain"], -row["val_switches"]),
        )
        policies.append(dict(best_policy, selected_proxy=best_policy["proxy"], proxy="validation_selected"))
    with tempfile.TemporaryDirectory(prefix=".replay-",dir=out.parent) as temp:
        destination=Path(temp)/"out"
        destination.mkdir()
        np.savez_compressed(destination/"replay.npz", val_ids=val, test_ids=test,
                            val_labels=val_y, test_labels=test_y, val_logits=val_logits,
                            test_logits=test_logits, val_attention=val_att, test_attention=test_att,
                            val_coverage=cov[:,val],test_coverage=cov[:,test],
                            masks=np.array([str(m) for m in masks]))
        (destination/"reproducibility.json").write_text(json.dumps(report,indent=2)+"\n")
        write_csv(destination/"q5.csv",list(q5(test_logits,test_y,test_att,cov[:,test])))
        write_csv(destination/"locked_policies.csv",policies)
        destination.rename(out)
    print(out,report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",default="results/relation_audit_confirm/IMDB")
    parser.add_argument("--out",default="results/imdb_attention_replay")
    parser.add_argument("--root",default="data/hgb")
    parser.add_argument("--split-seeds",type=int,nargs="+",default=[2027,2028,2029])
    parser.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    parser.add_argument("--masked",type=int,choices=[0,1],nargs="+",default=[0,1])
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--atol",type=float,default=1e-5)
    parser.add_argument("--rtol",type=float,default=1e-4)
    args=parser.parse_args()
    torch.set_num_threads(min(8,torch.get_num_threads()))
    for split in args.split_seeds:
        source=Path(args.source)/f"split_{split}"
        protocol=json.loads((source/"protocol.json").read_text())
        if protocol["smoke"]:
            raise ValueError("Expected a formal source run")
        graph=load_graph("IMDB",Path(args.root),torch.device(args.device),split_seed=split)
        with np.load(source/"split.npz", allow_pickle=False) as reference:
            if any(not np.array_equal(ids, reference[key]) for key,ids in zip(("train","val","test"),graph[6])):
                raise ValueError(f"Split {split} differs from the source predictions")
        parent=Path(args.out)/f"split_{split}"
        parent.mkdir(parents=True,exist_ok=True)
        for masked,seed in itertools.product(args.masked,args.seeds):
            name=f"typed_attention_{masked}_{seed}"
            out=parent/name
            if not out.exists():
                replay(graph,source/name,out,bool(masked),seed,protocol["epochs"],protocol["patience"],args.atol,args.rtol)


if __name__=="__main__":
    main()
