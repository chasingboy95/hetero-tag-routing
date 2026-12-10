"""Formal multi-graph-seed positive-control audit on degree-matched HeteroSBM-2R."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from scipy.special import softmax

from g05_screen import split_labels, train, write_csv
from pilot_heterosbm_2r import CONDITIONS, IN_DEGREE, N_CLASSES, generate, make_graph
from run_relation_audit import TypedAttention

DEFAULT_GRAPH_SEEDS = (42001, 42002, 42003, 42004, 42005)
DEFAULT_TRAIN_SEEDS = (42, 43, 44)
GLOBAL_CANDIDATES = {"Full": 0, "R1_only": 2, "R2_only": 1}  # candidate index in [Full, del R1, del R2]
DRAWS = 20_000
BINS = 4
BATCH_SIZE = 128


def margin_matched_audit(full, omitted, labels, rng, draws=DRAWS):
    """Four-layer oracle audit with class-centered norm-preserving controls."""
    base_acc = (full.argmax(-1) == labels).astype(float)
    cand_acc = (omitted.argmax(-1) == labels[None, :]).astype(float)
    observed_oracle = (np.maximum(base_acc, cand_acc.max(0)) - base_acc).mean()

    offset = omitted.astype(float) - full[None, :, :]
    offset -= offset.mean(-1, keepdims=True)
    radius = np.linalg.norm(offset, axis=-1, keepdims=True)
    unit = np.divide(offset, radius, out=np.zeros_like(offset), where=radius > 0)

    top2 = np.partition(full, -2, axis=-1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]

    rel_groups = []
    strat_groups = []
    for r in range(omitted.shape[0]):
        ids = np.flatnonzero(radius[r, :, 0] > 0)
        rel_groups.append((r, ids))
        ordered = ids[np.argsort(margin[ids], kind="stable")]
        strat_groups.extend((r, ix) for ix in np.array_split(ordered, BINS) if len(ix))

    def gain_of(pred_logits):
        c_acc = (pred_logits.argmax(-1) == labels[None, ...]).astype(float)
        return (np.maximum(base_acc[None, :], c_acc.max(1)) - base_acc[None, :]).mean(-1)

    iso_list, rel_list, match_list = [], [], []
    for start in range(0, draws, BATCH_SIZE):
        batch = min(BATCH_SIZE, draws - start)
        # 1. Isotropic in centered hyperplane
        iso_dir = rng.normal(size=(batch, *offset.shape))
        iso_dir -= iso_dir.mean(-1, keepdims=True)
        iso_dir /= np.linalg.norm(iso_dir, axis=-1, keepdims=True)
        iso_list.append(gain_of(full[None, None, :, :] + radius[None, ...] * iso_dir))

        # 2. Relation-only shuffle
        rel_dir = np.broadcast_to(unit, (batch, *unit.shape)).copy()
        for r, ids in rel_groups:
            perm = rng.random((batch, len(ids))).argsort(axis=-1)
            rel_dir[:, r, ids] = unit[r, ids[perm]]
        rel_list.append(gain_of(full[None, None, :, :] + radius[None, ...] * rel_dir))

        # 3. Margin-matched shuffle
        match_dir = np.broadcast_to(unit, (batch, *unit.shape)).copy()
        for r, ids in strat_groups:
            perm = rng.random((batch, len(ids))).argsort(axis=-1)
            match_dir[:, r, ids] = unit[r, ids[perm]]
        match_list.append(gain_of(full[None, None, :, :] + radius[None, ...] * match_dir))

    iso_mean = float(np.concatenate(iso_list).mean())
    rel_mean = float(np.concatenate(rel_list).mean())
    match_mean = float(np.concatenate(match_list).mean())
    return dict(
        full_acc=float(base_acc.mean()),
        oracle_gain_pp=100.0 * float(observed_oracle),
        iso_gain_pp=100.0 * iso_mean,
        rel_shuffle_gain_pp=100.0 * rel_mean,
        margin_shuffle_gain_pp=100.0 * match_mean,
        excess_over_margin_pp=100.0 * (float(observed_oracle) - match_mean),
    )


def proxy_scores_multiclass(logits, attention):
    """Five harm-oriented proxy scores for 4-class single-label predictions."""
    probs = softmax(logits.astype(float), axis=-1)
    safe_p = np.clip(probs, 1e-12, 1.0)
    neg_entropy = (probs * np.log(safe_p)).sum(-1)
    confidence = probs.max(-1)
    top2 = np.partition(logits.astype(float), -2, axis=-1)[..., -2:]
    margin = top2[..., 1] - top2[..., 0]
    scores = {
        "confidence": confidence[1:] - confidence[0],
        "negative_entropy": neg_entropy[1:] - neg_entropy[0],
        "margin": margin[1:] - margin[0],
        "low_attention_mass": -attention[..., 0].mean(axis=(0, 3)),
        "high_attention_entropy": attention[..., 1].mean(axis=(0, 3)),
    }
    return scores


def fit_and_eval_policies(val_logits, val_att, val_y, test_logits, test_att, test_y, test_groups):
    """Lock both Global and Node-Conditional policies on validation, evaluate on test."""
    val_all = np.concatenate([val_logits[:1], val_logits[1:]], axis=0)  # [3, N_val, C]
    test_all = np.concatenate([test_logits[:1], test_logits[1:]], axis=0)  # [3, N_test, C]
    val_u = (val_all.argmax(-1) == val_y[None, :]).astype(float)
    test_u = (test_all.argmax(-1) == test_y[None, :]).astype(float)

    # Global policy among {Full=0, R1_only(del R2)=2, R2_only(del R1)=1}
    best_global_name = max(
        ("Full", "R1_only", "R2_only"),
        key=lambda k: (float(val_u[GLOBAL_CANDIDATES[k]].mean()), 1 if k == "Full" else 0),
    )
    g_idx = GLOBAL_CANDIDATES[best_global_name]
    global_val_gain_pp = 100.0 * float((val_u[g_idx] - val_u[0]).mean())
    global_test_gain_pp = 100.0 * float((test_u[g_idx] - test_u[0]).mean())

    # Node-conditional policy across 5 proxy families
    val_scores = proxy_scores_multiclass(val_logits, val_att)
    test_scores = proxy_scores_multiclass(test_logits, test_att)

    def top_candidate(sc):
        return sc.argmax(0) + 1, sc.max(0)

    fitted = []
    for pname, v_sc in val_scores.items():
        v_pick, v_max = top_candidate(v_sc)
        vals = v_max[np.isfinite(v_max)]
        thresholds = [np.inf, *sorted(set(vals), reverse=True), -np.inf]
        best_tau = max(
            thresholds,
            key=lambda tau: float(val_u[np.where(v_max > tau, v_pick, 0), np.arange(len(val_y))].mean()),
        )
        v_choice = np.where(v_max > best_tau, v_pick, 0)
        v_gain = float((val_u[v_choice, np.arange(len(val_y))] - val_u[0]).mean())
        fitted.append((pname, best_tau, v_choice, v_gain))

    best_pname, best_tau, val_choice, val_gain = max(
        fitted, key=lambda row: (row[3], -np.count_nonzero(row[2]))
    )
    t_pick, t_max = top_candidate(test_scores[best_pname])
    test_choice = np.where(t_max > best_tau, t_pick, 0)
    switched = test_choice > 0
    idx = np.arange(len(test_y))
    actual = test_u[test_choice, idx] - test_u[0]
    oracle = np.maximum(test_u[0], test_u[1:].max(0)) - test_u[0]

    # Planted noise identification (in planted_conflict: Group A(0)->del R2(choice=2), Group B(1)->del R1(choice=1))
    planted_target = np.where(test_groups == 0, 2, 1)  # 1=del R1, 2=del R2
    switched_correct_target = int((switched & (test_choice == planted_target)).sum())
    switched_wrong_target = int((switched & (test_choice != planted_target)).sum())

    # Also compute AUROC/precision of best_pname score on planted noise relation vs clean relation
    # For each node, score_diff = score(planted_noise_rel) - score(clean_rel)
    sc_mat = test_scores[best_pname]  # [2, N_test]
    planted_sc = np.where(test_groups == 0, sc_mat[1], sc_mat[0])
    clean_sc = np.where(test_groups == 0, sc_mat[0], sc_mat[1])
    planted_pairwise_acc = float((planted_sc > clean_sc).mean())

    pos = float(np.maximum(actual, 0).mean())
    neg = float(np.minimum(actual, 0).mean())
    missed = float(np.where(~switched, oracle, 0).mean())
    switched_gap = float(np.where(switched, oracle - actual, 0).mean())

    return dict(
        global_choice=best_global_name,
        global_val_gain_pp=global_val_gain_pp,
        global_test_gain_pp=global_test_gain_pp,
        selected_proxy=best_pname,
        threshold=float(best_tau),
        val_switches=int(np.count_nonzero(val_choice)),
        test_switches=int(switched.sum()),
        val_gain_pp=100.0 * val_gain,
        test_net_gain_pp=100.0 * float(actual.mean()),
        test_gain_over_global_pp=100.0 * float(actual.mean()) - global_test_gain_pp,
        positive_contribution_pp=100.0 * pos,
        negative_contribution_pp=100.0 * neg,
        missed_gap_pp=100.0 * missed,
        switched_gap_pp=100.0 * switched_gap,
        improved_switches=int((actual > 0).sum()),
        worsened_switches=int((actual < 0).sum()),
        neutral_switches=int((switched & (actual == 0)).sum()),
        planted_target_switches=switched_correct_target,
        non_planted_switches=switched_wrong_target,
        planted_switch_precision=(switched_correct_target / int(switched.sum())) if switched.any() else None,
        planted_pairwise_rank_acc=planted_pairwise_acc,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph-seeds", type=int, nargs="+", default=list(DEFAULT_GRAPH_SEEDS))
    p.add_argument("--train-seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    p.add_argument("--mu", type=float, default=1.15)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/heterosbm_2r_audit"))
    args = p.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(args.device)
    rows = []

    for g_idx, graph_seed in enumerate(args.graph_seeds):
        split_seed = 2027 + g_idx
        x, y, groups, inputs, _ = generate(graph_seed, args.mu, conflict="uniform")
        split = split_labels(y * 2 + groups, np.ones(len(y), dtype=bool), split_seed)
        _, val_idx, test_idx = split
        val_groups, test_groups = groups[val_idx], groups[test_idx]

        for condition in CONDITIONS:
            graph = make_graph(x, y, inputs[condition], split, device)
            xs, _, _, rel_groups, idx, labels, (_, val, test), _, _, _ = graph
            full_mask = tuple(range(len(rel_groups)))
            masks = [full_mask, (1,), (0,)]  # [Full, del R1 (keep R2), del R2 (keep R1)]

            for train_seed in args.train_seeds:
                model, val_macro, epoch = train(
                    graph, "typed_attention", True, train_seed, 64, 0.005, 0.3, 150, 25,
                    model_factory=TypedAttention,
                )
                with torch.inference_mode():
                    full_logits, attention = model(xs, idx, full_mask, attention=True)
                    all_logits = torch.stack([full_logits] + [model(xs, idx, m) for m in masks[1:]])
                    v_t = torch.as_tensor(val, device=labels.device)
                    t_t = torch.as_tensor(test, device=labels.device)
                    val_logits = all_logits[:, v_t].cpu().numpy()
                    test_logits = all_logits[:, t_t].cpu().numpy()
                    val_att = attention[:, :, v_t].cpu().numpy()
                    test_att = attention[:, :, t_t].cpu().numpy()
                    val_y = labels[v_t].cpu().numpy()
                    test_y = labels[t_t].cpu().numpy()

                shuffle_rng = np.random.default_rng(graph_seed * 100 + train_seed)
                oracle_res = margin_matched_audit(
                    test_logits[0], test_logits[1:], test_y, shuffle_rng, draws=args.draws
                )
                policy_res = fit_and_eval_policies(
                    val_logits, val_att, val_y, test_logits, test_att, test_y, test_groups
                )
                row = dict(
                    graph_seed=graph_seed,
                    split_seed=split_seed,
                    train_seed=train_seed,
                    condition=condition,
                    selected_epoch=epoch,
                    full_val_macro=val_macro,
                    **oracle_res,
                    **policy_res,
                )
                rows.append(row)
        print(
            f"Completed graph_seed={graph_seed} ({g_idx + 1}/{len(args.graph_seeds)})",
            flush=True,
        )

    # Summarize per graph_seed x condition, then across graph_seeds
    num_keys = [
        "full_acc", "oracle_gain_pp", "iso_gain_pp", "rel_shuffle_gain_pp",
        "margin_shuffle_gain_pp", "excess_over_margin_pp",
        "global_val_gain_pp", "global_test_gain_pp",
        "val_switches", "test_switches", "val_gain_pp", "test_net_gain_pp",
        "test_gain_over_global_pp", "positive_contribution_pp", "negative_contribution_pp",
        "missed_gap_pp", "switched_gap_pp", "improved_switches", "worsened_switches",
        "neutral_switches", "planted_target_switches", "non_planted_switches",
        "planted_pairwise_rank_acc",
    ]
    per_graph = []
    for graph_seed, condition in itertools.product(args.graph_seeds, CONDITIONS):
        sub = [r for r in rows if r["graph_seed"] == graph_seed and r["condition"] == condition]
        entry = dict(graph_seed=graph_seed, condition=condition, n_train_seeds=len(sub))
        for k in num_keys:
            entry[k] = mean(r[k] for r in sub)
        precs = [r["planted_switch_precision"] for r in sub if r["planted_switch_precision"] is not None]
        entry["planted_switch_precision"] = mean(precs) if precs else None
        per_graph.append(entry)

    overall = []
    for condition in CONDITIONS:
        sub = [r for r in per_graph if r["condition"] == condition]
        entry = dict(condition=condition, n_graphs=len(sub))
        for k in num_keys:
            vals = [r[k] for r in sub]
            entry[f"{k}_mean"] = mean(vals)
            entry[f"{k}_sd"] = stdev(vals) if len(vals) > 1 else 0.0
        precs = [r["planted_switch_precision"] for r in sub if r["planted_switch_precision"] is not None]
        entry["planted_switch_precision_mean"] = mean(precs) if precs else None
        overall.append(entry)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_configuration.csv", rows)
    write_csv(args.out / "per_graph_summary.csv", per_graph)
    write_csv(args.out / "overall_summary.csv", overall)
    manifest = dict(
        graph_seeds=args.graph_seeds,
        train_seeds=args.train_seeds,
        mu=args.mu,
        draws=args.draws,
        margin_bins=BINS,
        backbone="typed_attention",
        masked=True,
        conflict="uniform",
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== Overall Summary across 5 Independent Graph Seeds ===")
    for o in overall:
        print(
            f"{o['condition']:18s} | Full={o['full_acc_mean']:.2%} | "
            f"Oracle=+{o['oracle_gain_pp_mean']:.2f}pp | "
            f"MarginShuf=+{o['margin_shuffle_gain_pp_mean']:.2f}pp | "
            f"Excess={o['excess_over_margin_pp_mean']:+.2f}pp (±{o['excess_over_margin_pp_sd']:.2f}) | "
            f"Global={o['global_test_gain_pp_mean']:+.2f}pp | "
            f"NodeNet={o['test_net_gain_pp_mean']:+.2f}pp (±{o['test_net_gain_pp_sd']:.2f}) | "
            f"vsGlobal={o['test_gain_over_global_pp_mean']:+.2f}pp"
        )


if __name__ == "__main__":
    main()
