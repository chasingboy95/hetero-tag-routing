"""Rebuild the validation-locked IMDB policies and account for the oracle gap."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import expit

SPLITS = (2027, 2028, 2029)
SEEDS = (42, 43, 44)
OBJECTIVES = ("sample_f1", "hamming_accuracy")


def utilities(logits, labels):
    pred = logits >= 0
    labels = labels.astype(bool, copy=False)
    denominator = pred.sum(-1) + labels.sum(-1)
    numerator = 2 * (pred & labels).sum(-1)
    same = pred == labels
    return dict(sample_f1=np.divide(numerator, denominator, out=np.zeros_like(denominator, dtype=float),
                                    where=denominator != 0),
                hamming_accuracy=same.mean(-1), exact_match=same.all(-1).astype(float))


def candidates(logits, attention, coverage):
    p = expit(logits.astype(float))
    negative_entropy = -(np.logaddexp(0, logits) - p * logits).mean(-1)
    by_mask = dict(confidence=np.maximum(p, 1 - p).mean(-1),
                   negative_entropy=negative_entropy, margin=np.abs(logits).mean(-1))
    proxies = {name: values[1:] - values[0] for name, values in by_mask.items()}
    proxies["low_attention_mass"] = -attention[..., 0].mean(axis=(0, 3))
    proxies["high_attention_entropy"] = attention[..., 1].mean(axis=(0, 3))
    for name, values in proxies.items():
        allowed_scores = np.where(coverage & np.isfinite(values), values, -np.inf)
        yield name, (allowed_scores.argmax(0) + 1, allowed_scores.max(0))


def select(candidate, threshold):
    relation, score = candidate
    return np.where(score > threshold, relation, 0)


def fit_policy(utility, choices):
    index = np.arange(utility.shape[1])
    fitted = []
    for name, candidate in choices.items():
        scores = candidate[1]
        thresholds = [np.inf, *sorted(set(scores[np.isfinite(scores)]), reverse=True), -np.inf]
        threshold = max(thresholds, key=lambda t: utility[select(candidate, t), index].mean())
        choice = select(candidate, threshold)
        gain = (utility[choice, index] - utility[0]).mean()
        fitted.append((name, threshold, choice, gain))
    return max(fitted, key=lambda row: (row[3], -np.count_nonzero(row[2])))


def close(a, b):
    return np.isclose(a, b, rtol=0, atol=1e-12)


def ledger(data, retained, identity):
    if tuple(data["masks"]) != ("(0, 1, 2)", "(1, 2)", "(0, 2)", "(0, 1)"):
        raise ValueError(f"{identity}: unexpected mask order")
    if np.intersect1d(data["val_ids"], data["test_ids"]).size:
        raise ValueError(f"{identity}: validation and test overlap")
    val_u = utilities(data["val_logits"], data["val_labels"])
    val_c = dict(candidates(data["val_logits"], data["val_attention"], data["val_coverage"]))
    # Policy choice is completed using only validation values.
    fitted = {metric: fit_policy(val_u[metric], val_c) for metric in OBJECTIVES}
    test_u = utilities(data["test_logits"], data["test_labels"])
    coverage = data["test_coverage"]
    test_c = dict(candidates(data["test_logits"], data["test_attention"], coverage))
    index = np.arange(len(data["test_ids"]))
    val_index = np.arange(len(data["val_ids"]))
    for metric in OBJECTIVES:
        name, threshold, val_choice, val_gain = fitted[metric]
        choice = select(test_c[name], threshold)
        switched = choice > 0
        val_switched = val_choice > 0
        assert data["val_coverage"][val_choice[val_switched] - 1, val_index[val_switched]].all(), identity
        assert coverage[choice[switched] - 1, index[switched]].all(), identity
        u = test_u[metric]
        actual = u[choice, index] - u[0]
        oracle = np.maximum(u[0], np.where(coverage, u[1:], -np.inf).max(0)) - u[0]
        has_gain = oracle > 0
        old = retained[metric]
        threshold_csv = float(old["threshold"])
        assert name == old["selected_proxy"] and (
            (np.isinf(threshold_csv) and threshold_csv == threshold)
            or np.isclose(threshold, threshold_csv, rtol=1e-6, atol=1e-7)
        ), identity
        assert switched.sum() == int(old["test_switches"]), identity
        assert np.count_nonzero(val_choice) == int(old["val_switches"]), identity
        assert close(val_gain, float(old["val_gain"])), identity
        for check, values in test_u.items():
            assert close((values[choice, index] - values[0]).mean(), float(old[f"{check}_gain"])), identity
        assert (actual > 0).sum() == int(old["test_positive"]), identity
        assert (actual < 0).sum() == int(old["test_negative"]), identity
        missed = np.where(~switched, oracle, 0).mean()
        switched_gap = np.where(switched, oracle - actual, 0).mean()
        pos = np.maximum(actual, 0).mean()
        neg = np.minimum(actual, 0).mean()
        assert close(oracle.mean() - actual.mean(), missed + switched_gap), identity
        assert close(pos + neg, actual.mean()), identity
        yield dict(
            objective=metric, proxy=name, threshold=threshold, n_test=len(data["test_labels"]),
            n_val=len(data["val_labels"]), val_switches=int(np.count_nonzero(val_choice)),
            test_switches=int(switched.sum()), switched_with_gain_available=int((switched & has_gain).sum()),
            switched_without_gain_available=int((switched & ~has_gain).sum()),
            unswitched_with_gain_available=int((~switched & has_gain).sum()),
            unswitched_without_gain_available=int((~switched & ~has_gain).sum()),
            improved_switches=int((actual > 0).sum()), worsened_switches=int((actual < 0).sum()),
            neutral_switches=int((switched & (actual == 0)).sum()),
            val_gain_pp=100*val_gain, test_gain_pp=100*actual.mean(),
            positive_contribution_pp=100*pos, negative_contribution_pp=100*neg,
            oracle_gain_pp=100*oracle.mean(), missed_gap_pp=100*missed, switched_gap_pp=100*switched_gap,
        )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("results/imdb_attention_replay"))
    p.add_argument("--manifest", type=Path, default=Path("results/imdb_attention_margin_matched/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("results/imdb_policy_ledger"))
    args = p.parse_args()
    inputs = {row["path"]: row["sha256"] for row in json.loads(args.manifest.read_text())["inputs"]}
    rows = []
    for split, mask, seed in itertools.product(SPLITS, (0, 1), SEEDS):
        folder = Path(f"split_{split}") / f"typed_attention_{mask}_{seed}"
        relative = folder / "replay.npz"
        raw = (args.source / relative).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == inputs[relative.as_posix()], relative
        with (args.source / folder / "locked_policies.csv").open(newline="") as handle:
            retained = {row["objective"]: row for row in csv.DictReader(handle)
                        if row["proxy"] == "validation_selected"}
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            for row in ledger(data, retained, folder):
                rows.append(dict(split=split, mask=mask, seed=seed, **row))
    summary = []
    measures = [key for key in rows[0] if key not in ("split", "mask", "seed", "proxy", "threshold", "objective")]
    for mask, metric in itertools.product((0, 1), OBJECTIVES):
        for split in (*SPLITS, "all"):
            sample = [r for r in rows if r["mask"] == mask and r["objective"] == metric
                      and (split == "all" or split == r["split"])]
            summary.append(dict(split=split, mask=mask, objective=metric, n_runs=len(sample),
                                **{key: mean(r[key] for r in sample) for key in measures}))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_configuration.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    print(f"Verified {len(rows)} validation-selected policies from {len(inputs)} replay inputs.")


if __name__ == "__main__":
    main()
