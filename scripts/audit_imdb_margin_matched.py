"""Reproduce the IMDB margin-matched oracle audit using saved CUDA logits."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np

REFERENCE_COMMIT = "9efab6ba7e18d972747a6094936f08c0326ff761"
SPLITS = (2027, 2028, 2029)
MASK_CONDITIONS = (0, 1)
TRAINING_SEEDS = (42, 43, 44)
METRICS = ("sample_f1", "hamming_accuracy")
DRAWS = 20_000
BINS = 4
BATCH_SIZE = 128
EXPECTED_MASKS = ("(0, 1, 2)", "(1, 2)", "(0, 2)", "(0, 1)")


def scores(prediction, labels):
    true_positives = (prediction & labels).sum(-1)
    denominator = prediction.sum(-1) + labels.sum(-1)
    sample_f1 = np.divide(
        2 * true_positives, denominator, out=np.zeros_like(true_positives, dtype=float),
        where=denominator > 0,
    )
    hamming_accuracy = (prediction == labels).mean(-1)
    return sample_f1, hamming_accuracy


def audit(full, omitted, labels, eligible, rng):
    baseline = scores(full >= 0, labels)
    displacement = omitted.astype(float) - full
    radius = np.linalg.norm(displacement, axis=-1, keepdims=True)
    unit = np.divide(displacement, radius, out=np.zeros_like(displacement), where=radius > 0)
    margin = np.min(np.abs(full), axis=-1)
    groups = []
    for relation, coverage in enumerate(eligible):
        ids = np.flatnonzero(coverage & (radius[relation, :, 0] > 0))
        ordered = ids[np.argsort(margin[ids], kind="stable")]
        groups.extend((relation, ix) for ix in np.array_split(ordered, BINS) if len(ix))
    if not groups:
        raise ValueError("Expected nonzero eligible directions")

    def gains(predictions):
        alternatives = scores(predictions, labels)
        return np.stack([
            (np.maximum(base, np.where(eligible, alt, -np.inf).max(-2)) - base).mean(-1)
            for base, alt in zip(baseline, alternatives)
        ], axis=-1)

    observed = gains(omitted >= 0)
    simulated = []
    for start in range(0, DRAWS, BATCH_SIZE):
        batch = min(BATCH_SIZE, DRAWS - start)
        directions = np.broadcast_to(unit, (batch, *unit.shape)).copy()
        for relation, ids in groups:
            permutation = rng.random((batch, len(ids))).argsort(axis=-1)
            directions[:, relation, ids] = unit[relation, ids[permutation]]
        perturbation = radius * directions
        if start == 0 and not np.allclose(np.linalg.norm(perturbation, axis=-1), radius[..., 0]):
            raise ValueError("Permutation changed perturbation norms")
        simulated.append(gains((full + perturbation) >= 0))

    sizes = [len(ids) for _, ids in groups]
    return (
        observed,
        np.concatenate(simulated).mean(0),
        min(sizes),
        max(sizes),
        int((eligible & (radius[..., 0] == 0)).sum()),
    )


def read_replay(path):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        logits, labels, coverage = (data[k] for k in ("test_logits", "test_labels", "test_coverage"))
        test_ids, val_ids = data["test_ids"], data["val_ids"]
        if logits.shape != (4, 206, 5) or not np.isfinite(logits).all():
            raise ValueError(f"{path}: expected finite [4 masks, 206 test nodes, 5 labels] logits")
        if labels.shape != (206, 5) or not np.isin(labels, (0, 1)).all():
            raise ValueError(f"{path}: expected 206 binary multilabel targets")
        if coverage.shape != (3, 206) or coverage.dtype != np.dtype(bool):
            raise ValueError(f"{path}: expected boolean coverage for each relation")
        if tuple(data["masks"]) != EXPECTED_MASKS:
            raise ValueError(f"{path}: unexpected Full/LORO mask order")
        if test_ids.shape != (206,) or np.unique(test_ids).size != 206 or np.intersect1d(test_ids, val_ids).size:
            raise ValueError(f"{path}: invalid test IDs or overlap with validation nodes")
    return logits, labels.astype(bool), coverage, test_ids, hashlib.sha256(raw).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def split_summary(rows):
    summary = []
    for split, mask, metric in itertools.product(SPLITS, MASK_CONDITIONS, METRICS):
        selected = [row for row in rows
                    if (row["split"], row["mask"], row["metric"]) == (split, mask, metric)]
        summary.append(dict(
            split=split, mask=mask, metric=metric, n_seeds=len(selected),
            oracle_gain_pp=100 * mean(row["oracle_gain"] for row in selected),
            margin_null_gain_pp=100 * mean(row["margin_null_gain"] for row in selected),
            excess_pp=100 * mean(row["excess"] for row in selected),
            positive_seeds=sum(row["excess"] > 0 for row in selected),
        ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/imdb_attention_replay"))
    parser.add_argument("--out", type=Path, default=Path("results/imdb_attention_margin_matched"))
    args = parser.parse_args()

    rows, inputs, split_tests = [], [], {}
    for split, mask, seed in itertools.product(SPLITS, MASK_CONDITIONS, TRAINING_SEEDS):
        relative = Path(f"split_{split}") / f"typed_attention_{mask}_{seed}" / "replay.npz"
        logits, labels, coverage, test_ids, digest = read_replay(args.source / relative)
        reference = split_tests.setdefault(split, (test_ids, labels, coverage))
        if any(not np.array_equal(a, b) for a, b in zip(reference, (test_ids, labels, coverage))):
            raise ValueError(f"{relative}: test nodes, labels or coverage differ within the split")
        shuffle_seed = split * 1000 + seed
        gain, null, min_size, max_size, zeros = audit(
            logits[0], logits[1:], labels, coverage, np.random.default_rng(shuffle_seed),
        )
        for i, metric in enumerate(METRICS):
            rows.append(dict(
                split=split, mask=mask, seed=seed, metric=metric,
                oracle_gain=gain[i], margin_null_gain=null[i], excess=gain[i] - null[i],
                min_group=min_size, max_group=max_size, zero_candidates=zeros,
            ))
        inputs.append(dict(path=relative.as_posix(), sha256=digest, shuffle_seed=shuffle_seed))
        print(f"Completed split {split}, mask {mask}, seed {seed}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_configuration.csv", rows)
    write_csv(args.out / "per_split.csv", split_summary(rows))
    manifest = dict(
        reference_commit=REFERENCE_COMMIT,
        reference_source="results/imdb_attention_replay",
        numpy_version=np.__version__,
        draws_per_configuration=DRAWS,
        margin_bins=BINS,
        batch_size=BATCH_SIZE,
        shuffle_seed_rule="split * 1000 + training_seed",
        inputs=inputs,
    )
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
