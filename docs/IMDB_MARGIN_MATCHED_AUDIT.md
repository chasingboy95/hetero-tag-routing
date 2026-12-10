# IMDB margin-matched direction audit

This audit uses the 18 typed-attention CUDA replays under `results/imdb_attention_replay/` in [9efab6ba](https://github.com/chasingboy95/hetero-tag-routing/commit/9efab6ba7e18d972747a6094936f08c0326ff761). The inputs cover split seeds 2027–2029, training seeds 42–44, and standard and mask training (`mask=0` and `mask=1`). The audit reads replay test logits and labels for oracle evaluation. It requires NumPy and runs on CPU using the saved replays.

## Reproduce

From the repository root, using Python 3.12 and NumPy 2.3.5 for byte-for-byte reproduction:

```bash
audit_out=$(mktemp -d)
python scripts/audit_imdb_margin_matched.py --out "$audit_out"
diff -r results/imdb_attention_margin_matched "$audit_out"
```

The default input directory is `results/imdb_attention_replay`. Use `--source` for a local copy with the same directory structure. Omitting `--out` regenerates the checked-in result directory.

- `per_configuration.csv` contains 36 rows, one per configuration and metric. Gains are on the 0–1 scale. It also includes the minimum and maximum stratum size and the count of zero-displacement candidates.
- `per_split.csv` contains 12 rows, one per split, training condition and metric. Gains are in percentage points. Each row averages three training seeds and gives the number with positive excess.
- `manifest.json` records the reference commit, input SHA-256 hashes, NumPy version, and permutation settings. The input paths are relative to `--source`.

## Oracle and control

Include Full and each structurally eligible leave-one-relation-out (LORO) candidate. Use the original binary decision `z >= 0`, with per-node sample F1 set to zero when both predicted and true label sets are empty. For each metric independently, take the highest utility among the candidates at each node, then subtract Full and average across the test nodes. Hamming accuracy is the fraction of correct labels per node.

For each fitted model and relation, rank eligible nonzero displacements by the Full node's smallest absolute logit across the five labels. Divide the sorted nodes into four equal-count strata, allowing a size difference of one and resolving exact ties in saved test-node order. Within each stratum, permute the observed unit LORO directions and multiply by each recipient's original displacement norm. Eligible zero-displacement candidates remain in the oracle as unchanged predictions. Draw 20,000 permutations per configuration, using `split * 1000 + training_seed` as the NumPy random seed. Use the mean shuffled gain as the matched control and subtract it from the LORO gain.

## Reference results

Mean excess over the matched control in percentage points:

| Split | Training | Sample F1 | Hamming accuracy |
|---|---|---:|---:|
| 2027 | Standard | 1.98 | 1.27 |
| 2028 | Standard | 2.61 | 1.87 |
| 2029 | Standard | 2.56 | 1.63 |
| 2027 | Mask | 1.49 | 0.72 |
| 2028 | Mask | 1.94 | 1.31 |
| 2029 | Mask | 2.92 | 1.92 |

For mask-trained sample F1, the mean LORO oracle gain is 10.42 pp and the matched control gain is 8.31 pp, leaving 2.11 pp of excess. The original validation-locked policy gains and the replay reproducibility checks are available in the same source directories. The fitted models used for this audit are the replays. The three splits share the original trusted label pool, so the split means describe replication within this protocol.

## Verified CPU rerun

On 2026-12-10, the audit script from [628d49d](https://github.com/chasingboy95/hetero-tag-routing/commit/628d49d2368c0a2b424fe2adbf11928c56acf2c6) was rerun from a fresh script copy with Python 3.12.16 and NumPy 2.3.5. All 18 input SHA-256 checks passed. The rerun generated 36 configuration rows and 12 split rows. A recursive diff against the reference result directory exited successfully with no differences.

| Output | Verified SHA-256 |
|---|---|
| `per_configuration.csv` | `429d90a1568f9577ef3054be915de22e6947a9ecdfa077fc2036083128818a21` |
| `per_split.csv` | `1c63279c30aaade532d3755484a680ea9ed8fbe25d6fbeee53a75f707f60b47f` |
| `manifest.json` | `27f8910f14f98eedd0582c7ef0fba636cc65e058bb7612c919e03c227a3e6eea` |
