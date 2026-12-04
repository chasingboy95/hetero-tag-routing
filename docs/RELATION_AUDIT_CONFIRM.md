# Relation deletion audit on new HGB splits

This protocol pairs the exploratory Coupled backbone with a two-layer, four-head typed attention backbone. Queries depend on the destination node. Keys and values use relation-specific projections. Incoming edges of the active relation groups share a destination-specific softmax. This small HGT-style backbone is an architectural control. Its results should be reported as typed attention, with the published HGT architecture and implementation reserved for a separate reproduction.

Both backbones use the same graph, paired inverse-relation groups, trusted HGB labels, split, seeds, training regimes, validation macro-F1 selection, and hyperparameter grid. Width, learning rate and dropout are selected separately for each run. Attention adds parameters and takes a different normalization path. Interpret comparisons as cross-architecture replication. The default split seeds are 2027, 2028 and 2029 with the original 70/15/15 protocol. These are fresh partitions of the existing trusted-label pools and can share nodes with the discovery split. IMDB retains multilabel BCE and the fixed 0.5 probability threshold.

## Run

Use the project's PyTorch 2.2.1 / PyG environment. From the repository root, first check the real loader and all four model/training combinations on one split.

```bash
python scripts/run_relation_audit.py --dataset IMDB --split-seeds 2027 --smoke --device cuda
```

The main grid has 8 trials for each model, mask-training condition and seed. The defaults run 36 selected fits per dataset, or up to 288 training trials. Run each dataset on a separate GPU when available. Each dataset and split directory is a single-writer unit and completed fits are reused on retry. Training seeds are 42, 43 and 44.

```bash
for dataset in DBLP ACM IMDB; do
  python scripts/run_relation_audit.py --dataset "$dataset" --device cuda || break
done
```

## Evidence and interpretation

- Compare Full, a global mask selected on validation macro-F1 from the same candidate set, the label-informed LORO oracle, isotropic equal-norm perturbations and a within-relation permutation of observed directions. The oracle candidate set uses Full and one deletion per eligible relation group. Global deployment applies its chosen mask uniformly.
- Center logit displacements for single-label tasks. Preserve each node/relation displacement norm and candidate count and use matched random streams across architectures and training conditions. Use 20,000 draws per model fit. The null quantiles condition on the fitted model and test split.
- Use accuracy for DBLP and ACM. Use Hamming accuracy and sample F1 for IMDB and report exact match separately. The IMDB oracles optimize each metric independently per node. Report absolute excess over each matched control in percentage points.
- Each split directory contains protocol, split IDs, validation trials, logits and eligibility, performance and oracle tables, and backbone contrasts paired by training seed and mask condition. Average training seeds within each split and inspect the three split-level results. Do not pool training seeds as independent splits. Reuse the same split-level summaries for Full and validation-global controls.
- A result above the noise references in typed attention is evidence about this model and evaluation setup. Neither reference removes the need for a held-out decision policy before claiming realizable node-level improvements.

Discovery source: [e7b34a4](https://github.com/chasingboy95/hetero-tag-routing/commit/e7b34a43be207af7a951d0be1b433dfce1e699a4).
