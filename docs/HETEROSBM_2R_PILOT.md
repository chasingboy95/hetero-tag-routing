# HeteroSBM-2R validation pilot

This directed fixed-in-degree synthetic graph has 1,200 nodes, four classes and two diagnostic groups balanced within class. All three conditions share node features, class labels, group IDs and train/validation/test partitions. The 32-dimensional features use isotropic Gaussian noise plus a class-dependent shift of 1.15 on one coordinate. Group IDs are used for balanced splitting and diagnostics. They are excluded from model inputs.

- **No conflict.** Both relations have 85% same-class incoming slots in each class-by-group cell.
- **Planted conflict.** Group A has the 85% pattern under R1 and group B has it under R2. The other incoming relation uses the 0.9 mixture of the next-class pattern and the original 85% pattern. Its same-class rate is 8.5%.
- **Global matched.** Pool and permute the planted incoming source-class slots within receiver class and relation across groups, then draw source nodes. Both conditions have byte-equal realized relation-by-receiver-class-by-source-class count matrices and 46.75% global homophily. They have exactly eight incoming edges per node and per relation. Out-degree and higher-order motifs can differ. Edges are directed from the sampled source to the receiver. The sampler excludes self loops and duplicate edges within a relation.

The pilot uses the existing four-head typed-attention backbone and relation-mask training. Width 64, learning rate 0.005 and dropout 0.3 are fixed for all conditions. The effective training budget uses the existing 150-epoch limit and 25-epoch patience, selecting the epoch by Full validation macro-F1. The feature-only control uses the same training settings without graph propagation or relation masking. No test result is used in the pilot.

```bash
python scripts/pilot_heterosbm_2r.py --device cpu
```

The default output directory is `results/heterosbm_2r_pilot`. A custom `--out` must be a fresh path. The script prints one line per condition listing Full, R1-only and R2-only validation accuracy for all nodes and each diagnostic group. In the planted condition, the directional check compares R1-only with Full for group A and R2-only with Full for group B. These are descriptive means on one graph seed. Treat the planted label pattern and the fitted classifier's deletion utility as separate quantities. The pilot does not score on the test split or estimate the full audit.

## Uniform-noise sensitivity check

```bash
python scripts/pilot_heterosbm_2r.py --conflict uniform --device cpu
```

This variant assigns 25% of incoming source-class slots to each class in the planted-noise relation of each recipient group. Its class transition matrix has identical rows within that group, so a single sampled sender class carries zero information about the receiver class conditional on that cell. This property places no bound on information in other relations or multi-hop paths. Each graph relation's pooled homophily is exactly `(0.85 + 0.25) / 2 = 0.55` in both the planted and global-matched conditions. The global matrix and in-degree checks from the cyclic pilot still apply.

The uniform command uses both Coupled and Typed Attention with the same fixed settings, split and training seed. In addition to the validation accuracy, it archives the paired numbers of nodes improved and worsened relative to Full for each group and candidate. The default output is `results/heterosbm_2r_uniform_pilot`. The original cyclic command and outputs remain available for comparison.
