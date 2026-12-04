# IMDB attention replay and validation-locked policies

Replay the selected width, learning rate and dropout from the original validation trials. Reuse the original data partitions, seeds, mask regimen, training budget and early stopping. The default replays 18 selected fits, covering both training regimes. Run on the original PyTorch/CUDA environment to minimize numerical differences.

```bash
python scripts/replay_imdb_attention.py --split-seeds 2027 --seeds 42 --masked 1 --device cuda
python scripts/replay_imdb_attention.py --device cuda
```

Each completed fit writes the following files and is reused on retry:

- `replay.npz` contains labels, node identities, coverage and Full plus LORO logits for validation and test. Attention arrays have axes `layer, relation group, node, head, statistic`. The statistics are incoming mass, conditional neighbor entropy divided by log degree, and incoming degree. Entropy is undefined for fewer than two neighbors.
- `reproducibility.json` compares the replay and the original test logits, decision flips, best validation macro-F1 and best epoch. CUDA reductions can differ across runs. If logits differ, report the results as a new refit and do not combine them with the original run as if they shared one checkpoint.
- `q5.csv` reports Spearman, AUROC for harmful versus helpful LORO pairs, AUPRC for harm against all eligible pairs, and sign inversions. The LORO loss contrast is Full BCE minus LORO BCE. Positive values indicate harmful inclusion. The harm and benefit cutoffs are +0.05 and −0.05. For sign inversions, mass is centered against equal mass among present relations and normalized entropy is centered at 0.5. These two reference thresholds define diagnostic rates.
- `locked_policies.csv` evaluates one-relation switches using confidence, negative prediction entropy, mean absolute logit margin, low attention mass, and high normalized neighbor entropy. For each policy, choose the highest-scoring eligible relation, then choose a cutoff by validation sample F1 or Hamming accuracy, with Full available. The validation-selected row also chooses the proxy family on validation. Test rows report gains relative to Full, switches, and positive and negative node counts. The two objectives define separate policies.

DBLP protocol for the paper. The transductive graph has 4,057 author nodes. The supplied training mask defines a trusted pool of 1,217 authors. Use stratified 851/183/183 training/validation/test splits for split seeds 2027–2029. The preprocessed features are L2-normalized by node, with author/paper/term input dimensions of 334/4,231/50 and a constant feature for venue nodes. Both backbones receive the same trial grid and use validation macro-F1 for selection. Report these within-protocol comparisons separately from results obtained under other label masks, features, or evaluation metrics.
