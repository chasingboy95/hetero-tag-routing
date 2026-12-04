# G0.5-D — frozen exploratory audit (2026-12-04)

Run from repo root: python scripts/g05_diagnostics.py --input results/g05_full/DBLP/screen --out results/g05_diagnostics/DBLP

No training. Uses saved test logits, aligns node IDs, labels and coverage, rejects smoke runs. Single-label datasets only. Keep original files unchanged. Output directory must not exist.

D1: bidirectional independent/coupled error discordance; descriptive only because independent lacks reachable cross-type paths.
D2/D8: full versus leave-one-relation-out (LORO), hard rescue/damage and continuous true-class cross-entropy difference. Positive delta means deletion improves loss. Thresholds 0.01/0.05/0.1, primary 0.05. Compare ordinary and random relation-dropout training, not learned masking. Cross-training agreement reduces but cannot eliminate distribution-shift concerns.
D3: any-mask oracle rescue; label-informed descriptive ceiling, not deployable.
D4: class-stratified permutation of run membership (4999, fixed RNG 20261204), all-run intersection, expected overlap, support histogram, pairwise Jaccard; BH correction across overlap tests. Spearman and sign agreement for continuous deltas. Node bootstrap 2000 draws for mean LORO effect; fixed split, graph dependence and node difficulty can invalidate exchangeability; difficulty-adjusted null is deferred. Cross-training runs are not independent replication.
D5/D9: positive proxy score recommends deletion; confidence increase, entropy decrease, top-two margin increase. AUROC/AUPRC for delta > epsilon, hard rescue AUROC, Spearman on eligible pairs and harmful subset, precision/recall/F1 at fixed zero, inversion rates for harmful and helpful subsets. Predictive entropy is not attention entropy; no claim against Ada-View without direct audit.
D6: full, one-relation deletion chosen by proxy, label-informed LORO oracle, random candidate and budget-matched random controls (one fixed draw). No test-label threshold tuning. Original validation-global policy is in input performance.csv, not recomputed; validation logits were not saved. Policies limited to full or single deletion.
D7: ordered relation pair sign reversal with same thresholds, coverage intersection; path dependencies confound interpretation.
D10: report each relation/threshold separately. Zero positive/negative cases produce undefined metrics, not zeros.

Exploratory decision: Oracle-global >=3 macro-F1 percentage points is strong headroom, 1–3 weak; DBLP alone is not a veto. Look for class-stratified overlap above null (BH q<0.05), meaningful continuous effect and cross-training persistence, actual correction counts and proxy limitations. No universal cutoff asserted for correlations or inversion. Confirm on at least two datasets and fresh splits before model development. Repair independent path reachability and effective parameter matching before mechanism claims. Measure target-view homophily rather than assuming it. No architecture changes at this stage.
