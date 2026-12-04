# Initial literature screen — 2026-12-04

Provisional directions only; no novelty claim or algorithm authorization.

## Anchors
- CausalHGNN, KBS 2026: https://www.sciencedirect.com/science/article/pii/S0950705126013213 ; preprint https://arxiv.org/abs/2510.05750 ; code https://github.com/YXNTU/CausalHGNN . 21 datasets, 20 baselines; examines architecture versus heterogeneous information.
- Relation-aware homophily/heterophily separation, KDD 2025: https://doi.org/10.1145/3711896.3736936
- HeterSEED, 2026 preprint: https://arxiv.org/abs/2605.04594
- SE-HTGNN, NeurIPS 2025: https://proceedings.neurips.cc/paper_files/paper/2025/hash/9fe8ec9776400a9e413eca8955d42350-Abstract-Conference.html
- TeSa, WWW 2025: https://doi.org/10.1145/3696410.3714918
- Dynamic HG survey, IJCAI 2026: https://ijcai.org/proceedings/2026/881
- CrossHGL, 2026 preprint: https://arxiv.org/abs/2603.27685
- Hyper-meta-paths, NeurIPS 2025: https://proceedings.neurips.cc/paper_files/paper/2025/hash/3dae45d23a505e42c86afdcfa6867a46-Abstract-Conference.html
- Heterogeneous invariant learning, WWW 2026: https://doi.org/10.1145/3774904.3792342

## Candidate questions (not established gaps)
1. Node-conditional relation utility: can globally useful relations cause systematic negative transfer for identifiable target-node strata, beyond what tuned simple HGNN and node-wise attention already resolve?
2. Dynamic relation utility: do relation-specific predictive values change over chronological splits, and can simple recency or static relation weighting suffice?
3. Cross-schema transfer: how much of transfer performance is due to relation semantics versus type/degree shortcuts? Compare text-free and simple schema-independent baselines before any pretraining.

## Gate
Read closest work in full, map overlap and available code/data. Freeze hypotheses and thresholds before measuring. Start with small public benchmarks, tuned MLP, homogeneous GNN, RGCN, SimpleHGN/SeHGNN, relevant recent baselines. Use train/validation labels only for relation selection; test labels only for evaluation. Distinguish actual natural shifts from synthetic interventions; match parameter budgets and splits. If a simple baseline solves the phenomenon or prior work already answers it, stop. No new algorithm until evidence warrants it.
