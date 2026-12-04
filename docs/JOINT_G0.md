# Joint G0: Gemini + ChatGPT (2026-12-04)
Decision: conditional diagnostic GO, algorithm NO-GO. Uploaded Gemini report (code_artifact.html) covers nine HGNN papers; five reported full-text reviews, four P1 partially verified. Source-derived claims are not independent full-text verification. Q1-Q8 refer to global utility, node utility, negative transfer, interactions, attention vs utility, label-free prediction, mechanism, strong baselines.

| Work | Boundary | Evidence status |
|---|---|---|
| CausalHGNN https://arxiv.org/abs/2510.05750 | Dataset-level heterogeneous vs homogeneous intervention; does not establish node x relation harm | Gemini report sec 4.1-4.3; prior discussion; not re-read this round |
| PM-HGNN https://doi.org/10.1007/s10618-022-00862-z | Node-personalized meta-path RL, global validation reward (Eq 3 according to report); task-driven selection not novel | Gemini report pp 2305-2312 |
| RASH https://arxiv.org/abs/2506.20980 | Relation-specific homo/heterophily filtering | Gemini report sec 4 |
| HeterSEED https://arxiv.org/abs/2605.04594 | Semantic/structure gating after relation aggregation | Gemini report sec 3.2-3.5 |
| AMP-HGNAS https://doi.org/10.1016/j.ins.2026.123554 | Global meta-path subset and overlap redundancy | Gemini report sec 3 |
| HGNN-AR2 https://doi.org/10.1016/j.neunet.2025.107313 | Adaptive reconstruction, report says global softmax view fusion | Gemini code review, full paper pending |
| Ada-View https://www.sciencedirect.com/science/article/pii/S0020025526006936 | GATv2 + attention entropy for view quality | Publisher indexed excerpt independently confirmed; full text blocked; weighting granularity unresolved |
| MRSHF https://www.sciencedirect.com/science/article/pii/S0950705126014218 | Hybrid frequency filters and adaptive meta-path fusion | Publisher excerpt confirmed; full text blocked |
| JLR-GCN https://doi.org/10.1016/j.ins.2025.122011 | Label/relation-aware learning | Gemini secondary references only, unresolved |
| RACE https://arxiv.org/abs/2609.37650 | Relation counterfactual explanation, minimal prediction-changing sets | Search index confirms paper; full HTML blocked this round, detailed earlier claims not independently reverified |
| Relational subset selection https://www.sciencedirect.com/science/article/pii/S0950705126017867 ; https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6556638 | Sparse utility and long-hop relation subset selection | Publisher/SSRN excerpts confirmed, full text not reviewed |
| H2SGNN https://www.sciencedirect.com/science/article/pii/S0925231226008970 | Independent metapath filtering + global hybrid filtering | Publisher excerpt; further direct overlap risk |
| META-DES https://arxiv.org/abs/1810.01270 | Local classifier competence | Prior cross-domain screen |
| INVASE https://openreview.net/forum?id=BJg_roAcK7 | Instance-wise subset selection | Prior cross-domain screen |
| Learning to Defer https://proceedings.mlr.press/v119/mozannar20b.html | Conditional risk and expert choice | Prior cross-domain screen |

No claim that a complete literature gap is established. Key question: is conditional harm specifically amplified by cross-relation propagation, beyond independent view fusion? Loss-based LORO, interaction contrasts, oracle routing, attention diagnostics are tools, not novelty claims. Full text of recent direct competitors remains a blocker to method development. A limited exploratory screen may proceed in parallel, as agreed; no model proposal or paper novelty claim until full-text closure and independent evidence.
