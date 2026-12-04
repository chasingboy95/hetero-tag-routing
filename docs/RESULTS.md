# Results index

Historical files were relocated without changing their contents. They are not new reruns, and pilot/sensitivity results may use different settings. Preserve negative findings; the final paper model is not selected.

| Directory | Contents |
| --- | --- |
| results/main | original L4 10-split logs |
| results/baselines | original pilot/baseline comparison logs |
| results/ablation/l2 | original 10-split ablation logs (historical) |
| results/ablation/architecture | architecture ablations |
| results/ablation/l4 | matched L4 semantic and routing ablation CSV/config |
| results/motivation | 10-split fixed-probe graph and complementarity diagnostics |
| results/analysis | original sensitivity, routing and efficiency JSON files |
| results/factorial/{Roman-Empire,Amazon-Ratings,Children} | completed 3-split V1/V2 × Original/Hybrid factorial experiment plus No Semantic baseline; 45 GNN runs |

Original motivation results showed higher semantic edge homophily and complementary probe predictions, but matched L4 ablations did not show a stable semantic-channel benefit. See the archive for V2, strong complementarity, reliability and task-graph exploration. No oracle result is deployable accuracy.

The factorial archive retains all 24 original files byte-for-byte, including configs and completed split checkpoints. See EXPERIMENTS.md for how to restore the original working paths before using --resume.
