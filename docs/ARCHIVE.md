# Research archive

Complete pre-cleanup snapshot: [archive/research-2026-12](https://github.com/chasingboy95/hetero-tag-routing/tree/archive/research-2026-12), commit `b398f67043bd7aa9e730d886daaf3bf14655de8a`.

All old scripts, historical data pointers, diagnostic CSVs, per-node NPZ pointers, original paths and smoke logs remain available there. No Git history was rewritten and no LFS objects were purged. The main branch also retains all 22 data files to avoid breaking optional dataset workflows.

Archived scripts: run_semantic_residual_v2.py, run_strong_complementarity.py, run_reliability_diagnosis.py, run_reliability_routing.py, run_task_graph_diagnosis.py. Archived results: logs/motivation (early), semantic_residual_v2_pilot, strong_comp_*, reliability_diagnosis, reliability_routing_*, task_graph_*, smoke runs, earlier zeroinit and textual analysis logs.

Recover the snapshot without disturbing ongoing runs:

```bash
git fetch origin
git worktree add ../hetero-tag-routing-archive origin/archive/research-2026-12
cd ../hetero-tag-routing-archive
git lfs pull
```

Use a separate worktree for historical experiments. Current GPU factorial output paths remain unchanged on main.
