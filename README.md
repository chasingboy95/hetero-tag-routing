# Heterophilic TAG routing

Research code for task-aligned text embeddings and spectral/semantic graph propagation on heterophilic text-attributed graphs. The original V1 and the current V2 factorial experiment are retained; the final model is not yet selected.

## Setup

Use Python 3.11 and install a PyTorch build appropriate for your GPU/CUDA runtime before installing the remaining dependencies. The exact GPU PyTorch/PyG versions have not been recorded; capture them with `python -m pip freeze`. NumPy 1.26.4 avoids the previously observed PyTorch NumPy-ABI conflict.

```bash
git lfs install
git lfs pull
python -m pip install -r requirements.txt
python scripts/check_repo.py
```

Run commands from the repository root. Existing data and embeddings are stored in Git LFS; do not replace pointers with empty files. See [experiment commands](docs/EXPERIMENTS.md), [result index](docs/RESULTS.md), and [archive](docs/ARCHIVE.md).

## Layout

- `src/`: models, datasets, graph building, shared training and metrics
- `experiments/`: main, baselines, ablations, motivation, analysis, active factorial
- `scripts/`: dataset preparation, embedding extraction, plotting, static checks
- `results/`: retained paper-related results, including completed factorial runs
- `logs/`: local working outputs (original factorial CLI paths unchanged)
- `figs/`: existing paper figures

## Factorial experiment

```bash
python -u run_hybrid_v2_factorial.py --datasets Roman-Empire --num_splits 3 --epochs 300 --projection_epochs 100 --projection_dim 128 --hidden_dim 128 --knn_k 10 --min_sim 0.75 --keep_ratio 0.5 --hybrid_mix 0.5 --gate_bias -3.0 --device cuda --out_dir logs/hybrid_v2_Roman-Empire --resume
```

The three completed pilot runs are stored under `results/factorial/`. To resume an archived run, restore it to the original `logs/hybrid_v2_<dataset>` path as documented in EXPERIMENTS.md. The old root-level factorial entry and output configuration remain compatible. No architecture or training settings were intentionally changed in the cleanup.
