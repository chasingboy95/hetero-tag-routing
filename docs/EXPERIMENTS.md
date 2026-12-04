# Experiment commands

Run from repository root. Commands below retain the original protocol defaults; do not compare runs with differing masks, epochs, graph construction or seeds. The L2 and L4 ablations intentionally retain distinct argument interfaces.

```bash
D=Roman-Empire
E=data/embeddings/roman_empire_qwen3_0.6b_task.pt
python -m experiments.run_main --dataset "$D" --emb_path "$E" --num_layers 4 --num_splits 10 --epochs 300
python -m experiments.run_baselines --dataset "$D" --emb_path "$E" --knn_k 10 --num_splits 10 --epochs 300
python -m experiments.run_ablation l2 --dataset "$D" --emb_path "$E" --num_splits 10 --epochs 300
python -m experiments.run_ablation l4 --datasets "$D" --num_splits 10 --epochs 300 --device cuda --out_dir logs/ablation_l4_Roman-Empire --resume
python -m experiments.run_motivation --num_splits 10 --epochs 100 --out_dir logs/motivation_10splits
python -m experiments.run_analysis --dataset "$D" --emb_path "$E" --num_splits 5 --epochs 300 --out_dir logs/analysis_new
python scripts/plot_analysis.py
```

The plot script defaults to the retained `results/analysis/` JSONs. New analysis output can be passed to `load_all_json` in Python or copied into a separate plotting directory; avoid overwriting historical results. Main and baseline scripts print to stdout; redirect to a fresh log as needed.

## Factorial experiment (unchanged command and resume config)

```bash
for dataset in Roman-Empire Amazon-Ratings Children; do
    python -u run_hybrid_v2_factorial.py --datasets "$dataset" --num_splits 3 --epochs 300 --projection_epochs 100 --projection_dim 128 --hidden_dim 128 --knn_k 10 --min_sim 0.75 --keep_ratio 0.5 --hybrid_mix 0.5 --gate_bias -3.0 --device cuda --out_dir "logs/hybrid_v2_${dataset}" --resume || break
done
```

Legacy mappings: run_ours_10split -> experiments.run_main; run_pilot -> experiments.run_baselines; run_ablation -> experiments.run_ablation l2; run_ablation_l4 -> experiments.run_ablation l4; run_motivation -> experiments.run_motivation; run_analysis -> experiments.run_analysis; plot_analysis -> scripts/plot_analysis.py. Archived exploratory scripts remain runnable on the archive branch.

## Restore completed factorial results for resume

The three completed pilot directories were moved to `results/factorial/<dataset>/` without changing any file contents. Each archived config still records the original `logs/hybrid_v2_<dataset>` output path. Restore the exact original path before running the original --resume command; using the archive directory directly will fail the strict config check. Do not overwrite existing local runs.

```bash
mkdir -p logs
for dataset in Roman-Empire Amazon-Ratings Children; do
    dest="logs/hybrid_v2_${dataset}"
    if [ ! -e "$dest" ]; then
        cp -a "results/factorial/${dataset}" "$dest"
    fi
done
```

For new runs with changed split counts or hyperparameters, use a fresh output directory. Keep working logs separate from the archived pilot results.
