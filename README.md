# Heterogeneous GNN research — conditional relation utility
Status: exploratory G0.5 only; no proposed model. Read [joint G0](docs/JOINT_G0.md) and [frozen protocol](docs/G05_PROTOCOL.md).
Archives: [SemanticRouted](https://github.com/chasingboy95/hetero-tag-routing/tree/archive/hetero-tag-routing-final-2026-12-04), [GraphRAG ACL](https://github.com/chasingboy95/hetero-tag-routing/tree/archive/graphrag-acl-feasibility-2026-12-04). Local ignored artifacts not in Git.

Use existing PyTorch/PyG environment where possible (do not reinstall CUDA blindly).
```bash
python -c 'import torch, torch_geometric, sklearn; print(torch.__version__,torch_geometric.__version__,torch.cuda.is_available())'
python scripts/g05_screen.py --dataset DBLP --inspect
python scripts/g05_screen.py --dataset DBLP --smoke --seeds 42
python -u scripts/g05_screen.py --dataset DBLP
```
First inspect relation grouping, class supports and split counts. PyG may need to download HGB data; official test labels are not trusted. Smoke checks plumbing only, not performance. Full screen uses 3 seeds and 8 validation hyperparameter trials per mode (120 trainings total). Stop after DBLP before expanding if errors or no signal. Results under results/g05/DBLP/screen: performance.csv, harm.csv, reversals.csv, trials.csv, meta.json, split.npz and per-run prediction npz. Do not overwrite results; no test-driven hyperparameter selection. The diagnostic backbones are not official RGCN/SimpleHGN/SeHGNN reproductions; later gate required. Source-reviewed, not yet run on real data.

## Offline DBLP
DBLP.zip is bundled under data/offline/ from the pinned HVP-HGCL HGB mirror (see data/offline/README.md). The DBLP loader automatically verifies and extracts the five required raw files, without Google Drive. Existing conflicting raw files are not overwritten. Run `python scripts/g05_screen.py --dataset DBLP --inspect` after pulling. This mirror has not been byte-compared with the original Google archive; check the graph manifest and trusted labels before training.
