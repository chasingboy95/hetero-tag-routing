"""Lightweight motivation diagnostics; run from the repository root.

Homophily uses unique directed non-self edges with labeled endpoints.
Probes use fixed one-hop text features, not trained SemanticRouted hidden states.
All metrics are fractions (multiply by 100 for percentages).
Oracle coverage is a post-hoc diagnostic, not deployable accuracy.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets import load_graph_dataset
from src.utils import build_norm_adj, build_semantic_knn_graph, set_seed

DATASETS = {
    "Roman-Empire": "roman_empire",
    "Amazon-Ratings": "amazon_ratings",
    "History": "history",
    "Children": "children",
}
CHANNELS = ("ego", "orig_lp", "orig_hp", "sem_lp")


def edge_keys(edges, y, n):
    row, col = edges.long()
    valid = (row != col) & (y[row] >= 0) & (y[col] >= 0)
    return torch.unique(row[valid] * n + col[valid])


def homophily(keys, y, n):
    if not keys.numel():
        return float("nan")
    return (y[keys // n] == y[keys % n]).float().mean().item()


def graph_metrics(orig, sem, y):
    n = y.numel()
    a, b = edge_keys(orig, y, n), edge_keys(sem, y, n)
    new = b[~torch.isin(b, a)]
    ho, hs = homophily(a, y, n), homophily(b, y, n)
    return dict(h_orig=ho, h_sem=hs, delta_h=hs-ho,
                h_new=homophily(new, y, n), edges_orig=a.numel(),
                edges_sem=b.numel(), edges_new=new.numel(),
                new_edge_ratio=new.numel()/b.numel() if b.numel() else float("nan"))


def probe(z, y, tr, va, te, classes, args, seed):
    # Identical initialization and training budget for every channel.
    set_seed(seed)
    model = torch.nn.Linear(z.size(1), classes).to(z.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    ztr, zva, zte = z[tr], z[va], z[te]
    ytr, yva = y[tr], y[va]
    best_val, best_state = -1., None
    for _ in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ztr), ytr)
        loss.backward()
        opt.step()
        with torch.no_grad():
            val = (model(zva).argmax(-1) == yva).float().mean().item()
            if val > best_val:
                best_val = val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        return model(zte).argmax(-1) == y[te]


def complementarity(c):
    acc = c.float().mean(1)
    covered = c.any(0)
    unique = (c & (c.sum(0) == 1)).float().mean(1)
    nonsem = c[:3].any(0)
    rescued = ~nonsem & c[3]
    result = {f"acc_{name}": acc[i].item() for i, name in enumerate(CHANNELS)}
    result.update({f"unique_{name}": unique[i].item() for i, name in enumerate(CHANNELS)})
    result.update(oracle_coverage=covered.float().mean().item(),
                  comp_gain=covered.float().mean().item()-acc.max().item(),
                  nonsem_coverage=nonsem.float().mean().item(),
                  sem_rescue_count=int(rescued.sum()),
                  nonsem_failed_count=int((~nonsem).sum()),
                  sem_rescue_rate=rescued.sum().item()/(~nonsem).sum().item()
                  if (~nonsem).any() else float("nan"),
                  n_test=c.size(1))
    return result


def run_dataset(name, args, device):
    start = time.perf_counter()
    data, classes, train, val, test = load_graph_dataset(
        name, data_dir=args.data_dir, num_splits=args.num_splits,
        use_tag=args.use_tag, cstag_dir=str(Path(args.data_dir)/"tag_cstag"),
        hetgb_dir=str(Path(args.data_dir)/"tag_hetgb"))
    emb = Path(args.emb_dir)/f"{DATASETS[name]}_qwen3_0.6b_task.pt"
    if args.emb_path:
        emb = Path(args.emb_path)
    x = torch.load(emb, map_location=device, weights_only=False).float()
    y = data.y.to(device).long().reshape(-1)
    orig = data.edge_index.to(device).long()
    n = data.num_nodes
    if x.ndim != 2 or x.size(0) != n or y.numel() != n:
        raise ValueError(f"{name}: embedding/graph/label size mismatch: {x.shape}, N={n}")
    if not torch.isfinite(x).all():
        raise ValueError(f"{name}: nonfinite embeddings")
    train, val, test = [m.to(device).bool() for m in (train, val, test)]
    k = min(args.knn_k, n-1)
    # Same graph builder and normalization as run_ours_10split.py.
    # With no persistent semantic-edge cache in main, rebuild once per dataset.
    sem, _ = build_semantic_knn_graph(x, k=k, min_sim=args.min_sim,
                                     keep_ratio=args.keep_ratio)
    gm = graph_metrics(orig, sem, y)
    gm.update(dataset=name, n_nodes=n, knn_k=k, min_sim=args.min_sim,
              keep_ratio=args.keep_ratio, embedding=str(emb))
    print(name, "homophily:", json.dumps(gm), flush=True)
    with torch.no_grad():
        ao = build_norm_adj(orig, n)
        ase = build_norm_adj(sem, n)
        lp = torch.sparse.mm(ao, x)
        views = [x, lp, x-lp, torch.sparse.mm(ase, x)]
        # Fixed row-wise normalization (no fitted statistics, no labels).
        # Default: preserve raw channel magnitudes; optional LayerNorm sensitivity.
        if args.layer_norm:
            views = [F.layer_norm(z, (z.size(1),)) for z in views]
    del ao, ase, orig, sem, data
    rows = []
    for s in range(min(args.num_splits, train.size(1))):
        tr, va, te = [m[:, s] & (y >= 0) for m in (train, val, test)]
        if not all(bool(m.any()) for m in (tr, va, te)):
            raise ValueError(f"{name} split {s}: empty labeled partition")
        if (tr & va).any() or (tr & te).any() or (va & te).any():
            raise ValueError(f"{name} split {s}: overlapping masks")
        c = torch.stack([probe(z, y, tr, va, te, classes, args, args.seed+s)
                         for z in views])
        row = dict(dataset=name, split=s, **complementarity(c))
        rows.append(row)
        print(name, f"split={s}", json.dumps(row), flush=True)
    if not rows:
        raise ValueError(f"{name}: no splits")
    summary = dict(dataset=name, n_splits=len(rows))
    for key in rows[0]:
        if key in ("dataset", "split"):
            continue
        vals = np.asarray([r[key] for r in rows], dtype=float)
        valid = vals[np.isfinite(vals)]
        summary[key] = float(valid.mean()) if len(valid) else float("nan")
        summary[key+"_std"] = float(valid.std()) if len(valid) else float("nan")
    print(name, f"elapsed={time.perf_counter()-start:.2f}s", flush=True)
    return gm, rows, summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--data_dir", default="data")
    p.add_argument("--emb_dir", default="data/embeddings")
    p.add_argument("--emb_path", help="Override embedding path for one dataset")
    p.add_argument("--use_tag", action="store_true")
    p.add_argument("--knn_k", type=int, default=10)
    p.add_argument("--min_sim", type=float, default=0.75)
    p.add_argument("--keep_ratio", type=float, default=0.5)
    p.add_argument("--num_splits", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--layer_norm", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--out_dir", default="logs/motivation")
    args = p.parse_args()
    if min(args.epochs, args.num_splits, args.knn_k) < 1:
        p.error("epochs, num_splits and knn_k must be positive")
    if not 0 < args.keep_ratio <= 1 or not -1 <= args.min_sim <= 1:
        p.error("invalid semantic pruning parameters")
    if args.emb_path and len(args.datasets) != 1:
        p.error("--emb_path requires exactly one dataset")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(json.dumps({**vars(args), "resolved_device": str(device)}, indent=2))
    graphs, splits, summaries = [], [], []
    for name in args.datasets:
        g, r, s = run_dataset(name, args, device)
        graphs.append(g)
        splits.extend(r)
        summaries.append(s)
        write_csv(out/"homophily.csv", graphs)
        write_csv(out/"complementarity_splits.csv", splits)
        write_csv(out/"complementarity_summary.csv", summaries)
    print(f"Saved diagnostics to {out}", flush=True)


if __name__ == "__main__":
    main()
