import warnings

warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.jit.script.*"
)

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

torch.sparse.check_sparse_tensor_invariants.disable()

from src.datasets import load_graph_dataset
from src.models import SemanticRoutedGNN
from src.utils import build_norm_adj, build_semantic_knn_graph, set_seed


def train_and_eval(
    model,
    data,
    graph_inputs,
    train_mask,
    val_mask,
    test_mask,
    epochs=300,
    lr=0.01,
    return_model=False,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val, best_state = -1.0, None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, **graph_inputs)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(data.x, **graph_inputs).argmax(dim=-1)
            val_acc = (pred[val_mask] == data.y[val_mask]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, **graph_inputs).argmax(dim=-1)
        test_acc = (pred[test_mask] == data.y[test_mask]).float().mean().item()
    return (test_acc, model) if return_model else test_acc


def run_sensitivity(
    data, num_classes, train_masks, val_masks, test_masks, adj_orig, args, device
):
    print("\n" + "=" * 65)
    print(f"[1/3] Hyperparameter Sensitivity ({args.dataset}, {args.num_splits}-split)")
    print("=" * 65)
    num_splits = min(args.num_splits, train_masks.size(1))
    results = {"knn_k": {}, "keep_ratio": {}, "num_layers": {}}

    def eval_config(knn_k, keep_ratio, num_layers, cached_adj_sem=None):
        if cached_adj_sem is None:
            eff_k = min(knn_k, max(1, data.num_nodes - 1))
            sem_edges, _ = build_semantic_knn_graph(
                data.x, k=eff_k, min_sim=args.min_sim, keep_ratio=keep_ratio
            )
            adj_sem = build_norm_adj(sem_edges, data.num_nodes)
        else:
            adj_sem = cached_adj_sem

        graph_inputs = {"adj_orig": adj_orig, "adj_sem": adj_sem}
        accs = []
        for s in range(num_splits):
            set_seed(42 + s)
            model = SemanticRoutedGNN(
                data.x.size(1),
                args.hidden_dim,
                num_classes,
                num_layers=num_layers,
            ).to(device)
            acc = train_and_eval(
                model,
                data,
                graph_inputs,
                train_masks[:, s],
                val_masks[:, s],
                test_masks[:, s],
                epochs=args.epochs,
            )
            accs.append(acc * 100.0)
        return float(np.mean(accs)), float(np.std(accs))

    # 1. Scan knn_k
    for k in tqdm([5, 10, 15, 20], desc="Scan knn_k"):
        m, sd = eval_config(k, 0.5, 2)
        results["knn_k"][str(k)] = {"mean": round(m, 2), "std": round(sd, 2)}
        tqdm.write(f"  knn_k={k:<2d} (keep=0.5, L=2) -> {m:6.2f}% ± {sd:4.2f}%")

    # 2. Scan keep_ratio
    for kr in tqdm([0.25, 0.5, 0.75, 1.0], desc="Scan keep_ratio"):
        m, sd = eval_config(10, kr, 2)
        results["keep_ratio"][str(kr)] = {"mean": round(m, 2), "std": round(sd, 2)}
        tqdm.write(f"  keep_ratio={kr:<4.2f} (k=10, L=2) -> {m:6.2f}% ± {sd:4.2f}%")

    # 3. Scan num_layers (reuse k=10, keep_ratio=0.5 sem graph)
    eff_k = min(10, max(1, data.num_nodes - 1))
    sem_edges, _ = build_semantic_knn_graph(
        data.x, k=eff_k, min_sim=args.min_sim, keep_ratio=0.5
    )
    adj_sem_default = build_norm_adj(sem_edges, data.num_nodes)
    for nl in tqdm([1, 2, 3, 4], desc="Scan num_layers"):
        m, sd = eval_config(10, 0.5, nl, cached_adj_sem=adj_sem_default)
        results["num_layers"][str(nl)] = {"mean": round(m, 2), "std": round(sd, 2)}
        tqdm.write(f"  num_layers={nl:<2d} (k=10, keep=0.5) -> {m:6.2f}% ± {sd:4.2f}%")

    return results


def run_efficiency(data, num_classes, train_masks, adj_orig, args, device):
    print("\n" + "=" * 65)
    print(f"[2/3] Efficiency & Memory Profiling ({args.dataset})")
    print("=" * 65)
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    eff_k = min(args.knn_k, max(1, data.num_nodes - 1))
    sem_edges, _ = build_semantic_knn_graph(
        data.x, k=eff_k, min_sim=args.min_sim, keep_ratio=args.keep_ratio
    )
    adj_sem = build_norm_adj(sem_edges, data.num_nodes)
    if is_cuda:
        torch.cuda.synchronize()
    offline_knn_sec = time.perf_counter() - t0

    set_seed(42)
    model = SemanticRoutedGNN(
        data.x.size(1), args.hidden_dim, num_classes, num_layers=2
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    graph_inputs = {"adj_orig": adj_orig, "adj_sem": adj_sem}
    tr = train_masks[:, 0]

    # Warmup
    for _ in range(10):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(data.x, **graph_inputs)[tr], data.y[tr])
        loss.backward()
        optimizer.step()

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t1 = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(data.x, **graph_inputs)[tr], data.y[tr])
        loss.backward()
        optimizer.step()
    if is_cuda:
        torch.cuda.synchronize()
    total_train_sec = time.perf_counter() - t1
    ms_per_epoch = (total_train_sec / args.epochs) * 1000.0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if is_cuda else 0.0
    )

    stats = {
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "params": int(num_params),
        "offline_knn_sec": round(offline_knn_sec, 3),
        "ms_per_epoch": round(ms_per_epoch, 2),
        "total_train_sec_300ep": round(total_train_sec, 2),
        "peak_gpu_mem_mb": round(peak_mem_mb, 1),
    }
    for k, v in stats.items():
        print(f"  {k:<24}: {v}")
    return stats


def run_node_routing_analysis(
    data, num_classes, train_masks, val_masks, test_masks, adj_orig, args, device
):
    print("\n" + "=" * 65)
    print(f"[3/3] Node-Level Routing Interpretability ({args.dataset})")
    print("=" * 65)
    eff_k = min(args.knn_k, max(1, data.num_nodes - 1))
    sem_edges, _ = build_semantic_knn_graph(
        data.x, k=eff_k, min_sim=args.min_sim, keep_ratio=args.keep_ratio
    )
    adj_sem = build_norm_adj(sem_edges, data.num_nodes)
    graph_inputs = {"adj_orig": adj_orig, "adj_sem": adj_sem}

    set_seed(42)
    model = SemanticRoutedGNN(
        data.x.size(1), args.hidden_dim, num_classes, num_layers=2
    ).to(device)
    test_acc, model = train_and_eval(
        model,
        data,
        graph_inputs,
        train_masks[:, 0],
        val_masks[:, 0],
        test_masks[:, 0],
        epochs=args.epochs,
        return_model=True,
    )

    # Extract per-node routing gates averaged across layers
    model.eval()
    with torch.no_grad():
        h = model.enc(data.x)
        layer_gates = []
        for layer in model.layers:
            h, gates = layer(h, adj_orig=adj_orig, adj_sem=adj_sem)
            layer_gates.append(gates)
        node_gates = torch.stack(layer_gates, dim=0).mean(dim=0).cpu().numpy()  # [N, 4]

    # Compute local node homophily on original graph
    row, col = data.edge_index.cpu()
    y_cpu = data.y.cpu()
    same_label = (y_cpu[row] == y_cpu[col]).float()
    deg = torch.zeros(data.num_nodes, dtype=torch.float)
    same_cnt = torch.zeros(data.num_nodes, dtype=torch.float)
    deg.index_add_(0, row, torch.ones_like(same_label))
    same_cnt.index_add_(0, row, same_label)
    valid_deg = deg > 0
    local_h = torch.zeros(data.num_nodes, dtype=torch.float)
    local_h[valid_deg] = same_cnt[valid_deg] / deg[valid_deg]
    local_h = local_h.numpy()

    test_idx = (test_masks[:, 0].cpu() & valid_deg).numpy()
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    labels = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]

    print(f"  Split-0 Test Acc: {test_acc * 100:.2f}%")
    print(
        f"  {'Local Homophily':<16} | {'Count':<7} | {'Self':<7} | {'Orig_LP':<7} | {'Orig_HP':<7} | {'Sem_LP':<7}"
    )
    print("  " + "-" * 63)

    routing_summary = {}
    for (lo, hi), label in zip(bins, labels):
        mask = test_idx & (local_h >= lo) & (local_h < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_g = node_gates[mask].mean(axis=0).tolist()
        routing_summary[label] = {
            "count": cnt,
            "Self": round(mean_g[0], 4),
            "Orig_LP": round(mean_g[1], 4),
            "Orig_HP": round(mean_g[2], 4),
            "Sem_LP": round(mean_g[3], 4),
        }
        print(
            f"  {label:<16} | {cnt:<7d} | {mean_g[0]:7.3f} | {mean_g[1]:7.3f} | {mean_g[2]:7.3f} | {mean_g[3]:7.3f}"
        )
    return routing_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--emb_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--keep_ratio", type=float, default=0.5)
    parser.add_argument("--min_sim", type=float, default=0.75)
    parser.add_argument("--num_splits", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--use_tag", action="store_true")
    parser.add_argument("--out_dir", type=str, default="logs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, num_classes, train_masks, val_masks, test_masks = load_graph_dataset(
        args.dataset,
        data_dir=args.data_dir,
        num_splits=max(10, args.num_splits),
        use_tag=args.use_tag,
    )
    data = data.to(device)
    data.x = torch.load(args.emb_path, map_location=device, weights_only=False)
    train_masks = train_masks.to(device)
    val_masks = val_masks.to(device)
    test_masks = test_masks.to(device)
    adj_orig = build_norm_adj(data.edge_index, data.num_nodes)

    all_out = {
        "dataset": args.dataset,
        "sensitivity": run_sensitivity(
            data,
            num_classes,
            train_masks,
            val_masks,
            test_masks,
            adj_orig,
            args,
            device,
        ),
        "efficiency": run_efficiency(
            data, num_classes, train_masks, adj_orig, args, device
        ),
        "node_routing": run_node_routing_analysis(
            data,
            num_classes,
            train_masks,
            val_masks,
            test_masks,
            adj_orig,
            args,
            device,
        ),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"analysis_{args.dataset}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
