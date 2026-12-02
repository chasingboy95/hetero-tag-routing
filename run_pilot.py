import warnings

warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.jit.script.*"
)

import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F

torch.sparse.check_sparse_tensor_invariants.disable()

from tqdm import tqdm

from src.datasets import load_graph_dataset
from src.models import (
    ACMGCN,
    FAGCN,
    GCN,
    GPRGNN,
    H2GCN,
    MLP,
    NaiveNeighborConcatMLP,
    Polynormer,
    SemanticRoutedGNN,
)
from src.utils import (
    build_norm_adj,
    build_semantic_knn_graph,
    compute_edge_homophily,
    semantic_route_edges,
    set_seed,
)


def train_and_eval(
    model,
    data,
    graph_inputs,
    train_mask,
    val_mask,
    test_mask,
    epochs=300,
    lr=0.01,
    show_epoch_pbar=False,
    pbar_desc=None,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val, best_state = -1.0, None

    epoch_iter = tqdm(
        range(epochs),
        desc=pbar_desc or "Train",
        leave=False,
        disable=not show_epoch_pbar,
        mininterval=0.2,
    )
    for epoch in epoch_iter:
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
        # 每 20 个 epoch 更新一次 postfix，减少开销
        if show_epoch_pbar and (epoch % 20 == 0 or epoch == epochs - 1):
            epoch_iter.set_postfix(
                loss=f"{loss.item():.3f}", best_val=f"{best_val * 100:.1f}%"
            )
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, **graph_inputs).argmax(dim=-1)
        test_acc = (pred[test_mask] == data.y[test_mask]).float().mean().item()
    return test_acc


def run_one_dataset(name, args, device):
    use_tag = args.use_tag or (
        args.emb_path is not None and name in ["Cornell", "Texas", "Wisconsin"]
    )
    data, num_classes, train_masks, val_masks, test_masks = load_graph_dataset(
        name, data_dir=args.data_dir, num_splits=args.num_splits, use_tag=use_tag
    )
    data = data.to(device)
    if args.emb_path:
        emb = torch.load(args.emb_path, map_location=device, weights_only=True)
        expected_nodes = data.y.size(0)
        if emb.size(0) != expected_nodes:
            raise ValueError(
                f"Embedding node count ({emb.size(0)}) does not match dataset '{name}' "
                f"node count ({expected_nodes}). Check --dataset / --emb_path."
            )
        data.x = emb
        print(
            f"[Feature] Replaced data.x with {args.emb_path}, shape={tuple(data.x.shape)}"
        )
    train_masks = train_masks.to(device)
    val_masks = val_masks.to(device)
    test_masks = test_masks.to(device)

    effective_k = min(args.knn_k, max(1, data.num_nodes - 1))
    h_orig = compute_edge_homophily(data.edge_index, data.y)
    sem_edges, _ = build_semantic_knn_graph(
        data.x, k=effective_k, min_sim=args.min_sim, keep_ratio=args.keep_ratio
    )
    h_sem = compute_edge_homophily(sem_edges, data.y)
    homo_edges, hetero_edges, _ = semantic_route_edges(
        data.edge_index, data.x, threshold=args.route_thresh
    )
    h_routed_homo = compute_edge_homophily(homo_edges, data.y)
    h_routed_hetero = compute_edge_homophily(hetero_edges, data.y)

    print(
        f"\n=== Dataset: {name} (Nodes: {data.num_nodes}, Classes: {num_classes}, Splits: {train_masks.size(1)}) ==="
    )
    print(f"[Homophily] Original Graph : {h_orig:.4f}")
    print(
        f"[Homophily] Semantic k-NN  : {h_sem:.4f}  (Delta: {h_sem - h_orig:+.4f}, k={effective_k})"
    )
    print(
        f"[Homophily] Routed A_homo  : {h_routed_homo:.4f}  (Edges: {homo_edges.size(1)})"
    )
    print(
        f"[Homophily] Routed A_hetero: {h_routed_hetero:.4f}  (Edges: {hetero_edges.size(1)})\n"
    )

    adj_orig = build_norm_adj(data.edge_index, data.num_nodes).to(device)
    adj_sem = build_norm_adj(sem_edges, data.num_nodes).to(device)

    graph_inputs = {
        "adj_orig": adj_orig,
        "adj_sem": adj_sem,
    }

    h_dim = args.hidden_dim
    model_builders = {
        "MLP (Self-Only)": lambda: MLP(data.x.size(1), h_dim, num_classes),
        "Naive-1hop-Concat": lambda: NaiveNeighborConcatMLP(
            data.x.size(1), h_dim, num_classes
        ),
        "GCN (Orig)": lambda: GCN(data.x.size(1), h_dim, num_classes),
        "GPR-GNN (Orig)": lambda: GPRGNN(data.x.size(1), h_dim, num_classes),
        "H2GCN (Orig)": lambda: H2GCN(data.x.size(1), h_dim, num_classes),
        "FAGCN (Orig)": lambda: FAGCN(data.x.size(1), h_dim, num_classes),
        "ACM-GCN (Orig)": lambda: ACMGCN(data.x.size(1), h_dim, num_classes),
        "Polynormer (Orig)": lambda: Polynormer(data.x.size(1), h_dim, num_classes),
        "SemanticRouted (Ours)": lambda: SemanticRoutedGNN(
            data.x.size(1), h_dim, num_classes
        ),
    }

    results = {m_name: [] for m_name in model_builders}
    num_actual_splits = train_masks.size(1)
    results = {m_name: [] for m_name in model_builders}
    num_actual_splits = train_masks.size(1)
    total_runs = num_actual_splits * len(model_builders)
    show_epoch_pbar = args.epoch_pbar or (data.num_nodes >= 5000)

    with tqdm(
        total=total_runs,
        desc=f"[{name}]",
        unit="run",
        disable=args.no_pbar,
    ) as pbar:
        for split in range(num_actual_splits):
            tr = train_masks[:, split]
            va = val_masks[:, split]
            te = test_masks[:, split]
            for m_name, builder in model_builders.items():
                pbar.set_postfix_str(
                    f"split={split + 1}/{num_actual_splits} | {m_name}"
                )
                set_seed(42 + split)
                model = builder().to(device)
                acc = train_and_eval(
                    model,
                    data,
                    graph_inputs,
                    tr,
                    va,
                    te,
                    epochs=args.epochs,
                    show_epoch_pbar=show_epoch_pbar and not args.no_pbar,
                    pbar_desc=f"  └─ {m_name} (split {split + 1})",
                )
                results[m_name].append(acc)
                pbar.set_postfix_str(
                    f"split={split + 1}/{num_actual_splits} | {m_name}={acc * 100:.2f}%"
                )
                pbar.update(1)

                if (
                    m_name == "SemanticRouted (Ours)"
                    and split == num_actual_splits - 1
                    and model.last_gate_mean
                ):
                    g = [round(v, 3) for v in model.last_gate_mean]
                    tqdm.write(f"[Mean Routing Gates (Self, Orig_LP, Orig_HP, Sem_LP)] {g}")

    print(f"{'Model':<24} | {'Test Acc (Mean ± Std)':<22}")
    print("-" * 50)
    for m_name, accs in results.items():
        mean_acc = np.mean(accs) * 100
        std_acc = np.std(accs) * 100
        print(f"{m_name:<24} | {mean_acc:6.2f}% ± {std_acc:4.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="Cornell",
        choices=[
            "Amazon-Ratings",
            "Amazon-HeTGB",
            "Roman-Empire",
            "Cornell",
            "Texas",
            "Wisconsin",
            "WebKB",
            "History",
            "Children",
        ],
    )
    parser.add_argument("--data_dir", type=str, default="../pilot_heterophily_tta/data")
    parser.add_argument("--knn_k", type=int, default=5)
    parser.add_argument("--route_thresh", type=float, default=0.2)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--emb_path", type=str, default=None)
    parser.add_argument("--use_tag", action="store_true")
    parser.add_argument("--min_sim", type=float, default=0.75)
    parser.add_argument("--keep_ratio", type=float, default=0.5)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument(
        "--epoch_pbar", action="store_true", help="强制显示每个模型的 epoch 进度条"
    )
    parser.add_argument(
        "--no_pbar", action="store_true", help="禁用进度条（如重定向日志时）"
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = (
        ["Cornell", "Texas", "Wisconsin"] if args.dataset == "WebKB" else [args.dataset]
    )
    for name in targets:
        run_one_dataset(name, args, device)


if __name__ == "__main__":
    main()
