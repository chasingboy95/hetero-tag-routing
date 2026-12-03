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
from src.models import SemanticRoutedGNN
from src.utils import (
    build_norm_adj,
    build_semantic_knn_graph,
    compute_edge_homophily,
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


def run_ablation_one(name, args, device):
    use_tag = args.use_tag or (
        args.emb_path is not None and name in ["Cornell", "Texas", "Wisconsin"]
    )
    data, num_classes, train_masks, val_masks, test_masks = load_graph_dataset(
        name, data_dir=args.data_dir, num_splits=args.num_splits, use_tag=use_tag
    )
    data = data.to(device)
    if args.emb_path:
        emb = torch.load(args.emb_path, map_location=device, weights_only=False)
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
    sem_edges, _ = build_semantic_knn_graph(
        data.x, k=effective_k, min_sim=args.min_sim, keep_ratio=args.keep_ratio
    )
    h_sem = compute_edge_homophily(sem_edges, data.y)

    adj_orig = build_norm_adj(data.edge_index, data.num_nodes)
    adj_sem = build_norm_adj(sem_edges, data.num_nodes)
    graph_inputs = {
        "adj_orig": adj_orig,
        "adj_sem": adj_sem,
    }

    h_dim = args.hidden_dim
    variants = {
        "1. Self-Only": lambda: SemanticRoutedGNN(
            data.x.size(1), h_dim, num_classes, use_orig=False, use_sem=False
        ),
        "2. Self + Orig": lambda: SemanticRoutedGNN(
            data.x.size(1), h_dim, num_classes, use_orig=True, use_sem=False
        ),
        "3. Self + Sem": lambda: SemanticRoutedGNN(
            data.x.size(1), h_dim, num_classes, use_orig=False, use_sem=True
        ),
        "4. Self + Orig + Sem (Full)": lambda: SemanticRoutedGNN(
            data.x.size(1), h_dim, num_classes, use_orig=True, use_sem=True
        ),
    }

    results = {v_name: [] for v_name in variants}
    num_actual_splits = train_masks.size(1)
    total_runs = num_actual_splits * len(variants)
    show_epoch_pbar = args.epoch_pbar or (data.num_nodes >= 5000)

    tag_label = " [TAG]" if use_tag else ""
    print(
        f"\n=== Ablation: {name}{tag_label} (Nodes: {data.num_nodes}, Splits: {num_actual_splits}, "
        f"k={effective_k}, keep_ratio={args.keep_ratio}, SemEdges={sem_edges.size(1)}, SemH={h_sem:.4f}) ==="
    )

    with tqdm(
        total=total_runs,
        desc=f"[Ablation:{name}]",
        unit="run",
        disable=args.no_pbar,
    ) as pbar:
        for split in range(num_actual_splits):
            tr = train_masks[:, split]
            va = val_masks[:, split]
            te = test_masks[:, split]
            for v_name, builder in variants.items():
                pbar.set_postfix_str(
                    f"split={split + 1}/{num_actual_splits} | {v_name}"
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
                    pbar_desc=f"  └─ {v_name} (split {split + 1})",
                )
                results[v_name].append(acc)
                pbar.set_postfix_str(
                    f"split={split + 1}/{num_actual_splits} | {v_name}={acc * 100:.2f}%"
                )
                pbar.update(1)

                if (
                    v_name == "4. Self + Orig + Sem (Full)"
                    and split == num_actual_splits - 1
                    and getattr(model, "last_gate_mean", None)
                ):
                    g = [round(v, 3) for v in model.last_gate_mean]
                    tqdm.write(
                        f"[Mean Routing Gates (Self, Orig_LP, Orig_HP, Sem_LP)] {g}"
                    )

    full_mean = np.mean(results["4. Self + Orig + Sem (Full)"]) * 100
    print(f"{'Variant':<28} | {'Test Acc (Mean ± Std)':<22} | {'vs Full':<8}")
    print("-" * 65)
    for v_name, accs in results.items():
        mean_acc = np.mean(accs) * 100
        std_acc = np.std(accs) * 100
        diff = mean_acc - full_mean
        print(
            f"{v_name:<28} | {mean_acc:6.2f}% ± {std_acc:4.2f}%       | {diff:+6.2f}%"
        )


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
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--knn_k", type=int, default=10)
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
        run_ablation_one(name, args, device)


if __name__ == "__main__":
    main()
