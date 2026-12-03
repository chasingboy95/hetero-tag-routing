import warnings

warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.jit.script.*"
)

import argparse
import copy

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--emb_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--knn_k", type=int, default=10)
    parser.add_argument("--keep_ratio", type=float, default=0.5)
    parser.add_argument("--min_sim", type=float, default=0.75)
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--use_tag", action="store_true")
    parser.add_argument("--no_pbar", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, num_classes, train_masks, val_masks, test_masks = load_graph_dataset(
        args.dataset,
        data_dir=args.data_dir,
        num_splits=args.num_splits,
        use_tag=args.use_tag,
    )
    data = data.to(device)
    data.x = torch.load(args.emb_path, map_location=device, weights_only=False)
    train_masks = train_masks.to(device)
    val_masks = val_masks.to(device)
    test_masks = test_masks.to(device)

    effective_k = min(args.knn_k, max(1, data.num_nodes - 1))
    sem_edges, _ = build_semantic_knn_graph(
        data.x, k=effective_k, min_sim=args.min_sim, keep_ratio=args.keep_ratio
    )
    adj_orig = build_norm_adj(data.edge_index, data.num_nodes)
    adj_sem = build_norm_adj(sem_edges, data.num_nodes)
    graph_inputs = {"adj_orig": adj_orig, "adj_sem": adj_sem}

    num_actual_splits = train_masks.size(1)
    accs = []
    gate_list = []

    print(
        f"\n=== SemanticRouted (L={args.num_layers}): {args.dataset} "
        f"(Nodes: {data.num_nodes}, Splits: {num_actual_splits}) ==="
    )

    with tqdm(
        total=num_actual_splits,
        desc=f"[Ours-L{args.num_layers}:{args.dataset}]",
        unit="split",
        disable=args.no_pbar,
    ) as pbar:
        for split in range(num_actual_splits):
            set_seed(42 + split)
            model = SemanticRoutedGNN(
                data.x.size(1),
                args.hidden_dim,
                num_classes,
                num_layers=args.num_layers,
            ).to(device)
            acc = train_and_eval(
                model,
                data,
                graph_inputs,
                train_masks[:, split],
                val_masks[:, split],
                test_masks[:, split],
                epochs=args.epochs,
                show_epoch_pbar=not args.no_pbar,
                pbar_desc=f"  └─ split {split + 1}/{num_actual_splits}",
            )
            accs.append(acc)
            if getattr(model, "last_gate_mean", None):
                gate_list.append(model.last_gate_mean)
            pbar.set_postfix_str(f"acc={acc * 100:.2f}%")
            pbar.update(1)

    mean_acc = np.mean(accs) * 100
    std_acc = np.std(accs) * 100
    print(f"SemanticRouted (L={args.num_layers}) | {mean_acc:6.2f}% ± {std_acc:4.2f}%")
    if gate_list:
        avg_g = np.mean(gate_list, axis=0).round(3).tolist()
        print(f"[Mean Routing Gates (Self, Orig_LP, Orig_HP, Sem_LP)] {avg_g}")


if __name__ == "__main__":
    main()
