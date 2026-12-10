"""Single-graph validation pilot for a directed, degree-matched HeteroSBM-2R."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from g05_screen import Diagnostic, split_labels, train, write_csv
from run_relation_audit import TypedAttention

N_CLASSES = 4
N_PER_GROUP_CLASS = 150
IN_DEGREE = 8
CONDITIONS = ("no_conflict", "planted_conflict", "global_matched")
CANDIDATES = {"Full": (0, 1), "R1": (0,), "R2": (1,)}


def class_slots(y, groups, relation, condition, rng):
    slots = np.empty((len(y), IN_DEGREE), dtype=np.int64)
    per_cell = N_PER_GROUP_CLASS * IN_DEGREE
    for label in range(N_CLASSES):
        for group in (0, 1):
            ids = np.flatnonzero((y == label) & (groups == group))
            counts = np.full(N_CLASSES, 60)
            counts[label] = 1020  # 85% homophily.
            if condition != "no_conflict" and group != relation:
                counts[:] = 6
                counts[label] = 102
                counts[(label + 1) % N_CLASSES] = 1086  # gamma = 0.9.
            assert counts.sum() == per_cell and len(ids) == N_PER_GROUP_CLASS
            slots[ids] = rng.permutation(np.repeat(np.arange(N_CLASSES), counts)).reshape(-1, IN_DEGREE)
        if condition == "global_matched":
            ids = np.flatnonzero(y == label)
            permuted = rng.permutation(slots[ids].ravel())
            slots[ids] = permuted.reshape(-1, IN_DEGREE)
    return slots


def draw_edges(y, slots, rng):
    pools = [np.flatnonzero(y == c) for c in range(N_CLASSES)]
    sources = np.empty_like(slots)
    for target, requested in enumerate(slots):
        for label in np.unique(requested):
            pool = pools[label]
            if y[target] == label:
                pool = pool[pool != target]
            positions = requested == label
            sources[target, positions] = rng.choice(pool, int(positions.sum()), replace=False)
    destination = np.repeat(np.arange(len(y)), IN_DEGREE)
    return np.stack((destination, sources.ravel()))


def transition_counts(edges, y, groups):
    dst, src = edges
    n = len(y)
    assert edges.shape == (2, n * IN_DEGREE)
    assert np.all(np.bincount(dst, minlength=n) == IN_DEGREE)
    assert np.all(dst != src) and np.unique(dst * n + src).size == len(src)
    counts = np.zeros((2, N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(counts, (groups[dst], y[dst], y[src]), 1)
    return counts


def generate(seed, mu):
    y = np.repeat(np.arange(N_CLASSES), 2 * N_PER_GROUP_CLASS)
    groups = np.tile(np.repeat(np.arange(2), N_PER_GROUP_CLASS), N_CLASSES)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    y, groups = y[order], groups[order]
    x = rng.normal(size=(len(y), 32)).astype(np.float32)
    x[np.arange(len(x)), y] += mu
    inputs, all_counts = {}, {}
    for condition in CONDITIONS:
        edges, counts = [], []
        for relation in (0, 1):
            rng = np.random.default_rng(np.random.SeedSequence([seed, relation, 17]))
            slots = class_slots(y, groups, relation, condition, rng)
            relation_edges = draw_edges(y, slots, rng)
            edges.append(relation_edges)
            counts.append(transition_counts(relation_edges, y, groups))
        inputs[condition], all_counts[condition] = edges, np.stack(counts)
    # Axes are relation, diagnostic group, target class, and source class.
    planted = all_counts["planted_conflict"].sum(axis=1)
    matched = all_counts["global_matched"].sum(axis=1)
    assert np.array_equal(planted, matched)
    assert np.all(np.trace(planted, axis1=-1, axis2=-2) / (len(y) * IN_DEGREE) == 0.4675)
    return x, y, groups, inputs, all_counts


def make_graph(x, y, edges, split, device):
    tensors = []
    for edge in edges:
        index = torch.from_numpy(edge).to(device)
        weight = torch.full((index.shape[1],), 1 / IN_DEGREE, device=device)
        tensors.append(torch.sparse_coo_tensor(index, weight, (len(y), len(y))).coalesce())
    return ({"node": torch.from_numpy(x).to(device)}, {"node": x.shape[1]}, tensors, [[0], [1]],
            torch.arange(len(y), device=device), torch.from_numpy(y).to(device),
            split, N_CLASSES, np.ones((2, len(y)), dtype=bool), {"dataset": "HeteroSBM-2R"})


def evaluate_val(model, graph, groups, condition, epoch, best_macro):
    xs, _, _, _, idx, labels, (_, val, _), _, _, _ = graph
    rows = []
    masks = CANDIDATES if condition != "features_only" else {"Full": (0, 1)}
    summary = []
    with torch.inference_mode():
        for name, mask in masks.items():
            output = model(xs, idx, mask)
            correct = (output.argmax(-1) == labels).cpu().numpy()[val]
            counts = {}
            for group_name, subset in (("All", np.ones(len(val), dtype=bool)),
                                       ("A", groups[val] == 0), ("B", groups[val] == 1)):
                counts[group_name] = correct[subset].mean()
                rows.append(dict(condition=condition, candidate=name, group=group_name, n=int(subset.sum()),
                                 accuracy=float(counts[group_name]), selected_epoch=epoch, full_val_macro=best_macro))
            summary.append(f"{name} All={counts['All']:.2%} A={counts['A']:.2%} B={counts['B']:.2%}")
    print(f"{condition}: " + " | ".join(summary), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph-seed", type=int, default=41001)
    p.add_argument("--split-seed", type=int, default=2027)
    p.add_argument("--train-seed", type=int, default=42)
    p.add_argument("--mu", type=float, default=1.15)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/heterosbm_2r_pilot"))
    a = p.parse_args()
    if not np.isfinite(a.mu) or a.mu < 0:
        p.error("--mu must be finite and nonnegative")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(a.device)
    x, y, groups, inputs, counts = generate(a.graph_seed, a.mu)
    split = split_labels(y * 2 + groups, np.ones(len(y), dtype=bool), a.split_seed)
    print("Global class-transition matrices match exactly; planted and matched homophily = 46.75%; in-degree = 8.", flush=True)
    rows = []
    for condition in ("features_only", *CONDITIONS):
        graph = make_graph(x, y, inputs[condition if condition != "features_only" else "no_conflict"], split, device)
        is_mlp = condition == "features_only"
        model, macro, epoch = train(graph, "mlp" if is_mlp else "typed_attention", not is_mlp,
                                    a.train_seed, 64, .005, .3, 150, 25,
                                    model_factory=Diagnostic if is_mlp else TypedAttention)
        rows.extend(evaluate_val(model, graph, groups, condition, epoch, macro))
    a.out.mkdir(parents=True, exist_ok=False)
    write_csv(a.out / "validation_accuracy.csv", rows)
    meta = dict(graph_seed=a.graph_seed, split_seed=a.split_seed, train_seed=a.train_seed,
                feature_mu=a.mu, split_sizes=list(map(len, split)), device=str(device),
                torch=str(torch.__version__), numpy=np.__version__, width=64, lr=.005,
                dropout=.3, epochs=150, patience=25,
                counts_axis=["relation", "receiver_group", "receiver_class", "sender_class"],
                transition_counts={name: matrix.tolist() for name, matrix in counts.items()})
    (a.out / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
