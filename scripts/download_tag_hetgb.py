import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch_geometric.utils import to_undirected


def make_10_splits(
    train_mask_1d: torch.Tensor,
    val_mask_1d: torch.Tensor,
    test_mask_1d: torch.Tensor,
    num_nodes: int,
    num_splits: int = 10,
    seed: int = 42,
):
    train_masks = torch.zeros((num_nodes, num_splits), dtype=torch.bool)
    val_masks = torch.zeros((num_nodes, num_splits), dtype=torch.bool)
    test_masks = torch.zeros((num_nodes, num_splits), dtype=torch.bool)

    tr0 = train_mask_1d.bool().cpu()
    va0 = val_mask_1d.bool().cpu()
    te0 = test_mask_1d.bool().cpu()

    train_masks[:, 0] = tr0
    val_masks[:, 0] = va0
    test_masks[:, 0] = te0

    n_tr = int(tr0.sum().item())
    n_va = int(va0.sum().item())

    for s in range(1, num_splits):
        rng = np.random.default_rng(seed + s)
        perm = torch.from_numpy(rng.permutation(num_nodes))
        train_masks[perm[:n_tr], s] = True
        val_masks[perm[n_tr : n_tr + n_va], s] = True
        test_masks[perm[n_tr + n_va :], s] = True

    return train_masks, val_masks, test_masks


def _extract_split0(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(arr)
    if t.dim() == 2:
        if t.size(0) == 10 and t.size(1) != 10:
            t = t[0]
        else:
            t = t[:, 0]
    return t.bool().cpu()


def prepare_hetgb(name: str, repo_id: str, raw_text_dir: str, out_dir: str):
    file_map = {
        "amazon": "Amazon.npz",
        "actor": "Actor.npz",
    }
    npz_path = hf_hub_download(
        repo_id=repo_id,
        filename=file_map[name],
        repo_type="dataset",
    )
    d = np.load(npz_path, allow_pickle=True)

    raw_texts = [str(t) for t in d["node_texts"]]
    y = torch.from_numpy(d["node_labels"]).long().cpu()
    num_nodes = int(y.size(0))
    assert len(raw_texts) == num_nodes, (
        f"{name}: len(node_texts)={len(raw_texts)} != num_nodes={num_nodes}"
    )

    os.makedirs(raw_text_dir, exist_ok=True)
    text_out = os.path.join(raw_text_dir, f"{name}_texts.json")
    with open(text_out, "w", encoding="utf-8") as f:
        json.dump(raw_texts, f, ensure_ascii=False, indent=2)

    if name == "amazon":
        alias_path = os.path.join(raw_text_dir, "amazon_ratings_texts.json")
        if os.path.lexists(alias_path):
            os.remove(alias_path)
        os.symlink("amazon_texts.json", alias_path)

    edges = torch.from_numpy(d["edges"]).long()
    if edges.dim() == 2 and edges.size(0) != 2 and edges.size(1) == 2:
        edges = edges.t()
    edge_index = to_undirected(edges, num_nodes=num_nodes).cpu()

    x = torch.from_numpy(d["node_features"]).float().cpu()
    num_classes = int(y.max().item() + 1)

    tr0 = _extract_split0(d["train_masks"])
    va0 = _extract_split0(d["val_masks"])
    te0 = _extract_split0(d["test_masks"])

    if d["train_masks"].ndim == 2 and (
        d["train_masks"].shape[0] == 10 or d["train_masks"].shape[1] == 10
    ):
        tr_t = torch.from_numpy(d["train_masks"]).bool().cpu()
        va_t = torch.from_numpy(d["val_masks"]).bool().cpu()
        te_t = torch.from_numpy(d["test_masks"]).bool().cpu()
        if tr_t.size(0) == 10 and tr_t.size(1) == num_nodes:
            tr_t, va_t, te_t = tr_t.t(), va_t.t(), te_t.t()
        train_masks, val_masks, test_masks = tr_t, va_t, te_t
    else:
        train_masks, val_masks, test_masks = make_10_splits(
            tr0, va0, te0, num_nodes=num_nodes, num_splits=10
        )

    os.makedirs(out_dir, exist_ok=True)
    graph_out = os.path.join(out_dir, f"{name}.pt")
    payload = {
        "x": x,
        "edge_index": edge_index,
        "y": y,
        "num_nodes": num_nodes,
        "num_classes": num_classes,
        "train_mask": train_masks,
        "val_mask": val_masks,
        "test_mask": test_masks,
    }
    torch.save(payload, graph_out)
    print(
        f"[{name}] nodes={num_nodes}, edges={edge_index.size(1)}, "
        f"classes={num_classes}, x_shape={tuple(x.shape)} -> {text_out} & {graph_out}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download HeTGB datasets (Amazon / Actor) with raw texts and aligned graphs."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["amazon"],
        choices=["amazon", "actor"],
    )
    parser.add_argument("--repo_id", type=str, default="jinxi0219/HeTGB")
    parser.add_argument("--raw_text_dir", type=str, default="data/raw_texts")
    parser.add_argument("--out_dir", type=str, default="data/tag_hetgb")
    args = parser.parse_args()

    for name in args.datasets:
        prepare_hetgb(name, args.repo_id, args.raw_text_dir, args.out_dir)


if __name__ == "__main__":
    main()
