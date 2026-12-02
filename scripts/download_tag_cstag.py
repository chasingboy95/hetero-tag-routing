import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json

import numpy as np
import torch
from huggingface_hub import hf_hub_download


def make_10_splits(
    train_mask_1d: torch.Tensor,
    val_mask_1d: torch.Tensor | None,
    test_mask_1d: torch.Tensor,
    num_nodes: int,
    num_splits: int = 10,
    seed: int = 42,
):
    train_masks = torch.zeros((num_nodes, num_splits), dtype=torch.bool)
    val_masks = torch.zeros((num_nodes, num_splits), dtype=torch.bool)
    test_masks = torch.zeros((num_nodes, num_splits), dtype=torch.bool)

    tr0 = train_mask_1d.bool().cpu()
    te0 = test_mask_1d.bool().cpu()

    if val_mask_1d is not None:
        va0 = val_mask_1d.bool().cpu()
    else:
        rng0 = np.random.default_rng(seed)
        tr_idx = torch.where(tr0)[0].numpy()
        perm_tr = rng0.permutation(tr_idx)
        n_val_from_tr = max(1, int(0.2 * len(tr_idx)))
        va0 = torch.zeros(num_nodes, dtype=torch.bool)
        va0[torch.from_numpy(perm_tr[:n_val_from_tr])] = True
        tr0 = tr0 & (~va0)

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


def prepare_history(raw_text_dir: str, out_dir: str):
    pt_path = hf_hub_download(
        repo_id="Heinz217/GraspLLM-Datasets",
        filename="history/processed_data.pt",
        repo_type="dataset",
    )
    d = torch.load(pt_path, map_location="cpu", weights_only=False)

    raw_texts = [str(t) for t in d.raw_texts]
    num_nodes = int(d.num_nodes)
    assert len(raw_texts) == num_nodes, (
        f"history: len(raw_texts)={len(raw_texts)} != num_nodes={num_nodes}"
    )

    os.makedirs(raw_text_dir, exist_ok=True)
    text_out = os.path.join(raw_text_dir, "history_texts.json")
    with open(text_out, "w", encoding="utf-8") as f:
        json.dump(raw_texts, f, ensure_ascii=False, indent=2)

    val_mask = getattr(d, "val_mask", None)
    train_masks, val_masks, test_masks = make_10_splits(
        d.train_mask, val_mask, d.test_mask, num_nodes=num_nodes, num_splits=10
    )

    os.makedirs(out_dir, exist_ok=True)
    graph_out = os.path.join(out_dir, "history.pt")
    payload = {
        "x": d.x.float().cpu(),
        "edge_index": d.edge_index.long().cpu(),
        "y": d.y.long().cpu(),
        "num_nodes": num_nodes,
        "num_classes": int(d.num_classes),
        "train_mask": train_masks,
        "val_mask": val_masks,
        "test_mask": test_masks,
    }
    torch.save(payload, graph_out)
    print(
        f"[history] nodes={num_nodes}, edges={d.edge_index.size(1)}, "
        f"classes={int(d.num_classes)} -> {text_out} & {graph_out}"
    )


def prepare_children(raw_text_dir: str, out_dir: str):
    pt_path = hf_hub_download(
        repo_id="Graph-COM/Text-Attributed-Graphs",
        filename="bookchild/processed_data.pt",
        repo_type="dataset",
    )
    txt_path = hf_hub_download(
        repo_id="Graph-COM/Text-Attributed-Graphs",
        filename="bookchild/raw_texts.pt",
        repo_type="dataset",
    )
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    texts_obj = torch.load(txt_path, map_location="cpu", weights_only=False)

    raw_texts = [str(t) for t in texts_obj]
    num_nodes = int(d.num_nodes) if hasattr(d, "num_nodes") else int(d.y.size(0))
    assert len(raw_texts) == num_nodes, (
        f"children: len(raw_texts)={len(raw_texts)} != num_nodes={num_nodes}"
    )

    os.makedirs(raw_text_dir, exist_ok=True)
    text_out = os.path.join(raw_text_dir, "children_texts.json")
    with open(text_out, "w", encoding="utf-8") as f:
        json.dump(raw_texts, f, ensure_ascii=False, indent=2)

    if hasattr(d, "x") and d.x is not None:
        x = d.x.float().cpu()
    elif hasattr(d, "node_text_feat") and d.node_text_feat is not None:
        x = d.node_text_feat.float().cpu()
    else:
        sbert_path = hf_hub_download(
            repo_id="Graph-COM/Text-Attributed-Graphs",
            filename="bookchild/sbert_x.pt",
            repo_type="dataset",
        )
        x = torch.load(sbert_path, map_location="cpu", weights_only=False).float().cpu()

    y = d.y.long().cpu()
    num_classes = (
        int(d.num_classes) if hasattr(d, "num_classes") else int(y.max().item() + 1)
    )

    if (
        hasattr(d, "train_mask")
        and d.train_mask is not None
        and hasattr(d, "test_mask")
        and d.test_mask is not None
    ):
        tr = d.train_mask[:, 0] if d.train_mask.dim() == 2 else d.train_mask
        va = (
            (d.val_mask[:, 0] if d.val_mask.dim() == 2 else d.val_mask)
            if hasattr(d, "val_mask") and d.val_mask is not None
            else None
        )
        te = d.test_mask[:, 0] if d.test_mask.dim() == 2 else d.test_mask
    else:
        rng0 = np.random.default_rng(42)
        perm0 = torch.from_numpy(rng0.permutation(num_nodes))
        n_tr, n_va = int(0.6 * num_nodes), int(0.2 * num_nodes)
        tr = torch.zeros(num_nodes, dtype=torch.bool)
        va = torch.zeros(num_nodes, dtype=torch.bool)
        te = torch.zeros(num_nodes, dtype=torch.bool)
        tr[perm0[:n_tr]] = True
        va[perm0[n_tr : n_tr + n_va]] = True
        te[perm0[n_tr + n_va :]] = True

    train_masks, val_masks, test_masks = make_10_splits(
        tr, va, te, num_nodes=num_nodes, num_splits=10
    )

    os.makedirs(out_dir, exist_ok=True)
    graph_out = os.path.join(out_dir, "children.pt")
    payload = {
        "x": x,
        "edge_index": d.edge_index.long().cpu(),
        "y": y,
        "num_nodes": num_nodes,
        "num_classes": num_classes,
        "train_mask": train_masks,
        "val_mask": val_masks,
        "test_mask": test_masks,
    }
    torch.save(payload, graph_out)
    print(
        f"[children] nodes={num_nodes}, edges={d.edge_index.size(1)}, "
        f"classes={num_classes} -> {text_out} & {graph_out}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download CS-TAG datasets (History / Children) with raw texts and aligned graphs."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["history", "children"],
        choices=["history", "children"],
    )
    parser.add_argument("--raw_text_dir", type=str, default="data/raw_texts")
    parser.add_argument("--out_dir", type=str, default="data/tag_cstag")
    args = parser.parse_args()

    for name in args.datasets:
        if name == "history":
            prepare_history(args.raw_text_dir, args.out_dir)
        elif name == "children":
            prepare_children(args.raw_text_dir, args.out_dir)


if __name__ == "__main__":
    main()
