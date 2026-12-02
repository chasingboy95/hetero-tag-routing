import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json

import numpy as np
import torch
from huggingface_hub import hf_hub_download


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

    train_masks[:, 0] = train_mask_1d.bool().cpu()
    val_masks[:, 0] = val_mask_1d.bool().cpu()
    test_masks[:, 0] = test_mask_1d.bool().cpu()

    n_tr = int(train_masks[:, 0].sum().item())
    n_va = int(val_masks[:, 0].sum().item())

    for s in range(1, num_splits):
        rng = np.random.default_rng(seed + s)
        perm = torch.from_numpy(rng.permutation(num_nodes))
        train_masks[perm[:n_tr], s] = True
        val_masks[perm[n_tr : n_tr + n_va], s] = True
        test_masks[perm[n_tr + n_va :], s] = True

    return train_masks, val_masks, test_masks


def prepare_dataset(name: str, repo_id: str, raw_text_dir: str, tag_dir: str):
    pt_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{name}/processed_data.pt",
        repo_type="dataset",
    )
    d = torch.load(pt_path, map_location="cpu", weights_only=False)

    raw_texts = [str(t) for t in d.raw_texts]
    num_nodes = int(d.num_nodes)
    assert len(raw_texts) == num_nodes, (
        f"{name}: len(raw_texts)={len(raw_texts)} != num_nodes={num_nodes}"
    )

    os.makedirs(raw_text_dir, exist_ok=True)
    text_out = os.path.join(raw_text_dir, f"{name}_texts.json")
    with open(text_out, "w", encoding="utf-8") as f:
        json.dump(raw_texts, f, ensure_ascii=False, indent=2)

    train_masks, val_masks, test_masks = make_10_splits(
        d.train_mask, d.val_mask, d.test_mask, num_nodes=num_nodes, num_splits=10
    )

    os.makedirs(tag_dir, exist_ok=True)
    graph_out = os.path.join(tag_dir, f"{name}.pt")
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
        f"[{name}] nodes={num_nodes}, edges={d.edge_index.size(1)}, "
        f"classes={int(d.num_classes)} -> {text_out} & {graph_out}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Download TAG WebKB datasets (Cornell/Texas/Wisconsin) with raw webpage texts."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cornell", "texas", "wisconsin"],
        choices=["cornell", "texas", "wisconsin"],
    )
    parser.add_argument("--repo_id", type=str, default="Heinz217/GraspLLM-Datasets")
    parser.add_argument("--raw_text_dir", type=str, default="data/raw_texts")
    parser.add_argument("--tag_dir", type=str, default="data/tag_webkb")
    args = parser.parse_args()

    for name in args.datasets:
        prepare_dataset(name, args.repo_id, args.raw_text_dir, args.tag_dir)


if __name__ == "__main__":
    main()
