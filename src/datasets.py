import os

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import HeterophilousGraphDataset, WebKB


def _ensure_2d_mask(mask, num_nodes, num_splits=10, seed=42):
    """
    将 1D 或 2D 掩码统一为 [num_nodes, num_splits] 的布尔张量。
    部分 PyG 版本中的 WebKB 掩码可能是 [N, 10] 或 [N, 3]，也可能是 1D [N]。
    """
    if mask.dim() == 2:
        return mask.bool()

    rng = np.random.default_rng(seed)
    out = torch.zeros((num_nodes, num_splits), dtype=torch.bool, device=mask.device)
    indices = np.arange(num_nodes)
    for s in range(num_splits):
        perm = rng.permutation(indices)
        n_tr = int(0.6 * num_nodes)
        out[perm[:n_tr], s] = True
    return out


def _load_tag_pt(pt_path, hint_cmd, num_splits=10):
    if not os.path.exists(pt_path):
        raise FileNotFoundError(
            f"TAG dataset file not found: {pt_path}. Run `{hint_cmd}` first."
        )
    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    data = Data(
        x=payload["x"],
        edge_index=payload["edge_index"],
        y=payload["y"],
        num_nodes=int(payload["num_nodes"]),
    )
    num_classes = int(payload["num_classes"])
    k = payload["train_mask"].size(1)
    splits = min(num_splits, k)
    train_masks = payload["train_mask"][:, :splits].bool()
    val_masks = payload["val_mask"][:, :splits].bool()
    test_masks = payload["test_mask"][:, :splits].bool()
    return data, num_classes, train_masks, val_masks, test_masks


def load_graph_dataset(
    name,
    data_dir="../pilot_heterophily_tta/data",
    num_splits=10,
    use_tag=False,
    tag_dir="data/tag_webkb",
    cstag_dir="data/tag_cstag",
    hetgb_dir="data/tag_hetgb",
):
    """
    统一加载异配图数据集，返回 (data, num_classes, train_masks, val_masks, test_masks)。
    支持: Amazon-Ratings, Roman-Empire, Cornell, Texas, Wisconsin, History, Children, Amazon-HeTGB
    以及带原始文本对齐的 TAG 版本 (use_tag=True 或 *-TAG)。
    """
    webkb_map = {
        "Cornell": "cornell",
        "Texas": "texas",
        "Wisconsin": "wisconsin",
    }
    cstag_map = {
        "History": "history",
        "Books-History": "history",
        "Children": "children",
        "Books-Children": "children",
    }
    hetgb_map = {
        "Amazon-HeTGB": "amazon",
        "Actor-HeTGB": "actor",
    }

    base_name = name[:-4] if name.endswith("-TAG") else name
    if base_name in cstag_map:
        pt_path = os.path.join(cstag_dir, f"{cstag_map[base_name]}.pt")
        return _load_tag_pt(
            pt_path,
            hint_cmd="python scripts/download_tag_cstag.py",
            num_splits=num_splits,
        )

    if base_name in hetgb_map or (use_tag and base_name == "Amazon-Ratings"):
        hetgb_key = hetgb_map.get(base_name, "amazon")
        pt_path = os.path.join(hetgb_dir, f"{hetgb_key}.pt")
        return _load_tag_pt(
            pt_path,
            hint_cmd="python scripts/download_tag_hetgb.py",
            num_splits=num_splits,
        )

    if (use_tag or name.endswith("-TAG")) and base_name in webkb_map:
        pt_path = os.path.join(tag_dir, f"{webkb_map[base_name]}.pt")
        return _load_tag_pt(
            pt_path,
            hint_cmd="python scripts/download_tag_webkb.py",
            num_splits=num_splits,
        )

    if base_name in webkb_map:
        dataset = WebKB(root=f"{data_dir}/webkb", name=webkb_map[base_name])
        data = dataset[0]
        num_classes = int(dataset.num_classes)

        if hasattr(data, "train_mask") and data.train_mask.dim() == 2:
            k = data.train_mask.size(1)
            splits = min(num_splits, k)
            train_masks = data.train_mask[:, :splits].bool()
            val_masks = data.val_mask[:, :splits].bool()
            test_masks = data.test_mask[:, :splits].bool()
            # 若原数据集划分不足 num_splits，则补充随机分层/打乱划分至 num_splits
            if splits < num_splits:
                extra = num_splits - splits
                rng = np.random.default_rng(42)
                n = data.num_nodes
                tr_e = torch.zeros((n, extra), dtype=torch.bool, device=data.x.device)
                va_e = torch.zeros((n, extra), dtype=torch.bool, device=data.x.device)
                te_e = torch.zeros((n, extra), dtype=torch.bool, device=data.x.device)
                for i in range(extra):
                    perm = rng.permutation(n)
                    n_tr, n_va = int(0.48 * n), int(0.32 * n)
                    tr_e[perm[:n_tr], i] = True
                    va_e[perm[n_tr : n_tr + n_va], i] = True
                    te_e[perm[n_tr + n_va :], i] = True
                train_masks = torch.cat([train_masks, tr_e], dim=1)
                val_masks = torch.cat([val_masks, va_e], dim=1)
                test_masks = torch.cat([test_masks, te_e], dim=1)
        else:
            train_masks = _ensure_2d_mask(
                data.train_mask, data.num_nodes, num_splits=num_splits
            )
            val_masks = _ensure_2d_mask(
                data.val_mask, data.num_nodes, num_splits=num_splits
            )
            test_masks = _ensure_2d_mask(
                data.test_mask, data.num_nodes, num_splits=num_splits
            )
    else:
        dataset = HeterophilousGraphDataset(root=data_dir, name=base_name)
        data = dataset[0]
        num_classes = int(data.y.max().item() + 1)
        k = data.train_mask.size(1)
        splits = min(num_splits, k)
        train_masks = data.train_mask[:, :splits].bool()
        val_masks = data.val_mask[:, :splits].bool()
        test_masks = data.test_mask[:, :splits].bool()

    return data, num_classes, train_masks, val_masks, test_masks
