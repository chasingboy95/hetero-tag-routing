import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn.conv.gcn_conv import gcn_norm


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_edge_homophily(edge_index, y):
    if edge_index.numel() == 0:
        return 0.0
    row, col = edge_index
    return float((y[row] == y[col]).float().mean().item())


def build_norm_adj(edge_index, num_nodes, edge_weight=None, add_self_loops=True):
    edge_index, edge_weight = gcn_norm(
        edge_index,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        add_self_loops=add_self_loops,
    )
    return torch.sparse_coo_tensor(
        edge_index, edge_weight, (num_nodes, num_nodes)
    ).coalesce()


@torch.no_grad()
def build_semantic_knn_graph(x, k=10, min_sim=None, keep_ratio=0.5, chunk_size=2048):
    """
    分块计算余弦相似度 Top-k，并用 min_sim 过滤低相似度噪声边。
    """
    num_nodes = x.size(0)
    x_norm = F.normalize(x, p=2, dim=-1)
    rows, cols, sims = [], [], []

    for start in range(0, num_nodes, chunk_size):
        end = min(start + chunk_size, num_nodes)
        sim_chunk = x_norm[start:end] @ x_norm.t()

        arange_idx = torch.arange(start, end, device=x.device)
        sim_chunk[torch.arange(end - start, device=x.device), arange_idx] = -1e9

        top_val, top_idx = torch.topk(sim_chunk, k=k, dim=-1)
        row_idx = arange_idx.unsqueeze(1).expand(-1, k).reshape(-1)
        rows.append(row_idx)
        cols.append(top_idx.reshape(-1))
        sims.append(top_val.reshape(-1))

    row = torch.cat(rows)
    col = torch.cat(cols)
    sim = torch.cat(sims)

    # 仅保留高于阈值的高置信度语义捷径
    if min_sim is not None:
        keep = sim >= min_sim
        row, col, sim = row[keep], col[keep], sim[keep]

    if keep_ratio is not None and 0.0 < keep_ratio < 1.0:
        thresh = torch.quantile(sim, 1.0 - keep_ratio)
        keep = sim >= thresh
        row, col, sim = row[keep], col[keep], sim[keep]
    elif min_sim is not None:
        keep = sim >= min_sim
        row, col, sim = row[keep], col[keep], sim[keep]
    return torch.stack([row, col], dim=0), sim


@torch.no_grad()
def semantic_route_edges(edge_index, x, threshold=0.2):
    """
    离线语义路由原型（模拟蒸馏后的 LLM Edge-Router）：
    将原始边按语义相似度软路由为：
      - A_homo: 语义相似边（低频聚合）
      - A_hetero: 语义差异/互补边（高频差分聚合）
    """
    row, col = edge_index
    x_norm = F.normalize(x, p=2, dim=-1)
    chunk_size = 200_000
    sims = []
    for start in range(0, row.size(0), chunk_size):
        end = start + chunk_size
        sim_chunk = (x_norm[row[start:end]] * x_norm[col[start:end]]).sum(dim=-1)
        sims.append(sim_chunk)
    edge_sim = torch.cat(sims, dim=0)

    homo_mask = edge_sim >= threshold
    hetero_mask = ~homo_mask

    homo_edges = edge_index[:, homo_mask]
    hetero_edges = edge_index[:, hetero_mask]
    return homo_edges, hetero_edges, edge_sim
