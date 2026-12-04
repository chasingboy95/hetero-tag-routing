"""Label-dependent metrics are post-hoc diagnostics, not model inputs."""
import torch

def edge_keys(edges, y, n):
    row, col = edges.long()
    valid = (row != col) & (y[row] >= 0) & (y[col] >= 0)
    return torch.unique(row[valid] * n + col[valid])


@torch.no_grad()
def local_stats(edges, y, n):
    # Row i aggregates column j in the actual sparse matrix multiplication.
    # Unique directed non-self edges, matching run_motivation.py.
    keys = edge_keys(edges, y, n)
    row, col = keys // n, keys % n
    degree = torch.bincount(row, minlength=n)
    same = torch.bincount(row[y[row] == y[col]], minlength=n)
    h = same.float() / degree.clamp_min(1)
    h[degree == 0] = float("nan")
    return h, degree


def pct(mask):
    return 100*mask.float().mean().item() if mask.numel() else float("nan")


def mean_pct(x):
    x=x[torch.isfinite(x)]
    return 100*x.mean().item() if x.numel() else float("nan")


@torch.no_grad()
def graph_metrics(edges, orig_keys, y, test, hard, correct):
    n=y.numel()
    # Label-independent coverage and degree, excluding self.
    row,col=edges
    deg=torch.bincount(row,minlength=n)
    h, labeled_deg=local_stats(edges,y,n)
    keys=edge_keys(edges,y,n)
    r,c=keys//n,keys%n
    raw_keys=torch.unique(row*n+col)
    new=~torch.isin(raw_keys,orig_keys)
    out=dict(n_edges=int(edges.size(1)),mean_degree=deg.float().mean().item(),
        edge_homophily_pct=pct(y[r]==y[c]),
        node_homophily_pct=mean_pct(h),
        test_node_homophily_pct=mean_pct(h[test]),
        hard_node_homophily_pct=mean_pct(h[hard]),
        easy_node_homophily_pct=mean_pct(h[correct]),
        coverage_pct=pct(deg>0),test_coverage_pct=pct(deg[test]>0),
        hard_coverage_pct=pct(deg[hard]>0),
        hard_labeled_coverage_pct=pct(labeled_deg[hard]>0),
        n_hard_valid_h=int(torch.isfinite(h[hard]).sum()),
        new_edge_ratio_pct=pct(new))
    return out


