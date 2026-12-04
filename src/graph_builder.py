"""Task projection and exact-budget graph construction. Original graph API re-exported."""
import copy
import torch
from torch import nn
import torch.nn.functional as F
from src.utils import set_seed, build_norm_adj, build_semantic_knn_graph

class TaskProjection(nn.Module):
    def __init__(self, din, hidden, classes):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(din, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, x):
        return self.classifier(F.dropout(self.encoder(x), p=.5, training=self.training))


def fit_projection(x, y, tr, va, classes, args, seed):
    set_seed(seed + 200003)
    model = TaskProjection(x.shape[1], args.projection_dim, classes).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    xt, yt, xv, yv = x[tr], y[tr], x[va], y[va]
    best, state, epoch_best = -1., None, 0
    for epoch in range(args.projection_epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(xv).argmax(-1) == yv).float().mean().item()
        if acc > best:
            best, state, epoch_best = acc, copy.deepcopy(model.state_dict()), epoch+1
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        z = model.encoder(x)
    return z, best, epoch_best


@torch.no_grad()
def topk_scores(x, z, k, mix, chunk):
    """Exact cosine kNN, excluding self; hybrid score is weighted cosine."""
    x = F.normalize(x, dim=-1)
    z = F.normalize(z, dim=-1) if z is not None else None
    n = x.size(0)
    vals, ids = [], []
    for start in range(0,n,chunk):
        end = min(start+chunk,n)
        if mix == 0:
            score = x[start:end] @ x.T
        elif mix == 1:
            score = z[start:end] @ z.T
        else:
            score = (1-mix)*(x[start:end] @ x.T) + mix*(z[start:end] @ z.T)
        score[torch.arange(end-start,device=x.device),torch.arange(start,end,device=x.device)] = -torch.inf
        v,i = score.topk(k,dim=1)
        vals.append(v)
        ids.append(i)
    return torch.cat(vals),torch.cat(ids)


@torch.no_grad()
def balanced_degrees(text_scores, budget):
    """Distribute exact directed edge budget as evenly as possible.

    Each node gets floor(B/N) neighbors, with the remaining edges assigned
    to nodes with highest next-neighbor text similarity. No labels involved.
    The same row degrees are reused for adaptive/task/hybrid graphs.
    """
    n,k = text_scores.shape
    if not 0 <= budget <= n*k:
        raise ValueError("invalid edge budget")
    q,r = divmod(budget,n)
    deg = torch.full((n,),q,dtype=torch.long,device=text_scores.device)
    if r:
        idx = text_scores[:,q].topk(r).indices
        deg[idx] += 1
    return deg


@torch.no_grad()
def edges_from_degrees(ids, deg):
    n,k = ids.shape
    keep = torch.arange(k,device=ids.device)[None,:] < deg[:,None]
    row = torch.arange(n,device=ids.device)[:,None].expand_as(ids)
    return torch.stack([row[keep],ids[keep]])

