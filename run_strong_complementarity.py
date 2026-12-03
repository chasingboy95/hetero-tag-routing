"""Strong-backbone semantic complementarity; post-hoc labels never enter training.
Run from repository root. All rates in summaries are percentages; net differences
are percentage points. Per-node predictions are test-only, saved in compressed NPZ.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from run_semantic_residual_v2 import DATASETS, make_model, match_initial_weights, write_csv
from run_ours_10split import train_and_eval
from run_motivation import edge_keys
from src.datasets import load_graph_dataset
from src.models import SemanticRoutedGNN
from src.utils import build_norm_adj, build_semantic_knn_graph, set_seed

MODELS = ("no_sem", "semantic_linear", "semantic_mlp", "semantic_gnn", "v2_node")
SEM_MODELS = MODELS[1:4]


class FeatureProbe(nn.Module):
    def __init__(self, din, hidden, classes, linear):
        super().__init__()
        self.net = (nn.Linear(din, classes) if linear else nn.Sequential(
            nn.Linear(din, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(hidden, classes)))

    def forward(self, x, **kwargs):
        return self.net(x)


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


def train_probe(model, z, y, masks, epochs, lr):
    tr, va, _ = masks
    xt, yt, xv, yv = z[tr], y[tr], z[va], y[va]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best, state = -1., None
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(xv).argmax(-1) == yv).float().mean().item()
            if acc > best:
                best = acc
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def predict(model, x, kwargs, test, capture_gates=False):
    model.eval()
    hooks, gates = [], []
    if capture_gates:
        def hook(module, inputs, output):
            gates.append(output[1][test].detach().cpu().numpy())
        hooks = [layer.register_forward_hook(hook) for layer in model.layers]
    try:
        logits = model(x, **kwargs)[test]
        prob = logits.softmax(-1)
        top = prob.topk(min(2, prob.shape[-1]), dim=-1).values
        result = {
            "pred": prob.argmax(-1).cpu().numpy(),
            "confidence": top[:, 0].cpu().numpy(),
            "margin": (top[:, 0] - top[:, -1]).cpu().numpy(),
            "prob": prob.cpu().numpy(),
        }
        if capture_gates:
            result["gate_layers"] = np.stack(gates, axis=1)
            result["gate"] = result["gate_layers"][:, :, 3].mean(axis=1)
        return result
    finally:
        for h in hooks:
            h.remove()


def atomic_npz(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def pct(mask):
    return 100. * np.mean(mask) if len(mask) else float("nan")


def div_pct(a, b):
    return 100. * a / b if b else float("nan")


def avg(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def summarize_split(dataset, split, a):
    y = a["y"]
    correct = {m: a[m+"_pred"] == y for m in MODELS}
    s, v = correct["no_sem"], correct["v2_node"]
    rescue, damage = ~s & v, s & ~v
    r = dict(dataset=dataset, split=split, n_test=len(y),
             structural_errors=int((~s).sum()))
    for m in MODELS:
        r["acc_"+m] = pct(correct[m])
    for m in SEM_MODELS + ("semantic_union",):
        c = (np.logical_or.reduce([correct[k] for k in SEM_MODELS])
             if m == "semantic_union" else correct[m])
        b = ~s & c
        r[m+"_rescue_count"] = int(b.sum())
        r[m+"_rescue_rate_pct"] = div_pct(b.sum(), (~s).sum())
        r[m+"_extra_coverage_pp"] = pct(b)
        r[m+"_oracle_coverage_pct"] = pct(s | c)
        r[m+"_potential_captured_pct"] = div_pct((b & v).sum(), b.sum())
        r[m+"_struct_only_count"] = int((s & ~c).sum())
        r[m+"_both_correct_count"] = int((s & c).sum())
        r[m+"_both_wrong_count"] = int((~s & ~c).sum())
    r.update(v2_rescue_count=int(rescue.sum()), v2_damage_count=int(damage.sum()),
             v2_rescue_rate_pct=div_pct(rescue.sum(), (~s).sum()),
             v2_damage_rate_pct=div_pct(damage.sum(), s.sum()),
             v2_rescue_pp=pct(rescue), v2_damage_pp=pct(damage),
             v2_net_pp=pct(rescue)-pct(damage),
             v2_gate_mean=avg(a["v2_node_gate"]),
             v2_gate_node_std=float(np.std(a["v2_node_gate"])))
    # Algebraic sanity check on the exact same test nodes.
    assert abs(r["v2_net_pp"] - (r["acc_v2_node"]-r["acc_no_sem"])) < 1e-8

    groups = {
        "actual_both_correct": s & v, "actual_rescue": rescue,
        "actual_damage": damage, "actual_both_wrong": ~s & ~v,
    }
    for m in SEM_MODELS:
        c = correct[m]
        groups.update({m+"_both_correct": s & c, m+"_potential_rescue": ~s & c,
                       m+"_struct_only": s & ~c, m+"_both_wrong": ~s & ~c})
    # Predeclared threshold; missing-neighbor nodes are kept separate.
    ho, hs = a["h_orig"], a["h_sem"]
    valid = np.isfinite(ho) & np.isfinite(hs)
    for lo in (False, True):
        for ls in (False, True):
            groups[("orig_low" if lo else "orig_high")+"_"+("sem_low" if ls else "sem_high")] = (
                valid & ((ho < .5) == lo) & ((hs < .5) == ls))
    groups["no_valid_orig_only"] = ~np.isfinite(ho) & np.isfinite(hs)
    groups["no_valid_sem_only"] = np.isfinite(ho) & ~np.isfinite(hs)
    groups["no_valid_both"] = ~np.isfinite(ho) & ~np.isfinite(hs)
    # Fixed confidence bins; uncalibrated max softmax, not true uncertainty.
    conf = a["no_sem_confidence"]
    for j in range(5):
        groups["struct_conf_%d"%j] = (conf >= j/5) & ((conf < (j+1)/5) if j < 4 else (conf <= 1))
    gr = []
    for name, mask in groups.items():
        g = dict(dataset=dataset, split=split, group=name,
                 n=int(mask.sum()), share_pct=pct(mask))
        for k in ("h_orig", "h_sem", "delta_h", "degree_orig", "degree_sem",
                  "v2_node_gate", "no_sem_confidence", "no_sem_margin",
                  "semantic_linear_confidence", "semantic_mlp_confidence",
                  "semantic_gnn_confidence", "v2_node_confidence"):
            g[k+"_mean"] = avg(a[k][mask])
        g["n_valid_h_orig"] = int(np.isfinite(ho[mask]).sum())
        g["n_valid_h_sem"] = int(np.isfinite(hs[mask]).sum())
        for m in MODELS:
            g["acc_"+m] = pct(correct[m][mask])
        g["v2_rescue_pp"] = pct(rescue[mask])
        g["v2_damage_pp"] = pct(damage[mask])
        gr.append(g)
    return r, gr


def aggregate(rows, keys):
    result = []
    for group in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        subset = [r for r in rows if tuple(r[k] for k in keys) == group]
        out = dict(zip(keys, group), n_splits=len(subset))
        for k in subset[0]:
            if k in keys or k == "split":
                continue
            x = np.asarray([r[k] for r in subset], dtype=float)
            x = x[np.isfinite(x)]
            out[k] = avg(x)
            out[k+"_std"] = float(x.std()) if len(x) else float("nan")
            out[k+"_valid_splits"] = len(x)
        result.append(out)
    return result


def run_dataset(name, args, device, out, reports, groups):
    directory = out / "nodes" / name
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"split_{i:02d}.npz" for i in range(args.num_splits)]
    if all(p.exists() for p in paths):
        print(f"{name}: all splits already complete", flush=True)
        for i, p in enumerate(paths):
            with np.load(p, allow_pickle=False) as a:
                r, g = summarize_split(name, i, a)
            reports.append(r)
            groups.extend(g)
        return

    # Request 10 masks even for pilot; fixed prefix matches the formal runs.
    data, classes, tr, va, te = load_graph_dataset(
        name, data_dir=args.data_dir, num_splits=max(10, args.num_splits),
        cstag_dir=str(Path(args.data_dir)/"tag_cstag"))
    data.x = torch.load(Path(args.emb_dir)/f"{DATASETS[name]}_qwen3_0.6b_task.pt",
                        map_location="cpu", weights_only=False)
    if data.x.ndim != 2 or data.x.size(0) != data.num_nodes:
        raise ValueError(f"{name}: feature shape mismatch")
    data = data.to(device)
    y = data.y
    if y.ndim != 1 or not bool(torch.isfinite(data.x).all()):
        raise ValueError(f"{name}: invalid labels/features")
    tr, va, te = [m.to(device).bool() for m in (tr, va, te)]
    if min(m.size(1) for m in (tr, va, te)) < args.num_splits:
        raise ValueError(f"{name}: insufficient splits")
    with torch.no_grad():
        sem, _ = build_semantic_knn_graph(data.x, k=min(args.knn_k, data.num_nodes-1),
                                         min_sim=args.min_sim, keep_ratio=args.keep_ratio)
        ao = build_norm_adj(data.edge_index, data.num_nodes)
        ase = build_norm_adj(sem, data.num_nodes)
        z = torch.sparse.mm(ase, data.x)
        ho, do = local_stats(data.edge_index, y, data.num_nodes)
        hs, ds = local_stats(sem, y, data.num_nodes)
    del sem
    print(f"{name}: N={data.num_nodes}, splits={args.num_splits}", flush=True)
    for split, path in enumerate(paths):
        if path.exists():
            with np.load(path, allow_pickle=False) as a:
                r, g = summarize_split(name, split, a)
            reports.append(r)
            groups.extend(g)
            continue
        masks = [m[:, split] & (y >= 0) for m in (tr, va, te)]
        if not all(bool(m.any()) for m in masks) or any(
            bool((masks[i] & masks[j]).any()) for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError(f"{name}: invalid split {split}")
        test = masks[2]
        seed = args.seed + split
        set_seed(seed)
        ref = make_model("full", data.x.size(1), classes, args)
        initial = {k: v.detach().clone() for k,v in ref.state_dict().items()}
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        del ref
        # Homophily labels are diagnostics only; never passed as model features.
        a = dict(node_id=test.nonzero(as_tuple=True)[0].cpu().numpy(),
                 y=y[test].cpu().numpy(), h_orig=ho[test].cpu().numpy(),
                 h_sem=hs[test].cpu().numpy(), delta_h=(hs-ho)[test].cpu().numpy(),
                 degree_orig=do[test].cpu().numpy(), degree_sem=ds[test].cpu().numpy())
        for variant in MODELS:
            set_seed(seed)
            if variant in ("no_sem", "v2_node"):
                model = make_model(variant, data.x.size(1), classes, args)
                match_initial_weights(model, initial, variant, args.hidden_dim)
                model = model.to(device)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
                kwargs = dict(adj_orig=ao, adj_sem=None if variant == "no_sem" else ase)
                train_and_eval(model, data, kwargs, *masks, epochs=args.epochs,
                               lr=args.lr, show_epoch_pbar=not args.no_pbar,
                               pbar_desc=f"{name} {split+1} {variant}")
                pred = predict(model, data.x, kwargs, test, variant == "v2_node")
            elif variant == "semantic_gnn":
                model = SemanticRoutedGNN(data.x.size(1), args.hidden_dim, classes,
                    num_layers=4, dropout=.5, use_orig=False, use_sem=True,
                    use_hp=False, use_residual=True, use_routing=True)
                # Match encoder/classifier/projections, select Self and Sem router rows/columns.
                state = model.state_dict()
                d = args.hidden_dim
                for k, v in state.items():
                    if k in initial and initial[k].shape == v.shape:
                        v.copy_(initial[k])
                    elif k.endswith("router.weight"):
                        v.copy_(torch.cat([initial[k][[0,3], :d],
                                           initial[k][[0,3], 3*d:4*d]], dim=1))
                    elif k.endswith("router.bias"):
                        v.copy_(initial[k][[0,3]])
                model.load_state_dict(state)
                model = model.to(device)
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
                kwargs = dict(adj_orig=None, adj_sem=ase)
                train_and_eval(model, data, kwargs, *masks, epochs=args.epochs,
                               lr=args.lr, show_epoch_pbar=not args.no_pbar,
                               pbar_desc=f"{name} {split+1} {variant}")
                pred = predict(model, data.x, kwargs, test)
            else:
                model = FeatureProbe(z.size(1), args.hidden_dim, classes,
                                     variant == "semantic_linear").to(device)
                train_probe(model, z, y, masks, args.probe_epochs, args.lr)
                pred = predict(model, z, {}, test)
            a.update({variant+"_"+k:v for k,v in pred.items()})
            print(f"{name} split={split+1} {variant}: {pct(pred['pred']==a['y']):.2f}%", flush=True)
            del model, pred
        atomic_npz(path, a)
        r, g = summarize_split(name, split, a)
        reports.append(r)
        groups.extend(g)
        save_reports(out, reports, groups)
        print(f"{name} split={split+1} V2 rescue={r['v2_rescue_count']} damage={r['v2_damage_count']} net={r['v2_net_pp']:+.3f} pp", flush=True)
    del data, z, ao, ase
    if device.type == "cuda":
        torch.cuda.empty_cache()


def save_reports(out, reports, groups):
    write_csv(out/"splits.csv", reports)
    write_csv(out/"summary.csv", aggregate(reports, ["dataset"]))
    write_csv(out/"groups_splits.csv", groups)
    write_csv(out/"groups_summary.csv", aggregate(groups, ["dataset", "group"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                   default=["Roman-Empire", "Amazon-Ratings", "Children"])
    p.add_argument("--num_splits", type=int, default=3)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--probe_epochs", type=int, default=100)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--knn_k", type=int, default=10)
    p.add_argument("--min_sim", type=float, default=.75)
    p.add_argument("--keep_ratio", type=float, default=.5)
    p.add_argument("--gate_bias", type=float, default=-3.)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--emb_dir", default="data/embeddings")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_dir", default="logs/strong_complementarity")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no_pbar", action="store_true")
    args = p.parse_args()
    if min(args.num_splits,args.epochs,args.probe_epochs,args.hidden_dim,args.knn_k) < 1:
        p.error("positive splits, epochs, hidden dimension and k required")
    if not 0 < args.keep_ratio <= 1 or not -1 <= args.min_sim <= 1:
        p.error("invalid semantic graph parameters")
    if len(set(args.datasets)) != len(args.datasets):
        p.error("duplicate datasets")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cp = out/"config.json"
    config = {k:v for k,v in vars(args).items() if k not in ("resume","no_pbar")}
    config.update(num_layers=4, dropout=.5, weight_decay=5e-4, version=1)
    if cp.exists():
        if not args.resume or json.loads(cp.read_text()) != config:
            p.error("existing output: use --resume with identical settings or new directory")
    else:
        if any(out.iterdir()):
            p.error("nonempty output without config; choose new directory")
        cp.write_text(json.dumps(config, indent=2))
    reports, groups = [], []
    for name in args.datasets:
        run_dataset(name, args, device, out, reports, groups)
        save_reports(out, reports, groups)
    print(f"Saved: {out}/summary.csv and groups_summary.csv", flush=True)
    for r in aggregate(reports, ["dataset"]):
        print(r["dataset"], "strong", round(r["acc_no_sem"],3),
              "semantic_union_extra_pp", round(r["semantic_union_extra_coverage_pp"],3),
              "V2 rescue/damage pp", round(r["v2_rescue_pp"],3), round(r["v2_damage_pp"],3),
              "net", round(r["v2_net_pp"],3), flush=True)


if __name__ == "__main__":
    main()
