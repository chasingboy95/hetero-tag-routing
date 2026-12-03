"""L=4 decoupled semantic residual routing experiment. Run from repository root."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from run_ours_10split import train_and_eval
from src.datasets import load_graph_dataset
from src.models import SemanticRoutedGNN
from src.utils import build_norm_adj, build_semantic_knn_graph, set_seed

DATASETS = {
    'Roman-Empire': 'roman_empire',
    'Amazon-Ratings': 'amazon_ratings',
    'History': 'history',
    'Children': 'children',
}
VARIANTS = ('full', 'no_sem', 'v2_node', 'v2_global')


class ResidualSemanticLayer(nn.Module):
    """Three-way structural softmax plus an independent semantic residual.

    Reuses all structural and semantic projections of the original layer.
    The fourth logged coefficient is a sigmoid gate, not a softmax weight.
    """
    def __init__(self, base, hidden_dim, mode, gate_bias):
        super().__init__()
        for name in ('lin_id', 'norm_id', 'lin_lp', 'norm_lp',
                     'lin_hp', 'norm_hp', 'lin_sem', 'norm_sem', 'out_norm'):
            setattr(self, name, getattr(base, name))
        self.dropout = base.dropout
        self.router = nn.Linear(3 * hidden_dim, 3)
        self.mode = mode
        if mode == 'v2_node':
            self.sem_gate = nn.Linear(2 * hidden_dim, 1)
            nn.init.zeros_(self.sem_gate.weight)
            nn.init.constant_(self.sem_gate.bias, gate_bias)
        elif mode == 'v2_global':
            self.sem_logit = nn.Parameter(torch.tensor(float(gate_bias)))
        else:
            raise ValueError(mode)

    def forward(self, h, adj_orig=None, adj_sem=None):
        if adj_orig is None or adj_sem is None:
            raise ValueError('V2 needs both adjacency matrices')
        agg = torch.sparse.mm(adj_orig, h)
        views = [
            F.relu(self.norm_id(self.lin_id(h))),
            F.relu(self.norm_lp(self.lin_lp(agg))),
            F.relu(self.norm_hp(self.lin_hp(h - agg))),
        ]
        weights = F.softmax(self.router(torch.cat(views, dim=-1)), dim=-1)
        structural = (weights.unsqueeze(-1) * torch.stack(views, dim=1)).sum(1)
        semantic = F.relu(self.norm_sem(self.lin_sem(torch.sparse.mm(adj_sem, h))))
        if self.mode == 'v2_node':
            gate = torch.sigmoid(self.sem_gate(torch.cat([structural, semantic], dim=-1)))
        else:
            gate = torch.sigmoid(self.sem_logit).expand(h.size(0), 1)
        fused = structural + gate * semantic
        out = self.out_norm(h + F.dropout(fused, p=self.dropout, training=self.training))
        return out, torch.cat([weights, gate], dim=-1)


def make_model(variant, xdim, classes, args):
    model = SemanticRoutedGNN(
        xdim, args.hidden_dim, classes, num_layers=4,
        dropout=0.5, use_orig=True, use_hp=True, use_residual=True,
        use_sem=(variant != 'no_sem'), use_routing=True,
    )
    if variant in ('v2_node', 'v2_global'):
        model.layers = nn.ModuleList([
            ResidualSemanticLayer(layer, args.hidden_dim, variant, args.gate_bias)
            for layer in model.layers
        ])
    return model


@torch.no_grad()
def match_initial_weights(model, reference, variant, hidden_dim):
    """Copy identical common tensors; restrict full router to 3 views for no_sem."""
    state = model.state_dict()
    for key, value in state.items():
        if key in reference and reference[key].shape == value.shape:
            value.copy_(reference[key])
        elif variant in ('no_sem', 'v2_node', 'v2_global') and key.endswith('router.weight'):
            value.copy_(reference[key][:3, :3 * hidden_dim])
        elif variant in ('no_sem', 'v2_node', 'v2_global') and key.endswith('router.bias'):
            value.copy_(reference[key][:3])
    model.load_state_dict(state)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summaries(rows):
    result = []
    for dataset in dict.fromkeys(r['dataset'] for r in rows):
        subset = [r for r in rows if r['dataset'] == dataset]
        full = {r['split']: r['test_acc_pct'] for r in subset if r['variant'] == 'full'}
        no_sem = {r['split']: r['test_acc_pct'] for r in subset if r['variant'] == 'no_sem'}
        global_gate = {r['split']: r['test_acc_pct'] for r in subset if r['variant'] == 'v2_global'}
        for variant in VARIANTS:
            group = [r for r in subset if r['variant'] == variant]
            if not group:
                continue
            acc = np.array([r['test_acc_pct'] for r in group])
            delta = np.array([full[r['split']] - r['test_acc_pct'] for r in group if r['split'] in full])
            ds = np.array([r['test_acc_pct'] - no_sem[r['split']] for r in group if r['split'] in no_sem])
            dg = np.array([r['test_acc_pct'] - global_gate[r['split']] for r in group if r['split'] in global_gate])
            result.append(dict(dataset=dataset, variant=variant, n_splits=len(acc),
                               mean_acc_pct=acc.mean(), std_acc_pp=acc.std(),
                               paired_n=len(delta),
                               full_minus_variant_pp=delta.mean() if len(delta) else '',
                               paired_delta_std_pp=delta.std() if len(delta) else '',
                               full_wins=int((delta > 1e-7).sum()),
                               full_ties=int((np.abs(delta) <= 1e-7).sum()),
                               full_losses=int((delta < -1e-7).sum()),
                               paired_no_sem_n=len(ds),
                               variant_minus_no_sem_pp=ds.mean() if len(ds) else '',
                               wins_vs_no_sem=int((ds > 1e-7).sum()),
                               ties_vs_no_sem=int((np.abs(ds) <= 1e-7).sum()),
                               losses_vs_no_sem=int((ds < -1e-7).sum()),
                               paired_v2_global_n=len(dg),
                               variant_minus_v2_global_pp=dg.mean() if len(dg) else '',
                               mean_gate_self=np.mean([r['gate_self'] for r in group]),
                               mean_gate_orig_lp=np.mean([r['gate_orig_lp'] for r in group]),
                               mean_gate_orig_hp=np.mean([r['gate_orig_hp'] for r in group]),
                               mean_gate_sem_lp=np.mean([r['gate_sem_lp'] for r in group]),
                               mean_train_sec=np.mean([r['train_sec'] for r in group])))
    return result


def run_dataset(name, args, device, rows, out):
    done = {(r['dataset'], r['split'], r['variant']) for r in rows}
    if all((name, s, v) in done for s in range(args.num_splits) for v in args.variants):
        print(f'{name}: all requested runs already complete', flush=True)
        return
    data, classes, tr, va, te = load_graph_dataset(
        name, data_dir=args.data_dir, num_splits=args.num_splits,
        cstag_dir=str(Path(args.data_dir) / 'tag_cstag'))
    emb = Path(args.emb_dir) / f'{DATASETS[name]}_qwen3_0.6b_task.pt'
    data.x = torch.load(emb, map_location='cpu', weights_only=False)
    if data.x.ndim != 2 or data.x.size(0) != data.num_nodes:
        raise ValueError(f'{name}: embedding shape mismatch: {data.x.shape}')
    data = data.to(device)
    tr, va, te = [m.to(device).bool() for m in (tr, va, te)]
    n_splits = min(args.num_splits, tr.size(1))
    if n_splits != args.num_splits:
        raise ValueError(f'{name}: requested {args.num_splits}, available {n_splits}')
    with torch.no_grad():
        adj_orig = build_norm_adj(data.edge_index, data.num_nodes)
        adj_sem = None
        if any(v != 'no_sem' for v in args.variants):
            edges, _ = build_semantic_knn_graph(
                data.x, k=min(args.knn_k, data.num_nodes - 1),
                min_sim=args.min_sim, keep_ratio=args.keep_ratio)
            adj_sem = build_norm_adj(edges, data.num_nodes)
            del edges
    print(f'\n{name}: N={data.num_nodes}, L=4, splits={n_splits}', flush=True)
    for split in range(n_splits):
        masks = [m[:, split] for m in (tr, va, te)]
        if not all(bool(m.any()) for m in masks):
            raise ValueError(f'{name}: empty mask at split {split}')
        if any(bool((masks[i] & masks[j]).any()) for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError(f'{name}: overlapping masks at split {split}')
        seed = args.seed + split
        set_seed(seed)
        reference = make_model('full', data.x.size(1), classes, args)
        initial = {k: v.detach().clone() for k,v in reference.state_dict().items()}
        # Capture the RNG state immediately after the original Full initialization.
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
        del reference
        for variant in args.variants:
            if any(r['dataset'] == name and r['split'] == split and r['variant'] == variant for r in rows):
                continue
            model = make_model(variant, data.x.size(1), classes, args)
            match_initial_weights(model, initial, variant, args.hidden_dim)
            model = model.to(device)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            graph_inputs = dict(adj_orig=adj_orig, adj_sem=None if variant == 'no_sem' else adj_sem)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            acc = train_and_eval(model, data, graph_inputs, *masks,
                                 epochs=args.epochs, lr=args.lr,
                                 show_epoch_pbar=not args.no_pbar,
                                 pbar_desc=f'{name} {split+1}/{n_splits} {variant}')
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            gates = model.last_gate_mean or []
            if variant == 'no_sem' and len(gates) == 3:
                gates = list(gates) + [0.0]
            rows.append(dict(dataset=name, split=split, seed=seed, variant=variant,
                             test_acc_pct=100*acc, train_sec=elapsed,
                             params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             gate_self=gates[0], gate_orig_lp=gates[1],
                             gate_orig_hp=gates[2], gate_sem_lp=gates[3]))
            write_csv(out/'splits.csv', rows)
            write_csv(out/'summary.csv', summaries(rows))
            print(f'{name} split={split+1}/{n_splits} {variant}: {100*acc:.2f}% ({elapsed:.1f}s)', flush=True)
            del model, graph_inputs
        del initial
    del data, adj_orig, adj_sem, tr, va, te, masks
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=list(DATASETS), default=['Roman-Empire', 'Amazon-Ratings', 'Children'])
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--data_dir', default='data')
    p.add_argument('--emb_dir', default='data/embeddings')
    p.add_argument('--num_splits', type=int, default=3)
    p.add_argument('--gate_bias', type=float, default=-3.0)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--knn_k', type=int, default=10)
    p.add_argument('--min_sim', type=float, default=0.75)
    p.add_argument('--keep_ratio', type=float, default=0.5)
    p.add_argument('--device', default='cuda')
    p.add_argument('--out_dir', default='logs/semantic_residual_v2')
    p.add_argument('--no_pbar', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if min(args.num_splits, args.epochs, args.hidden_dim, args.knn_k) < 1:
        p.error('positive splits, epochs, hidden_dim and knn_k required')
    if not 0 < args.keep_ratio <= 1 or not -1 <= args.min_sim <= 1:
        p.error('invalid graph pruning settings')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable; check GPU environment')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = {k:v for k,v in vars(args).items() if k not in ('resume','no_pbar')}
    config.update(num_layers=4, dropout=0.5, weight_decay=5e-4, experiment='decoupled_semantic_residual_v2')
    config_path = out/'config.json'
    rows = []
    if config_path.exists():
        if not args.resume:
            p.error('output exists; use --resume with identical settings or a new --out_dir')
        if json.loads(config_path.read_text()) != config:
            p.error('resume configuration differs; use a new --out_dir')
        if (out/'splits.csv').exists():
            with (out/'splits.csv').open(newline='') as f:
                for r in csv.DictReader(f):
                    for k in ('split','seed','params'):
                        r[k] = int(r[k])
                    for k in ('test_acc_pct','train_sec','gate_self','gate_orig_lp','gate_orig_hp','gate_sem_lp'):
                        r[k] = float(r[k])
                    rows.append(r)
    else:
        if (out/'splits.csv').exists():
            p.error('existing splits.csv without configuration; use new output directory')
        config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    keys = [(r['dataset'], r['split'], r['variant']) for r in rows]
    if len(keys) != len(set(keys)):
        p.error('duplicate run keys in splits.csv')
    for name in args.datasets:
        run_dataset(name, args, device, rows, out)
    write_csv(out/'summary.csv', summaries(rows))
    print(f'\nSaved: {out}/splits.csv and summary.csv')
    for r in summaries(rows):
        print(f"{r['dataset']:15s} {r['variant']:8s} {r['mean_acc_pct']:.2f} +/- {r['std_acc_pp']:.2f}")


if __name__ == '__main__':
    main()
