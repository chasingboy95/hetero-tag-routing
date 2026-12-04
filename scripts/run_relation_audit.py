"""Paired confirmatory screen of Coupled and typed edge attention on new HGB splits."""
import argparse
import itertools
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from torch import nn
from torch.nn import functional as F

from g05_screen import Diagnostic, load_graph, metrics, pred, train, write_csv


class TypedAttention(Diagnostic):
    """Two-layer, four-head edge attention with relation-specific keys and values."""

    heads = 4

    def __init__(self, dims, edges, groups, hidden, classes, dropout, mode):
        super().__init__(dims, edges, groups, hidden, classes, dropout, mode)
        # The inherited relation transforms act on source values, before aggregation.
        self.sources = [edge.indices()[1] for edge in edges]
        self.targets = [edge.indices()[0] for edge in edges]
        self.queries = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(2))
        self.keys = nn.ModuleList(
            nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in edges)
            for _ in range(2)
        )
        self.head_dim = hidden // self.heads

    def forward(self, xs, idx, mask, *, attention=False):
        h = torch.cat([F.relu(p(x)) for p, x in zip(self.proj, xs.values())])
        active = [i for group in mask for i in self.groups[group]]
        dst = torch.cat([self.targets[i] for i in active]) if active else None
        if attention and mask != tuple(range(len(self.groups))):
            raise ValueError("Attention summaries require the full graph")
        summaries = []
        for layer in range(2):
            out = self.selfs[layer](h)
            if active:
                q = self.queries[layer](h).view(-1, self.heads, self.head_dim)
                keys, values = [], []
                for i in active:
                    src = self.sources[i]
                    keys.append(self.keys[layer][i](h)[src])
                    values.append(self.rels[layer][i](h)[src])
                k = torch.cat(keys).view(-1, self.heads, self.head_dim)
                v = torch.cat(values).view(-1, self.heads, self.head_dim)
                score = (q[dst] * k).sum(-1) / self.head_dim ** .5
                index = dst[:, None].expand_as(score)
                # Softmax over incoming edges of the remaining relation types.
                shape = (len(h), self.heads)
                max_score = score.new_full(shape, -torch.inf)
                max_score.scatter_reduce_(0, index, score.detach(), reduce="amax")
                weight = (score - max_score[dst]).exp()
                denominator = score.new_zeros(shape).index_add_(0, dst, weight)
                weight = weight / denominator[dst]
                attended = torch.zeros_like(q).index_add_(0, dst, v * weight.unsqueeze(-1))
                if attention:
                    summaries.append(self.summarize_attention(weight, idx, len(h)))
                out = out + attended.flatten(1)
            h = F.dropout(F.relu(out), self.drop, training=self.training)
        logits = self.out(h[idx])
        if attention:
            return logits, torch.stack(summaries)
        return logits

    def summarize_attention(self, weight, idx, node_count):
        """Return [relation group, target node, head, (mass, normalized entropy, degree)]."""
        summaries = []
        start = 0
        for group in self.groups:
            dst = torch.cat([self.targets[i] for i in group])
            p = weight[start:start + len(dst)]
            start += len(dst)
            mass = p.new_zeros((node_count, self.heads)).index_add_(0, dst, p)[idx]
            p_log_p = p * p.clamp_min(torch.finfo(p.dtype).tiny).log()
            summation = p.new_zeros((node_count, self.heads)).index_add_(0, dst, p_log_p)[idx]
            degree = torch.bincount(dst, minlength=node_count)[idx, None].expand_as(mass)
            safe_mass = mass.clamp_min(torch.finfo(p.dtype).tiny)
            entropy = (safe_mass.log() - summation / safe_mass) / degree.clamp_min(2).log()
            entropy = entropy.clamp(0, 1).masked_fill((degree < 2) | (mass <= 0), torch.nan)
            summaries.append(torch.stack((mass, entropy, degree.to(mass.dtype)), dim=-1))
        return torch.stack(summaries)


def utilities(logits, labels):
    if labels.ndim == 1:
        return {"accuracy": logits.argmax(-1) == labels}
    predicted = logits >= 0
    labels = labels.astype(bool, copy=False)
    same = predicted == labels
    numerator = 2 * (predicted & labels).sum(-1)
    denominator = predicted.sum(-1) + labels.sum(-1)
    return {
        "exact_match": same.all(-1),
        "hamming_accuracy": same.mean(-1),
        "sample_f1": np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                               where=denominator != 0),
    }


def oracle_audit(full, omitted, labels, eligible, draws, seed):
    """Return hard-utility gains with a matched candidate set and logit radii."""
    rng = np.random.default_rng(seed)
    offset = omitted.astype(float) - full
    if labels.ndim == 1:
        offset -= offset.mean(-1, keepdims=True)
    radius = np.linalg.norm(offset, axis=-1, keepdims=True)
    baseline = utilities(full, labels)

    def gains(candidates):
        scores = utilities(candidates, labels)
        return {key: (np.maximum(base, np.where(eligible, scores[key], -np.inf).max(-2)) - base)
                .mean(axis=-1) for key, base in baseline.items()}

    observed = gains(omitted)
    nulls = {key: {"isotropic": [], "permuted": []} for key in baseline}
    for start in range(0, draws, 128):
        batch = min(128, draws - start)
        unit = rng.normal(size=(batch, *offset.shape))
        if labels.ndim == 1:
            unit -= unit.mean(-1, keepdims=True)
        unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
        permutation = rng.random((batch, *eligible.shape)).argsort(axis=-1)
        shuffled = offset[np.arange(len(offset))[None, :, None], permutation]
        norm = np.linalg.norm(shuffled, axis=-1, keepdims=True)
        shuffled = np.divide(shuffled, norm, out=unit.copy(), where=norm > 0)
        for control, direction in (("isotropic", unit), ("permuted", shuffled)):
            for key, values in gains(full + radius * direction).items():
                nulls[key][control].append(values)
    rows = []
    for key, gain in observed.items():
        for control, batches in nulls[key].items():
            values = np.concatenate(batches)
            low, high = np.quantile(values, [.025, .975])
            rows.append(dict(metric=key, control=control, full=float(baseline[key].mean()),
                             oracle_gain=float(gain), null_gain=float(values.mean()),
                             excess=float(gain - values.mean()), null_q025=float(low),
                             null_q975=float(high), null_draws=draws))
    return rows


def run_one(graph, backbone, masked, seed, grid, epochs, patience, draws, out):
    factory = Diagnostic if backbone == "coupled" else TypedAttention
    best, best_model = -1, None
    trials = []
    for hidden, lr, dropout in grid:
        model, val_macro, epoch = train(graph, backbone, masked, seed, hidden, lr, dropout,
                                        epochs, patience, model_factory=factory)
        trials.append(dict(hidden=hidden, lr=lr, dropout=dropout, val_macro=val_macro, epoch=epoch))
        if val_macro > best:
            best, best_model = val_macro, model
    xs, _, _, groups, idx, y, (_, val, test), _, coverage, meta = graph
    val_tensor, test_tensor = [torch.as_tensor(ids, device=y.device) for ids in (val, test)]
    full = tuple(range(len(groups)))
    masks = [full] + [tuple(r for r in full if r != removed) for removed in full]
    with torch.inference_mode():
        logits = [best_model(xs, idx, mask) for mask in masks]
    val_scores = [metrics(z[val_tensor], y[val_tensor])["macro"] for z in logits]
    global_choice = int(np.argmax(val_scores))  # The Full candidate wins ties.
    test_logits = np.stack([z[test_tensor].cpu().numpy() for z in logits])
    baseline = pred(logits[0][test_tensor], y[test_tensor]).cpu().numpy()
    selected = pred(logits[global_choice][test_tensor], y[test_tensor]).cpu().numpy()
    labels = y[test_tensor].cpu().numpy()
    before, after = baseline == labels, selected == labels
    if labels.ndim == 2:
        before, after = before.all(-1), after.all(-1)
    ops = []
    for name, choice in (("full", 0), ("validation_global", global_choice)):
        scores = metrics(logits[choice][test_tensor], y[test_tensor])
        per_node = utilities(test_logits[choice], labels)
        scores.update({key: float(value.mean()) for key, value in per_node.items()})
        ops.append(dict(policy=name, mask=str(masks[choice]), val_macro=val_scores[choice],
                        params=sum(p.numel() for p in best_model.parameters()),
                        rescue=int((~before & after).sum()) if choice else 0,
                        damage=int((before & ~after).sum()) if choice else 0, **scores))
    # Same random stream across backbones and training regimes in each split/seed.
    audit = oracle_audit(test_logits[0], test_logits[1:], labels, coverage[:, test],
                         draws, meta["split_seed"] * 1000 + seed)
    with tempfile.TemporaryDirectory(prefix=".run-", dir=out.parent) as temp:
        tmp = Path(temp) / "outputs"
        tmp.mkdir()
        np.savez_compressed(tmp / "predictions.npz", test_ids=test, y=labels,
                            logits=test_logits, coverage=coverage[:, test],
                            masks=np.asarray([str(mask) for mask in masks]),
                            val_ids=val, val_macro=np.asarray(val_scores))
        for name, rows in (("trials", trials), ("performance", ops), ("oracle", audit)):
            write_csv(tmp / (name + ".csv"), rows)
        tmp.rename(out)
    print(meta["dataset"], meta["split_seed"], backbone, int(masked), seed, ops[0], flush=True)


def run_split(args, split_seed, grid):
    import csv

    device = torch.device(args.device)
    graph = load_graph(args.dataset, Path(args.root), device, split_seed=split_seed)
    *_, meta = graph
    meta["split_seed"] = split_seed
    out = Path(args.out) / args.dataset / f"split_{split_seed}"
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(graph=meta, seeds=args.seeds, grid=grid, smoke=args.smoke,
                    draws=args.draws, epochs=args.epochs, patience=args.patience,
                    device=str(device), torch=str(torch.__version__), python=platform.python_version(),
                    sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)
    manifest = out / "protocol.json"
    encoded = json.dumps(protocol, sort_keys=True, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != encoded:
        raise ValueError(f"Configuration differs from {manifest}; use another output directory")
    manifest.write_text(encoded)
    np.savez_compressed(out / "split.npz", **dict(zip(("train", "val", "test"), graph[6])))
    aggregate = {"performance": [], "oracle": []}
    paired = []
    for masked, seed in itertools.product((False, True), args.seeds):
        pair = {}
        for backbone in ("coupled", "typed_attention"):
            run = out / f"{backbone}_{int(masked)}_{seed}"
            if not run.exists():
                run_one(graph, backbone, masked, seed, grid, args.epochs, args.patience, args.draws, run)
            context = dict(dataset=args.dataset, split_seed=split_seed, masked=int(masked), seed=seed)
            for name, rows in aggregate.items():
                with (run / f"{name}.csv").open(newline="") as fp:
                    loaded = list(csv.DictReader(fp))
                rows.extend(dict(**context, backbone=backbone, **row) for row in loaded)
                if name == "oracle":
                    pair[backbone] = {(r["metric"], r["control"]): r for r in loaded}
        for (metric, control), baseline in pair["coupled"].items():
            attention = pair["typed_attention"][metric, control]
            paired.append(dict(**context, metric=metric, control=control,
                               **{f"attention_minus_coupled_{key}": float(attention[key]) - float(baseline[key])
                                  for key in ("full", "oracle_gain", "null_gain", "excess")}))
    for name, rows in (*aggregate.items(), ("paired_oracle", paired)):
        write_csv(out / f"{name}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["DBLP", "ACM", "IMDB"], required=True)
    parser.add_argument("--root", default="data/hgb")
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split-seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.out = args.out or ("results/relation_audit_smoke" if args.smoke else "results/relation_audit_confirm")
    args.seeds = args.seeds if args.seeds is not None else ([42] if args.smoke else [42, 43, 44])
    args.draws = args.draws if args.draws is not None else (128 if args.smoke else 20000)
    args.epochs, args.patience = (2, 2) if args.smoke else (150, 25)
    if args.draws < 1 or len(set(args.split_seeds)) != len(args.split_seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("draws must be positive and seeds must be distinct")
    if min(args.split_seeds) < 0 or min(args.seeds) < 0:
        parser.error("seeds must be non-negative")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    grid = [(32, .005, .3)] if args.smoke else list(itertools.product([64, 128], [.005, .01], [.3, .5]))
    for split_seed in args.split_seeds:
        run_split(args, split_seed, grid)


if __name__ == "__main__":
    main()

