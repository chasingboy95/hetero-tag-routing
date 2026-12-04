"""Shared model construction, matched initialization and result serialization."""
import csv
import json
import torch
from torch import nn
from src.models import SemanticRoutedGNN, ResidualSemanticLayer

DATASETS = {
    'Roman-Empire': 'roman_empire',
    'Amazon-Ratings': 'amazon_ratings',
    'History': 'history',
    'Children': 'children',
}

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


def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)

