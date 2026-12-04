"""Shared training loops; original checkpoint and evaluation semantics retained."""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.jit.script.*")
import copy
import torch
import torch.nn.functional as F
from tqdm import tqdm
torch.sparse.check_sparse_tensor_invariants.disable()

def train_and_eval(
    model,
    data,
    graph_inputs,
    train_mask,
    val_mask,
    test_mask,
    epochs=300,
    lr=0.01,
    show_epoch_pbar=False,
    pbar_desc=None,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val, best_state = -1.0, None

    epoch_iter = tqdm(
        range(epochs),
        desc=pbar_desc or "Train",
        leave=False,
        disable=not show_epoch_pbar,
        mininterval=0.2,
    )
    for epoch in epoch_iter:
        model.train()
        optimizer.zero_grad()
        out = model(data.x, **graph_inputs)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(data.x, **graph_inputs).argmax(dim=-1)
            val_acc = (pred[val_mask] == data.y[val_mask]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_state = copy.deepcopy(model.state_dict())

        if show_epoch_pbar and (epoch % 20 == 0 or epoch == epochs - 1):
            epoch_iter.set_postfix(
                loss=f"{loss.item():.3f}", best_val=f"{best_val * 100:.1f}%"
            )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, **graph_inputs).argmax(dim=-1)
        test_acc = (pred[test_mask] == data.y[test_mask]).float().mean().item()
    return test_acc


def train_and_eval_analysis(
    model,
    data,
    graph_inputs,
    train_mask,
    val_mask,
    test_mask,
    epochs=300,
    lr=0.01,
    return_model=False,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val, best_state = -1.0, None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, **graph_inputs)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(data.x, **graph_inputs).argmax(dim=-1)
            val_acc = (pred[val_mask] == data.y[val_mask]).float().mean().item()
            if val_acc > best_val:
                best_val = val_acc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(data.x, **graph_inputs).argmax(dim=-1)
        test_acc = (pred[test_mask] == data.y[test_mask]).float().mean().item()
    return (test_acc, model) if return_model else test_acc

