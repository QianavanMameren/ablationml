"""Shared training loop for the trainable extractors (CNNs and fine-tuned MOMENT)."""

import copy

import numpy as np
import torch
from torch import nn


def train_binary(net, x, y, param_groups=None, epochs=20, batch_size=64, lr=1e-3,
                 weight_decay=1e-4, val_fraction=0.15, patience=5, device="cpu", seed=0, verbose=True,
                 x_val=None, y_val=None):
    """Train `net` (returns one logit per sample) with class-weighted BCE.

    x : numpy array (n, ...) inputs, y : (n,) 0/1 labels.
    x_val, y_val : validation set (the validation fold of the cross-validation) used for
    early stopping. If not given, a stratified random part of the training points is kept
    apart instead. The weights of the epoch with the lowest validation loss are restored.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    if x_val is not None:
        # Validation fold given: train on x, early stopping on x_val
        train_idx = np.arange(len(y))
        val_idx = np.arange(len(y), len(y) + len(y_val))
        x = np.concatenate([x, np.asarray(x_val, dtype=x.dtype)])
        y = np.concatenate([y, np.asarray(y_val)])
    else:
        # Stratified train/validation split
        val_idx = np.concatenate([rng.permutation(np.where(y == c)[0])[:int(round(val_fraction * (y == c).sum()))]
                                  for c in (0, 1)])
        train_idx = np.setdiff1d(np.arange(len(y)), val_idx)

    # Positive class is rare: weight it by the class ratio
    n_pos = max(int(y[train_idx].sum()), 1)
    pos_weight = torch.tensor((len(train_idx) - n_pos) / n_pos, dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    net.to(device)
    params = param_groups or [{"params": [p for p in net.parameters() if p.requires_grad], "lr": lr}]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def batches(idx, shuffle):
        idx = rng.permutation(idx) if shuffle else idx
        for start in range(0, len(idx), batch_size):
            b = idx[start:start + batch_size]
            yield (torch.as_tensor(x[b], dtype=torch.float32, device=device),
                   torch.as_tensor(y[b], dtype=torch.float32, device=device))

    best_loss, best_state, bad_epochs = np.inf, copy.deepcopy(net.state_dict()), 0
    for epoch in range(epochs):
        net.train()
        train_loss = 0.0
        for xb, yb in batches(train_idx, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(yb)

        net.eval()
        with torch.no_grad():
            val_loss = sum(loss_fn(net(xb), yb).item() * len(yb) for xb, yb in batches(val_idx, False))
        train_loss /= len(train_idx)
        val_loss /= max(len(val_idx), 1)
        if verbose:
            print(f"    epoch {epoch + 1}/{epochs}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(net.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return net


@torch.no_grad()
def predict_batches(fn, x, batch_size=256, device="cpu"):
    """Apply fn to x in batches and stack the numpy outputs."""
    out = [fn(torch.as_tensor(x[s:s + batch_size], dtype=torch.float32, device=device)).cpu().numpy()
           for s in range(0, len(x), batch_size)]
    return np.concatenate(out, axis=0)
