"""Synthetic key-value recall with rebinding.

Each step is either a WRITE (key, value) or a READ (key, ?). The target at a
READ step is the value most recently written to that key. Keys are rebound
many times, so a model must overwrite old bindings, not just accumulate them.
"""
import torch


def make_batch(batch, length, n_keys, n_vals, device, p_read=0.5, gen=None):
    """Returns keys [B,T], vals_in [B,T] (n_vals = MASK on reads),
    targets [B,T] (-100 on writes), age [B,T] (steps since the binding was written)."""
    B, T = batch, length
    keys = torch.randint(n_keys, (B, T), device=device, generator=gen)
    vals = torch.randint(n_vals, (B, T), device=device, generator=gen)
    is_read = torch.rand(B, T, device=device, generator=gen) < p_read
    is_read[:, 0] = False

    table = torch.full((B, n_keys), -1, dtype=torch.long, device=device)
    wtime = torch.zeros((B, n_keys), dtype=torch.long, device=device)
    targets = torch.full((B, T), -100, dtype=torch.long, device=device)
    age = torch.zeros((B, T), dtype=torch.long, device=device)
    ar = torch.arange(B, device=device)
    for t in range(T):
        k = keys[:, t]
        bound = table[ar, k]
        # a read of a never-written key becomes a write
        rd = is_read[:, t] & (bound >= 0)
        is_read[:, t] = rd
        targets[:, t] = torch.where(rd, bound, targets[:, t])
        age[:, t] = torch.where(rd, t - wtime[ar, k], age[:, t])
        wr = ~rd
        table[ar, k] = torch.where(wr, vals[:, t], bound)
        wtime[ar, k] = torch.where(wr, torch.full_like(k, t), wtime[ar, k])
    vals_in = torch.where(is_read, torch.full_like(vals, n_vals), vals)
    return keys, vals_in, targets, age
