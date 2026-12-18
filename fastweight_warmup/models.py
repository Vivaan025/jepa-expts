"""Models for the recall benchmark. All take (keys, vals_in) -> logits [B,T,n_vals]."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Embed(nn.Module):
    def __init__(self, n_keys, n_vals, d):
        super().__init__()
        self.k = nn.Embedding(n_keys, d)
        self.v = nn.Embedding(n_vals + 1, d)  # +1 = MASK (read step)

    def forward(self, keys, vals_in):
        return self.k(keys) + self.v(vals_in)


# ---------------------------------------------------------------- Transformer
def rope(x):
    """Rotary position embedding on [B,H,T,D]."""
    T, D = x.shape[-2], x.shape[-1]
    freqs = 1.0 / (10000 ** (torch.arange(0, D, 2, device=x.device) / D))
    ang = torch.arange(T, device=x.device)[:, None] * freqs[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Transformer(nn.Module):
    def __init__(self, n_keys, n_vals, d=64, layers=2, heads=4):
        super().__init__()
        self.emb = Embed(n_keys, n_vals, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_vals))

    def forward(self, keys, vals_in):
        x = self.emb(keys, vals_in)
        for b in self.blocks:
            x = b(x)
        return self.out(x)


# ----------------------------------------------------------------------- LSTM
class LSTM(nn.Module):
    def __init__(self, n_keys, n_vals, d=64, layers=2):
        super().__init__()
        self.emb = Embed(n_keys, n_vals, d)
        self.rnn = nn.LSTM(d, d, layers, batch_first=True)
        self.out = nn.Linear(d, n_vals)

    def forward(self, keys, vals_in):
        return self.out(self.rnn(self.emb(keys, vals_in))[0])


# ---------------------------------------------------------- Fast-weight memory
class FastWeight(nn.Module):
    """A slow feedforward net programs a fast weight matrix M [dk, dv].

    rule='hebb' : M_t = lam * M_{t-1} + beta * k v^T          (Schmidhuber 1991/92 style,
                  learned decay; with lam=1 this is causal linear attention)
    rule='delta': M_t = M_{t-1} + beta * k (v - M_{t-1}^T k)^T (error-correcting overwrite,
                  as in Schlag et al. 2021)
    Read: r_t = M_t^T q_t.
    """

    def __init__(self, n_keys, n_vals, d=64, dm=64, rule="delta"):
        super().__init__()
        self.rule, self.dm = rule, dm
        self.emb = Embed(n_keys, n_vals, d)
        self.slow = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.to_k, self.to_v, self.to_q = nn.Linear(d, dm), nn.Linear(d, dm), nn.Linear(d, dm)
        self.to_beta = nn.Linear(d, 1)
        self.decay = nn.Parameter(torch.tensor(4.0))  # sigmoid(4) ~ 0.98
        self.out = nn.Sequential(nn.Linear(d + dm, 2 * d), nn.GELU(), nn.Linear(2 * d, n_vals))

    def forward(self, keys, vals_in):
        h = self.slow(self.emb(keys, vals_in))
        k = F.normalize(self.to_k(h), dim=-1)
        q = F.normalize(self.to_q(h), dim=-1)
        v = self.to_v(h)
        beta = torch.sigmoid(self.to_beta(h))
        B, T, _ = h.shape
        M = h.new_zeros(B, self.dm, self.dm)
        lam = torch.sigmoid(self.decay)
        reads = []
        for t in range(T):
            kt, vt, bt = k[:, t], v[:, t], beta[:, t]
            if self.rule == "delta":
                old = torch.einsum("bkv,bk->bv", M, kt)
                M = M + torch.einsum("bk,bv->bkv", bt * kt, vt - old)
            else:
                M = lam * M + torch.einsum("bk,bv->bkv", bt * kt, vt)
            reads.append(torch.einsum("bkv,bk->bv", M, q[:, t]))
        return self.out(torch.cat([h, torch.stack(reads, 1)], -1))


def build(name, n_keys, n_vals):
    return {
        "transformer": lambda: Transformer(n_keys, n_vals, d=64, layers=2),
        "lstm": lambda: LSTM(n_keys, n_vals, d=96, layers=2),
        "fw_hebb": lambda: FastWeight(n_keys, n_vals, rule="hebb"),
        "fw_delta": lambda: FastWeight(n_keys, n_vals, rule="delta"),
    }[name]()
