"""Bouncing-ball video with long-range colour dependency.

Our own re-implementation of the idea behind SUNTA's Bouncing Ball task
(arXiv 2607.02087), not their code or exact rule: a ball bounces in a box and
changes colour at every bounce. The first LAG colours are random; after that
    colour[n] = (colour[n - LAG] + 1) mod K
so predicting the next colour needs memory reaching LAG bounces back.
Consecutive colours always differ, so every bounce is visible.
"""
import math
import torch

K = 5
LAG = 6
PALETTE = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1]], dtype=torch.float)


def _colour_sequences(B, n, device, gen, lag):
    """[B, n] colour indices following the rule above, consecutive ones distinct."""
    n = max(n, lag + 1)
    c = torch.zeros(B, n, dtype=torch.long, device=device)
    todo = torch.ones(B, dtype=torch.bool, device=device)
    while todo.any():
        init = torch.randint(K, (B, 1), device=device, generator=gen)
        steps = torch.randint(1, K, (B, lag - 1), device=device, generator=gen)
        init = torch.cat([init, steps], 1).cumsum(1) % K  # consecutive distinct
        c[todo, :lag] = init[todo]
        # need colour[lag] = colour[0]+1 to differ from colour[lag-1]
        todo = (c[:, 0] + 1) % K == c[:, lag - 1]
    for i in range(lag, n):
        c[:, i] = (c[:, i - lag] + 1) % K
    return c


def make_batch(B, T, res, device, gen=None, radius=0.09, lag=LAG, speed=1.0):
    """Returns
    frames [B,T,3,res,res] float in [0,1]
    bounce [B,T] bool   - True at the first frame showing a new colour
    colour [B,T] long   - colour index of the ball in each frame
    index  [B,T] long   - how many bounces have happened so far
    """
    L = 1 - 2 * radius  # span the ball centre can travel
    p0 = torch.rand(B, 2, device=device, generator=gen) * L
    speed = speed * (0.03 + 0.04 * torch.rand(B, 1, device=device, generator=gen))  # speed<1: fewer bounces per frame
    ang = 2 * math.pi * torch.rand(B, 1, device=device, generator=gen)
    v = speed * torch.cat([ang.cos(), ang.sin()], 1)
    t = torch.arange(T, device=device, dtype=torch.float)
    q = p0[:, None, :] + v[:, None, :] * t[None, :, None]  # unfolded position [B,T,2]
    m = torch.remainder(q, 2 * L)
    pos = L - (m - L).abs() + radius  # reflected position in [r, 1-r]
    walls = torch.floor(q / L).abs().long()  # wall hits so far, per axis

    bounce = torch.zeros(B, T, dtype=torch.bool, device=device)
    bounce[:, 1:] = (walls[:, 1:] != walls[:, :-1]).any(-1)
    index = bounce.long().cumsum(1)
    colour = _colour_sequences(B, int(index.max()) + 1, device, gen, lag).gather(1, index)

    xs = (torch.arange(res, device=device, dtype=torch.float) + 0.5) / res
    dx = xs[None, None, None, :] - pos[:, :, 0][:, :, None, None]
    dy = xs[None, None, :, None] - pos[:, :, 1][:, :, None, None]
    inten = torch.sigmoid((radius - (dx ** 2 + dy ** 2).sqrt()) * res * 2)  # [B,T,res,res]
    frames = inten[:, :, None] * PALETTE.to(device)[colour][:, :, :, None, None]
    return frames, bounce, colour, index
