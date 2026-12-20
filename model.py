"""Two-level, action-free JEPA with surprise-driven segments.

Level 1: frame encoder + short-window predictor of the next frame's target
embedding. Targets come from a slowly-updated (EMA) copy of the encoder with
stop-gradient, as in I-JEPA / V-JEPA. (A no-stop-gradient VICReg version made the
encoder discard the ball's colour, i.e. exactly the unpredictable information
that surprise depends on.)
Surprise: level-1 prediction error, thresholded causally against running statistics.
Level 2: pools level-1 target embeddings between boundaries into one vector per
segment and predicts the next segment's pooled vector. No pixels are reconstructed.

modes
  flat     - level 1 only, but with a full-context GRU predictor (baseline)
  flat_tf  - level 1 only, with a full-context causal Transformer predictor (baseline)
  fixed    - level 2 on fixed-length segments (baseline, H-JEPA-style stride)
  surprise - level 2 on segments cut where level 1 is surprised (ours)
  oracle   - level 2 on ground-truth event boundaries (upper bound)
"""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class Encoder(nn.Module):
    def __init__(self, res, d):
        super().__init__()
        chans, layers, c_in = [32, 64, 128, 128, 128], [], 3
        for i in range(int(math.log2(res)) - 2):  # downsample to 4x4
            layers += [nn.Conv2d(c_in, chans[i], 3, 2, 1), nn.GroupNorm(8, chans[i]), nn.GELU()]
            c_in = chans[i]
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(c_in * 16, d)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


class LocalPredictor(nn.Module):
    """Causal conv predictor that only sees the last `window` embeddings."""

    def __init__(self, d, h, window):
        super().__init__()
        self.k = max(2, window // 2)
        self.c1, self.c2 = nn.Conv1d(d, h, self.k), nn.Conv1d(h, h, self.k)
        self.out = nn.Linear(h, d)

    def forward(self, z):
        x = z.transpose(1, 2)
        x = F.gelu(self.c1(F.pad(x, (self.k - 1, 0))))
        x = F.gelu(self.c2(F.pad(x, (self.k - 1, 0))))
        return self.out(x.transpose(1, 2))


def dilate(mask, tol):
    return F.max_pool1d(mask.float()[:, None], 2 * tol + 1, 1, tol)[:, 0] > 0


def rope(x):
    """Rotary position embedding on [B, heads, T, D]: attention then depends on relative distance."""
    T, D = x.shape[-2], x.shape[-1]
    freqs = 1.0 / (10000 ** (torch.arange(0, D, 2, device=x.device) / D))
    ang = torch.arange(T, device=x.device)[:, None] * freqs[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class RopeBlock(nn.Module):
    """Pre-norm causal Transformer block with rotary positions (same size as the sinusoidal one)."""
    def __init__(self, d, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class CausalTransformer(nn.Module):
    def __init__(self, d_in, h, layers):
        super().__init__()
        self.h, self.inp = h, nn.Linear(d_in, h)
        layer = nn.TransformerEncoderLayer(h, 4, 4 * h, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)

    def forward(self, x):
        T, dev = x.shape[1], x.device
        pos = torch.arange(T, device=dev)[:, None] / (10000 ** (torch.arange(0, self.h, 2, device=dev) / self.h))
        pe = torch.stack([pos.sin(), pos.cos()], -1).flatten(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)
        return self.tf(self.inp(x) + pe, mask=causal)


class HJEPA(nn.Module):
    def __init__(self, mode, res, n_colours, lag, d=64, h=256, window=8, stride=12, tau=4.0, ema=0.99,
                 tf_layers=2, supervised=False, boundary_weight=1.0, l2="gru", floor=0.0, pos="sin"):
        super().__init__()
        assert mode in ("flat", "flat_tf", "fixed", "surprise", "oracle")
        # flat baselines get a wider predictor so they have about as many parameters as the two-level models
        if mode == "flat":
            h = 416
        elif mode == "flat_tf":
            h = 160
        self.mode, self.h, self.stride, self.tau, self.lag, self.l2 = mode, h, stride, tau, lag, l2
        self.pos = pos
        ctx_h, self.floor = h, floor
        self.ema, self.supervised, self.boundary_weight = ema, supervised, boundary_weight
        self.enc = Encoder(res, d)
        self.enc_target = copy.deepcopy(self.enc).requires_grad_(False)
        if mode == "flat_tf":
            self.inp1 = nn.Linear(d, h)
            layer = nn.TransformerEncoderLayer(h, 4, 4 * h, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            self.head1 = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, d))
            if pos == "rope":
                self.tf1 = nn.Sequential(*[RopeBlock(h) for _ in range(tf_layers)])
            else:
                self.tf1 = nn.TransformerEncoder(layer, tf_layers)
        elif mode == "flat":
            self.gru1, self.head1 = nn.GRU(d, h, batch_first=True), nn.Linear(h, d)
        else:
            self.pred1 = LocalPredictor(d, h, window)
            self.enc2 = nn.Sequential(nn.Linear(d + 1, h), nn.GELU(), nn.Linear(h, d))
            if l2 == "tf":  # level 2 as a causal Transformer over events
                ctx_h = 160
                self.seq2 = CausalTransformer(d, ctx_h, tf_layers)
                self.head2 = nn.Sequential(nn.LayerNorm(ctx_h), nn.Linear(ctx_h, d))
            else:
                self.seq2, self.head2 = nn.GRU(d, h, batch_first=True), nn.Linear(h, d)
        # running centre / spread of level-1 error, so the threshold follows the encoder as it trains
        self.register_buffer("err_med", torch.zeros(()))
        self.register_buffer("err_mad", torch.ones(()))
        self.register_buffer("err_max", torch.ones(()))
        self.register_buffer("stats_init", torch.zeros((), dtype=torch.bool))
        # read-out probes, trained on detached features only (never shape the model)
        self.probe_next = nn.Sequential(nn.Linear(ctx_h + d, 256), nn.GELU(), nn.Linear(256, n_colours))
        self.probe_cur = nn.Linear(d, n_colours)

    @torch.no_grad()
    def update_target(self):
        for p, q in zip(self.enc.parameters(), self.enc_target.parameters()):
            q.lerp_(p, 1 - self.ema)

    def boundaries(self, surprise):
        """Causal: a frame is a boundary if its error is far above the running norm
        and the previous frame was not already one."""
        if self.training:
            med = surprise.median()
            mad = (surprise - med).abs().median()
            if not self.stats_init:
                self.err_med.copy_(med); self.err_mad.copy_(mad); self.err_max.copy_(surprise.max()); self.stats_init.fill_(True)
            else:
                self.err_med.lerp_(med, 0.01); self.err_mad.lerp_(mad, 0.01); self.err_max.lerp_(surprise.max(), 0.01)
        score = (surprise - self.err_med) / (1.4826 * self.err_mad + 1e-8)
        b = score > self.tau
        if self.floor > 0:  # also require a sizeable spike (cf. SUNTA's peak prominence), so that
            b &= surprise > self.floor * self.err_max  # tiny wobbles in very predictable video are ignored
        b[:, 0] = False
        b[:, 1:] &= ~b[:, :-1].clone()
        return b

    def forward(self, frames, bounce, colour, index):
        B, T = frames.shape[:2]
        x = frames.flatten(0, 1)
        z = self.enc(x).view(B, T, -1)
        with torch.no_grad():  # prediction targets: EMA encoder, normalised, no gradient
            zt = self.enc_target(x)
            zt = F.layer_norm(zt, zt.shape[-1:]).view(B, T, -1)

        # ---- level 1: predict the next frame embedding
        if self.mode == "flat_tf" and self.pos == "rope":
            hseq = self.tf1(self.inp1(z))
            pred = self.head1(hseq)
        elif self.mode == "flat_tf":
            pos = torch.arange(T, device=z.device)[:, None] / (10000 ** (torch.arange(0, self.h, 2, device=z.device) / self.h))
            pe = torch.stack([pos.sin(), pos.cos()], -1).flatten(1)
            causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=z.device), 1)
            hseq = self.tf1(self.inp1(z) + pe, mask=causal)
            pred = self.head1(hseq)
        elif self.mode == "flat":
            hseq, _ = self.gru1(z)
            pred = self.head1(hseq)
        else:
            pred = self.pred1(z)
        err = (pred[:, :-1] - zt[:, 1:]).pow(2).mean(-1)  # [B,T-1], err[t] is for frame t+1
        loss1 = err.mean()
        surprise = F.pad(err.detach(), (1, 0))  # indexed by the frame that was mispredicted
        pb = self.boundaries(surprise)
        if self.boundary_weight != 1:  # ablation: upweight the level-1 loss on surprising frames
            loss1 = (err * (1 + (self.boundary_weight - 1) * pb[:, 1:].float())).mean()

        # ---- level 2: predict the next segment embedding
        loss2, n_seg = z.new_zeros(()), z.new_zeros(())
        if self.mode.startswith("flat"):
            long_ctx = hseq
        else:
            if self.mode == "surprise":
                cut = pb
            elif self.mode == "oracle":
                cut = bounce
            else:
                cut = (torch.arange(T, device=z.device) % self.stride == 0).expand(B, T).clone()
                cut[:, 0] = False
            seg = cut.long().cumsum(1).clamp(max=max(T // 4, 8) - 1)  # segment id of each frame
            N = int(seg.max()) + 1
            zd = zt  # level 2 reads level-1 targets; no gradient flows back into level 1
            sums = zd.new_zeros(B, N, zd.shape[-1]).scatter_add_(1, seg[..., None].expand_as(zd), zd)
            count = zd.new_zeros(B, N).scatter_add_(1, seg, torch.ones_like(seg, dtype=zd.dtype))
            valid = count > 0
            count = count.clamp(min=1)
            pooled = sums / count[..., None]  # one vector per segment
            u = self.enc2(torch.cat([pooled, count.log()[..., None] / 5], -1))
            H = self.seq2(u) if self.l2 == "tf" else self.seq2(u)[0]
            m = valid[:, 1:].float()
            e2 = (self.head2(H)[:, :-1] - pooled[:, 1:]).pow(2).mean(-1)
            loss2 = (e2 * m).sum() / m.sum().clamp(min=1)
            # what level 2 knew before the current segment began
            Hprev = F.pad(H, (0, 0, 1, 0))[:, :N]
            long_ctx = Hprev.gather(1, seg[..., None].expand(-1, -1, H.shape[-1]))
            n_seg = valid.float().sum(1).mean()

        # ---- probes on detached features
        ctx = torch.cat([long_ctx, zt], -1)
        if not self.supervised:  # supervised=True is a sanity check only: labels then train the model
            ctx = ctx.detach()
        sel = bounce[:, 1:] & (index[:, 1:] >= self.lag)  # frame just before a predictable bounce
        logit_next, tgt_next = self.probe_next(ctx[:, :-1][sel]), colour[:, 1:][sel]
        logit_cur = self.probe_cur(zt)
        probe_loss = F.cross_entropy(logit_next, tgt_next) + F.cross_entropy(logit_cur.flatten(0, 1), colour.flatten())

        tol = 2
        tp_p = (pb & dilate(bounce, tol)).sum().float()
        tp_r = (bounce & dilate(pb, tol)).sum().float()
        prec, rec = tp_p / pb.sum().clamp(min=1), tp_r / bounce.sum().clamp(min=1)
        stats = {
            "loss1": loss1.detach(), "loss2": loss2.detach(),
            "next_colour_acc": (logit_next.argmax(-1) == tgt_next).float().mean(),
            "cur_colour_acc": (logit_cur.argmax(-1) == colour).float().mean(),
            "boundary_precision": prec, "boundary_recall": rec,
            "boundary_f1": 2 * prec * rec / (prec + rec).clamp(min=1e-8),
            "segments_per_seq": n_seg, "true_bounces_per_seq": bounce.float().sum(1).mean(),
        }
        return loss1 + loss2 + probe_loss, stats
