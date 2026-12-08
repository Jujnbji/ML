"""
The volatility transformer.

Input for one forecast (coin c, end of day t):
    x        (T, n_feat)  hourly feature vectors of the last T hours (continuous, not tokens)
    hour     (T,)         hour of day of each hourly token       -> embedding
    wday     (T,)         weekday of each hourly token           -> embedding
    ctx      (n_ctx,)     HAR-X's inputs (level of the last day / week / month), same for all tokens
    coin, tomorrow        which coin, weekday of the forecast day -> embeddings, same for all tokens

    token k:  h_k = W x_k + E_hour + E_wday + (context) [+ P_k if POSITIONS == "learned"]
    a learned summary token [S] is appended at the end; it reads the window through attention.
    No causal mask: every hour is in the past, all may look at each other (an encoder).
    Positions: "learned" (one vector per position) or "alibi" (attention score minus
    slope_head * distance: a built-in preference for recent hours, different per head).

Output: a CORRECTION g (one number per horizon) to HAR-X in log space:
    log F = log F_HAR-X + g.     The last layer starts at zero, so the untrained model IS HAR-X.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def alibi_slopes(n_heads):
    """Geometric slopes 2^(-8/H), 2^(-16/H), ...: steep heads look at the last hours, flat heads far back."""
    return torch.tensor([2 ** (-8 * (i + 1) / n_heads) for i in range(n_heads)])


class Attention(nn.Module):
    def __init__(self, C, n_heads, dropout):
        super().__init__()
        self.h, self.d = n_heads, C // n_heads
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C)
        self.dropout = dropout
        self.store = False                 # True: keep the summary token's attention weights
        self.last_attn = None

    def forward(self, x, bias):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.d).permute(2, 0, 3, 1, 4)   # each (B, h, T, d)
        if self.store:                                                                # explicit, for plots
            w = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
            if bias is not None:
                w = w + bias
            w = w.softmax(-1)
            self.last_attn = w[:, :, -1, :].detach()                                  # row of [S]: (B, h, T)
            out = w @ v
        else:                                                                         # fast fused version
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                                 dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, C, n_heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.attn = Attention(C, n_heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        x = x + self.drop(self.attn(self.ln1(x), bias))
        return x + self.mlp(self.ln2(x))


class VolTransformer(nn.Module):
    def __init__(self, n_feat, n_ctx, n_coins, window, C=64, n_heads=4, n_layers=4, dropout=0.1,
                 positions="alibi", n_out=2):
        super().__init__()
        self.positions = positions
        self.inp = nn.Linear(n_feat, C)                    # continuous features -> embedding space
        self.hour = nn.Embedding(24, C)
        self.wday = nn.Embedding(7, C)
        self.ctx = nn.Linear(n_ctx, C)
        self.coin = nn.Embedding(n_coins, C)
        self.tomorrow = nn.Embedding(7, C)
        self.summary = nn.Parameter(0.02 * torch.randn(C))   # the [S] token
        T = window + 1
        if positions == "learned":
            self.pos = nn.Parameter(0.02 * torch.randn(T, C))
        else:
            i = torch.arange(T)
            dist = (i[None, :] - i[:, None]).abs().float()                        # |i - j|
            self.register_buffer("bias", -alibi_slopes(n_heads)[:, None, None] * dist)   # (h, T, T)
        self.blocks = nn.ModuleList([Block(C, n_heads, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(C)
        self.head = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, n_out))
        nn.init.zeros_(self.head[-1].weight)              # untrained model = HAR-X
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, hour, wday, ctx, coin, tomorrow):
        """x (B, T, n_feat), hour/wday (B, T), ctx (B, n_ctx), coin/tomorrow (B,) -> correction (B, n_out)"""
        h = self.inp(x) + self.hour(hour) + self.wday(wday)
        h = torch.cat([h, self.summary.expand(len(x), 1, -1)], dim=1)               # [S] last
        h = h + (self.ctx(ctx) + self.coin(coin) + self.tomorrow(tomorrow))[:, None, :]
        bias = None
        if self.positions == "learned":
            h = h + self.pos
        else:
            bias = self.bias
        for block in self.blocks:
            h = block(h, bias)
        return self.head(self.ln(h[:, -1]))