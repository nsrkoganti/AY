"""
ay/model/transolver.py — Transolver (physics-slice attention)

Instead of attending over all N nodes (O(N²)), nodes are first soft-assigned
to S physics slices, attention runs on the S tokens (O(S²)), then broadcast back.

Each block:
  1. Route each node → fine slices (n_slices) + coarse slices (n_slices//2)
     via softmax (paper-faithful). Optional Gumbel-Softmax noise during
     training (``gumbel_routing=True``) for discrete-like routing — an
     extension, NOT in the original Transolver, off by default.
  2. Aggregate weighted node features into slice tokens.
  3. Multi-head self-attention on all S tokens with geometry-aware bias.
  4. Broadcast slice outputs back to nodes.
  5. FFN residual.

Routing weights are cached across load steps to save compute.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from ay import defaults as D


class PhysicsAttention(nn.Module):
    """
    Dual-scale routing: fine slices (local) + coarse slices (global).

    Parameters
    ----------
    d_model  : latent width
    n_slices : number of fine physics slices
    n_heads  : attention heads  (d_model must be divisible by n_heads)
    """

    def __init__(self, d_model: int, n_slices: int, n_heads: int,
                 gumbel_routing: bool = False) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_sf    = n_slices
        self.n_sc    = max(n_slices // 2, 4)
        self.n_st    = self.n_sf + self.n_sc
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.gumbel_routing = gumbel_routing

        self.route_fine   = nn.Linear(d_model, self.n_sf)
        self.route_coarse = nn.Linear(d_model, self.n_sc)

        self.to_qkv   = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.geom_bias_w = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x:             torch.Tensor,                    # [N, d_model]
        coords:        torch.Tensor,                    # [N, 3]
        tau:           float = 1.0,
        cached:        Optional[torch.Tensor] = None,   # [N, n_st] or None
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        N  = x.size(0)
        Sf, Sc, St = self.n_sf, self.n_sc, self.n_st

        # ── routing ──────────────────────────────────────────────────
        if cached is not None and cached.size(1) == St:
            w_f = cached[:, :Sf]
            w_c = cached[:, Sf:]
        else:
            lf = self.route_fine(x)
            lc = self.route_coarse(x)
            if self.training and self.gumbel_routing:
                gf = -torch.log(-torch.log(torch.rand_like(lf) + 1e-20) + 1e-20)
                gc = -torch.log(-torch.log(torch.rand_like(lc) + 1e-20) + 1e-20)
                w_f = torch.softmax((lf + gf) / tau, dim=-1)
                w_c = torch.softmax((lc + gc) / tau, dim=-1)
            else:
                w_f = torch.softmax(lf / tau, dim=-1)
                w_c = torch.softmax(lc / tau, dim=-1)

        weights = torch.cat([w_f, w_c], dim=-1)        # [N, St]

        # ── aggregate into slice tokens ───────────────────────────────
        sf = w_f.sum(0, keepdim=True).t().clamp(min=1e-8)  # [Sf, 1]
        sc = w_c.sum(0, keepdim=True).t().clamp(min=1e-8)  # [Sc, 1]

        tok_f = (w_f.t() @ x) / sf                     # [Sf, d_model]
        tok_c = (w_c.t() @ x) / sc                     # [Sc, d_model]
        tokens = torch.cat([tok_f, tok_c], dim=0)       # [St, d_model]

        cen_f = (w_f.t() @ coords) / sf                 # [Sf, 3]
        cen_c = (w_c.t() @ coords) / sc                 # [Sc, 3]
        centroids = torch.cat([cen_f, cen_c], dim=0)    # [St, 3]

        # geometry-aware attention bias (nearby tokens attend more)
        diff = centroids.unsqueeze(0) - centroids.unsqueeze(1)   # [St, St, 3]
        dist = (diff.pow(2).sum(-1) + 1e-8).sqrt()               # [St, St]
        bias = -F.softplus(self.geom_bias_w) * dist              # [St, St]

        # ── multi-head self-attention on slice tokens ─────────────────
        H, Dh = self.n_heads, self.d_head
        qkv = self.to_qkv(tokens)
        q = qkv[:, :self.d_model].view(St, H, Dh).permute(1, 0, 2)
        k = qkv[:, self.d_model:2*self.d_model].view(St, H, Dh).permute(1, 0, 2)
        v = qkv[:, 2*self.d_model:].view(St, H, Dh).permute(1, 0, 2)

        attn_mask = bias.unsqueeze(0).to(q.dtype)                # [1, St, St]
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        tok_out = ctx.permute(1, 0, 2).contiguous().view(St, self.d_model)

        # ── broadcast back to nodes ───────────────────────────────────
        out = 0.5 * (w_f @ tok_out[:Sf] + w_c @ tok_out[Sf:])
        return self.out_proj(out), weights


class TransolverBlock(nn.Module):
    def __init__(self, d_model: int, n_slices: int, n_heads: int, dropout: float = 0.0,
                 gumbel_routing: bool = False) -> None:
        super().__init__()
        self.norm1   = nn.LayerNorm(d_model)
        self.attn    = PhysicsAttention(d_model, n_slices, n_heads, gumbel_routing)
        self.norm2   = nn.LayerNorm(d_model)
        self.ffn     = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.SiLU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x:      torch.Tensor,
        coords: torch.Tensor,
        tau:    float = 1.0,
        cached: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, routing = self.attn(self.norm1(x), coords, tau, cached)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, routing


class Transolver(nn.Module):
    """
    Stack of TransolverBlocks.

    Parameters
    ----------
    d_model   : latent width
    n_slices  : fine physics slices per block
    n_heads   : attention heads
    n_layers  : number of blocks
    dropout   : residual dropout (0 = off; >0 enables MC-Dropout UQ at inference)
    gumbel_routing : add Gumbel noise to slice routing during training
                     (extension over the original Transolver; default off)
    """

    def __init__(
        self,
        d_model:  int   = D.D_MODEL,
        n_slices: int   = D.N_SLICES,
        n_heads:  int   = D.N_HEADS,
        n_layers: int   = D.N_TRANSOLVER,
        dropout:  float = 0.0,
        gumbel_routing: bool = D.GUMBEL_ROUTING,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransolverBlock(d_model, n_slices, n_heads, dropout, gumbel_routing)
             for _ in range(n_layers)]
        )

    def forward(
        self,
        x:               torch.Tensor,
        coords:          torch.Tensor,
        tau:             float = 1.0,
        cached_routings: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        routings = []
        for i, block in enumerate(self.blocks):
            cached = cached_routings[i] if cached_routings is not None else None
            x, r = block(x, coords, tau, cached)
            routings.append(r)
        return x, routings
