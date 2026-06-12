"""
ay/model/gno.py — Graph Neural Operator (GNO)

Multi-scale continuous-kernel message passing.
Mesh-invariant: the kernel κ(f_i, f_j, e_ij) operates on arbitrary unstructured graphs.

Fine graph  → N nodes  (full k-NN mesh)
Coarse graph → 256 supernodes (scatter-mean pooled)

Forward:
  fine GNO layers → pool → coarse GNO layers → unpool → concat → Linear
"""

import warnings

import torch
import torch.nn as nn
from typing import List, Optional

from ay import defaults as D


# ── Scatter utilities ────────────────────────────────────────────────────────

def scatter_add(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros(n, src.size(1))
    out.index_add_(0, index, src)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    agg   = scatter_add(src, index, n)
    count = src.new_zeros(n, 1)
    count.index_add_(0, index, src.new_ones(src.size(0), 1))
    return agg / count.clamp(min=1.0)


# ── Single GNO layer ─────────────────────────────────────────────────────────

class GNOLayer(nn.Module):
    """
    One GNO message-passing step.

    kernel_mlp : [f_i, f_j, e_ij] → κ ∈ R^d_model    (continuous kernel)
    value_mlp  : f_j → v                               (value projection)
    message    : κ * v
    aggregate  : scatter_mean over source nodes
    update     : pre-norm residual + FFN
    """

    def __init__(self, d_model: int, d_edge: int, kernel_hidden: int = D.GNO_KERNEL_HIDDEN) -> None:
        super().__init__()
        self.kernel_mlp = nn.Sequential(
            nn.Linear(2 * d_model + d_edge, kernel_hidden),
            nn.SiLU(),
            nn.Linear(kernel_hidden, d_model),
        )
        self.value_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x:          torch.Tensor,   # [N, d_model]
        edge_index: torch.Tensor,   # [E, 2]  col0=src, col1=dst
        edge_attr:  torch.Tensor,   # [E, d_edge]
    ) -> torch.Tensor:
        N   = x.size(0)
        src = edge_index[:, 0]
        dst = edge_index[:, 1]

        # drop out-of-range edges (degenerate small meshes). Warn so corrupt
        # edge_index isn't silently masked; fixed message → printed once per
        # process by the default warnings filter, not per forward pass.
        valid = (src < N) & (dst < N)
        if not valid.all():
            warnings.warn(
                "GNOLayer: dropping out-of-range edges (edge_index references "
                "nodes >= N); check graph construction.", RuntimeWarning)
            src, dst, edge_attr = src[valid], dst[valid], edge_attr[valid]

        # Neighbour aggregation. The value is read from the *neighbour* (dst) and
        # scattered onto the *node* (src): over edge (i=src, j=dst) this delivers
        # neighbour j's value to node i — the correct convention. NB scattering by
        # dst here (while value stays x[dst]) would aggregate each node's OWN value,
        # which is the real inversion. All graphs in this repo are bidirectional, so
        # which endpoint is labelled src vs dst drops no neighbours either way.
        kappa = self.kernel_mlp(torch.cat([x[src], x[dst], edge_attr], dim=-1))
        msg   = kappa * self.value_mlp(x[dst])         # value from neighbour (dst)
        agg   = scatter_mean(msg, src, N)              # aggregate onto node (src)

        h   = self.norm1(x + agg)
        out = self.norm2(h + self.update_mlp(h))
        return out


# ── Multi-scale GNO ──────────────────────────────────────────────────────────

class GNO(nn.Module):
    """
    Parameters
    ----------
    d_model         : latent width
    d_edge          : edge feature dimension (default 7)
    n_fine          : fine-level GNO layers
    n_coarse        : coarse-level GNO layers
    kernel_hidden   : hidden size of κ MLP
    """

    def __init__(
        self,
        d_model:       int = D.D_MODEL,
        d_edge:        int = D.D_EDGE,
        n_fine:        int = D.N_GNN_FINE,
        n_coarse:      int = D.N_GNN_COARSE,
        kernel_hidden: int = D.GNO_KERNEL_HIDDEN,
    ) -> None:
        super().__init__()
        self.fine_layers   = nn.ModuleList(
            [GNOLayer(d_model, d_edge, kernel_hidden) for _ in range(n_fine)]
        )
        self.coarse_layers = nn.ModuleList(
            [GNOLayer(d_model, d_edge, kernel_hidden) for _ in range(n_coarse)]
        )
        self.pool_proj   = nn.Linear(d_model, d_model)
        self.unpool_proj = nn.Linear(d_model * 2, d_model)

    def forward(
        self,
        x:                 torch.Tensor,   # [N, d_model]
        edge_index:        torch.Tensor,   # [E_fine, 2]
        edge_attr:         torch.Tensor,   # [E_fine, d_edge]
        coarse_edge_index: torch.Tensor,   # [E_coarse, 2]
        coarse_edge_attr:  torch.Tensor,   # [E_coarse, d_edge]
        node_to_coarse:    torch.Tensor,   # [N]  cluster assignment
        n_coarse:          Optional[int] = None,  # pass from the loader to avoid
                                                  # a GPU sync / compile graph break
    ) -> torch.Tensor:                     # [N, d_model]
        # 1. Fine layers
        for layer in self.fine_layers:
            x = layer(x, edge_index, edge_attr)
        h_fine = x

        # 2. Pool fine → coarse
        if n_coarse is None:
            # Fallback: .item() forces a device→host sync every forward and a
            # torch.compile graph break; callers should supply n_coarse,
            # computed on the CPU tensor before transfer.
            n_coarse = int(node_to_coarse.max().item()) + 1
        h_coarse = self.pool_proj(scatter_mean(h_fine, node_to_coarse, n_coarse))

        # 3. Coarse layers
        for layer in self.coarse_layers:
            h_coarse = layer(h_coarse, coarse_edge_index, coarse_edge_attr)

        # 4. Unpool: broadcast coarse back to fine, fuse
        h_up  = h_coarse[node_to_coarse]                        # [N, d_model]
        out   = self.unpool_proj(torch.cat([h_fine, h_up], dim=-1))
        return out
