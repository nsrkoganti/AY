"""
ay/model/ay_model.py — AYModel

Fourier Position Encoding → GNO → Transolver → head.

Two modes:
  'fea' : regression head → disp [N,3] + stress [N,6]  (physical units after denorm)
  'cfd' : CFD head         → u [N,3], p [N,1], nut [N,1]  (physical units after denorm)

Both modes standardise their targets via persistent mean/std buffers: the head
predicts ~O(1) values and the model denormalises to physical units. This keeps
the head well-conditioned even when fields span many orders of magnitude
(pressure ~1e3 Pa vs nut ~1e-3 m²/s), and makes the zero-init head predict the
training-mean field at step 0 instead of zero.

Pure data-driven surrogate. No PRNN, no GRU, no PINN.
Goal: validate the encoder stack before adding physics components.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union

from ay import defaults as D
from .encoding   import FourierEncoding
from .gno        import GNO
from .transolver import Transolver


# ── CFD head — three separate MLPs (u, p, nut) ───────────────────────────────

class CFDHead(nn.Module):
    """
    Separate MLP per output field so gradients don't interfere.
    d_model → 2*d_model → output_size  (SiLU activations)
    """
    def __init__(self, d_model: int) -> None:
        super().__init__()
        h = d_model * 2
        self.u_head   = nn.Sequential(nn.Linear(d_model, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))
        self.p_head   = nn.Sequential(nn.Linear(d_model, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.nut_head = nn.Sequential(nn.Linear(d_model, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        for head in (self.u_head, self.p_head, self.nut_head):
            nn.init.normal_(head[-1].weight, std=0.01)
            nn.init.zeros_(head[-1].bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.u_head(x), self.p_head(x), self.nut_head(x)


# ── Main model ────────────────────────────────────────────────────────────────

class AYModel(nn.Module):
    """
    Parameters
    ----------
    in_dim          : node feature dimension (21 for FEA / AirFRANS)
    coord_dim       : spatial dims (3)
    n_freqs         : Fourier frequencies
    d_model         : latent width throughout
    d_edge          : edge feature dim (7)
    n_gnn_fine      : GNO fine layers
    n_gnn_coarse    : GNO coarse layers
    gno_kernel_hidden: GNO kernel MLP hidden size
    n_slices        : Transolver physics slices
    n_heads         : Transolver attention heads
    n_transolver    : Transolver blocks
    mode            : 'fea' (disp+stress) or 'cfd' (u, p, nut)
    dropout         : residual dropout; >0 enables MC-Dropout UQ
    gumbel_routing  : Gumbel noise on Transolver slice routing during training
                      (extension over the original paper; default off)
    """

    def __init__(
        self,
        in_dim:            int   = D.IN_DIM,
        coord_dim:         int   = D.COORD_DIM,
        n_freqs:           int   = D.N_FREQS,
        d_model:           int   = D.D_MODEL,
        d_edge:            int   = D.D_EDGE,
        n_gnn_fine:        int   = D.N_GNN_FINE,
        n_gnn_coarse:      int   = D.N_GNN_COARSE,
        gno_kernel_hidden: int   = D.GNO_KERNEL_HIDDEN,
        n_slices:          int   = D.N_SLICES,
        n_heads:           int   = D.N_HEADS,
        n_transolver:      int   = D.N_TRANSOLVER,
        mode:              str   = 'fea',   # 'fea' or 'cfd'
        dropout:           float = 0.0,
        gumbel_routing:    bool  = D.GUMBEL_ROUTING,
        coord_scale:       float = 1.0,
    ) -> None:
        super().__init__()

        assert mode in ('fea', 'cfd'), f"mode must be 'fea' or 'cfd', got '{mode}'"
        self.mode    = mode
        self.d_model = d_model
        # Coords are divided by coord_scale before Fourier encoding and Transolver
        # routing. AirFRANS coords are in metres with farfield at ±50 m; with the
        # default scale=10 of FourierEncoding's B matrix, raw coords give
        # xB ~ N(0,500) → sin/cos white noise far from the airfoil. Dividing by
        # coord_scale=10 brings farfield into ±5, giving xB ~ N(0,50) — meaningful.
        self.register_buffer("_coord_scale", torch.tensor(float(coord_scale)))

        # ── Encoder stack ─────────────────────────────────────────────
        self.fourier   = FourierEncoding(coord_dim, n_freqs, d_model)
        self.feat_proj = nn.Linear(in_dim, d_model)

        self.gno = GNO(
            d_model=d_model, d_edge=d_edge,
            n_fine=n_gnn_fine, n_coarse=n_gnn_coarse,
            kernel_hidden=gno_kernel_hidden,
        )
        self.transolver = Transolver(
            d_model=d_model, n_slices=n_slices,
            n_heads=n_heads, n_layers=n_transolver,
            dropout=dropout, gumbel_routing=gumbel_routing,
        )

        # ── Head ──────────────────────────────────────────────────────
        if mode == 'fea':
            out_dim = 9   # disp[3] + stress[6]
            self.register_buffer("out_mean", torch.zeros(out_dim))
            self.register_buffer("out_std",  torch.ones(out_dim))
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.SiLU(),
                nn.Linear(d_model * 2, out_dim),
            )
            nn.init.normal_(self.head[-1].weight, std=0.01)
            nn.init.zeros_(self.head[-1].bias)
        else:
            self.cfd_head = CFDHead(d_model)
            # Target-standardisation buffers (identity until set_cfd_norm()).
            for name, dim in (("u", 3), ("p", 1), ("nut", 1)):
                self.register_buffer(f"cfd_{name}_mean", torch.zeros(dim))
                self.register_buffer(f"cfd_{name}_std",  torch.ones(dim))

    # ── Output normalisation ──────────────────────────────────────────

    @torch.no_grad()
    def set_output_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """FEA: set disp+stress [9] standardisation."""
        self.out_mean.copy_(mean.to(self.out_mean))
        self.out_std.copy_(std.clamp(min=1e-8).to(self.out_std))

    @torch.no_grad()
    def set_cfd_norm(self, stats: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> None:
        """CFD: set per-field standardisation. ``stats`` maps 'u'/'p'/'nut' →
        (mean, std). The head then predicts standardised values and the model
        denormalises to physical units in forward()."""
        for name, (mean, std) in stats.items():
            getattr(self, f"cfd_{name}_mean").copy_(mean.reshape(-1).to(getattr(self, f"cfd_{name}_mean")))
            getattr(self, f"cfd_{name}_std").copy_(std.reshape(-1).clamp(min=1e-8).to(getattr(self, f"cfd_{name}_std")))

    # ── Encoder ───────────────────────────────────────────────────────

    def encode(
        self,
        coords:            torch.Tensor,
        node_feat:         torch.Tensor,
        edge_index:        torch.Tensor,
        edge_attr:         torch.Tensor,
        coarse_edge_index: torch.Tensor,
        coarse_edge_attr:  torch.Tensor,
        node_to_coarse:    torch.Tensor,
        tau:               float = 1.0,
        cached_routings:   Optional[List[torch.Tensor]] = None,
        n_coarse:          Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        coords_norm = coords / self._coord_scale
        x = self.fourier(coords_norm) + self.feat_proj(node_feat)
        if coords_norm.dtype != x.dtype:
            coords_norm      = coords_norm.to(x.dtype)
            edge_attr        = edge_attr.to(x.dtype)
            coarse_edge_attr = coarse_edge_attr.to(x.dtype)
        x = self.gno(x, edge_index, edge_attr, coarse_edge_index,
                     coarse_edge_attr, node_to_coarse, n_coarse)
        x, routings = self.transolver(x, coords_norm, tau, cached_routings)
        return x, routings

    # ── Forward ───────────────────────────────────────────────────────

    def forward(
        self,
        coords:            torch.Tensor,
        node_feat:         torch.Tensor,
        edge_index:        torch.Tensor,
        edge_attr:         torch.Tensor,
        coarse_edge_index: torch.Tensor,
        coarse_edge_attr:  torch.Tensor,
        node_to_coarse:    torch.Tensor,
        tau:               float = 1.0,
        n_coarse:          Optional[int] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        FEA mode → [N, 9]  physical units
        CFD mode → dict with keys 'u' [N,3], 'p' [N,1], 'nut' [N,1]

        ``n_coarse`` (number of coarse supernodes) is optional but should be
        supplied from the loader: it avoids a device→host sync per forward.
        """
        latent, _ = self.encode(
            coords, node_feat, edge_index, edge_attr,
            coarse_edge_index, coarse_edge_attr, node_to_coarse, tau,
            n_coarse=n_coarse,
        )
        if self.mode == 'fea':
            z = self.head(latent)
            return z * self.out_std + self.out_mean
        else:
            u, p, nut = self.cfd_head(latent)
            u   = u   * self.cfd_u_std   + self.cfd_u_mean
            p   = p   * self.cfd_p_std   + self.cfd_p_mean
            nut = nut * self.cfd_nut_std + self.cfd_nut_mean
            return {'u': u, 'p': p, 'nut': nut}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
