"""
ay/training/cfd_config.py — Hyperparameters for AirFRANS / CFD training.
"""
from dataclasses import dataclass
from typing import Optional

from ay import defaults as D


@dataclass
class AYCFDConfig:
    # ── Architecture (defaults centralised in ay/defaults.py) ─────────
    in_dim:            int   = D.IN_DIM
    coord_dim:         int   = D.COORD_DIM
    n_freqs:           int   = D.N_FREQS
    d_model:           int   = D.D_MODEL
    d_edge:            int   = D.D_EDGE
    n_gnn_fine:        int   = D.N_GNN_FINE
    n_gnn_coarse:      int   = D.N_GNN_COARSE
    gno_kernel_hidden: int   = D.GNO_KERNEL_HIDDEN
    n_slices:          int   = D.N_SLICES
    n_heads:           int   = D.N_HEADS
    n_transolver:      int   = D.N_TRANSOLVER
    dropout:           float = 0.0
    gumbel_routing:    bool  = D.GUMBEL_ROUTING
    coord_scale:       float = 10.0  # divide raw coords by this before encoding

    # ── Training ──────────────────────────────────────────────────────
    epochs:        int   = 500
    lr:            float = 5e-5
    weight_decay:  float = 1e-4
    grad_clip:     float = 1.0
    accum_steps:   int   = 8        # gradient accumulation (effective batch)
    warmup_epochs: int   = 10       # linear LR warmup

    # Loss weights: loss = rel_u + pressure_weight * rel_p + nut_weight * rel_nut
    pressure_weight: float = 0.5
    nut_weight:      float = 0.3

    # ── Data ──────────────────────────────────────────────────────────
    data_root:  str           = "./data/airfrans/Dataset"
    out_dir:    str           = "./checkpoints"
    n_nodes:    int           = 25000    # nodes per case after subsampling
    num_workers: int          = 4
    cache_dir:  Optional[str] = None     # disk cache for pre-built graphs
