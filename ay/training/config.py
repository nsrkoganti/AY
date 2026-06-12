"""
ay/training/config.py — All hyperparameters for AYModel.
"""
from dataclasses import dataclass

from ay import defaults as D


@dataclass
class AYConfig:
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

    # ── Training ──────────────────────────────────────────────────────
    epochs:        int   = 100
    lr:            float = 1e-3
    weight_decay:  float = 1e-4
    grad_clip:     float = 1.0
    stress_weight: float = 1.0         # relative weight of stress vs disp loss

    # ── Data ──────────────────────────────────────────────────────────
    data_dir:  str = "./data/processed"
    out_dir:   str = "./checkpoints"
    n_train:   int = 120
    n_val:     int = 20
