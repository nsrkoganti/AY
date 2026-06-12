"""
ay/defaults.py — Single source of truth for architecture hyperparameters.

These constants were previously duplicated as literal defaults across the two
config dataclasses (config.py, cfd_config.py), the model constructors
(ay_model.py, encoding.py, gno.py) and the train.py argparse block. Centralising
them here means a change to (say) the latent width or edge-feature dimension is
made in exactly one place and cannot drift between the configs and the modules.
"""

# ── Encoder / model geometry ──────────────────────────────────────────────────
IN_DIM:            int = 21    # node feature width (FEA + AirFRANS share this)
COORD_DIM:         int = 3     # spatial dims (x, y, z)
N_FREQS:           int = 128   # random Fourier frequencies
D_MODEL:           int = 256   # latent width throughout the stack
D_EDGE:            int = 7     # edge feature dim (dx,dy,dz,len,len_norm,0,0)

# ── GNO ───────────────────────────────────────────────────────────────────────
N_GNN_FINE:        int = 6
N_GNN_COARSE:      int = 3
GNO_KERNEL_HIDDEN: int = 128
N_COARSE:          int = 256   # coarse supernodes for GNO pooling

# ── Transolver ────────────────────────────────────────────────────────────────
N_SLICES:          int = 64
N_HEADS:           int = 8
N_TRANSOLVER:      int = 8
# Gumbel-Softmax noise on slice routing during training. NOT in the original
# Transolver (ICML 2024), which uses plain softmax slicing — and with a fixed
# tau it creates a train/eval routing mismatch. Off by default (paper-faithful);
# enable via --gumbel_routing to experiment.
GUMBEL_ROUTING:    bool = False
