"""
ay/training/metrics.py — Evaluation metrics for AY surrogates.

Everything here is framework-light (torch + numpy + scipy) and side-effect free,
so it can be reused by both the training validation loop and the standalone
``evaluate.py`` without pulling in the model or the data loaders.

Metrics provided
----------------
* ``rel_l2``            — scale-invariant relative L2 error of a field.
* ``R2Accumulator``     — exact one-pass (streaming) coefficient of determination
                          per output channel, so R² can be computed over an
                          entire split without holding every prediction in RAM.
* ``force_coefficients``— lift/drag coefficients from a surface pressure integral
                          (the headline AirFRANS aerodynamic metric).
* ``spearman``          — rank correlation of predicted vs true coefficients
                          across cases (the AirFRANS ρ_L metric).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch


# ── Field error ────────────────────────────────────────────────────────────────

def rel_l2(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    """Relative L2 error ‖pred − gt‖ / ‖gt‖ over a whole field tensor.

    Scale-invariant: ``rel_l2(a/c, b/c) == rel_l2(a, b)``, so no per-case
    free-stream normalisation is needed on top of it.
    """
    num = torch.linalg.vector_norm(pred - gt)
    den = torch.linalg.vector_norm(gt) + eps
    return float(num / den)


# ── Streaming R² (coefficient of determination) ────────────────────────────────

class R2Accumulator:
    """Exact one-pass R² per output channel.

    R² = 1 − SS_res / SS_tot, with
        SS_res = Σ (pred − gt)²
        SS_tot = Σ (gt − mean(gt))²  =  Σ gt² − n·mean(gt)²

    Both sums are accumulated incrementally in float64, so the whole validation
    or test split can be streamed one case at a time without ever materialising
    the full prediction array. Channels are kept separate (e.g. 3 velocity comps,
    1 pressure, 1 nut) and can be grouped afterwards.
    """

    def __init__(self) -> None:
        self.n:    int = 0
        self.sum:  Optional[np.ndarray] = None   # Σ gt           [C]
        self.sumsq: Optional[np.ndarray] = None  # Σ gt²          [C]
        self.sumres: Optional[np.ndarray] = None # Σ (pred-gt)²   [C]

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        p = pred.detach().reshape(-1, pred.shape[-1]).double().cpu().numpy()
        g = gt.detach().reshape(-1, gt.shape[-1]).double().cpu().numpy()
        if self.sum is None:
            c = g.shape[1]
            self.sum    = np.zeros(c)
            self.sumsq  = np.zeros(c)
            self.sumres = np.zeros(c)
        self.n     += g.shape[0]
        self.sum   += g.sum(0)
        self.sumsq += (g * g).sum(0)
        self.sumres += ((p - g) ** 2).sum(0)

    def per_channel(self, eps: float = 1e-12) -> np.ndarray:
        """R² for each channel; channels with ~zero variance return 0.0."""
        if self.sum is None or self.n == 0:
            return np.array([])
        mean   = self.sum / self.n
        ss_tot = self.sumsq - self.n * mean * mean
        ss_tot = np.where(ss_tot < eps, np.nan, ss_tot)
        r2 = 1.0 - self.sumres / ss_tot
        return np.nan_to_num(r2, nan=0.0)

    def reduce_(self, device: torch.device) -> None:
        """All-reduce the accumulator state across DDP ranks in-place.

        Call after the validation loop on each rank, before ``grouped()``
        or ``per_channel()``.  No-op when ``torch.distributed`` is not
        initialized or this rank processed zero cases.
        """
        import torch.distributed as dist
        if not dist.is_initialized() or self.sum is None:
            return
        n_t  = torch.tensor([float(self.n)], dtype=torch.float64, device=device)
        s_t  = torch.from_numpy(self.sum).to(device=device, dtype=torch.float64)
        sq_t = torch.from_numpy(self.sumsq).to(device=device, dtype=torch.float64)
        r_t  = torch.from_numpy(self.sumres).to(device=device, dtype=torch.float64)
        for t in (n_t, s_t, sq_t, r_t):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        self.n      = int(n_t.item())
        self.sum    = s_t.cpu().numpy()
        self.sumsq  = sq_t.cpu().numpy()
        self.sumres = r_t.cpu().numpy()

    def grouped(self, groups: Dict[str, slice]) -> Dict[str, float]:
        """Aggregate channel R² into named groups (e.g. {'u': slice(0,3)}).

        A group's R² is computed from its pooled SS_res / SS_tot, which is the
        correct multi-component definition (not a mean of per-channel R²).
        """
        out: Dict[str, float] = {}
        if self.sum is None or self.n == 0:
            return {k: float("nan") for k in groups}
        mean   = self.sum / self.n
        ss_tot = self.sumsq - self.n * mean * mean
        for name, sl in groups.items():
            tot = float(ss_tot[sl].sum())
            res = float(self.sumres[sl].sum())
            out[name] = 1.0 - res / tot if tot > 1e-12 else float("nan")
        return out


# ── Aerodynamic force coefficients ─────────────────────────────────────────────

def force_coefficients(
    p:           torch.Tensor,   # [N, 1] or [N]  kinematic pressure field
    surf_normal: torch.Tensor,   # [N, 3]         outward unit normals (0 off-surface)
    surf_weight: torch.Tensor,   # [N]            arc-length weights (0 off-surface)
    u_inf:       float,
    aoa_deg:     float,
    chord:       float = 1.0,
) -> Tuple[float, float]:
    """Lift and drag coefficients from the surface pressure integral.

    F = ∮ (−p · n) dl  is approximated as  Σ_i (−p_i) n_i w_i over surface nodes
    (non-surface nodes carry w_i = 0, so summing over all nodes is equivalent).

    Because AirFRANS pressure is kinematic (p/ρ), the force is already per unit
    density, and ρ cancels against the dynamic-pressure denominator, so

        C_L = L / (½ U∞² c),   C_D = D / (½ U∞² c),   c = chord.

    Lift is the force component perpendicular to the free stream, drag the
    component along it (free-stream direction = (cos α, sin α)). This is the
    pressure contribution only — wall-shear (friction) is omitted, which is the
    dominant-term convention for surrogate C_L comparison and cancels in the
    relative C_L error and in the rank-based ρ_L.
    """
    p_flat = p.reshape(-1).double()
    n      = surf_normal.double()
    w      = surf_weight.reshape(-1).double()

    force = (-(p_flat * w).unsqueeze(-1) * n).sum(0)   # [3]
    fx, fy = float(force[0]), float(force[1])

    a = math.radians(aoa_deg)
    lift =  -fx * math.sin(a) + fy * math.cos(a)
    drag =   fx * math.cos(a) + fy * math.sin(a)

    q = 0.5 * (u_inf ** 2) * chord
    if q < 1e-12:
        return float("nan"), float("nan")
    return lift / q, drag / q


# ── Rank correlation (ρ_L) ──────────────────────────────────────────────────────

def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Fractional (average) ranks, 0-based: ties share the mean of the
    positions they occupy — the same convention as ``scipy.stats.rankdata``
    (minus 1). Plain double-argsort assigns ties arbitrary distinct ranks,
    which biases Spearman's ρ."""
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    starts = np.concatenate(([0.0], np.cumsum(counts)[:-1].astype(np.float64)))
    return (starts + (counts - 1) / 2.0)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two 1-D arrays.

    Sign-invariant aerodynamic metric: a globally flipped normal convention
    flips predicted and true coefficients identically, leaving ρ unchanged.
    Returns NaN when fewer than two finite pairs are available.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return float("nan")
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(a[mask], b[mask])
        return float(rho)
    except Exception:
        # manual fallback: Pearson correlation of the (tie-averaged) ranks
        ar = _average_ranks(a[mask])
        br = _average_ranks(b[mask])
        ar -= ar.mean(); br -= br.mean()
        denom = math.sqrt(float((ar * ar).sum()) * float((br * br).sum()))
        return float((ar * br).sum() / denom) if denom > 0 else float("nan")
