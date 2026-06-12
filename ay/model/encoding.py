"""
ay/model/encoding.py — Fourier Position Encoding

Maps node coordinates [N, 3] → [N, d_model] using random Fourier features.
The random matrix B is fixed (not trained) — only the final linear projection is learned.

  x_i → [sin(B^T x_i), cos(B^T x_i), x_i] → Linear → [N, d_model]
"""

import torch
import torch.nn as nn

from ay import defaults as D


class FourierEncoding(nn.Module):
    """
    Parameters
    ----------
    coord_dim : spatial dimensions (3 for x,y,z)
    n_freqs   : number of random Fourier frequencies
    d_model   : output latent dimension
    scale     : std of random frequency matrix B
    """

    def __init__(
        self,
        coord_dim: int = D.COORD_DIM,
        n_freqs:   int = D.N_FREQS,
        d_model:   int = D.D_MODEL,
        scale:     float = 10.0,
    ) -> None:
        super().__init__()
        B = torch.randn(coord_dim, n_freqs) * scale
        self.register_buffer("B", B)                          # fixed, not trained
        self.proj = nn.Linear(2 * n_freqs + coord_dim, d_model)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords : [N, coord_dim]
        returns: [N, d_model]
        """
        xB  = coords @ self.B                                 # [N, n_freqs]
        ff  = torch.cat([torch.sin(xB), torch.cos(xB), coords], dim=-1)
        return self.proj(ff)                                  # [N, d_model]
