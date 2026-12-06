"""A compact Kolmogorov-Arnold layer (Liu et al., 2024) for the Deep BSDE integrand.

Each edge carries its own univariate function: a SiLU branch plus a cubic B-spline on a
fixed uniform grid. A layer output is the sum of its incoming edge functions.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class KANLayer(nn.Module):
    def __init__(self, inputs, outputs, grid=5, span=(-2.0, 2.0)):
        super().__init__()
        self.grid, self.low, self.step = grid, span[0], (span[1] - span[0]) / grid
        self.base = nn.Linear(inputs, outputs)
        self.spline = nn.Parameter(0.1 * torch.randn(outputs, inputs, grid + 3) / inputs**0.5)

    def basis(self, x):
        """Uniform cubic B-spline basis, shape (..., inputs, grid + 3).

        Inside the span exactly four basis functions are non-zero, given in closed form by
        the position ``u`` within the cell. Outside the span the basis is zero, so only the
        SiLU branch acts there.
        """
        position = (x - self.low) / self.step
        cell = position.floor().clamp(0, self.grid - 1)
        u = position - cell
        inside = ((position >= 0) & (position < self.grid)).to(x.dtype)
        v = 1 - u
        local = torch.stack(
            (v**3, 3 * u**3 - 6 * u**2 + 4, -3 * u**3 + 3 * u**2 + 3 * u + 1, u**3), dim=-1
        ) * (inside / 6).unsqueeze(-1)
        index = cell.long().unsqueeze(-1) + torch.arange(4, device=x.device)
        zeros = torch.zeros(*x.shape, self.grid + 3, dtype=x.dtype, device=x.device)
        return zeros.scatter(-1, index, local)

    def forward(self, x):
        basis = self.basis(x).flatten(start_dim=-2)  # (..., inputs * coefficients)
        return self.base(F.silu(x)) + basis @ self.spline.flatten(start_dim=1).T


def kan_features(inputs, width):
    """Two KAN layers. Inputs outside the spline span fall back to the SiLU branch."""
    return nn.Sequential(KANLayer(inputs, width), KANLayer(width, width))


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())
