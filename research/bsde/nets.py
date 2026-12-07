"""Networks for the value u(t, x) and hedge delta(t, x): an MLP and a Kolmogorov–Arnold network.

The KAN layer follows Liu et al. (2024): every edge carries its own learnable univariate
function, a cubic B-spline on a fixed grid plus a SiLU base term, and nodes only sum.
The B-spline basis is evaluated with the Cox–de Boor recursion, so the network is
twice differentiable in its inputs.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, inputs, outputs=1, width=64, depth=3):
        super().__init__()
        layers, last = [], inputs
        for _ in range(depth):
            layers += [nn.Linear(last, width), nn.SiLU()]
            last = width
        layers.append(nn.Linear(last, outputs))
        self.body = nn.Sequential(*layers)
        self.outputs = outputs

    def forward(self, z):
        out = self.body(z)
        return out.squeeze(-1) if self.outputs == 1 else out


class KANLayer(nn.Module):
    def __init__(self, inputs, outputs, grid_size=8, order=3, grid_range=(-3.0, 3.0)):
        super().__init__()
        h = (grid_range[1] - grid_range[0]) / grid_size
        knots = torch.arange(-order, grid_size + order + 1, dtype=torch.float32) * h + grid_range[0]
        self.register_buffer("grid", knots.expand(inputs, -1).contiguous())
        self.register_buffer("index", torch.arange(knots.numel(), dtype=torch.float32))
        self.h = h
        self.order = order
        self.base = nn.Linear(inputs, outputs)
        self.spline = nn.Parameter(
            torch.randn(outputs, inputs, grid_size + order) * (0.1 / math.sqrt(inputs))
        )

    def bases(self, z):
        """Cubic B-spline bases on the uniform grid (Cox-de Boor with constant denominators).

        In grid units u = (z - g_0) / h, knot j sits at u = j, so every denominator of the
        recursion equals k and the bases are b_j^k = ((u - j) b_j^{k-1} + (j + k + 1 - u)
        b_{j+1}^{k-1}) / k.
        """
        u = ((z - self.grid[0, 0]) / self.h).unsqueeze(-1)
        j = self.index
        b = ((u >= j[:-1]) & (u < j[1:])).to(z.dtype)
        for k in range(1, self.order + 1):
            n = b.shape[-1] - 1
            b = ((u - j[:n]) * b[..., :-1] + (j[k + 1 : k + 1 + n] - u) * b[..., 1:]) / k
        return b

    def forward(self, z):
        b = self.bases(z).flatten(1)
        spline = b @ self.spline.flatten(1).t()
        return self.base(F.silu(z)) + spline


class KAN(nn.Module):
    def __init__(self, inputs, outputs=1, width=16, depth=2, grid_size=8):
        super().__init__()
        self.outputs = outputs
        sizes = [inputs] + [width] * depth + [outputs]
        self.layers = nn.ModuleList(
            KANLayer(a, b, grid_size=grid_size) for a, b in itertools.pairwise(sizes)
        )

    def forward(self, z):
        for layer in self.layers:
            z = layer(z)
        return z.squeeze(-1) if self.outputs == 1 else z


def build(kind, inputs, outputs=1):
    if kind == "mlp":
        return MLP(inputs, outputs)
    if kind == "kan":
        return KAN(inputs, outputs)
    raise ValueError(kind)


def parameter_count(net):
    return sum(p.numel() for p in net.parameters())
