"""A continuous learned basis on a periodic box with grid-aware projection."""

import math
from dataclasses import dataclass
from itertools import product

import torch
from torch import Tensor, nn


@dataclass
class Frame:
    phi: Tensor  # [points, modes]
    project: Tensor  # [modes, points]
    grad: Tensor  # [dimension, points, modes]
    features: Tensor  # positional features for attention only


def frequencies(dim: int, pairs: int) -> list[tuple[int, ...]]:
    """Choose one representative of each pair k,-k in order of frequency."""
    if dim not in (1, 2):
        raise ValueError("Supported spatial dimensions are 1 and 2")
    radius = pairs if dim == 1 else math.ceil(math.sqrt(pairs))
    grid = product(range(-radius, radius + 1), repeat=dim)
    positive = (p for p in grid if p > (0,) * dim)
    return sorted(positive, key=lambda p: sum(x * x for x in p))[:pairs]


class PeriodicBasis(nn.Module):
    """Learn a graph over low Fourier modes with a trainable high-frequency tail.

    Orthonormalize against the continuous uniform probability measure. The same
    coefficients and orientation therefore have the same meaning on every mesh.
    """

    def __init__(self, modes: int, dim: int):
        super().__init__()
        if modes < 3:
            raise ValueError("Use at least three modes")
        self.modes = modes
        self.register_buffer(
            "freq", torch.tensor(frequencies(dim, modes - 1), dtype=torch.float32)
        )
        self.tail = nn.Parameter(torch.randn(modes - 1, modes) * 0.002)

    def mixing(self) -> Tensor:
        eye = torch.eye(self.modes, device=self.tail.device, dtype=self.tail.dtype)
        raw = torch.cat([eye, self.tail])
        chol = torch.linalg.cholesky(raw.T @ raw)
        return torch.linalg.solve_triangular(chol, raw.T, upper=False).T

    def dictionary(self, x: Tensor):
        phase = x @ self.freq.T
        co, si = math.sqrt(2) * phase.cos(), math.sqrt(2) * phase.sin()
        values = torch.stack([co, si], -1).flatten(1)
        # d/dx cos(k.x) = -k sin(k.x), d/dx sin(k.x) = k cos(k.x).
        slopes = torch.stack([-si, co], -1).flatten(1)
        grad = self.freq.T.repeat_interleave(2, -1)[:, None] * slopes
        return (
            torch.cat([torch.ones_like(x[:, :1]), values], 1),
            torch.nn.functional.pad(grad, (1, 0)),
        )

    def evaluate(self, x: Tensor) -> Tensor:
        return self.dictionary(x)[0] @ self.mixing()

    def forward(self, x: Tensor, weights: Tensor | None = None) -> Frame:
        if x.ndim != 2 or x.shape[1] != self.freq.size(1) or len(x) < self.modes:
            raise ValueError("Need [N, dim] coordinates spanning the retained modes")
        if weights is None:
            weights = x.new_full((len(x),), 1 / len(x))
        elif (
            weights.shape != (len(x),)
            or not torch.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError("Supply one finite positive weight per point")
        dictionary, derivatives = self.dictionary(x)
        mixing = self.mixing()
        phi = dictionary @ mixing
        weighted = phi.T * (weights / weights.sum())
        # Weighted least squares, also for irregular input samples.
        project = torch.linalg.solve(weighted @ phi, weighted)
        return Frame(
            phi, project, derivatives @ mixing, torch.cat([x.cos(), x.sin()], 1)
        )
