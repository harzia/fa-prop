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


def periodic_weights(x: Tensor) -> Tensor:
    """Periodic trapezoid weights in the original order on the 1D circle."""
    if x.ndim != 2 or x.shape[1] != 1 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Expected finite periodic coordinates [N, 1]")
    points, order = x[:, 0].remainder(math.tau).sort()
    gaps = torch.diff(points, append=points[:1] + math.tau)
    if (gaps <= 0).any():
        raise ValueError("Duplicate periodic observation points")
    return torch.empty_like(points).scatter(0, order, (gaps + gaps.roll(1)) / 2)


def uniform_grid(resolution: int, dim: int, like: Tensor) -> Tensor:
    """Periodic grid in the same Cartesian ordering as Dataset.sample."""
    if resolution < 1:
        raise ValueError("Need positive grid resolution")
    axis = torch.arange(resolution, device=like.device, dtype=torch.float64)
    axis = (axis * (math.tau / resolution)).to(like.dtype)
    return torch.stack(torch.meshgrid(*([axis] * dim), indexing="ij"), -1).reshape(
        -1, dim
    )


def frequencies(dim: int, pairs: int) -> list[tuple[int, ...]]:
    """Choose one representative of each pair k,-k in order of frequency."""
    if dim not in (1, 2):
        raise ValueError("Supported spatial dimensions are 1 and 2")
    radius = pairs if dim == 1 else math.ceil(math.sqrt(pairs))
    grid = product(range(-radius, radius + 1), repeat=dim)
    positive = (p for p in grid if p > (0,) * dim)
    return sorted(positive, key=lambda p: sum(x * x for x in p))[:pairs]


def projection(phi: Tensor, weights: Tensor | None, ridge: float) -> Tensor:
    """Least squares in the discrete probability measure on observed points."""
    if not math.isfinite(ridge) or ridge < 0:
        raise ValueError("Projection ridge must be finite and nonnegative")
    if weights is None:
        weights = phi.new_full((len(phi),), 1 / len(phi))
    elif (
        weights.shape != (len(phi),)
        or not torch.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Supply one finite positive weight per point")
    weighted = phi.T * (weights / weights.sum())
    gram = weighted @ phi
    if ridge:
        gram = gram + ridge * torch.eye(phi.size(1), device=phi.device, dtype=phi.dtype)
    return torch.linalg.solve(gram, weighted)


def fourier_transfer(x, resolution, modes, weights=None, ridge=0.0):
    """Common observation adapter for a separately labelled irregular sweep.

    Fit low modes to the initial samples. Read out the uniform-grid predictions
    by real trigonometric interpolation, retaining even the Nyquist cosine.
    """
    if len(x) < modes:
        raise ValueError("Too few points for Fourier transfer")
    dim = x.size(1)
    grid = uniform_grid(resolution, dim, x)
    freq = x.new_tensor(frequencies(dim, modes // 2))

    def design(points):
        phase = points @ freq.T
        pairs = torch.stack([phase.cos(), phase.sin()], dim=-1).flatten(1)
        return torch.cat([torch.ones_like(points[:, :1]), math.sqrt(2) * pairs], 1)[
            :, :modes
        ]

    encode = design(grid) @ projection(design(x), weights, ridge)
    axis = grid[:resolution, -1]
    k = torch.fft.fftfreq(resolution, d=1 / resolution, device=x.device, dtype=x.dtype)
    # Tensor product of 1D periodic cardinal functions in Cartesian order.
    phase = (x[..., None] - axis)[..., None] * k
    basis = phase.cos().mean(dim=-1)
    decode = basis[:, 0]
    if dim == 2:
        decode = (decode[..., None] * basis[:, 1, None, :]).flatten(1)
    return grid, encode, decode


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

    def forward(
        self, x: Tensor, weights: Tensor | None = None, *, ridge: float = 0.0
    ) -> Frame:
        if x.ndim != 2 or x.shape[1] != self.freq.size(1) or len(x) < self.modes:
            raise ValueError("Need [N, dim] coordinates spanning the retained modes")
        dictionary, derivatives = self.dictionary(x)
        mixing = self.mixing()
        phi = dictionary @ mixing
        project = projection(phi, weights, ridge)
        return Frame(
            phi, project, derivatives @ mixing, torch.cat([x.cos(), x.sin()], 1)
        )
