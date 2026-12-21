"""Adapted from xjffff/FUNCATTN, commit e7daa0f71633f9881a23f40f80f20b23928ab5d6.

Burgers-Super-Res/model/simple_transformer.py (FunctionalMap_Attention_Irregular_Mesh)
PDE-StandardBenchmark/model/Functional_attention.py (FunctionalMap_Attention_Structured_Mesh_2D)
Copyright (c) 2026 Jiefang Xiao. MIT license in FUNCATTN_LICENSE.txt.

The author layers share the same pooling and dual solve. Preserve the original
parameter names for direct comparisons, while deriving the grid at runtime.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class AttentionMesh:
    """Geometry cached for the rollout. The attention assignments are never cached."""

    position: Tensor | None = None
    side: int | None = None
    order: Tensor | None = None
    undo: Tensor | None = None
    weights: Tensor | None = None


def attention_mesh(x: Tensor, weights: Tensor | None = None) -> AttentionMesh:
    """Use the Burgers position channel or recover a square grid in Cartesian order."""
    mesh = AttentionMesh()
    if weights is not None:
        mesh.weights = (weights / weights.mean())[None, None, :, None]
    if x.shape[1] == 1:
        mesh.position = x / math.tau
        return mesh
    n = math.isqrt(len(x))
    if n * n == len(x):
        # Also handles stratified jitter and permuted samples, one per cell.
        cells = (x * (n / math.tau) + 1.0e-5).floor().long()
        keys, order = (cells[:, 0] * n + cells[:, 1]).sort()
        if torch.equal(keys, torch.arange(len(x), device=x.device)):
            mesh.side, mesh.order, mesh.undo = n, order, order.argsort()
    return mesh


def dual_map(
    q: Tensor, k: Tensor, alpha: Tensor, identity: Tensor | None = None
) -> Tensor:
    """The upstream dual ridge solve, with a learnable sigmoid mixing fraction."""
    a = alpha.sigmoid()
    gram = k.mT @ k
    if identity is None:
        identity = torch.eye(k.shape[-1], device=k.device, dtype=k.dtype)
    return q @ torch.linalg.solve((1 - a) * gram + a * identity, k.mT)


@dataclass(frozen=True)
class AttentionSize:
    width: int
    heads: int
    basis: int


def attention_size(dim, budget, heads=None, basis=None):
    """Scale the embedding to the budget independently of the time-state rank."""
    heads = (1 if dim == 1 else 8) if heads is None else heads
    if basis is None:
        # Reserve room for a full shared static correspondence in control G.
        basis = min(64 if dim == 1 else 32, math.isqrt(budget) // 2)
    if heads < 1 or basis < 2:
        raise ValueError(
            "Use positive --fa-heads and at least two --fa-basis functions"
        )
    target = math.isqrt(budget // (32 if dim == 1 else 64))
    width = max(1, target // heads) * heads
    if width < 2 or width**2 > budget:
        raise ValueError("Invalid FA width. Increase --params or reduce --fa-heads.")
    return AttentionSize(width, heads, basis)


class FunctionalAttention(nn.Module):
    """Official Burgers (1D) and structured NS (2D) layer operations.

    Return field features, with an optional correspondence for inspection.
    A static matrix replaces only the Q/K solve in the G control.
    """

    def __init__(self, dim: int, size: AttentionSize, static: bool = False):
        super().__init__()
        width, heads, basis = size.width, size.heads, size.basis
        if dim not in (1, 2) or width % heads:
            raise ValueError("Use dimension 1 or 2 and width divisible by heads")
        self.dim, self.heads, self.dim_head = dim, heads, width // heads
        self.size = size
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        if dim == 1:
            self.in_proj = nn.Linear(width + 1, width, bias=False)
            self.in_project_fx = nn.Linear(width + 1, width, bias=False)
            self.in_project_slice = nn.Linear(self.dim_head, basis, bias=False)
            nn.init.orthogonal_(self.in_project_slice.weight)
            self.out_proj = nn.Linear(width, width, bias=False)
        else:
            self.in_project_x = nn.Conv2d(width, width, 3, padding=1)
            self.in_project_fx = nn.Conv2d(width, width, 3, padding=1)
            self.in_project_basis = nn.Linear(self.dim_head, basis)
            nn.init.orthogonal_(self.in_project_basis.weight)
            self.to_out = nn.Sequential(nn.Linear(width, width), nn.Dropout(0.0))
        if static:
            self.mix = nn.Parameter(torch.eye(basis))
        else:
            self.mix = None
            self.register_buffer("I_d", torch.eye(self.dim_head).unsqueeze(0))
            self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
            self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
            self.alpha = nn.Parameter(
                torch.full((1, heads, 1, 1), 2.0) if dim == 1 else torch.tensor(0.0)
            )
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)

    def _convolve(self, z, mesh):
        b, n, d = z.shape
        if mesh.side is None:
            # No grid adjacency. Use single-site, zero-padded convolutions,
            # i.e. the same pointwise linear maps on all unordered samples.
            grid = z.reshape(b * n, d, 1, 1)
        else:
            grid = z[:, mesh.order].transpose(1, 2).reshape(b, d, mesh.side, mesh.side)

        def project(layer):
            values = layer(grid).permute(0, 2, 3, 1).reshape(b, n, d)
            return values if mesh.undo is None else values[:, mesh.undo]

        return project(self.in_project_x), project(self.in_project_fx)

    def pool(self, z: Tensor, mesh: AttentionMesh):
        """Produce the per-head adaptive basis [B,H,N,G] and tokens [B,H,G,D]."""
        b, n, _ = z.shape
        if self.dim == 1:
            inputs = torch.cat([z, mesh.position.expand(b, -1, -1)], -1)
            logits, values = self.in_proj(inputs), self.in_project_fx(inputs)
            project = self.in_project_slice
        else:
            logits, values = self._convolve(z, mesh)
            project = self.in_project_basis

        def heads(x):
            return x.reshape(b, n, self.heads, self.dim_head).transpose(1, 2)

        basis = (project(heads(logits)) / self.temperature.clamp(0.1, 5.0)).softmax(-1)
        measure = basis if mesh.weights is None else basis * mesh.weights
        tokens = (measure.mT @ heads(values)) / (measure.sum(-2).unsqueeze(-1) + 1.0e-5)
        return basis, tokens

    def forward(self, z: Tensor, mesh: AttentionMesh, *, return_map=False):
        basis, tokens = self.pool(z, mesh)
        C = self.mix
        if C is None:
            C = dual_map(self.to_q(tokens), self.to_k(tokens), self.alpha, self.I_d)
            if self.dim == 2:
                # PDE-StandardBenchmark/exp_ns.py sets solve_half=True.
                C = 0.5 * C
        y = basis @ (C @ self.to_v(tokens))
        y = y.transpose(1, 2).flatten(2)
        out = self.out_proj(y) if self.dim == 1 else self.to_out(y)
        return (out, C) if return_map else out


class FunctionalBlock(nn.Module):
    """Budget-sized encoder using the Burgers or NS training script defaults."""

    def __init__(self, dim, size):
        super().__init__()
        self.attention = FunctionalAttention(dim, size)
        # The upstream Burgers command leaves --layer-norm off.
        self.norm1 = nn.LayerNorm(size.width) if dim == 2 else nn.Identity()
        self.norm2 = nn.LayerNorm(size.width) if dim == 2 else nn.Identity()
        inner = (2 if dim == 1 else 1) * size.width
        self.ff = nn.Sequential(
            nn.Linear(size.width, inner),
            nn.ReLU() if dim == 1 else nn.GELU(),
            nn.Linear(inner, size.width),
        )

    def forward(self, x, mesh):
        x = x + self.attention(self.norm1(x), mesh)
        return x + self.ff(self.norm2(x))
