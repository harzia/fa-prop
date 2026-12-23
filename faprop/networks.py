"""Shared network primitives and exact matching by dense hidden widths."""

import math
from functools import cache

import torch
from torch import Tensor, nn


def count(module: nn.Module) -> int:
    """Number of trainable real scalars. Complex weights count twice."""
    return sum(
        p.numel() * (2 if p.is_complex() else 1)
        for p in module.parameters()
        if p.requires_grad
    )


@cache
def widths(inputs: int, outputs: int, budget: int) -> tuple[int, int, int, bool]:
    """Solve the parameter-count equation for three roughly balanced layers."""
    scale = math.isqrt(max(0, budget // 2))
    best = None
    for a in range(4, 2 * scale + 1):
        for b in range(4, 2 * scale + 1):
            left = budget - (inputs + 1) * a - (a + 1) * b - outputs
            # For scalar-to-scalar MLPs the all-biased count + 1 factors
            # as (a+c+1)(b+2), excluding prime totals. Allow a bias-free
            # third hidden transform as well, keeping every dense weight.
            for bias in (True, False):
                c, rem = divmod(left, b + int(bias) + outputs)
                if rem or not 4 <= c <= 2 * scale:
                    continue
                candidate = (max(a, b, c) - min(a, b, c), a, b, c, bias)
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        raise ValueError(
            f"Cannot build {inputs} -> {outputs} MLP with {budget} "
            "remaining weights. Increase --params or reduce --modes."
        )
    return best[1:]


def mlp(inputs: int, outputs: int, *hidden: int) -> nn.Sequential:
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(inputs, width), nn.SiLU()])
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


def matched_mlp(owner: nn.Module, inputs: int, outputs: int, budget: int):
    """Build the last branch from the budget left by the other branches."""
    hidden = widths(inputs, outputs, budget - count(owner))
    a, b, c, bias = hidden
    owner.matched_widths = (a, b, c)
    owner.third_bias = bias
    return nn.Sequential(
        nn.Linear(inputs, a),
        nn.SiLU(),
        nn.Linear(a, b),
        nn.SiLU(),
        nn.Linear(b, c, bias=bias),
        nn.SiLU(),
        nn.Linear(c, outputs),
    )


def correspondence(
    q: Tensor, k: Tensor, ridge: float = 0.02, *, prior="zero", norm="none"
) -> Tensor:
    """Fit Q ≈ M K with a ridge penalty on M or on M - I.

    Normalize each projected mode over features. No learned affine parameters
    are introduced. The generator and standalone FA keep the zero prior.
    """
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    if prior not in ("zero", "identity"):
        raise ValueError("Unknown correspondence prior")
    if norm not in ("none", "rms", "layer"):
        raise ValueError("Unknown Q/K normalization")
    if norm != "none":

        def normalize(t):
            if norm == "layer":
                t = t - t.mean(dim=-1, keepdim=True)
            return t * torch.rsqrt(t.square().mean(dim=-1, keepdim=True) + 1e-5)

        q, k = normalize(q), normalize(k)
    if prior == "identity" and q.size(-2) != k.size(-2):
        raise ValueError("Identity prior requires equal input and output modes")
    identity = torch.eye(k.size(-2), device=k.device, dtype=k.dtype)
    target = q - k if prior == "identity" else q
    update = torch.linalg.solve(k @ k.mT + ridge * identity, k @ target.mT).mT
    return identity + update if prior == "identity" else update


def add_context(x: Tensor, nu: Tensor | None) -> Tensor:
    """Same known coefficient features for every model on varying systems."""
    if nu is None:
        return x
    feature = (10 * nu).reshape(-1, 1, 1).expand(x.size(0), x.size(1), 1)
    return torch.cat([x, feature], -1)
