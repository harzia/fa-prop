"""Integrate dc/dt = A c + F(c). State shape is (batch, modes, channels)."""

from collections.abc import Callable

import torch
from torch import Tensor

SOLVERS = ("euler", "rk4", "trap", "etd1", "etd2", "picard")


def calls_per_step(method: str, m: int) -> int:
    """Count nonlinear evaluations, excluding optional residual probes."""
    if m < 0 or method not in SOLVERS:
        raise ValueError("Choose a known integrator and a nonnegative iteration count")
    return {"euler": 1, "rk4": 4, "trap": m + 1, "etd1": 1, "etd2": 2, "picard": m + 1}[
        method
    ]


def etd_weights(A: Tensor, h: float) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exp(hA), W0, W1 in one differentiable block exponential.

    The top row of exp([[hA,I,0],[0,0,I],[0,0,0]]) is [exp(hA),phi1,phi2].
    No inverse or eigendecomposition of A, including at repeated zero eigenvalues.
    """
    k = A.shape[-1]
    eye = torch.eye(k, dtype=A.dtype, device=A.device).expand_as(A)
    zero = torch.zeros_like(A)
    block = torch.cat(
        [
            torch.cat([h * A, eye, zero], -1),
            torch.cat([zero, zero, eye], -1),
            torch.cat([zero, zero, zero], -1),
        ],
        -2,
    )
    E, phi1, phi2 = torch.matrix_exp(block)[..., :k, :].split(k, -1)
    return E, h * (phi1 - phi2), h * phi2


def integrate(
    c: Tensor,
    A: Tensor,
    force: Callable[[Tensor], Tensor],
    h: float,
    steps: int,
    method: str = "picard",
    m: int = 1,
    diagnostics: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Return states at h,...,steps*h and optional per-example endpoint defects.

    A can be shared (k,k) or per-system (batch,k,k). The weights are cached
    within this forward pass so autograd always sees the current generator.
    """
    if h <= 0 or steps < 1:
        raise ValueError("h and steps must be positive")
    calls = calls_per_step(method, m)
    if method in ("etd1", "etd2", "picard"):
        E, W0, W1 = etd_weights(A, h)
        rhs = force
    else:

        def rhs(y):
            return A @ y + force(y)

        if method == "trap":
            E = torch.eye(A.size(-1), device=c.device, dtype=c.dtype)
            W0 = W1 = 0.5 * h * E

    states, defects = [], []
    for _ in range(steps):  # Advance physical time only here.
        f = rhs(c)
        if method == "euler":
            c = c + h * f
        elif method == "rk4":
            k2 = rhs(c + (h / 2) * f)
            k3 = rhs(c + (h / 2) * k2)
            k4 = rhs(c + h * k3)
            c = c + (h / 6) * (f + 2 * k2 + 2 * k3 + k4)
        else:
            b = E @ c + W0 @ f
            z = b + W1 @ f
            for _ in range(calls - 1):  # Same endpoint, shared parameters.
                z = b + W1 @ rhs(z)
            if diagnostics:
                with torch.no_grad():
                    error = z - b - W1 @ rhs(z)
                    defects.append(
                        error.flatten(1).norm(dim=1)
                        / z.flatten(1).norm(dim=1).clamp_min(1e-8)
                    )
            c = z
        states.append(c)

    return torch.stack(states, 1), torch.stack(defects, 1) if defects else None
