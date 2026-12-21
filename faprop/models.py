"""Functional propagators. No weights are indexed by simulation step or loop."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .networks import add_context, correspondence, count, matched_mlp, mlp
from .solvers import integrate
from .spatial import Frame, PeriodicBasis


@dataclass(frozen=True)
class Variant:
    generator: str
    interaction: str
    local: bool


VARIANTS = {
    "0": Variant("zero", "fa", True),
    "A": Variant("structured", "none", True),
    "B": Variant("structured", "fa", False),
    "C": Variant("structured", "fa", True),
    "D": Variant("system", "none", True),
    "E": Variant("system", "fa", True),
    "F": Variant("free", "fa", True),
    "G": Variant("structured", "static", True),
}
BASELINES = ("FNO", "FA", "SSNO")


def structured(raw: Tensor) -> Tensor:
    """Split one matrix into skew transport and negative semidefinite decay."""
    skew = (raw - raw.mT) * 0.5
    sym = (raw + raw.mT) * 0.5
    return skew - sym @ sym.mT


class Generator(nn.Module):
    def __init__(self, kind: str, k: int, rank: int):
        super().__init__()
        self.kind, self.k = kind, k
        if kind == "system":
            # Predict the two coefficient banks from system metadata only.
            self.context = nn.Linear(1, 2 * k * rank)
            # Keep the initial correction small even for nearly singular key banks.
            nn.init.normal_(self.context.weight, std=0.015)
            nn.init.normal_(self.context.bias, std=0.015)
        elif kind == "zero":
            self.register_buffer("zeros", torch.zeros(k, k))
        else:
            self.raw = nn.Parameter(0.1 * torch.randn(k, k) / math.sqrt(k))

    def forward(self, nu: Tensor) -> Tensor:
        if self.kind == "zero":
            return self.zeros
        if self.kind == "system":
            banks = self.context(10 * nu.reshape(-1, 1))
            q, k = banks.view(-1, 2, self.k, banks.shape[-1] // (2 * self.k)).unbind(1)
            return structured(correspondence(q, k))
        return self.raw if self.kind == "free" else structured(self.raw)


class Propagator(nn.Module):
    def __init__(self, name: str, dim: int, modes: int, budget: int, varying: bool):
        super().__init__()
        self.variant = spec = VARIANTS[name]
        self.varying = varying
        width = max(8, math.isqrt(budget) // 5)
        rank = min(16, modes)
        self.basis = PeriodicBasis(modes, dim)
        self.generator = Generator(spec.generator, modes, rank)
        features = dim + 1 + int(varying)  # u, gradient, optional system coefficient
        if spec.interaction == "fa":
            self.qk = mlp(features + 2 * dim, 2 * rank, width, width)
        if spec.interaction == "static":
            self.mix = nn.Parameter(torch.eye(modes))
        if spec.interaction != "none":
            if spec.local:
                self.value = mlp(features, 1, width, width)
            else:
                self.value = matched_mlp(self, features, 1, budget)
        if spec.local:
            self.local = matched_mlp(self, features, 1, budget)

    def force(self, c: Tensor, mesh: Frame, nu: Tensor | None) -> Tensor:
        # c: [B,k,1]. All transforms operate on the same spatial frame.
        u = mesh.phi @ c
        du = torch.einsum("dnk,bk->bnd", mesh.grad, c[..., 0])
        features = add_context(torch.cat([u, du], -1), nu)
        result = torch.zeros_like(c)
        if self.variant.local:
            result = mesh.project @ self.local(features)
        if self.variant.interaction == "none":
            return result
        if self.variant.interaction == "fa":
            pos = mesh.features.expand(len(c), -1, -1)
            qk = self.qk(torch.cat([features, pos], -1))
            q, k = (mesh.project @ qk).chunk(2, -1)
            mix = correspondence(q, k)
        else:
            mix = self.mix
        return result + mix @ (mesh.project @ self.value(features))

    def forward(
        self,
        u0: Tensor,
        x: Tensor,
        nu: Tensor,
        h: float,
        steps: int,
        method: str = "picard",
        m: int = 1,
        diagnostics: bool = False,
        weights: Tensor | None = None,
        query: Tensor | None = None,
    ):
        """u0 [B,N], x [N,d], nu [B]. Returns [B,steps,N_out] and defects."""
        mesh = self.basis(x, weights)
        c0 = mesh.project @ u0.unsqueeze(-1)
        A = self.generator(nu)
        context = nu if self.varying else None
        path, defects = integrate(
            c0,
            A,
            lambda z: self.force(z, mesh, context),
            h,
            steps,
            method,
            m,
            diagnostics,
        )
        decode = mesh.phi if query is None else self.basis.evaluate(query)
        return path[..., 0] @ decode.T, defects


def build_model(name: str, dim=1, modes=17, budget=16384, varying=False):
    """One real-scalar budget for every model, including the learned basis."""
    if name in VARIANTS:
        model = Propagator(name, dim, modes, budget, varying)
    elif name in BASELINES:
        from .baselines import baseline

        model = baseline(name, dim, modes, budget, varying)
    else:
        raise ValueError(f"Unknown architecture {name}")
    if count(model) != budget:
        raise RuntimeError(f"{name} has {count(model)} parameters, expected {budget}")
    return model
