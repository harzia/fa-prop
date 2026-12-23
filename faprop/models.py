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


@dataclass(frozen=True)
class AttentionConfig:
    """Correspondence settings for the nonlinear branch only."""

    rank: int | None = None
    prior: str = "identity"
    ridge: float = 0.02
    norm: str = "none"
    init: str = "independent"

    def resolve_rank(self, dim, modes):
        rank = (
            self.rank if self.rank is not None else min(64 if dim == 2 else 16, modes)
        )
        if not 1 <= rank <= modes:
            raise ValueError("FA rank must be between 1 and the mode count")
        if self.prior not in ("zero", "identity") or self.init not in (
            "independent",
            "matched",
        ):
            raise ValueError("Unknown FA prior or initialization")
        if not math.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("FA ridge must be finite and positive")
        if self.norm not in ("none", "layer", "rms") or (
            self.norm == "layer" and rank == 1
        ):
            raise ValueError("Invalid FA normalization for this rank")
        return rank


VARIANTS = {
    "0": Variant("zero", "fa", True),
    "A": Variant("structured", "none", True),
    "B": Variant("structured", "fa", False),
    "C": Variant("structured", "fa", True),
    "D": Variant("system", "none", True),
    "E": Variant("system", "fa", True),
    "F": Variant("free", "fa", True),
    "G": Variant("structured", "static", True),
    "H": Variant("structured", "coordinates", True),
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
    def __init__(
        self,
        name: str,
        dim: int,
        modes: int,
        budget: int,
        varying: bool,
        attention: AttentionConfig = AttentionConfig(),
    ):
        super().__init__()
        self.variant = spec = VARIANTS[name]
        self.varying = varying
        width = max(8, math.isqrt(budget) // 5)
        self.attention = attention
        self.basis = PeriodicBasis(modes, dim)
        # Varying the nonlinear rank must leave the system generator unchanged.
        self.generator = Generator(spec.generator, modes, min(16, modes))
        features = dim + 1 + int(varying)  # u, gradient, optional system coefficient
        if spec.interaction in ("fa", "coordinates"):
            rank = attention.resolve_rank(dim, modes)
            self.qk = mlp(features + 2 * dim, 2 * rank, width, width)
            if attention.init == "matched":
                # Equal at initialization, independently trainable thereafter.
                with torch.no_grad():
                    for param in self.qk[-1].parameters():
                        param[:rank].copy_(param[rank:])
        if spec.interaction == "static":
            self.mix = nn.Parameter(torch.eye(modes))
        if spec.interaction != "none":
            if spec.local:
                self.value = mlp(features, 1, width, width)
            else:
                self.value = matched_mlp(self, features, 1, budget)
        if spec.local:
            self.local = matched_mlp(self, features, 1, budget)

    def _correspondence(self, features, mesh):
        pos = mesh.features.expand(len(features), -1, -1)
        qk = self.qk(torch.cat([features, pos], -1))
        q, k = (mesh.project @ qk).chunk(2, -1)
        a = self.attention
        return correspondence(q, k, ridge=a.ridge, prior=a.prior, norm=a.norm)

    def _coordinate_mix(self, mesh, nu):
        # Same network as C. Replace (u, grad u) by a fixed periodic field
        # and its gradient so the correspondence cannot see the evolving state.
        co, si = mesh.features.chunk(2, -1)
        field = (co.square() - si.square()).sum(-1, keepdim=True)
        features = torch.cat([field, -4 * co * si], -1) / math.sqrt(co.size(-1))
        features = features.expand(1 if nu is None else len(nu), -1, -1)
        return self._correspondence(add_context(features, nu), mesh)

    def force(
        self, c: Tensor, mesh: Frame, nu: Tensor | None, fixed_mix=None
    ) -> Tensor:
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
            mix = self._correspondence(features, mesh)
        elif self.variant.interaction == "coordinates":
            mix = self._coordinate_mix(mesh, nu) if fixed_mix is None else fixed_mix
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
        integration_x: Tensor | None = None,
        projection_ridge: float = 0.0,
    ):
        """u0 [B,N], x [N,d], nu [B]. Returns [B,steps,N_out] and defects."""
        observation = self.basis(x, weights, ridge=projection_ridge)
        c0 = observation.project @ u0.unsqueeze(-1)
        mesh = observation if integration_x is None else self.basis(integration_x)
        A = self.generator(nu)
        context = nu if self.varying else None
        fixed_mix = (
            self._coordinate_mix(mesh, context)
            if self.variant.interaction == "coordinates"
            else None
        )
        path, defects = integrate(
            c0,
            A,
            lambda z: self.force(z, mesh, context, fixed_mix),
            h,
            steps,
            method,
            m,
            diagnostics,
        )
        decode = observation.phi if query is None else self.basis.evaluate(query)
        return path[..., 0] @ decode.T, defects


def spatial_budget(dim, modes=None, budget=None):
    """Common defaults for direct use, training, and parameter preflight."""
    if modes is None:
        modes = 81 if dim == 2 else 17
    if budget is None:
        budget = 65536 if dim == 2 else 16384
    return modes, budget


def build_model(
    name: str,
    dim=1,
    modes=None,
    budget=None,
    varying=False,
    *,
    attention: AttentionConfig = AttentionConfig(),
):
    """One real-scalar budget for every model, including the learned basis."""
    modes, budget = spatial_budget(dim, modes, budget)
    if name in VARIANTS:
        model = Propagator(name, dim, modes, budget, varying, attention)
    elif name in BASELINES:
        from .baselines import baseline

        model = baseline(name, dim, modes, budget, varying)
    else:
        raise ValueError(f"Unknown architecture {name}")
    if count(model) != budget:
        raise RuntimeError(f"{name} has {count(model)} parameters, expected {budget}")
    return model
