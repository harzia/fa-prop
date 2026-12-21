"""Small, matched-budget reference implementations for uniform periodic grids.

These use the experiment's scalar fields, optimizer and conditioning protocol.
They are controls, not reproductions of published benchmark scores.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .funcattn import FunctionalBlock, attention_mesh
from .networks import add_context, correspondence, matched_mlp, mlp
from .spatial import frequencies


class FourierLayer(nn.Module):
    """Real-valued implementation of complex Fourier convolution + pointwise skip."""

    def __init__(self, width, pairs):
        super().__init__()
        self.skip = nn.Linear(width, width)
        self.dc = nn.Parameter(torch.randn(width, width) / math.sqrt(width))
        self.kernel = nn.Parameter(
            torch.randn(2, pairs, width, width) / math.sqrt(width)
        )

    def forward(self, z, trig):
        co, si = trig
        a, b = (co.T @ z) / len(co), (si.T @ z) / len(co)
        wr, wi = self.kernel

        def mix(coeff, w):
            return torch.einsum("bmi,mij->bmj", coeff, w)

        modes = co @ (mix(a, wr) + mix(b, wi)) + si @ (mix(b, wr) - mix(a, wi))
        return F.gelu(self.skip(z) + z.mean(1, keepdim=True) @ self.dc + modes)


class LegacyFunctionalLayer(nn.Module):
    """Adaptive soft basis with a regularized query/key correspondence."""

    def __init__(self, width, modes):
        super().__init__()
        self.basis = nn.Linear(width, modes)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = mlp(width, width, 2 * width)

    def forward(self, z):
        hidden = self.norm(z)
        phi = self.basis(hidden).softmax(-1)
        project = phi.mT * (phi.size(-1) / phi.size(1))
        q, k, v = (project @ self.qkv(hidden)).chunk(3, -1)
        z = z + self.out(phi @ (correspondence(q, k) @ v))
        return z + self.ff(z)


class Direct(nn.Module):
    """Two-block FNO and FA reference steppers operating on field samples."""

    def __init__(self, name, dim, modes, budget, varying, size):
        super().__init__()
        self.name, self.varying = name, varying
        self.adaptive = name == "FA" and size is not None
        self.inputs = 1 + 2 * dim + int(varying)
        if name == "FNO":
            pairs = modes // 2
            width = max(3, int(math.sqrt(budget / (8 * (pairs + 1)))))
            self.register_buffer(
                "freq", torch.tensor(frequencies(dim, pairs), dtype=torch.float32)
            )
            self.blocks = nn.ModuleList(FourierLayer(width, pairs) for _ in range(2))
        elif self.adaptive:
            width = size.width
            self.blocks = nn.ModuleList(FunctionalBlock(dim, size) for _ in range(2))
        else:
            width = max(4, math.isqrt(budget) // 7)
            self.blocks = nn.ModuleList(
                LegacyFunctionalLayer(width, modes) for _ in range(2)
            )
        self.lift = nn.Linear(self.inputs, width)
        self.readout = matched_mlp(self, width, 1, budget)

    def forward(self, u0, x, nu, h, steps):
        pos = torch.cat([x.cos(), x.sin()], -1).expand(len(u0), -1, -1)
        if self.name == "FNO":
            phase = x @ self.freq.T
            trig = (math.sqrt(2) * phase.cos(), math.sqrt(2) * phase.sin())
        if self.adaptive:
            geometry = attention_mesh(x)
        u = u0.unsqueeze(-1)
        path = []
        for _ in range(steps):
            z = self.lift(
                add_context(torch.cat([u, pos], -1), nu if self.varying else None)
            )
            for layer in self.blocks:
                if self.name == "FNO":
                    z = layer(z, trig)
                elif self.adaptive:
                    z = layer(z, geometry)
                else:
                    z = layer(z)
            u = u + h * self.readout(z)
            path.append(u.squeeze(-1))
        return torch.stack(path, 1), None


class SpectralIF(nn.Module):
    """SSNO-style dissipative multiplier, product bank and local IFRK4 reaction.

    See Zhang et al., arXiv:2512.11686, Methods. Uses a shared symbol trunk.
    """

    def __init__(self, dim, budget, varying):
        super().__init__()
        self.dim, self.varying = dim, varying
        width = max(8, math.isqrt(budget) // 4)
        bank = min(8, width // 2)
        self.symbols = mlp(dim, (1 + bank) * (1 + dim), width, width)
        self.pairs = nn.Linear(bank, bank * 2, bias=False)
        self.mask = nn.Parameter(torch.ones(bank))
        self.combine = nn.Linear(bank, 1, bias=False)
        self.reaction = matched_mlp(self, 1 + int(varying), 1, budget)

    def forward(self, u0: Tensor, x: Tensor, nu: Tensor, h: float, steps: int):
        n = round(len(x) ** (1 / self.dim))
        if n**self.dim != len(x):
            raise ValueError("SpectralIF requires a uniform square mesh")
        axes = tuple(range(1, self.dim + 1))
        shape = (n,) * self.dim
        freq = torch.fft.fftfreq(n, d=1 / n, device=x.device, dtype=x.dtype)
        grid = torch.stack(torch.meshgrid(*([freq] * self.dim), indexing="ij"), -1)
        filt = grid.abs().amax(-1) < n / 3
        # Even real / odd imaginary symbols ensure real-valued fields.
        bank = self.symbols(grid.abs() / 5).reshape(*shape, -1, 1 + self.dim)
        odd = grid.masked_fill(grid.abs() == n / 2, 0)
        imag = (bank[..., 1:] * odd.unsqueeze(-2)).sum(-1)
        lam = torch.complex(-F.softplus(bank[..., 0, 0]), imag[..., 0])
        alpha = torch.complex(bank[..., 1:, 0], imag[..., 1:])
        half = torch.exp(0.5 * h * lam)
        full = half.square()

        def fft(z):
            return torch.fft.fftn(z, dim=axes)

        def physical(z):
            return torch.fft.ifftn(z, dim=axes).real

        def nonlinear(uh):
            u = physical(uh).reshape(len(u0), -1, 1)
            reaction = self.reaction(add_context(u, nu if self.varying else None))
            v, w = self.pairs(physical(uh.unsqueeze(-1) * alpha)).chunk(2, -1)
            product = self.combine(self.mask * v * w).squeeze(-1)
            return fft(reaction.reshape_as(uh)) + filt * fft(product)

        z = fft(u0.reshape(len(u0), *shape))
        path = []
        for _ in range(steps):
            k1 = nonlinear(z)
            k2 = nonlinear(half * (z + h / 2 * k1))
            k3 = nonlinear(half * z + h / 2 * k2)
            k4 = nonlinear(full * z + h * half * k3)
            z = full * z + h / 6 * (full * k1 + 2 * half * (k2 + k3) + k4)
            path.append(physical(z).flatten(1))
        return torch.stack(path, 1), None


def baseline(name, dim, modes, budget, varying, size):
    if name == "SSNO":
        return SpectralIF(dim, budget, varying)
    return Direct(name, dim, modes, budget, varying, size)
