"""Deterministic, nested trajectory splits on periodic [0, 2 pi)^d.

The reference solver uses NumPy in float64, independently of the learned
propagator. Store fine trajectories once and sample aligned observation meshes.
"""

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .spatial import periodic_weights

EQUATIONS = ("heat", "advection", "burgers", "allen-cahn", "kdv", "ns2d")
TRAIN_NU = (0.01, 0.03, 0.05, 0.07)
HELD_OUT_NU = (0.02, 0.06, 0.09)


@dataclass(frozen=True)
class DataSpec:
    equation: str = "burgers"
    varying: bool = False
    size: int = 128
    steps: int = 16
    horizon: float = 1.0
    substeps: int = 16
    train: int = 100
    val: int = 16
    test: int = 24
    seed: int = 123

    @property
    def dim(self):
        return 2 if self.equation == "ns2d" else 1

    def __post_init__(self):
        if self.equation not in EQUATIONS:
            raise ValueError(f"Choose from {EQUATIONS}")
        if self.size < 16 or self.size % 2:
            raise ValueError(
                "Reference grid must be even with at least 16 points per axis"
            )
        if (
            min(
                self.train, self.val, self.test, self.steps, self.substeps, self.horizon
            )
            <= 0
        ):
            raise ValueError("All counts and the horizon must be positive")


def wave_numbers(size, dim):
    k = np.fft.fftfreq(size, d=1 / size)
    return np.meshgrid(*([k] * dim), indexing="ij")


def initial_conditions(spec, samples, rng):
    ks = wave_numbers(spec.size, spec.dim)
    k2 = sum(k * k for k in ks)
    # Bandlimited smooth fields. Ensure even the smallest cubic test is resolved.
    cutoff = min(5, (spec.size - 1) // (4 if spec.equation == "allen-cahn" else 3))
    spectrum = ((k2 > 0) & (k2 <= cutoff**2)) / (1 + k2) ** 0.7
    axes = tuple(range(1, 1 + spec.dim))
    noise = rng.normal(size=(samples, *k2.shape))
    u = np.fft.ifftn(np.fft.fftn(noise, axes=axes) * spectrum, axes=axes).real
    amp = rng.uniform(0.6, 1.0, (samples,) + (1,) * spec.dim)
    return amp * u / np.max(np.abs(u), axis=axes, keepdims=True)


def simulate(spec: DataSpec, initial, nu):
    """Fourier pseudospectral integration with an integrating factor and RK4."""
    axes = tuple(range(1, spec.dim + 1))
    ks = wave_numbers(spec.size, spec.dim)
    k2 = sum(k * k for k in ks)
    limit = 4 if spec.equation == "allen-cahn" else 3
    keep = np.maximum.reduce([np.abs(k) for k in ks]) < spec.size / limit
    linear = -np.asarray(nu, dtype=float).reshape(-1, *(1,) * spec.dim) * k2
    if spec.equation == "advection":
        linear = linear - 1j * ks[0]
    if spec.equation == "kdv":
        linear = linear + 0.05j * ks[0] ** 3

    def fft(u):
        return np.fft.fftn(u, axes=axes)

    def field(z):
        return np.fft.ifftn(z, axes=axes).real

    def nonlinear(z):
        if spec.equation in ("burgers", "kdv"):
            return keep * (-0.5j * ks[0]) * fft(field(z) ** 2)
        if spec.equation == "allen-cahn":
            u = field(z)
            return keep * fft(u - u**3)
        # Vorticity equation. -Delta psi = omega, velocity = (psi_y, -psi_x).
        psi = z / np.maximum(k2, 1)
        dx, dy = 1j * ks[0], 1j * ks[1]
        adv = field(dy * psi) * field(dx * z) - field(dx * psi) * field(dy * z)
        return -keep.astype(float) * fft(adv)

    dt = spec.horizon / (spec.steps * spec.substeps)
    half = np.exp(linear * (dt / 2))
    full = half**2
    z = fft(np.asarray(initial, dtype=float))
    snapshots = [field(z)]
    if spec.equation in ("heat", "advection"):
        for j in range(1, spec.steps + 1):
            snapshots.append(
                field(z * np.exp(linear * (spec.horizon * j / spec.steps)))
            )
    else:
        z *= keep
        for _ in range(spec.steps):
            for _ in range(spec.substeps):
                a = nonlinear(z)
                b = nonlinear(half * (z + dt / 2 * a))
                c = nonlinear(half * z + dt / 2 * b)
                d = nonlinear(full * z + dt * half * c)
                z = full * z + (dt / 6) * (full * a + 2 * half * (b + c) + d)
            snapshots.append(field(z))
    solution = np.stack(snapshots, axis=1)
    if not np.isfinite(solution).all() or np.max(np.abs(solution)) > 100:
        raise FloatingPointError("Unstable reference trajectory. Increase --substeps.")
    return solution.reshape(len(initial), spec.steps + 1, -1)


def generate(path: Path, spec: DataSpec):
    """Use independent streams per split and per IC, including the held-out systems."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new data path or reuse {path}")
    arrays = {}
    splits = {"train": spec.train, "val": spec.val, "test": spec.test}
    if spec.varying:
        splits["ood"] = spec.test
    for i, (name, count) in enumerate(splits.items()):
        levels = HELD_OUT_NU if name == "ood" else TRAIN_NU
        nu = np.resize(levels if spec.varying else (0.04,), count)
        seeds = np.random.SeedSequence([spec.seed, i]).spawn(count)
        chunks = []
        for start in range(0, count, 16):
            ics = np.concatenate(
                [
                    initial_conditions(spec, 1, np.random.default_rng(s))
                    for s in seeds[start : start + 16]
                ]
            )
            chunks.append(
                simulate(spec, ics, nu[start : start + 16]).astype(np.float32)
            )
        arrays[name] = np.concatenate(chunks)
        arrays[name + "_nu"] = nu.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, spec=json.dumps(asdict(spec)), **arrays)
    tmp.replace(path)


@dataclass
class Batch:
    u: torch.Tensor  # (trajectories, frames including t=0, points)
    x: torch.Tensor  # (points, dimension)
    nu: torch.Tensor  # (trajectories,)
    weights: torch.Tensor | None = None  # nonuniform observation mesh only

    def select(self, index):
        return Batch(self.u[index], self.x, self.nu[index], self.weights)

    def to(self, device):
        weights = None if self.weights is None else self.weights.to(device)
        return Batch(self.u.to(device), self.x.to(device), self.nu.to(device), weights)


class Dataset:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.spec = DataSpec(**json.loads(str(data["spec"])))
            self.splits = {
                k: (torch.from_numpy(data[k]), torch.from_numpy(data[k + "_nu"]))
                for k in ("train", "val", "test", "ood")
                if k in data
            }

    def sample(self, split, resolution, irregular=False, count=None, *, mesh_seed=298):
        """Same underlying trajectory for every resolution. One point per equal cell."""
        n, dim = self.spec.size, self.spec.dim
        if resolution < 1 or n % resolution:
            raise ValueError(f"Resolution must divide reference size {n}")
        stride = n // resolution
        coords = np.indices((resolution,) * dim).reshape(dim, -1).T * stride
        if irregular:
            if stride == 1:
                raise ValueError(
                    "Irregular observations require a finer reference grid"
                )
            rng = np.random.default_rng([self.spec.seed, resolution, mesh_seed])
            coords += rng.integers(0, stride, size=coords.shape)
        index = np.ravel_multi_index(coords.T, (n,) * dim)
        x = torch.tensor(coords * (2 * math.pi / n), dtype=torch.float32)
        u, nu = self.splits[split]
        if count is not None and not 1 <= count <= len(u):
            raise ValueError(
                f"Requested {count} trajectories from {split} with {len(u)}"
            )
        weights = None
        if irregular:
            # In 2D the sampler draws exactly one point per equal-area cell.
            weights = (
                periodic_weights(x)
                if dim == 1
                else x.new_full((len(x),), (math.tau / resolution) ** dim)
            )
        return Batch(
            u[:count].index_select(-1, torch.from_numpy(index)), x, nu[:count], weights
        )
