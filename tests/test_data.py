from dataclasses import replace

import numpy as np
import pytest
import torch

from faprop.data import (
    EQUATIONS,
    Dataset,
    DataSpec,
    generate,
    initial_conditions,
    simulate,
)


@pytest.mark.parametrize("equation", EQUATIONS)
def test_reference_refinement(equation):
    spec = DataSpec(equation=equation, size=32, steps=4, substeps=4, horizon=0.25)
    ic = initial_conditions(spec, 2, np.random.default_rng(12))
    a = simulate(spec, ic, [0.02, 0.04])
    b = simulate(replace(spec, substeps=8), ic, [0.02, 0.04])
    np.testing.assert_allclose(a[:, 0], ic.reshape(2, -1), atol=1.0e-12)
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < 5.0e-5


def test_advection_diffusion_against_analytic_solution():
    spec = DataSpec(equation="advection", size=32, horizon=0.6)
    x = 2 * np.pi * np.arange(spec.size) / spec.size
    ic = np.sin(3 * x)[None]
    result = simulate(spec, ic, [0.04])
    expected = np.exp(-9 * 0.04 * 0.6) * np.sin(3 * (x - 0.6))
    np.testing.assert_allclose(result[0, -1], expected, atol=1.0e-12)


def test_ns_single_mode_viscous_decay():
    spec = DataSpec(equation="ns2d", size=16, steps=2)
    x = 2 * np.pi * np.arange(spec.size) / spec.size
    ic = (np.sin(x[:, None]) * np.cos(x[None, :]))[None]
    result = simulate(spec, ic, [0.03])
    np.testing.assert_allclose(result[0, -1], ic.ravel() * np.exp(-0.06), atol=1.0e-12)


def test_same_splits_nested_sizes_and_coincident_samples(tmp_path):
    spec = DataSpec(size=32, steps=3, substeps=8, train=5, val=2, test=3, varying=True)
    file1, file2 = tmp_path / "a.npz", tmp_path / "b.npz"
    generate(file1, spec)
    generate(file2, replace(spec, train=9))
    a, b = Dataset(file1), Dataset(file2)
    for split in a.splits:
        first = a.sample(split, 16)
        second = b.sample(split, 32, count=len(first.u))
        torch.testing.assert_close(first.u, second.u[:, :, ::2])
        torch.testing.assert_close(first.x, second.x[::2])
        torch.testing.assert_close(first.nu, second.nu)
    assert set(a.splits["train"][1].tolist()).isdisjoint(a.splits["ood"][1].tolist())
    assert not torch.equal(a.sample("train", 16).u[0], a.sample("test", 16).u[0])
    jitter = a.sample("test", 16, irregular=True)
    assert torch.unique(jitter.x).numel() == 16
    assert torch.equal(jitter.u, a.sample("test", 16, irregular=True).u)
    with pytest.raises(ValueError):
        a.sample("train", 10)
    with pytest.raises(FileExistsError):
        generate(file1, spec)
