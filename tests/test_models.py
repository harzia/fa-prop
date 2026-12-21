import math

import pytest
import torch

from faprop.models import BASELINES, VARIANTS, build_model
from faprop.networks import correspondence, count
from faprop.spatial import PeriodicBasis


@pytest.mark.parametrize("name", [*VARIANTS, *BASELINES])
@pytest.mark.parametrize("dim,varying", [(1, False), (2, True)])
def test_budget_and_active_branches(name, dim, varying):
    for k, budget in [(17, 16384), (7, 4096)]:
        model = build_model(name, dim, k, budget, varying)
        assert count(model) == budget
    grid = torch.arange(12) * (2 * math.pi / 12)
    x = torch.stack(torch.meshgrid(*([grid] * dim), indexing="ij"), -1).reshape(-1, dim)
    pred, _ = model(torch.randn(2, len(x)), x, torch.tensor([0.03, 0.06]), 0.05, 2)
    assert pred.shape == (2, 2, len(x))
    pred.square().mean().backward()
    for key, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), key
        assert p.grad.abs().max() > 0, key


def test_unachievable_budget_is_rejected():
    with pytest.raises(ValueError, match="Increase --params"):
        build_model("E", budget=30)


def test_correspondence_solves_ridge_normal_equation():
    q, k = torch.randn(2, 3, 7, 4, dtype=torch.double)
    eye = torch.eye(7, dtype=torch.double)
    C = correspondence(q, k, 0.1)
    torch.testing.assert_close(C @ (k @ k.mT + 0.1 * eye), q @ k.mT)


@pytest.mark.parametrize("name", ["A", "B", "C", "D", "E", "G"])
def test_dissipativity(name):
    model = build_model(name, modes=7, budget=4096, varying=True)
    nu = torch.tensor([0.01, 0.04])
    generator = model.generator(nu)
    assert torch.linalg.eigvalsh(generator + generator.mT).max() < 1.0e-6
    if name in ("D", "E"):
        assert not torch.allclose(generator[0], generator[1])
    else:
        assert generator.ndim == 2


def test_continuous_basis_and_irregular_projection():
    basis = PeriodicBasis(7, 2).double()
    x = torch.rand(64, 2, dtype=torch.double) * 2 * math.pi
    frame = basis(x, torch.rand(64, dtype=torch.double))
    torch.testing.assert_close(frame.project @ frame.phi, torch.eye(7, dtype=x.dtype))
    for i in range(2):
        dx = torch.zeros_like(x)
        dx[:, i] = 1.0e-5
        finite_diff = (basis.evaluate(x + dx) - basis.evaluate(x - dx)) / 2.0e-5
        torch.testing.assert_close(frame.grad[i], finite_diff)
    torch.testing.assert_close(frame.phi, basis.evaluate(x + 2 * math.pi))


def test_output_query_and_one_generator_per_rollout():
    x = torch.rand(32, 1) * math.tau
    model = build_model("E", modes=7, budget=4096, varying=True)
    calls = []
    model.generator.register_forward_hook(lambda *args: calls.append(1))
    u = torch.randn(2, 32)
    nu = torch.tensor([0.03, 0.05])
    pred, _ = model(u, x, nu, 0.1, 3, m=2)
    assert len(calls) == 1
    subset, _ = model(u, x, nu, 0.1, 3, m=2, query=x[::2])
    torch.testing.assert_close(pred[:, :, ::2], subset)
