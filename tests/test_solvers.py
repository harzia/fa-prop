import math

import pytest
import torch

from faprop.solvers import SOLVERS, calls_per_step, etd_weights, integrate


def test_weights_singular_nondiagonal_and_zero():
    A = torch.tensor(
        [[[0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
        dtype=torch.double,
        requires_grad=True,
    )
    eye = torch.eye(2, dtype=A.dtype).expand_as(A)
    h = 0.2
    E, w0, w1 = etd_weights(A, h)
    # A^2=0. The series terminate, including the off-diagonal terms.
    torch.testing.assert_close(E, eye + h * A)
    torch.testing.assert_close(w0, h * (0.5 * eye + h * A / 3))
    torch.testing.assert_close(w1, h * (0.5 * eye + h * A / 6))
    (E + w0 + w1).sum().backward()
    assert torch.isfinite(A.grad).all()


@pytest.mark.parametrize("method", SOLVERS)
def test_call_counts(method):
    y = torch.ones(2, 3, 1)
    A = -torch.eye(3)
    calls = []

    def nonlinear(z):
        calls.append(z)
        return z.sin()

    out, defect = integrate(y, A, nonlinear, 0.02, 4, method, 3)
    assert out.shape == (2, 4, 3, 1)
    assert defect is None
    assert len(calls) == 4 * calls_per_step(method, 3)


def test_solver_endpoints_and_defects():
    y = torch.ones(1, 1, 1, dtype=torch.double)
    A = -torch.ones(1, 1, dtype=torch.double)

    def solve(method, m):
        return integrate(y, A, lambda z: -0.5 * z, 0.4, 1, method, m, True)

    for m, method in [(0, "etd1"), (1, "etd2")]:
        torch.testing.assert_close(solve("picard", m), solve(method, 10))
    E, w0, w1 = etd_weights(A, 0.4)
    y12, r12 = solve("picard", 12)
    torch.testing.assert_close(
        y12.squeeze(), ((E - 0.5 * w0) / (1 + 0.5 * w1)).squeeze()
    )
    assert r12.item() < 1.0e-12
    assert r12.item() < solve("picard", 1)[1].item() < solve("picard", 0)[1].item()


def test_second_order_and_exact_linear_flow():
    y = torch.tensor([[[1.0]]], dtype=torch.double)
    A = torch.tensor([[-2.0]], dtype=torch.double)
    errors = []
    for k in (8, 16, 32):
        path, _ = integrate(y, A, lambda z: 0.75 * z, 1 / k, k, "etd2")
        errors.append(abs(path[0, -1, 0, 0].item() - math.exp(-1.25)))
        linear, _ = integrate(y, A, torch.zeros_like, 1 / k, k, "picard", 2)
        assert abs(linear[0, -1, 0, 0].item() - math.exp(-2)) < 1.0e-12
    assert 3.8 < errors[1] / errors[2] < 4.2


def test_zero_generator_is_trapezoid():
    y = torch.randn(3, 4, 1, dtype=torch.double)
    zero = torch.zeros(4, 4, dtype=torch.double)
    ref = integrate(y, zero, torch.sin, 0.1, 5, "trap", 3)
    torch.testing.assert_close(integrate(y, zero, torch.sin, 0.1, 5, "picard", 3), ref)
