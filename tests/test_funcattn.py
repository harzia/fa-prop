"""Fast offline checks. scripts/verify_funcattn.py compares upstream modules directly."""

import math

import pytest
import torch

from faprop.funcattn import (
    AttentionSize,
    FunctionalAttention,
    attention_mesh,
    dual_map,
)
from faprop.models import build_model
from faprop.networks import count


def coords(dim):
    axis = torch.arange(8, dtype=torch.double) * (math.tau / 8)
    return torch.stack(torch.meshgrid(*([axis] * dim), indexing="ij"), -1).reshape(
        -1, dim
    )


@pytest.mark.parametrize("dim", [1, 2])
def test_weighted_pooling_and_correspondence(dim):
    x = coords(dim)
    layer = FunctionalAttention(dim, AttentionSize(12, 3, 7)).double()
    z = torch.randn(2, len(x), 12, dtype=torch.double, requires_grad=True)
    weights = torch.linspace(1, 2, len(x), dtype=z.dtype)
    mesh = attention_mesh(x, weights)
    phi, tokens = layer.pool(z, mesh)
    assert phi.shape == (2, 3, len(x), 7)
    torch.testing.assert_close(phi.sum(-1), torch.ones_like(phi[..., 0]))
    assert not torch.allclose(phi[0], phi[1])
    if dim == 1:
        v = layer.in_project_fx(torch.cat([z, mesh.position.expand(2, -1, -1)], -1))
    else:
        v = (
            layer.in_project_fx(z.transpose(1, 2).reshape(2, 12, 8, 8))
            .flatten(2)
            .transpose(1, 2)
        )
    weighted = phi * (weights / weights.mean())[None, None, :, None]
    manual = torch.einsum("bhng,bnhd->bhgd", weighted, v.reshape(2, len(x), 3, 4))
    torch.testing.assert_close(
        tokens, manual / (weighted.sum(2).unsqueeze(-1) + 1.0e-5)
    )
    out, C = layer(z, mesh, return_map=True)
    k, q = layer.to_k(tokens), layer.to_q(tokens)
    a = torch.sigmoid(layer.alpha)
    # Check the equivalent primal equation, including the NS solve_half setting.
    system = (1 - a) * (k @ k.mT) + a * torch.eye(7, dtype=z.dtype)
    torch.testing.assert_close(C @ system, (q @ k.mT) * (0.5 if dim == 2 else 1.0))
    out.square().mean().backward()
    assert layer.temperature.grad.norm() > 0
    assert layer.alpha.grad.norm() > 0


def test_rank_deficient_dual_map():
    q = torch.randn(2, 3, 4, 8)
    k = torch.ones_like(q)
    alpha = torch.tensor(0.0)
    C = dual_map(q, k, alpha)
    torch.testing.assert_close(C @ (k @ k.mT + torch.eye(4)), 2 * q @ k.mT)


@pytest.mark.parametrize("kind", ["1d", "grid", "jitter", "unordered"])
def test_input_permutation(kind):
    dim = 1 if kind == "1d" else 2
    x = coords(dim)
    if kind == "jitter":
        x += torch.rand_like(x) * 0.45
    if kind == "unordered":
        x = x[:-3]
    mesh = attention_mesh(x)
    assert (mesh.side == 8) == (kind in ("grid", "jitter"))
    layer = FunctionalAttention(dim, AttentionSize(8, 2, 7)).double()
    hidden = torch.randn(2, len(x), 8, dtype=x.dtype)
    p = torch.randperm(len(x))
    torch.testing.assert_close(
        layer(hidden, mesh)[:, p], layer(hidden[:, p], attention_mesh(x[p]))
    )


def test_dynamic_assignments_and_stable_state_frame():
    model = build_model("C", modes=5, budget=4096, fa_heads=2, fa_basis=13).double()
    x = coords(1)
    assignments, states = [], []

    def observe(module, args):
        assignments.append(module.pool(*args)[0].detach())

    model.attention.register_forward_pre_hook(observe)
    model.basis.register_forward_hook(lambda *args: states.append(1))
    pred, _ = model(
        torch.randn(2, len(x), dtype=x.dtype),
        x,
        x.new_tensor([0.04, 0.04]),
        0.1,
        3,
        m=2,
    )
    assert pred.shape == (2, 3, len(x))
    assert len(states) == 1 and len(assignments) == 9
    assert assignments[0].shape == (2, 2, len(x), 13)
    assert not torch.equal(assignments[0], assignments[1])
    assert count(model) == 4096


def test_static_control_keeps_pooling():
    g = build_model("G")
    assert g.attention.mix.shape == (64, 64)
    assert not hasattr(g.attention, "to_q")
    assert not hasattr(g.attention, "alpha")
    assert g.attention.temperature.requires_grad


@pytest.mark.parametrize("dim,heads,basis", [(1, 1, 64), (2, 8, 32)])
def test_official_defaults_for_both_backbones(dim, heads, basis):
    baseline = build_model("FA", dim=dim)
    prop = build_model("C", dim=dim)
    assert baseline.blocks[0].attention is not baseline.blocks[1].attention
    for m in (baseline.blocks[0].attention, prop.attention):
        assert m.size.heads == heads and m.size.basis == basis
    assert count(prop) == count(baseline) == 16384
