import csv
import math
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from faprop.cli import main, parser, plan
from faprop.data import Batch, Dataset, DataSpec, generate
from faprop.experiments import initialize, load_trial, predict
from faprop.models import AttentionConfig, build_model
from faprop.networks import correspondence, count
from faprop.spatial import (
    PeriodicBasis,
    fourier_transfer,
    periodic_weights,
    uniform_grid,
)


def test_periodic_weights_wrap_and_order():
    x = torch.tensor([[5.0], [1.0], [3.0], [0.0]], dtype=torch.double)
    expected = x.new_tensor([(math.tau - 3) / 2, 1.5, 2, (1 + math.tau - 5) / 2])
    torch.testing.assert_close(periodic_weights(x), expected)
    torch.testing.assert_close(periodic_weights(x + 3), expected)
    with pytest.raises(ValueError, match="Duplicate"):
        periodic_weights(x[[0, 1, 1]])


def test_2d_jitter_uses_cell_areas(tmp_path):
    path = tmp_path / "ns.npz"
    generate(
        path,
        DataSpec(
            equation="ns2d",
            size=16,
            train=2,
            val=1,
            test=2,
            steps=2,
            substeps=4,
            horizon=0.2,
        ),
    )
    data = Dataset(path)
    sample = data.sample("test", 8, irregular=True)
    assert not torch.equal(sample.x, data.sample("test", 8, True, mesh_seed=1).x)
    weights = sample.select([0]).to("cpu").weights
    torch.testing.assert_close(weights, torch.full((64,), (math.tau / 8) ** 2))
    assert data.sample("test", 8).weights is None


def test_projection_ridge_normal_equation():
    x = torch.rand(30, 1, dtype=torch.double) * math.tau
    basis = PeriodicBasis(7, 1).double()
    w = periodic_weights(x)
    frame = basis(x, w, ridge=0.04)
    weighted = frame.phi.T * (w / w.sum())
    eye = torch.eye(7, dtype=x.dtype)
    torch.testing.assert_close(
        (weighted @ frame.phi + 0.04 * eye) @ frame.project, weighted
    )
    with pytest.raises(ValueError, match="ridge"):
        basis(x, ridge=-0.1)


@pytest.mark.parametrize("dim", [1, 2])
def test_fourier_transfer_low_frequency_and_constant(dim):
    like = torch.zeros(1, dtype=torch.double)
    x = uniform_grid(8, dim, like)
    x = x + torch.rand_like(x) * 0.25
    weights = periodic_weights(x) if dim == 1 else torch.ones_like(x[:, 0])
    grid, encode, decode = fourier_transfer(x, 12, 7, weights)

    def sample(z):
        return 1.0 + z[:, 0].sin() + z[:, -1].cos()

    torch.testing.assert_close(encode @ sample(x), sample(grid))
    torch.testing.assert_close(decode @ sample(grid), sample(x))


def test_fixed_internal_grid_keeps_evolution_for_representable_data():
    model = build_model("C", modes=7, budget=4096).double()
    grid = uniform_grid(16, 1, torch.empty(0, dtype=torch.double))
    obs = grid + 0.24 * torch.rand_like(grid)
    c = torch.randn(2, 7, dtype=grid.dtype)
    nu = grid.new_full((2,), 0.04)

    def forecast(x):
        u = c @ model.basis.evaluate(x).T
        return model(
            u,
            x,
            nu,
            0.05,
            3,
            integration_x=grid,
            query=grid,
            weights=periodic_weights(x),
        )[0]

    torch.testing.assert_close(forecast(obs), forecast(grid), rtol=1e-9, atol=1e-9)


def test_identity_ridge_and_nullspace():
    q, k = torch.randn(2, 3, 8, 4, dtype=torch.double)
    eye = torch.eye(8, dtype=k.dtype).expand(3, -1, -1)
    c = correspondence(q, k, prior="identity")
    torch.testing.assert_close(c @ (k @ k.mT + 0.02 * eye), q @ k.mT + 0.02 * eye)
    torch.testing.assert_close(correspondence(q, 0 * k, prior="identity"), eye)
    torch.testing.assert_close(correspondence(q, 0 * k), torch.zeros_like(eye))


@pytest.mark.parametrize("norm", ["none", "rms", "layer"])
def test_matched_initialization_and_gradients(norm):
    cfg = AttentionConfig(rank=4, prior="identity", init="matched", norm=norm)
    model = build_model("C", modes=7, budget=4096, attention=cfg)
    x = uniform_grid(16, 1, torch.empty(0))
    features = torch.randn(2, len(x), 2)
    mix = model._correspondence(features, model.basis(x))
    torch.testing.assert_close(mix, torch.eye(7).expand(2, -1, -1))
    mix.square().sum().backward()
    g1, g2 = model.qk[-1].weight.grad.chunk(2)
    assert g1.abs().max() > 0
    torch.testing.assert_close(g1, -g2)
    assert count(model) == 4096


@pytest.mark.parametrize("rank", [16, 32, 64])
def test_ns2d_defaults_and_matched_static_control(rank):
    args = parser().parse_args(
        [
            "train",
            "ns.npz",
            "--out",
            "runs",
            "--models",
            "C",
            "H",
            "G",
            "--fa-rank",
            str(rank),
        ]
    )
    spec = DataSpec(equation="ns2d", size=32)
    trials = plan(args, spec)
    assert all(t.modes == 81 and t.params == 65536 for t in trials)
    c, h, g = [initialize(t, spec, "cpu") for t in trials]
    assert count(c) == count(h) == count(g) == 65536
    assert c.matched_widths == h.matched_widths
    assert c.qk[-1].out_features == h.qk[-1].out_features == 2 * rank
    for key, p in c.state_dict().items():
        torch.testing.assert_close(p, h.state_dict()[key])
    x = uniform_grid(16, 2, torch.empty(0))
    for model, n_calls in ((c, 4), (h, 1)):
        calls = []
        model.qk.register_forward_hook(lambda *args, calls=calls: calls.append(1))
        path, _ = model(torch.randn(2, len(x)), x, torch.tensor([0.04, 0.04]), 0.02, 2)
        assert torch.isfinite(path).all() and len(calls) == n_calls


def test_legacy_checkpoint_uses_original_zero_prior(tmp_path):
    spec = DataSpec(equation="ns2d", size=32)
    args = parser().parse_args(
        [
            "train",
            "ns.npz",
            "--out",
            "runs",
            "--models",
            "C",
            "--modes",
            "25",
            "--params",
            "16384",
            "--fa-rank",
            "16",
            "--fa-prior",
            "zero",
        ]
    )
    cfg = plan(args, spec)[0]
    model = initialize(cfg, spec, "cpu")
    fields = asdict(cfg)
    for name in (
        "attention",
        "integration_resolution",
        "quadrature",
        "mesh_seed",
        "projection_ridge",
        "fourier_transfer",
    ):
        del fields[name]
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "dataset": asdict(spec),
            "trial": fields,
            "state": model.state_dict(),
            "param_count": 16384,
            "best_update": 25,
        },
        checkpoint,
    )

    restored, t, _ = load_trial(checkpoint, SimpleNamespace(spec=spec), "cpu")
    assert t.attention == AttentionConfig(rank=16, prior="zero")
    x = uniform_grid(16, 2, torch.empty(0))
    batch = Batch(torch.randn(1, 1, len(x)), x, torch.tensor([0.04]))
    with torch.no_grad():
        torch.testing.assert_close(
            predict(restored, batch, t, 1)[0], predict(model, batch, cfg, 1)[0]
        )


def test_cli_irregular_sweeps_and_controls(tmp_path):
    path = str(tmp_path / "toy.npz")
    main(
        [
            "data",
            path,
            "--size",
            "32",
            "--train",
            "4",
            "--val",
            "2",
            "--test",
            "2",
            "--steps",
            "2",
        ]
    )
    root = tmp_path / "train"
    main(
        [
            "train",
            path,
            "--out",
            str(root),
            "--models",
            "C",
            "FNO",
            "SSNO",
            "--device",
            "cpu",
            "--resolution",
            "16",
            "--modes",
            "7",
            "--params",
            "4096",
            "--updates",
            "1",
            "--fa-norm",
            "rms",
            "--fa-ridge",
            "0.002",
            "--fa-rank",
            "4",
        ]
    )
    out = tmp_path / "sweep"
    flags = ["--out", str(out), "--native", "--irregular", "--device", "cpu"]
    c = str(next(root.glob("C-*/best.pt")))
    main(["sweep", path, c, *flags, "--mesh-seeds", "298", "299"])
    with (out / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["mesh_seed"] for r in rows} == {"298", "299"}
    for r in rows:
        assert (
            r["fa_norm"] == "rms" and r["fa_rank"] == "4" and r["fa_ridge"] == "0.002"
        )
        assert r["quadrature"] == "periodic" and r["integration_grid"] == "fixed"
    fft = str(next(root.glob("FNO-*/best.pt")))
    with pytest.raises(SystemExit):
        main(["sweep", path, fft, *flags])
    main(
        ["sweep", path, *map(str, root.glob("*/best.pt")), *flags, "--fourier-transfer"]
    )
    with (out / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["model"] for r in rows} == {"C", "FNO", "SSNO"}
    assert all(r["fourier_transfer"] == "True" and r["finite"] == "True" for r in rows)
