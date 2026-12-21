import csv
from pathlib import Path

import pytest
import torch

from faprop.cli import main, parser, plan
from faprop.data import DataSpec
from faprop.experiments import aligned
from faprop.solvers import SOLVERS


def records(root: Path, name="scores"):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_common_times():
    pred = torch.linspace(1 / 6, 1, 6)[None, :, None]
    target = torch.linspace(0, 1, 9)[None, :, None]
    a, b = aligned(pred, target)
    torch.testing.assert_close(a, b)
    assert b.flatten().tolist() == [0.5, 1.0]


def test_suites():
    solver = parser().parse_args(
        ["train", "data.npz", "--out", "runs", "--suite", "solvers"]
    )
    trials = plan(solver, DataSpec())
    assert {t.method for t in trials} == set(SOLVERS)
    assert [t.nfe() // 16 for t in trials] == [1, 4, 4, 1, 2, 4]
    low = parser().parse_args(
        ["train", "data.npz", "--out", "runs", "--suite", "low-data"]
    )
    grid = plan(low, DataSpec())
    assert len(grid) == 30
    assert {t.size for t in grid} == {5, 10, 25, 50, 100}


def test_training_checkpoints_and_frozen_sweeps(tmp_path):
    path = str(tmp_path / "toy.npz")
    runs = tmp_path / "runs"
    main(
        [
            "data",
            path,
            "--train",
            "4",
            "--val",
            "2",
            "--test",
            "3",
            "--steps",
            "4",
            "--size",
            "32",
            "--varying",
        ]
    )
    args = [
        "train",
        path,
        "--out",
        str(runs),
        "--models",
        "C",
        "E",
        "--updates",
        "2",
        "--modes",
        "7",
        "--params",
        "4096",
        "--resolution",
        "16",
        "--device",
        "cpu",
        "--seeds",
        "11",
        "12",
    ]
    main(args)
    assert len(records(runs)) == 8
    assert all(
        row["trials"] == "2" and row["params"] == "4096"
        for row in records(runs, "summary")
    )
    ckpt = next(runs.glob("C-*/best.pt"))
    before = ckpt.read_bytes()
    saved = torch.load(ckpt, weights_only=True)
    assert saved["param_count"] == 4096
    assert saved["trial"]["size"] == 4

    sweep = tmp_path / "sweep"
    main(
        [
            "sweep",
            path,
            str(ckpt),
            "--out",
            str(sweep),
            "--device",
            "cpu",
            "--resolutions",
            "16",
            "32",
            "--steps",
            "3",
            "4",
            "--refinements",
            "0",
            "2",
        ]
    )
    rows = records(sweep)
    assert len(rows) == 16
    assert all(
        int(r["nfe"]) == int(r["K"]) * (int(r["m"]) + 1) and r["defect"] for r in rows
    )
    assert {r["common_times"] for r in rows} == {"1", "4"}
    main(
        [
            "sweep",
            path,
            str(ckpt),
            "--out",
            str(sweep),
            "--device",
            "cpu",
            "--equal-calls",
            "12",
            "--irregular",
        ]
    )
    assert len(records(sweep)) == 12
    assert {r["nfe"] for r in records(sweep)} == {"12"}
    main(args)
    assert ckpt.read_bytes() == before
    with pytest.raises(SystemExit):
        main([*args, "--lr", "0.009"])


def test_fa_configs_and_old_checkpoint_loading(tmp_path):
    from faprop.data import Dataset
    from faprop.experiments import load_trial

    path = str(tmp_path / "data.npz")
    main(
        [
            "data",
            path,
            "--steps",
            "2",
            "--size",
            "32",
            "--train",
            "3",
            "--val",
            "1",
            "--test",
            "1",
            "--horizon",
            "0.2",
        ]
    )
    out = tmp_path / "trials"
    args = [
        "train",
        path,
        "--out",
        str(out),
        "--device",
        "cpu",
        "--models",
        "C",
        "--updates",
        "1",
        "--params",
        "4096",
        "--modes",
        "7",
    ]
    main([*args, "--fa-heads", "2", "--fa-basis", "11"])
    (row,) = records(out)
    assert (
        row["fa_impl"] == "funcattn"
        and row["fa_heads"] == "2"
        and row["fa_basis"] == "11"
    )
    main([*args, "--fa-impl", "legacy"])
    (legacy,) = records(out)
    assert legacy["checkpoint"] != row["checkpoint"]
    old = torch.load(legacy["checkpoint"], weights_only=True)
    for key in ("fa_impl", "fa_heads", "fa_basis"):
        del old["trial"][key]
    torch.save(old, tmp_path / "v01.pt")
    model, trial, _ = load_trial(
        tmp_path / "v01.pt", Dataset(path), torch.device("cpu")
    )
    assert trial.fa_impl == "legacy"
    assert model.attention is None and hasattr(model, "qk")
