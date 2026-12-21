"""Command line for generating data, auditing counts, training and refinement."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import torch

from .data import EQUATIONS, Dataset, DataSpec, generate
from .experiments import fit, make_trial, score_trial, validate_data, write_report
from .funcattn import attention_size
from .models import BASELINES, VARIANTS, build_model
from .networks import count
from .solvers import SOLVERS

ALL_MODELS = (*VARIANTS, *BASELINES)
SUITES = {
    "architecture": tuple(VARIANTS),
    "solvers": ("C",),
    "low-data": ("FNO", "FA", "SSNO", "A", "B", "C"),
}


def add_models(p):
    p.add_argument("--models", nargs="+", choices=ALL_MODELS)
    p.add_argument(
        "--modes", type=int, default=17, help="state basis size for the propagator"
    )
    p.add_argument(
        "--fa-impl",
        choices=("funcattn", "legacy"),
        default="funcattn",
        help="upstream-style adaptive layers or the original v0.1 implementation",
    )
    p.add_argument("--fa-heads", type=int, help="heads per layer (1 in 1D, 8 in 2D)")
    p.add_argument(
        "--fa-basis",
        type=int,
        help="adaptive basis functions per head, independent of --modes",
    )
    p.add_argument(
        "--params", type=int, default=16384, help="exact trainable real scalar count"
    )


def attention_options(args):
    return {
        "fa_impl": args.fa_impl,
        "fa_heads": args.fa_heads,
        "fa_basis": args.fa_basis,
    }


def add_runtime(p):
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda[:index]")
    p.add_argument("--threads", type=int, default=1)


def parser():
    root = argparse.ArgumentParser(prog="fa-prop")
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("data", help="generate reference data once")
    p.add_argument("path", type=Path)
    p.add_argument("--equation", choices=EQUATIONS, default="burgers")
    p.add_argument(
        "--varying",
        action="store_true",
        help="vary diffusivity and add a held-out split",
    )
    p.add_argument("--size", type=int, help="fine grid per axis (128 in 1D, 32 in 2D)")
    p.add_argument(
        "--steps", type=int, default=16, help="saved intervals after the initial frame"
    )
    p.add_argument(
        "--substeps", type=int, default=16, help="reference steps per saved interval"
    )
    p.add_argument("--horizon", type=float, default=1.0)
    p.add_argument("--train", type=int, default=100)
    p.add_argument("--val", type=int, default=16)
    p.add_argument("--test", type=int, default=24)
    p.add_argument("--seed", type=int, default=123)
    p = commands.add_parser("count", help="preflight all parameter budgets")
    add_models(p)
    p.add_argument("--dim", type=int, choices=(1, 2), default=1)
    p.add_argument("--varying", action="store_true")

    p = commands.add_parser(
        "train", help="fit trials and score the best validation checkpoints"
    )
    add_runtime(p)
    add_models(p)
    p.add_argument("--suite", choices=SUITES, default="architecture")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--sizes", type=int, nargs="+", help="nested training prefix sizes")
    p.add_argument("--resolution", type=int, help="observed mesh points per axis")
    p.add_argument(
        "--steps", type=int, help="outer steps, a divisor of the saved intervals"
    )
    p.add_argument(
        "--method", choices=SOLVERS, help="override the suite's time integrator"
    )
    p.add_argument(
        "--m", type=int, help="corrections for trap and picard (default 1, solvers 3)"
    )
    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--validate-every", type=int, default=25)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.002)

    p = commands.add_parser(
        "sweep", help="change evaluation depth or grid without retraining"
    )
    add_runtime(p)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument(
        "--steps", type=int, nargs="+", help="outer counts K, default 4 8 16 32 64"
    )
    p.add_argument(
        "--refinements", type=int, nargs="+", help="Picard counts m, default 0 1 2 4 8"
    )
    p.add_argument(
        "--equal-calls", type=int, help="enumerate pairs with K*(1+m) equal to N"
    )
    p.add_argument("--resolutions", type=int, nargs="+")
    p.add_argument("--irregular", action="store_true", help="sample a point per cell")
    p.add_argument(
        "--native",
        action="store_true",
        help="keep each checkpoint's original integrator and refinement count",
    )
    return root


def plan(args, spec):
    methods = (
        [args.method]
        if args.method
        else (SOLVERS if args.suite == "solvers" else ["picard"])
    )
    models = args.models or SUITES[args.suite]
    sizes = args.sizes or (
        [5, 10, 25, 50, 100] if args.suite == "low-data" else [min(25, spec.train)]
    )
    m = (3 if args.suite == "solvers" else 1) if args.m is None else args.m
    if (args.suite == "solvers" or args.method) and set(models).intersection(BASELINES):
        raise ValueError(
            "Reference models use their own steppers. Select propagator models."
        )
    resolution = args.resolution
    if resolution is None:
        resolution = min(32 if spec.dim == 1 else 16, spec.size)
    trials = []
    for name, method, n, seed in product(models, methods, sizes, args.seeds):
        cfg = make_trial(
            model=name,
            params=args.params,
            modes=args.modes,
            resolution=resolution,
            steps=spec.steps if args.steps is None else args.steps,
            method=method,
            m=m,
            size=n,
            seed=seed,
            updates=args.updates,
            batch=args.batch,
            lr=args.lr,
            validate_every=args.validate_every,
            **attention_options(args),
        )
        if cfg not in trials:
            trials.append(cfg)
    return trials


def sweep_grid(args, train):
    if args.native and (args.refinements or args.equal_calls is not None):
        raise ValueError("--native keeps the original refinement settings")
    if args.equal_calls is not None and (args.steps or args.refinements):
        raise ValueError("--equal-calls generates both K and m")
    if train.model in BASELINES and not args.native:
        raise ValueError("Use --native for baseline resolution sweeps")
    if args.equal_calls is not None:
        n = args.equal_calls
        if n <= 0:
            raise ValueError("--equal-calls must be positive")
        pairs = [(k, n // k - 1) for k in range(1, n + 1) if n % k == 0]
    elif args.native:
        pairs = [(k, train.m) for k in (args.steps or [train.steps])]
    else:
        pairs = list(
            product(
                args.steps or [4, 8, 16, 32, 64], args.refinements or [0, 1, 2, 4, 8]
            )
        )
    for r, (k, m) in product(args.resolutions or [train.resolution], pairs):
        if min(k, r) < 1 or m < 0:
            raise ValueError("Need positive K, resolution and nonnegative m")
        yield (
            replace(
                train,
                steps=k,
                m=m,
                resolution=r,
                method=train.method if args.native else "picard",
            ),
            args.irregular,
        )


def audit(names, dim, modes, params, varying, **options):
    if options["fa_impl"] == "funcattn":
        size = attention_size(dim, params, options["fa_heads"], options["fa_basis"])
        print(
            f"FuncAttn   width={size.width}  heads={size.heads}  adaptive basis/head={size.basis}  state modes={modes}"
        )
    else:
        print(f"Legacy attention   modes={modes}")
    print("model  parameters  tuned hidden widths   third bias   counts by component")
    for name in names:
        model = build_model(name, dim, modes, params, varying, **options)
        parts = {key: count(module) for key, module in model.named_children()}
        parts.update(
            {key: p.numel() for key, p in model.named_parameters(recurse=False)}
        )
        print(
            f"{name:<6} {count(model):>10}  {model.matched_widths!s:<21} "
            f"{model.third_bias!s:<12} {parts}"
        )


def run(args):
    if args.command == "data":
        opts = vars(args).copy()
        del opts["command"], opts["path"]
        if opts["size"] is None:
            opts["size"] = 32 if args.equation == "ns2d" else 128
        spec = DataSpec(**opts)
        generate(args.path, spec)
        print(args.path, json.dumps(asdict(spec)))
        return
    if args.command == "count":
        audit(
            args.models or ALL_MODELS,
            args.dim,
            args.modes,
            args.params,
            args.varying,
            **attention_options(args),
        )
        return

    torch.set_num_threads(args.threads)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    data = Dataset(args.data)
    if args.command == "train":
        trials = plan(args, data.spec)
        for trial in trials:
            validate_data(trial, data)
        audit(
            dict.fromkeys(t.model for t in trials),
            data.spec.dim,
            args.modes,
            args.params,
            data.spec.varying,
            **attention_options(args),
        )
        paths = (fit(trial, data, args.out, device) for trial in trials)
        grid = None
    else:
        paths = dict.fromkeys(args.checkpoints)

        def grid(train):
            return sweep_grid(args, train)

    rows = []
    for path in paths:
        for row in score_trial(path, data, device, grid):
            rows.append(row)
            print(
                f"{path.parent.name} {row['split']} r={row['resolution']} "
                f"K={row['K']} m={row['m']} final={row['final_rel_l2']:.6g} "
                f"nfe={row['nfe']}",
                flush=True,
            )
        write_report(args.out, rows)
    print("Results in", args.out)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileExistsError, FileNotFoundError, FloatingPointError) as err:
        p.error(str(err))
