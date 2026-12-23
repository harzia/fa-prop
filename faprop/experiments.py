"""Training, checkpoint selection and frozen evaluation for paired experiments."""

import csv
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .data import Dataset
from .models import BASELINES, VARIANTS, AttentionConfig, build_model
from .networks import count
from .solvers import SOLVERS, calls_per_step
from .spatial import fourier_transfer, uniform_grid


@dataclass(frozen=True)
class Trial:
    model: str
    params: int
    modes: int
    resolution: int
    steps: int
    method: str
    m: int
    size: int
    seed: int
    updates: int
    batch: int
    lr: float
    validate_every: int
    attention: AttentionConfig | None = None
    integration_resolution: int | None = None
    quadrature: str = "auto"
    projection_ridge: float = 1e-6
    mesh_seed: int = 298
    fourier_transfer: bool = False

    @property
    def slug(self):
        a = self.attention
        suffix = f"-fa{a.rank}-{a.prior}-{a.init}-{a.norm}-{a.ridge}" if a else ""
        return (
            f"{self.model}-{self.method}-m{self.m}-k{self.steps}-n{self.size}"
            f"-r{self.resolution}-modes{self.modes}-p{self.params}-s{self.seed}{suffix}"
        )

    def nfe(self):
        if self.model in BASELINES:
            return self.steps * (4 if self.model == "SSNO" else 1)
        return self.steps * calls_per_step(self.method, self.m)


def make_trial(**kwargs):
    cfg = Trial(**kwargs)
    if (
        min(
            cfg.steps,
            cfg.updates,
            cfg.validate_every,
            cfg.batch,
            cfg.size,
            cfg.params,
            cfg.resolution,
            cfg.lr,
        )
        <= 0
        or cfg.m < 0
        or cfg.modes < 3
    ):
        raise ValueError("Use positive training settings, at least 3 modes and m >= 0")
    if cfg.model in BASELINES:
        return replace(cfg, method="ifrk4" if cfg.model == "SSNO" else "direct", m=0)
    if cfg.method not in SOLVERS:
        raise ValueError(f"Unknown integrator {cfg.method}")
    m = {"euler": 0, "rk4": 0, "etd1": 0, "etd2": 1}.get(cfg.method, cfg.m)
    return replace(cfg, m=m)


def check_grid(cfg, spec):
    if cfg.projection_ridge < 0 or not math.isfinite(cfg.projection_ridge):
        raise ValueError("Projection ridge must be finite and nonnegative")
    if cfg.quadrature not in ("auto", "uniform") or cfg.mesh_seed < 0:
        raise ValueError("Invalid mesh seed or quadrature")
    if cfg.resolution <= 0 or spec.size % cfg.resolution:
        raise ValueError(f"Resolution must divide {spec.size}")
    if cfg.model in VARIANTS or cfg.model == "FNO":
        # Ensure the base Fourier modes are distinct on the training grid.
        from .spatial import frequencies

        max_mode = max(max(map(abs, k)) for k in frequencies(spec.dim, cfg.modes // 2))
        if 2 * max_mode >= cfg.resolution:
            raise ValueError(
                "Unresolved modes. Increase --resolution or reduce --modes."
            )


def initialize(cfg, spec, device):
    check_grid(cfg, spec)
    torch.manual_seed(cfg.seed)
    return build_model(
        cfg.model,
        spec.dim,
        cfg.modes,
        cfg.params,
        spec.varying,
        attention=cfg.attention or AttentionConfig(),
    ).to(device)


def predict(model, data, cfg, horizon, diagnostics=False):
    options = {}
    x, u0 = data.x, data.u[:, 0]
    internal = cfg.integration_resolution
    weights = data.weights if cfg.quadrature == "auto" else None
    if cfg.model in VARIANTS:
        options = {"method": cfg.method, "m": cfg.m, "diagnostics": diagnostics}
    if cfg.fourier_transfer:
        grid, encode, decode = fourier_transfer(
            x, internal, cfg.modes, weights, cfg.projection_ridge
        )
        path, defects = model(
            u0 @ encode.T, grid, data.nu, horizon / cfg.steps, cfg.steps, **options
        )
        return path @ decode.T, defects
    if cfg.model in VARIANTS:
        if data.weights is not None:
            options["weights"] = weights
            options["projection_ridge"] = cfg.projection_ridge
        if internal is not None and (
            data.weights is not None or internal != cfg.resolution
        ):
            options["integration_x"] = uniform_grid(internal, x.size(1), x)
    return model(u0, x, data.nu, horizon / cfg.steps, cfg.steps, **options)


def aligned(prediction, target):
    """Compare only coincident positive times, always including the final time."""
    k, steps = prediction.shape[1], target.shape[1] - 1
    common = math.gcd(k, steps)
    a, b = k // common, steps // common
    return prediction[:, a - 1 :: a], target[:, b::b]


def relative(pred, true):
    return (pred - true).norm(dim=-1) / true.norm(dim=-1).clamp_min(1.0e-8)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, data, cfg, horizon, device, profile=True):
    """Average over trajectories, with residual instrumentation outside timing."""
    model.eval()
    errors, defects = [], []
    elapsed = 0.0
    for start in range(0, len(data.u), cfg.batch):
        batch = data.select(slice(start, start + cfg.batch)).to(device)
        if profile and start == 0:
            predict(model, batch, cfg, horizon)  # warm up
        synchronize(device)
        tic = time.perf_counter()
        y, _ = predict(model, batch, cfg, horizon)
        synchronize(device)
        elapsed += time.perf_counter() - tic
        errors.append(relative(*aligned(y, batch.u)).cpu())
        if profile and cfg.method in ("picard", "etd1", "etd2", "trap"):
            _, r = predict(model, batch, cfg, horizon, diagnostics=True)
            defects.append(r.cpu())
    error = torch.cat(errors)
    return {
        "trajectory_rel_l2": error.mean().item(),
        "final_rel_l2": error[:, -1].mean().item(),
        "common_times": error.size(1),
        "defect": torch.cat(defects).mean().item() if defects else None,
        "ms_per_trajectory": 1000 * elapsed / len(error),
        "nfe": cfg.nfe(),
        "finite": bool(torch.isfinite(error).all()),
    }


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError("No results to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def write_report(root, rows):
    """Keep all raw scores and summarize matched configurations across seeds."""
    write_csv(root / "scores.csv", rows)
    groups = defaultdict(list)
    metrics = ("trajectory_rel_l2", "final_rel_l2", "defect", "ms_per_trajectory")
    for r in rows:
        key = tuple(
            (k, v)
            for k, v in r.items()
            if k not in (*metrics, "finite", "seed", "best_update", "checkpoint")
        )
        groups[key].append(r)
    summary = []
    for key, group in groups.items():
        row = dict(key, trials=len(group), failed=sum(not r["finite"] for r in group))
        for name in metrics:
            vals = [r[name] for r in group if r[name] is not None]
            # Do not silently omit divergent rollouts from the mean.
            finite = all(math.isfinite(v) for v in vals)
            row[name + "_mean"] = statistics.mean(vals) if vals and finite else None
            row[name + "_std"] = (
                statistics.stdev(vals) if len(vals) > 1 and finite else None
            )
        summary.append(row)
    write_csv(root / "summary.csv", summary)


def validate_data(cfg, data):
    check_grid(cfg, data.spec)
    if data.spec.steps % cfg.steps:
        raise ValueError("Training steps must divide the number of reference intervals")
    if cfg.size > data.spec.train:
        raise ValueError(
            f"Dataset contains only {data.spec.train} training trajectories"
        )


def fit(cfg: Trial, data: Dataset, root: Path, device: torch.device):
    """Train on a nested prefix. Reuse only completed trials with identical settings."""
    validate_data(cfg, data)
    directory = root / cfg.slug
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "best.pt"
    config = {"trial": asdict(cfg), "dataset": asdict(data.spec)}
    metadata = directory / "config.json"
    if metadata.exists() and json.loads(metadata.read_text()) != config:
        raise ValueError(f"Incompatible trial at {directory}. Choose another --out.")
    if (directory / "done.json").exists() and path.exists():
        return path
    metadata.write_text(json.dumps(config, indent=2))
    model = initialize(cfg, data.spec, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1.0e-5)
    sampler = torch.Generator().manual_seed(cfg.seed)
    train = data.sample("train", cfg.resolution, count=cfg.size)
    val = data.sample("val", cfg.resolution)
    history, best = [], float("inf")
    for update in range(1, cfg.updates + 1):
        model.train()
        idx = torch.randint(cfg.size, (cfg.batch,), generator=sampler)
        batch = train.select(idx).to(device)
        opt.zero_grad(set_to_none=True)
        pred, _ = predict(model, batch, cfg, data.spec.horizon)
        loss = relative(*aligned(pred, batch.u)).square().mean()
        if cfg.model == "SSNO":
            loss = loss + 1.0e-5 * model.mask.abs().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if update % cfg.validate_every == 0 or update == cfg.updates:
            score = evaluate(model, val, cfg, data.spec.horizon, device, profile=False)
            error = score["trajectory_rel_l2"]
            history.append({"update": update, "loss": loss.item(), "val_rel_l2": error})
            write_csv(directory / "curve.csv", history)
            if error < best:
                best = error
                tmp = path.with_suffix(".tmp")
                torch.save(
                    {
                        **config,
                        "state": model.state_dict(),
                        "best_update": update,
                        "val_rel_l2": best,
                        "param_count": count(model),
                        "widths": model.matched_widths,
                        "third_bias": model.third_bias,
                    },
                    tmp,
                )
                tmp.replace(path)
    if not math.isfinite(best):
        raise FloatingPointError(f"No finite validation score for {cfg.slug}")
    (directory / "done.json").write_text(json.dumps({"val_rel_l2": best}))
    return path


def load_trial(path, data, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["dataset"] != asdict(data.spec):
        raise ValueError(f"{path} and reference dataset specifications differ")
    fields = dict(saved["trial"])
    if "attention" not in fields:
        # Checkpoints predating configurable FA always used a zero-centered
        # ridge with at most sixteen features, including in two dimensions.
        if (
            fields["model"] in VARIANTS
            and VARIANTS[fields["model"]].interaction == "fa"
        ):
            fields["attention"] = AttentionConfig(
                rank=min(16, fields["modes"]), prior="zero"
            )
    elif fields["attention"] is not None:
        fields["attention"] = AttentionConfig(**fields["attention"])
    cfg = Trial(**fields)
    model = initialize(cfg, data.spec, device)
    if saved["param_count"] != count(model):
        raise ValueError("Checkpoint and model parameter budgets differ")
    model.load_state_dict(saved["state"])
    model.requires_grad_(False).eval()
    return model, cfg, saved["best_update"]


def score_trial(path, data, device, grid=None):
    """Evaluate the same frozen weights for every requested (resolution,K,m)."""
    model, train, best_update = load_trial(path, data, device)
    settings = [(train, False)] if grid is None else grid(train)
    for cfg, irregular in settings:
        check_grid(cfg, data.spec)
        if irregular and cfg.model in ("SSNO", "FNO") and not cfg.fourier_transfer:
            raise ValueError(
                "FFT controls require a uniform input mesh. Use --fourier-transfer."
            )
        if cfg.fourier_transfer and (
            not irregular or cfg.integration_resolution is None
        ):
            raise ValueError(
                "Fourier transfer requires irregular observations and the training grid"
            )
        uses_grid = cfg.model in VARIANTS or cfg.fourier_transfer
        quadrature = "uniform"
        if irregular and cfg.quadrature == "auto":
            quadrature = "periodic" if data.spec.dim == 1 else "cell"
        grid_name = "fixed" if cfg.integration_resolution is not None else "observed"
        for split in ("test", "ood"):
            if split not in data.splits:
                continue
            batch = data.sample(
                split, cfg.resolution, irregular=irregular, mesh_seed=cfg.mesh_seed
            )
            metrics = evaluate(model, batch, cfg, data.spec.horizon, device)
            fa = train.attention
            yield dict(
                equation=data.spec.equation,
                varying=data.spec.varying,
                data_seed=data.spec.seed,
                split=split,
                model=cfg.model,
                params=train.params,  # count was checked before freezing the weights
                modes=cfg.modes,
                fa_rank=fa.rank if fa else None,
                fa_prior=fa.prior if fa else None,
                fa_norm=fa.norm if fa else None,
                fa_ridge=fa.ridge if fa else None,
                fa_init=fa.init if fa else None,
                size=cfg.size,
                seed=cfg.seed,
                updates=cfg.updates,
                batch=cfg.batch,
                lr=cfg.lr,
                train_resolution=train.resolution,
                train_method=train.method,
                train_K=train.steps,
                train_m=train.m,
                horizon=data.spec.horizon,
                resolution=cfg.resolution,
                irregular=irregular,
                mesh_seed=cfg.mesh_seed if irregular else None,
                fourier_transfer=cfg.fourier_transfer,
                integration_resolution=(cfg.integration_resolution or cfg.resolution)
                if uses_grid
                else None,
                integration_grid=grid_name if uses_grid else None,
                quadrature=quadrature if uses_grid else None,
                projection_ridge=cfg.projection_ridge
                if uses_grid and irregular
                else 0.0,
                method=cfg.method,
                K=cfg.steps,
                m=cfg.m,
                best_update=best_update,
                device=str(device),
                checkpoint=str(path),
                **metrics,
            )
