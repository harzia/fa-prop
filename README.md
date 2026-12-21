# FA-Prop

When learning PDE dynamics from a few trajectories, should a model spend extra compute taking smaller time steps or refining each prediction? This PyTorch testbed lets you compare both choices at the same parameter and evaluation budgets.

FA-Prop learns a continuous spatial basis, an optional generator, and a nonlinear vector field. It trains on complete rollouts. The architecture, solver, training set size, observation mesh and inference depth can be varied independently. Every architecture and baseline has **exactly 16,384 trainable real parameters** by default. The small smoke study uses 4,096.

## Quick start

Use Python 3.10+ with a CPU or CUDA build of PyTorch. From a fresh checkout, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,plot]'
python -m pytest -q
fa-prop count
bash scripts/study.sh smoke burgers
```

The smoke study generates data, trains each architecture and baseline for two optimizer updates, runs all six integrators, reloads checkpoints and performs inference sweeps. Use it to check the setup. Scientific comparisons need longer training and multiple seeds.

```bash
python scripts/plot_refinement.py runs/smoke/burgers/refinement/summary.csv
bash scripts/study.sh full burgers
```

The full study runs 138 training trials per equation with 500 updates each, followed by frozen evaluations. Use a separate invocation for each equation. Scripts accept `heat`, `advection`, `burgers`, `allen-cahn`, `kdv` and `ns2d`. The CLI below also works without Bash via `python -m faprop`. It auto-selects CUDA when available. Pass `--device cpu` or `--device cuda:0` to train or sweep explicitly.

## What is trained?

The following equations use coefficients $c$ of a scalar field $u(x)=\Phi(x)c$. The dynamical system is

$$
\dot c= A c + F_\theta(c).
$$

The basis is a trainable mixture of continuous real Fourier functions, orthonormalized against the uniform spatial measure. The same basis is used across trajectories, time steps and meshes. Input fields are projected by weighted least squares. A shared local MLP consumes the reconstructed field and its analytic spatial gradient. The functional attention (FA) branch computes the signed correspondence

$$
C(c)=\widetilde Q\widetilde K^\top
(\widetilde K\widetilde K^\top+\lambda I)^{-1},
\qquad F_{\rm FA}(c)=C(c)\widetilde V.
$$

The tildes denote projections of pointwise feature networks into the same basis. Queries and keys also see continuous periodic coordinates. We use a linear solve with $\lambda=0.02$. With both branches enabled, $F_\theta=F_{\rm FA}+F_{\rm local}$.

A single matrix $M$ yields $S=(M+M^\top)/2$ and $A=(M-M^\top)/2-SS^\top$. This makes the **linear** flow non-expansive. Nonlinear rollouts and Picard convergence still need to be checked. D and E produce $M$ by a second FA correspondence with coefficient-space queries and keys generated from known system metadata once per rollout. They test coefficient conditioning. They do not infer unknown physics from demonstrations.

### Architectural comparisons

| ID | Generator | Nonlinear field | Main comparison |
| --- | --- | --- | --- |
| 0 | Zero | FA + local MLP | 0 vs C for explicit linear dynamics |
| A | Structured | Local MLP | A vs C for global interaction |
| B | Structured | FA | B vs C for the local branch |
| C | Structured | FA + local MLP | Reference model |
| D | System-conditioned, structured | Local MLP | Compare D with A for conditioning |
| E | System-conditioned, structured | FA + local MLP | E vs C for system conditioning |
| F | Unconstrained | FA + local MLP | F vs C for the dissipative constraint |
| G | Structured | Static matrix + local MLP | G vs C for state-dependent mixing |

For G, a trainable matrix replaces the dynamic correspondence and the value network remains. For 0, setting $A=0$ preserves the identity skip. With one correction it gives Heun's method. To isolate exponential propagation with $A$ still present, compare the ordinary and exponential trapezoidal schemes.

The low-data suite also includes compact **FNO**, **FA** and **SSNO** controls. FNO uses two Fourier convolution blocks with explicit real sine/cosine transforms. FA uses two adaptive soft-basis attention blocks. Both predict a scaled residual on field samples. The SSNO-style control uses a shared frequency network, a dissipative complex symbol, a local reaction, masked de-aliased products and integrating-factor RK4. These are budget-matched implementations for this protocol. Published configurations and training recipes differ.

### Exact parameter matching

```bash
fa-prop count --params 16384 --modes 17
fa-prop count --dim 2 --varying --params 16384 --modes 25
```

The builder counts the basis, generator, attention and all other trainable tensors. It solves for three dense hidden widths and an optional third hidden bias to spend the remaining budget. This adjusts the local MLP, the value branch for B, the readout for FNO and FA, or the reaction network for SSNO. All of these weights participate in prediction. There are no unused padding tensors. Construction fails before training if an exact fit is unavailable. Increase the budget or lower the number of modes in that case.

The preflight report prints component counts and adjusted widths. Matching trainable capacity changes branch widths and does not equate computation. Compare the recorded runtime and network calls as well.

## Data

```bash
fa-prop data datasets/fixed.npz --equation burgers
fa-prop data datasets/varying.npz --equation burgers --varying
fa-prop data datasets/vorticity.npz --equation ns2d --size 32
```

No downloads are required. Each generated NPZ contains a JSON `spec`, arrays named `train`, `val`, `test` and optionally `ood`, plus a corresponding `<split>_nu` array. Fields have shape `[trajectory, saved_steps + 1, flattened_points]` in Cartesian index order, including the initial condition. Defaults are 100/16/24 train/validation/test trajectories, 16 saved intervals over $T=1$, and 128 grid points in 1D or $32^2$ in 2D.

| Name | Reference dynamics on the periodic box $[0,2\pi)^d$ |
| --- | --- |
| heat | $u_t=\nu u_{xx}$ |
| advection | $u_t=-u_x+\nu u_{xx}$ |
| burgers | $u_t=-u u_x+\nu u_{xx}$ |
| allen-cahn | $u_t=\nu u_{xx}+u-u^3$ |
| kdv | Viscous KdV–Burgers, $u_t=-u u_x-0.05u_{xxx}+\nu u_{xx}$ |
| ns2d | Unforced incompressible Navier–Stokes in vorticity form, $\omega_t=-v\cdot\nabla\omega+\nu\Delta\omega$ |

Initial conditions are seeded smooth random fields. The two linear equations use exact spectral propagation. The other solvers use float64 NumPy Fourier pseudospectral differentiation, filtering and integrating-factor RK4 with 16 internal substeps per saved interval. Increase `--substeps` and check convergence for different grids and horizons. Set `--steps 64` when generating data to retain more evaluation times and `--steps 16` when training to hide the intermediate frames.

- Fixed systems use $\nu=0.04$. Varying systems cycle through $0.01,0.03,0.05,0.07$ for training, validation and test. The additional `ood` split uses $0.02,0.06,0.09$, covering interpolation and extrapolation. All models receive the same coefficient information on varying systems. Use at least four training trajectories there.
- Splits have independent random streams. A smaller training set takes a prefix of the same trajectories. Training seeds change model initialization and minibatch selection. Change the **dataset** seed separately to measure sensitivity to new initial-condition samples.
- An observation resolution must divide the fine size per axis. Uniform sampling takes coincident nodes. Irregular sampling draws one fine node in each equal-volume coarse cell and keeps it fixed over time. The baseline spectral controls use uniform observations. All models target scalar fields on periodic domains.

## Run individual ablations

```bash
# Fixed-system architecture study
fa-prop train datasets/fixed.npz --out runs/arch --models 0 A B C F G --seeds 0 1 2

# Same metadata and evaluation trajectories for static and conditioned generators
fa-prop train datasets/varying.npz --out runs/systems --models A C D E --seeds 0 1 2

# Six integrations of the same learned vector-field architecture
fa-prop train datasets/fixed.npz --out runs/solvers --suite solvers --seeds 0 1 2

# FNO, FA, SSNO, A, B, C at five nested sample sizes
fa-prop train datasets/fixed.npz --out runs/data --suite low-data --seeds 0 1 2

# One short 2D experiment
fa-prop train datasets/vorticity.npz --out runs/ns --models C --modes 25 --resolution 16 --updates 50
```

`train` defaults to the eight architecture variants, a maximum of 25 training trajectories, 500 AdamW updates, minibatches of four, learning rate 0.002 and validation every 25 updates. Override with `--models`, `--sizes 5 10 25 50 100`, `--updates`, `--batch`, `--lr` and `--validate-every`. All train on rollouts from the initial frame with mean squared spatial relative L2 error over observed times. The SSNO mask also receives a small L1 penalty. Matching seeds use the same minibatch indices across architectures.

Completed trials are reused on rerunning the same command. Interrupted trials restart. Use a different output directory for changed configurations. The top-level reports describe the current invocation. Each trial keeps its own config, validation curve and best checkpoint. Only validation trajectory error selects the checkpoint.

## Outer steps and inner corrections

Set $h=T/K$. A block matrix exponential computes $E=e^{hA}$, $W_0=h[\varphi_1(hA)-\varphi_2(hA)]$ and $W_1=h\varphi_2(hA)$ once per rollout, including for singular or zero generators. One physical step starts with the ETD1 predictor and refines that endpoint $m$ times.

$$
b=Ec_n+W_0F_\theta(c_n),\quad
z_0=b+W_1F_\theta(c_n),\quad
z_{j+1}=b+W_1F_\theta(z_j),\quad c_{n+1}=z_m.
$$

| Method | Update | Nonlinear calls per step |
| --- | --- | --- |
| euler | Euler on the full vector field | 1 |
| rk4 | Classical RK4 on the full vector field | 4 |
| trap | Ordinary trapezoid with Euler predictor and $m$ corrections | $1+m$ |
| etd1 | Exponential Euler | 1 |
| etd2 | Explicit exponential predictor-corrector | 2 |
| picard | Exponential trapezoid with $m$ corrections | $1+m$ |

The architecture suite defaults to `picard --m 1`, equivalent to explicit ETD2. The solver suite defaults to three corrections for trap and picard. Finite corrections approximate the implicit solutions. More corrections do not raise the order beyond two or guarantee better physical accuracy.

### Test-time sweeps

```bash
# One frozen checkpoint per seed from the architecture study
fa-prop sweep datasets/fixed.npz runs/arch/C-*/best.pt --out runs/depth \
  --steps 4 8 16 32 64 --refinements 0 1 2 4 8
python scripts/plot_refinement.py runs/depth/summary.csv

# All integer pairs with K(1+m) = 24
fa-prop sweep datasets/fixed.npz runs/arch/C-*/best.pt --out runs/equal --equal-calls 24

# Keep the training integrator and vary only the spatial mesh
fa-prop sweep datasets/fixed.npz runs/arch/C-*/best.pt --out runs/meshes --native --resolutions 32 64 128
fa-prop sweep datasets/fixed.npz runs/arch/C-*/best.pt --out runs/jitter --native --irregular --resolutions 32 64
```

A sweep loads frozen weights and never updates them. Its default integrator is Picard. Use `--native` for the original solver, including the external controls. Each output directory contains the per-seed `scores.csv` and grouped `summary.csv` with means, sample standard deviations and failure counts.

- `final_rel_l2` compares the last predicted field with the reference. Use it across different step counts. `trajectory_rel_l2` averages at common positive times only. The number of such times is `common_times`, the greatest common divisor of the two step counts.
- `defect` is the mean relative fixed-point residual at the accepted endpoints. A small residual shows that the learned implicit equation is nearly satisfied. Prediction error can remain large.
- `nfe` counts calls per rollout. `ms_per_trajectory` measures batched inference after a warmup, including projection and matrix setup, excluding transfers and the extra diagnostic pass. These timings depend on device and batch size.
- `finite` flags failed evaluations. Summary cells with nonfinite metrics are left blank. Training stops on nonfinite gradients.

## Python interface

```python
import torch
from faprop.models import build_model

model = build_model("C", dim=1, modes=17, budget=16384)
x = (torch.arange(64) * (2 * torch.pi / 64))[:, None]
u0 = torch.stack([x[:, 0].sin(), x[:, 0].cos()])
query = (torch.arange(128) * (2 * torch.pi / 128))[:, None]
# Shape [2, 16, 128]. These are untrained weights.
path, defect = model(u0, x, torch.tensor([0.04, 0.04]), h=1/16,
                     steps=16, m=2, query=query, diagnostics=True)
```

The input mesh must span the retained modes. Supply positive quadrature `weights` for nonuniform sampling and `query` for a separate output mesh. The learned basis is continuous. Increasing the observation resolution alone cannot remove truncation error from a fixed number of modes.

## Related methods

- [Functional Attention](https://arxiv.org/abs/2605.31559) for coefficient-space correspondences.
- [Fourier Neural Operator](https://arxiv.org/abs/2010.08895) for spectral convolution.
- [Stable spectral neural operator](https://arxiv.org/abs/2512.11686) for the spectral integrating-factor control.
- [PaPi](https://arxiv.org/abs/2610.28591), especially Appendix G.2 on exponential trapezoidal quadrature. FA-Prop refines one endpoint at a time.
