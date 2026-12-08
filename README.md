# astralattice

Code, trained networks and run data for

> M. Qian, S. Chen, Y. Du,
> *ASTRA: Action-based stochastic transport for lattice field theory*
> [arXiv:2611.41356](https://arxiv.org/abs/2611.41356) [hep-lat]

ASTRA transports lattice configurations from a simple distribution (the Haar measure for gauge fields) to the target
along a discretized diffusion whose drift is the gradient of an intermediate density: the Wilson action at a
noise-reduced coupling plus a learned, gauge-invariant local residual. Path weights with a drift-free Gaussian backward
kernel, resampling when the effective sample size drops below N/2, and HMC moves on the intermediate density make
each sampling run a resample-move sequential Monte Carlo (SMC) sampler, so estimates are exact up to statistical
errors. Training needs no equilibrium data: the model regresses its drift onto the physical force of its own
SMC-corrected configurations. The residual is local, so a model trained at L = 8 is used unchanged at larger L.
Implemented for 2d compact U(1), 2d SU(3), 2d $\phi^4$ theory and a double-well toy model.

## Method in formulas

A sampling path moves the links from the Haar measure at path time $t = 0$ to the target $\pi_\beta \propto e^{-S_\beta}$
at $t = 1$ with Euler-Maruyama steps (for SU(3) the noise acts in the Lie algebra)

```math
x_{k+1} = x_k + v_k \nabla\phi_{t_k}(x_k) + \sqrt{v_k}\,\xi_k, \qquad \xi_k \sim \mathcal N(0, I).
```

The drift is the gradient of the log intermediate density, a physics term plus the learned residual,

```math
\phi_t = \beta_{\rm eff}(t) \sum_P \tfrac{1}{N} \mathrm{Re\,tr}\, U_P + E_\theta(t, \beta),
\qquad \phi_1 = -S_\beta + E_\theta(1, \beta),
```

with the noise variance $\tau(t) = \sigma_{\max}^2 (1-t)^2$ still to come and the noise-reduced coupling

```math
\beta_{\rm eff}^{U(1)}(t) = \frac{\beta}{1 + 4\beta\tau(t)}, \qquad
\beta_{\rm eff}^{SU(3)}(t) = \frac{\beta\, e^{-8\tau(t)/3}}{1 + 2\beta\tau(t)/3}.
```

$E_\theta$ is a gauge-invariant network of the plaquettes, conditioned on $t$ and $\beta$. Its output layer starts at
zero, so the untrained model drifts along the physics term alone. Training regresses the full drift onto the force
$-\nabla S_\beta$ of SMC-corrected configurations (target score matching).

> [!NOTE]
> This is a clean re-implementation of the code used for the paper, written with the help of AI coding agents and
> validated against the original code: on identical inputs and seeds the outputs agree up to float64 round-off, and
> are bitwise identical in most cases. `tests/test_*.py::test_matches_production_code_*` repeat this check against
> reference files produced by the original code. The networks in `weights/` are the ones used in the paper.

## Installation

```bash
pip install -e ".[notebooks,test]"   # torch >= 2.0, numpy, scipy
pytest tests                         # about 2 min on a CPU
```

## Quick start

```python
import torch
from astralattice import u1

net, config = u1.load_pretrained("u1_bb_L8")                  # trained at L = 8, beta in {6, ..., 96}
sampler = u1.make_sampler(net, config, length=8, beta=6.0,
                          rejuv_sweeps=4, rejuv_leapfrog=15, rejuv_step=0.17)
torch.manual_seed(0)
x, log_w = sampler.rollout(512, 1024, "cpu", smc_threshold=0.5)   # N = 512 particles, T = 1024 steps
est, exact = u1.estimates(x, log_w, sizes=(1, 2)), u1.exact_u1(8, 6.0)
print(f"chi_top = {est['chi_top']:.5f} (exact {exact['chi_top']:.5f}), plaquette = {est['plaq']:.5f} "
      f"(exact {exact['plaq']:.5f})")
```

About 4 minutes on four CPU cores. Errors come from independent runs (different seeds); the paper's runs use
N = 1024, T = 4096 and up to L = 64 with the same network (`scripts/sample.py u1`, notebook 2).

## Notebooks

| notebook | content | time (8 CPU cores) |
|---|---|---|
| [01_u1_paths_and_weights](notebooks/01_u1_paths_and_weights.ipynb) | The 2d U(1) path, path weights, resampling and HMC moves, against exact results | 8 min |
| [02_u1_transfer](notebooks/02_u1_transfer.ipynb) | A model trained at L = 8 used at larger L; topological susceptibility from the paper's runs | 35 min |
| [03_su3_wilson_loops](notebooks/03_su3_wilson_loops.ipynb) | 2d SU(3): noise in the Lie algebra, Wilson loops against the exact character expansion | 5 min |
| [04_double_well](notebooks/04_double_well.ipynb) | Lost-mode recovery in a double well (ASTRA against a reverse-KL path objective), and 2d $\phi^4$ | 40 min |

The notebooks run on a GPU (`cuda`) when one is available.

## Repository layout

```text
astralattice/    the library (u1, su3, phi4, double_well, exact 2d SU(N) references, smc helpers)
scripts/         training and sampling scripts; their defaults reproduce the paper's runs
notebooks/       tutorial notebooks
weights/         trained networks used in the paper, with training configuration and log
data/            exact references, per-run tables and the results of all production runs
tests/           unit tests and comparison with the original code
```

## Pretrained networks

| directory | theory | trained at | couplings |
|---|---|---|---|
| `weights/u1_bb_L8` | 2d U(1) | L = 8 | beta in {6, 13.5, 24, 37.5, 54, 96} (all U(1) results) |
| `weights/su3_2d_L8` | 2d SU(3) | L = 8 | beta in {6, 8, ..., 16} |
| `weights/phi4_L8_k<kappa>_h0` | 2d $\phi^4$ | L = 8 | kappa in {0.26, 0.27, 0.28, 0.29, 0.3}, h = 0 |
| `weights/phi4_L8_k<kappa>_h0.002` | 2d $\phi^4$ | L = 8 | kappa in {0.28, 0.3}, h = 0.002 |

Each directory holds `net.pt` (state dict), `result.json` (training configuration) and `log.txt` (training log).
`u1.load_pretrained(name)`, `su3.load_pretrained()` and `phi4.load_pretrained(kappa, h)` load them.

## Training and sampling

```bash
python scripts/sample.py u1 --length 16 --beta 24 --out-dir runs/u1_L16_b24     # 2d U(1), paper settings
python scripts/sample.py su3 --length 32 --beta 12 --out-dir runs/su3_L32_b12   # 2d SU(3), Wilson loops up to 4x4
python scripts/train.py u1 --out-dir runs/train_u1                              # recipe of weights/u1_bb_L8
python scripts/train.py su3 --out-dir runs/train_su3                            # recipe of weights/su3_2d_L8
python scripts/sample.py phi4 --kappa 0.28 --field 0.002 --out-dir runs/phi4      # 2d phi^4 at L = 32
python scripts/train.py phi4 --kappa 0.28 --out-dir runs/train_phi4             # recipe of weights/phi4_L8_k0.28_h0
python scripts/train.py dw --objective astra --out-dir runs/dw_astra            # double well: lost-mode recovery
python scripts/train.py dw --objective rkl --out-dir runs/dw_rkl                # reverse-KL comparison
```

Production runs used NVIDIA GPUs (`--device cuda`); training on a GPU is not bitwise reproducible.

## Data

| path | content |
|---|---|
| `data/exact/` | exact finite-volume references: 2d U(1) (log Z, plaquette, Q^2, P(Q), Wilson loops), 2d SU(2) and SU(3) Wilson loops and Polyakov correlators, and a heat-bath check at L = 4 |
| `data/tables/u1_runs_all.csv` | one row per production run of 2d U(1) (lines of constant physics, ablations, finite-N runs): configuration, seed, estimates, log Z, resampling steps, ancestors |
| `data/tables/u1_hmc_wilson.csv` | reference HMC: tau_int of Q, chi_top and Wilson loops |
| `data/runs.tar.xz` | `result.json` (and `log.txt`) of the runs behind the other results, one directory per experiment |
| `data/logs.tar.xz` | representative logs of 2d U(1) production runs |

Directories in `runs.tar.xz`: `u1_lcp_N4096`, `u1_lcp_5_32`, `u1_lcp_5_32_extra` (lines of constant physics),
`u1_L32_L64` (L = 32 at beta 7, 8, 10 and L = 64), `u1_L32_N4096`, `u1_scans_L16`, `u1_scans_L32` (path length, HMC
moves, resampling threshold), `u1_ais_L16` (annealed importance sampling baseline), `u1_training_correction`,
`su3_2d_seed0`, `su3_2d_seed1`, `dw_sampling`, `dw_sampling_flows`, `dw_mode_recovery`, `dw_mode_recovery_reference`,
`phi4`, `phi4_reference`. Every run used its own seed, and runs at the same point are independent.

## Conventions

- Wilson action `S = -beta sum_P cos theta_P` for U(1) and `S = -(beta/3) sum_P Re tr U_P` for SU(3).
- U(1) links are real angles of shape `(batch, 2, L, L)`; SU(3) links are complex matrices of shape
  `(batch, 2, L, L, 3, 3)`. Direction 0 runs along the last axis.
- Path time t runs from 0 (simple distribution) to 1 (target).
- $\phi^4$: `S = sum_x [(1 - 2 lam) phi_x^2 + lam phi_x^4] - 2 kappa sum_<xy> phi_x phi_y - h sum_x phi_x`, which is the
  paper's form `phi^2 + lam (phi^2 - 1)^2` up to the constant lam V (so log Z differs by lam V).

## Citation

```bibtex
@article{Qian:2026astra,
    author = "Qian, Moxian and Chen, Shiyang and Du, Yuanqi",
    title = "{ASTRA: Action-based stochastic transport for lattice field theory}",
    eprint = "2611.41356",
    archivePrefix = "arXiv",
    primaryClass = "hep-lat",
    month = "11",
    year = "2026"
}
```

## License

MIT, see `LICENSE`.
