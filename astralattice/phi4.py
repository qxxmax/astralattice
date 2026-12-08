"""ASTRA for two-dimensional phi^4 theory on a periodic L x L lattice.

Target.  pi(phi) ~ exp(-S(phi)) with

    S(phi) = sum_x [(1 - 2 lam) phi_x^2 + lam phi_x^4] - 2 kappa sum_{x, mu} phi_x phi_{x+mu} - h sum_x phi_x,

each nearest-neighbour bond counted once.  This equals sum_x [phi_x^2 + lam (phi_x^2 - 1)^2] - ... of the paper up
to the constant lam V (V = L^2), so log Z here is the paper's log Z plus lam V; all other observables agree.
Fields are stored as ``x[N, L, L]``.  The magnetization is m = V^{-1} sum_x phi_x; the paper reports
P_+ = Pr(m > 0) and <|m|>.  At h = 0 the theory is Z2 symmetric and P_+ = 1/2 exactly.

Path.  Variance-exploding bridge on t in [0, 1] with grid t_j = j / T,

    sigma_t = sigma_max (1 - t),   d_j = sigma_{t_j}^2 - sigma_{t_{j+1}}^2,
    phi_t(x) = -S(x) / (1 + sigma_t^2) + E_theta(x, t),   phi_1 = -S exactly.

The analytic base -S / (1 + sigma_t^2) is the noise-smoothed action (exact for a quadratic action of unit
curvature).  The learned residual E_theta is symmetrized, E_theta(x) = [E0(x, t) + E0(-x, t)] / 2, so at h = 0 the
drift, the weights and the HMC moves are Z2 equivariant; the field term enters only through S, i.e. exactly.

    forward   x_{j+1} = x_j + tame(d_j grad phi_{t_j}(x_j)) + sqrt(d_j) xi,   tame(u) = u / (1 + |u| / u_max)
    backward  b(x_j | x_{j+1}) = N(x_{j+1}, d_j)
    weights   x_0 ~ q_0 = N(0, sigma_max^2 + v0),  log w_0 = phi_0(x_0) - log q_0(x_0)
              log w += phi_{t_{j+1}}(x_{j+1}) - phi_{t_j}(x_j) + log b - log f

Taming is componentwise and keeps the Euler steps of the quartic force bounded; the weights use the kernel
actually applied, so they stay exact.  SMC resamples (systematic) when the ESS drops below ``threshold * N`` and
rejuvenates with HMC sweeps that leave exp(phi_t) invariant.  The intermediate density (``potential``) is the
learned phi_t ("learned") or the analytic base alone ("base"); the drift is learned in both cases.  The phi_t
telescope, so E[Z_hat] = Z for any E_theta.

Training (ASTRA).  Per round: SMC with HMC rejuvenation generates ``gen_batch`` configurations, which are
resampled (multinomial) by their final weights, moved by ``move_sweeps`` HMC sweeps on exp(-S), and appended to a
FIFO replay buffer.  Then ``train_steps`` Adam steps of the target-score regression

    || grad phi_t(x_1 + sigma_t z) - F(x_1) ||^2 / V,   F = -grad S,  x_1 from the buffer,  t ~ U[0, 0.999).

Reproducibility: parameters are created and torch / numpy random numbers are consumed in the same order, shapes and
dtypes as the original production code, so a seeded run reproduces it to float64 round-off
(``tests/test_phi4.py::test_matches_production_code_phi4``).  Evaluation seeds every run separately
(torch and numpy seed ``eval_seed + 7919 i + r`` for mode i and run r), as in the paper runs.
"""
import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .double_well import time_features
from .smc import log_mean_exp

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
DT = torch.float64
KAPPAS = (0.26, 0.27, 0.28, 0.29, 0.3)            # pretrained models at h = 0 (L = 8, lam = 0.022)
KAPPAS_FIELD = (0.28, 0.3)                         # pretrained models at h = 0.002


# ----------------------------------------------------------------------------------------------- theory

class Phi4:
    """S(phi) on fields x[N, L, L] (see module doc); direction 0 is the last axis, direction 1 the second to last."""

    def __init__(self, length, kappa, lam=0.022, h=0.0):
        self.length, self.kappa, self.lam, self.h = length, kappa, lam, h
        self.shape = (length, length)
        self.dim = length * length

    def action(self, x):
        s = (1 - 2 * self.lam) * x ** 2 + self.lam * x ** 4
        s = s - 2 * self.kappa * x * (torch.roll(x, 1, -1) + torch.roll(x, 1, -2))
        s = s.sum((-1, -2))
        return s - self.h * x.sum((-1, -2)) if self.h else s

    def force(self, x):
        """F = -grad S (autograd, as in the production code)."""
        with torch.enable_grad():
            y = x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.action(y).sum(), y)
        return -g

    def force_analytic(self, x):
        """Closed form of F = -grad S (equal to ``force`` up to round-off)."""
        nb = sum(torch.roll(x, s, d) for s in (1, -1) for d in (-1, -2))
        return -(2 * (1 - 2 * self.lam) * x + 4 * self.lam * x ** 3 - 2 * self.kappa * nb - self.h)

    @staticmethod
    def magnetization(x):
        return x.reshape(x.shape[0], -1).mean(1)

    def exact(self):
        """P_+ = 1/2 by symmetry at h = 0; no closed form otherwise (nan)."""
        return {"p_pos": 0.5 if self.h == 0.0 else float("nan")}


def mag_stats(x, w=None):
    """Weighted P_+ = Pr(m > 0), <|m|>, <m^2>, <m>, <m^4> of configurations x (uniform weights if w is None)."""
    n = x.shape[0]
    w = torch.full((n,), 1.0 / n, device=x.device, dtype=torch.float64) if w is None else (w / w.sum()).double()
    mag = x.reshape(n, -1).mean(1).double()
    return {"p_pos": float((w * (mag > 0).double()).sum()), "abs_m": float((w * mag.abs()).sum()),
            "m2": float((w * mag ** 2).sum()), "m": float((w * mag).sum()), "m4": float((w * mag ** 4).sum())}


# ----------------------------------------------------------------------------------------------- network

class EnergyNet(nn.Module):
    """Z2-symmetrized convolutional energy E_theta(x, t) = [E0(x, t) + E0(-x, t)] / 2.

    E0 is a sum of per-site energy densities: features (phi, phi^2, phi^3), ``depth`` periodic 3 x 3 convolutions with
    SiLU and a time FiLM (scale 1 + a(t), shift b(t)), 1 x 1 head initialised to zero.  The parameter names are those
    of the trained weights.  Build in the default float32 and cast with ``.to(dtype)``: the initial parameters then
    equal those of the production code for the same seed.
    """

    def __init__(self, width=32, depth=3):
        super().__init__()
        self.width, self.depth = width, depth
        self.convs = nn.ModuleList([nn.Conv2d(3 if i == 0 else width, width, 3, padding=1, padding_mode="circular")
                                    for i in range(depth)])
        self.film = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 2 * depth * width))
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def energy(self, x, t):
        """Unsymmetrized E0(x, t), x[N, L, L], t[N]."""
        tf = time_features(t.expand(x.shape[0]).to(x.dtype))
        film = self.film(tf).reshape(x.shape[0], self.depth, 2, self.width, 1, 1)
        h = torch.stack([x, x ** 2, x ** 3], 1)
        for i, c in enumerate(self.convs):
            h = torch.nn.functional.silu(c(h) * (1 + film[:, i, 0]) + film[:, i, 1])
        return self.head(h).sum((1, 2, 3))

    def forward(self, x, t):
        return 0.5 * (self.energy(x, t) + self.energy(-x, t))


# ----------------------------------------------------------------------------------------------- sampler

def hmc(x, log_prob, grad_log_prob, sweeps, leapfrog=10, step=0.2):
    """``sweeps`` HMC sweeps (unit mass) on fields x[N, L, L] leaving exp(log_prob) invariant.

    Returns the new fields and the acceptance rate of every sweep.
    """
    dims = tuple(range(1, x.dim()))
    accs = []
    for _ in range(sweeps):
        p = torch.randn_like(x)
        h0 = -log_prob(x) + 0.5 * p.pow(2).sum(dims)
        y, q = x, p + 0.5 * step * grad_log_prob(x)
        for i in range(leapfrog):
            y = y + step * q
            if i + 1 < leapfrog:
                q = q + step * grad_log_prob(y)
        q = q + 0.5 * step * grad_log_prob(y)
        h1 = -log_prob(y) + 0.5 * q.pow(2).sum(dims)
        acc = torch.rand_like(h0).log() < (h0 - h1).detach()
        x = torch.where(acc.reshape(-1, *[1] * len(dims)), y, x).detach()
        accs.append(float(acc.double().mean()))
    return x, accs


def _systematic(w, n):
    """Systematic resampling indices from normalized weights w (one uniform, same arithmetic as production)."""
    u = (torch.rand(1, device=w.device, dtype=w.dtype) + torch.arange(n, device=w.device, dtype=w.dtype)) / n
    return torch.searchsorted(torch.cumsum(w, 0), u).clamp(max=n - 1)


class Sampler(nn.Module):
    """Stochastic bridge from q_0 = N(0, sigma_max^2 + init_var) to exp(-S) with learned drift (see module doc)."""

    def __init__(self, target, net, sigma_max=3.0, u_max=1.0, init_var=1.0):
        super().__init__()
        self.target, self.net = target, net
        self.sigma_max, self.u_max, self.init_var = sigma_max, u_max, init_var
        self.s0sq = sigma_max ** 2 + init_var
        self.dims = (1, 2)

    def sigma2(self, t):
        return (self.sigma_max * max(1.0 - t, 0.0)) ** 2

    def log_density(self, x, t, learned=True, final=False):
        """phi_t(x): analytic base (+ E_theta if ``learned``); -S(x) if ``final``.  t: float or per-sample tensor."""
        if final:
            return -self.target.action(x)
        tt = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(x.shape[0])
        s2 = (self.sigma_max * (1.0 - tt).clamp(min=0.0)) ** 2
        base = -self.target.action(x) / (1.0 + s2)
        return base + self.net(x, tt) if learned else base

    def grad_log_density(self, x, t, create_graph=False, learned=True):
        """grad_x phi_t(x); with ``create_graph`` differentiable in theta (and in x if x requires grad)."""
        with torch.enable_grad():
            y = x if (create_graph and x.requires_grad) else x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.log_density(y, t, learned=learned).sum(), y, create_graph=create_graph)
        return g

    def drift_mean(self, x, t, d, create_graph=False):
        """Mean of the forward kernel: x + tame(d grad phi_t(x)), always with the learned phi_t."""
        u = d * self.grad_log_density(x, t, create_graph=create_graph)
        return x + u / (1.0 + u.abs() / self.u_max)

    def log_q0(self, x):
        return -x.pow(2).sum(self.dims) / (2 * self.s0sq) - 0.5 * self.target.dim * math.log(2 * math.pi * self.s0sq)

    def increment(self, x, t0, t1, xi, potential="learned", final=False):
        """One forward step with given noise xi: returns x_1 and the log-weight increment
        phi_{t1}(x_1) - phi_{t0}(x) + log b(x | x_1) - log f(x_1 | x)."""
        learned = potential == "learned"
        d = self.sigma2(t0) - self.sigma2(t1)
        mean = self.drift_mean(x, t0, d)
        x1 = mean + math.sqrt(d) * xi
        phi1 = self.log_density(x1, t1, learned, final)
        phi0 = self.log_density(x, t0, learned)
        return x1, phi1 - phi0 + ((x1 - mean).pow(2).sum(self.dims) - (x - x1).pow(2).sum(self.dims)) / (2 * d)

    def rejuvenate(self, x, t, sweeps, leapfrog=10, step=0.2, potential="learned"):
        """HMC sweeps leaving exp(phi_t) invariant."""
        learned = potential == "learned"
        return hmc(x, lambda y: self.log_density(y, t, learned), lambda y: self.grad_log_density(y, t, learned=learned),
                   sweeps, leapfrog, step)

    @torch.no_grad()
    def smc(self, n, steps, threshold=0.5, rejuv=4, leapfrog=10, step=0.2, potential="learned", device="cpu",
            dtype=DT):
        """SMC with HMC rejuvenation (``threshold = 0``: plain importance sampling of whole paths).

        Returns final x [n, L, L], log w [n], log Z_hat and diagnostics (resamples, final normalized ESS, distinct
        ancestors, mean rejuvenation acceptance).
        """
        learned = potential == "learned"
        x = torch.randn(n, *self.target.shape, device=device, dtype=dtype) * math.sqrt(self.s0sq)
        phi = self.log_density(x, 0.0, learned)
        logw = phi - self.log_q0(x)
        log_z, resamples, accs = 0.0, 0, []
        anc = torch.arange(n, device=device)
        ts = [j / steps for j in range(steps + 1)]
        for j in range(steps):
            t0, t1 = ts[j], ts[j + 1]
            d = self.sigma2(t0) - self.sigma2(t1)
            mean = self.drift_mean(x, t0, d)
            x1 = mean + math.sqrt(d) * torch.randn_like(x)
            phi1 = self.log_density(x1, t1, learned, final=(j + 1 == steps))
            logw = logw + phi1 - phi + ((x1 - mean).pow(2).sum(self.dims) - (x - x1).pow(2).sum(self.dims)) / (2 * d)
            x, phi = x1, phi1
            if threshold > 0 and j + 1 < steps:
                w = torch.softmax(logw, 0)
                if 1.0 / float((w ** 2).sum()) < threshold * n:
                    log_z += float(log_mean_exp(logw))
                    idx = _systematic(w, n)
                    x, anc = x[idx], anc[idx]
                    logw = torch.zeros_like(logw)
                    resamples += 1
                    if rejuv > 0:
                        x, a = self.rejuvenate(x, t1, rejuv, leapfrog, step, potential)
                        accs += a
                    phi = self.log_density(x, t1, learned)
        log_z += float(log_mean_exp(logw))
        w = torch.softmax(logw, 0)
        return x, logw, log_z, {"resamples": resamples, "ess": float(1.0 / (w ** 2).sum() / n),
                                "ancestors": int(torch.unique(anc).numel()),
                                "rejuv_acc": float(np.mean(accs)) if accs else None}


# ----------------------------------------------------------------------------------------------- training

def astra_loss(sampler, x1, f1, t, z=None):
    """Target-score regression || grad phi_t(x1 + sigma_t z) - F(x1) ||^2 / V with per-sample t."""
    z = torch.randn_like(x1) if z is None else z
    sig = sampler.sigma_max * (1.0 - t).clamp(min=0.0)
    xt = (x1 + sig.reshape(-1, 1, 1) * z).requires_grad_(True)
    s = sampler.grad_log_density(xt, t, create_graph=True)
    return (s - f1).pow(2).sum(sampler.dims).mean() / sampler.target.dim


@dataclass
class Config:
    """Defaults reproduce the paper training runs (L = 8, lam = 0.022)."""
    length: int = 8
    kappa: float = 0.28
    lam: float = 0.022
    h: float = 0.0                  # external field
    sigma_max: float = 3.0
    u_max: float = 1.0              # drift taming scale
    init_var: float = 1.0           # v0
    width: int = 32
    depth: int = 3
    rounds: int = 20
    train_steps: int = 100          # optimiser steps per round
    batch: int = 256
    lr: float = 1e-3
    gen_batch: int = 1024           # configurations generated per round
    gen_steps: int = 128            # path steps of a generation run
    buffer: int = 32768             # FIFO replay buffer capacity
    move_sweeps: int = 2            # HMC sweeps on exp(-S) for new buffer entries
    smc_threshold: float = 0.5
    rejuv: int = 4                  # HMC rejuvenation sweeps after each resampling
    leapfrog: int = 10
    step: float = 0.2
    eval_steps: int = 256
    eval_n: int = 1024
    eval_runs: int = 16
    eval_potentials: tuple = ("learned", "base")
    seed: int = 0                   # net init and training randomness
    eval_seed: int = 12345          # sampling runs
    device: str = "cpu"


def make_sampler(net, cfg):
    """Sampler for the theory of ``cfg`` (length, kappa, lam, h) with the given network."""
    return Sampler(Phi4(cfg.length, cfg.kappa, cfg.lam, cfg.h), net, cfg.sigma_max, cfg.u_max, cfg.init_var)


def build(cfg):
    """Seed (torch and numpy with cfg.seed), then create the energy network (float32 init, cast to float64) and the
    sampler, in the production order."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    net = EnergyNet(cfg.width, cfg.depth).to(cfg.device, DT)
    return make_sampler(net, cfg)


def train(sampler, cfg, log=print):
    """``cfg.rounds`` rounds of ASTRA training (see module doc).  Returns one record per round with the loss, the
    magnetization statistics of the generated (raw and weighted), moved and buffered configurations and the SMC
    diagnostics of the generation run."""
    tg, device = sampler.target, cfg.device
    opt = torch.optim.Adam(sampler.net.parameters(), lr=cfg.lr)
    hist, n_upd, buffer = [], 0, None
    t_start = time.time()
    for rnd in range(cfg.rounds):
        x, logw, lz, diag = sampler.smc(cfg.gen_batch, cfg.gen_steps, cfg.smc_threshold, cfg.rejuv, cfg.leapfrog,
                                        cfg.step, "learned", device, DT)
        st_raw, st_wtd = mag_stats(x), mag_stats(x, torch.softmax(logw, 0))
        new = x[torch.multinomial(torch.softmax(logw, 0), cfg.gen_batch, replacement=True)]
        for _ in range(cfg.move_sweeps):                       # HMC on exp(-S) for the new buffer entries
            new, _ = hmc(new, lambda y: -tg.action(y), tg.force, 1, cfg.leapfrog, cfg.step)
        buffer = new if buffer is None else torch.cat([buffer, new])[-cfg.buffer:]
        losses = []
        for _ in range(cfg.train_steps):
            x1 = buffer[torch.randint(len(buffer), (cfg.batch,), device=device)]
            f1 = tg.force(x1)
            loss = astra_loss(sampler, x1, f1, torch.rand(cfg.batch, device=device, dtype=DT) * (1 - 1e-3))
            opt.zero_grad()
            loss.backward()
            opt.step()
            n_upd += 1
            losses.append(loss.item())
        rec = {"round": rnd, "loss": float(np.mean(losses)), "gen_log_z": lz, "raw": st_raw, "weighted": st_wtd,
               "post_hmc": mag_stats(new), "buffer": mag_stats(buffer), "buffer_size": len(buffer), **diag,
               "updates": n_upd, "seconds": time.time() - t_start}
        hist.append(rec)
        log(json.dumps(rec))
    return hist


# ----------------------------------------------------------------------------------------------- evaluation

def _mean_err(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "err": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None}


def evaluate(sampler, cfg, log=print, particles=False):
    """Independent sampling runs: plain importance sampling ("is") and SMC with HMC rejuvenation for each
    intermediate density in cfg.eval_potentials ("smc_learned", "smc_base").  Run r of mode i is seeded with
    eval_seed + 7919 i + r (torch and numpy).

    Per run: log Z_hat, P_+, <|m|>, <m^2>, <m>, <m^4> (weighted), resamples, final ESS, distinct ancestors,
    rejuvenation acceptance, wall time.  The summary gives mean and standard error over runs and, at h = 0, the
    effective-sample fraction p (1 - p) / (N Var P_+) with p = 1/2.  With ``particles`` every run also keeps the
    per-particle magnetization and log weight (numpy arrays, under ``"particles"``).
    """
    exact = sampler.target.exact()
    modes = [("is", 0.0, 0, "learned")] + [(f"smc_{p}", cfg.smc_threshold, cfg.rejuv, p) for p in cfg.eval_potentials]
    out = {}
    for mi, (name, thr, rj, pot) in enumerate(modes):
        runs, parts = [], []
        for r in range(cfg.eval_runs):
            torch.manual_seed(cfg.eval_seed + 7919 * mi + r)
            np.random.seed(cfg.eval_seed + 7919 * mi + r)
            t0 = time.time()
            x, logw, lz, diag = sampler.smc(cfg.eval_n, cfg.eval_steps, thr, rj, cfg.leapfrog, cfg.step, pot,
                                            cfg.device, DT)
            runs.append({"log_z": lz, **diag, "seconds": time.time() - t0, **mag_stats(x, torch.softmax(logw, 0))})
            if particles:
                parts.append({"m": Phi4.magnetization(x).cpu().numpy(), "log_w": logw.cpu().numpy()})
        summ = {key: _mean_err([q[key] for q in runs if q[key] is not None]) for key in runs[0]
                if any(isinstance(q[key], (int, float)) for q in runs)}
        if len(runs) > 1 and not math.isnan(exact["p_pos"]):
            pv = np.array([q["p_pos"] for q in runs])
            p = exact["p_pos"]
            summ["neff_frac_p_pos"] = float(p * (1 - p) / max(cfg.eval_n * pv.var(ddof=1), 1e-300))
        out[name] = {"intermediate_density": pot if thr > 0 else "telescopes (IS)", "runs": runs, "summary": summ}
        if particles:
            out[name]["particles"] = parts
        log(f"eval {name}: P_+ = {summ['p_pos']['mean']:.4f} +- {summ['p_pos']['err'] or 0:.4f}, "
            f"<|m|> = {summ['abs_m']['mean']:.4f} +- {summ['abs_m']['err'] or 0:.4f}, "
            f"log Z = {summ['log_z']['mean']:.4f} +- {summ['log_z']['err'] or 0:.4f}, "
            f"ancestors = {summ['ancestors']['mean']:.1f}")
    return out


def run(cfg, log=print):
    """build -> train -> evaluate.  Returns (sampler, result dict)."""
    sampler = build(cfg)
    hist = train(sampler, cfg, log)
    ev = evaluate(sampler, cfg, log)
    return sampler, {"exact": sampler.target.exact(), "history": hist, "evaluation": ev}


# ----------------------------------------------------------------------------------------------- pretrained models

def weights_name(kappa, h=0.0):
    """Directory name of the pretrained model, e.g. ``phi4_L8_k0.28_h0``."""
    return f"phi4_L8_k{kappa:g}_h{h:g}"


def load_pretrained(kappa=0.28, h=0.0, device="cpu", path=None):
    """Load the paper model for (kappa, h) (or the directory ``path``) with strict parameter matching.

    Returns ``(net, cfg)``: the network in float64 and eval mode on ``device`` and a Config with the training
    theory and sampler settings (length 8).  Change ``cfg.length`` (and the evaluation fields) to sample other
    volumes with ``make_sampler(net, cfg)``.
    """
    path = Path(path) if path is not None else WEIGHTS / weights_name(kappa, h)
    if not path.is_dir():
        raise FileNotFoundError(f"no pretrained phi^4 model at {path} (available kappa: {KAPPAS} at h = 0, "
                                f"{KAPPAS_FIELD} at h = 0.002)")
    a = json.loads((path / "config.json").read_text())["args"]
    cfg = Config(length=a["length"], kappa=a["kappa"], lam=a["lam"], h=a.get("field", a.get("h", 0.0)),
                 sigma_max=a["sigma_max"], u_max=a["u_max"], init_var=a["init_var"], width=a["width"] or 32,
                 depth=a["depth"], device=str(device))
    net = EnergyNet(cfg.width, cfg.depth).to(device, DT)
    net.load_state_dict(torch.load(path / "net.pt", map_location=device, weights_only=True), strict=True)
    net.eval()
    return net, cfg


# ----------------------------------------------------------------------------------------------- command line

def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _writer(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    f = open(os.path.join(out_dir, "log.txt"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def _config_json(cfg):
    a = asdict(cfg)
    a["field"] = a.pop("h")
    a["eval_potentials"] = list(a["eval_potentials"])
    return {"args": a, "torch": torch.__version__, "dtype": str(DT), "z2_symmetric_residual": True}


def train_main(argv=None):
    """Train a model (paper settings by default) and evaluate it at the training volume.

    Writes ``net.pt``, ``config.json`` (readable by ``load_pretrained(path=...)``), ``result.json`` and ``log.txt``
    into ``--out-dir``.  Returns the result dict.
    """
    d = Config()
    p = argparse.ArgumentParser(description="ASTRA training for 2d phi^4 theory")
    p.add_argument("--kappa", type=float, default=d.kappa)
    p.add_argument("--field", type=float, default=d.h, help="external field h")
    p.add_argument("--lam", type=float, default=d.lam)
    p.add_argument("--length", type=int, default=d.length)
    for k in ("rounds", "train_steps", "batch", "gen_batch", "gen_steps", "buffer", "move_sweeps", "rejuv",
              "eval_steps", "eval_n", "eval_runs", "seed", "eval_seed"):
        p.add_argument("--" + k.replace("_", "-"), type=int, default=getattr(d, k))
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--device", default=_default_device())
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    cfg = Config(length=a.length, kappa=a.kappa, lam=a.lam, h=a.field, rounds=a.rounds, train_steps=a.train_steps,
                 batch=a.batch, lr=a.lr, gen_batch=a.gen_batch, gen_steps=a.gen_steps, buffer=a.buffer,
                 move_sweeps=a.move_sweeps, rejuv=a.rejuv, eval_steps=a.eval_steps, eval_n=a.eval_n,
                 eval_runs=a.eval_runs, seed=a.seed, eval_seed=a.eval_seed, device=a.device)
    log = _writer(a.out_dir)
    config = _config_json(cfg)
    log(f"config {json.dumps(config)}")
    json.dump(config, open(os.path.join(a.out_dir, "config.json"), "w"), indent=1)
    sampler = build(cfg)
    hist = train(sampler, cfg, log)
    torch.save(sampler.net.state_dict(), os.path.join(a.out_dir, "net.pt"))
    ev = evaluate(sampler, cfg, log) if cfg.eval_runs > 0 else {}
    res = {"config": config, "exact": sampler.target.exact(), "history": hist, "evaluation": ev}
    json.dump(res, open(os.path.join(a.out_dir, "result.json"), "w"), indent=1)
    log("done")
    return res


def sample_main(argv=None):
    """Evaluate a pretrained model at volume L (paper evaluation settings by default: L = 32, N = 1024, T = 1024,
    10 runs, seed 777).

    Writes ``result.json`` (per-run and summary estimates per mode), ``particles.npz`` (per-run magnetization ``m``
    and log weight ``log_w`` of every particle, keys ``<mode>_run<r>_m`` / ``_log_w``) and ``log.txt`` into
    ``--out-dir``.  Returns the result dict.
    """
    p = argparse.ArgumentParser(description="ASTRA sampling of 2d phi^4 theory with a pretrained model")
    p.add_argument("--kappa", type=float, default=0.28, help="selects the pretrained model and the coupling")
    p.add_argument("--field", type=float, default=0.0, help="external field h (pretrained models: 0 or 0.002)")
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--weights", default=None, help="model directory (default: weights/phi4_L8_k<kappa>_h<field>)")
    p.add_argument("--eval-steps", type=int, default=1024, help="path steps T")
    p.add_argument("--eval-n", type=int, default=1024, help="particles N")
    p.add_argument("--eval-runs", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=777)
    p.add_argument("--potentials", nargs="+", choices=("learned", "base"), default=["learned", "base"],
                   help="intermediate densities of the SMC runs (plain IS is always run)")
    p.add_argument("--smc-threshold", type=float, default=0.5)
    p.add_argument("--rejuv", type=int, default=4)
    p.add_argument("--device", default=_default_device())
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    net, cfg = load_pretrained(a.kappa, a.field, a.device, a.weights)
    if a.weights is not None:                        # an explicit model may be applied at another coupling
        cfg.kappa, cfg.h = a.kappa, a.field
    elif (cfg.kappa, cfg.h) != (a.kappa, a.field):
        raise ValueError("model / coupling mismatch")
    cfg.length, cfg.eval_steps, cfg.eval_n, cfg.eval_runs = a.length, a.eval_steps, a.eval_n, a.eval_runs
    cfg.eval_seed, cfg.eval_potentials = a.eval_seed, tuple(a.potentials)
    cfg.smc_threshold, cfg.rejuv = a.smc_threshold, a.rejuv
    log = _writer(a.out_dir)
    config = _config_json(cfg)
    config["weights"] = str(a.weights) if a.weights else weights_name(a.kappa, a.field)
    log(f"config {json.dumps(config)}")
    sampler = make_sampler(net, cfg)
    ev = evaluate(sampler, cfg, log, particles=True)
    arrays = {f"{mode}_run{r}_{k}": v for mode, e in ev.items() for r, q in enumerate(e.pop("particles"))
              for k, v in q.items()}
    np.savez_compressed(os.path.join(a.out_dir, "particles.npz"), **arrays)
    res = {"config": config, "exact": sampler.target.exact(), "evaluation": ev}
    json.dump(res, open(os.path.join(a.out_dir, "result.json"), "w"), indent=1)
    log("done")
    return res
