"""Double-well toy: recovery of a lost mode with ASTRA, compared with reverse-KL path training.

Target, d = k + m coordinates (k double-well coordinates, m Gaussian spectators):

    S(x) = sum_{i<k} [a (x_i^2 - b^2)^2 + h x_i] + sum_{i>=k} x_i^2 / 2

The wells sit near x_i = +-b; h < 0 makes the right well (x_i > 0) the heavier one.  The paper point is
a = 0.5, b = 2.5, h = -0.3 with k = m = 1.  (The original production code wrote the same action as
a (x^2 - mu^2)^2 - b' x, i.e. mu = b and b' = -h.)  Exact log Z and P(x_i > 0) follow from 1d quadrature.

Sampler: a variance-exploding stochastic bridge on t in [0, 1] with grid t_j = j / T,

    sigma_t = sigma_max (1 - t),   d_j = sigma_{t_j}^2 - sigma_{t_{j+1}}^2
    phi_t(x) = -|x|^2 / (2 (sigma_t^2 + v0)) + E_theta(x, t),   phi_1 = -S exactly

The Gaussian term carries no target information, so all knowledge of the wells is in the learned energy E_theta.

    forward   x_{j+1} = x_j + tame(d_j grad phi_{t_j}(x_j)) + sqrt(d_j) xi,   tame(u) = u / (1 + |u| / u_max)
    backward  b(x_j | x_{j+1}) = N(x_{j+1}, d_j)
    weights   x_0 ~ q_0 = N(0, sigma_max^2 + v0),  log w_0 = phi_0(x_0) - log q_0(x_0)
              log w += phi_{t_{j+1}}(x_{j+1}) - phi_{t_j}(x_j) + log b - log f

Taming keeps the Euler steps bounded; the weights use the kernel actually applied, so they stay exact.  SMC
resamples (systematic) when the ESS drops below ``threshold * N`` and rejuvenates with HMC sweeps that leave
exp(phi_t) invariant.  The intermediate density (``potential``) is the learned phi_t ("learned") or the Gaussian
term alone ("base"); the drift is learned in both cases.  The phi_t telescope, so E[Z_hat] = Z for any E_theta.

Training objectives:

    astra  pretraining: target-score regression on exact samples of one well only (the other well is "lost"),
           which also seed the training buffer.  Then per round: ``gen_batch`` independent paths from the
           defensive mixture (1 - alpha) Q_theta + alpha Q_base of path measures (Q_base uses the Gaussian drift
           alone), exact mixture weights, multinomial resampling of the endpoints, HMC sweeps on exp(-S), FIFO
           buffer, and ``train_steps`` steps of the target-score regression loss
               || grad phi_t(x_1 + sigma_t z) - F(x_1) ||^2 / d,   F = -grad S,  x_1 from the buffer
    rkl    reverse KL of path measures, reparameterised through the SDE (PIS / DDS family):
               E_{Q_theta}[-log w(path)] = KL(Q_theta || P) - log Z
           with the same pretraining, so both objectives start from the same one-well model.

Reproducibility: parameters are created and torch / numpy random numbers are consumed in the same order, shapes
and dtypes as the original production code, so a seeded run reproduces it to float64 round-off
(``tests/test_double_well.py::test_matches_production_code_dw``).
"""
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .smc import log_mean_exp, resample_index

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ----------------------------------------------------------------------------------------------- target

class DoubleWell:
    """S(x) = sum_{i<k} [a (x_i^2 - b^2)^2 + h x_i] + sum_{i>=k} x_i^2 / 2 on configurations x of shape [N, k + m]."""

    def __init__(self, a=0.5, b=2.5, h=-0.3, k=1, m=1):
        self.a, self.b, self.h, self.k, self.m = a, b, h, k, m
        self.dim = k + m
        g = np.linspace(-6.0 * max(b, 1.0), 6.0 * max(b, 1.0), 1200001)
        logp = -(a * (g ** 2 - b ** 2) ** 2 + h * g)
        mx = logp.max()
        p = np.exp(logp - mx)
        z1 = _trapz(p, g)
        self.log_z1 = math.log(z1) + mx                         # one well coordinate
        self.p_right = float(_trapz(p[g > 0], g[g > 0]) / z1)  # P(x_i > 0) of one well coordinate

    def action(self, x):
        w, r = x[:, :self.k], x[:, self.k:]
        return (self.a * (w ** 2 - self.b ** 2) ** 2 + self.h * w).sum(1) + 0.5 * (r ** 2).sum(1)

    def force(self, x):
        """F = -grad S (autograd)."""
        with torch.enable_grad():
            y = x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.action(y).sum(), y)
        return -g

    def exact(self):
        """Exact log Z and P(x_i > 0) by quadrature."""
        return {"log_z": self.k * self.log_z1 + 0.5 * self.m * math.log(2 * math.pi), "p_right": self.p_right}

    def sample(self, n, device="cpu", dtype=torch.float64):
        """Exact samples: inverse CDF of the 1d well marginal (numpy global RNG), Gaussians for the spectators."""
        if not hasattr(self, "_cdf"):
            g = np.linspace(-6.0 * max(self.b, 1.0), 6.0 * max(self.b, 1.0), 200001)
            lp = -(self.a * (g ** 2 - self.b ** 2) ** 2 + self.h * g)
            c = np.cumsum(np.exp(lp - lp.max()))
            self._grid, self._cdf = g, c / c[-1]
        u = np.random.random((n, self.k))
        w = torch.tensor(np.interp(u, self._cdf, self._grid), device=device, dtype=dtype)
        return torch.cat([w, torch.randn(n, self.m, device=device, dtype=dtype)], 1)

    def modes(self, x):
        """Sign pattern of the k well coordinates as an integer in [0, 2^k)."""
        bits = (x[:, :self.k] > 0).long()
        return (bits * (2 ** torch.arange(self.k, device=x.device))).sum(1)

    def mode_probs(self):
        """Exact probabilities of the 2^k sign patterns."""
        ones = np.array([bin(i).count("1") for i in range(2 ** self.k)])
        return self.p_right ** ones * (1 - self.p_right) ** (self.k - ones)


# ----------------------------------------------------------------------------------------------- network

def time_features(t, n=8):
    """Fourier features [sin(pi j t), cos(pi j t)], j = 1..n."""
    k = torch.arange(1, n + 1, device=t.device, dtype=t.dtype)
    a = math.pi * t.reshape(-1, 1) * k
    return torch.cat([a.sin(), a.cos()], 1)


class EnergyNet(nn.Module):
    """E_theta(x, t): SiLU MLP on [x, time features]; zero-initialised head, so the untrained E_theta vanishes.

    Build it in the default float32 and cast with ``.to(dtype)`` afterwards: the initial parameters then equal those
    of the production code for the same seed.
    """

    def __init__(self, dim, width=128, depth=3):
        super().__init__()
        layers, d = [], dim + 16
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, t):
        tf = time_features(t.expand(x.shape[0]).to(x.dtype))
        return self.head(self.body(torch.cat([x, tf], 1))).squeeze(1)


# ----------------------------------------------------------------------------------------------- sampler

def hmc(x, log_prob, grad_log_prob, sweeps, leapfrog=10, step=0.2):
    """``sweeps`` HMC sweeps (unit mass, ``leapfrog`` steps of size ``step``) leaving exp(log_prob) invariant.

    Returns the new configurations and the acceptance rate of every sweep.
    """
    accs = []
    for _ in range(sweeps):
        p = torch.randn_like(x)
        h0 = -log_prob(x) + 0.5 * p.pow(2).sum(1)
        y, q = x, p + 0.5 * step * grad_log_prob(x)
        for i in range(leapfrog):
            y = y + step * q
            if i + 1 < leapfrog:
                q = q + step * grad_log_prob(y)
        q = q + 0.5 * step * grad_log_prob(y)
        h1 = -log_prob(y) + 0.5 * q.pow(2).sum(1)
        acc = torch.rand_like(h0).log() < (h0 - h1).detach()
        x = torch.where(acc.reshape(-1, 1), y, x).detach()
        accs.append(float(acc.double().mean()))
    return x, accs


class Sampler(nn.Module):
    """Stochastic bridge from q_0 = N(0, sigma_max^2 + init_var) to exp(-S) with learned drift (see module doc)."""

    def __init__(self, target, net, sigma_max=1.5, u_max=1.0, init_var=1.0):
        super().__init__()
        self.target, self.net = target, net
        self.sigma_max, self.u_max, self.init_var = sigma_max, u_max, init_var
        self.s0sq = sigma_max ** 2 + init_var

    def sigma2(self, t):
        return (self.sigma_max * max(1.0 - t, 0.0)) ** 2

    def log_density(self, x, t, learned=True, final=False):
        """phi_t(x): Gaussian term (+ E_theta if ``learned``); -S(x) if ``final``.  t: float or per-sample tensor."""
        if final:
            return -self.target.action(x)
        tt = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(x.shape[0])
        s2 = (self.sigma_max * (1.0 - tt).clamp(min=0.0)) ** 2
        base = -x.pow(2).sum(1) / (2 * (s2 + self.init_var))
        return base + self.net(x, tt) if learned else base

    def grad_log_density(self, x, t, create_graph=False, learned=True):
        """grad_x phi_t(x); with ``create_graph`` differentiable in theta (and in x if x requires grad)."""
        with torch.enable_grad():
            y = x if (create_graph and x.requires_grad) else x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.log_density(y, t, learned=learned).sum(), y, create_graph=create_graph)
        return g

    def drift_mean(self, x, t, d, create_graph=False, learned=True):
        """Mean of the forward kernel: x + tame(d grad phi_t(x))."""
        u = d * self.grad_log_density(x, t, create_graph=create_graph, learned=learned)
        return x + u / (1.0 + u.abs() / self.u_max)

    def log_q0(self, x):
        return -x.pow(2).sum(1) / (2 * self.s0sq) - 0.5 * self.target.dim * math.log(2 * math.pi * self.s0sq)

    def increment(self, x, t0, t1, xi, potential="learned", final=False):
        """One forward step with given noise xi: returns x_1 and the log-weight increment
        phi_{t1}(x_1) - phi_{t0}(x) + log b(x | x_1) - log f(x_1 | x)."""
        learned = potential == "learned"
        d = self.sigma2(t0) - self.sigma2(t1)
        mean = self.drift_mean(x, t0, d)
        x1 = mean + math.sqrt(d) * xi
        phi1 = self.log_density(x1, t1, learned, final)
        phi0 = self.log_density(x, t0, learned)
        return x1, phi1 - phi0 + ((x1 - mean).pow(2).sum(1) - (x - x1).pow(2).sum(1)) / (2 * d)

    @torch.no_grad()
    def smc(self, n, steps, threshold=0.5, rejuv=4, leapfrog=10, step=0.2, potential="learned", device="cpu",
            dtype=torch.float64):
        """SMC with HMC rejuvenation (``threshold = 0``: plain importance sampling of whole paths).

        Returns final x [n, d], log w [n], log Z_hat and diagnostics (resamples, final ESS, distinct ancestors,
        mean rejuvenation acceptance).
        """
        learned = potential == "learned"
        x = torch.randn(n, self.target.dim, device=device, dtype=dtype) * math.sqrt(self.s0sq)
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
            logw = logw + phi1 - phi + ((x1 - mean).pow(2).sum(1) - (x - x1).pow(2).sum(1)) / (2 * d)
            x, phi = x1, phi1
            if threshold > 0 and j + 1 < steps:
                w = torch.softmax(logw, 0)
                if 1.0 / float((w ** 2).sum()) < threshold * n:
                    log_z += float(log_mean_exp(logw))
                    idx = resample_index(logw, n)
                    x, anc = x[idx], anc[idx]
                    logw = torch.zeros_like(logw)
                    resamples += 1
                    if rejuv > 0:
                        x, a = hmc(x, lambda y: self.log_density(y, t1, learned),
                                   lambda y: self.grad_log_density(y, t1, learned=learned), rejuv, leapfrog, step)
                        accs += a
                    phi = self.log_density(x, t1, learned)
        log_z += float(log_mean_exp(logw))
        w = torch.softmax(logw, 0)
        return x, logw, log_z, {"resamples": resamples, "ess": float(1.0 / (w ** 2).sum() / n),
                                "ancestors": int(torch.unique(anc).numel()),
                                "rejuv_acc": float(np.mean(accs)) if accs else None}

    @torch.no_grad()
    def defensive_paths(self, n, steps, alpha, device="cpu", dtype=torch.float64):
        """Independent paths from the defensive mixture (1 - alpha) Q_theta + alpha Q_base of path measures, each path
        drawn whole from one component.  Exact log weight: -S(x_T) + log B - log q_mix."""
        x = torch.randn(n, self.target.dim, device=device, dtype=dtype) * math.sqrt(self.s0sq)
        lq0 = self.log_q0(x)
        comp = (torch.rand(n, device=device, dtype=dtype) < alpha).reshape(-1, 1)
        lfl = torch.zeros(n, device=device, dtype=dtype)
        lfb = torch.zeros_like(lfl)
        lb = torch.zeros_like(lfl)
        ts = [j / steps for j in range(steps + 1)]
        for j in range(steps):
            t0 = ts[j]
            d = self.sigma2(t0) - self.sigma2(ts[j + 1])
            ml = self.drift_mean(x, t0, d, learned=True)
            mb = self.drift_mean(x, t0, d, learned=False)
            x1 = torch.where(comp, mb, ml) + math.sqrt(d) * torch.randn_like(x)
            lfl = lfl - (x1 - ml).pow(2).sum(1) / (2 * d)
            lfb = lfb - (x1 - mb).pow(2).sum(1) / (2 * d)
            lb = lb - (x - x1).pow(2).sum(1) / (2 * d)
            x = x1
        lmix = lq0 + torch.logaddexp(math.log1p(-alpha) + lfl, math.log(alpha) + lfb)
        logw = -self.target.action(x) + lb - lmix
        log_z = float(log_mean_exp(logw))
        w = torch.softmax(logw, 0)
        return x, logw, log_z, {"resamples": 0, "ess": float(1.0 / (w ** 2).sum() / n), "ancestors": n,
                                "rejuv_acc": None, "base_paths": int(comp.sum()),
                                "base_weight": float(w[comp.reshape(-1)].sum())}

    def path_log_weight(self, n, steps, device="cpu", dtype=torch.float64):
        """Full path log weight without resampling, reparameterised through the SDE (differentiable in theta).
        Returns log w [n] and the endpoints."""
        ts = [j / steps for j in range(steps + 1)]
        x = torch.randn(n, self.target.dim, device=device, dtype=dtype) * math.sqrt(self.s0sq)
        logw = -self.log_q0(x)
        for j in range(steps):
            t0, t1 = ts[j], ts[j + 1]
            d = self.sigma2(t0) - self.sigma2(t1)
            mean = self.drift_mean(x, t0, d, create_graph=True)
            x1 = mean + math.sqrt(d) * torch.randn_like(x)
            logw = logw + ((x1 - mean).pow(2).sum(1) - (x - x1).pow(2).sum(1)) / (2 * d)
            x = x1
        return logw - self.target.action(x), x                  # phi_0 and the intermediate phi telescope


# ----------------------------------------------------------------------------------------------- training

def astra_loss(sampler, x1, f1, t, z=None):
    """Target-score regression || grad phi_t(x1 + sigma_t z) - F(x1) ||^2 / d with per-sample t."""
    z = torch.randn_like(x1) if z is None else z
    sig = sampler.sigma_max * (1.0 - t).clamp(min=0.0)
    xt = (x1 + sig.reshape(-1, 1) * z).requires_grad_(True)
    s = sampler.grad_log_density(xt, t, create_graph=True)
    return (s - f1).pow(2).sum(1).mean() / sampler.target.dim


def mode_stats(target, x, w=None):
    """P(x_i > 0) averaged over the well coordinates and the 2^k sign-pattern probabilities of a weighted set."""
    n = x.shape[0]
    w = torch.full((n,), 1.0 / n, device=x.device, dtype=torch.float64) if w is None else (w / w.sum()).double()
    pm = torch.zeros(2 ** target.k, dtype=torch.float64, device=x.device)
    pm.index_add_(0, target.modes(x), w)
    return {"p_right": float((w[:, None] * (x[:, :target.k] > 0).double()).sum(0).mean()),
            "mode_probs": [float(v) for v in pm.cpu()]}


@dataclass
class Config:
    """Defaults reproduce the paper run (ASTRA, lost-mode recovery)."""
    a: float = 0.5                  # barrier scale
    b: float = 2.5                  # well positions +-b
    h: float = -0.3                 # tilt (h < 0 favours x > 0)
    k: int = 1                      # double-well coordinates
    m: int = 1                      # Gaussian spectator coordinates
    objective: str = "astra"        # astra | rkl
    sigma_max: float = 1.5
    u_max: float = 1.0              # drift taming scale
    init_var: float = 1.0           # v0
    width: int = 128
    depth: int = 3
    rounds: int = 20
    train_steps: int = 100          # optimiser steps per round
    batch: int = 256
    lr: float = 1e-3
    train_path_steps: int = 64      # rkl: SDE steps of a training path
    gen_batch: int = 1024           # astra: paths generated per round
    gen_steps: int = 128            # astra: SDE steps of a generated path
    buffer: int = 32768             # astra: FIFO buffer capacity
    defensive: float = 0.1          # astra: fraction alpha of Gaussian-drift paths
    pretrain_steps: int = 2000
    pretrain_side: str = "pos"      # pos | neg: the well seen in pretraining
    move_sweeps: int = 2            # astra: HMC sweeps on exp(-S) for new buffer entries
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


def build(cfg):
    """Seed (torch and numpy with cfg.seed), then create target, energy network (float32 init, cast to float64)
    and sampler, in the production order."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    target = DoubleWell(cfg.a, cfg.b, cfg.h, cfg.k, cfg.m)
    net = EnergyNet(target.dim, cfg.width, cfg.depth).to(cfg.device, torch.float64)
    return Sampler(target, net, cfg.sigma_max, cfg.u_max, cfg.init_var)


def train(sampler, cfg, log=print):
    """Pretraining on one well, then ``cfg.rounds`` rounds of ``cfg.objective``.  Returns one record per round
    (round -1 = pretraining) with the loss and the raw / weighted mode occupation of the generated samples."""
    tg, device, dtype = sampler.target, cfg.device, torch.float64
    opt = torch.optim.Adam(sampler.net.parameters(), lr=cfg.lr)
    hist, n_upd, buffer = [], 0, None
    t_start = time.time()
    if cfg.pretrain_steps > 0:
        side = 1.0 if cfg.pretrain_side == "pos" else -1.0
        pool = tg.sample(20 * cfg.gen_batch, device, dtype)
        pool = pool[(pool[:, 0] * side) > 0][:cfg.gen_batch * 4]
        for _ in range(cfg.pretrain_steps):
            x1 = pool[torch.randint(len(pool), (cfg.batch,), device=device)]
            loss = astra_loss(sampler, x1, tg.force(x1), torch.rand(cfg.batch, device=device, dtype=dtype) * (1 - 1e-3))
            opt.zero_grad()
            loss.backward()
            opt.step()
            n_upd += 1
        # diagnostic of the pretrained generator (also keeps the random stream aligned with the production code)
        xg, lwg, _, _ = sampler.smc(cfg.gen_batch, cfg.gen_steps, 0.0, 0, cfg.leapfrog, cfg.step, "learned",
                                    device, dtype)
        if cfg.objective == "astra":
            buffer = pool[:cfg.gen_batch]
        rec = {"round": -1, "loss": loss.item(), "raw": mode_stats(tg, xg),
               "weighted": mode_stats(tg, xg, torch.softmax(lwg, 0)),
               "buffer": mode_stats(tg, buffer) if buffer is not None else None,
               "updates": n_upd, "seconds": time.time() - t_start}
        hist.append(rec)
        log(json.dumps(rec))
    for rnd in range(cfg.rounds):
        losses = []
        if cfg.objective == "astra":
            if cfg.defensive > 0:
                x, logw, lz, diag = sampler.defensive_paths(cfg.gen_batch, cfg.gen_steps, cfg.defensive, device, dtype)
            else:
                x, logw, lz, diag = sampler.smc(cfg.gen_batch, cfg.gen_steps, 0.0, 0, cfg.leapfrog, cfg.step,
                                                "learned", device, dtype)
            st_raw, st_wtd = mode_stats(tg, x), mode_stats(tg, x, torch.softmax(logw, 0))
            new = x[resample_index(logw, cfg.gen_batch, "multinomial")]
            for _ in range(cfg.move_sweeps):                       # HMC on exp(-S) for the new buffer entries
                new, _ = hmc(new, lambda y: -tg.action(y), tg.force, 1, cfg.leapfrog, cfg.step)
            buffer = new if buffer is None else torch.cat([buffer, new])[-cfg.buffer:]
            for _ in range(cfg.train_steps):
                x1 = buffer[torch.randint(len(buffer), (cfg.batch,), device=device)]
                loss = astra_loss(sampler, x1, tg.force(x1),
                                  torch.rand(cfg.batch, device=device, dtype=dtype) * (1 - 1e-3))
                opt.zero_grad()
                loss.backward()
                opt.step()
                n_upd += 1
                losses.append(loss.item())
            rec = {"round": rnd, "loss": float(np.mean(losses)), "gen_log_z": lz, "raw": st_raw, "weighted": st_wtd,
                   "post_hmc": mode_stats(tg, new), "buffer": mode_stats(tg, buffer), "buffer_size": len(buffer),
                   **diag}
        elif cfg.objective == "rkl":
            lws, ends = [], []
            for _ in range(cfg.train_steps):
                lw, xe = sampler.path_log_weight(cfg.batch, cfg.train_path_steps, device, dtype)
                loss = -lw.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sampler.net.parameters(), 10.0)
                opt.step()
                n_upd += 1
                losses.append(loss.item())
                lws.append(lw.detach())
                ends.append(xe.detach())
            lw, xe = torch.cat(lws), torch.cat(ends)
            rec = {"round": rnd, "loss": float(np.mean(losses)),
                   "train_ess": float(torch.softmax(lw, 0).pow(2).sum() ** -1 / len(lw)),
                   "train_log_z_elbo": float(lw.mean()), "raw": mode_stats(tg, xe),
                   "weighted": mode_stats(tg, xe, torch.softmax(lw, 0))}
        else:
            raise ValueError(f"unknown objective {cfg.objective!r}")
        rec.update(updates=n_upd, seconds=time.time() - t_start)
        hist.append(rec)
        log(json.dumps(rec))
    return hist


# ----------------------------------------------------------------------------------------------- evaluation

def _mean_err(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "err": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None}


def evaluate(sampler, cfg, log=print):
    """Independent sampling runs (seeded once with cfg.eval_seed): plain importance sampling ("is") and SMC with
    HMC rejuvenation for each intermediate density in cfg.eval_potentials ("smc_learned", "smc_base").

    Per run: log Z_hat, P(right), sign-pattern probabilities, their total-variation distance to the exact ones,
    resamples, ESS, distinct ancestors.  The summary gives mean and standard error over runs and, for k = 1, the
    effective-sample fraction p (1 - p) / (N Var P_hat).
    """
    torch.manual_seed(cfg.eval_seed)
    np.random.seed(cfg.eval_seed)
    target, exact = sampler.target, sampler.target.exact()
    modes = [("is", 0.0, 0, "learned")] + [(f"smc_{p}", cfg.smc_threshold, cfg.rejuv, p) for p in cfg.eval_potentials]
    out = {}
    for name, thr, rj, pot in modes:
        runs = []
        for _ in range(cfg.eval_runs):
            t0 = time.time()
            x, logw, lz, diag = sampler.smc(cfg.eval_n, cfg.eval_steps, thr, rj, cfg.leapfrog, cfg.step, pot,
                                            cfg.device, torch.float64)
            rec = {"log_z": lz, **diag, "seconds": time.time() - t0, **mode_stats(target, x, torch.softmax(logw, 0))}
            pm = np.array(rec["mode_probs"])
            rec["tv_modes"] = float(0.5 * np.abs(pm - target.mode_probs()).sum())
            rec["modes_covered"] = int((pm > 1e-3 / 2 ** target.k).sum())
            runs.append(rec)
        summ = {key: _mean_err([q[key] for q in runs if q[key] is not None]) for key in runs[0]
                if isinstance(runs[0][key], (int, float)) and any(q[key] is not None for q in runs)}
        if len(runs) > 1 and target.k == 1:
            pv = np.array([q["p_right"] for q in runs])
            p = exact["p_right"]
            summ["neff_frac_p_right"] = float(p * (1 - p) / max(cfg.eval_n * pv.var(ddof=1), 1e-300))
        out[name] = {"intermediate_density": pot if thr > 0 else "telescopes (IS)", "runs": runs, "summary": summ}
        log(f"eval {name}: P(right) = {summ['p_right']['mean']:.4f} +- {summ['p_right']['err'] or 0:.4f} "
            f"(exact {exact['p_right']:.4f}), log Z = {summ['log_z']['mean']:.4f} (exact {exact['log_z']:.4f})")
    return out


def run(cfg, log=print):
    """build -> train -> evaluate.  Returns (sampler, result dict)."""
    sampler = build(cfg)
    exact = sampler.target.exact()
    log(f"exact log Z = {exact['log_z']:.6f}, P(right) = {exact['p_right']:.6f}")
    hist = train(sampler, cfg, log)
    ev = evaluate(sampler, cfg, log)
    return sampler, {"exact": exact, "history": hist, "evaluation": ev}
