"""ASTRA for 2d compact U(1) lattice gauge theory.

Target.  pi(x) ~ exp(-S(x)), S(x) = -beta sum_P cos P(x), on the link angles x of a periodic L x L lattice
with the flat link measure.  Links are stored as ``x[B, 2, L, L]``; direction 0 runs along the last axis,
direction 1 along the second to last.  log Z, <cos P>, P(Q), chi_top and Wilson loops are exact in finite
volume (character expansion), so every run is checked against exact numbers.

Path.  Variance-exploding noising x_t = x_1 + sigma(t) z with sigma(t) = sigma_max (1 - t)^rho, so the
intermediate density is p_t = pi * N(0, sigma(t)^2) and grad log p_t(x) = E[grad log pi(x_1) | x_t = x]
(target score identity).  The regression label for the drift is the force at x_1.

Drift.  ``score = curl^T(c_base + c_theta)``.  The base plaquette field is the score of independent Gaussian
plaquettes, c_base = -beta_eff(t) sin P with beta_eff = beta / (1 + 4 beta sigma^2) (each plaquette receives
the noise of its four links).  The learned residual c_theta = dE_theta / dP is the gradient of a gauge-invariant,
charge-conjugation-even energy E_theta(P, t, beta) = sum_P e_theta (``EnergyPlaqNet``).

Sampling.  Links stay unwrapped in R^{2V}.  x_0 is uniform on the cell [-pi, pi)^{2V}; the forward kernel is
Euler-Maruyama, x_{k+1} = x_k + g^2 dt score(x_k, t_k) + sqrt(g^2 dt) z with g^2 = -d sigma^2/dt at the midpoint
of the step, the backward kernel is the drift-free Gaussian N(x_k; x_{k+1}, g^2 dt).  The path weight

    log w = log |cell| + sum_k [log b_k(x_k | x_{k+1}) - log f_k(x_{k+1} | x_k)] - S(x_K)

satisfies E[w] = Z exactly: the drift is 2 pi periodic, so the backward law is translation equivariant and no
sum over images is needed.  Optional SMC: intermediate potentials phi_t(x) = beta_eff(t) sum_P cos P + E_theta
(phi_1 = -S up to the learned term, which telescopes), resampling when ESS < threshold, followed by HMC moves
that leave exp(phi_t) invariant.  The returned log weights carry the accumulated normaliser, so
``log_mean_exp(log_w)`` estimates log Z in every case.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.special import ive, logsumexp

from .smc import ess, log_mean_exp, resample_index

TWO_PI = 2.0 * math.pi
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


# ----------------------------------------------------------------------------------------------------------
# lattice
# ----------------------------------------------------------------------------------------------------------

def shift(f: torch.Tensor, mu: int, step: int) -> torch.Tensor:
    """f(n + step e_mu)."""
    return torch.roll(f, -step, dims=-1 if mu == 0 else -2)


def plaquette(x: torch.Tensor) -> torch.Tensor:
    """P(n) = x_0(n) + x_1(n + e_0) - x_0(n + e_1) - x_1(n), shape [B, 1, L, L]."""
    x0, x1 = x[:, :1], x[:, 1:]
    return x0 + shift(x1, 0, 1) - shift(x0, 1, 1) - x1


def curl_t(c: torch.Tensor) -> torch.Tensor:
    """Adjoint of ``plaquette``: the link field sum_P c_P dP/dx, shape [B, 2, L, L]."""
    return torch.cat([c - shift(c, 1, -1), shift(c, 0, -1) - c], dim=1)


def wrap(x: torch.Tensor) -> torch.Tensor:
    """Angles mapped to [-pi, pi)."""
    return torch.remainder(x + math.pi, TWO_PI) - math.pi


def gauge_transform(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """x_mu(n) -> x_mu(n) + alpha(n) - alpha(n + e_mu), alpha of shape [B, 1, L, L]; plaquettes are invariant."""
    return x + torch.cat([alpha - shift(alpha, 0, 1), alpha - shift(alpha, 1, 1)], dim=1)


def topological_charge(x: torch.Tensor) -> torch.Tensor:
    """Q = sum_P wrap(P) / 2 pi, an integer on every configuration."""
    return wrap(plaquette(x.double())).sum(dim=(-3, -2, -1)) / TWO_PI


def observables(x: torch.Tensor) -> dict:
    """Per-configuration <cos P>, Q, Q^2 and the rounded charge."""
    P = plaquette(x.double())
    charge = wrap(P).sum(dim=(-3, -2, -1)) / TWO_PI
    return {"plaq": torch.cos(P).mean(dim=(-3, -2, -1)), "q": charge, "q2": charge ** 2,
            "q_int": torch.round(charge)}


def wilson_loops(x: torch.Tensor, sizes=(1, 2, 3, 4)) -> dict:
    """R x R Wilson loops averaged over the lattice.  By Stokes the loop angle is the sum of the enclosed
    plaquette angles, W_R(n) = cos(sum of P over the R x R box at n)."""
    P = plaquette(x.double())[:, 0]
    out = {}
    for R in sizes:
        box = torch.zeros_like(P)
        for i in range(R):
            for j in range(R):
                box = box + torch.roll(P, shifts=(-i, -j), dims=(-2, -1))
        out[R] = torch.cos(box).mean(dim=(-2, -1))
    return out


class U1:
    """Wilson action of 2d compact U(1) on an L x L torus."""

    def __init__(self, length: int, beta: float):
        self.length, self.beta = length, beta
        self.volume = length * length
        self.log_cell = 2 * self.volume * math.log(TWO_PI)        # log |[-pi, pi)^{2V}|

    def action(self, x: torch.Tensor) -> torch.Tensor:
        """S = -beta sum_P cos P (float64)."""
        return -self.beta * torch.cos(plaquette(x).double()).sum(dim=(-3, -2, -1))

    def force(self, x: torch.Tensor) -> torch.Tensor:
        """grad log pi = curl^T(-beta sin P)."""
        return curl_t(-self.beta * torch.sin(plaquette(x)))


# ----------------------------------------------------------------------------------------------------------
# exact references
# ----------------------------------------------------------------------------------------------------------

def exact_u1(length: int, beta: float, qmax: int | None = None) -> dict:
    """Exact finite-volume values on the L x L torus (V = L^2 plaquettes).

    log Z = 2V log 2pi + log sum_n I_n(beta)^V, <cos P> from (I_{n-1} + I_{n+1}) / 2 I_n, and the charge
    distribution from Z_Q = int dk e^{-2 pi i k Q} f(k)^V with f(k) = int dtheta/2pi e^{beta cos theta + i k theta}
    (theta the wrapped plaquette angle).  chi_top = <Q^2> / V.
    """
    volume = length * length
    if qmax is None:            # 10 sigma_Q + 12 with sigma_Q^2 ~ V / (4 pi^2 beta); the k grid is refined with qmax
        qmax = max(12, int(10 * math.sqrt(volume / (4 * math.pi ** 2 * beta))) + 12)
    n = np.arange(-80, 81)
    with np.errstate(divide="ignore"):
        log_i = np.log(ive(n, beta)) + beta
    terms = volume * log_i
    log_sum = logsumexp(terms)
    weights = np.exp(terms - log_sum)
    ratio = 0.5 * (ive(n - 1, beta) + ive(n + 1, beta)) / np.where(ive(n, beta) > 0, ive(n, beta), 1.0)
    plaq = float((weights * ratio).sum())
    theta = np.linspace(-math.pi, math.pi, 2001)
    k = np.linspace(-12.0, 12.0, 4800 * max(1, -(-qmax // 12)) + 1)
    kernel = np.exp(beta * (np.cos(theta) - 1.0))
    f = np.trapezoid(kernel[None, :] * np.cos(k[:, None] * theta[None, :]), theta, axis=1) / TWO_PI
    fv = np.sign(f) ** volume * np.exp(volume * np.log(np.abs(f) + 1e-300) - volume * np.log(np.abs(f).max()))
    charges = np.arange(-qmax, qmax + 1)
    zq = np.trapezoid(fv[None, :] * np.cos(TWO_PI * k[None, :] * charges[:, None]), k, axis=1)
    pq = np.clip(zq, 0.0, None)
    pq = pq / pq.sum()
    q2 = float((pq * charges ** 2).sum())
    return {"log_z": float(volume * 2 * math.log(TWO_PI) + log_sum), "plaq": plaq, "q2": q2,
            "chi_top": q2 / volume, "p_q": {int(q): float(p) for q, p in zip(charges, pq) if p > 1e-6}}


def exact_wilson(length: int, beta: float, area: int) -> float:
    """Contractible Wilson loop enclosing ``area`` plaquettes on the torus:
    <W_A> = sum_n I_n^{V-A} I_{n+1}^A / sum_n I_n^V."""
    volume = length * length
    n = np.arange(-60, 61)
    log_i = np.log(np.maximum(ive(n, beta), 1e-300))
    log_i1 = np.log(np.maximum(ive(n + 1, beta), 1e-300))
    num = logsumexp((volume - area) * log_i + area * log_i1)
    den = logsumexp(volume * log_i)
    return float(np.exp(num - den))


# ----------------------------------------------------------------------------------------------------------
# HMC on the target (training-buffer move)
# ----------------------------------------------------------------------------------------------------------

class HMC:
    """Plain HMC on the links with unit mass; leaves pi invariant for any step size."""

    def __init__(self, theory: U1, step_size: float = 0.1, leapfrog: int = 10):
        self.theory, self.step_size, self.leapfrog = theory, step_size, leapfrog

    def sweep(self, x: torch.Tensor) -> tuple[torch.Tensor, float]:
        p = torch.randn_like(x)
        h0 = self.theory.action(x) + 0.5 * p.double().pow(2).sum(dim=(-3, -2, -1))
        y, q, eps = x, p, self.step_size
        q = q + 0.5 * eps * self.theory.force(y)
        for k in range(self.leapfrog):
            y = y + eps * q
            if k + 1 < self.leapfrog:
                q = q + eps * self.theory.force(y)
        q = q + 0.5 * eps * self.theory.force(y)
        h1 = self.theory.action(y) + 0.5 * q.double().pow(2).sum(dim=(-3, -2, -1))
        accept = torch.rand_like(h0).log() < (h0 - h1)
        x = torch.where(accept[:, None, None, None], wrap(y), x)
        return x, float(accept.double().mean())


# ----------------------------------------------------------------------------------------------------------
# network
# ----------------------------------------------------------------------------------------------------------

class EnergyPlaqNet(nn.Module):
    """Per-plaquette energy e_theta(P, t, beta) of a circular CNN on the plaquette lattice.

    Inputs (sin P, cos P, sin 2P, cos 2P) are gauge invariant.  Every layer is FiLM-gated by Fourier features
    of t and a code of the coupling, (beta - beta_centre) beta_scale.  The trunk is run on P and on -P and the
    two outputs are averaged, so e is even under charge conjugation and the field c = dE/dP is odd.  The head is
    zero-initialised: the untrained sampler is the Gaussian base.
    """

    def __init__(self, width: int = 64, depth: int = 4, frequencies: int = 8, cond_dim: int = 0):
        super().__init__()
        conv = lambda cin, cout: nn.Conv2d(cin, cout, 3, padding=1, dilation=1, padding_mode="circular")
        self.depth, self.width, self.frequencies, self.cond_dim = depth, width, frequencies, cond_dim
        self.layers = nn.ModuleList([conv(4, width)] + [conv(width, width) for _ in range(depth - 1)])
        self.head = conv(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.film = nn.Sequential(nn.Linear(2 * frequencies + cond_dim, 128), nn.SiLU(),
                                  nn.Linear(128, depth * 2 * width))

    def energy_density(self, P: torch.Tensor, t: torch.Tensor, code=None) -> torch.Tensor:
        """e_theta per plaquette, [B, 1, L, L]; t has one entry or one per sample."""
        batch = P.shape[0]
        k = torch.arange(1, self.frequencies + 1, device=P.device, dtype=P.dtype)
        angle = math.pi * t.reshape(-1, 1).to(P.dtype) * k
        features = [angle.sin(), angle.cos()]
        if self.cond_dim:
            code = torch.as_tensor(code, device=P.device, dtype=P.dtype).reshape(1, -1)
            features.append(code.expand(angle.shape[0], self.cond_dim))
        film = self.film(torch.cat(features, dim=1)).expand(batch, -1)
        film = film.reshape(batch, self.depth, 2, self.width, 1, 1)
        film = torch.cat([film, film])
        s, c = torch.sin(P), torch.cos(P)
        h = torch.cat([torch.cat([s, c, torch.sin(2 * P), torch.cos(2 * P)], dim=1),
                       torch.cat([-s, c, -torch.sin(2 * P), torch.cos(2 * P)], dim=1)])
        for index, layer in enumerate(self.layers):
            h = torch.nn.functional.silu(layer(h) * (1.0 + film[:, index, 0]) + film[:, index, 1])
        out = self.head(h)
        return 0.5 * (out[:batch] + out[batch:])

    def field(self, P: torch.Tensor, t: torch.Tensor, code=None, create_graph: bool = False) -> torch.Tensor:
        """c = dE_theta/dP; ``create_graph=True`` for training (double backpropagation)."""
        with torch.enable_grad():
            Pg = P.detach().requires_grad_(True)
            e = self.energy_density(Pg, t, code)
            (c,) = torch.autograd.grad(e.sum(), Pg, create_graph=create_graph)
        return c


def compile_net(net: EnergyPlaqNet) -> EnergyPlaqNet:
    """Run ``energy_density`` through ``torch.compile`` (sampling only; training needs double backward).
    Results change at the level of float32 rounding; the weights stay exact because they use the values
    actually computed."""
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    net.energy_density = torch.compile(net.energy_density, dynamic=False)
    return net


def beta_code(beta: float, config: dict):
    """Coupling code of the beta-conditioned network (None for a single-beta network)."""
    if len(config["betas"]) <= 1:
        return None
    return [(beta - config["beta_centre"]) * config["beta_scale"]]


def load_pretrained(name: str = "u1_bb_L8", device="cpu", compile: bool = False):
    """Load ``weights/<name>`` (or a directory path) with strict parameter matching.

    Returns ``(net, config)``: the network in eval mode on ``device`` and the training configuration.
    The network is built on the CPU first, as in training, so a seeded run consumes the same random numbers.
    """
    path = Path(name) if Path(name).is_dir() else WEIGHTS / name
    config = json.loads((path / "result.json").read_text())["config"]
    net = EnergyPlaqNet(config["width"], config["depth"], cond_dim=int(len(config["betas"]) > 1)).to(device)
    net.load_state_dict(torch.load(path / "net.pt", map_location=device), strict=True)
    net.eval()
    return (compile_net(net) if compile else net), config


# ----------------------------------------------------------------------------------------------------------
# sampler
# ----------------------------------------------------------------------------------------------------------

class Sampler(nn.Module):
    """ASTRA sampler for one coupling.

    sigma_max, rho      noise schedule sigma(t) = sigma_max (1 - t)^rho
    code                coupling code passed to the network
    state64             keep links and time grid in float64 along the path (long paths); the network runs in float32
    resample_scheme     "systematic" or "multinomial" SMC resampling
    rejuv_sweeps, rejuv_leapfrog, rejuv_step
                        HMC moves on exp(phi_t) after each resampling; the step is rejuv_step / sqrt(max(beta_eff, 1))
    micro               evaluate drift, potential and potential gradient on slices of this many particles
                        (same numbers, less memory)
    """

    def __init__(self, theory: U1, net: EnergyPlaqNet, *, sigma_max: float = 2.0, rho: float = 1.0, code=None,
                 state64: bool = False, resample_scheme: str = "systematic", rejuv_sweeps: int = 0,
                 rejuv_leapfrog: int = 10, rejuv_step: float = 0.3, micro: int | None = None):
        super().__init__()
        self.theory, self.net, self.code = theory, net, code
        self.sigma_max, self.rho = sigma_max, rho
        self.state64, self.resample_scheme = state64, resample_scheme
        self.rejuv_sweeps, self.rejuv_leapfrog, self.rejuv_step = rejuv_sweeps, rejuv_leapfrog, rejuv_step
        self.micro = micro
        self.stats = {}

    # schedule -------------------------------------------------------------------------------------------
    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma_max * (1.0 - t).clamp(min=0.0) ** self.rho

    def g2(self, t: float) -> float:
        """g^2(t) = -d sigma^2 / dt."""
        return 2.0 * self.rho * self.sigma_max ** 2 * max(1.0 - t, 0.0) ** (2 * self.rho - 1)

    def beta_eff(self, t: float) -> float:
        """beta / (1 + 4 beta sigma(t)^2), sigma evaluated in float32."""
        sigma2 = float(self.sigma(torch.tensor(t))) ** 2
        return self.theory.beta / (1.0 + 4.0 * self.theory.beta * sigma2)

    def time_grid(self, steps: int, device, dtype) -> torch.Tensor:
        t = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float64)
        t[0], t[-1] = 0.0, 1.0
        return t.to(dtype)

    # drift and potential ----------------------------------------------------------------------------------
    def _score(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        P = plaquette(x)
        sigma2 = self.sigma(t).reshape(-1, 1, 1, 1) ** 2
        beta = self.theory.beta
        base = -beta * torch.sin(P) / (1.0 + 4.0 * beta * sigma2)
        t = t.expand(x.shape[0])
        train_graph = self.net.training and torch.is_grad_enabled()
        return curl_t(base + self.net.field(P, t, self.code, create_graph=train_graph))

    def score(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Drift curl^T(-beta_eff sin P + dE_theta/dP); t has one entry or one per sample."""
        if not self.micro or (t.numel() == 1 and x.shape[0] <= self.micro):
            return self._score(x, t)
        if t.numel() > 1:
            return torch.cat([self._score(xs, ts) for xs, ts in zip(x.split(self.micro), t.split(self.micro))])
        return torch.cat([self._score(xs, t) for xs in x.split(self.micro)])

    def _smc_potential(self, x: torch.Tensor, t: float) -> torch.Tensor:
        beta = self.theory.beta
        sigma2 = float(self.sigma(torch.tensor(t))) ** 2
        P = plaquette(x.double())
        tt = torch.full((x.shape[0],), t, device=x.device)
        learned = self.net.energy_density(P.float(), tt, self.code).double().sum(dim=(-3, -2, -1))
        return beta / (1.0 + 4.0 * beta * sigma2) * torch.cos(P).sum(dim=(-3, -2, -1)) + learned

    def smc_potential(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """phi_t(x) = beta_eff(t) sum_P cos P + E_theta(P, t) in float64; phi_1 = -S + E_theta(., 1)."""
        if not self.micro or x.shape[0] <= self.micro:
            return self._smc_potential(x, t)
        return torch.cat([self._smc_potential(xs, t) for xs in x.split(self.micro)])

    def _potential_grad(self, y: torch.Tensor, t: float) -> torch.Tensor:
        parts = []
        for ys in (y.split(self.micro) if self.micro else (y,)):
            with torch.enable_grad():
                ys = ys.detach().requires_grad_(True)
                (g,) = torch.autograd.grad(self._smc_potential(ys, t).sum(), ys)
            parts.append(g)
        return torch.cat(parts) if self.micro else parts[0]

    def potential_hmc(self, x: torch.Tensor, t: float) -> tuple[torch.Tensor, list]:
        """``rejuv_sweeps`` HMC sweeps (float64) leaving exp(phi_t) invariant; returns links and acceptances."""
        step = self.rejuv_step / math.sqrt(max(self.beta_eff(t), 1.0))
        dims = tuple(range(1, x.dim()))
        y0 = x.double()
        accs = []
        for _ in range(self.rejuv_sweeps):
            p = torch.randn_like(y0)
            h0 = -self.smc_potential(y0, t) + 0.5 * p.pow(2).sum(dims)
            y, q = y0, p + 0.5 * step * self._potential_grad(y0, t)
            for k in range(self.rejuv_leapfrog):
                y = y + step * q
                if k + 1 < self.rejuv_leapfrog:
                    q = q + step * self._potential_grad(y, t)
            q = q + 0.5 * step * self._potential_grad(y, t)
            h1 = -self.smc_potential(y, t) + 0.5 * q.pow(2).sum(dims)
            accept = torch.rand_like(h0).log() < (h0 - h1)
            y0 = torch.where(accept.reshape(-1, *([1] * (x.dim() - 1))), y, y0)
            accs.append(float(accept.double().mean()))
        return y0.to(x.dtype), accs

    # training loss ----------------------------------------------------------------------------------------
    def loss(self, x1: torch.Tensor) -> torch.Tensor:
        """Target score matching: |score(x_t, t) - force(x_1)|^2 / V with t ~ U(0, 1), x_t = x_1 + sigma(t) z."""
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = x1 + self.sigma(t).reshape(-1, 1, 1, 1) * torch.randn_like(x1)
        label = self.theory.force(x1)
        return (self.score(xt, t) - label).pow(2).sum(dim=(-3, -2, -1)).mean() / self.theory.volume

    # paths ------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def rollout(self, n: int, steps: int, device, smc_threshold: float = 0.0):
        """``n`` forward paths of ``steps`` steps; returns endpoints (unwrapped) and log w with E[w] = Z.

        With ``smc_threshold > 0`` particles are resampled when ESS < smc_threshold (fraction of n), followed by
        ``rejuv_sweeps`` HMC sweeps on exp(phi_t).  Diagnostics go to ``self.stats``.
        """
        L = self.theory.length
        dtype = torch.float64 if self.state64 else torch.float32
        grid = self.time_grid(steps, device, dtype)
        x = (torch.rand(n, 2, L, L, device=device, dtype=dtype) * 2.0 - 1.0) * math.pi
        log_w = torch.full((n,), self.theory.log_cell, dtype=torch.float64, device=device)
        offset, resamples, accs = 0.0, 0, []
        ancestor = torch.arange(n, device=device)
        smc = smc_threshold > 0
        if smc:
            phi = self.smc_potential(x, float(grid[0]))
            log_w = log_w + phi                                   # gamma_0 / p_0
        score = lambda y, t: self.score(y.float(), t.float()).to(dtype)
        s = score(x, grid[0:1])
        for j in range(steps):
            t0, t1 = float(grid[j]), float(grid[j + 1])
            dt = t1 - t0
            g2 = self.g2(0.5 * (t0 + t1))
            var = g2 * dt
            noise = math.sqrt(var) * torch.randn_like(x)
            x_next = x + dt * g2 * s + noise                      # Euler-Maruyama forward kernel
            s_next = score(x_next, grid[j + 1:j + 2])
            residual = x - x_next                                 # drift-free backward kernel
            log_w += (noise.double().pow(2) - residual.double().pow(2)).sum(dim=(-3, -2, -1)) / (2.0 * var)
            x, s = x_next, s_next
            if smc and j + 1 < steps:
                t_next = float(grid[j + 1])
                phi_next = self.smc_potential(x, t_next)
                log_w += phi_next - phi                           # telescoping potentials
                phi = phi_next
                lw = torch.nan_to_num(log_w, nan=-math.inf)
                if float(ess(lw)) < smc_threshold:
                    offset += float(log_mean_exp(lw))
                    index = resample_index(lw, n, self.resample_scheme)
                    x, s, phi = x[index], s[index], phi[index]
                    ancestor = ancestor[index]
                    log_w = torch.zeros_like(log_w)
                    resamples += 1
                    if self.rejuv_sweeps > 0:
                        x, a = self.potential_hmc(x, t_next)
                        accs += a
                        s = score(x, grid[j + 1:j + 2])
                        phi = self.smc_potential(x, t_next)
        if smc:
            log_w -= phi
        log_w -= self.theory.action(x)
        self.stats = {"resamples": resamples, "ancestors": int(ancestor.unique().numel()), "rejuv_acc": accs}
        return x, torch.nan_to_num(log_w, nan=-math.inf) + offset

    def chunked_rollout(self, n: int, steps: int, device, chunk: int = 2048, smc_threshold: float = 0.0):
        """Independent rollouts of at most ``chunk`` particles, concatenated."""
        xs, ws = [], []
        for start in range(0, n, chunk):
            x, w = self.rollout(min(chunk, n - start), steps, device, smc_threshold)
            xs.append(x)
            ws.append(w)
        return torch.cat(xs), torch.cat(ws)


def make_sampler(net: EnergyPlaqNet, config: dict, length: int, beta: float, **options) -> "Sampler":
    """Sampler at (length, beta) with the noise schedule and coupling code of a trained network's config."""
    return Sampler(U1(length, beta), net, sigma_max=config["sigma_max"], rho=config["rho"],
                   code=beta_code(beta, config), **options)


# ----------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------

def train(samplers: dict, *, rounds: int, gen_batch: int = 1024, gen_steps: int = 512, train_steps: int = 200,
          batch: int = 256, buffer: int = 32768, move_sweeps: int = 8, hmc_step: float = 0.1,
          hmc_leapfrog: int = 10, hmc_beta_ref: float | None = 10.0, lr: float = 1e-3, chunk: int = 2048,
          device="cpu", log=print) -> list[dict]:
    """Bootstrapped target score matching over the couplings in ``samplers`` (all sharing one network).

    Each round, for every beta: generate ``gen_batch`` paths, resample the endpoints by their path weights,
    apply a random charge conjugation, run ``move_sweeps`` HMC sweeps at the target coupling (step
    hmc_step sqrt(hmc_beta_ref / beta)), and append to a replay buffer of size ``buffer``.  Then
    ``train_steps`` Adam steps (cosine learning rate, gradient clipping at 1) on minibatches from the buffer of
    a randomly chosen beta.
    """
    betas = list(samplers)
    net = samplers[betas[0]].net
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max(rounds * train_steps, 1), lr * 0.05)
    moves = {b: HMC(samplers[b].theory,
                    hmc_step * math.sqrt(hmc_beta_ref / b) if hmc_beta_ref else hmc_step, hmc_leapfrog)
             for b in betas}
    buffers = {b: None for b in betas}
    history = []
    for round_index in range(rounds):
        started = time.time()
        rows = {}
        for beta in betas:
            sampler = samplers[beta]
            net.eval()
            x, log_w = sampler.chunked_rollout(gen_batch, gen_steps, device, chunk=chunk)
            probs = torch.softmax(log_w, 0)
            index = torch.multinomial(probs, gen_batch, replacement=True)
            fresh = wrap(x[index]).float()
            conj = torch.rand(fresh.shape[0], 1, 1, 1, device=device) < 0.5
            fresh = torch.where(conj, -fresh, fresh)              # charge conjugation
            acc = []
            for _ in range(move_sweeps):
                fresh, a = moves[beta].sweep(fresh)
                acc.append(a)
            old = buffers[beta]
            buffers[beta] = fresh if old is None else torch.cat([old, fresh])[-buffer:]
            values = observables(x)
            rows[beta] = {"ess": float(ess(log_w)), "log_z": float(log_mean_exp(log_w)),
                          "distinct": int(index.unique().numel()),
                          "plaq": float((probs * values["plaq"]).sum()), "q2": float((probs * values["q2"]).sum()),
                          "hmc_acc": float(np.mean(acc)) if acc else None}
        net.train()
        losses = []
        for _ in range(train_steps):
            beta = betas[int(torch.randint(0, len(betas), ()))]
            data = buffers[beta]
            minibatch = data[torch.randint(0, data.shape[0], (batch,), device=device)]
            loss = samplers[beta].loss(minibatch)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
        seconds = time.time() - started
        for beta, row in rows.items():
            row.update(round=round_index, beta=beta, loss=float(np.mean(losses)) if losses else None,
                       seconds=seconds)
            history.append(row)
            log(f"round {round_index:3d} beta={beta} ess={row['ess']:.4f} logZ={row['log_z']:.3f} "
                f"distinct={row['distinct']} plaq={row['plaq']:.4f} Q2={row['q2']:.3f} "
                f"hmc_acc={row['hmc_acc']} loss={row['loss']} ({seconds:.1f}s)")
    net.eval()
    return history


# ----------------------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------------------

def estimates(x: torch.Tensor, log_w: torch.Tensor, sizes) -> dict:
    """Self-normalised estimates from one set of weighted configurations."""
    probs = torch.softmax(log_w, 0)
    values = observables(x)
    loops = wilson_loops(wrap(x), sizes)
    out = {"log_z": float(log_mean_exp(log_w)), "ess": float(ess(log_w)),
           "plaq": float((probs * values["plaq"]).sum()), "q2": float((probs * values["q2"]).sum()),
           "p_q": {q: float((probs * (values["q_int"] == q)).sum()) for q in range(-4, 5)}}
    out["chi_top"] = out["q2"] / (x.shape[-1] * x.shape[-2])
    out.update({f"W{R}": float((probs * w).sum()) for R, w in loops.items()})
    return out


def evaluate(sampler: Sampler, n: int, steps: int, device, chunk: int = 1024, smc_threshold: float = 0.0,
             log=print) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Sampling run of ``n`` particles in independent chunks; estimates pooled and per chunk, against exact.

    Returns ``(row, x, log_w)``; ``row["runs"]`` holds the per-chunk estimates (each chunk is self-normalised
    separately) and their mean, standard error and pull against the exact value.
    """
    L, beta = sampler.theory.length, sampler.theory.beta
    sizes = [R for R in (1, 2, 3, 4) if R < L]
    exact = exact_u1(L, beta)
    exact.update({f"W{R}": exact_wilson(L, beta, R * R) for R in sizes})
    xs, ws, runs, resamples, ancestors, accs = [], [], [], 0, [], []
    for start in range(0, n, chunk):
        x, w = sampler.rollout(min(chunk, n - start), steps, device, smc_threshold)
        xs.append(x)
        ws.append(w)
        runs.append(estimates(x, w, sizes))
        resamples += sampler.stats["resamples"]
        ancestors.append(sampler.stats["ancestors"])
        accs += sampler.stats["rejuv_acc"]
    x, log_w = torch.cat(xs), torch.cat(ws)
    pooled = estimates(x, log_w, sizes)
    row = {"length": L, "beta": beta, "steps": steps, "samples": n, "chunk": chunk, "smc_threshold": smc_threshold,
           "estimate": pooled, "exact": exact, "resamples": resamples, "ancestors": ancestors,
           "rejuv_acc": float(np.mean(accs)) if accs else None, "runs": runs}
    keys = ["log_z", "plaq", "q2", "chi_top"] + [f"W{R}" for R in sizes]
    if len(runs) > 1:
        summary = {}
        for key in keys:
            a = np.array([r[key] for r in runs])
            mean, se = float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a)))
            summary[key] = {"mean": mean, "se": se, "pull": (mean - exact[key]) / max(se, 1e-300)}
        row["runs_summary"] = summary
    log(f"L={L} beta={beta} T={steps} N={n} ess={pooled['ess']:.4f} resamples={resamples} "
        f"ancestors={ancestors} " + " ".join(f"{k}={pooled[k]:.5g} (exact {exact[k]:.5g})" for k in keys)
        + f" P(Q=0)={pooled['p_q'][0]:.4f} (exact {exact['p_q'].get(0, 0.0):.4f})")
    return row, x, log_w
