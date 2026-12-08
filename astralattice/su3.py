"""ASTRA for SU(3) Wilson gauge theory in two dimensions.

Conventions
-----------
Links ``U`` have shape ``[B, d, L, L, 3, 3]`` (complex64 while sampling; observables and the final target term in
complex128).  The target is ``pi(U) ~ exp(-S(U))`` with ``S = -(beta/3) sum_P Re tr U_P`` on normalised Haar measure.

Tangent coordinates ``eta in R^8`` act by left multiplication, ``U -> exp(X(eta)) U`` with ``X = sum_a eta_a T_a``,
``T_a = i lambda_a / 2`` (Gell-Mann), ``|eta|^2 = -2 tr X^2``.  Forces, drifts and scores are left derivatives
``D_a f(U) = d/ds f(exp(s T_a) U)|_0``.

Sampler
-------
Variance-exploding noise ``tau(t) = sigma_max^2 (1 - t)^(2 rho)``, ``g^2(t) = -d tau / dt``.  The drift is the left
derivative of the intermediate log density (potential)

    phi_t(U) = c(t) sum_P Re tr U_P + E_theta(U, t),   c(t) = beta/3 exp(-8 tau/3) / (1 + 2 beta tau / 3),

where ``c(t)`` is the heat-kernel / Gaussian smoothing of the Wilson coupling (``beta_eff = 3 c(t)``) and
``E_theta`` a gauge-invariant energy network (zero-initialised: an untrained network gives the analytic drift).
At ``t = 1`` the Wilson part equals ``-S``.  One step ``t0 -> t1`` draws ``eta ~ N(m_f, v)`` with
``v = eps g^2 dt``, ``m_f = dt (1 + eps)/2 g^2 s_t0(U)``, sets ``U' = exp(X(eta)) U`` and adds the log ratio of the
backward kernel (``-eta ~ N(m_b, v)``, ``m_b = -dt (1 - eps)/2 g^2 s_t1(U')``) to the forward kernel.  The kernel
densities with respect to Haar measure sum over all preimages of ``exp(X(eta))`` (``log_kernel``).  The path weight

    log w = log pi~(U_K) + sum_k [log b_k - log f_k]        (Haar start)

has ``E[w] = Z`` for any network.  With adaptive SMC the weights carry ``phi_t1 - phi_t0`` (telescoping), particles
are resampled when the ESS fraction drops below a threshold, and HMC moves that leave ``exp(phi_t)`` invariant
(rejuvenation) follow every resampling.
"""

from __future__ import annotations

import itertools
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .smc import ess, log_mean_exp, resample_index

BETA_CENTRE, BETA_SCALE = 11.0, 0.2          # beta conditioning code of the released network
WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "su3_2d_L8", "net.pt")

# ----------------------------------------------------------------------------
# su(3) algebra and SU(3) group
# ----------------------------------------------------------------------------


def gell_mann(dtype=torch.complex128) -> torch.Tensor:
    """The eight Gell-Mann matrices ``lambda_a``, [8, 3, 3]."""
    lam = torch.zeros(8, 3, 3, dtype=dtype)
    lam[0, 0, 1] = lam[0, 1, 0] = 1
    lam[1, 0, 1], lam[1, 1, 0] = -1j, 1j
    lam[2, 0, 0], lam[2, 1, 1] = 1, -1
    lam[3, 0, 2] = lam[3, 2, 0] = 1
    lam[4, 0, 2], lam[4, 2, 0] = -1j, 1j
    lam[5, 1, 2] = lam[5, 2, 1] = 1
    lam[6, 1, 2], lam[6, 2, 1] = -1j, 1j
    lam[7, 0, 0] = lam[7, 1, 1] = 1 / math.sqrt(3)
    lam[7, 2, 2] = -2 / math.sqrt(3)
    return lam


T_GEN = 0.5j * gell_mann()                                              # anti-Hermitian generators T_a
PREIMAGE_SHIFTS = torch.tensor(list(itertools.product((-1, 0, 1), repeat=3)), dtype=torch.float64)


def to_matrix(eta: torch.Tensor, dtype) -> torch.Tensor:
    """``X = sum_a eta_a T_a``, [..., 3, 3]."""
    return torch.einsum("...a,aij->...ij", eta.to(dtype), T_GEN.to(eta.device, dtype))


def re_tr_t(M: torch.Tensor) -> torch.Tensor:
    """``Re tr(T_a M)`` for all ``a``, [..., 8]."""
    return torch.einsum("aij,...ji->...a", T_GEN.to(M.device, M.dtype), M).real


def dagger(M: torch.Tensor) -> torch.Tensor:
    return M.conj().transpose(-1, -2)


def reunitarise(U: torch.Tensor) -> torch.Tensor:
    """One Newton step ``U (3 - U^dag U) / 2`` towards the unitary polar factor (removes rounding drift)."""
    eye = torch.eye(3, dtype=U.dtype, device=U.device)
    return U @ (1.5 * eye - 0.5 * dagger(U) @ U)


def project64(U: torch.Tensor) -> torch.Tensor:
    """Double-precision re-projection; the float32 deficit ``tr U^dag U / 3 - 1 ~ -3e-8`` would otherwise bias S."""
    return reunitarise(U.to(torch.complex128))


def haar_su3(shape, device="cpu", dtype=torch.complex64) -> torch.Tensor:
    """Haar-random SU(3) matrices [*shape, 3, 3] (QR of a complex Gaussian with phase fix, det fixed to 1).

    Always drawn with the CPU generator and then moved to ``device``."""
    z = torch.randn(*shape, 3, 3, dtype=torch.complex128, device="cpu")
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * (d / d.abs()).unsqueeze(-2)
    det = torch.linalg.det(q)
    q = q / det[..., None, None] ** (1.0 / 3.0)
    return q.to(dtype).to(device)


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Bilinear cross product (no conjugation)."""
    return torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], dim=-1)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.abs().pow(2).sum(-1, keepdim=True).sqrt().clamp(min=1e-300)


def _form(H: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x^dag H y``."""
    return (x.conj() * (H @ y[..., None])[..., 0]).sum(-1)


def eigh3(H: torch.Tensor):
    """Closed-form eigen-decomposition of a traceless Hermitian 3x3 matrix (complex128, elementwise).

    The isolated eigenvalue comes from the trigonometric cubic, its eigenvector from a cross product of two rows of
    ``H - lambda``; the complement is diagonalised as a 2x2 Hermitian block and all eigenvalues are re-read as
    Rayleigh quotients.  Returns eigenvalues [..., 3] (unsorted) and unitary eigenvector columns [..., 3, 3]."""
    p = 0.5 * (H @ H).diagonal(dim1=-2, dim2=-1).sum(-1).real
    q = (H[..., 0, 0] * (H[..., 1, 1] * H[..., 2, 2] - H[..., 1, 2] * H[..., 2, 1])
         - H[..., 0, 1] * (H[..., 1, 0] * H[..., 2, 2] - H[..., 1, 2] * H[..., 2, 0])
         + H[..., 0, 2] * (H[..., 1, 0] * H[..., 2, 1] - H[..., 1, 1] * H[..., 2, 0])).real
    r = torch.sqrt((p / 3.0).clamp(min=0.0))
    c = (0.5 * q / (r ** 3).clamp(min=1e-300)).clamp(-1.0, 1.0)
    ang = torch.acos(c) / 3.0
    lam_max = 2 * r * torch.cos(ang)
    lam_min = 2 * r * torch.cos(ang + 2 * math.pi / 3)
    lam_mid = -lam_max - lam_min
    top = (lam_max - lam_mid) >= (lam_mid - lam_min)                   # the isolated eigenvalue
    lam1 = torch.where(top, lam_max, lam_min)
    eye = torch.eye(3, dtype=H.dtype, device=H.device)
    A = H - lam1[..., None, None] * eye
    cands = torch.stack([_cross(A[..., 0, :], A[..., 1, :]),
                         _cross(A[..., 0, :], A[..., 2, :]),
                         _cross(A[..., 1, :], A[..., 2, :])], dim=-2)
    norms = cands.abs().pow(2).sum(-1)
    best = norms.argmax(-1)
    v1 = torch.gather(cands, -2, best[..., None, None].expand(*best.shape, 1, 3))[..., 0, :]
    zero = norms.amax(-1) < 1e-250                                      # H ~ 0: any basis
    v1 = torch.where(zero[..., None], eye[0].expand_as(v1), v1)
    v1 = _unit(v1)
    k = v1.abs().argmin(-1)
    e = torch.nn.functional.one_hot(k, 3).to(H.dtype)
    u = _unit(_cross(v1.conj(), e))
    w = _unit(_cross(v1.conj(), u.conj()))
    a = _form(H, u, u).real
    d = _form(H, w, w).real
    b = _form(H, u, w)
    theta = 0.5 * torch.atan2(2 * b.abs(), a - d)
    phase = torch.where(b.abs() > 0, b / b.abs().clamp(min=1e-300), torch.ones_like(b))
    cs, sn = torch.cos(theta).to(H.dtype), torch.sin(theta).to(H.dtype)
    v2 = cs[..., None] * u + (sn * phase.conj())[..., None] * w
    v3 = -sn[..., None] * u + (cs * phase.conj())[..., None] * w
    V = torch.stack([v1, v2, v3], dim=-1)
    lam = torch.stack([_form(H, v1, v1).real, _form(H, v2, v2).real, _form(H, v3, v3).real], -1)
    return lam, V


def eig_eta(eta: torch.Tensor):
    """Eigenphases ``phi`` and eigenvectors ``V`` of ``H = -i X(eta)`` (float64), so ``exp(X) = V e^{i phi} V^dag``."""
    return eigh3(-1j * to_matrix(eta.double(), torch.complex128))


def exp_eig(phi: torch.Tensor, V: torch.Tensor, dtype) -> torch.Tensor:
    return ((V * torch.exp(1j * phi)[..., None, :]) @ dagger(V)).to(dtype)


def expm(eta: torch.Tensor, dtype=torch.complex64) -> torch.Tensor:
    """``exp(X(eta))`` via the closed-form eigen-decomposition."""
    phi, V = eig_eta(eta)
    return exp_eig(phi, V, dtype)


# ----------------------------------------------------------------------------
# kernel densities with respect to Haar measure
# ----------------------------------------------------------------------------


def _log_sinc2(phis: torch.Tensor) -> torch.Tensor:
    """``log J = sum_{j<k} 2 log(sin h / h)``, ``h = |phi_j - phi_k| / 2`` (Haar Jacobian of exp, up to a constant)."""
    out = 0.0
    for j, k in ((0, 1), (0, 2), (1, 2)):
        half = 0.5 * (phis[..., j] - phis[..., k]).abs()
        out = out + 2 * torch.where(half > 1e-6,
                                    torch.log(torch.sin(half).abs().clamp(min=1e-300))
                                    - torch.log(half.clamp(min=1e-300)),
                                    -half ** 2 / 6)
    return out


def log_kernel_exact(phi: torch.Tensor, V: torch.Tensor, mean: torch.Tensor, var: float) -> torch.Tensor:
    """Log density (w.r.t. Haar, up to a constant that cancels in b/f) of ``exp(X(eta))``, ``eta ~ N(mean, var)``.

    Sums ``N(eta_n; mean, var) / J(eta_n)`` over the preimages ``eta_n``: eigenphases ``theta + 2 pi n`` with the
    canonical ``theta in (-pi, pi]`` and integer shifts ``n in {-1, 0, 1}^3`` with ``sum(theta + 2 pi n) = 0``.
    ``phi, V`` is the decomposition of ``-i X(eta)``; summed over all but the batch dimension, [B]."""
    mean = mean.double()
    theta = torch.remainder(phi + math.pi, 2 * math.pi) - math.pi
    excess = torch.round(theta.sum(-1, keepdim=True) / (2 * math.pi))
    Mm = to_matrix(mean, torch.complex128)
    diag = torch.diagonal(dagger(V) @ Mm @ V, dim1=-2, dim2=-1)
    shifts = PREIMAGE_SHIFTS.to(phi.device)
    valid = shifts.sum(-1) == -excess
    phis = theta[..., None, :] + 2 * math.pi * shifts
    norm2 = 2 * phis.pow(2).sum(-1)                                    # |eta_n|^2
    dot = (-2j * (phis * diag[..., None, :]).sum(-1)).real               # eta_n . mean
    dist2 = norm2 - 2 * dot + mean.pow(2).sum(-1, keepdim=True)
    log_n = -dist2 / (2 * var) - 4 * math.log(2 * math.pi * var)
    log_j = _log_sinc2(phis)
    out = torch.logsumexp(torch.where(valid, log_n - log_j, -math.inf), dim=-1)
    return out.reshape(out.shape[0], -1).sum(-1)


def log_kernel(phi: torch.Tensor, V: torch.Tensor, mean: torch.Tensor, var: float) -> torch.Tensor:
    """Same value as ``log_kernel_exact`` (to < 1e-17 relative), keeping only the principal preimage where safe.

    For canonical phases ``|theta_k| <= pi/2`` every other preimage has ``|eta_n| >= 3 pi``; its term relative to
    the principal one is bounded by ``exp(-[(3 pi - |m|)^2 - d0^2] / (2 var)) J_0 / J_n`` with
    ``J_0 / J_n <= prod (2.5 pi / h0)^2``.  Where 26 times this bound is below ``e^-40`` only ``n = 0`` is kept;
    all other links use the full preimage sum."""
    mean = mean.double()
    theta = torch.remainder(phi + math.pi, 2 * math.pi) - math.pi
    Mm = to_matrix(mean, torch.complex128)
    diag = torch.diagonal(dagger(V) @ Mm @ V, dim1=-2, dim2=-1)
    m2 = mean.pow(2).sum(-1)
    d0 = 2 * theta.pow(2).sum(-1) - 2 * (-2j * (theta * diag).sum(-1)).real + m2
    log0 = -d0 / (2 * var) - 4 * math.log(2 * math.pi * var) - _log_sinc2(theta)
    gap = (3 * math.pi - m2.sqrt()).clamp(min=0.0).pow(2) - d0
    bound_j = 0.0
    for j, k in ((0, 1), (0, 2), (1, 2)):
        h0 = (0.5 * (theta[..., j] - theta[..., k]).abs()).clamp(min=1e-300)
        bound_j = bound_j + 2 * torch.log((2.5 * math.pi / h0).clamp(min=1.0))
    safe = ((theta.abs().amax(-1) <= 0.5 * math.pi) & (3 * math.pi > m2.sqrt())
            & (gap / (2 * var) - bound_j - math.log(26.0) > 40.0))
    out = log0
    if not bool(safe.all()):
        idx = (~safe).nonzero(as_tuple=True)
        out = out.index_put(idx, log_kernel_exact(phi[idx], V[idx], mean[idx], var))
    return out.reshape(out.shape[0], -1).sum(-1)


# ----------------------------------------------------------------------------
# lattice: Wilson action, force, loops
# ----------------------------------------------------------------------------


def shift(f: torch.Tensor, mu: int, step: int) -> torch.Tensor:
    """``f(n + step e_mu)`` for ``f`` [B, L.., ...] (lattice axes 1..d)."""
    return torch.roll(f, -step, dims=1 + mu)


def plaquette(U: torch.Tensor, mu: int, nu: int) -> torch.Tensor:
    Umu, Unu = U[:, mu], U[:, nu]
    return Umu @ shift(Unu, mu, 1) @ dagger(shift(Umu, nu, 1)) @ dagger(Unu)


def staples(U: torch.Tensor, mu: int) -> list:
    """All ``W`` such that ``U_mu(n) W`` is a closed plaquette based at ``n`` (forward and backward per plane)."""
    out = []
    Umu = U[:, mu]
    for nu in range(U.shape[1]):
        if nu == mu:
            continue
        Unu = U[:, nu]
        out.append(shift(Unu, mu, 1) @ dagger(shift(Umu, nu, 1)) @ dagger(Unu))
        Unu_m = shift(Unu, nu, -1)
        out.append(dagger(shift(Unu_m, mu, 1)) @ dagger(shift(Umu, nu, -1)) @ Unu_m)
    return out


def rectangle(U: torch.Tensor, mu: int, nu: int) -> torch.Tensor:
    """2x1 loop (long side along ``mu``) based at ``n``."""
    Umu, Unu = U[:, mu], U[:, nu]
    return (Umu @ shift(Umu, mu, 1) @ shift(Unu, mu, 2)
            @ dagger(shift(Umu, nu, 1) @ shift(shift(Umu, mu, 1), nu, 1)) @ dagger(Unu))


def wilson_sum(U: torch.Tensor) -> torch.Tensor:
    """``sum_P Re tr U_P`` in float64, [B]."""
    Uc = U.to(torch.complex128)
    total = 0.0
    for mu in range(U.shape[1]):
        for nu in range(mu + 1, U.shape[1]):
            tr = torch.diagonal(plaquette(Uc, mu, nu), dim1=-2, dim2=-1).sum(-1).real
            total = total + tr.reshape(tr.shape[0], -1).sum(-1)
    return total


class WilsonSU3:
    """SU(3) Wilson gauge action ``S = -(beta/3) sum_P Re tr U_P`` on a periodic ``L^d`` lattice."""

    def __init__(self, dims: int, length: int, beta: float):
        self.dims, self.length, self.beta = dims, length, beta
        self.sites = length ** dims
        self.planes = dims * (dims - 1) // 2
        self.volume = self.sites * self.planes                          # number of plaquettes

    def action(self, U: torch.Tensor) -> torch.Tensor:
        """``S(U)`` in float64, [B]."""
        total = 0.0
        for mu in range(U.shape[1]):
            for nu in range(mu + 1, U.shape[1]):
                tr = torch.diagonal(plaquette(U.to(torch.complex128), mu, nu), dim1=-2, dim2=-1).sum(-1).real
                total = total + tr.reshape(tr.shape[0], -1).sum(-1)
        return -self.beta / 3.0 * total

    def force(self, U: torch.Tensor) -> torch.Tensor:
        """``D_a log pi = (beta/3) Re tr(T_a U_mu sum W)``, [B, d, L.., 8] in the real dtype of ``U``."""
        out = []
        for mu in range(U.shape[1]):
            M = U[:, mu] @ sum(staples(U, mu))
            out.append(re_tr_t(M))
        return self.beta / 3.0 * torch.stack(out, dim=1)


def gauge_transform(U: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """``U_mu(n) -> Omega(n) U_mu(n) Omega(n + mu)^dag`` with ``omega`` [B, L.., 3, 3]."""
    return torch.stack([omega @ U[:, mu] @ dagger(shift(omega, mu, 1)) for mu in range(U.shape[1])], 1)


# ----------------------------------------------------------------------------
# observables
# ----------------------------------------------------------------------------


def _loop(U: torch.Tensor, a: int, b: int, da: int, db: int) -> torch.Tensor:
    """Lattice mean of ``Re tr W / N`` for the ``a x b`` rectangle (``a`` links along ``da``, ``b`` along ``db``)."""
    N = U.shape[-1]
    Ua, Ub = U[:, da], U[:, db]
    roll = lambda x, d, s: torch.roll(x, shifts=-s, dims=1 + d)
    I = torch.eye(N, dtype=U.dtype, device=U.device).expand(Ua.shape)
    X, Y, Xt, Yl = I, I, I, I
    for i in range(a):
        X = X @ roll(Ua, da, i)
        Xt = Xt @ roll(roll(Ua, da, i), db, b)
    for j in range(b):
        Y = Y @ roll(roll(Ub, da, a), db, j)
        Yl = Yl @ roll(Ub, db, j)
    W = X @ Y @ Xt.conj().transpose(-1, -2) @ Yl.conj().transpose(-1, -2)
    tr = torch.diagonal(W, dim1=-2, dim2=-1).sum(-1).real / N
    return tr.reshape(tr.shape[0], -1).mean(-1)


def _polyakov(U: torch.Tensor, d: int):
    """``<|l|^2>`` and ``<Re l(x) l(x+1)^*>`` of the unnormalised Polyakov line ``l = tr prod_t U_d`` along ``d``."""
    N = U.shape[-1]
    Ud = U[:, d]
    P = torch.eye(N, dtype=U.dtype, device=U.device).expand(Ud.select(1 + d, 0).shape)
    for t in range(U.shape[2 + d]):
        P = P @ Ud.select(1 + d, t)
    l = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)
    return (l.abs() ** 2).mean(-1), (l * torch.roll(l, -1, 1).conj()).real.mean(-1)


LOOPS_2D = ((1, 3), (2, 2), (1, 4), (2, 3), (3, 3), (2, 4), (3, 4), (4, 4))


def observables(U: torch.Tensor) -> dict:
    """Per-configuration observables (complex128), each [B].

    ``plaq`` = <Re tr P / 3>; ``w12`` = 2x1 loop with the long side along the first direction of each plane
    (mu < nu); in 2d also ``w{a}{b}`` for the loops in ``LOOPS_2D`` (both orientations averaged), ``abs_l2`` =
    <|l|^2> and ``poly1`` = <Re l(x) l(x+1)^*> of the Polyakov line, averaged over both directions."""
    Uc = U.to(torch.complex128)
    d = U.shape[1]
    plaq, rect = 0.0, 0.0
    for mu in range(d):
        for nu in range(mu + 1, d):
            tr = torch.diagonal(plaquette(Uc, mu, nu), dim1=-2, dim2=-1).sum(-1).real / 3
            plaq = plaq + tr.reshape(tr.shape[0], -1).mean(-1)
            tr = torch.diagonal(rectangle(Uc, mu, nu), dim1=-2, dim2=-1).sum(-1).real / 3
            rect = rect + tr.reshape(tr.shape[0], -1).mean(-1)
    planes = d * (d - 1) / 2
    out = {"plaq": plaq / planes, "w12": rect / planes}
    if d == 2:
        for (a, b) in LOOPS_2D:
            out[f"w{a}{b}"] = 0.5 * (_loop(Uc, a, b, 0, 1) + _loop(Uc, a, b, 1, 0))
        l2a, p1a = _polyakov(Uc, 0)
        l2b, p1b = _polyakov(Uc, 1)
        out["abs_l2"] = 0.5 * (l2a + l2b)
        out["poly1"] = 0.5 * (p1a + p1b)
    return out


def _sliced(fn, U: torch.Tensor, size: int = 16):
    outs = [fn(U[a:a + size]) for a in range(0, U.shape[0], size)]
    if isinstance(outs[0], dict):
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
    return torch.cat(outs)


def observables64(U: torch.Tensor) -> dict:
    """``observables`` on the double-precision re-projected links (16 configurations at a time)."""
    return _sliced(lambda X: observables(project64(X)), U)


def weighted_observables(U: torch.Tensor, log_w: torch.Tensor) -> dict:
    """Self-normalised estimates ``sum_i w_i O(U_i) / sum_i w_i`` of all observables."""
    p = torch.softmax(log_w, 0)
    return {k: float((p * v.to(p.dtype)).sum()) for k, v in observables64(U).items()}


# ----------------------------------------------------------------------------
# energy network
# ----------------------------------------------------------------------------


def _tr(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return (A * B.transpose(-1, -2)).sum(dim=(-2, -1))                 # tr(AB)


def clover_F(U: torch.Tensor, mu: int, nu: int) -> torch.Tensor:
    """Clover field strength: traceless part of ``(Q - Q^dag)/8``, ``Q`` the four leaves at ``n``."""
    Umu, Unu = U[:, mu], U[:, nu]
    Umu_m, Unu_m = shift(Umu, mu, -1), shift(Unu, nu, -1)
    P1 = Umu @ shift(Unu, mu, 1) @ dagger(shift(Umu, nu, 1)) @ dagger(Unu)
    P2 = Unu @ dagger(shift(Umu_m, nu, 1)) @ dagger(shift(Unu, mu, -1)) @ Umu_m
    P3 = dagger(Umu_m) @ dagger(shift(Unu_m, mu, -1)) @ shift(Umu_m, nu, -1) @ Unu_m
    P4 = dagger(Unu_m) @ shift(Umu, nu, -1) @ shift(Unu_m, mu, 1) @ dagger(Umu)
    Q = P1 + P2 + P3 + P4
    F = (Q - dagger(Q)) / 8
    tr = torch.diagonal(F, dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=F.dtype, device=F.device)
    return F - (tr / 3)[..., None, None] * eye


def rich_features(U: torch.Tensor, with_mask: bool = False):
    """Gauge-invariant site features [B, L.., C] (float32): Re/Im tr P / 3 per plane, Re/Im tr R / 3 of the 2x1
    rectangles in both orientations, and the clover energy ``-4 tr F^2`` per plane (C = 7 in 2d).

    ``with_mask`` also returns the charge-conjugation parity of each channel (1 for Im tr, which flips sign)."""
    d = U.shape[1]
    feats, odd = [], []
    for mu in range(d):
        for nu in range(mu + 1, d):
            tr = torch.diagonal(plaquette(U, mu, nu), dim1=-2, dim2=-1).sum(-1) / 3
            feats += [tr.real, tr.imag]
            odd += [0, 1]
    for mu in range(d):
        for nu in range(d):
            if mu != nu:
                tr = torch.diagonal(rectangle(U, mu, nu), dim1=-2, dim2=-1).sum(-1) / 3
                feats += [tr.real, tr.imag]
                odd += [0, 1]
    for mu in range(d):
        for nu in range(mu + 1, d):
            f = clover_F(U, mu, nu)
            feats.append(-4.0 * _tr(f, f).real)
            odd.append(0)
    out = torch.stack(feats, dim=-1).float()
    return (out, odd) if with_mask else out


class RichEnergyNet(nn.Module):
    """Scalar, gauge-invariant and C-even energy ``E_theta(U, t)`` (sum over sites of a local density).

    Stencil MLP: every layer concatenates a site's channels with those of its ``2d`` nearest neighbours, applies a
    linear map, a FiLM modulation ``h (1 + a) + b`` from Fourier features of ``t`` (and the beta code) and SiLU.
    Charge conjugation symmetry is imposed by averaging over ``Im tr -> -Im tr``.  The head is zero-initialised,
    so the untrained sampler uses the analytic drift.  Two dimensions only."""

    def __init__(self, dims: int = 2, width: int = 64, depth: int = 4, frequencies: int = 8, cond_dim: int = 0):
        super().__init__()
        if dims != 2:
            raise ValueError("RichEnergyNet is implemented for d = 2")
        # probe configuration to read off the channel layout (the draw also fixes the seeded initialisation)
        _, odd = rich_features(haar_su3((1, dims) + (2,) * dims, "cpu"), with_mask=True)
        self.in_ch = len(odd)
        self.register_buffer("odd", torch.tensor(odd, dtype=torch.float32))
        self.dims, self.width, self.depth, self.frequencies, self.cond_dim = dims, width, depth, frequencies, cond_dim
        fan = 1 + 2 * dims
        self.layers = nn.ModuleList([nn.Linear(fan * self.in_ch, width)]
                                    + [nn.Linear(fan * width, width) for _ in range(depth - 1)])
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.film = nn.Sequential(nn.Linear(2 * frequencies + cond_dim, 128), nn.SiLU(),
                                  nn.Linear(128, depth * 2 * width))

    def stencil(self, h: torch.Tensor) -> torch.Tensor:
        parts = [h]
        for mu in range(self.dims):
            parts += [torch.roll(h, 1, dims=1 + mu), torch.roll(h, -1, dims=1 + mu)]
        return torch.cat(parts, dim=-1)

    def energy(self, feats: torch.Tensor, t: torch.Tensor, code=None) -> torch.Tensor:
        """``E_theta`` [B] from site features [B, L.., C], times ``t`` [B] and the beta code (list)."""
        batch = feats.shape[0]
        k = torch.arange(1, self.frequencies + 1, device=feats.device, dtype=feats.dtype)
        angle = math.pi * t.reshape(-1, 1).to(feats.dtype) * k
        features = [angle.sin(), angle.cos()]
        if self.cond_dim:
            code = torch.as_tensor(code, device=feats.device, dtype=feats.dtype).reshape(1, -1)
            features.append(code.expand(angle.shape[0], self.cond_dim))
        film = self.film(torch.cat(features, dim=1)).expand(batch, -1)
        film = film.reshape(batch, self.depth, 2, *([1] * self.dims), self.width)
        film = torch.cat([film, film])
        conj = feats * (1.0 - 2.0 * self.odd)                           # C: Im tr -> -Im tr
        h = torch.cat([feats, conj])
        for index, layer in enumerate(self.layers):
            h = torch.nn.functional.silu(layer(self.stencil(h)) * (1.0 + film[:, index, 0]) + film[:, index, 1])
        out = self.head(h)[..., 0].reshape(2 * batch, -1).double().sum(-1).float()
        return 0.5 * (out[:batch] + out[batch:])


def load_pretrained(device="cpu", path: str = WEIGHTS) -> RichEnergyNet:
    """The released network (trained at L = 8 on beta in {6, 8, ..., 16}, code ``(beta - 11) * 0.2``), eval mode."""
    net = RichEnergyNet(2, 64, 4, cond_dim=1)
    net.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    return net.to(device).eval()


def beta_code(beta: float, centre: float = BETA_CENTRE, scale: float = BETA_SCALE) -> list:
    return [(beta - centre) * scale]


# ----------------------------------------------------------------------------
# HMC
# ----------------------------------------------------------------------------


class HMC:
    """HMC sweep for the Wilson action (left-multiplication leapfrog, unit Gaussian momenta in R^8 per link)."""

    def __init__(self, theory: WilsonSU3, step_size: float = 0.1, leapfrog: int = 10):
        self.theory, self.step_size, self.leapfrog = theory, step_size, leapfrog

    def sweep(self, U: torch.Tensor):
        theory, eps = self.theory, self.step_size
        p = torch.randn(*U.shape[:-2], 8, device=U.device, dtype=torch.float32)
        dims = tuple(range(1, p.dim()))
        kinetic = lambda q: 0.5 * q.double().pow(2).sum(dim=dims)
        h0 = kinetic(p) + theory.action(U)
        V, q = U, p + 0.5 * eps * theory.force(U)
        for k in range(self.leapfrog):
            V = reunitarise(expm(eps * q, U.dtype) @ V)
            if k + 1 < self.leapfrog:
                q = q + eps * theory.force(V)
        q = q + 0.5 * eps * theory.force(V)
        h1 = kinetic(q) + theory.action(V)
        accept = torch.rand_like(h0).log() < (h0 - h1)
        U = torch.where(accept.reshape((-1,) + (1,) * (U.dim() - 1)), V, U)
        return U, float(accept.double().mean())


# ----------------------------------------------------------------------------
# sampler
# ----------------------------------------------------------------------------


def schedule_step(schedule, t: float, default: float) -> float:
    """Frozen HMC step at time ``t``: the step reached at the last pilot call with ``t_p <= t`` (first call's step
    before that).  A deterministic function of ``t``, so the moves do not depend on the current population."""
    if not schedule:
        return default
    step = schedule[0][1]
    for t_p, s_p in schedule:
        if t_p <= t + 1e-12:
            step = s_p
        else:
            break
    return step


class SU3Sampler:
    """ASTRA sampler for one coupling ``beta`` with a (shared, beta-conditioned) energy network.

    SMC settings default to the paper: resample when ESS/N < ``smc_threshold`` (systematic), then ``rejuv_sweeps``
    HMC sweeps of ``rejuv_leapfrog`` steps on ``exp(phi_t)`` with step ``rejuv_step / sqrt(max(beta_eff, 1))``.
    Without a frozen ``rejuv_schedule`` the step is adapted after every sweep towards acceptance ``rejuv_target``
    (``step *= exp(0.7 (acc - target))``, clamped to [0.01, 3]); with one, the step is the schedule's step at ``t``.
    ``smc_threshold = 0`` gives plain importance sampling.  ``micro > 0`` evaluates the network in slices."""

    noise_substeps = 16

    def __init__(self, theory: WilsonSU3, net: RichEnergyNet, *, code=None, sigma_max: float = 3.0, rho: float = 1.0,
                 smc_threshold: float = 0.5, resample_scheme: str = "systematic", rejuv_sweeps: int = 4,
                 rejuv_leapfrog: int = 10, rejuv_step: float = 0.3, rejuv_target: float = 0.9, micro: int = 0):
        self.theory, self.net, self.code = theory, net, code
        self.sigma_max, self.rho = sigma_max, rho
        self.smc_threshold, self.resample_scheme = smc_threshold, resample_scheme
        self.rejuv_sweeps, self.rejuv_leapfrog = rejuv_sweeps, rejuv_leapfrog
        self.rejuv_step, self.rejuv_target = rejuv_step, rejuv_target
        self.rejuv_schedule = None
        self.rejuv_cur = rejuv_step
        self.micro = micro
        self.rejuv_log, self.stats = [], {}

    # -- noise schedule ----------------------------------------------------------------------------------------

    def tau(self, t):
        """Accumulated noise variance from ``t`` to 1, ``sigma_max^2 (1 - t)^(2 rho)``."""
        if torch.is_tensor(t):
            return self.sigma_max ** 2 * (1.0 - t).clamp(min=0.0) ** (2 * self.rho)
        return self.sigma_max ** 2 * max(1.0 - t, 0.0) ** (2 * self.rho)

    def g2(self, t: float) -> float:
        return 2.0 * self.rho * self.sigma_max ** 2 * max(1.0 - t, 0.0) ** (2 * self.rho - 1)

    def base_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """``c(t) = beta/3 exp(-8 tau/3) / (1 + 2 beta tau/3)``: character smoothing ``e^{-2 tau/3}`` of the four
        links of a plaquette times the Gaussian-regime factor; ``beta_eff(t) = 3 c(t)``."""
        tau = self.tau(t)
        beta = self.theory.beta
        return beta / 3.0 * torch.exp(-8.0 * tau / 3.0) / (1.0 + 2.0 * beta * tau / 3.0)

    @staticmethod
    def time_grid(steps: int, device) -> torch.Tensor:
        k = torch.arange(steps + 1, device=device, dtype=torch.float64) / steps
        return 1.0 - (1.0 - k)                       # written as in the production grid (bitwise identical times)

    def _slices(self, n: int):
        step = self.micro if self.micro > 0 else n
        return [(a, min(a + step, n)) for a in range(0, n, step)]

    # -- drift and potential -----------------------------------------------------------------------------------

    def _energy_grad(self, U: torch.Tensor, t: torch.Tensor, create_graph: bool) -> torch.Tensor:
        """``D E_theta(U, t)`` by autograd through ``U -> (1 + X(eta)) U`` at ``eta = 0``."""
        with torch.enable_grad():
            eta = torch.zeros(*U.shape[:-2], 8, dtype=torch.float32, device=U.device, requires_grad=True)
            Up = U + to_matrix(eta, U.dtype) @ U
            e = self.net.energy(rich_features(Up), t.expand(U.shape[0]).float(), self.code)
            (g,) = torch.autograd.grad(e.sum(), eta, create_graph=create_graph)
        return g

    def score(self, U: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Drift ``s_t(U) = D phi_t(U) = c(t) (3/beta) F(U) + D E_theta(U, t)``, [B, d, L.., 8] float32.
        ``t`` is a float32 tensor of shape [1] (shared) or [B] (one time per sample, training)."""
        create = self.net.training and torch.is_grad_enabled()
        beta = self.theory.beta
        c = (self.base_coeff(t) * 3.0 / beta).reshape(-1, *([1] * (U.dim() - 2))).float()
        per_sample = t.numel() > 1
        out = []
        for a, b in self._slices(U.shape[0]):
            ca, ta = (c[a:b], t[a:b]) if per_sample else (c, t)
            out.append(ca * self.theory.force(U[a:b]).float() + self._energy_grad(U[a:b], ta, create))
        return torch.cat(out)

    @torch.no_grad()
    def potential(self, U: torch.Tensor, t: float) -> torch.Tensor:
        """``phi_t(U) = c(t) sum_P Re tr U_P + E_theta(U, t)`` in float64, [B]."""
        tt = torch.full((1,), t, device=U.device)
        out = []
        for a, b in self._slices(U.shape[0]):
            e = self.net.energy(rich_features(U[a:b]), tt.expand(b - a).float(), self.code)
            out.append(float(self.base_coeff(tt)) * wilson_sum(U[a:b]) + e.double())
        return torch.cat(out)

    def final_action(self, U: torch.Tensor) -> torch.Tensor:
        """Target term ``S(U_K)`` on the double-precision re-projected links."""
        return _sliced(lambda X: self.theory.action(project64(X)), U)

    # -- transport -----------------------------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, U: torch.Tensor, s: torch.Tensor, t0: float, t1: float, eps: float = 1.0, noise=None):
        """One transport step ``t0 -> t1`` from links ``U`` with drift ``s = s_t0(U)``.

        Returns ``(U', s_t1(U'), log b - log f)``.  ``noise`` (standard normal, shape of ``s``) defaults to a fresh
        ``torch.randn_like(s)``.  ``eps`` interpolates between the probability-flow (0) and the reverse SDE (1)."""
        dt = t1 - t0
        g2 = self.g2(0.5 * (t0 + t1))
        var = eps * g2 * dt
        mean_f = dt * (0.5 + 0.5 * eps) * g2 * s
        if noise is None:
            noise = torch.randn_like(mean_f)
        eta = mean_f + math.sqrt(var) * noise
        ph, vec = eig_eta(eta)
        V = reunitarise(exp_eig(ph, vec, U.dtype) @ U)
        s_next = self.score(V, torch.tensor([t1], dtype=torch.float64, device=U.device).float())
        mean_b = -dt * (0.5 - 0.5 * eps) * g2 * s_next
        return V, s_next, log_kernel(-ph, vec, mean_b, var) - log_kernel(ph, vec, mean_f, var)

    @torch.no_grad()
    def rejuvenate(self, U: torch.Tensor, t: float) -> torch.Tensor:
        """HMC sweeps leaving ``gamma_t ~ exp(phi_t)`` (w.r.t. Haar) invariant, force ``D phi_t = s_t``."""
        tt = torch.full((1,), t, device=U.device)
        adapt = self.rejuv_target > 0
        if self.rejuv_schedule is not None:
            self.rejuv_cur, adapt = schedule_step(self.rejuv_schedule, t, self.rejuv_step), False
        start, acc = self.rejuv_cur, []
        beta_eff = 3.0 * float(self.base_coeff(tt))
        dims = tuple(range(1, U.dim() - 1))
        for _ in range(self.rejuv_sweeps):
            eps = self.rejuv_cur / math.sqrt(max(beta_eff, 1.0))
            p = torch.randn(*U.shape[:-2], 8, device=U.device)
            h0 = -self.potential(U, t) + 0.5 * p.double().pow(2).sum(dim=dims)
            V, q = U, p + 0.5 * eps * self.score(U, tt)
            for k in range(self.rejuv_leapfrog):
                V = reunitarise(expm(eps * q, U.dtype) @ V)
                if k + 1 < self.rejuv_leapfrog:
                    q = q + eps * self.score(V, tt)
            q = q + 0.5 * eps * self.score(V, tt)
            h1 = -self.potential(V, t) + 0.5 * q.double().pow(2).sum(dim=dims)
            accept = torch.rand_like(h0).log() < torch.nan_to_num(h0 - h1, nan=-math.inf)
            U = torch.where(accept.reshape((-1,) + (1,) * (U.dim() - 1)), V, U)
            a = float(accept.double().mean())
            acc.append(a)
            if adapt:
                self.rejuv_cur = min(max(self.rejuv_cur * math.exp(0.7 * (a - self.rejuv_target)), 0.01), 3.0)
        self.rejuv_log.append((float(t), float(start), float(self.rejuv_cur),
                               float(np.mean(acc)) if acc else float("nan")))
        return U

    @torch.no_grad()
    def rollout(self, n: int, steps: int, eps: float = 1.0, device="cpu"):
        """One run of ``n`` particles over ``steps`` uniform time steps from Haar links.

        Returns ``(U, log_w)``; ``log_mean_exp(log_w)`` estimates ``log Z`` (the SMC normalisers of the resampled
        segments are included).  Diagnostics are in ``self.stats`` and ``self.rejuv_log``."""
        th = self.theory
        smc = self.smc_threshold > 0
        sites = th.sites
        grid = self.time_grid(steps, device)
        U = haar_su3((n, th.dims) + (th.length,) * th.dims, device)
        log_w = torch.zeros(n, dtype=torch.float64, device=device)
        offset, c_trace, resamples, segments = 0.0, 0.0, 0, []
        ess_steps = np.zeros(steps)
        self.rejuv_cur, self.rejuv_log = self.rejuv_step, []
        ancestor = torch.arange(n, device=device)
        phi = self.potential(U, 0.0) if smc else None
        if smc:
            log_w += phi
        s = self.score(U, grid[0:1].float())
        for j in range(steps):
            t0, t1 = float(grid[j]), float(grid[j + 1])
            U, s, inc = self.step(U, s, t0, t1, eps)
            log_w += inc
            if smc and j + 1 < steps:
                phi_next = self.potential(U, t1)
                log_w += phi_next - phi
                phi = phi_next
            lw = torch.nan_to_num(log_w, nan=-math.inf)
            ess_steps[j] = float(ess(lw))
            if smc and j + 1 < steps and ess_steps[j] < self.smc_threshold:
                fin = lw[torch.isfinite(lw)]
                v = float(fin.var()) if fin.numel() > 1 else 0.0
                c_trace += v / sites
                segments.append(v / sites)
                offset += float(log_mean_exp(lw))
                index = resample_index(lw, n, self.resample_scheme)
                U, s, phi, ancestor = U[index], s[index], phi[index], ancestor[index]
                log_w = torch.zeros_like(log_w)
                resamples += 1
                if self.rejuv_sweeps > 0:
                    U = self.rejuvenate(U, t1)
                    s = self.score(U, grid[j + 1:j + 2].float())
                    phi = self.potential(U, t1)
        if smc:
            log_w -= phi
        log_w -= self.final_action(U)
        lw = torch.nan_to_num(log_w, nan=-math.inf)
        fin = lw[torch.isfinite(lw)]
        v = float(fin.var()) if fin.numel() > 1 else 0.0
        ess_steps[steps - 1] = float(ess(lw))
        segments.append(v / sites)
        eye = torch.eye(3, dtype=U.dtype, device=U.device)
        self.stats = {"c_trace": c_trace + v / sites, "c_segments": segments, "resamples": resamples,
                      "ancestors": int(ancestor.unique().numel()), "ancestor": ancestor, "ess_steps": ess_steps,
                      "unitarity": float((dagger(U) @ U - eye).abs().amax()), "rejuv_step_end": self.rejuv_cur}
        return U, lw + offset

    def chunked_rollout(self, n: int, steps: int, eps: float, device, chunk: int):
        xs, ws = [], []
        for start in range(0, n, chunk):
            x, w = self.rollout(min(chunk, n - start), steps, eps, device)
            xs.append(x)
            ws.append(w)
        return torch.cat(xs), torch.cat(ws)

    def pilot_schedule(self, n: int, steps: int, eps: float = 1.0, device="cpu") -> list:
        """Adaptive pilot run (not counted); returns the ``(t, step)`` schedule used to freeze later runs."""
        self.rejuv_schedule = None
        self.rollout(n, steps, eps, device)
        return [(t, end) for t, _, end, _ in self.rejuv_log]

    # -- training ------------------------------------------------------------------------------------------------

    def noise(self, U: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Forward noising ``U_t = g_16 ... g_1 U_1``, ``g_k = exp(X(eta_k))``, ``eta_k ~ N(0, tau/16)``."""
        std = (tau / self.noise_substeps).sqrt().reshape(-1, *([1] * (U.dim() - 2)))
        for _ in range(self.noise_substeps):
            U = reunitarise(expm(std * torch.randn(*U.shape[:-2], 8, device=U.device), U.dtype) @ U)
        return U

    def loss(self, U1: torch.Tensor) -> torch.Tensor:
        """Target score identity regression: the noise law is conjugation invariant, so
        ``D log p_t(U_t) = E[F(U_1) | U_t]`` and ``|s_t(U_t) - F(U_1)|^2 / sites`` is minimised by the true drift."""
        t = torch.rand(U1.shape[0], device=U1.device)
        Ut = self.noise(U1, self.tau(t))
        label = self.theory.force(U1)
        dims = tuple(range(1, label.dim()))
        return (self.score(Ut, t) - label).pow(2).sum(dim=dims).mean() / self.theory.sites


def make_sampler(net: RichEnergyNet, length: int, beta: float, dims: int = 2, **kwargs) -> SU3Sampler:
    """Sampler for ``beta`` with the beta code of the released network."""
    return SU3Sampler(WilsonSU3(dims, length, beta), net, code=beta_code(beta), **kwargs)


def train(samplers: dict, *, rounds: int = 40, gen_batch: int = 256, gen_steps: int = 128, eps: float = 1.0,
          chunk: int = 256, resample: bool = True, resample_scheme: str = "systematic", move_sweeps: int = 8,
          hmc_step: float = 0.1, hmc_leapfrog: int = 10, buffer: int = 16384, train_steps: int = 200,
          batch: int = 32, lr: float = 1e-3, device="cpu", log=print, save=None, save_every: int = 5) -> list:
    """Training rounds as in the paper (defaults = released network).

    Each round, for every beta: a pure importance-sampling run of ``gen_batch`` particles (``gen_steps`` steps),
    systematic resampling by the path weights, ``move_sweeps`` HMC sweeps of the Wilson target, and a FIFO buffer
    of ``buffer`` configurations.  Then ``train_steps`` Adam steps (cosine learning rate to ``0.05 lr``, gradient
    clipping 1) on the score regression ``loss``, each on ``batch`` configurations of a random beta.
    ``samplers`` maps beta -> SU3Sampler sharing one network; their SMC is switched off here.
    ``save(round_index)`` is called every ``save_every`` rounds."""
    betas = list(samplers)
    net = samplers[betas[0]].net
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max(rounds * train_steps, 1), lr * 0.05)
    moves = {b: HMC(samplers[b].theory, hmc_step, hmc_leapfrog) for b in betas}
    buffers = {b: None for b in betas}
    history = []
    for round_index in range(rounds):
        started = time.time()
        rows = {}
        for beta in betas:
            s = samplers[beta]
            s.smc_threshold = 0.0
            net.eval()
            U, log_w = s.chunked_rollout(gen_batch, gen_steps, eps, device, chunk=min(chunk, gen_batch))
            if resample:
                index = resample_index(log_w, gen_batch, resample_scheme)
                fresh, distinct = U[index], int(index.unique().numel())
            else:
                fresh, distinct = U, U.shape[0]
            acc = []
            for _ in range(move_sweeps):
                fresh, a = moves[beta].sweep(fresh)
                acc.append(a)
            old = buffers[beta]
            buffers[beta] = fresh if old is None else torch.cat([old, fresh])[-buffer:]
            probs = torch.softmax(log_w, 0)
            rows[beta] = {"ess": float(ess(log_w)), "log_z": float(log_mean_exp(log_w)), "distinct": distinct,
                          "plaq": float((probs * observables(U)["plaq"]).sum()),
                          "hmc_acc": float(np.mean(acc)) if acc else None, "c": s.stats["c_trace"]}
        net.train()
        losses = []
        for _ in range(train_steps):
            beta = betas[int(torch.randint(0, len(betas), ()))]
            buf = buffers[beta]
            x = buf[torch.randint(0, buf.shape[0], (batch,), device=device)]
            loss = samplers[beta].loss(x)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
        seconds = time.time() - started
        for beta, row in rows.items():
            row.update(round=round_index, beta=beta, loss=float(np.mean(losses)), seconds=seconds)
            history.append(row)
            log(f"round {round_index:3d} beta={beta} ess={row['ess']:.4f} logZ={row['log_z']:.3f} "
                f"distinct={row['distinct']} plaq={row['plaq']:.4f} hmc_acc={row['hmc_acc']} c={row['c']:.4f} "
                f"loss={row['loss']:.4f} ({seconds:.1f}s)")
        if save is not None and ((round_index + 1) % save_every == 0 or round_index + 1 == rounds):
            save(round_index)
    net.eval()
    return history
