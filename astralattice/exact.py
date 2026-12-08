"""Exact finite-volume observables of 2d SU(N) Wilson gauge theory (N = 2, 3) on an L x L periodic torus.

``S = -(beta/N) sum_P Re tr U_P``.  Character expansion of the plaquette weight
``f(U) = exp((beta/N) Re tr U) = sum_r F_r chi_r(U)``, ``x_r = F_r / d_r``.  Gluing plaquettes on the torus:

    Z                    = sum_r x_r^V                                            (V = L^2 plaquettes)
    <tr W_A / N>         = (1 / (N Z)) sum_{r, s in r x f} (d_s / d_r) x_r^(V - A) x_s^A
                           (contractible loop of area A: a disk inside, a torus with a hole outside)
    <l(0) l(R)^*>        = (1 / Z) sum_{r, s in r x f} x_r^(R L) x_s^((L - R) L)
                           (Polyakov lines l = tr prod U, unnormalised; the lines cut the torus into two cylinders)

``<|l|^2>`` is the ``R = 0`` case.  In 2d every contractible ``a x b`` loop equals ``W_A`` with ``A = a b``.
``F_r`` is computed by Weyl integration on a periodic grid (spectrally accurate): SU(2) class angle with density
``(2/pi) sin^2``, SU(3) eigen-angles ``(t1, t2, -t1 - t2)`` with ``|Delta|^2`` and ``Delta chi_r^* = conj(A_{r+rho})``.
Representations: SU(2) spin ``j`` (``j x 1/2 = j +- 1/2``), SU(3) Dynkin ``(p, q)`` with
``(p, q) x (1, 0) = (p+1, q) + (p-1, q+1) + (p, q-1)``; truncated at label ``rmax`` (checked against ``rmax + 6``).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.special import logsumexp


def _su2(beta: float, jmax2: int, n: int = 40000):
    """Representations 2j = 0..jmax2, log x_r and dimensions; f = exp(beta cos theta)."""
    t = (np.arange(n) + 0.5) * np.pi / n
    w = np.exp(beta * (np.cos(t) - 1.0)) * np.sin(t) * (2.0 / np.pi) * (np.pi / n)
    reps, logx = [], []
    for k in range(jmax2 + 1):
        F = float((w * np.sin((k + 1) * t)).sum())
        reps.append(k)
        logx.append(math.log(max(F, 1e-300) / (k + 1)) + beta)
    return reps, np.array(logx), {k: k + 1 for k in reps}


def _su2_fuse(k: int) -> list:
    return [k + 1] + ([k - 1] if k >= 1 else [])


def _su3(beta: float, pmax: int, n: int = 360):
    """Representations (p, q) with p, q <= pmax, log x_r and dimensions; f = exp(beta/3 Re tr U)."""
    t = 2 * np.pi * np.arange(n) / n - np.pi
    a, b = np.meshgrid(t, t, indexing="ij")
    ang = [a, b, -(a + b)]
    f = np.exp((beta / 3.0) * (np.cos(ang[0]) + np.cos(ang[1]) + np.cos(ang[2])) - beta)
    cache = {}

    def e(m, k):
        if (m, k) not in cache:
            cache[(m, k)] = np.exp(1j * m * ang[k])
        return cache[(m, k)]

    def alt(m):                                                       # det[e^{i m_j theta_k}]
        (m1, m2, m3) = m
        return (e(m1, 0) * (e(m2, 1) * e(m3, 2) - e(m3, 1) * e(m2, 2))
                - e(m2, 0) * (e(m1, 1) * e(m3, 2) - e(m3, 1) * e(m1, 2))
                + e(m3, 0) * (e(m1, 1) * e(m2, 2) - e(m2, 1) * e(m1, 2)))

    delta = alt((2, 1, 0))
    norm = float((np.abs(delta) ** 2).sum().real)                     # int dU 1 = 1
    reps, logx, dims = [], [], {}
    for p in range(pmax + 1):
        for q in range(pmax + 1):
            F = float((f * delta * np.conj(alt((p + q + 2, q + 1, 0)))).sum().real) / norm
            d = (p + 1) * (q + 1) * (p + q + 2) // 2
            reps.append((p, q))
            dims[(p, q)] = d
            logx.append(math.log(max(F, 1e-300) / d) + beta)
        cache.clear()
    return reps, np.array(logx), dims


def _su3_fuse(r) -> list:
    p, q = r
    out = [(p + 1, q)]
    if p >= 1:
        out.append((p - 1, q + 1))
    if q >= 1:
        out.append((p, q - 1))
    return out


def exact_2d(N: int, L: int, beta: float, rmax: int | None = None, areas=range(1, 17)) -> dict:
    """Exact ``log Z``, Wilson loops ``W_area[A]``, plaquette, Polyakov correlators ``poly_2pt[R]`` and ``abs_l2``."""
    V = L * L
    if N == 2:
        rmax = rmax or 40
        reps, logx, dims = _su2(beta, rmax)
        fuse = _su2_fuse
    elif N == 3:
        rmax = rmax or 18
        reps, logx, dims = _su3(beta, rmax)
        fuse = _su3_fuse
    else:
        raise ValueError(f"N = {N} not implemented")
    lx = dict(zip(reps, logx))
    log_z = float(logsumexp([V * v for v in logx]))
    pairs = [(r, s) for r in reps for s in fuse(r) if s in lx]
    W = {}
    for A in areas:
        terms = [(V - A) * lx[r] + A * lx[s] + math.log(dims[s] / dims[r]) for r, s in pairs]
        W[A] = float(math.exp(logsumexp(terms) - log_z) / N)
    poly = {}
    for R in range(0, L // 2 + 1):
        terms = [R * L * lx[r] + (L - R) * L * lx[s] for r, s in pairs]
        poly[R] = float(math.exp(logsumexp(terms) - log_z))
    return {"N": N, "L": L, "beta": beta, "rmax": rmax, "log_z": log_z, "W_area": W, "plaq": W[1],
            "poly_2pt": poly, "abs_l2": poly[0]}


def exact_2d_checked(N: int, L: int, beta: float) -> dict:
    """``exact_2d`` at ``rmax + 6`` with the truncation difference to the default ``rmax``."""
    a = exact_2d(N, L, beta)
    b = exact_2d(N, L, beta, rmax=a["rmax"] + 6)
    diff = max([abs(a["W_area"][k] - b["W_area"][k]) for k in a["W_area"]]
               + [abs(a["poly_2pt"][k] - b["poly_2pt"][k]) for k in a["poly_2pt"]])
    b["truncation_check_max_abs_diff"] = diff
    return b


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--beta", type=float, nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = [exact_2d_checked(args.N, args.L, b) for b in args.beta]
    for r in res:
        print(f"SU({r['N']}) L={r['L']} beta={r['beta']:g}: log Z {r['log_z']:.8f}  plaq {r['plaq']:.8f}  "
              f"W2 {r['W_area'][2]:.8f}  W4 {r['W_area'][4]:.8f}  |l|^2 {r['abs_l2']:.8f}  "
              f"(truncation {r['truncation_check_max_abs_diff']:.1e})")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(res, handle, indent=1)
