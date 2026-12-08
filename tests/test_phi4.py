"""Fast CPU tests of 2d phi^4 theory with ASTRA (astralattice.phi4)."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from astralattice import phi4  # noqa: E402

DT = torch.float64
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "production_reference_phi4.pt")


def _sampler(length=4, kappa=0.28, h=0.0, width=8, depth=2, head=0.1, seed=0):
    """Sampler with a small random network; a nonzero head makes E_theta != 0."""
    torch.manual_seed(seed)
    net = phi4.EnergyNet(width, depth).to(DT)
    if head:
        g = torch.Generator().manual_seed(seed + 100)
        with torch.no_grad():
            net.head.weight.copy_(head * torch.randn(net.head.weight.shape, generator=g, dtype=DT))
            net.head.bias.fill_(0.05)
    return phi4.Sampler(phi4.Phi4(length, kappa, 0.022, h), net)


def _fd(f, x, eps=1e-6):
    """Central finite-difference gradient of a per-sample scalar f over every site of x[N, L, L]."""
    g = torch.zeros_like(x)
    for i in range(x.shape[1]):
        for j in range(x.shape[2]):
            e = torch.zeros_like(x)
            e[:, i, j] = eps
            g[:, i, j] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


# ----------------------------------------------------------------------------------------------- theory

def test_action_conventions():
    """Bond counting, the field term and the relation to the paper's form phi^2 + lam (phi^2 - 1)^2."""
    tg = phi4.Phi4(3, 0.27, 0.022, h=0.01)
    torch.manual_seed(0)
    x = torch.randn(5, 3, 3, dtype=DT)
    bonds = sum(x[:, i, j] * (x[:, i, (j + 1) % 3] + x[:, (i + 1) % 3, j]) for i in range(3) for j in range(3))
    paper = (x ** 2 + 0.022 * (x ** 2 - 1) ** 2).sum((1, 2)) - 2 * 0.27 * bonds - 0.01 * x.sum((1, 2))
    torch.testing.assert_close(tg.action(x) + 0.022 * 9, paper, rtol=1e-13, atol=1e-12)
    torch.testing.assert_close(tg.magnetization(x), x.mean((1, 2)))
    assert phi4.Phi4(3, 0.27).exact()["p_pos"] == 0.5 and math.isnan(tg.exact()["p_pos"])


def test_force_autograd_analytic_finite_differences():
    for h in (0.0, 0.002, 0.3):
        tg = phi4.Phi4(4, 0.29, 0.022, h)
        torch.manual_seed(1)
        x = torch.randn(6, 4, 4, dtype=DT) * 2
        f = tg.force(x)
        torch.testing.assert_close(f, tg.force_analytic(x), rtol=1e-12, atol=1e-11)
        torch.testing.assert_close(f, -_fd(tg.action, x), rtol=1e-7, atol=1e-6)


def test_score_finite_differences():
    s = _sampler(h=0.002, head=0.3)
    torch.manual_seed(2)
    x = torch.randn(3, 4, 4, dtype=DT)
    for t in (0.0, 0.4, 0.97):
        for learned in (True, False):
            with torch.no_grad():
                fd = _fd(lambda y: s.log_density(y, t, learned), x)
            torch.testing.assert_close(s.grad_log_density(x, t, learned=learned), fd, rtol=1e-6, atol=1e-7)


def test_z2_symmetric_residual():
    """E_theta(-x) = E_theta(x) exactly; at h = 0 the drift is odd and the intermediate density even."""
    s = _sampler(head=0.5)
    torch.manual_seed(3)
    x = torch.randn(8, 4, 4, dtype=DT)
    t = torch.rand(8, dtype=DT)
    assert torch.equal(s.net(x, t), s.net(-x, t))
    assert not torch.allclose(s.net.energy(x, t), s.net.energy(-x, t))     # the raw E0 is not symmetric
    for tt in (0.1, 0.8):
        torch.testing.assert_close(s.log_density(-x, tt), s.log_density(x, tt), rtol=1e-13, atol=1e-12)
        d = s.sigma2(tt) - s.sigma2(tt + 0.05)
        torch.testing.assert_close(s.drift_mean(-x, tt, d), -s.drift_mean(x, tt, d), rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------------------------------------- exactness

def _exact_l2(kappa, lam, h, half=7.0, n=701):
    """log Z and P_+ on the periodic 2 x 2 lattice.

    There S = sum_x [(1 - 2 lam) phi^2 + lam phi^4 - h phi] - 4 kappa (a + d)(b + c) for the sites a, d and b, c on
    the two diagonals, so Z = int ds ds' g(s) g(s') exp(4 kappa s s') with g the self-convolution of the one-site
    weight, and P_+ = Pr(s + s' > 0).
    """
    x = np.linspace(-half, half, n)
    dx = x[1] - x[0]
    f = np.exp(-((1 - 2 * lam) * x ** 2 + lam * x ** 4 - h * x))
    g = np.convolve(f, f) * dx
    s = np.linspace(-2 * half, 2 * half, 2 * n - 1)
    k = np.exp(4 * kappa * np.outer(s, s)) * np.outer(g, g) * dx ** 2
    tot = s[:, None] + s[None, :]
    z = k.sum()
    zp = k[tot > 1e-9].sum() + 0.5 * k[np.abs(tot) <= 1e-9].sum()
    return math.log(z), zp / z


@pytest.mark.parametrize("mode", ["smc"])
def test_unbiased_normalizer(mode):
    """E[Z_hat] = Z and the weighted P_+ is consistent with the exact 2 x 2 values (random small E_theta, h != 0).

    Only SMC: plain importance sampling with this untrained model has heavy-tailed weights, so a mean over a few
    runs sits far below Z although it is unbiased; its weights are checked step by step against SMC without
    resampling in test_increment_matches_smc_without_resampling."""
    kappa, h = 0.25, 0.1
    log_z, p_pos = _exact_l2(kappa, 0.022, h)
    s = _sampler(length=2, kappa=kappa, h=h, head=0.1)
    torch.manual_seed(4)
    zr, pr = [], []
    for _ in range(16):
        x, lw, lz, _ = s.smc(2048, 64, 0.5 if mode == "smc" else 0.0, 2)
        zr.append(math.exp(lz - log_z))
        pr.append(phi4.mag_stats(x, torch.softmax(lw, 0))["p_pos"])
    zr, pr = np.array(zr), np.array(pr)
    assert abs(zr.mean() - 1) < 4 * zr.std(ddof=1) / math.sqrt(len(zr)) + 2e-3, zr
    assert abs(pr.mean() - p_pos) < 4 * pr.std(ddof=1) / math.sqrt(len(pr)) + 2e-3, (pr, p_pos)


def test_exact_l2_reference():
    """The 2 x 2 reference agrees with a finer grid; at kappa = 0 log Z = 4 log z_1 and at h = 0 P_+ = 1/2."""
    a = _exact_l2(0.25, 0.022, 0.1)
    b = _exact_l2(0.25, 0.022, 0.1, half=8.0, n=1201)
    assert abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-4
    x = np.linspace(-9, 9, 200001)
    z1 = np.exp(-((1 - 2 * 0.022) * x ** 2 + 0.022 * x ** 4 - 0.1 * x)).sum() * (x[1] - x[0])
    assert abs(_exact_l2(0.0, 0.022, 0.1)[0] - 4 * math.log(z1)) < 1e-9
    assert abs(_exact_l2(0.25, 0.022, 0.0)[1] - 0.5) < 1e-12


def test_increment_matches_smc_without_resampling():
    """smc(threshold 0) log w = log w_0 + sum of single-step increments with the same noise."""
    s = _sampler(h=0.002, head=0.1)
    steps, n = 8, 16
    torch.manual_seed(5)
    x_ref, lw_ref, _, _ = s.smc(n, steps, 0.0, 0)
    torch.manual_seed(5)
    x = torch.randn(n, 4, 4, dtype=DT) * math.sqrt(s.s0sq)
    with torch.no_grad():
        lw = s.log_density(x, 0.0) - s.log_q0(x)
        for j in range(steps):
            x, inc = s.increment(x, j / steps, (j + 1) / steps, torch.randn_like(x), final=(j + 1 == steps))
            lw = lw + inc
    torch.testing.assert_close(x, x_ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(lw, lw_ref, rtol=0, atol=1e-10)


# ----------------------------------------------------------------------------------------------- training

def test_loss_gradient_finite_differences():
    """Directional derivative of the ASTRA loss in parameter space."""
    s = _sampler(h=0.002, head=0.3)
    gen = torch.Generator().manual_seed(7)
    x1 = torch.randn(8, 4, 4, generator=gen, dtype=DT)
    t = torch.rand(8, generator=gen, dtype=DT) * 0.999
    z = torch.randn(8, 4, 4, generator=gen, dtype=DT)
    f1 = s.target.force(x1)
    params = list(s.net.parameters())
    v = [torch.randn(p.shape, generator=gen, dtype=DT) for p in params]
    grads = [torch.zeros_like(q) if g is None else g
             for g, q in zip(torch.autograd.grad(phi4.astra_loss(s, x1, f1, t, z), params, allow_unused=True), params)]
    analytic = sum(float((g * d).sum()) for g, d in zip(grads, v))
    eps, vals = 1e-6, []
    for sign in (1, -1):
        with torch.no_grad():
            for p, d in zip(params, v):
                p.add_(sign * eps * d)
        vals.append(float(phi4.astra_loss(s, x1, f1, t, z)))
        with torch.no_grad():
            for p, d in zip(params, v):
                p.sub_(sign * eps * d)
    numeric = (vals[0] - vals[1]) / (2 * eps)
    assert abs(analytic - numeric) < 1e-5 * max(1.0, abs(numeric)), (analytic, numeric)


def test_training_smoke():
    cfg = phi4.Config(length=4, h=0.002, width=8, depth=2, rounds=2, train_steps=2, batch=8, gen_batch=16,
                      gen_steps=4, buffer=24, eval_steps=4, eval_n=16, eval_runs=2)
    _, res = phi4.run(cfg, log=lambda m: None)
    assert [r["buffer_size"] for r in res["history"]] == [16, 24]
    assert set(res["evaluation"]) == {"is", "smc_learned", "smc_base"}
    assert "neff_frac_p_pos" not in res["evaluation"]["is"]["summary"]       # no exact P_+ at h != 0


# ----------------------------------------------------------------------------------------------- pretrained models

@pytest.mark.parametrize("kappa,h", [(k, 0.0) for k in phi4.KAPPAS] + [(k, 0.002) for k in phi4.KAPPAS_FIELD])
def test_load_pretrained_strict(kappa, h):
    net, cfg = phi4.load_pretrained(kappa, h)
    assert (cfg.kappa, cfg.h, cfg.length, cfg.lam) == (kappa, h, 8, 0.022)
    assert (cfg.sigma_max, cfg.u_max, cfg.init_var, cfg.width, cfg.depth) == (3.0, 1.0, 1.0, 32, 3)
    assert all(p.dtype == DT for p in net.parameters())
    assert float(net.head.weight.abs().max()) > 0                                # trained, not the zero init
    torch.manual_seed(0)
    x = torch.randn(4, 16, 16, dtype=DT)                                          # applies at any volume
    t = torch.full((4,), 0.5, dtype=DT)
    with torch.no_grad():
        e = net(x, t)
        assert torch.isfinite(e).all() and torch.equal(e, net(-x, t))
    s = phi4.make_sampler(net, cfg)
    assert s.target.dim == 64


# ----------------------------------------------------------------------------------------------- production match

def _close(name, clean, ref, atol):
    clean = torch.as_tensor(clean).detach()
    ref = torch.as_tensor(ref)
    diff = float((clean - ref).abs().max()) if clean.numel() else 0.0
    assert clean.shape == ref.shape, f"{name}: shape {tuple(clean.shape)} vs {tuple(ref.shape)}"
    assert diff <= atol, f"{name}: max |clean - production| = {diff:.3e} > {atol:.0e}"
    return diff == 0.0


def test_matches_production_code_phi4():
    """The clean code reproduces the original production code on identical inputs and seeds (float64)."""
    if not os.path.exists(REF):
        pytest.skip("reference file of the original code missing")
    ref = torch.load(REF, weights_only=False)
    u, c, tr, sc = ref["units"], ref["units_case"], ref["trained"], ref["smc_case"]
    bitwise = {}
    tight, loose = 1e-12, 1e-9
    xs, ts = u["xs"], u["ts"]

    for h in (0.0, tr["h"]):
        tg = phi4.Phi4(c["length"], tr["kappa"], c["lam"], h)
        bitwise[f"action_h{h:g}"] = _close(f"action_h{h:g}", tg.action(xs), u[f"action_h{h:g}"], tight)
        bitwise[f"force_h{h:g}"] = _close(f"force_h{h:g}", tg.force(xs), u[f"force_h{h:g}"], tight)

    # network: seeded init bitwise identical, then the trained weights
    torch.manual_seed(1)
    net = phi4.EnergyNet(c["width"], c["depth"]).to(DT)
    for k, v in u["init_state"].items():
        assert torch.equal(net.state_dict()[k], v), f"init {k}"
    net, cfg = phi4.load_pretrained(tr["kappa"], tr["h"])
    bitwise["net_out"] = _close("net_out", net(xs, ts), u["net_out"], tight)
    bitwise["net_out_neg"] = _close("net_out_neg", net(-xs, ts), u["net_out_neg"], tight)

    s = phi4.make_sampler(net, cfg)
    bitwise["phi_learned"] = _close("phi_learned", s.log_density(xs, 0.3), u["phi_learned"], tight)
    bitwise["phi_base"] = _close("phi_base", s.log_density(xs, 0.3, learned=False), u["phi_base"], tight)
    bitwise["score_learned"] = _close("score_learned", s.grad_log_density(xs, 0.3), u["score_learned"], tight)
    bitwise["score_base"] = _close("score_base", s.grad_log_density(xs, 0.3, learned=False), u["score_base"], tight)

    loss = phi4.astra_loss(s, xs, s.target.force(xs), u["loss_t"], u["loss_z"])
    net.zero_grad()
    loss.backward()
    bitwise["loss"] = _close("loss", loss, u["loss"], tight)
    for k, p in net.named_parameters():
        g = p.grad if p.grad is not None else torch.zeros_like(p)
        bitwise[f"loss_grad.{k}"] = _close(f"loss_grad.{k}", g, u["loss_grads"][k], tight)

    for name, r in u["increments"].items():
        x1, inc = s.increment(xs, r["t0"], r["t1"], u["xi"], r["potential"], r["final"])
        bitwise[f"inc_x1.{name}"] = _close(f"inc_x1.{name}", x1, r["x1"], tight)
        bitwise[f"inc.{name}"] = _close(f"inc.{name}", inc, r["inc"], tight)

    for pot, r in u["smc"].items():
        torch.manual_seed(sc["seed"])
        x, lw, lz, diag = s.smc(sc["n"], sc["steps"], sc["threshold"], sc["rejuv"], sc["leapfrog"], sc["step"], pot)
        assert (diag["resamples"], diag["ancestors"]) == (r["resamples"], r["ancestors"]), f"smc {pot}"
        assert diag["rejuv_acc"] == r["rejuv_acc"] or abs(diag["rejuv_acc"] - r["rejuv_acc"]) <= loose
        bitwise[f"smc_x.{pot}"] = _close(f"smc_x.{pot}", x, r["x"], loose)
        bitwise[f"smc_logw.{pot}"] = _close(f"smc_logw.{pot}", lw, r["logw"], loose)
        assert abs(lz - r["log_z"]) <= loose

    # seeded training + per-run-seeded evaluation
    r = ref["run"]
    cfg = phi4.Config(**ref["case"])
    sampler = phi4.build(cfg)
    hist = phi4.train(sampler, cfg, log=lambda m: None)
    ev = phi4.evaluate(sampler, cfg, log=lambda m: None)
    assert [h["buffer_size"] for h in hist] == r["buffer_size"]
    assert [h["resamples"] for h in hist] == r["resamples"]
    bitwise["train.losses"] = _close("train.losses", [h["loss"] for h in hist], r["losses"], loose)
    for k, v in r["state"].items():
        bitwise[f"train.state.{k}"] = _close(f"train.state.{k}", sampler.net.state_dict()[k], v, loose)
    for mode, runs in r["eval"].items():
        for i, q in enumerate(runs):
            e = ev[mode]["runs"][i]
            assert (e["resamples"], e["ancestors"]) == (q["resamples"], q["ancestors"]), f"{mode} {i}"
            for k in ("log_z", "p_pos", "abs_m", "m2", "m", "m4", "ess"):
                assert abs(e[k] - q[k]) <= loose, f"{mode} run {i} {k}: {e[k]} vs {q[k]}"
    torch.manual_seed(ref["final_smc_seed"])
    x, lw, lz, diag = sampler.smc(cfg.eval_n, cfg.eval_steps, cfg.smc_threshold, cfg.rejuv, cfg.leapfrog, cfg.step)
    assert diag["resamples"] == r["final"]["resamples"]
    bitwise["final_x"] = _close("final_x", x, r["final"]["x"], loose)
    bitwise["final_logw"] = _close("final_logw", lw, r["final"]["logw"], loose)
    assert abs(lz - r["final"]["log_z"]) <= loose

    not_bitwise = sorted(k for k, v in bitwise.items() if not v)
    print(f"bitwise identical: {sum(bitwise.values())}/{len(bitwise)}; within round-off only: {not_bitwise}")
