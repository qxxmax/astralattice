"""Fast CPU tests of the double-well toy (astralattice.double_well)."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from astralattice import double_well as dw  # noqa: E402

DT = torch.float64
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "production_reference_dw.pt")


def _sampler(target, width=16, depth=2, head=None, seed=0, sigma_max=1.5):
    torch.manual_seed(seed)
    net = dw.EnergyNet(target.dim, width, depth).to(DT)
    if head is not None:                     # nonzero head: E_theta != 0
        g = torch.Generator().manual_seed(seed + 100)
        with torch.no_grad():
            net.head.weight.copy_(head * torch.randn(net.head.weight.shape, generator=g, dtype=DT))
            net.head.bias.fill_(0.05)
    return dw.Sampler(target, net, sigma_max=sigma_max)


# ----------------------------------------------------------------------------------------------- exact reference

def test_exact_mode_weight_quadrature():
    """P(right) and log Z of the built-in quadrature agree with an independent log-space quadrature."""
    for a, b, h in ((0.5, 2.5, -0.3), (0.5, 1.5, 0.4), (2.0, 1.0, -1.0)):
        tg = dw.DoubleWell(a, b, h)
        x = torch.linspace(-12.0 * max(b, 1.0), 12.0 * max(b, 1.0), 2_000_001, dtype=DT)
        lp = -(a * (x ** 2 - b ** 2) ** 2 + h * x)
        dx = float(x[1] - x[0])
        lz = float(torch.logsumexp(lp, 0)) + math.log(dx)
        lr = float(torch.logsumexp(lp[x > 0], 0)) + math.log(dx)
        assert abs(tg.log_z1 - lz) < 1e-8
        assert abs(tg.p_right - math.exp(lr - lz)) < 1e-6   # the cut at x = 0 makes this sum O(dx) accurate
        assert (tg.p_right > 0.5) == (h < 0)
    assert abs(dw.DoubleWell(0.5, 2.5, 0.0).p_right - 0.5) < 1e-12
    tg = dw.DoubleWell(0.5, 2.5, -0.3, k=2, m=3)
    assert abs(tg.mode_probs().sum() - 1) < 1e-14
    assert abs(tg.exact()["log_z"] - (2 * tg.log_z1 + 1.5 * math.log(2 * math.pi))) < 1e-12


def test_exact_samples():
    """Inverse-CDF samples reproduce P(right)."""
    tg = dw.DoubleWell(0.5, 2.5, -0.3)
    np.random.seed(0)
    torch.manual_seed(0)
    x = tg.sample(200_000)
    p = float((x[:, 0] > 0).double().mean())
    assert abs(p - tg.p_right) < 5 * math.sqrt(tg.p_right * (1 - tg.p_right) / 200_000)


# ----------------------------------------------------------------------------------------------- exactness

@pytest.mark.parametrize("mode", ["is", "smc", "defensive"])
def test_unbiased_normalizer(mode):
    """E[Z_hat] = Z and the weighted P(right) is consistent with the exact value (untrained sampler; small random
    E_theta for the defensive mixture so that its two components differ)."""
    tg = dw.DoubleWell(0.5, 1.5, -0.3)
    s = _sampler(tg, head=0.1 if mode == "defensive" else None)   # defensive: learned drift != Gaussian drift
    ex = tg.exact()
    torch.manual_seed(1)
    zr, pr = [], []
    for _ in range(24):
        if mode == "defensive":
            x, lw, lz, _ = s.defensive_paths(2048, 32, 0.1)
        else:
            x, lw, lz, _ = s.smc(2048, 32, 0.5 if mode == "smc" else 0.0, 2)
        zr.append(math.exp(lz - ex["log_z"]))
        pr.append(dw.mode_stats(tg, x, torch.softmax(lw, 0))["p_right"])
    zr, pr = np.array(zr), np.array(pr)
    assert abs(zr.mean() - 1) < 4 * zr.std(ddof=1) / math.sqrt(len(zr)) + 1e-3
    assert abs(pr.mean() - ex["p_right"]) < 4 * pr.std(ddof=1) / math.sqrt(len(pr)) + 1e-3


def test_increment_matches_smc_without_resampling():
    """smc(threshold 0) log w = log w_0 + sum of single-step increments with the same noise."""
    tg = dw.DoubleWell(0.5, 1.5, -0.3)
    s = _sampler(tg, head=0.1)
    steps, n = 8, 64
    torch.manual_seed(3)
    x_ref, lw_ref, _, _ = s.smc(n, steps, 0.0, 0)
    torch.manual_seed(3)
    x = torch.randn(n, 2, dtype=DT) * math.sqrt(s.s0sq)
    with torch.no_grad():
        lw = s.log_density(x, 0.0) - s.log_q0(x)
        for j in range(steps):
            x, inc = s.increment(x, j / steps, (j + 1) / steps, torch.randn_like(x), final=(j + 1 == steps))
            lw = lw + inc
    torch.testing.assert_close(x, x_ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(lw, lw_ref, rtol=0, atol=1e-10)


# ----------------------------------------------------------------------------------------------- gradients

def _fd(f, x, eps=1e-6):
    g = torch.zeros_like(x)
    for i in range(x.shape[1]):
        e = torch.zeros_like(x)
        e[:, i] = eps
        g[:, i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def test_force_and_score_finite_differences():
    tg = dw.DoubleWell(0.5, 2.5, -0.3, k=2, m=1)
    torch.manual_seed(0)
    x = torch.randn(32, 3, dtype=DT) * 2
    torch.testing.assert_close(tg.force(x), -_fd(tg.action, x), rtol=1e-7, atol=1e-6)
    s = _sampler(tg, head=0.3)
    for t in (0.0, 0.4, 0.97):
        for learned in (True, False):
            with torch.no_grad():
                fd = _fd(lambda y: s.log_density(y, t, learned), x)
            torch.testing.assert_close(s.grad_log_density(x, t, learned=learned), fd, rtol=1e-6, atol=1e-7)


def test_loss_gradients_finite_differences():
    """Parameter gradients of the ASTRA loss and of the reverse-KL path objective (directional derivative)."""
    tg = dw.DoubleWell(0.5, 2.5, -0.3)
    s = _sampler(tg, head=0.3)
    gen = torch.Generator().manual_seed(7)
    x1 = torch.randn(64, 2, generator=gen, dtype=DT) * 2
    t = torch.rand(64, generator=gen, dtype=DT) * 0.999
    z = torch.randn(64, 2, generator=gen, dtype=DT)
    params = list(s.net.parameters())
    v = [torch.randn(p.shape, generator=gen, dtype=DT) for p in params]

    def astra():
        return dw.astra_loss(s, x1, tg.force(x1), t, z)

    def rkl():
        torch.manual_seed(11)
        return -s.path_log_weight(64, 8)[0].mean()

    for obj in (astra, rkl):
        grads = [torch.zeros_like(q) if g is None else g
                 for g, q in zip(torch.autograd.grad(obj(), params, allow_unused=True), params)]
        analytic = sum(float((g * d).sum()) for g, d in zip(grads, v))
        eps = 1e-6
        vals = []
        for sign in (1, -1):
            with torch.no_grad():
                for p, d in zip(params, v):
                    p.add_(sign * eps * d)
            vals.append(float(obj()))
            with torch.no_grad():
                for p, d in zip(params, v):
                    p.sub_(sign * eps * d)
        numeric = (vals[0] - vals[1]) / (2 * eps)
        assert abs(analytic - numeric) < 1e-5 * max(1.0, abs(numeric)), (obj.__name__, analytic, numeric)


def test_training_smoke():
    """Both objectives run end to end on a tiny configuration."""
    for obj in ("astra", "rkl"):
        cfg = dw.Config(objective=obj, width=16, depth=2, rounds=1, train_steps=2, batch=16, gen_batch=32,
                        gen_steps=8, train_path_steps=8, pretrain_steps=2, eval_steps=8, eval_n=32, eval_runs=2)
        _, res = dw.run(cfg, log=lambda m: None)
        assert len(res["history"]) == 2
        assert set(res["evaluation"]) == {"is", "smc_learned", "smc_base"}


# ----------------------------------------------------------------------------------------------- production match

def _close(name, clean, ref, atol):
    clean = torch.as_tensor(clean).detach()
    ref = torch.as_tensor(ref)
    diff = float((clean - ref).abs().max()) if clean.numel() else 0.0
    assert clean.shape == ref.shape, f"{name}: shape {tuple(clean.shape)} vs {tuple(ref.shape)}"
    assert diff <= atol, f"{name}: max |clean - production| = {diff:.3e} > {atol:.0e}"
    return diff == 0.0


def test_matches_production_code_dw():
    """The clean code reproduces the original production code on identical inputs and seeds (float64)."""
    if not os.path.exists(REF):
        pytest.skip("reference file of the original code missing")
    ref = torch.load(REF, weights_only=False)
    c, u = ref["case"], ref["units"]
    bitwise = {}
    tight, loose = 1e-12, 1e-9

    # target
    tg = dw.DoubleWell(c["a"], c["b"], c["h"], c["k"], c["m"])
    xs, ts = u["xs"], u["ts"]
    assert tg.log_z1 == u["log_z1"] and tg.p_right == u["p_pos"]
    bitwise["action"] = _close("action", tg.action(xs), u["action"], tight)
    bitwise["force"] = _close("force", tg.force(xs), u["force"], tight)

    # network: seeded init must be bitwise identical
    torch.manual_seed(1)
    net = dw.EnergyNet(2, c["width"], c["depth"]).to(DT)
    for k, v in u["init_state"].items():
        assert torch.equal(net.state_dict()[k], v), f"init {k}"
    net.load_state_dict(u["head_state"])
    bitwise["net_out"] = _close("net_out", net(xs, ts), u["net_out"], tight)

    s = dw.Sampler(tg, net, c["sigma_max"], c["u_max"], c["init_var"])
    bitwise["phi_learned"] = _close("phi_learned", s.log_density(xs, 0.3), u["phi_learned"], tight)
    bitwise["phi_base"] = _close("phi_base", s.log_density(xs, 0.3, learned=False), u["phi_base"], tight)
    bitwise["score_learned"] = _close("score_learned", s.grad_log_density(xs, 0.3), u["score_learned"], tight)
    bitwise["score_base"] = _close("score_base", s.grad_log_density(xs, 0.3, learned=False), u["score_base"], tight)

    loss = dw.astra_loss(s, xs, tg.force(xs), u["loss_t"], u["loss_z"])
    net.zero_grad()
    loss.backward()
    bitwise["loss"] = _close("loss", loss, u["loss"], tight)
    for k, p in net.named_parameters():
        bitwise[f"loss_grad.{k}"] = _close(f"loss_grad.{k}", p.grad if p.grad is not None else torch.zeros_like(p), u["loss_grads"][k], tight)

    for name, r in u["increments"].items():
        x1, inc = s.increment(xs, r["t0"], r["t1"], u["xi"], r["potential"], r["final"])
        bitwise[f"inc_x1.{name}"] = _close(f"inc_x1.{name}", x1, r["x1"], tight)
        bitwise[f"inc.{name}"] = _close(f"inc.{name}", inc, r["inc"], tight)

    torch.manual_seed(3)
    x, lw, lz, diag = s.defensive_paths(32, 8, 0.1)
    assert diag["base_paths"] == u["defensive"]["base_paths"]
    bitwise["defensive_x"] = _close("defensive_x", x, u["defensive"]["x"], tight)
    bitwise["defensive_logw"] = _close("defensive_logw", lw, u["defensive"]["logw"], loose)

    torch.manual_seed(4)
    lw, xe = s.path_log_weight(32, 8)
    net.zero_grad()
    (-lw.mean()).backward()
    bitwise["rkl_logw"] = _close("rkl_logw", lw, u["rkl_path"]["logw"], loose)
    bitwise["rkl_x"] = _close("rkl_x", xe, u["rkl_path"]["x"], tight)
    for k, p in net.named_parameters():
        bitwise[f"rkl_grad.{k}"] = _close(f"rkl_grad.{k}", p.grad if p.grad is not None else torch.zeros_like(p), u["rkl_path"]["grads"][k], loose)

    for pot, r in u["smc"].items():
        torch.manual_seed(5)
        x, lw, lz, diag = s.smc(64, 16, 0.5, 2, 10, 0.2, pot)
        assert (diag["resamples"], diag["ancestors"]) == (r["resamples"], r["ancestors"]), f"smc {pot}"
        bitwise[f"smc_x.{pot}"] = _close(f"smc_x.{pot}", x, r["x"], loose)
        bitwise[f"smc_logw.{pot}"] = _close(f"smc_logw.{pot}", lw, r["logw"], loose)
        assert abs(lz - r["log_z"]) <= loose

    # seeded training + evaluation runs
    for obj, r in ref["runs"].items():
        cfg = dw.Config(objective=obj, **{k: v for k, v in c.items()})
        sampler = dw.build(cfg)
        hist = dw.train(sampler, cfg, log=lambda m: None)
        ev = dw.evaluate(sampler, cfg, log=lambda m: None)
        bitwise[f"{obj}.losses"] = _close(f"{obj}.losses", [h["loss"] for h in hist], r["losses"], loose)
        for k, v in r["state"].items():
            bitwise[f"{obj}.state.{k}"] = _close(f"{obj}.state.{k}", sampler.net.state_dict()[k], v, loose)
        for mode, runs in r["eval"].items():
            for i, q in enumerate(runs):
                e = ev[mode]["runs"][i]
                assert (e["resamples"], e["ancestors"]) == (q["resamples"], q["ancestors"]), f"{obj} {mode} {i}"
                assert abs(e["log_z"] - q["log_z"]) <= loose and abs(e["p_right"] - q["p_right"]) <= loose
        torch.manual_seed(ref["final_smc_seed"])
        x, lw, lz, diag = sampler.smc(cfg.eval_n, cfg.eval_steps, cfg.smc_threshold, cfg.rejuv, cfg.leapfrog,
                                      cfg.step)
        assert diag["resamples"] == r["final"]["resamples"]
        bitwise[f"{obj}.final_x"] = _close(f"{obj}.final_x", x, r["final"]["x"], loose)
        bitwise[f"{obj}.final_logw"] = _close(f"{obj}.final_logw", lw, r["final"]["logw"], loose)
        assert abs(lz - r["final"]["log_z"]) <= loose

    not_bitwise = sorted(k for k, v in bitwise.items() if not v)
    print(f"bitwise identical: {sum(bitwise.values())}/{len(bitwise)}; within round-off only: {not_bitwise}")
