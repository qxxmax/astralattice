"""Tests for astralattice.u1 (CPU, fast).  Run with ``pytest tests/test_u1.py``."""

import math
import os

import numpy as np
import pytest
import torch

from astralattice import u1
from astralattice.smc import log_mean_exp

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "data", "production_reference_u1.pt")


def random_links(batch, length, seed=0, dtype=torch.float64, spread=1.5):
    g = torch.Generator().manual_seed(seed)
    return ((torch.rand(batch, 2, length, length, generator=g, dtype=torch.float64) * 2 - 1)
            * spread * math.pi).to(dtype)


def random_net(width=8, depth=2, cond_dim=1, seed=0):
    torch.manual_seed(seed)
    net = u1.EnergyPlaqNet(width, depth, cond_dim=cond_dim).double()
    with torch.no_grad():                       # the head is zero at initialisation; make the test non-trivial
        net.head.weight.normal_(0.0, 0.3)
        net.head.bias.normal_(0.0, 0.3)
    return net.eval()


# ------------------------------------------------------------------------------------------------------------
# lattice and theory
# ------------------------------------------------------------------------------------------------------------

def test_curl_t_is_adjoint_of_plaquette():
    x = random_links(3, 5)
    c = torch.randn(3, 1, 5, 5, dtype=torch.float64)
    lhs = (u1.plaquette(x) * c).sum()
    rhs = (x * u1.curl_t(c)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-10)


def test_force_is_gradient_of_log_density():
    theory = u1.U1(4, 1.3)
    x = random_links(3, 4).requires_grad_(True)
    (grad,) = torch.autograd.grad(-theory.action(x).sum(), x)
    assert torch.allclose(grad, theory.force(x.detach()), atol=1e-10)


def test_gauge_invariance_of_action_charge_and_wilson_loops():
    theory = u1.U1(6, 2.0)
    x = random_links(4, 6)
    alpha = torch.randn(4, 1, 6, 6, dtype=torch.float64) * 3
    y = u1.gauge_transform(x, alpha)
    assert torch.allclose(theory.action(x), theory.action(y), atol=1e-9)
    assert torch.allclose(theory.force(x), theory.force(y), atol=1e-9)
    assert torch.allclose(u1.topological_charge(x), u1.topological_charge(y), atol=1e-9)
    for R, w in u1.wilson_loops(x).items():
        assert torch.allclose(w, u1.wilson_loops(y)[R], atol=1e-9)


def test_charge_is_integer_and_wraps_invariant():
    x = random_links(16, 6, spread=3.0)
    q = u1.topological_charge(x)
    assert torch.allclose(q, torch.round(q), atol=1e-9)
    assert torch.equal(torch.round(q), torch.round(u1.topological_charge(u1.wrap(x))))


# ------------------------------------------------------------------------------------------------------------
# network and drift
# ------------------------------------------------------------------------------------------------------------

def test_energy_net_gauge_invariant_and_charge_conjugation_even():
    net = random_net()
    x = random_links(3, 6)
    alpha = torch.randn(3, 1, 6, 6, dtype=torch.float64)
    t = torch.full((3,), 0.4, dtype=torch.float64)
    P = u1.plaquette(x)
    e = net.energy_density(P, t, [0.2])
    assert e.abs().max() > 1e-3
    assert torch.allclose(e, net.energy_density(u1.plaquette(u1.gauge_transform(x, alpha)), t, [0.2]), atol=1e-10)
    assert torch.allclose(e, net.energy_density(-P, t, [0.2]), atol=1e-12)
    c = net.field(P, t, [0.2])
    assert torch.allclose(c, -net.field(-P, t, [0.2]), atol=1e-12)


def test_drift_gauge_invariant_and_untrained_drift_is_base():
    torch.manual_seed(0)
    net = u1.EnergyPlaqNet(8, 2, cond_dim=0).eval()
    theory = u1.U1(6, 3.0)
    s = u1.Sampler(theory, net)
    x = random_links(3, 6, dtype=torch.float32)
    alpha = torch.randn(3, 1, 6, 6)
    t = torch.tensor([0.3])
    assert torch.allclose(s.score(x, t), s.score(u1.gauge_transform(x, alpha), t), atol=1e-4)
    # zero head: the drift at t = 1 is the force
    assert torch.allclose(s.score(x, torch.tensor([1.0])), theory.force(x), atol=1e-5)
    # micro-batching gives the same numbers
    s.micro = 2
    assert torch.allclose(s.score(x, t), u1.Sampler(theory, net).score(x, t), atol=1e-6)


def test_load_pretrained_strict():
    for name in ("u1_bb_L8",):
        net, config = u1.load_pretrained(name)
        assert sum(p.numel() for p in net.parameters()) == 182081
        assert config["energy"] and config["width"] == 64 and config["depth"] == 4
        assert not net.training
        assert net.head.weight.abs().max() > 0


# ------------------------------------------------------------------------------------------------------------
# exact references
# ------------------------------------------------------------------------------------------------------------

def test_exact_u1_against_direct_integration_on_2x2():
    """On the torus the four unwrapped plaquette angles sum to zero and three of them are independent and uniform
    under the link measure, so Z / (2 pi)^8 = mean over (theta_1, theta_2, theta_3) of exp(beta sum_i cos theta_i)
    with theta_4 = -(theta_1 + theta_2 + theta_3); Q = sum_i wrap(theta_i) / 2 pi."""
    beta, n = 1.0, 64
    theta = -math.pi + (np.arange(n) + 0.5) * 2 * math.pi / n
    a, b, c = np.meshgrid(theta, theta, theta, indexing="ij")
    d = -(a + b + c)
    cos_sum = np.cos(a) + np.cos(b) + np.cos(c) + np.cos(d)
    w = np.exp(beta * cos_sum)
    wrap = lambda v: np.remainder(v + math.pi, 2 * math.pi) - math.pi
    q = np.round((wrap(a) + wrap(b) + wrap(c) + wrap(d)) / (2 * math.pi))
    exact = u1.exact_u1(2, beta)
    assert abs(8 * math.log(2 * math.pi) + math.log(w.mean()) - exact["log_z"]) < 1e-10
    assert abs((w * cos_sum).sum() / w.sum() / 4 - exact["plaq"]) < 1e-10
    assert abs((w * q ** 2).sum() / w.sum() - exact["q2"]) < 0.02
    assert abs((w * (q == 0)).sum() / w.sum() - exact["p_q"][0]) < 0.02
    assert abs(exact["chi_top"] - exact["q2"] / 4) < 1e-15


def test_exact_wilson_limits():
    for L, beta in ((4, 1.0), (8, 3.0)):
        assert abs(u1.exact_wilson(L, beta, 1) - u1.exact_u1(L, beta)["plaq"]) < 1e-10
        assert abs(u1.exact_wilson(L, beta, L * L) - 1.0) < 1e-10


# ------------------------------------------------------------------------------------------------------------
# path weights: E[w] = Z
# ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("smc_threshold", [0.0, 0.5])
def test_log_weights_unbiased_on_2x2(smc_threshold):
    torch.manual_seed(1)
    beta = 1.0
    net = u1.EnergyPlaqNet(8, 2, cond_dim=0)
    with torch.no_grad():
        net.head.weight.normal_(0.0, 0.05)
    net.eval()
    s = u1.Sampler(u1.U1(2, beta), net, rejuv_sweeps=1, rejuv_leapfrog=4, rejuv_step=0.3)
    estimates = []
    for _ in range(8):
        _, log_w = s.rollout(2048, 32, "cpu", smc_threshold=smc_threshold)
        assert torch.isfinite(log_w).all()
        estimates.append(float(log_mean_exp(log_w)))
    mean, se = np.mean(estimates), np.std(estimates, ddof=1) / math.sqrt(len(estimates))
    exact = u1.exact_u1(2, beta)["log_z"]
    assert abs(mean - exact) < max(5 * se, 0.01), (mean, se, exact)


# ------------------------------------------------------------------------------------------------------------
# agreement with the production code (reference file written by the original code)
# ------------------------------------------------------------------------------------------------------------

def close(a, b, exact=False, rtol=1e-12, atol=1e-12):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    if exact:
        assert torch.equal(a, b), f"max |diff| = {float((a.double() - b.double()).abs().max())}"
    else:
        assert torch.allclose(a.double(), b.double(), rtol=rtol, atol=atol), \
            f"max |diff| = {float((a.double() - b.double()).abs().max())}"


def make_sampler(net, length, beta, **options):
    return u1.Sampler(u1.U1(length, beta), net, sigma_max=2.0, rho=1.0, code=[(beta - 40.0) * 0.04], **options)


@pytest.mark.skipif(not os.path.exists(REFERENCE), reason="reference file of the original code missing")
def test_matches_production_code_u1():
    torch.set_default_dtype(torch.float32)
    ref = torch.load(REFERENCE, weights_only=False)
    x64 = ref["x64"]
    x32 = x64.float()

    # theory and exact references
    th, theory = ref["theory"], u1.U1(8, ref["theory"]["beta"])
    close(theory.action(x64), th["action64"], exact=True)
    close(theory.action(x32), th["action32"], exact=True)
    close(theory.force(x64), th["force64"], exact=True)
    close(theory.force(x32), th["force32"], exact=True)
    close(u1.plaquette(x64), th["plaquette"], exact=True)
    for R, w in u1.wilson_loops(x64, [1, 2, 3, 4]).items():
        close(w, th["wilson"][R], exact=True)
    for (L, beta), e in ref["exact"].items():
        mine = u1.exact_u1(L, beta)
        for key in ("log_z", "plaq", "q2"):
            assert mine[key] == pytest.approx(e[key], rel=1e-13, abs=1e-15)
        assert mine["p_q"].keys() == e["p_q"].keys()
        for q, p in e["p_q"].items():
            assert mine["p_q"][q] == pytest.approx(p, rel=1e-12, abs=1e-15)
    for (L, beta, area), value in ref["exact_wilson"].items():
        assert u1.exact_wilson(L, beta, area) == pytest.approx(value, rel=1e-13)

    # network, drift, potential with the u1_bb_L8 weights
    net, _ = u1.load_pretrained("u1_bb_L8")
    tvec = torch.linspace(0.05, 0.95, 4)
    for row in ref["net"]:
        t, beta = row["t"], row["beta"]
        s = make_sampler(net, 8, beta)
        P = u1.plaquette(x32)
        code = [(beta - 40.0) * 0.04]
        close(net.energy_density(P, torch.full((4,), t), code).detach(), row["energy"], exact=True)
        close(net.field(P, torch.full((4,), t), code), row["field"], exact=True)
        close(s.score(x32, torch.tensor([t])).detach(), row["score"], exact=True)
        close(s.score(x32, tvec).detach(), row["score_tvec"], exact=True)
        close(s.smc_potential(x64, t).detach(), row["smc_potential"], exact=True)
    s24 = make_sampler(net, 8, 24.0)
    torch.manual_seed(ref["loss"]["seed"])
    net.train()
    close(s24.loss(x32).detach(), ref["loss"]["value"], exact=True)
    net.eval()

    # one step of the path: uniform start, EM forward kernel, drift-free backward kernel
    one = ref["one_step"]
    torch.manual_seed(one["seed"])
    x, lw = s24.rollout(one["n"], 1, "cpu")
    close(x, one["x"], exact=True)
    close(lw, one["log_w"], exact=True)

    # HMC on the target and on exp(phi_t)
    h = ref["hmc"]
    torch.manual_seed(h["seed"])
    xh, acc = u1.HMC(u1.U1(8, h["beta"]), h["step"], h["leapfrog"]).sweep(x32)
    close(xh, h["x"], exact=True)
    assert acc == h["acc"]
    ph = ref["potential_hmc"]
    s24.rejuv_sweeps, s24.rejuv_leapfrog, s24.rejuv_step = ph["sweeps"], ph["leapfrog"], ph["step"]
    torch.manual_seed(ph["seed"])
    y, accs = s24.potential_hmc(x64, ph["t"])
    close(y.detach(), ph["x"], exact=True)
    assert accs == ph["acc"]

    # short training run
    tr = ref["train"]
    torch.manual_seed(tr["seed"])
    tnet = u1.EnergyPlaqNet(tr["width"], tr["depth"], cond_dim=1)
    tsamplers = {b: make_sampler(tnet, tr["length"], b) for b in tr["betas"]}
    a = tr["args"]
    history = u1.train(tsamplers, rounds=a["rounds"], gen_batch=a["gen_batch"], gen_steps=a["gen_steps"],
                       train_steps=a["train_steps"], batch=a["batch"], buffer=a["buffer"],
                       move_sweeps=a["move_sweeps"], hmc_step=a["hmc_step"], hmc_leapfrog=a["hmc_leapfrog"],
                       hmc_beta_ref=tr["hmc_beta_ref"], lr=a["lr"], chunk=a["chunk"], device="cpu",
                       log=lambda message: None)
    for key, value in tnet.state_dict().items():
        close(value, tr["state"][key], rtol=1e-6, atol=1e-7)
    for mine, theirs in zip(history, tr["history"]):
        for key in ("ess", "log_z", "distinct", "plaq", "q2", "hmc_acc", "loss"):
            assert mine[key] == pytest.approx(theirs[key], rel=1e-6, abs=1e-9), key

    # seeded SMC sampling runs
    for run in ref["runs"]:
        s = make_sampler(net, run["length"], run["beta"], state64=run["state64"],
                         resample_scheme=run["resample_scheme"], rejuv_sweeps=run["rejuv_sweeps"],
                         rejuv_leapfrog=run["rejuv_leapfrog"], rejuv_step=run["rejuv_step"], micro=run["micro"])
        torch.manual_seed(run["seed"])
        x, lw = s.rollout(run["n"], run["steps"], "cpu", smc_threshold=run["smc_threshold"])
        assert s.stats["resamples"] == run["resamples"] and run["resamples"] > 0
        assert s.stats["ancestors"] == run["ancestors"]
        assert s.stats["rejuv_acc"] == run["rejuv_acc"]
        # bitwise on the machine that wrote the reference; float32 states may differ by one rounding step on
        # other CPUs (different vector instructions), so their tolerance is at float32 level
        tol = 1e-12 if run["x"].dtype == torch.float64 else 1e-5
        close(x, run["x"], rtol=tol, atol=tol)
        close(lw, run["log_w"], rtol=tol, atol=max(tol, 1e-9))
