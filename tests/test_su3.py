"""Fast CPU tests of the 2d SU(3) code (astralattice.su3, astralattice.exact)."""

import json
import math
import os

import numpy as np
import pytest
import torch

from astralattice import su3
from astralattice.exact import exact_2d

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "exact")
REFERENCE = os.path.join(HERE, "data", "production_reference_su3.pt")


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(1)


def _adjoint(omega, eta):
    """Components of ``omega X(eta) omega^dag`` (gauge rotation of a tangent vector at a link's base site)."""
    rot = omega[:, None] @ su3.to_matrix(eta, torch.complex128) @ su3.dagger(omega[:, None])
    return -2 * torch.einsum("aij,...ji->...a", su3.T_GEN.to(torch.complex128), rot).real


def test_group_utilities():
    torch.manual_seed(0)
    U = su3.haar_su3((64,), dtype=torch.complex128)
    eye = torch.eye(3, dtype=U.dtype)
    assert (su3.dagger(U) @ U - eye).abs().max() < 1e-12
    assert (torch.linalg.det(U) - 1).abs().max() < 1e-12
    eta = 2.5 * torch.randn(64, 8, dtype=torch.float64)
    E = su3.expm(eta, torch.complex128)
    assert (E - torch.linalg.matrix_exp(su3.to_matrix(eta, torch.complex128))).abs().max() < 1e-11
    assert (torch.linalg.det(E) - 1).abs().max() < 1e-12
    H = -1j * su3.to_matrix(eta, torch.complex128)
    lam, V = su3.eigh3(H)
    assert (V @ torch.diag_embed(lam.to(H.dtype)) @ su3.dagger(V) - H).abs().max() < 1e-12
    assert (su3.reunitarise(U + 1e-4 * torch.randn_like(U)) - U).abs().max() < 1e-3


def test_kernel_fast_equals_exact():
    torch.manual_seed(1)
    eta = 1.5 * torch.randn(4, 2, 3, 3, 8, dtype=torch.float64)
    mean = 0.3 * torch.randn_like(eta)
    phi, V = su3.eig_eta(eta)
    for var in (0.01, 0.3, 2.0):
        a = su3.log_kernel(phi, V, mean, var)
        b = su3.log_kernel_exact(phi, V, mean, var)
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-9)


def test_action_force_gauge():
    torch.manual_seed(2)
    th = su3.WilsonSU3(2, 3, 2.3)
    U = su3.haar_su3((2, 2, 3, 3), dtype=torch.complex128)
    omega = su3.haar_su3((2, 3, 3), dtype=torch.complex128)
    G = su3.gauge_transform(U, omega)
    assert torch.allclose(th.action(U), th.action(G), rtol=0, atol=1e-10)
    assert torch.allclose(_adjoint(omega, th.force(U)), th.force(G), atol=1e-10)
    eta = torch.zeros(*U.shape[:-2], 8, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(-th.action(torch.linalg.matrix_exp(su3.to_matrix(eta, U.dtype)) @ U).sum(), eta)
    assert (grad - th.force(U)).abs().max() < 1e-9


def test_network_gauge_invariance():
    net = su3.load_pretrained("cpu")
    torch.manual_seed(3)
    U = su3.haar_su3((2, 2, 4, 4), dtype=torch.complex128)
    omega = su3.haar_su3((2, 4, 4), dtype=torch.complex128)
    G = su3.gauge_transform(U, omega)
    s = su3.make_sampler(net, 4, 12.0)
    t = torch.full((2,), 0.6)
    with torch.no_grad():
        e_u = net.energy(su3.rich_features(U), t, s.code)
        e_g = net.energy(su3.rich_features(G), t, s.code)
        p_u, p_g = s.potential(U.to(torch.complex64), 0.6), s.potential(G.to(torch.complex64), 0.6)
    assert torch.allclose(e_u, e_g, rtol=1e-4, atol=1e-3)
    assert torch.allclose(p_u, p_g, rtol=1e-5, atol=1e-3)
    tt = torch.full((1,), 0.6)
    s_u = s.score(U.to(torch.complex64), tt).double()
    s_g = s.score(G.to(torch.complex64), tt).double()
    assert (_adjoint(omega, s_u) - s_g).abs().max() < 1e-3 * s_g.abs().max()


def test_step_keeps_links_special_unitary():
    net = su3.load_pretrained("cpu")
    s = su3.make_sampler(net, 4, 12.0)
    torch.manual_seed(4)
    U = su3.haar_su3((3, 2, 4, 4))
    sc = s.score(U, torch.zeros(1))
    V, _, inc = s.step(U, sc, 0.0, 1.0 / 16)
    eye = torch.eye(3, dtype=V.dtype)
    assert (su3.dagger(V) @ V - eye).abs().max() < 1e-5
    assert (torch.linalg.det(V.to(torch.complex128)) - 1).abs().max() < 1e-5
    assert torch.isfinite(inc).all()


def test_exact_wilson_loops():
    with open(os.path.join(DATA, "su3_2d_L16.json")) as handle:
        table = {r["beta"]: r for r in json.load(handle)}
    ref = table[12.0]
    ex = exact_2d(3, 16, 12.0, rmax=ref["rmax"])
    for a, w in ref["W_area"].items():
        assert math.isclose(ex["W_area"][int(a)], w, rel_tol=1e-10, abs_tol=1e-300)
    assert math.isclose(ex["plaq"], ref["plaq"], rel_tol=1e-10)
    assert math.isclose(ex["abs_l2"], ref["abs_l2"], rel_tol=1e-10)
    with open(os.path.join(DATA, "su2_2d_L16.json")) as handle:
        ref2 = json.load(handle)[0]
    ex2 = exact_2d(2, 16, ref2["beta"], rmax=ref2["rmax"])
    assert math.isclose(ex2["plaq"], ref2["plaq"], rel_tol=1e-10)


def test_load_pretrained_strict():
    net = su3.load_pretrained("cpu")
    state = torch.load(su3.WEIGHTS, map_location="cpu")
    net.load_state_dict(state, strict=True)
    assert net.in_ch == 7 and net.cond_dim == 1
    assert sum(p.numel() for p in net.parameters()) == 132353


# ----------------------------------------------------------------------------
# clean code vs production code on identical inputs
# ----------------------------------------------------------------------------


def _close(a, b, rtol, atol, what):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    assert a.shape == b.shape, what
    torch.testing.assert_close(a, b, rtol=rtol, atol=atol, msg=lambda m: f"{what}: {m}")


def _sampler(net, length, beta, **options):
    return su3.make_sampler(net, length, beta, **options)


@pytest.mark.skipif(not os.path.exists(REFERENCE), reason="reference file of the original code missing")
def test_matches_production_code_su3():
    ref = torch.load(REFERENCE, weights_only=False)
    F32, F64 = dict(rtol=1e-6, atol=1e-6), dict(rtol=1e-12, atol=1e-10)
    U, U64 = ref["U"], ref["U64"]
    th = su3.WilsonSU3(2, 4, 12.0)
    _close(th.action(U), ref["action"], **F64, what="action")
    _close(th.force(U), ref["force"], **F32, what="force")
    _close(th.action(U64), ref["action64"], **F64, what="action64")
    _close(th.force(U64), ref["force64"], **F64, what="force64")
    _close(su3.wilson_sum(U), ref["wilson_sum"], **F64, what="wilson_sum")
    _close(su3.rich_features(U), ref["features"], **F32, what="features")
    obs = su3.observables64(U)
    assert set(obs) == set(ref["observables64"])
    for k, v in ref["observables64"].items():
        _close(obs[k], v, **F64, what=f"observable {k}")

    k = ref["kernel"]
    phi, V = su3.eig_eta(k["eta"])
    _close(su3.log_kernel(phi, V, k["mean"], k["var"]), k["fast"], **F64, what="kernel")
    _close(su3.log_kernel_exact(phi, V, k["mean"], k["var"]), k["exact"], **F64, what="exact kernel")
    _close(su3.log_kernel(phi, V, k["mean"], 0.05), k["fast_small_var"], **F64, what="kernel small var")
    _close(su3.expm(k["eta"], torch.complex128), k["expm"], **F64, what="expm")

    net = su3.load_pretrained("cpu")
    with torch.no_grad():
        for row in ref["net"]:
            t, beta = row["t"], row["beta"]
            s = _sampler(net, 4, beta)
            tt = torch.full((1,), t)
            _close(net.energy(su3.rich_features(U), tt.expand(3).float(), s.code), row["energy"], **F32,
                   what=f"energy t={t} beta={beta}")
            _close(s.score(U, tt), row["score"], **F32, what=f"drift t={t} beta={beta}")
            _close(s.potential(U, t), row["potential"], **F64, what=f"potential t={t} beta={beta}")
            _close(s.base_coeff(tt), row["base_coeff"], **F32, what=f"c(t) t={t} beta={beta}")

    st = ref["step"]
    s = _sampler(net, 4, 12.0)
    Vn, s1, inc = s.step(U, st["s0"], st["t0"], st["t1"], st["eps"], noise=st["noise"])
    _close(Vn, st["V"], **F32, what="step links")
    _close(s1, st["s1"], **F32, what="step drift")
    _close(inc, st["inc"], rtol=1e-9, atol=1e-6, what="log-weight increment")

    h = ref["hmc"]
    torch.manual_seed(h["seed"])
    U2, acc = su3.HMC(su3.WilsonSU3(2, 4, h["beta"]), h["step"], h["leapfrog"]).sweep(U)
    _close(U2, h["U"], **F32, what="HMC sweep")
    assert acc == h["acc"]

    r = ref["rejuv"]
    s = _sampler(net, 4, 12.0, **ref["smc"])
    torch.manual_seed(r["seed"])
    Ur = s.rejuvenate(U, r["t"])
    _close(Ur, r["U"], **F32, what="rejuvenation")
    assert math.isclose(s.rejuv_cur, r["step_end"], rel_tol=1e-12)
    assert np.allclose(s.rejuv_log, r["log"], rtol=1e-12)

    lo = ref["loss"]
    net_l = su3.load_pretrained("cpu")
    s = _sampler(net_l, 4, lo["beta"])
    net_l.train()
    torch.manual_seed(lo["seed"])
    loss = s.loss(U)
    loss.backward()
    _close(loss.detach(), lo["value"], rtol=1e-5, atol=1e-6, what="loss")
    for name, p in net_l.named_parameters():
        _close(p.grad if p.grad is not None else torch.zeros_like(p), lo["grad"][name], rtol=1e-4, atol=1e-6, what=f"grad {name}")

    tr = ref["train"]
    net_t = su3.load_pretrained("cpu")
    samplers = {b: _sampler(net_t, tr["length"], b) for b in tr["betas"]}
    torch.manual_seed(tr["seed"])
    su3.train(samplers, rounds=tr["rounds"], gen_batch=tr["gen_batch"], gen_steps=tr["gen_steps"], eps=tr["eps"],
              chunk=tr["chunk"], move_sweeps=tr["move_sweeps"], hmc_step=tr["hmc_step"],
              hmc_leapfrog=tr["hmc_leapfrog"], buffer=tr["buffer"], train_steps=tr["train_steps"],
              batch=tr["batch"], lr=tr["lr"], log=lambda msg: None)
    for name, v in net_t.state_dict().items():
        _close(v, ref["trained"][name], rtol=1e-4, atol=1e-6, what=f"trained {name}")

    run = ref["run"]
    s = _sampler(net, run["length"], run["beta"], micro=run["micro"], **ref["smc"])
    torch.manual_seed(run["seed_pilot"])
    schedule = s.pilot_schedule(run["n"], run["steps"], run["eps"])
    p = ref["pilot"]
    assert np.allclose(schedule, p["schedule"], rtol=1e-12)
    assert s.stats["resamples"] == p["resamples"]
    s.rejuv_schedule = schedule
    torch.manual_seed(run["seed_frozen"])
    Uf, lwf = s.rollout(run["n"], run["steps"], run["eps"])
    f = ref["frozen"]
    assert s.stats["resamples"] == f["resamples"] and f["resamples"] > 0
    assert torch.equal(s.stats["ancestor"], f["ancestor"])
    assert np.allclose(s.rejuv_log, f["log"], rtol=1e-12, equal_nan=True)
    _close(Uf, f["U"], **F32, what="frozen run links")
    _close(lwf, f["log_w"], rtol=1e-9, atol=1e-6, what="frozen run log weights")
    assert math.isclose(s.stats["c_trace"], f["c_trace"], rel_tol=1e-9)
    obs = su3.observables64(Uf)
    for k, v in f["observables"].items():
        _close(obs[k], v, rtol=1e-9, atol=1e-9, what=f"frozen run {k}")
    s.rejuv_schedule, s.smc_threshold = None, 0.0
    torch.manual_seed(run["seed_is"])
    Ui, lwi = s.rollout(run["n"], run["is_steps"], run["eps"])
    _close(Ui, ref["is"]["U"], **F32, what="IS run links")
    _close(lwi, ref["is"]["log_w"], rtol=1e-9, atol=1e-6, what="IS run log weights")
