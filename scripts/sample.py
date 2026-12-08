#!/usr/bin/env python
"""Sampling runs with trained networks.  ``python scripts/sample.py {u1,su3,phi4} [options]``; the defaults are paper runs.

  u1    2d U(1), L = 16, beta = 24 with weights/u1_bb_L8 (N = 1024, T = 4096), against exact values
  phi4  2d phi^4, L = 32 with weights/phi4_L8_k<kappa>_h<h> (N = 1024, T = 1024, 10 runs)
  su3   2d SU(3), L = 32, beta = 12 with weights/su3_2d_L8 (N = 256, T = 1024), Wilson loops against exact values
"""
import argparse
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from astralattice.u1 import U1, Sampler, beta_code, evaluate, load_pretrained, wrap  # noqa: E402
from astralattice import phi4, su3  # noqa: E402
from astralattice.exact import exact_2d  # noqa: E402
from astralattice.smc import ess, log_mean_exp  # noqa: E402

U1_DOC = """Sampling run of 2d U(1) with a trained ASTRA network (SMC with HMC moves), checked against exact values.

The defaults are the paper's run at L = 16, beta = 24 with the network trained at L = 8 (N = 1024 particles,
T = 4096 steps, resampling at ESS < 0.5, 4 HMC sweeps of 15 leapfrog steps after each resampling).
Writes ``<out-dir>/result.json`` and, with ``--save-configs``, the final links and log weights.
"""

SU3_DOC = """Sampling run of 2d SU(3) with the trained ASTRA network (SMC with HMC moves), checked against exact values.

The defaults are the paper's run at L = 32, beta = 12 with the network trained at L = 8: N = 256 particles,
T = 1024 steps, resampling at ESS/N < 0.5, then 4 HMC sweeps of 10 leapfrog steps on the intermediate density.
The HMC step (0.3 / sqrt(beta_eff) at start) is adapted towards acceptance 0.9 in one pilot run that is not
counted; the counted runs use the pilot's step as a fixed function of t.  Seeds are those of the original runs.
Writes ``<out-dir>/result.json`` (per-run log Z, ESS, weighted Wilson loops up to 4x4, Polyakov |l|^2, exact values).
"""


def u1_sample(argv=None) -> None:
    p = argparse.ArgumentParser(description=U1_DOC.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=U1_DOC)
    p.add_argument("--model", default="u1_bb_L8", help="name in weights/ or a directory with net.pt, result.json")
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--beta", type=float, default=24.0)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=1024, help="particles per independent SMC run")
    p.add_argument("--smc-threshold", type=float, default=0.5, help="resample when ESS/N < this (0: plain IS)")
    p.add_argument("--resample-scheme", choices=("systematic", "multinomial"), default="systematic")
    p.add_argument("--rejuv-sweeps", type=int, default=4)
    p.add_argument("--rejuv-leapfrog", type=int, default=15)
    p.add_argument("--rejuv-step", type=float, default=0.170)
    p.add_argument("--state64", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--micro", type=int, default=256, help="micro-batch size of network evaluations (0: off)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="evaluate the network through torch.compile")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="out/u1_L16_b24_s0")
    p.add_argument("--save-configs", action="store_true")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    log_file = open(os.path.join(args.out_dir, "log.txt"), "a")

    def log(message: str) -> None:
        line = f"{time.strftime('%F %T')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    net, config = load_pretrained(args.model, device, compile=args.compile)
    sampler = Sampler(U1(args.length, args.beta), net, sigma_max=config["sigma_max"], rho=config["rho"],
                      code=beta_code(args.beta, config), state64=args.state64,
                      resample_scheme=args.resample_scheme, rejuv_sweeps=args.rejuv_sweeps,
                      rejuv_leapfrog=args.rejuv_leapfrog, rejuv_step=args.rejuv_step,
                      micro=args.micro or None).to(device)
    log(f"model {args.model} L={args.length} beta={args.beta} T={args.steps} N={args.samples}")
    row, x, log_w = evaluate(sampler, args.samples, args.steps, device, chunk=args.chunk,
                             smc_threshold=args.smc_threshold, log=log)
    with open(os.path.join(args.out_dir, "result.json"), "w") as handle:
        json.dump({"config": vars(args), "model_config": config, "evaluation": row}, handle, indent=1)
    if args.save_configs:
        torch.save({"x": wrap(x).float().cpu(), "log_w": log_w.cpu()}, os.path.join(args.out_dir, "configs.pt"))
    log("DONE")


def seeds(seed: int, steps: int, eps: float, n: int, threshold: float, sweeps: int, freeze: bool):
    """(pilot seed, seed of run r) as in the original runs; the salt string is kept verbatim for that reason."""
    tag = (f"T{steps}_eps{float(eps)}_N{n}_smc{float(threshold)}_rj{sweeps}_systematic"
           + ("_frz" if freeze else "") + "_v7")
    salt = zlib.crc32(tag.encode()) % 100003
    return (seed * 1000003 + 999983 + steps + 13 * salt,
            lambda r: seed * 1000003 + 7919 * r + steps + 13 * salt)


def su3_sample(argv=None) -> None:
    p = argparse.ArgumentParser(description=SU3_DOC.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SU3_DOC)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--beta", type=float, default=12.0)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--particles", type=int, default=256, help="particles per independent run")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--eps", type=float, default=1.0, help="0: probability flow, 1: reverse SDE")
    p.add_argument("--smc-threshold", type=float, default=0.5, help="resample when ESS/N < this (0: plain IS)")
    p.add_argument("--rejuv-sweeps", type=int, default=4)
    p.add_argument("--rejuv-leapfrog", type=int, default=10)
    p.add_argument("--rejuv-step", type=float, default=0.3, help="HMC step x beta_eff^(-1/2)")
    p.add_argument("--rejuv-target-acc", type=float, default=0.9)
    p.add_argument("--rejuv-freeze", action=argparse.BooleanOptionalAction, default=True,
                   help="adapt the HMC step in a pilot run and freeze it as a function of t")
    p.add_argument("--micro", type=int, default=32, help="network evaluations in slices of this size (0: off)")
    p.add_argument("--weights", default=su3.WEIGHTS)
    p.add_argument("--exact", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="out/su3_L32b12")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    log_file = open(os.path.join(args.out_dir, "log.txt"), "a")

    def log(message: str) -> None:
        line = f"{time.strftime('%F %T')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log("args " + json.dumps(vars(args)))
    net = su3.load_pretrained(device, args.weights)
    sampler = su3.make_sampler(net, args.length, args.beta, smc_threshold=args.smc_threshold,
                               rejuv_sweeps=args.rejuv_sweeps, rejuv_leapfrog=args.rejuv_leapfrog,
                               rejuv_step=args.rejuv_step, rejuv_target=args.rejuv_target_acc, micro=args.micro)
    freeze = (args.rejuv_freeze and args.smc_threshold > 0 and args.rejuv_sweeps > 0
              and args.rejuv_target_acc > 0)
    pilot_seed, run_seed = seeds(args.seed, args.steps, args.eps, args.particles, args.smc_threshold,
                                 args.rejuv_sweeps, freeze)
    result = {"config": vars(args), "runs": []}
    if freeze:
        torch.manual_seed(pilot_seed)
        result["rejuv_schedule"] = sampler.pilot_schedule(args.particles, args.steps, args.eps, device)
        sampler.rejuv_schedule = result["rejuv_schedule"]
        log("pilot (not counted): " + " ".join(f"{t:.3f}:{s:.3f}" for t, s in result["rejuv_schedule"]))
    sites = sampler.theory.sites
    for r in range(args.runs):
        torch.manual_seed(run_seed(r))
        started = time.time()
        U, lw = sampler.rollout(args.particles, args.steps, args.eps, device)
        fin = lw[torch.isfinite(lw)]
        st = sampler.stats
        acc = [a for *_, a in sampler.rejuv_log]
        run = {"run": r, "log_z": float(log_mean_exp(lw)), "ess": float(ess(lw)),
               "c_is": float(fin.var() / sites) if fin.numel() > 1 else float("nan"), "c_trace": st["c_trace"],
               "resamples": st["resamples"], "ancestors": st["ancestors"],
               "rejuv_acc": float(np.mean(acc)) if acc else None, "unitarity": st["unitarity"],
               **su3.weighted_observables(U, lw), "seconds": time.time() - started}
        result["runs"].append(run)
        log(f"run {r}: logZ={run['log_z']:.4f} ess={run['ess']:.4f} c_trace={run['c_trace']:.5f} "
            f"res={run['resamples']} anc={run['ancestors']} acc={run['rejuv_acc']} plaq={run['plaq']:.5f} "
            f"w12={run['w12']:.5f} w44={run['w44']:.6f} |l|^2={run['abs_l2']:.5f} ({run['seconds']:.0f}s)")
    keys = [k for k in result["runs"][0] if k not in ("run", "seconds") and result["runs"][0][k] is not None]
    summary = {}
    for k in keys:
        x = np.array([q[k] for q in result["runs"]], dtype=float)
        summary[k] = {"mean": float(x.mean()),
                      "se": float(x.std(ddof=1) / math.sqrt(x.size)) if x.size > 1 else float("nan")}
    result["summary"] = summary
    if args.exact:
        ex = exact_2d(3, args.length, args.beta, rmax=24)
        ref = {"log_z": ex["log_z"], "plaq": ex["plaq"], "w12": ex["W_area"][2], "abs_l2": ex["abs_l2"],
               **{f"w{a}{b}": ex["W_area"][a * b] for a, b in su3.LOOPS_2D}}
        result["exact"] = ref
        for k, v in ref.items():
            s = summary[k]
            pull = (s["mean"] - v) / s["se"] if np.isfinite(s["se"]) and s["se"] > 0 else float("nan")
            log(f"{k}: {s['mean']:.6f} +- {s['se']:.6f}  exact {v:.6f}  pull {pull:+.2f}")
    with open(os.path.join(args.out_dir, "result.json"), "w") as handle:
        json.dump(result, handle, indent=1)
    log("DONE")


THEORIES = {"u1": u1_sample, "su3": su3_sample, "phi4": phi4.sample_main}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in THEORIES:
        raise SystemExit(__doc__ + "\nusage: " + os.path.basename(sys.argv[0]) + " {" + ",".join(THEORIES) + "} [options]  (--help per theory)")
    THEORIES[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
