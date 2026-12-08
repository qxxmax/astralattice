#!/usr/bin/env python
"""Training.  ``python scripts/train.py {u1,su3,phi4,dw} [options]``; the defaults reproduce the paper.

  u1    beta-conditioned 2d U(1) network (recipe of weights/u1_bb_L8)
  su3   beta-conditioned 2d SU(3) network (recipe of weights/su3_2d_L8)
  phi4  2d phi^4 at fixed kappa, h (models of weights/phi4_L8_*)
  dw    double well: ASTRA or reverse-KL training from a one-well start, then evaluation
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from astralattice.u1 import U1, EnergyPlaqNet, Sampler, evaluate, train  # noqa: E402
from astralattice import phi4, su3  # noqa: E402
from astralattice.double_well import Config, run  # noqa: E402

U1_DOC = """Train the beta-conditioned ASTRA network for 2d U(1) and evaluate it at the training couplings.

The defaults are the recipe of ``weights/u1_bb_L8`` (L = 8, beta in {6, 13.5, 24, 37.5, 54, 96}, 150 rounds).
Writes ``<out-dir>/net.pt`` (state dict) and ``<out-dir>/result.json`` (configuration, history, evaluation).
"""

SU3_DOC = """Train the 2d SU(3) ASTRA energy network (defaults: the released weights/su3_2d_L8 network).

One beta-conditioned network for beta in {6, 8, ..., 16} at L = 8 (code (beta - 11) * 0.2), 40 rounds.  Each round
and beta: 256 configurations from a pure importance-sampling run (128 steps), resampled by their path weights and
moved by 8 HMC sweeps of the Wilson action, fill a buffer; then 200 Adam steps of the score regression on batches
of 32.  Writes ``<out-dir>/net.pt`` (state dict), ``config.json`` and ``log.txt``.
"""

DW_DOC = """Double-well lost-mode recovery: ASTRA vs reverse-KL path training.

The defaults reproduce the paper run (a = 0.5, b = 2.5, h = -0.3, one well coordinate and one Gaussian spectator,
pretraining on the right well only, 20 rounds, 16 evaluation runs of 1024 particles):

    python scripts/train.py dw --objective astra --seed 0 --out-dir out/dw_astra_s0
    python scripts/train.py dw --objective rkl   --seed 0 --out-dir out/dw_rkl_s0

Writes config.json, log.txt, net.pt and result.json (exact reference, per-round history, evaluation runs).
"""


def u1_train(argv=None) -> None:
    p = argparse.ArgumentParser(description=U1_DOC.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=U1_DOC)
    p.add_argument("--length", type=int, default=8)
    p.add_argument("--betas", type=float, nargs="+", default=[6.0, 13.5, 24.0, 37.5, 54.0, 96.0])
    p.add_argument("--eval-betas", type=float, nargs="+", default=None, help="default: the training betas")
    p.add_argument("--beta-centre", type=float, default=40.0)
    p.add_argument("--beta-scale", type=float, default=0.04)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--gen-batch", type=int, default=1024)
    p.add_argument("--gen-steps", type=int, default=512)
    p.add_argument("--train-steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--buffer", type=int, default=32768)
    p.add_argument("--move-sweeps", type=int, default=8)
    p.add_argument("--hmc-step", type=float, default=0.1)
    p.add_argument("--hmc-leapfrog", type=int, default=10)
    p.add_argument("--hmc-beta-ref", type=float, default=10.0,
                   help="buffer HMC step = hmc_step sqrt(ref / beta) (0: fixed step)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--eval-steps", type=int, nargs="+", default=[4096])
    p.add_argument("--eval-samples", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="out/train_u1")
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

    eval_betas = args.eval_betas or args.betas
    cond_dim = int(len(args.betas) > 1)
    net = EnergyPlaqNet(args.width, args.depth, cond_dim=cond_dim).to(device)
    samplers = {}
    for beta in dict.fromkeys(args.betas + eval_betas):
        code = [(beta - args.beta_centre) * args.beta_scale] if cond_dim else None
        samplers[beta] = Sampler(U1(args.length, beta), net, sigma_max=args.sigma_max, rho=args.rho,
                                 code=code).to(device)
    log(f"params={sum(q.numel() for q in net.parameters())}")
    history = train({b: samplers[b] for b in args.betas}, rounds=args.rounds, gen_batch=args.gen_batch,
                    gen_steps=args.gen_steps, train_steps=args.train_steps, batch=args.batch, buffer=args.buffer,
                    move_sweeps=args.move_sweeps, hmc_step=args.hmc_step, hmc_leapfrog=args.hmc_leapfrog,
                    hmc_beta_ref=args.hmc_beta_ref or None, lr=args.lr, chunk=args.chunk, device=device, log=log)
    torch.save(net.state_dict(), os.path.join(args.out_dir, "net.pt"))
    config = dict(vars(args), eval_betas=eval_betas)
    result = {"config": config, "history": history, "per_beta": {}}
    for beta in eval_betas:
        rows = [evaluate(samplers[beta], args.eval_samples, steps, device, chunk=args.chunk, log=log)[0]
                for steps in args.eval_steps]
        result["per_beta"][str(beta)] = {"held_out": beta not in args.betas, "evaluation": rows}
        with open(os.path.join(args.out_dir, "result.json"), "w") as handle:
            json.dump(result, handle, indent=1)
    log("DONE")


def su3_train(argv=None) -> None:
    p = argparse.ArgumentParser(description=SU3_DOC.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SU3_DOC)
    p.add_argument("--length", type=int, default=8)
    p.add_argument("--betas", type=float, nargs="+", default=[6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
    p.add_argument("--beta-centre", type=float, default=su3.BETA_CENTRE)
    p.add_argument("--beta-scale", type=float, default=su3.BETA_SCALE)
    p.add_argument("--sigma-max", type=float, default=3.0)
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--gen-batch", type=int, default=256)
    p.add_argument("--gen-steps", type=int, default=128)
    p.add_argument("--eps", type=float, default=1.0)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--move-sweeps", type=int, default=8)
    p.add_argument("--hmc-step", type=float, default=0.1)
    p.add_argument("--hmc-leapfrog", type=int, default=10)
    p.add_argument("--buffer", type=int, default=16384)
    p.add_argument("--train-steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--micro", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="out/su3_2d_L8")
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

    log("args " + json.dumps(vars(args)))
    with open(os.path.join(args.out_dir, "config.json"), "w") as handle:
        json.dump(vars(args), handle, indent=1)
    cond_dim = int(len(args.betas) > 1)
    net = su3.RichEnergyNet(2, args.width, args.depth, cond_dim=cond_dim).to(device)
    samplers = {}
    for beta in args.betas:
        code = su3.beta_code(beta, args.beta_centre, args.beta_scale) if cond_dim else None
        samplers[beta] = su3.SU3Sampler(su3.WilsonSU3(2, args.length, beta), net, code=code,
                                        sigma_max=args.sigma_max, rho=args.rho, smc_threshold=0.0, micro=args.micro)
    log(f"params={sum(q.numel() for q in net.parameters())}")
    path = os.path.join(args.out_dir, "net.pt")
    su3.train(samplers, rounds=args.rounds, gen_batch=args.gen_batch, gen_steps=args.gen_steps, eps=args.eps,
              chunk=args.chunk, move_sweeps=args.move_sweeps, hmc_step=args.hmc_step, hmc_leapfrog=args.hmc_leapfrog,
              buffer=args.buffer, train_steps=args.train_steps, batch=args.batch, lr=args.lr, device=device, log=log,
              save=lambda r: torch.save(net.state_dict(), path))
    torch.save(net.state_dict(), path)
    log("DONE")


HELP = {
    "a": "barrier scale a in a (x^2 - b^2)^2 + h x",
    "b": "well positions +-b",
    "h": "tilt h (h < 0 favours the right well)",
    "k": "number of double-well coordinates (2^k modes)",
    "m": "number of Gaussian spectator coordinates",
    "objective": "astra: target-score regression on corrected self-generated samples; rkl: reverse KL of paths",
    "sigma_max": "noise scale at t = 0",
    "u_max": "drift taming scale (per component and step)",
    "init_var": "variance v0 added to sigma_t^2 in the Gaussian intermediate term",
    "train_path_steps": "rkl: SDE steps of a training path",
    "gen_batch": "astra: paths generated per round",
    "gen_steps": "astra: SDE steps of a generated path",
    "buffer": "astra: FIFO buffer capacity",
    "defensive": "astra: fraction of training paths drawn with the Gaussian drift alone",
    "pretrain_steps": "regression steps on exact samples of one well before the rounds",
    "pretrain_side": "well seen in pretraining (pos = right)",
    "move_sweeps": "astra: HMC sweeps on exp(-S) for new buffer entries",
    "rejuv": "HMC rejuvenation sweeps after each SMC resampling",
    "eval_potentials": "intermediate densities evaluated with SMC + HMC",
    "seed": "training seed (network init and training randomness)",
    "eval_seed": "seed of the evaluation runs",
}


def build_parser():
    p = argparse.ArgumentParser(description=DW_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "objective":
            p.add_argument(flag, choices=("astra", "rkl"), default=f.default, help=HELP[f.name])
        elif f.name == "pretrain_side":
            p.add_argument(flag, choices=("pos", "neg"), default=f.default, help=HELP[f.name])
        elif f.name == "eval_potentials":
            p.add_argument(flag, nargs="+", choices=("learned", "base"), default=list(f.default), help=HELP[f.name])
        else:
            p.add_argument(flag, type=type(f.default), default=f.default, help=HELP.get(f.name))
    p.add_argument("--out-dir", default="out/dw")
    return p


def dw_train(argv=None) -> None:
    args = vars(build_parser().parse_args(argv))
    out_dir = args.pop("out_dir")
    args["eval_potentials"] = tuple(args["eval_potentials"])
    cfg = Config(**args)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    config = {"config": dataclasses.asdict(cfg), "torch": torch.__version__, "dtype": "float64"}
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    log(f"config {json.dumps(config)}")
    sampler, result = run(cfg, log)
    torch.save(sampler.net.state_dict(), os.path.join(out_dir, "net.pt"))
    json.dump({**config, **result}, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    log("done")


THEORIES = {"u1": u1_train, "su3": su3_train, "dw": dw_train, "phi4": phi4.train_main}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in THEORIES:
        raise SystemExit(__doc__ + "\nusage: " + os.path.basename(sys.argv[0]) + " {" + ",".join(THEORIES) + "} [options]  (--help per theory)")
    THEORIES[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
