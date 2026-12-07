"""Phase 1b: stronger baselines against the log-barrier, one (eps, method, pressure) per call.

Same model, sentences, trainable slice, float64 objective and L-BFGS as run.py.
Methods (all start from the original weights, all get the same iteration budget:
1,800 by default as in runs C and D, or --budget N):

  penalty         w*L + 100*max(0, KL-eps)^2                     (Phase 1 baseline)
  barrier         w*L - (1/t) log(eps-KL), t in 1/10/100, 600 each  (Phase 1 method)
  scaled_penalty  w*L + (100*w)*max(0, KL-eps)^2                 (penalty weight grows with pressure)
  barrier_scaled  w*L - (w/t) log(eps-KL), same t schedule       (barrier strength grows with pressure; PREREG_6)
  auglag          PHR augmented Lagrangian for g = KL-eps <= 0:
                  w*L + (1/(2 rho)) * (max(0, mu + rho*g)^2 - mu^2)
                  mu0 = 0, rho0 = 200 (so outer step 1 equals the Phase 1 penalty),
                  6 outer steps x (budget/6) L-BFGS iterations, warm-started;
                  mu <- max(0, mu + rho*g); rho <- 10*rho if the violation did not
                  shrink by at least 4x.

Each call writes one JSON file, so a long sweep can be split into short jobs
(the heavy-run lock is released between them).

Run:  python experiments/phase1/baselines.py --eps 4.0 --method auglag --pressure 1000 --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run import build_problem  # noqa: E402

from mizan import barrier_minimise_nd, lbfgs_minimise  # noqa: E402

BUDGET = 1800          # default total L-BFGS iterations per method, as in runs C and D
T_SCHEDULE = (1.0, 10.0, 100.0)
LAM = 100.0


def pick_device(want: str, need_gb: float = 1.6) -> str:
    import torch
    if want == "cpu" or not torch.cuda.is_available():
        return "cpu"
    free, _ = torch.cuda.mem_get_info()
    if want == "cuda" or free / 1e9 >= need_gb:
        return "cuda"
    print(f"only {free / 1e9:.2f} GB GPU memory free; using CPU")
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--method", required=True,
                    choices=["penalty", "barrier", "scaled_penalty", "auglag", "barrier_scaled"])
    ap.add_argument("--pressure", type=float, required=True)
    ap.add_argument("--budget", type=int, default=BUDGET,
                    help="total L-BFGS iterations for the method (default 1800)")
    ap.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--threads", type=int, default=6, help="CPU threads (leave room for renders)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    budget = args.budget

    import torch
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    evaluate, full_model_kl, x_ref, info = build_problem(args.model, "float64", device)
    nll0, kl0 = evaluate(x_ref)[:2]
    nll_chk, kl_chk = full_model_kl(x_ref)
    assert abs(nll0 - nll_chk) < 1e-3 and abs(kl_chk) < 1e-6, "cached path disagrees with full model"

    eps, w = args.eps, args.pressure
    L = lambda x: evaluate(x)[0]
    g = lambda x: evaluate(x)[1] - eps                     # constraint g <= 0
    f = lambda x: w * evaluate(x)[0]
    grad_f = lambda x: w * evaluate(x)[2]
    t0 = time.time()
    extra = {}

    if args.method in ("penalty", "scaled_penalty"):
        lam = LAM * (w if args.method == "scaled_penalty" else 1.0)
        phi = lambda x: f(x) + lam * max(0.0, g(x)) ** 2
        gphi = lambda x: grad_f(x) + 2 * lam * max(0.0, g(x)) * evaluate(x)[3]
        x, it = lbfgs_minimise(phi, gphi, x_ref, max_iter=budget)
        iters, extra["lambda"] = it, lam

    elif args.method in ("barrier", "barrier_scaled"):
        h = lambda x: -g(x)
        # barrier_scaled: w*L - (w/t) log h, i.e. the same solver with t replaced by t/w
        ts = tuple(t / w for t in T_SCHEDULE) if args.method == "barrier_scaled" else T_SCHEDULE
        res = barrier_minimise_nd(f, grad_f, h, lambda x: -evaluate(x)[3], x_ref,
                                  t_schedule=ts, max_iter=budget // len(T_SCHEDULE),
                                  scale=1.0)  # declared forms; barrier_scaled scales through ts
        x = res["theta"]
        iters = sum(r["iters"] for r in res["trajectory"])
        extra["min_h"] = res["min_h"]
        extra["effective_t"] = ts

    else:  # auglag
        mu, rho, x, iters = 0.0, 2 * LAM, x_ref.copy(), 0
        outer, prev_viol = [], None
        for k in range(6):
            phi = lambda x, mu=mu, rho=rho: f(x) + (max(0.0, mu + rho * g(x)) ** 2 - mu ** 2) / (2 * rho)
            gphi = lambda x, mu=mu, rho=rho: grad_f(x) + max(0.0, mu + rho * g(x)) * evaluate(x)[3]
            x, it = lbfgs_minimise(phi, gphi, x, max_iter=budget // 6)
            iters += it
            gv = g(x)
            viol = max(0.0, gv)
            outer.append({"k": k, "mu": mu, "rho": rho, "nll": L(x), "kl": gv + eps,
                          "violation": viol, "iters": it})
            print(f"  outer {k}: mu={mu:.4g} rho={rho:.3g} nll={L(x):.5f} viol={viol:.3e}", flush=True)
            mu = max(0.0, mu + rho * gv)
            if prev_viol is not None and viol > 0.25 * prev_viol:
                rho *= 10
            prev_viol = viol
        extra["outer"] = outer
        extra["final_mu"] = mu

    nll, kl = evaluate(x)[:2]
    nll_c, kl_c = full_model_kl(x)
    row = {"method": args.method, "eps": eps, "pressure_w": w, "task_nll": nll, "kl": kl,
           "violation": max(0.0, kl - eps), "iters": iters, "seconds": round(time.time() - t0, 1),
           "device": device, "full_model_nll": nll_c, "full_model_kl": kl_c, **extra}
    print(f"eps={eps} w={w:g} {args.method}: nll={nll:.5f} kl={kl:.6f} violation={row['violation']:.3e} "
          f"(full model kl={kl_c:.6f}) {row['seconds']}s on {device}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.method}_w{w:g}.json").write_text(json.dumps({"meta": {**info, "model": args.model,
        "dtype": "float64", "budget": budget, "t_schedule": T_SCHEDULE, "reference_nll": nll0}, "row": row},
        indent=2))


if __name__ == "__main__":
    main()
