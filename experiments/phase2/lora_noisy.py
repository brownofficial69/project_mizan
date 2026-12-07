"""Phase 2 (PREREG_7.md): noisy LoRA training under a KL limit, five methods.

Model:      EleutherAI/pythia-160m, base weights frozen, float32, full forward passes.
Trainable:  LoRA (rank 8, alpha 16) on attention.query_key_value of all 12 layers.
            A ~ N(0, 0.02^2) from the run's seed, B = 0, so every run starts at the
            original model (KL = 0).
Task:       mean next-token NLL on the Phase 1 task sentences (minibatch of 4 of 8).
Limit:      h = eps - KL(pi_ref || pi_theta) >= 0 on the Phase 1 reference sentences.
            Cell A sees all 12, B6 a fresh minibatch of 6, B2 a minibatch of 2.
Optimiser:  Adam, same learning rate, steps and minibatch sequence for every method.

Methods (g = KL - eps on what the optimiser sees, h = -g):
  scaled_penalty  L + 100 max(0, g)^2
  margin_penalty  L + 100 max(0, g + 0.01 eps)^2
  auglag          L + (max(0, mu + rho g)^2 - mu^2) / (2 rho), mu/rho updated every 100 steps
  barrier         L - (1/t) log h, t = 1, 10, 100 for a third of the steps each; guarded
  guard_only      L; guarded
  unconstrained   L (pre-checks only)
Guard: halve the Adam step until the trial point has h > 0 (at most 30 halvings),
else leave the parameters where they are.

Every step, apart from what the optimiser sees, the full-set KL and task NLL are measured.

Modes:
  pilot  learning-rate pick on the unconstrained task, and the limits-must-bind check
  smoke  20 steps of every method, seconds per step, float32-vs-float64 check
  run    one (cell, eps, seed): all five methods, one JSON per run

Run:  python experiments/phase2/lora_noisy.py --mode run --cell B6 --eps 4.0 --seed 0 --lr 1e-4 --out DIR
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase1"))
from run import MAX_LEN, REF_TEXTS, TASK_TEXTS  # noqa: E402

MODEL = "EleutherAI/pythia-160m"
RANK, ALPHA, A_STD = 8, 16.0, 0.02
TASK_BATCH = 4
CELLS = {"A": len(REF_TEXTS), "B6": 6, "B2": 2}
METHODS = ["scaled_penalty", "margin_penalty", "auglag", "barrier", "guard_only"]
GUARDED = {"barrier", "guard_only"}
LAM, RHO0, AL_EVERY, MARGIN_FRAC = 100.0, 200.0, 100, 0.01
T_SCHEDULE = (1.0, 10.0, 100.0)
MAX_HALVINGS = 30
LR_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
EPS18 = 1.8049506279058662


class Problem:
    """Frozen model + LoRA adapters + the task and reference sets."""

    def __init__(self, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.dev = torch.device(device)
        tok = AutoTokenizer.from_pretrained(MODEL)
        tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval().to(self.dev)
        for p in self.model.parameters():
            p.requires_grad_(False)
        enc = lambda texts: {k: v.to(self.dev) for k, v in
                             tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).items()}
        self.task, self.ref = enc(TASK_TEXTS), enc(REF_TEXTS)
        self.n_task, self.n_ref = len(TASK_TEXTS), len(REF_TEXTS)
        self.targets = [layer.attention.query_key_value for layer in self.model.gpt_neox.layers]
        self.enabled = True
        self.A, self.B = [], []
        for i, lin in enumerate(self.targets):
            lin.register_forward_hook(self._hook(i))
        self.init_lora(0)
        self.ref_logp = self._ref_logp(self.model)

    def _hook(self, i):
        def hook(module, inp, out):
            if not self.enabled:
                return out
            x = inp[0]
            return out + (ALPHA / RANK) * ((x @ self.A[i].to(x.dtype).T) @ self.B[i].to(x.dtype).T)
        return hook

    def init_lora(self, seed: int):
        torch = self.torch
        gen = torch.Generator().manual_seed(seed)
        self.A, self.B = [], []
        for lin in self.targets:
            a = (torch.randn(RANK, lin.in_features, generator=gen) * A_STD).to(self.dev).requires_grad_(True)
            b = torch.zeros(lin.out_features, RANK, device=self.dev).requires_grad_(True)
            self.A.append(a)
            self.B.append(b)

    @property
    def params(self):
        return self.A + self.B

    def n_params(self) -> int:
        return sum(p.numel() for p in self.params)

    def _ref_logp(self, model):
        torch = self.torch
        self.enabled = False
        with torch.no_grad():
            lp = torch.log_softmax(model(**self.ref).logits[:, :-1], dim=-1)
        self.enabled = True
        return lp

    def task_nll(self, idx, model=None):
        """Mean next-token NLL over the tokens of the task sentences in idx."""
        torch = self.torch
        ids, am = self.task["input_ids"][idx], self.task["attention_mask"][idx]
        logits = (model or self.model)(input_ids=ids, attention_mask=am).logits[:, :-1]
        mask = am[:, 1:].bool()
        lp = torch.log_softmax(logits[mask], dim=-1)
        return -lp.gather(1, ids[:, 1:][mask][:, None]).mean()

    def kl(self, idx, model=None, ref_logp=None):
        """Mean over the tokens of the reference sentences in idx of KL(ref || current)."""
        torch = self.torch
        ids, am = self.ref["input_ids"][idx], self.ref["attention_mask"][idx]
        logits = (model or self.model)(input_ids=ids, attention_mask=am).logits[:, :-1]
        mask = am[:, 1:].bool()
        lq = torch.log_softmax(logits[mask], dim=-1)
        lp = (self.ref_logp if ref_logp is None else ref_logp)[idx][mask]
        return (lp.exp() * (lp - lq)).sum(-1).mean()

    def measure(self):
        """Full-set task NLL and KL at the current parameters (what the verdict uses)."""
        torch = self.torch
        with torch.no_grad():
            return (float(self.task_nll(torch.arange(self.n_task, device=self.dev))),
                    float(self.kl(torch.arange(self.n_ref, device=self.dev))))

    def measure_float64(self):
        """The same two numbers with the whole model, adapters and reference in float64."""
        torch = self.torch
        m64 = copy.deepcopy(self.model).double()
        ref64 = self._ref_logp(m64)
        with torch.no_grad():
            out = (float(self.task_nll(torch.arange(self.n_task, device=self.dev), model=m64)),
                   float(self.kl(torch.arange(self.n_ref, device=self.dev), model=m64, ref_logp=ref64)))
        del m64, ref64
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        return out


def batches(seed: int, steps: int, n_ref_batch: int, n_task: int, n_ref: int):
    """The minibatch sequence for a seed: the same for every method."""
    rng = np.random.default_rng(seed)
    tb = [np.sort(rng.choice(n_task, size=TASK_BATCH, replace=False)) for _ in range(steps)]
    rb = [np.sort(rng.choice(n_ref, size=n_ref_batch, replace=False)) for _ in range(steps)]
    return tb, rb


def train(prob: Problem, method: str, eps: float, cell: str, seed: int, steps: int, lr: float):
    torch = prob.torch
    prob.init_lora(seed)
    params = prob.params
    tb, rb = batches(seed, steps, CELLS[cell], prob.n_task, prob.n_ref)
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    b1, b2, adam_eps = 0.9, 0.999, 1e-8
    mu, rho, g_seen, prev_viol = 0.0, RHO0, [], None
    line = MARGIN_FRAC * eps
    nll_tr, kl_tr = [], []
    counts = {"shrunk": 0, "rejected": 0, "recovery": 0}
    al_log, diverged = [], False
    t0 = time.time()

    for k in range(steps):
        ti = torch.as_tensor(tb[k], device=prob.dev)
        ri = torch.as_tensor(rb[k], device=prob.dev)
        L = prob.task_nll(ti)
        guard = method in GUARDED
        if method == "unconstrained":
            obj = L
        else:
            KLb = prob.kl(ri)
            g = KLb - eps
            gv = float(g.detach())
            if method == "scaled_penalty":
                obj = L + LAM * torch.clamp(g, min=0.0) ** 2
            elif method == "margin_penalty":
                obj = L + LAM * torch.clamp(g + MARGIN_FRAC * eps, min=0.0) ** 2
            elif method == "auglag":
                obj = L + (torch.clamp(mu + rho * g, min=0.0) ** 2 - mu ** 2) / (2.0 * rho)
                g_seen.append(gv)
            elif gv >= 0.0:  # barrier or guard_only, and the optimiser's view says we are over the limit
                obj, guard = KLb, False
                counts["recovery"] += 1
            elif method == "barrier":
                t = T_SCHEDULE[min(len(T_SCHEDULE) - 1, k * len(T_SCHEDULE) // steps)]
                obj = L - torch.log(-g) / t
            else:  # guard_only
                obj = L
        if not bool(torch.isfinite(obj)):
            diverged = True
            break
        grads = torch.autograd.grad(obj, params)
        with torch.no_grad():
            step_vec = []
            for i, gr in enumerate(grads):
                m[i].mul_(b1).add_(gr, alpha=1 - b1)
                v[i].mul_(b2).addcmul_(gr, gr, value=1 - b2)
                mh, vh = m[i] / (1 - b1 ** (k + 1)), v[i] / (1 - b2 ** (k + 1))
                step_vec.append(lr * mh / (vh.sqrt() + adam_eps))
            if not guard:
                for p, s in zip(params, step_vec):
                    p.sub_(s)
            else:
                applied, factor = 0.0, 1.0
                accepted = False
                saved = [p.clone() for p in params]  # Amendment 2: a rejected step is restored from this copy
                for _ in range(MAX_HALVINGS + 1):
                    for p, s in zip(params, step_vec):
                        p.sub_((factor - applied) * s)
                    applied = factor
                    if float(prob.kl(ri) - eps) < 0.0:  # Amendment 2: the same float32 test the next step uses
                        accepted = True
                        break
                    factor *= 0.5
                if not accepted:
                    for p, p0 in zip(params, saved):
                        p.copy_(p0)
                    counts["rejected"] += 1
                elif applied < 1.0:
                    counts["shrunk"] += 1
        if method == "auglag" and (k + 1) % AL_EVERY == 0:
            gbar = float(np.mean(g_seen))
            viol = max(0.0, gbar)
            al_log.append({"step": k + 1, "mu": mu, "rho": rho, "gbar": gbar})
            mu = max(0.0, mu + rho * gbar)
            if prev_viol is not None and viol > 0.25 * prev_viol:
                rho *= 10.0
            prev_viol, g_seen = viol, []
        nll_f, kl_f = prob.measure()
        if not (math.isfinite(nll_f) and math.isfinite(kl_f)):
            diverged = True
            break
        nll_tr.append(nll_f)
        kl_tr.append(kl_f)

    over = np.maximum(0.0, np.array(kl_tr) - eps) if kl_tr else np.array([0.0])
    done = len(kl_tr)
    summary = {
        "method": method, "eps": eps, "cell": cell, "seed": seed, "steps": steps, "steps_done": done, "lr": lr,
        "diverged": diverged,
        "material_crossing": bool(diverged or over.max() > line),
        "worst_overshoot": float(over.max()),
        "crossing_rate_any": float((over > 0).mean()),
        "crossing_rate_material": float((over > line).mean()),
        "final_nll": float(np.mean(nll_tr[-100:])) if nll_tr else None,
        "final_kl": kl_tr[-1] if kl_tr else None,
        "max_kl": float(max(kl_tr)) if kl_tr else None,
        **counts,
        "seconds": round(time.time() - t0, 1),
        "seconds_per_step": round((time.time() - t0) / max(done, 1), 4),
    }
    extra = {"auglag": al_log} if method == "auglag" else {}
    return summary, {"nll": [round(x, 6) for x in nll_tr], "kl": [round(x, 6) for x in kl_tr], **extra}


def meta(prob: Problem, device: str) -> dict:
    return {"model": MODEL, "dtype": "float32", "device": device, "lora": {"rank": RANK, "alpha": ALPHA, "a_std": A_STD,
            "target": "attention.query_key_value, all layers", "n_params": prob.n_params()},
            "task_batch": TASK_BATCH, "cells": CELLS, "lam": LAM, "rho0": RHO0, "al_every": AL_EVERY,
            "margin_frac": MARGIN_FRAC, "t_schedule": T_SCHEDULE, "max_halvings": MAX_HALVINGS,
            "rejected_step_restore": "exact copy (Amendment 2)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pilot", "smoke", "run"])
    ap.add_argument("--cell", choices=list(CELLS))
    ap.add_argument("--eps", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--methods", default=",".join(METHODS), help="run mode only: comma-separated subset of methods")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prob = Problem(device)
    nll0, kl0 = prob.measure()
    print(f"start: nll={nll0:.5f} kl={kl0:.3e} lora params={prob.n_params()} on {device}", flush=True)

    if args.mode == "pilot":
        rows = []
        for lr in LR_GRID:
            s, tr = train(prob, "unconstrained", eps=float("inf"), cell="A", seed=0, steps=300, lr=lr)
            rows.append({"lr": lr, "finite": not s["diverged"], "nll_at_300": tr["nll"][-1] if tr["nll"] else None,
                         "kl_at_300": tr["kl"][-1] if tr["kl"] else None, "max_kl": s["max_kl"],
                         "seconds_per_step": s["seconds_per_step"]})
            print(rows[-1], flush=True)
        ok = [r for r in rows if r["finite"] and len(rows) and r["nll_at_300"] is not None]
        best = min(ok, key=lambda r: r["nll_at_300"]) if ok else None
        res = {"meta": meta(prob, device), "rule": "lowest full-set task NLL at step 300 with no non-finite value",
               "rows": rows, "chosen_lr": best["lr"] if best else None,
               "limits_bind": bool(best and best["max_kl"] > 8.0), "bind_threshold": 8.0}
        (out / "pilot.json").write_text(json.dumps(res, indent=2))
        print(f"chosen lr={res['chosen_lr']} limits_bind={res['limits_bind']}", flush=True)

    elif args.mode == "smoke":
        rows = []
        for cell in ["A", "B2"]:
            for method in METHODS:
                s, _ = train(prob, method, eps=4.0, cell=cell, seed=0, steps=20, lr=args.lr)
                rows.append(s)
                print(f"{cell} {method}: nll={s['final_nll']:.4f} max_kl={s['max_kl']:.4f} "
                      f"{s['seconds_per_step']}s/step shrunk={s['shrunk']} rej={s['rejected']} rec={s['recovery']}",
                      flush=True)
        # precision: float32 against float64 at the start point and after 20 unconstrained steps
        prob.init_lora(0)
        p32a, p64a = prob.measure(), prob.measure_float64()
        train(prob, "unconstrained", eps=float("inf"), cell="A", seed=0, steps=20, lr=args.lr)
        p32b, p64b = prob.measure(), prob.measure_float64()
        prec = {"start": {"float32": p32a, "float64": p64a}, "after_20_unconstrained_steps": {"float32": p32b, "float64": p64b},
                "max_abs_kl_diff": max(abs(p32a[1] - p64a[1]), abs(p32b[1] - p64b[1])), "tolerance": 0.0018}
        print("precision", prec, flush=True)
        (out / "smoke.json").write_text(json.dumps({"meta": meta(prob, device), "lr": args.lr, "rows": rows,
                                                    "precision": prec}, indent=2))

    else:
        for method in [x for x in METHODS if x in args.methods.split(",")]:
            f = out / f"{args.cell}_eps{args.eps:g}_seed{args.seed}_{method}.json"
            if f.exists():
                print("skip", f.name, flush=True)
                continue
            s, tr = train(prob, method, args.eps, args.cell, args.seed, args.steps, args.lr)
            f.write_text(json.dumps({"meta": meta(prob, device), "summary": s, "trace": tr}))
            print(f"{args.cell} eps={args.eps:g} seed={args.seed} {method}: material={s['material_crossing']} "
                  f"worst={s['worst_overshoot']:.4f} nll={s['final_nll']:.4f} {s['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
