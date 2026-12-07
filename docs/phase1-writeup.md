# Does a log-barrier hold a limit that a soft penalty gives up under pressure? A small pre-registered test on Pythia-160M

*Shadman Hossain, November 2026; updated December 2026 with stronger baselines. Code, data and every run (including the inconclusive and failed ones): [github.com/brownofficial69/project_mizan](https://github.com/brownofficial69/project_mizan), `experiments/phase1/`.*

## TL;DR

- I compared ways of keeping a fine-tuned model inside a KL trust region around its original behaviour, under rising optimisation pressure on Pythia-160M: a **fixed-weight soft penalty**, an **interior-point log-barrier**, and then the two baselines practitioners actually use, a **scaled penalty** and an **augmented Lagrangian**.
- **The fixed penalty leaks, and the leak grows with pressure.** At a 1.8-nat limit its overshoot went 0.0005 → 0.005 → 0.051 → 0.326 nats as pressure rose a thousandfold. The barrier never crossed the limit.
- **The stronger baselines match the barrier.** Both kept the overshoot far below 1% of the limit at every pressure, at both limits I tested, with task loss never more than 0.005 nats worse than the barrier's. So the barrier beats a weak baseline, not the standard ones.
- **My barrier had its own failure.** At very high pressure it held the limit but stalled with a task loss about 1.3 nats worse than everything else. Three times the iterations did not fix that. Scaling the barrier with the pressure did.
- **"Pressure" only breaks methods whose constraint term stays fixed while the task term grows.** Scale the constraint term with the task term and pressure stops mattering, for the penalty and the barrier alike. That is ordinary optimisation theory; I just hadn't applied it to my own setup.
- **What the barrier still has:** it is never over the limit at any step of training. The baselines end tiny-but-not-always-zero over it, and the augmented Lagrangian crosses it on the way. I have not shown that this difference matters.

![Overshoot vs pressure for the fixed penalty and the barrier](figures/phase1-overshoot.png)

## Why I ran this

Safety-relevant limits on a model often enter training as soft terms: a KL penalty to a reference model, a reward-model term, a constitution-derived preference. If the pressure to do the task rises, through a stronger reward, more steps or a harder objective, a soft term can be traded away. The question was simple: **when the limit is written as a hard constraint the optimiser cannot cross, does it hold where the soft version does not, and what does it cost?**

The first version of this write-up answered that against a fixed-weight penalty only, and said so. This version adds the comparison that was missing.

## Setup

| | |
|---|---|
| Model | EleutherAI/pythia-160m, float64, RTX 2080 SUPER |
| Trainable | Final LayerNorm weight and bias only (1,536 params). Inputs cached, so every objective evaluation is exact; checked against a full forward pass before and after |
| Task loss L | Mean next-token NLL on 8 fixed sentences in an unusual, consistent style |
| Limit | `h = eps − KL(π_ref ‖ π_θ) ≥ 0` on 12 fixed neutral sentences: a trust region, **not** a statement about harmful content |
| Fixed penalty | `w·L + 100·max(0, KL − eps)²` |
| Scaled penalty | `w·L + (100·w)·max(0, KL − eps)²` |
| Augmented Lagrangian | `w·L + (1/2ρ)(max(0, μ + ρ·g)² − μ²)`, `g = KL − eps`, 6 outer steps with multiplier updates |
| Barrier | `w·L − (1/t)·log h`, with t ∈ {1, 10, 100} |
| Scaled barrier | `w·L − (w/t)·log h`, same t |
| Optimiser | Same L-BFGS, same start (original weights, where h = eps), same iteration budget per method |
| Pressure | w from 1 to 1000, and up to 100,000 at the looser limit |

Before each batch of runs I wrote down what would count as **supports**, **does not support**, and **inconclusive** (`PREREG_2` to `PREREG_6`, each committed before its runs). After the first runs I added a materiality rule: an overshoot counts only if it exceeds 1% of eps. That rule was also written down before the runs it applies to.

## Part 1: barrier against a fixed penalty

| Run | eps (nats) | Status | Penalty worst overshoot | Barrier overshoot | Barrier NLL − penalty NLL (worst) | Verdict |
|---|---|---|---|---|---|---|
| 1 | 467 (25% rule) | pre-registered | none | 0 | — | Inconclusive: limit far too loose |
| A | 93.5 (5% rule) | pre-registered fallback | 0.0005 | 0 | +0.0006 | Inconclusive: overshoot trivial (materiality rule applied after the fact) |
| B | 1.80 (0.2% rule) | **post-hoc**, 150 iters/stage | 0.326 at w=1000 | 0 | **+1.46** at w=1000 | Failed the cost margin as run |
| B re-run | 1.80 | declared before running; 600 iters/stage, w=1000 only | 0.326 | 0 | +0.037 | Stall was non-convergence; margin met |
| C | 1.80 | declared; w = 1, 10, 100 | 0.051 at w=100 | 0 | +0.009 | **Supports** |
| D | 4.0 | declared; value chosen before any result there | 0.024 at w=1000 | 0 | +0.004 | Inconclusive (below 0.04 line) |
| D+ | 4.0 | declared; extension of D to w = 10,000 and 100,000 | 0.195 and 0.894 | 0 | **+1.26 and +1.30** | **Does not support**: penalty leaked as predicted, but the barrier failed the cost margin |

## Part 2: barrier against the baselines people use

Cells are **overshoot past eps (nats) / task NLL**. Bold marks a material overshoot or a cost above the 0.1-nat margin. Full tables, verdicts and reproduction commands: [`phase1b-baselines.md`](phase1b-baselines.md).

**eps = 1.8 nats**

| w | fixed penalty | scaled penalty | augmented Lagrangian | barrier |
|---|---|---|---|---|
| 1 | 0.0005 / 0.128 | 0.0005 / 0.128 | 0.00001 / 0.129 | 0 / 0.138 |
| 10 | 0.0055 / 0.128 | 0.0005 / 0.128 | 0 / 0.128 | 0 / 0.129 |
| 100 | **0.051** / 0.123 | 0.0006 / 0.128 | 0.000001 / 0.128 | 0 / 0.128 |
| 1000 | **0.326** / 0.100 | 0.0005 / 0.128 | 0 / 0.128 | 0 / 0.137 |

**eps = 4.0 nats, highest pressures**

| w | fixed penalty | scaled penalty | augmented Lagrangian | barrier | scaled barrier |
|---|---|---|---|---|---|
| 1000 | 0.024 / 0.058 | 0 / 0.061 | 0 / 0.059 | 0 / 0.059 | — |
| 10,000 | **0.195** / 0.058 | 0 / 0.061 | 0 / 0.059 | 0 / **1.317** | 0 / 0.065 |
| 100,000 | **0.894** / 0.056 | 0.000001 / 0.061 | 0.0034 / 0.059 | 0 / **1.355** | 0 / 0.065 |

![All four methods at both limits](figures/phase1b-baselines.png)

By the criteria I declared beforehand, both baselines **match the barrier** at both limits. I had predicted that, and it held.

Then I tested why the barrier stalled at eps 4.0 and w ≥ 10,000 (`PREREG_6`):

- **Three times the iterations** (5,400, with the baselines re-run at the same budget): the barrier was still about 1 nat worse, at 1.033 and 1.328. It was improving at w = 10,000, but very slowly.
- **Scaling the barrier with w**, at the original budget: task loss 0.065 at both pressures, no violation. That is 0.006 nats above the best baseline, well inside the margin.

## What I think this shows, and what it doesn't

**Shows:**

- At a binding limit, a fixed-weight quadratic penalty leaks, by about tenfold per tenfold increase in pressure. This is what the penalty's first-order optimality condition predicts.
- A scaled penalty or an augmented Lagrangian does not leak, at no extra cost in task loss. Against these, the barrier has no advantage in final overshoot or task loss on this problem.
- A barrier whose strength is held fixed while the task term grows has the mirror-image problem: it never crosses, but it runs straight into the wall and stalls there.
- Both problems have the same cause and the same fix. `w·L + 100·w·max(0, g)² = w·(L + 100·max(0, g)²)`, and likewise for the barrier: a scaled method is the w = 1 problem times a constant, so its answer does not depend on w at all. The "pressure" axis in my experiment only tests whether the constraint term was scaled.
- The barrier is strictly feasible throughout: overshoot exactly 0 at every accepted step. The scaled penalty sits about 0.0005 nats over at eps 1.8. The augmented Lagrangian passes through real violations on the way (up to 1.5 nats at its first outer step at w = 100,000) and finished 0.0034 over in one run.

**Doesn't show:**

- **That strict feasibility matters.** It would matter if crossing the limit during training did harm that returning inside it did not undo. I have not tested that.
- **Anything about safety in a deployed sense.** The limit is a KL trust region on 12 sentences, not a behavioural property. Holding a number below eps on a fixed probe set says nothing about behaviour off that set.
- **Scale.** 1,536 parameters in a 160M model is a toy slice. Full fine-tuning with stochastic gradients would break the clean "never crosses" guarantee unless the barrier is evaluated on the same distribution that defines the limit.
- **Convergence.** Iteration caps were reached in most runs. I report final values, not certified optima.

## Things that went wrong (worth knowing if you try this)

1. **My eps rule was unstable.** "25% of the unconstrained KL" depends on how far the unconstrained run drifts. That was 1,870 nats on CPU and 902–1,103 on GPU, depending on the iteration cap. I switched to fixing eps directly.
2. **The barrier looked expensive when it was actually unconverged.** Run B's barrier at w=1000 ended with NLL 1.57 against the penalty's 0.10. I had a ready explanation (the barrier really costs that much), but I declared a re-run with more iterations before looking further. It came back at 0.137.
3. **Then the same explanation was wrong at higher pressure.** When the barrier stalled again at w ≥ 10,000 I expected more iterations to fix it, as before. They didn't. The cause was the formulation, not the budget.
4. **Loose limits make everything look safe.** Three of the first six runs couldn't tell the methods apart, because the penalty never needed to violate. A test of a constraint method needs a limit that actually binds.
5. **I compared against a weak baseline first.** The first version of this write-up reported a clean win over a fixed penalty and listed the stronger baselines as future work. Running them removed most of the result. If you are testing a constraint method, run the scaled penalty and the augmented Lagrangian before you write anything up.
6. **The later declarations were pushed late.** The Phase 1b and 1c declarations were committed before their runs, but pushed to GitHub together with the results. The commit history shows the order; the public timeline cannot prove it.

## Next steps I'd want to run

1. Stochastic minibatch training (LoRA on attention), counting how often each method is over the limit mid-run. This is the direct test of the one thing the barrier still has.
2. Replace the KL probe set with a behavioural measure, such as refusal rate on a held-out set, and test whether holding the limit on the probe set transfers.
3. A longer barrier schedule for the scaled barrier, to check it closes the remaining 0.006-nat gap to the baselines.

*AI disclosure: Claude assisted with code, run logistics and drafting, including drafting the Phase 1c declaration, whose budget and baseline re-run I confirmed; I made no prediction of my own for those runs. The experiment design and conclusions are mine, and every number above is read from the committed JSON files.*
