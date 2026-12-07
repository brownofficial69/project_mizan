# Phase 1b: does the barrier's advantage survive stronger baselines?

*Results note, 30 November 2026. Follows [`phase1-writeup.md`](phase1-writeup.md). Criteria were declared before the runs in [`experiments/phase1/PREREG_5.md`](../experiments/phase1/PREREG_5.md) (commit 8801c9a, 25 November). Every number below is read from the JSON files in `experiments/phase1/results/`.*

## Short answer

**No.** On this problem, both stronger baselines match the log-barrier, and at the highest pressures they beat it as run.

- **Scaled penalty** (penalty weight grows with the pressure) and **augmented Lagrangian** kept the overshoot far below the 1% materiality line at every pressure, at both limits. Neither was ever more than 0.005 nats worse than the barrier on task loss.
- **The fixed penalty does fail at eps 4.0 once pressure is high enough**: overshoot 0.195 at w = 10,000 and 0.894 at w = 100,000. This was predicted (about 0.24 at w = 10,000).
- **The barrier failed its cost margin at those two pressures.** It held the limit but ended with task loss 1.32 and 1.36 against about 0.06 for every other method. Phase 1c (below) tested why: three times the iterations did not fix it, and scaling the barrier with the pressure did.

So the honest Phase 1 conclusion becomes: **the barrier beats a fixed-weight penalty, but not the baselines practitioners actually use.** What the barrier still gives is strict feasibility (overshoot exactly 0 at every step), where the baselines give "tiny but not always zero".

![Phase 1b results](figures/phase1b-baselines.png)

## Methods

Same setup as Phase 1 runs C and D: Pythia-160M, final LayerNorm only (1,536 parameters), float64, same sentences, same L-BFGS, same start point, same budget of 1,800 iterations per method. `g = KL − eps`.

| Method | Objective |
|---|---|
| Fixed penalty (Phase 1) | `w·L + 100·max(0, g)²` |
| Scaled penalty | `w·L + (100·w)·max(0, g)²` |
| Augmented Lagrangian | `w·L + (1/2ρ)(max(0, μ + ρ·g)² − μ²)`; μ₀ = 0, ρ₀ = 200; 6 outer steps × 300 iterations, warm-started; μ ← max(0, μ + ρg); ρ ← 10ρ if the violation did not shrink 4× |
| Log-barrier (Phase 1) | `w·L − (1/t)·log(−g)`, t = 1, 10, 100, 600 iterations each |

## Results

Cells are **overshoot past eps (nats) / task NLL**. Rows marked † are Phase 1 runs (C, B re-run, D), not re-run. Scaled penalty at w = 1 is the fixed penalty by definition.

### eps = 1.805 nats (materiality line 0.018)

| w | fixed penalty | scaled penalty | augmented Lagrangian | log-barrier |
|---|---|---|---|---|
| 1 | 0.0005 / 0.1282 † | 0.0005 / 0.1282 † | 0.00001 / 0.1292 | 0 / 0.1375 † |
| 10 | 0.0055 / 0.1275 † | 0.0005 / 0.1282 | 0 / 0.1282 | 0 / 0.1291 † |
| 100 | **0.0510** / 0.1227 † | 0.0006 / 0.1282 | 0.000001 / 0.1282 | 0 / 0.1283 † |
| 1000 | **0.3264** / 0.1001 † | 0.0005 / 0.1282 | 0 / 0.1282 | 0 / 0.1366 † |

### eps = 4.0 nats (materiality line 0.04)

| w | fixed penalty | scaled penalty | augmented Lagrangian | log-barrier |
|---|---|---|---|---|
| 1 | 0.0001 / 0.0606 † | 0.0001 / 0.0606 † | 0 / 0.0693 | 0 / 0.0649 † |
| 10 | 0.0004 / 0.0586 † | 0.0001 / 0.0606 | 0 / 0.0596 | 0 / 0.0594 † |
| 100 | 0.0024 / 0.0585 † | 0.0001 / 0.0605 | 0.00001 / 0.0588 | 0 / 0.0586 † |
| 1000 | 0.0241 / 0.0583 † | 0 / 0.0610 | 0 / 0.0586 | 0 / 0.0585 † |
| 10,000 | **0.1953** / 0.0576 | 0 / 0.0607 | 0 / 0.0586 | 0 / **1.3169** |
| 100,000 | **0.8942** / 0.0559 | 0.000001 / 0.0607 | 0.0034 / 0.0586 | 0 / **1.3554** |

Bold marks a material overshoot or a cost above the 0.1-nat margin.

## Verdicts against the declared criteria

| Run | Question | Verdict |
|---|---|---|
| 0 (platform check) | Does Linux reproduce run D's 0.02406 overshoot within 10%? | **Pass**: 0.02502 (4% higher) |
| D+ | At eps 4.0 and w = 10,000 / 100,000, does the barrier hold where the fixed penalty leaks, within 0.1 nats? | **Does not support.** The penalty leaked materially and the barrier never violated, but the barrier cost 1.26 and 1.30 nats more than the penalty |
| E (eps 1.8) | Scaled penalty vs barrier | **Baseline matches the barrier** (worst overshoot 0.0006) |
| E (eps 1.8) | Augmented Lagrangian vs barrier | **Baseline matches the barrier** (worst overshoot 0.00001) |
| F (eps 4.0) | Scaled penalty vs barrier | **Baseline matches the barrier** (worst overshoot 0.0001) |
| F (eps 4.0) | Augmented Lagrangian vs barrier | **Baseline matches the barrier** (worst overshoot 0.0034 at w = 100,000) |

My prediction before running was that both baselines would match the barrier at both limits. That held.

## Where the baselines are ahead

- **At eps 4.0, w ≥ 10,000, both baselines beat the barrier as run**: same limit held (to within 0.004 nats), task loss about 0.06 against the barrier's 1.3. The "matches" rule in PREREG_5 only tested whether a baseline was *worse* than the barrier, so the table above says "matches"; the plain reading is that the baselines won those two points.
- **Robustness to pressure.** Neither baseline needed more iterations as w grew (by five orders of magnitude at eps 4.0, three at eps 1.8). The barrier as written in Phase 1 did at w = 1000 (run B) and stalled at w ≥ 10,000; see Phase 1c below.
- **At eps 1.8 the baselines' task loss is equal to or slightly below the barrier's** at every pressure (by at most 0.009 nats, which is within what unconverged runs can differ by).

## Where the barrier is still ahead

- **Strict feasibility.** The barrier's overshoot is exactly 0 in every run and at every step of the optimisation. The scaled penalty sits about 0.0005 nats over at eps 1.8, and the augmented Lagrangian passes through real violations on the way (up to 1.5 nats at its first outer step at w = 100,000) and finished 0.0034 over in one run. If "never crossed, even during training" matters, that is the barrier's remaining claim. This test does not show it matters.

## Caveats

- **Nothing here is converged.** Every job used its full 1,800 iterations. Final values, not certified optima.
- **The barrier's stall at w ≥ 10,000** was tested afterwards in Phase 1c, below. Both stalled runs ended pressed against the limit (slack 2.8e-11 and 1.1e-12 nats) with task loss still high, the same picture as run B's stall in Phase 1.
- **D+ is an extension, not a fresh test**: its pressures were chosen after seeing run D.
- **"0" for the baselines means zero on the cached objective.** The full-model check agrees to about 0.00001 nats, so the baselines' zeros (and the barrier's) are zeros to that precision.
- **Still a toy**: 1,536 parameters, 12 probe sentences, a KL trust region and not a safety property. One run per cell; the problem is deterministic, so there are no seeds to vary.
- The sweep ran in two sittings (25–26 and 30 November). One job (barrier, w = 100,000) was interrupted on 26 November and re-run from scratch.

## Phase 1c: why the barrier stalls (added 7 December 2026)

Declared before running in [`experiments/phase1/PREREG_6.md`](../experiments/phase1/PREREG_6.md) (commit 784795b). All at eps = 4.0, w = 10,000 and 100,000. Cells are **overshoot (nats) / task NLL**.

| Run | Method | Budget | w = 10,000 | w = 100,000 |
|---|---|---|---|---|
| D+ (Phase 1b, for comparison) | barrier, unscaled | 1,800 | 0 / **1.3169** | 0 / **1.3554** |
| G | barrier, unscaled | 5,400 | 0 / **1.0326** | 0 / **1.3285** |
| G-base | scaled penalty | 5,400 | 0.00003 / 0.0585 | 0.00003 / 0.0585 |
| G-base | augmented Lagrangian | 5,400 | 0 / 0.0584 | 0.0001 / 0.0584 |
| H | barrier scaled by w: `w·L − (w/t)·log h` | 1,800 | 0 / 0.0650 | 0 / 0.0648 |

Verdicts against the declared criteria:

- **Run G: the stall is not fixed by budget.** With three times the iterations the unscaled barrier is still 0.97 and 1.27 nats above the best baseline at the same budget (0.0584). It never violated. Both runs again ended against the limit (smallest slack 1.3e-10 and 2.8e-11 nats). At these pressures the unscaled barrier needs more than three times the baselines' iterations, if it gets there at all. That is a real cost of the formulation as Phase 1 wrote it.
- **Run G-base: both baselines fine at the larger budget.** No material violation, task loss within 0.003 of their Phase 1b values (slightly lower).
- **Run H: scaling fixes it.** The scaled barrier never violated and finished 0.006 nats above the best Phase 1b baseline (0.0586), well inside the 0.1 margin, at a third of run G's budget. It landed where the declaration said it should: on the Phase 1 barrier's w = 1 result (0.0649).

What this adds:

- **Three times the budget did not fix the stall; scaling did.** Holding the barrier term fixed while the task term grows 10,000-fold drives the first stage straight into the wall. From there progress is very slow: at w = 10,000 the task loss went from 1.317 to 1.033 with three times the iterations. Whether a much larger budget would get there is untested.
- **Scaling removes the pressure axis.** `w·L − (w/t)·log h = w·(L − (1/t)·log h)`, and the same is true of the scaled penalty. Each is the w = 1 problem times a constant, so its answer does not depend on w. "Pressure" only breaks methods whose constraint term is held fixed while the task term grows. That applies to the fixed penalty (it leaks) and to the unscaled barrier (it stalls).
- **The scaled barrier is cautious.** With the t schedule stopping at 100 it finished at KL 3.23, well inside the 4.0 limit, which is why its task loss is 0.006 above the baselines'. The Phase 1 runs already show what closes that gap. By the algebra above, the unscaled barrier at pressure w is the w = 1 barrier with every t multiplied by w, and its eps 4.0 results were 0.0649, 0.0594, 0.0586 and 0.0585 at w = 1, 10, 100 and 1000. So a t schedule reaching about 100,000 gets to the baselines' value, as long as it starts gently. The stall appears when the first stage already starts at an effective t of 10,000 or more.
- **The Phase 1b conclusion stands.** The barrier, once scaled, draws level with the baselines at high pressure. It is not ahead of them on anything except strict feasibility.

The figure above and `summary.md` cover Phase 1b only; the Phase 1c numbers are in this table and the JSON files.

Caveats: every job used its full iteration budget, so nothing is certified converged. Shad made no prediction before these runs; Claude's guess (H recovers, G uncertain) is in the declaration. The two code additions were smoke-tested at a 30-iteration budget before the declaration was committed.

## Reproduce

From the repo root, with a Python that has torch (CUDA), transformers and the cached Pythia-160M weights:

```bash
MIZAN_PY=/path/to/python bash experiments/phase1/run_baselines.sh >> experiments/phase1/results/baselines/sweep.log 2>&1
```

That runs all 23 jobs one at a time through the machine's `heavy-run` wrapper (about 5 hours on an RTX 2080 SUPER) and skips any job whose JSON already exists. A single job without the wrapper:

```bash
PYTHONPATH=. python experiments/phase1/baselines.py --eps 4.0 --method auglag --pressure 1000 --device cuda --out experiments/phase1/results/baselines/eps4
```

Then build the tables, verdicts and figure (needs matplotlib):

```bash
python3 experiments/phase1/summarise_baselines.py
```

Phase 1c (eight jobs, about 2.2 hours):

```bash
bash experiments/phase1/run_phase1c.sh >> experiments/phase1/results/baselines/phase1c/sweep.log 2>&1
```

Its JSON files are in `experiments/phase1/results/baselines/phase1c/`.

Outputs: per-job JSON in `experiments/phase1/results/baselines/{check,eps1.8,eps4}/` (the `.log` files beside them are git-ignored and stay local), combined `summary.json` and `summary.md` beside them, and `docs/figures/phase1b-baselines.png`.

*AI disclosure: Claude wrote the baseline code, ran the sweeps and drafted this note. Claude also drafted `PREREG_6.md`; Shad confirmed its budget and the decision to re-run the baselines. Both pre-registrations are in the repo history from before their runs.*
