# Phase 1c: why does the barrier stall at very high pressure? (declared 2026-12-07, before these runs)

*Declared 2026-12-07, before these runs. Drafted by Claude; run G's budget and the decision to re-run the baselines were confirmed by Shad the same day. Committed before any of the eight jobs started.*

## Why

In Phase 1b (run D+, eps 4.0) the barrier held the limit at w = 10,000 and 100,000 but ended with task NLL 1.317 and 1.355, against about 0.059 for the scaled penalty and augmented Lagrangian. Both barrier runs finished pressed against the limit (slack 2.8e-11 and 1.1e-12 nats). The cause was not tested. Two candidates:

1. **Too few iterations.** Run B's stall at w = 1000 went away when each barrier stage got 600 iterations instead of 150.
2. **The barrier term does not scale with pressure.** The objective is `w·L − (1/t)·log h`. At w = 10,000 and t = 1 the barrier term is tiny next to the task term, so the first stage drives straight to the wall and the problem becomes badly conditioned there. The scaled penalty does not have this problem because its weight grows with w.

## A point to state before running

Scaling removes the pressure axis altogether:

- scaled penalty: `w·L + 100·w·max(0, g)² = w·(L + 100·max(0, g)²)`
- scaled barrier: `w·L − (w/t)·log h = w·(L − (1/t)·log h)`

Each is the w = 1 problem multiplied by a constant, so its minimiser does not depend on w. This is why the scaled penalty's overshoot sat flat at about 0.0005 (eps 1.8) across three decades of w in Phase 1b. So run H below is mostly a check that the code and optimiser behave as the algebra says, not a new comparison. The honest reading for the write-up: "pressure" only breaks methods whose constraint term is held fixed while the task term grows.

## Setup (unchanged unless stated)

Same model, sentences, trainable slice (final LayerNorm, 1,536 params), float64 objective, L-BFGS, start point and platform (Linux, torch 2.11 + CUDA) as Phase 1b. eps = 4.0 throughout. Code: `experiments/phase1/baselines.py`, with two additions made for this phase: a `barrier_scaled` method and a `--budget` option. Runner: `experiments/phase1/run_phase1c.sh`. Outputs in `results/baselines/phase1c/`. Both additions were smoke-tested at a 30-iteration budget on 7 December (outputs not kept in the repo); no job at the declared budgets was run before this file was committed.

## Runs

| Run | Method | Pressures w | Budget |
|---|---|---|---|
| G (more iterations) | barrier, unchanged: `w·L − (1/t)·log h`, t = 1, 10, 100 | 10,000 and 100,000 | 5,400 iterations (1,800 per stage, 3× Phase 1b) |
| G-base (baselines at the same budget) | scaled penalty; augmented Lagrangian (6 outer steps × 900 iterations, otherwise as Phase 1b) | 10,000 and 100,000 | 5,400 iterations |
| H (scaled barrier) | `w·L − (w/t)·log h`, t = 1, 10, 100 | 10,000 and 100,000 | 1,800 iterations (600 per stage, as Phase 1b) |

Eight jobs, about 5 GPU hours in total on the RTX 2080 SUPER (G about 2 hours, G-base about 2.7 hours, H about 40 minutes).

**Baselines are re-run at the larger budget (Shad's decision, 7 December),** so run G compares like with like. Run H keeps the Phase 1b budget, so it is compared with the Phase 1b baseline values at 1,800 iterations: scaled penalty NLL 0.0607 and 0.0607, augmented Lagrangian 0.0586 and 0.0586 at w = 10,000 and 100,000.

## Criteria, fixed now

Reference NLL at each pressure = the lower of the two baselines' values at the same budget, counting only baselines with no material violation (overshoot under 0.04). For run G that is the G-base result at 5,400 iterations; for run H it is the Phase 1b result at 1,800 iterations (0.0586 at both pressures).

**Run G**
- **Stall was non-convergence:** the barrier never violates and its NLL is within 0.1 nats of the reference at both pressures.
- **Stall is not fixed by budget:** NLL more than 0.1 nats above the reference at either pressure. Then at this pressure the barrier needs more than 3× the baselines' iterations, and that is reported as a real cost of the unscaled barrier.
- Mixed (one pressure recovers, one does not) is reported as mixed, not rounded either way.

**Run G-base**
- Expected: both baselines stay under the 0.04 materiality line with NLL close to their Phase 1b values (within about 0.005).
- If a baseline has a material violation at 5,400 iterations, that is reported as a failure of that baseline at this budget and it is dropped from the reference for that pressure. If both fail at a pressure, run G has no reference there and is reported as inconclusive at that pressure.

**Run H**
- **Scaling fixes it:** the scaled barrier never violates and its NLL is within 0.1 nats of the reference at both pressures. By the algebra above it should land near the Phase 1 barrier's w = 1 value at eps 4.0 (NLL 0.0649).
- **Scaling does not fix it:** NLL more than 0.1 nats above the reference at either pressure. That would contradict the algebra and point to a bug or an optimiser tolerance that depends on the objective's scale; it gets investigated and reported before any conclusion is drawn.
- A barrier violation in either run is reported as a failure of the feasibility claim, ahead of everything else.

**What this cannot show.** Neither outcome puts the barrier ahead of the baselines. The best case is that it draws level with them again at high pressure, at higher cost (G) or with a different formulation (H). Phase 1b's conclusion stands either way.

## Predictions before running

- Claude's guess, for what it is worth: H recovers (near 0.065 at both pressures). G is uncertain: the slack is a thousand times smaller than in run B's stall, so the conditioning is far worse, and 3× the iterations may not be enough.
- Shad gave no prediction before the runs.

## Reporting rule

Report all eight jobs whichever way they go, beside the Phase 1b results in `docs/phase1b-baselines.md`, including any job that fails or falls back to CPU. Iteration caps may be reached, so convergence is not claimed.
