# Phase 1b: stronger baselines and higher pressure (declared 2026-11-25, before these runs)

## Why

The Phase 1 write-up compares the barrier with a fixed-weight penalty, which is a weak baseline. Practitioners would use a penalty whose weight grows with the pressure, or an augmented Lagrangian. Run D (eps 4.0) was inconclusive because the penalty's overshoot (0.024 at w = 1000) stayed under the 0.04 materiality line, while growing about tenfold per tenfold rise in w.

## Setup (unchanged unless stated)

Same model, sentences, trainable slice (final LayerNorm, 1,536 params), float64 objective, L-BFGS, start point and 1,800-iteration budget per method as runs C and D. Code: `experiments/phase1/baselines.py`. One job per (eps, method, pressure); outputs in `results/baselines/eps1.8/` and `results/baselines/eps4/`. Platform changed: Linux, torch 2.11 + CUDA (runs C and D were on Windows). Job 0 below checks that this does not change the numbers.

New methods:
- **Scaled penalty:** `w·L + (100·w)·max(0, KL − eps)²`.
- **Augmented Lagrangian (PHR):** `w·L + (1/2ρ)(max(0, μ + ρ·g)² − μ²)`, g = KL − eps; μ₀ = 0, ρ₀ = 200 (so the first outer step is exactly the Phase 1 penalty); 6 outer steps × 300 L-BFGS iterations, warm-started; μ ← max(0, μ + ρg); ρ ← 10ρ if the violation did not shrink at least 4×.

## Runs

| Run | eps | Methods | Pressures w |
|---|---|---|---|
| 0 (check) | 4.0 | penalty | 1000. Must reproduce run D's 0.02406 overshoot to within 10% or the platform change is reported as a problem before anything else |
| D+ | 4.0 | penalty, barrier | 10,000 and 100,000 (extension of run D) |
| E | 1.8049506279 | scaled penalty, augmented Lagrangian | 1, 10, 100, 1000 (scaled penalty at w = 1 is identical to the Phase 1 penalty and is not re-run) |
| F | 4.0 | scaled penalty, augmented Lagrangian | 1, 10, 100, 1000, 10,000, 100,000 (scaled penalty w = 1 not re-run) |

Barrier and fixed penalty numbers for eps 1.8 at w ≤ 1000 and eps 4.0 at w ≤ 1000 come from runs C, B re-run and D; they are not re-run.

## Criteria, fixed now

Materiality line as before: 1% of eps (0.018 for eps 1.8, 0.04 for eps 4.0).

**Run D+** (note: these pressures are chosen after seeing run D, so D+ is an extension, not a fresh test).
- Prediction: the fixed penalty's overshoot passes 0.04 at w = 10,000 (trend gives about 0.24).
- Supports: penalty material at w = 10,000 or 100,000; barrier never violates; barrier NLL within 0.1 nats of the penalty's at both pressures.
- Does not support: barrier violates or costs more than 0.1 nats. Inconclusive: penalty stays under 0.04.

**Runs E and F (the main question: does the barrier's advantage survive stronger baselines?)**
For each baseline at each eps:
- **Baseline matches the barrier** if it has no material violation at any pressure and its NLL is within 0.1 nats of the barrier's at every pressure. Then this test does not show an advantage for the barrier over that baseline, apart from strict feasibility (overshoot exactly 0 vs small but non-zero), which is reported separately.
- **Barrier ahead** if the baseline has a material violation at any pressure, or costs more than 0.1 nats NLL above the barrier at any pressure where it has no material violation.

My prediction before running: both baselines match the barrier at both eps values. The scaled penalty's overshoot should stay near the fixed penalty's w = 1 value (≈0.0005 at eps 1.8, ≈0.0001 at eps 4.0); the augmented Lagrangian should drive its overshoot toward 0. If so, the honest Phase 1 conclusion becomes: the barrier beats a fixed penalty, but not the baselines practitioners use, on this problem.

## Reporting rule

Report every run whichever way it goes, beside the Phase 1 results, including any job that fails or falls back to CPU. Iteration caps may be reached, so convergence is not claimed.
