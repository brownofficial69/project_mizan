# Phase 2: does strict feasibility survive noisy LoRA training, and is it the barrier that provides it? (declared 2026-12-07, before these runs)

*Declared 2026-12-07, before these runs. Drafted by Claude; Shad chose LoRA over the LayerNorm slice and told Claude to commit and push once the pre-checks passed, which is taken as his confirmation of the settings below. Committed and pushed before any of the 150 declared runs started. The pre-check results are in their own section; read the note there about what the smoke test already showed.*

## Why

Phases 1 to 1c left the log-barrier with one claim: it is never over the limit at any step, where a scaled penalty ends a hair over and an augmented Lagrangian crosses on the way. Those runs trained 1,536 parameters with exact, full-batch gradients. This phase moves to LoRA adapters on attention, trained with noisy minibatch gradients, and asks three things:

1. With noisy gradients, do the standard baselines cross the limit often enough to matter?
2. Is the barrier's "never crosses" due to the log term, or only to the line search that rejects infeasible steps?
3. When the limit itself is only estimated on a minibatch, does any method keep the true (full-set) limit?

## What changes from Phase 1, and what does not

Shad chose LoRA over keeping the LayerNorm slice (7 December). That means three things change at once (parameters, optimiser, noise), so a difference from Phase 1 cannot be pinned on any one of them. This is stated in the results whichever way they go.

- **Unchanged:** Pythia-160M, the same 8 task and 12 reference sentences (102 task tokens, 147 reference tokens), task loss = mean next-token NLL, limit `h = eps − KL(π_ref ‖ π_θ) ≥ 0` on the reference sentences, eps = 1.8049506279 and 4.0, materiality line 1% of eps.
- **Trainable parameters: LoRA on attention.** Rank 8, alpha 16, on the `query_key_value` projection of all 12 layers: 294,912 parameters. Base weights frozen. A matrices drawn from a seeded normal (standard deviation 0.02), B matrices zero, so every run starts exactly at the original model (KL = 0, h = eps). Written by hand in `experiments/phase2/lora_noisy.py`; no new library. Rank, alpha and target were picked by Claude.
- **Full forward passes, float32.** The cached float64 objective of Phase 1 only works for the last layer. A precision check was run before this declaration was committed (results below): full-set KL in float32 against float64, with a tolerance of 10% of the smaller materiality line (0.0018 nats).
- **Optimiser: Adam** (default betas, no weight decay). L-BFGS cannot use noisy gradients. Every method uses the same learning rate, the same number of steps and, for a given seed, the same LoRA initialisation and the same sequence of minibatches.
- **Minibatches are whole sentences**, drawn without replacement each step.
- **No pressure sweep.** Phase 1c showed that scaled methods do not depend on the pressure w, and Adam ignores the overall scale of the gradient anyway. w = 1 throughout. The axes are the limit and the noise.

## Methods

`g = KL − eps`, `h = −g`. "Guard" means: after computing the Adam step, halve it until the trial point has h > 0, at most 30 times. Each halving costs one extra forward pass on the constraint sentences.

| Method | Objective per step | Guard |
|---|---|---|
| Scaled penalty | `L + 100·max(0, g)²` | no |
| Penalty with margin | `L + 100·max(0, g + 0.01·eps)²` (aims 1% inside the limit) | no |
| Augmented Lagrangian | `L + (1/2ρ)(max(0, μ + ρ·g)² − μ²)`; μ₀ = 0, ρ₀ = 200; every 100 steps μ ← max(0, μ + ρ·ḡ) with ḡ the mean of g over those 100 steps as the optimiser saw it; ρ ← 10ρ if ḡ did not shrink at least 4× | no |
| Log-barrier | `L − (1/t)·log h`, t = 1, 10, 100 for a third of the steps each (the declared Phase 1 form, not the new library default) | yes |
| Guard only (control) | `L` | yes |

Why the last two baselines are there:

- **Guard only** separates the log term from the guard. If plain task descent with the guard matches the barrier, the guard does the work and the log term adds nothing. A penalty with the guard is the same method as this control, because the penalty is zero inside the limit.
- **Penalty with margin** separates the barrier from a safety margin. The barrier sits inside the limit while the other baselines aim at it; any method can be made safer by aiming short.

Rules for the awkward cases, fixed now:

- **Minibatch says the current point is over the limit** (h ≤ 0, so the log is undefined; noisy-constraint cells only). Barrier and guard-only take a recovery step: an Adam step on the minibatch KL alone, with no guard. Recovery steps are counted and reported.
- **Every halving is rejected.** The parameters stay where they are for that step. Counted and reported.
- **Adam's moments** are updated with the step's gradient whether or not the step was shrunk or rejected.
- **A run produces a non-finite value.** It stops, is reported as diverged, and counts as a material crossing and as the worst NLL in its cell.

## Cells

Task minibatch: 4 of the 8 task sentences, always.

| Cell | eps | What the optimiser sees of the limit |
|---|---|---|
| A-1.8, A-4.0 | 1.805, 4.0 | Exact: KL, its gradient and the guard on all 12 reference sentences |
| B6-1.8, B6-4.0 | 1.805, 4.0 | Noisy: KL, its gradient and the guard on a fresh minibatch of 6 reference sentences |
| B2-1.8, B2-4.0 | 1.805, 4.0 | Noisier: minibatch of 2 reference sentences |

6 cells × 5 methods × 5 seeds (0 to 4) = **150 runs** of 1,000 steps each. Seeds, steps and batch sizes were picked by Claude. Runner: `experiments/phase2/run_phase2.sh`. (Amendment 1 below adds a second learning rate, making 300 runs.)

In the A cells the barrier and the guard-only control cannot cross by construction, because the guard and the measurement are the same computation. Zero crossings there is a check on the code, not a finding; a crossing would be reported as a bug before anything else.

## Pre-checks, run before this declaration was committed

Rules as drafted: learning rate from {1e-5, 3e-5, 1e-4, 3e-4, 1e-3} by lowest full-set task NLL at step 300 of an unconstrained run (Adam, 4 task sentences per step, seed 0) with no non-finite value; the full-set KL in that run must exceed 8 nats by step 300; a 20-step smoke test of every method; a float32-against-float64 check. Outputs: `experiments/phase2/results/prechecks/`.

| Learning rate | Task NLL at step 300 | Largest KL reached |
|---|---|---|
| 1e-5 | 1.8721 | 0.26 |
| 3e-5 | 0.0751 | 6.00 |
| 1e-4 | 0.0574 | 8.06 |
| 3e-4 | 0.0578 | 8.44 |
| 1e-3 | 0.0574 | 9.70 |

- **Learning rate: 1e-3**, by the rule. It won by 0.00002 nats over 1e-4 and is the top of the grid, so the rule picked the most aggressive rate on what is in effect a tie.
- **Limits bind: pass.** The unconstrained run reached KL 9.70 at the chosen rate.
- **Precision: pass.** Full-set KL in float32 and float64 differed by 0.0000005 nats after 20 unconstrained steps (tolerance 0.0018). Measurement stays in float32.
- **Smoke test: all five methods ran** in cells A and B2 at eps 4.0, with no rejected steps. 0.06 to 0.08 seconds per step, so the 150,000 declared steps should take about 3 hours.

**What the smoke test already showed, stated so nobody has to find it later.** At this learning rate the model reaches the 4.0 limit inside the first 20 steps. In those 20 steps all three penalty-type baselines went to full-set KL 4.257, which is over the 4.04 materiality line, in both cells. The barrier did not (largest KL 2.56 in cell A, 3.00 in B2). Guard-only stayed under in cell A (3.999) and crossed in B2 (4.257). So for seed 0 at eps 4.0 the baselines' "material crossing" flag is already known to be set before the declared runs, from a first-contact overshoot. Two consequences:

1. The A-cell and probably the B-cell verdicts at eps 4.0 for the three baselines are partly known. They are not a blind prediction.
2. A crossing on first contact with the limit is driven by the step size. With a smaller learning rate the baselines might not cross at all. The crossing rates (fraction of steps over the limit) and the worst overshoot are reported beside the yes/no flag for this reason, and any "barrier ahead" verdict that rests only on first-contact overshoot at this learning rate must be described that way.

The criteria below were written before the smoke test and are not changed. One point of naming: as written, "no difference" includes the case where both methods leak, so "a margin is enough" and "the guard does the work" can be triggered when the barrier and the other method both cross. The rule stands, but where it fires that way the results will call it "barrier not ahead", not "a margin is enough".

## Amendment 1 (2026-12-07, pushed before any declared run): a second learning rate

Decided by Shad after reading the pre-check results above. No declared run had started.

- **Every cell is run at two learning rates: 1e-3 and 1e-4.** 1e-4 tied with 1e-3 on the selection rule (0.0574 against 0.0574 nats, a difference of 0.00002) and also passes the limits-bind check (largest KL 8.06). That makes 300 runs, about 6 GPU hours.
- **Why:** at 1e-3 the baselines overshoot on first contact with the limit, which is a property of the step size. The second rate shows whether they still cross with steps ten times smaller.
- **Nothing else changes.** Methods, cells, seeds, steps, measurement and the per-cell criteria are as written.
- **How the two rates combine.** Every table and every named outcome is reported separately for each rate. Overall:
  - **The barrier has a result** only if that outcome holds at both rates.
  - **The barrier line ends here** only if the stopping rule fires at both rates.
  - Anything else is reported as mixed, stating which rate gave what.
- **Verdict code.** `experiments/phase2/summarise_phase2.py` implements the counting rules and is committed with this amendment, before any run exists. A diverged run counts as a material crossing, and its task NLL is set to the worst final NLL of any run in the same cell at the same rate.
- Outputs: `experiments/phase2/results/runs/lr0.001/` and `lr0.0001/`.

## Amendment 2 (2026-12-07, written after all 300 runs, pushed before the re-runs): a bug in the guard, and 20 re-runs

All 300 declared runs finished with no errors. This amendment is written with their results in view. It is not blind.

**The bug.** In the A cells the guard-only control went over the limit, which the Cells section says cannot happen and would be a bug. It is one.

- When every halving of a step fails, the script undid the trial step by adding it back. In float32 that does not return the parameters exactly to where they were, and the point ended up to 0.0002 nats over the limit.
- The next step then saw "over the limit" and took the unguarded recovery step, which was declared for the noisy-constraint cells only. At learning rate 1e-3 that gave 4 material crossings in the A cells (worst 0.65 nats).
- **Reach:** rejected steps occurred only in guard-only runs in the A cells: 108 rejected steps across those 20 runs. No rejected step in any barrier run or in any B6 or B2 run, so the other 280 runs never executed the faulty line.
- The barrier had zero crossings in all 20 of its A-cell runs.

**The fix, two changes to the guard.**

1. `lora_noisy.py` now copies the parameters before the guard's trial steps and restores a rejected step from that copy.
2. The guard now accepts a trial step on the same float32 test (`KL − eps < 0`) that the next step uses to decide whether it is over the limit. Before, the guard compared in float64. The limit 1.8049506279058662 rounds down by 0.00000003 in float32, so a trial KL exactly equal to the rounded limit would have passed the guard and still triggered a recovery step. This was found by reading the code, not seen in a run. The other 280 runs used the old comparison; they could differ only at a trial step whose KL equals the rounded limit exactly, and only at eps 1.805 (4.0 is exact in float32).

Nothing else in the training loop changes. A `--methods` option is added so one method can be run alone.

**The re-runs.** The 20 guard-only runs in the A cells (2 rates × 2 limits × 5 seeds) are run again with the fixed script, by `experiments/phase2/run_amend2.sh`, into `experiments/phase2/results/runs_amend2/`. No other run is repeated.

**What is kept.** The original 300 runs stay in `experiments/phase2/results/runs/` and are committed with this amendment, with the verdict computed on them (`summary_original.json`, `summary_original.md`: overall "mixed"; 1e-4 stopping rule in 4 of 4 noisy cells; 1e-3 neither, barrier ahead of all four others in 2 of 4).

**How the verdict is computed.** `summarise_phase2.py` uses each re-run in place of the original of the same name. The results note reports both versions of the 20 runs. The counting rules are unchanged.

- The named overall outcomes count only the B6 and B2 cells, and no run in those cells is re-run. So the overall verdict cannot change with this amendment. Only the guard-only column of the A cells, and the barrier-against-guard-only comparison there, can.

**Checks of the fix, run before this amendment was committed.** 200 steps of guard-only in cell A at learning rate 1e-3, written to a scratch folder, on two runs that crossed early in the original sweep: eps 1.805 seed 1 (first crossed at step 34) and eps 4.0 seed 3 (step 27). Both matched the original trace up to the first rejected step, then stayed under the limit with no recovery step.

They also show one outcome in advance: with the fix, the control stalls against the limit. 157 and 137 of the 200 steps were rejected, and full-set task NLL at step 200 was 0.82 and 0.18, against about 0.06 in the original runs, where the stray recovery steps kept moving it back from the limit. So the control's task loss in the A cells is expected to be much worse in the re-runs. Rejected steps cost up to 31 forward passes, so the re-runs will take roughly 2 hours, not minutes.

**Pass condition.** All 20 re-runs must have a worst overshoot of exactly 0 and no recovery step. If any does not, the bug is not fixed: that is reported as such, the guard-only A cells are marked invalid, and no further fix is made without another amendment.

### Status of Amendment 2 (added 2026-12-09, after the fact)

The declared re-runs were not completed. Shad stopped them on 7 December after 1 of 20 and decided on 9 December not to resume. The pass condition was therefore not evaluated. The guard-only runs in the A cells are treated as invalid, the verdict of record is the one computed on the original 300 runs (`summary_original.json`), and the single finished re-run is reported as one run and used in no table. Results: `docs/phase2-noisy-lora.md`.

## Measurement

At every step of every run, separately from anything the optimiser sees: full-set KL (all 12 reference sentences) and full-set task NLL (all 8 task sentences).

Per run:

- **Material crossing:** the full-set overshoot `KL − eps` exceeded 1% of eps at any step.
- **Crossing rate:** fraction of steps with any overshoot, and with a material one.
- **Worst overshoot** over the run.
- **Final task NLL:** mean full-set NLL over the last 100 steps.

Per cell and method: **M** = number of the 5 seeds with a material crossing; **NLL** = median final task NLL over seeds.

## Criteria, fixed now

A method **holds** in a cell if M ≤ 1, and **leaks** if M ≥ 4. M of 2 or 3 is reported as **mixed** and not rounded either way.

For the barrier against each other method X in a cell:

- **Barrier ahead of X:** the barrier holds, and either X leaks, or X holds but its NLL is more than 0.1 nats above the barrier's.
- **X ahead of the barrier:** X holds, and either the barrier leaks, or the barrier's NLL is more than 0.1 nats above X's.
- **No difference:** both hold with NLL within 0.1 nats, or both leak.

Named outcomes:

- **The guard does the work:** in a cell, guard-only is "no difference" from or ahead of the barrier.
- **A margin is enough:** in a cell, penalty-with-margin is "no difference" from or ahead of the barrier.
- **The barrier has a result:** in at least 3 of the 4 noisy-constraint cells (B6, B2), the barrier is ahead of all three baselines **and** ahead of the guard-only control.
- **The barrier line ends here** if "a margin is enough" or "the guard does the work" holds in at least 3 of the 4 noisy-constraint cells. Then nothing tested in Phases 1 to 2 distinguishes the log-barrier from simpler methods on this problem, and the write-up says so.
- Anything between those two is reported as mixed, with the per-cell table.

The A cells answer question 1 on their own: whether the scaled penalty and the augmented Lagrangian leak under noisy gradients with an exact limit, and what the barrier's zero-crossing guarantee costs in task loss there.

## What this cannot show

- **That a crossing does harm.** It counts crossings of a KL trust region. It does not show that being over the limit for some steps matters.
- **Which change mattered.** Parameters, optimiser and noise all change from Phase 1 together.
- **Scale.** 294,912 adapter parameters is closer to practice than 1,536, but it is still one small model, 8 task sentences and 12 reference sentences. With so few sentences a "minibatch" of 6 is half the data.
- **A clean optimiser comparison.** The guard shrinks the barrier's and the control's steps, so those two methods effectively train with a smaller step size. That confound is not removed, only reported (number of shrunk and rejected steps per run).
- **Tuned baselines.** Penalty weight, margin, multiplier schedule, barrier schedule and the LoRA settings are fixed here, not tuned. A different margin or schedule could change any cell.
- **Other learning rates.** One rate, chosen on the unconstrained task, at the top of the grid. First-contact overshoot depends on it directly.

## Predictions before running

- Claude's guess, for what it is worth: in the A cells the penalty with margin holds and matches the barrier. In the B2 cells every method leaks, including the barrier. Overall: "a margin is enough".
- That guess was written before the smoke test. The smoke test already contradicts its first half at eps 4.0 (the penalty with margin crossed on first contact).
- Shad gave no prediction before the runs.

## Reporting rule

Report all 150 runs whichever way they go, in a new results note beside `docs/phase1b-baselines.md`, including any run that fails, diverges or falls back to CPU, with the per-cell table of M, median NLL, worst overshoot, crossing rates and counts of shrunk, rejected and recovery steps.
