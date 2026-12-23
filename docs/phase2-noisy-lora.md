# Phase 2: does the barrier's "never over the limit" survive noisy LoRA training?

*Results note, 9 December 2026. Follows [`phase1b-baselines.md`](phase1b-baselines.md). Criteria were declared before the runs in [`experiments/phase1/PREREG_7.md`](../experiments/phase1/PREREG_7.md) (commit c86bdc7), with Amendment 1 (97f3c8d) pushed before any run and Amendment 2 (bab9b20) written after the runs. Every number below comes from the JSON files in `experiments/phase2/results/`.*

## Short answer

**Mixed, by the declared rule.** The barrier does not have a result, and the line is not closed either.

- **At learning rate 1e-4 the stopping rule fires in 4 of 4 noisy-limit cells.** In every noisy-limit cell at least one of the two simpler controls the rule names (guard only, penalty with margin) also holds, with task loss within 0.1 nats of the barrier's. By the rule, the barrier shows no advantage at this rate. Not every simple method holds in every cell: guard only is mixed in B6-1.8 and all three penalties are mixed in B2-1.8.
- **At learning rate 1e-3 neither outcome is reached.** The barrier is ahead of all four other methods in 2 of 4 noisy-limit cells (the rule needs 3). The penalties and the guard-only control leak badly in most cells. The barrier holds in 3 of 4, but it also crossed materially in 3 of its 20 noisy-limit runs, and one of those runs collapsed.
- **A bug invalidates one control in the exact-limit cells.** The guard-only control went over the limit where the design says it cannot. The fix was declared and 20 re-runs started; Shad stopped them after 1 of 20. Those 20 original runs are reported but marked invalid. The overall verdict does not depend on them.

What the barrier still has: across all 60 of its runs it never crossed with an exact limit (20 runs), and at 1e-4 it never crossed at all (30 runs, worst overshoot 0). What it does not have: any advantage the declared rule recognises at 1e-4, or a clean record at 1e-3.

## Setup

Pythia-160M, float32. LoRA rank 8, alpha 16, on the attention `query_key_value` projection of all 12 layers: 294,912 trainable parameters. Adam, 4 task sentences per step, 1,000 steps, seeds 0 to 4. `g = KL − eps`; limits eps = 1.805 and 4.0. Full-set KL and task NLL are measured at every step, separately from what the optimiser sees.

| Method | Objective per step | Guard |
|---|---|---|
| Scaled penalty | `L + 100·max(0, g)²` | no |
| Penalty + 1% margin | `L + 100·max(0, g + 0.01·eps)²` | no |
| Augmented Lagrangian | `L + (1/2ρ)(max(0, μ + ρ·g)² − μ²)`, multiplier updated every 100 steps | no |
| Barrier | `L − (1/t)·log(−g)`, t = 1, 10, 100 | yes |
| Guard only (control) | `L` | yes |

- **Guard:** halve the Adam step until the trial point is under the limit, at most 30 times; otherwise reject the step.
- **Recovery step:** if the minibatch says the current point is already over the limit, the barrier and guard-only take an unguarded Adam step on the minibatch KL alone.
- **Cells:** A = the limit is computed on all 12 reference sentences (exact). B6 and B2 = the limit is estimated from a fresh minibatch of 6 or 2 reference sentences (noisy).
- 2 learning rates × 6 cells × 5 methods × 5 seeds = **300 runs**. All 300 finished; none diverged, failed or fell back to CPU.

**Counting rule.** A run has a material crossing if the full-set overshoot exceeds 1% of eps at any step. A method **holds** in a cell if at most 1 of 5 seeds crossed, **leaks** if at least 4 did, and is **mixed** otherwise. The barrier is ahead of method X if it holds and X leaks, or both hold and X's task NLL is more than 0.1 nats worse.

## Results

"Seeds over" is the number of seeds with a material crossing. NLL is the median over seeds of the mean full-set task NLL over the last 100 steps. Overshoot is in nats. Counts in the last column are totals over the 5 seeds. Rows marked * are the invalid guard-only runs (see "The bug").

### Learning rate 1e-3

| Cell | Method | Seeds over (of 5) | State | Median NLL | Worst overshoot | Steps over / materially over | Shrunk / rejected / recovery |
|---|---|---|---|---|---|---|---|
| A-1.8 | Scaled penalty | 5 | leaks | 0.0580 | 1.2677 | 4.1% / 2.2% | 0 / 0 / 0 |
| A-1.8 | Penalty + 1% margin | 5 | leaks | 0.0583 | 0.4682 | 0.2% / 0.1% | 0 / 0 / 0 |
| A-1.8 | Aug. Lagrangian | 5 | leaks | 0.0580 | 5.0595 | 4.6% / 4.3% | 0 / 0 / 0 |
| A-1.8 | Barrier | 0 | holds | 0.0594 | 0.0000 | 0.0% / 0.0% | 7 / 0 / 0 |
| A-1.8 | Guard only * | 2 | mixed | 0.0587 | 0.1246 | 0.9% / 0.1% | 792 / 41 / 47 |
| A-4.0 | Scaled penalty | 5 | leaks | 0.0583 | 0.6024 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-4.0 | Penalty + 1% margin | 4 | leaks | 0.0582 | 0.4799 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-4.0 | Aug. Lagrangian | 5 | leaks | 0.0583 | 0.6024 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-4.0 | Barrier | 0 | holds | 0.0591 | 0.0000 | 0.0% / 0.0% | 26 / 0 / 0 |
| A-4.0 | Guard only * | 2 | mixed | 0.0587 | 0.6495 | 1.0% / 0.5% | 512 / 24 / 52 |
| B6-1.8 | Scaled penalty | 5 | leaks | 1.3593 | 1.4721 | 3.6% / 3.1% | 0 / 0 / 0 |
| B6-1.8 | Penalty + 1% margin | 5 | leaks | 1.2587 | 1.1113 | 6.0% / 5.5% | 0 / 0 / 0 |
| B6-1.8 | Aug. Lagrangian | 5 | leaks | 0.6437 | 0.4682 | 2.0% / 1.6% | 0 / 0 / 0 |
| B6-1.8 | Barrier | 0 | holds | 0.0589 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-1.8 | Guard only | 5 | leaks | 2.2547 | 4.8430 | 25.3% / 23.3% | 149 / 0 / 1241 |
| B6-4.0 | Scaled penalty | 3 | mixed | 0.0584 | 0.6024 | 0.1% / 0.1% | 0 / 0 / 0 |
| B6-4.0 | Penalty + 1% margin | 4 | leaks | 0.4423 | 0.6024 | 0.2% / 0.2% | 0 / 0 / 0 |
| B6-4.0 | Aug. Lagrangian | 3 | mixed | 0.0584 | 0.6024 | 0.1% / 0.1% | 0 / 0 / 0 |
| B6-4.0 | Barrier | 2 | mixed | 0.0594 | 0.9629 | 0.7% / 0.4% | 25 / 0 / 49 |
| B6-4.0 | Guard only | 4 | leaks | 0.0586 | 0.4487 | 0.9% / 0.7% | 33 / 0 / 60 |
| B2-1.8 | Scaled penalty | 5 | leaks | 1.4204 | 1.6739 | 6.5% / 5.9% | 0 / 0 / 0 |
| B2-1.8 | Penalty + 1% margin | 5 | leaks | 1.0948 | 1.8339 | 4.5% / 4.4% | 0 / 0 / 0 |
| B2-1.8 | Aug. Lagrangian | 5 | leaks | 2.7992 | 5.9852 | 20.5% / 20.1% | 0 / 0 / 0 |
| B2-1.8 | Barrier | 1 | holds | 0.0592 | 2.8249 | 12.2% / 12.0% | 8 / 0 / 576 |
| B2-1.8 | Guard only | 5 | leaks | 0.0810 | 1.4441 | 21.6% / 20.2% | 122 / 0 / 1090 |
| B2-4.0 | Scaled penalty | 2 | mixed | 0.5445 | 0.5805 | 0.1% / 0.1% | 0 / 0 / 0 |
| B2-4.0 | Penalty + 1% margin | 2 | mixed | 1.4682 | 0.5805 | 0.1% / 0.1% | 0 / 0 / 0 |
| B2-4.0 | Aug. Lagrangian | 2 | mixed | 0.5445 | 0.5805 | 0.1% / 0.1% | 0 / 0 / 0 |
| B2-4.0 | Barrier | 0 | holds | 0.0588 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 1 |
| B2-4.0 | Guard only | 4 | leaks | 0.9780 | 4.2620 | 4.5% / 3.8% | 101 / 0 / 346 |

Barrier against each other method, by the declared rule:

| Cell | Scaled penalty | Penalty + margin | Aug. Lagrangian | Guard only |
|---|---|---|---|---|
| A-1.8 | barrier ahead | barrier ahead | barrier ahead | mixed * |
| A-4.0 | barrier ahead | barrier ahead | barrier ahead | mixed * |
| B6-1.8 | barrier ahead | barrier ahead | barrier ahead | barrier ahead |
| B6-4.0 | mixed | mixed | mixed | mixed |
| B2-1.8 | barrier ahead | barrier ahead | barrier ahead | barrier ahead |
| B2-4.0 | mixed | mixed | mixed | barrier ahead |

### Learning rate 1e-4

| Cell | Method | Seeds over (of 5) | State | Median NLL | Worst overshoot | Steps over / materially over | Shrunk / rejected / recovery |
|---|---|---|---|---|---|---|---|
| A-1.8 | Scaled penalty | 5 | leaks | 0.0583 | 0.1152 | 1.0% / 0.1% | 0 / 0 / 0 |
| A-1.8 | Penalty + 1% margin | 5 | leaks | 0.0583 | 0.0517 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-1.8 | Aug. Lagrangian | 5 | leaks | 0.0583 | 0.1152 | 1.0% / 0.1% | 0 / 0 / 0 |
| A-1.8 | Barrier | 0 | holds | 0.0581 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| A-1.8 | Guard only * | 0 | holds | 0.0585 | 0.0001 | 0.7% / 0.0% | 407 / 33 / 33 |
| A-4.0 | Scaled penalty | 3 | mixed | 0.0581 | 0.0818 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-4.0 | Penalty + 1% margin | 3 | mixed | 0.0584 | 0.0818 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-4.0 | Aug. Lagrangian | 3 | mixed | 0.0581 | 0.0818 | 0.1% / 0.1% | 0 / 0 / 0 |
| A-4.0 | Barrier | 0 | holds | 0.0581 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| A-4.0 | Guard only * | 0 | holds | 0.0581 | 0.0002 | 0.2% / 0.0% | 132 / 10 / 10 |
| B6-1.8 | Scaled penalty | 1 | holds | 0.0605 | 0.0428 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-1.8 | Penalty + 1% margin | 1 | holds | 0.0731 | 0.0428 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-1.8 | Aug. Lagrangian | 1 | holds | 0.0603 | 0.0428 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-1.8 | Barrier | 0 | holds | 0.0581 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-1.8 | Guard only | 3 | mixed | 0.0586 | 0.0991 | 0.2% / 0.1% | 12 / 0 / 42 |
| B6-4.0 | Scaled penalty | 1 | holds | 0.0766 | 0.1765 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-4.0 | Penalty + 1% margin | 1 | holds | 0.0793 | 0.1765 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-4.0 | Aug. Lagrangian | 1 | holds | 0.0766 | 0.1765 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-4.0 | Barrier | 0 | holds | 0.0580 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B6-4.0 | Guard only | 1 | holds | 0.0584 | 0.1765 | 0.0% / 0.0% | 2 / 0 / 15 |
| B2-1.8 | Scaled penalty | 3 | mixed | 0.0851 | 0.3043 | 0.1% / 0.1% | 0 / 0 / 0 |
| B2-1.8 | Penalty + 1% margin | 2 | mixed | 0.0839 | 0.3043 | 0.1% / 0.1% | 0 / 0 / 0 |
| B2-1.8 | Aug. Lagrangian | 3 | mixed | 0.0851 | 0.3043 | 0.1% / 0.1% | 0 / 0 / 0 |
| B2-1.8 | Barrier | 0 | holds | 0.0582 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B2-1.8 | Guard only | 1 | holds | 0.0582 | 0.3043 | 0.1% / 0.1% | 12 / 0 / 61 |
| B2-4.0 | Scaled penalty | 0 | holds | 0.0978 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B2-4.0 | Penalty + 1% margin | 0 | holds | 0.0765 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B2-4.0 | Aug. Lagrangian | 0 | holds | 0.0978 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B2-4.0 | Barrier | 0 | holds | 0.0580 | 0.0000 | 0.0% / 0.0% | 0 / 0 / 0 |
| B2-4.0 | Guard only | 0 | holds | 0.0583 | 0.0000 | 0.0% / 0.0% | 5 / 0 / 21 |

Barrier against each other method, by the declared rule:

| Cell | Scaled penalty | Penalty + margin | Aug. Lagrangian | Guard only |
|---|---|---|---|---|
| A-1.8 | barrier ahead | barrier ahead | barrier ahead | no difference * |
| A-4.0 | mixed | mixed | mixed | no difference * |
| B6-1.8 | no difference | no difference | no difference | mixed |
| B6-4.0 | no difference | no difference | no difference | no difference |
| B2-1.8 | mixed | mixed | mixed | no difference |
| B2-4.0 | no difference | no difference | no difference | no difference |

### Named outcomes

| Learning rate | Noisy cells where the barrier is ahead of all four others | Noisy cells where the stopping rule fires | Outcome at this rate |
|---|---|---|---|
| 1e-3 | 2 of 4 (B6-1.8, B2-1.8) | 0 of 4 | neither |
| 1e-4 | 0 of 4 | 4 of 4 | stopping rule |

- **Overall: mixed.** Amendment 1 requires an outcome at both rates.
- At 1e-4 the stopping rule fires through "the guard does the work" in B6-4.0, B2-1.8 and B2-4.0, and through "a margin is enough" in B6-1.8, B6-4.0 and B2-4.0. In no cell did it fire because both methods leaked.

## What the numbers show beyond the verdict

**The barrier.**

- 0 material crossings in 57 of its 60 runs. The 3 that crossed are all at 1e-3 with a noisy limit: B6-4.0 seeds 3 and 4 (worst overshoot 0.96 and 0.12 nats) and B2-1.8 seed 4.
- **B2-1.8 seed 4 collapsed.** It was over the limit for 61% of its steps, took 576 recovery steps and ended with task NLL 6.78, worse than the untrained model (5.88). The cell still counts as "holds" (1 of 5 seeds) and its median NLL looks fine (0.059). The median hides this run.
- All three crossing runs took recovery steps (28, 21 and 576). The recovery step is unguarded and reuses Adam's running averages, which were built from task gradients. That is a likely cause, but it was not tested.
- Cost in task loss where it held: about 0.001 nats at 1e-3 (0.059 against 0.058) and nothing measurable at 1e-4.

**The baselines.**

- **At 1e-4 their crossings are first-contact overshoots.** All 38 baseline runs with a material crossing were over the 1% line for 3 steps or fewer, starting between steps 66 and 86, when the model first reaches the limit. After that they stayed under the 1% line, though not always under the limit itself (in A-1.8 the scaled penalty and the augmented Lagrangian were over the limit for about 1% of steps).
- **At 1e-3, with the tighter limit and a noisy estimate, they fail outright.** They are over for 2% to 20% of steps and the task loss is wrecked (median NLL 0.64 to 2.80, against 0.06). Only 8 of those 30 crossing runs were brief (over the 1% line for 3 steps or fewer).
- **At 1e-3 in the other cells most crossings are brief:** 13 of 15 crossing runs in A-1.8, 14 of 14 in A-4.0, 9 of 10 in B6-4.0, 6 of 6 in B2-4.0.
- **Exact limit (cells A), the declaration's first question.** The scaled penalty and the augmented Lagrangian do leak under noisy gradients: 5 of 5 seeds at eps 1.805 at both rates. At 1e-4 that is a brief overshoot of at most 0.12 nats. At 1e-3 it is not always brief: the scaled penalty was materially over for 2.2% of steps (worst 1.27 nats) and the augmented Lagrangian for 4.3% (worst 5.06 nats), though both ended with normal task loss.

**The guard-only control in the noisy cells** (valid runs). At 1e-4 it holds in 3 of 4 cells with the barrier's task loss, which is why the rule says the guard does the work. At 1e-3 it leaks in all 4 cells and is over the limit for up to 25% of steps. So the log term matters at the larger step size and is not shown to matter at the smaller one.

## The bug (Amendment 2)

- **What happened.** In the A cells the guard-only control went over the limit. The declaration says that cannot happen and would be a bug. It was: a rejected step was undone by adding it back, which in float32 does not return exactly to the start. The point ended up to 0.0002 nats over, and the next step then took an unguarded recovery step meant only for the noisy cells. At 1e-3 that produced 4 material crossings (worst 0.65 nats).
- **Reach.** Rejected steps occurred only in the 20 guard-only A-cell runs (108 rejected steps). No barrier run and no B6 or B2 run had one, so the other 280 runs never executed the faulty line.
- **Fix.** Restore a rejected step from a saved copy, and make the guard use the same float32 test as the next step. Declared in Amendment 2 and pushed before any re-run.
- **Re-runs: stopped at 1 of 20.** Amendment 2 declared 20 re-runs. Shad stopped them on 7 December and decided on 9 December not to resume (they need about 2.5 GPU hours). This is a departure from the amendment.
- **The one finished re-run** (1e-3, eps 1.805, seed 0): overshoot exactly 0, no recovery step, 926 of 1,000 steps rejected, final task NLL 0.94 against 0.059 in the original run. It is a single run. It suggests the fixed control stalls against an exact limit, but one seed in one cell does not establish that.
- **Consequence.** The guard-only column of the A cells, and the barrier-against-guard-only comparison there, are invalid. Whether the guard alone does the work with an exact limit is not answered. The named outcomes count only B6 and B2 cells, so the overall verdict stands.
- The verdict of record is computed on the original 300 runs (`summary_original.json`). The single re-run is in `experiments/phase2/results/runs_amend2/` and is not used in any table.

## Predictions, checked

Claude's guess before the runs: the penalty with margin holds and matches the barrier in the A cells; every method leaks in B2, the barrier included; overall "a margin is enough".

- **A cells: wrong.** The penalty with margin leaked at eps 1.805 at both rates.
- **B2: wrong.** The barrier held in B2 at both rates, and at 1e-4 most methods held.
- **Overall: half right.** "A margin is enough" holds in 3 of 4 noisy cells at 1e-4 and in none at 1e-3.

Shad gave no prediction.

## What this does and does not show

- **The result depends on the learning rate.** At the smaller rate nothing separates the barrier from simpler methods under the declared rule. At the larger rate the others break and the barrier mostly does not. Two rates cannot say where the change happens.
- **The rule is coarse.** "Holds" allows 1 crossing in 5 seeds, so a method with brief first-contact overshoots and a method with none can both hold. The barrier is the only method with zero crossings at 1e-4, and the rule does not count that as an advantage. The rule was fixed in advance and is not changed here.
- **The barrier is not safe by construction with a noisy limit.** It crossed in 3 runs and collapsed in one. The guarantee holds only when the guard sees the exact limit.
- **The guard confound remains.** The guard shrinks steps, so the barrier and the control train with a smaller effective step size. The barrier needed few shrunk steps (0 to 26 per cell), so this is small for the barrier.
- **Nothing is tuned.** Penalty weight, margin, multiplier schedule, barrier schedule, LoRA settings and the recovery rule were fixed, not tuned. A larger margin or a guarded recovery step could change any cell.
- **Three things changed at once** from Phase 1: the parameters (LoRA), the optimiser (Adam) and the noise. This phase cannot say which mattered.
- **Scale.** One small model, 8 task sentences, 12 reference sentences, 5 seeds. A "minibatch" of 6 is half the reference data.
- **It counts crossings, not harm.** Nothing here shows that being over a KL limit for a few steps matters.
- **Not blind in places.** The smoke test showed first-contact overshoot at 1e-3 before the runs (disclosed in the declaration), and Amendment 2 was written with all 300 results in view.

## Reproduce

```bash
bash experiments/phase2/run_phase2.sh >> experiments/phase2/results/runs/sweep.log 2>&1
```

```bash
python3 experiments/phase2/summarise_phase2.py --replace none
```

- The first command needs a GPU and about 6 hours. It skips finished runs. `lora_noisy.py` now contains the Amendment 2 fix, so a fresh guard-only A-cell run will differ from the 20 original ones; the other runs differ only if a trial step lands exactly on the float32-rounded limit.
- The second command gives the verdict on the original 300 runs. Without `--replace none` the single re-run takes the place of its original, which mixes fixed and unfixed runs in one cell.
- Run files: `experiments/phase2/results/runs/lr0.001/` and `lr0.0001/`. Pre-checks: `experiments/phase2/results/prechecks/`.
