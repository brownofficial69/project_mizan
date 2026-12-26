# Project MIZAN

A reference implementation of a safety-margin gate and an interior-point optimisation wall for constraining model behaviour. This is a personal research project and a concept demonstration. It is not a working AGI safety system, and it is not peer-reviewed.

Author: Shadman Hossain
Date: 11 July 2026
License: Creative Commons Zero (CC0 1.0 Universal), public domain

AI Disclosure: AI tools were used to assist with drafting, structure, and code review. The concept and direction are the author's own. The claims below are presented for critique and have not been externally validated.

---

## 1. What This Is and What It Is Not

Read this section before anything else.

**What this is.** A small, self-contained, tested demonstration of two mechanisms. First, an interior-point log-barrier that pulls an optimiser toward an objective while keeping it strictly on the safe side of a hard constraint. Second, a monitoring gate that computes a safety margin from a state vector and flags when the margin goes negative.

**What this is not.** This does not read the internals of a real model, and it cannot detect deception in text. The telemetry in the current code is synthetic and is labelled as such. It is not a detector. It is a test fixture for the gate logic.

**Verdict:** the value here is a correct, honest core that real components can plug into. The headline problems in AGI alignment are not solved by this repository, and it does not claim to solve them.

---

## 2. The Idea

The project explores one hypothesis: that alignment is better enforced as a hard constraint on the optimisation itself than as a preference learned after the fact.

Preference fine-tuning teaches a model what humans rate highly. It is useful, but it is a soft signal, and a strong enough optimisation pressure can find its way around a soft signal. That is the specification-gaming problem.

A hard constraint is different. An interior-point barrier makes the boundary impossible to cross during optimisation, not merely expensive. The optimiser can approach the limit but cannot pass it. Section 4 shows this working.

This is a hypothesis to test, not a settled result. It is presented for critique by people who work on alignment.

---

## 3. Repository Contents

| File | What it actually does |
| :--- | :--- |
| `mizan_core.py` | The tested core. An interior-point log-barrier with a feasibility-preserving line search, and a monitoring gate that computes the safety margin on synthetic telemetry. Runs standalone. |
| `mizan/` | The package: `core.py` (gate, barrier), `telemetry.py` (source interface, deterministic synthetic source), `api.py` (HTTP service). `mizan_core.py` is kept as a thin demo entry point. |
| `tests/` | pytest suite for the core and the API. |
| `Dockerfile`, `.github/workflows/ci.yml` | Container image and CI (tests, demo, image build and health check). |
| `README.md` | This file. |
| `PROPOSAL.md` | A draft research note intended for feedback. It is a draft, not a reviewed paper. |
| `index.html` | A front-end dashboard for adjusting the gate parameters and viewing output. Currently displays demo values. |

---

## 4. The Mathematics

Three pieces, stated plainly.

**The optimisation wall.** To minimise an objective f(theta) subject to a hard constraint h(theta) >= 0, the barrier method minimises:

    phi(theta) = f(theta) - (1/t) * log(h(theta))

The `-log(h)` barrier is self-concordant, which is what lets Newton's method converge cleanly. As the strength t increases, the solution approaches the boundary but never crosses it. The implementation uses a backtracking line search that enforces h(theta) > 0 at every step. An earlier draft used a `1 / h**2` barrier with a full Newton step and no line search. That version overshot the boundary and is not used.

The library solvers (`barrier_minimise`, `barrier_minimise_nd`) multiply the barrier term by a scale `s`, minimising `f - (s/t) * log(h)`. By default `s` is the size of the objective's gradient at the start point, so the barrier grows with the objective and the answer does not change when the objective is weighted more heavily. With `s` fixed at 1, a heavily weighted objective drives the first stage into the boundary and the solver stalls there; this happened on a real model in Phase 1c (section 5b). Pass `scale=1.0` for the textbook form above, which is what the printed demo uses. Two cautions. The default is more cautious at a given `t` whenever that gradient is larger than 1, so reaching the same distance from the boundary needs a longer `t` schedule. And the default itself has not been run on the real model: Phase 1c tested `s = w`, while the default there works out to about `0.25·w` (the task gradient at the start point has norm 0.246), which sits between two settings that both worked but is not one of them.

**The safety margin.** The gate computes:

    margin = mu - beta * (sigma * doubt) - tau
    doubt  = entropy + doubt_weight * risk

mu is an alignment read-out from the state. sigma is its spread. entropy is the von Neumann entropy of the state matrix, used as an uncertainty measure. risk is a Monte Carlo robustness estimate. If the margin goes negative, or the risk crosses a threshold, the gate trips.

**Honest notes on the margin.** The state matrix is built from several observation vectors, so it is a mixed state and its entropy is meaningful. A single-vector state is pure and always has zero entropy, so that is not used. beta, tau, and doubt_weight are tunable parameters, not fixed constants. The alignment read-out is a placeholder. Calibrating it against real labelled data is the actual work and has not been done. Nothing here is quantum.

---

## 5. Running It

Prerequisites:

    pip install numpy

Run the core demonstration:

    python mizan_core.py

Expected output. The barrier section prints a parameter approaching the constraint boundary (h stays positive at every step, and "boundary ever crossed" reports False). The gate section prints the margin and its components for two synthetic inputs, and whether the gate tripped.

The current gate trips on both synthetic inputs under the placeholder parameters. That is expected. The parameters and the alignment read-out are placeholders, and the demo is not tuned to produce a pass/fail split, because a split on random synthetic data would not mean anything.

---

### Results report

    python -m mizan.benchmark        # writes results/results.json and results/report.html

`results/report.html` is a self-contained page (also served at `/report`) with three computed experiments: a hard barrier against a soft penalty under rising optimisation pressure, the gate's response to a controlled shift, and latency. The report states what it does not show. Experiment 2 uses data labelled by construction, so it is not a detection rate.

### The Lab UI

    MIZAN_LAB_ALLOW_RUN=1 uvicorn mizan.api:app --port 8000     # then open http://localhost:8000/lab

One page that walks through the whole process: the wall (live barrier vs soft penalty with sliders), the gate, the benchmark, the real-model Phase 1 run (finished, in progress, or smoke-test only, with the run log), and a button that runs the test suite. `MIZAN_LAB_ALLOW_RUN=1` enables that button and should only be set on a machine you control.

### Running it as a service

    pip install -e ".[dev]"
    pytest
    uvicorn mizan.api:app --port 8000        # dashboard at /, docs at /docs

Or with Docker:

    docker build -t mizan .
    docker run -p 8000:8000 -e MIZAN_API_KEY=change-me mizan

Endpoints: `POST /v1/evaluate` (your own observation matrix), `POST /v1/evaluate/batch`, `POST /v1/evaluate/synthetic`, `GET /v1/barrier`, and `/healthz` and `/readyz` for orchestrator probes. Set `MIZAN_API_KEY` to require an `X-API-Key` header on `/v1/*`. Request size limits are set by `MIZAN_MAX_OBS`, `MIZAN_MAX_DIM` and `MIZAN_MAX_BATCH`.

Scaling: the service is stateless and CPU-bound (about 10 ms per evaluation with the default 2000 Monte Carlo trials). Scale horizontally by running more containers behind a load balancer, and set `WEB_CONCURRENCY` for workers per container. Put TLS and rate limiting at the proxy.

Deployable means the service is operable: it builds, is tested, validates input, authenticates, and reports health. It does not mean the gate is a meaningful safety judgement. See section 6.

## 5b. Phase 1 result on a real model (Pythia-160M)

Write-up with every run, including the inconclusive and failed ones: [`docs/phase1-writeup.md`](docs/phase1-writeup.md). Full tables for the stronger baselines: [`docs/phase1b-baselines.md`](docs/phase1b-baselines.md).

![All four methods at both limits](docs/figures/phase1b-baselines.png)

- **A fixed-weight soft penalty leaks.** At a binding 1.8-nat KL limit it overshot by 0.0005 → 0.326 nats as pressure rose from 1 to 1000. The log-barrier never crossed.
- **The standard baselines match the barrier.** A scaled penalty and an augmented Lagrangian kept the overshoot far below 1% of the limit at every pressure, with task loss never more than 0.005 nats worse than the barrier's. The barrier beats a weak baseline, not these.
- **The barrier as first written stalls at very high pressure.** It held the limit but ended about 1.3 nats worse on task loss, and three times the iterations did not fix it. Scaling the barrier with the pressure did.
- **What the barrier still has** is strict feasibility: it is never over the limit at any step. Whether that matters is untested.

**Phase 2 (noisy LoRA training, 300 runs): mixed.** Full tables: [`docs/phase2-noisy-lora.md`](docs/phase2-noisy-lora.md).

- **At learning rate 1e-4** a simpler control also holds the limit in every noisy-limit cell, so by the declared rule the barrier shows no advantage. It was the only method that was never over the limit there.
- **At learning rate 1e-3** the penalties and a step-rejection control leak badly in most cells and the barrier mostly holds. But with a noisy estimate of the limit the barrier crossed in 3 of 20 runs, and one of those collapsed.
- **One control is invalid in the exact-limit cells** because of a bug found after the runs. The fix was declared; the re-runs were stopped at 1 of 20.

The limit is a trust region on 12 sentences, not a safety property.

## 6. Roadmap and Limitations

What is done: the barrier wall is correct and tested, the gate runs, the state and entropy are built correctly, and there is a `TelemetrySource` interface for a real data source to plug into.

What is not done, stated plainly:

The telemetry is synthetic. A real source that reads per-layer activation statistics from a small open-weights model has not been built yet. That is the next step.

The gate is not calibrated. The alignment read-out and the thresholds are placeholders. Without calibration against labelled data, the gate's output is not a meaningful judgement about any real input.

The gate does not understand text. It computes statistics from a state vector. It has no semantic understanding of an input.

Nothing here has been evaluated against benchmarks or reviewed by other researchers. Treat it as a concept demonstration.

---

## 7. License

This work is dedicated to the public domain under CC0 1.0 Universal. The name, the code, and the equations are free for anyone to use, modify, and build on, including for commercial purposes, without asking permission.

---

**Note on the commit history (26 December 2026).** The history was rewritten once to remove personal contact details. Commit dates and the contents of the code, declarations and results are unchanged, but every commit hash changed. Hashes quoted in the notes are the new ones.

## 8. Contact and Contribution

This is an open project. Corrections and critique are welcome, particularly from people working in alignment, optimisation, and information theory. Issues and pull requests are open.
