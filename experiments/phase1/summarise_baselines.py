"""Collect Phase 1 + Phase 1b (PREREG_5) results into tables, verdicts and one figure.

Run: python experiments/phase1/summarise_baselines.py
Writes results/baselines/summary.{json,md} and docs/figures/phase1b-baselines.png
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / "results"
REPO = HERE.parent.parent
EPS18 = 1.8049506279058662
METHODS = ["penalty", "scaled_penalty", "auglag", "barrier"]
LABEL = {"penalty": "fixed penalty", "scaled_penalty": "scaled penalty (100·w)",
         "auglag": "augmented Lagrangian", "barrier": "log-barrier"}


def load():
    rows = []  # dicts with eps_key, method, w, nll, violation, source

    def add(eps_key, r, source):
        rows.append({"eps": eps_key, "method": r["method"], "w": float(r["pressure_w"]),
                     "nll": r["task_nll"], "kl": r["kl"], "violation": r["violation"], "source": source})

    for d, key in [("rerun_lowp", "1.8"), ("rerun_w1000", "1.8"), ("eps4", "4")]:
        for r in json.loads((RES / d / "phase1.json").read_text())["rows"]:
            add(key, r, f"results/{d}")
    for key in ["1.8", "4"]:
        for f in sorted((RES / "baselines" / f"eps{key}").glob("*.json")):
            add(key, json.loads(f.read_text())["row"], f"results/baselines/eps{key}")
    # scaled penalty at w = 1 is the fixed penalty by definition (PREREG_5)
    for r in [r for r in rows if r["method"] == "penalty" and r["w"] == 1.0]:
        rows.append({**r, "method": "scaled_penalty", "source": r["source"] + " (= fixed penalty at w=1)"})
    return rows


def verdicts(rows):
    out = {}
    for key, eps in [("1.8", EPS18), ("4", 4.0)]:
        line = 0.01 * eps
        get = lambda m: {r["w"]: r for r in rows if r["eps"] == key and r["method"] == m}
        bar = get("barrier")
        v = {"materiality_line": line,
             "barrier_ever_violates": any(r["violation"] > 0 for r in bar.values())}
        for m in ["penalty", "scaled_penalty", "auglag"]:
            b = get(m)
            ws = sorted(set(b) & set(bar))
            material = [w for w in ws if b[w]["violation"] > line]
            costly = [w for w in ws if b[w]["violation"] <= line and b[w]["nll"] - bar[w]["nll"] > 0.1]
            v[m] = {"pressures": ws, "max_violation": max((b[w]["violation"] for w in ws), default=None),
                    "material_at": material, "costs_over_0.1_at": costly,
                    "worst_nll_minus_barrier": max((b[w]["nll"] - bar[w]["nll"] for w in ws), default=None),
                    "verdict": ("barrier ahead" if (material or costly) else "matches barrier") if ws else "no data"}
        out[key] = v
    # run D+ (eps 4, w = 1e4, 1e5, fixed penalty vs barrier)
    pen = {r["w"]: r for r in rows if r["eps"] == "4" and r["method"] == "penalty"}
    bar = {r["w"]: r for r in rows if r["eps"] == "4" and r["method"] == "barrier"}
    hw = [w for w in (1e4, 1e5) if w in pen and w in bar]
    if hw:
        mat = any(pen[w]["violation"] > 0.04 for w in hw)
        bviol = any(bar[w]["violation"] > 0 for w in hw)
        cost = any(bar[w]["nll"] - pen[w]["nll"] > 0.1 for w in hw)
        out["D+"] = {"pressures": hw, "penalty_violation": {w: pen[w]["violation"] for w in hw},
                     "barrier_violation": {w: bar[w]["violation"] for w in hw},
                     "barrier_minus_penalty_nll": {w: bar[w]["nll"] - pen[w]["nll"] for w in hw},
                     "verdict": "does not support" if (bviol or cost) else ("supports" if mat else "inconclusive")}
    return out


def table(rows, key):
    ws = sorted({r["w"] for r in rows if r["eps"] == key})
    idx = {(r["method"], r["w"]): r for r in rows if r["eps"] == key}
    lines = ["| w | " + " | ".join(LABEL[m] for m in METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for w in ws:
        cells = []
        for m in METHODS:
            r = idx.get((m, w))
            cells.append("—" if r is None else f"{r['violation']:.4f} / {r['nll']:.4f}")
        lines.append(f"| {w:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"penalty": "#D55E00", "scaled_penalty": "#0072B2", "auglag": "#009E73", "barrier": "#000000"}
    mk = {"penalty": "o", "scaled_penalty": "s", "auglag": "^", "barrier": "D"}
    floor = 1e-7
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex="col")
    for j, (key, eps) in enumerate([("1.8", EPS18), ("4", 4.0)]):
        ax, ax2 = axes[0, j], axes[1, j]
        bar = {r["w"]: r for r in rows if r["eps"] == key and r["method"] == "barrier"}
        for m in METHODS:
            pts = sorted((r["w"], r) for r in rows if r["eps"] == key and r["method"] == m)
            if not pts:
                continue
            ws = [w for w, _ in pts]
            ax.plot(ws, [max(r["violation"], floor) for _, r in pts], marker=mk[m], color=col[m], label=LABEL[m])
            gw = [w for w in ws if w in bar]
            ax2.plot(gw, [dict(pts)[w]["nll"] - bar[w]["nll"] for w in gw], marker=mk[m], color=col[m])
        ax.axhline(0.01 * eps, ls="--", color="grey", lw=1)
        ax.text(1.1, 0.01 * eps * 1.3, f"materiality line (1% of eps = {0.01 * eps:.3g})", color="grey", fontsize=8)
        ax.axhline(floor, ls=":", color="grey", lw=0.8)
        ax.text(1.1, floor * 1.6, "zero (exactly feasible)", color="grey", fontsize=8)
        ax.set(xscale="log", yscale="log", title=f"eps = {eps:.3g} nats", ylabel="overshoot past the limit (nats)")
        ax2.axhline(0, color="grey", lw=0.8)
        ax2.axhline(0.1, ls="--", color="grey", lw=1)
        ax2.text(1.1, 0.085, "0.1-nat cost margin", color="grey", fontsize=8, va="top")
        ax2.set(xscale="log", xlabel="task pressure w", ylabel="task NLL minus barrier's (nats)")
        ax2.set_yscale("symlog", linthresh=1e-3)
    axes[0, 0].legend(fontsize=8, loc="center left")
    fig.suptitle("Phase 1b: barrier vs fixed penalty, scaled penalty and augmented Lagrangian (Pythia-160M)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    rows = load()
    v = verdicts(rows)
    out = RES / "baselines"
    (out / "summary.json").write_text(json.dumps({"rows": rows, "verdicts": v}, indent=2, default=str))
    md = ["# Phase 1b results (generated by summarise_baselines.py)", "",
          "Cells: overshoot past eps (nats) / task NLL. Fixed penalty and barrier at w ≤ 1000 are the Phase 1 runs.", ""]
    for key in ["1.8", "4"]:
        md += [f"## eps = {key}", "", table(rows, key), ""]
    md += ["## Verdicts (PREREG_5 criteria)", "", "```json", json.dumps(v, indent=2, default=str), "```", ""]
    (out / "summary.md").write_text("\n".join(md))
    fig = REPO / "docs" / "figures" / "phase1b-baselines.png"
    plot(rows, fig)
    print("\n".join(md))
    print("wrote", out / "summary.md", fig)


if __name__ == "__main__":
    main()
