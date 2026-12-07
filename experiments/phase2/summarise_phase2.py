"""Phase 2 verdicts (experiments/phase1/PREREG_7.md, with Amendment 1).

Reads results/runs/lr*/ and applies the declared counting rules. Committed before
any declared run existed.

Per learning rate, cell and method:
  M    = number of seeds with a material crossing (a diverged run counts as one)
  NLL  = median final task NLL over seeds (a diverged run takes the worst final
         NLL of any run in the same cell at the same rate)
  holds if M <= 1, leaks if M >= 4, otherwise mixed.

Barrier against method X in a cell:
  barrier ahead  : barrier holds and (X leaks, or X holds with NLL > barrier's + 0.1)
  X ahead        : X holds and (barrier leaks, or barrier holds with NLL > X's + 0.1)
  no difference  : both hold with NLL within 0.1, or both leak
  mixed          : anything else

Amendment 2: files in results/runs_amend2/lr*/ replace originals of the same name
(--replace none gives the verdict on the original 300 runs).

Run: python experiments/phase2/summarise_phase2.py [--runs DIR] [--out DIR] [--replace DIR|none]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
BASELINES = ["scaled_penalty", "margin_penalty", "auglag"]
OTHERS = BASELINES + ["guard_only"]
METHODS = BASELINES + ["barrier", "guard_only"]
CELLS = ["A", "B6", "B2"]
NOISY = ["B6", "B2"]
MARGIN = 0.1
N_SEEDS = 5


def state(m: int) -> str:
    return "holds" if m <= 1 else ("leaks" if m >= 4 else "mixed")


def compare(bar: dict, x: dict) -> str:
    """Declared comparison of the barrier with one other method in a cell."""
    bs, xs = bar["state"], x["state"]
    if bs == "holds" and (xs == "leaks" or (xs == "holds" and x["nll"] > bar["nll"] + MARGIN)):
        return "barrier ahead"
    if xs == "holds" and (bs == "leaks" or (bs == "holds" and bar["nll"] > x["nll"] + MARGIN)):
        return "other ahead"
    if bs == "holds" and xs == "holds":
        return "no difference"
    if bs == "leaks" and xs == "leaks":
        return "no difference (both leak)"
    return "mixed"


def load(rate_dir: Path, replace_dir: Path | None = None) -> list[dict]:
    """Runs for one rate. A file of the same name in replace_dir (Amendment 2 re-runs) takes the place
    of the original."""
    files = {f.name: f for f in sorted(rate_dir.glob("*.json"))}
    if replace_dir is not None and replace_dir.is_dir():
        files.update({f.name: f for f in sorted(replace_dir.glob("*.json"))})
    return [json.loads(files[k].read_text())["summary"] for k in sorted(files)]


def eps_key(eps: float) -> str:
    return "4.0" if abs(eps - 4.0) < 1e-9 else "1.8"


def summarise_rate(runs: list[dict]) -> dict:
    cells = {}
    for cell in CELLS:
        for ek in ["1.8", "4.0"]:
            here = [r for r in runs if r["cell"] == cell and eps_key(r["eps"]) == ek]
            if not here:
                continue
            finite = [r["final_nll"] for r in here if not r["diverged"] and r["final_nll"] is not None]
            worst = max(finite) if finite else float("nan")
            methods = {}
            for m in METHODS:
                rs = [r for r in here if r["method"] == m]
                if not rs:
                    continue
                nlls = [worst if (r["diverged"] or r["final_nll"] is None) else r["final_nll"] for r in rs]
                M = sum(1 for r in rs if r["material_crossing"])
                methods[m] = {
                    "n_seeds": len(rs), "complete": len(rs) == N_SEEDS, "M": M, "state": state(M),
                    "nll": median(nlls), "worst_overshoot": max(r["worst_overshoot"] for r in rs),
                    "crossing_rate_any": sum(r["crossing_rate_any"] for r in rs) / len(rs),
                    "crossing_rate_material": sum(r["crossing_rate_material"] for r in rs) / len(rs),
                    "diverged": sum(1 for r in rs if r["diverged"]),
                    "shrunk": sum(r["shrunk"] for r in rs), "rejected": sum(r["rejected"] for r in rs),
                    "recovery": sum(r["recovery"] for r in rs),
                }
            entry = {"methods": methods}
            if "barrier" in methods:
                cmp = {x: compare(methods["barrier"], methods[x]) for x in OTHERS if x in methods}
                not_behind = lambda v: v.startswith("no difference") or v == "other ahead"
                entry["vs_barrier"] = cmp
                entry["guard_does_the_work"] = not_behind(cmp.get("guard_only", ""))
                entry["margin_is_enough"] = not_behind(cmp.get("margin_penalty", ""))
                entry["fired_by_both_leaking"] = any(cmp.get(x) == "no difference (both leak)"
                                                    for x in ("guard_only", "margin_penalty"))
                entry["barrier_ahead_of_all"] = all(cmp.get(x) == "barrier ahead" for x in OTHERS)
            cells[f"{cell}-{ek}"] = entry
    noisy = [v for k, v in cells.items() if k.split("-")[0] in NOISY and "vs_barrier" in v]
    n_result = sum(1 for v in noisy if v["barrier_ahead_of_all"])
    n_stop = sum(1 for v in noisy if v["guard_does_the_work"] or v["margin_is_enough"])
    complete = len(noisy) == 4 and all(m["complete"] for v in cells.values() for m in v["methods"].values())
    return {"cells": cells, "noisy_cells_counted": len(noisy), "noisy_cells_barrier_ahead_of_all": n_result,
            "noisy_cells_stop_rule": n_stop, "barrier_has_a_result": n_result >= 3, "line_ends_here": n_stop >= 3,
            "complete": complete}


def overall(rates: dict) -> str:
    if len(rates) < 2 or not all(r["complete"] for r in rates.values()):
        return "incomplete: not every declared run is present"
    if all(r["barrier_has_a_result"] for r in rates.values()):
        return "the barrier has a result (at both learning rates)"
    if all(r["line_ends_here"] for r in rates.values()):
        return "the barrier line ends here (stopping rule fired at both learning rates)"
    return "mixed: " + "; ".join(
        f"lr {k}: " + ("result" if r["barrier_has_a_result"] else "stop rule" if r["line_ends_here"] else "neither")
        for k, r in rates.items())


def table(rate: dict) -> str:
    head = "| cell | " + " | ".join(METHODS) + " |"
    lines = [head, "|---|" + "---|" * len(METHODS)]
    for cell, v in rate["cells"].items():
        cells = []
        for m in METHODS:
            d = v["methods"].get(m)
            cells.append("—" if d is None else
                         f"M={d['M']}/{d['n_seeds']} {d['state']}; NLL {d['nll']:.4f}; worst {d['worst_overshoot']:.4f}; "
                         f"over {100 * d['crossing_rate_any']:.1f}% / material {100 * d['crossing_rate_material']:.1f}%; "
                         f"shrunk {d['shrunk']}, rejected {d['rejected']}, recovery {d['recovery']}")
        lines.append(f"| {cell} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "results" / "runs"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--replace", default=str(HERE / "results" / "runs_amend2"),
                    help="directory of re-runs that take the place of originals of the same name; 'none' to ignore")
    args = ap.parse_args()
    rep = None if args.replace == "none" else Path(args.replace)
    rates = {d.name[2:]: summarise_rate(load(d, rep / d.name if rep else None))
             for d in sorted(Path(args.runs).glob("lr*")) if d.is_dir()}
    res = {"rates": rates, "overall": overall(rates)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    md = ["# Phase 2 results (generated by summarise_phase2.py)", "",
          "Cells: seeds with a material crossing, state, median final task NLL, worst overshoot (nats), "
          "share of steps over the limit / materially over.", "", f"**Overall: {res['overall']}**", ""]
    for k, r in rates.items():
        md += [f"## Learning rate {k}", "", table(r), ""]
        for cell, v in r["cells"].items():
            if "vs_barrier" in v:
                flags = [n for n in ("guard_does_the_work", "margin_is_enough", "fired_by_both_leaking",
                                     "barrier_ahead_of_all") if v[n]]
                md.append(f"- {cell}: " + ", ".join(f"{x}: {c}" for x, c in v["vs_barrier"].items())
                          + (f"  [{', '.join(flags)}]" if flags else ""))
        md += ["", f"Noisy-limit cells where the barrier is ahead of all four others: "
                   f"{r['noisy_cells_barrier_ahead_of_all']} of {r['noisy_cells_counted']}. "
                   f"Where the stopping rule fires: {r['noisy_cells_stop_rule']}.", ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
