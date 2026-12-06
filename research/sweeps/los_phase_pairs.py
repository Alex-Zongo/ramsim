"""LoS by the PHASE PAIR of the two aircraft (2026-12-04).

The tactical layer does not resolve a pair whose aircraft are both holding or
on approach (procedurally separated; network_sim.py, step 4). This counts,
for the strategic-comparison runs (T3: both designs x three schedulers x the
paper's seeds, 130/h), how many LoS are such pairs -- encounters nothing
tries to prevent -- against pairs with at least one transiting aircraft.
Same runs as scheduler_risk.py; n_intrusions is checked against its CSV.

    uv run python research/sweeps/los_phase_pairs.py --jobs 10
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import scheduler_risk as sr                                   # noqa: E402

OUT = os.environ.get("RAMSIM_OUT") or os.path.join(
    ROOT, "research", "sweeps", "out", "seeds10_checkfix_2026-12-03")
FIXED = {"tma_hold", "approach"}


def one(args):
    network, tag, strat, seed, rate = args
    import ramsim.network_sim as ns
    captured = {}
    orig = ns.NetworkSim.run

    def run(self, *a, **k):
        r = orig(self, *a, **k)
        captured["sim"] = self
        return r

    ns.NetworkSim.run = run
    try:
        sr.one(args)
    finally:
        ns.NetworkSim.run = orig
    sim = captured["sim"]
    ev = sim.events_df()
    it = ev[ev.kind == "intrusion"] if len(ev) else ev
    rows = []
    for a, b in zip(it.phase_a, it.phase_b):
        rows.append(dict(config=tag, strategic=strat, seed=seed,
                         pair=" / ".join(sorted((a, b))),
                         both_fixed=(a in FIXED and b in FIXED)))
    return rows, dict(config=tag, strategic=strat, seed=seed, n=len(it))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(n, t, s, seed, 130.0) for n, t in sr.NETS for s in sr.STRATS
            for seed in sr.SEEDS]
    rows, tots = [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r, t in ex.map(one, jobs):
            rows += r
            tots.append(t)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "los_phase_pairs.csv"), index=False)
    tot = pd.DataFrame(tots)
    ref = pd.read_csv(os.path.join(OUT, "scheduler_risk.csv"))
    chk = tot.merge(ref[["config", "strategic", "seed", "n_intrusions"]],
                    on=["config", "strategic", "seed"])
    bad = chk[chk.n != chk.n_intrusions]
    print(f"checked {len(chk)} runs against scheduler_risk.csv: {len(bad)} mismatches")
    g = d.groupby(["config", "strategic"])
    s = pd.DataFrame({"LoS_per_run": g.size() / len(sr.SEEDS),
                      "both_fixed_pct": 100 * g.both_fixed.mean()}).round(1)
    print(s.to_string())
    p = (d.groupby(["config", "strategic", "pair"]).size() / len(sr.SEEDS)).round(1)
    print(p.to_string())
    with open(os.path.join(OUT, "los_phase_pairs.md"), "w") as fh:
        fh.write("# LoS by phase pair (T3 runs, 130/h)\n\n"
                 "both_fixed = both aircraft holding or on approach "
                 "(not acted on by the tactical layer)\n\n")
        fh.write(s.to_string() + "\n\n" + p.to_frame("per_run").to_string() + "\n")


if __name__ == "__main__":
    main()
