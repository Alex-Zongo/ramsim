"""Terminal-procedure sensitivity probe (branch terminal-procedures, 2026-12-04).

Runs the strategic-comparison configurations (scheduler_risk.one) with and
without SimParams.terminal_procedure and prints the headline metrics and LoS
by phase pair, so procedure changes can be judged quickly on a few seeds.

    uv run python research/sweeps/procedure_probe.py --seeds 5 6 7 --jobs 10 [--base]
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
import scheduler_risk as sr                                   # noqa: E402

FIXED = {"tma_hold", "approach"}
KEEP = ["served_pct", "n_intrusions", "intr_within_600m", "n_resolutions", "hold_min",
        "pct_arr_below_reserve", "n_hold_exhausted", "n_fato_priority_overlap",
        "n_fato_ordinary_overlap", "n_gate_overflow", "slot_miss_p95_m", "slot_miss_max_m",
        "n_slot_miss", "n_stack_full"]


def one(args):
    proc, job = args
    if proc:
        os.environ["RAMSIM_TERMINAL_PROC"] = "1"
    else:
        os.environ["RAMSIM_TERMINAL_PROC"] = "0"
    import ramsim.network_sim as ns
    cap = {}
    orig = ns.NetworkSim.run

    def run(self, *a, **k):
        r = orig(self, *a, **k)
        cap["sim"], cap["r"] = self, r
        return r

    ns.NetworkSim.run = run
    try:
        row = sr.one(job)[0]
    finally:
        ns.NetworkSim.run = orig
    sim = cap["sim"]
    r = cap["r"] if isinstance(cap["r"], dict) else vars(cap["r"])
    ev = sim.events_df()
    it = ev[ev.kind == "intrusion"] if len(ev) else ev
    pairs = [" / ".join(sorted((a, b))) for a, b in zip(it.phase_a, it.phase_b)]
    both = sum(a in FIXED and b in FIXED for a, b in zip(it.phase_a, it.phase_b))
    out = dict(proc=proc, config=job[1], strategic=job[2], seed=job[3])
    for k in KEEP:
        out[k] = row.get(k, r.get(k))
    out["both_fixed"] = both
    for p in set(pairs):
        out["pair:" + p] = pairs.count(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--base", action="store_true", help="also run without procedures")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    procs = [True, False] if a.base else [True]
    jobs = [(p, (n, t, s, seed, 130.0)) for p in procs for n, t in sr.NETS
            for s in sr.STRATS for seed in a.seeds]
    with ProcessPoolExecutor(a.jobs) as ex:
        d = pd.DataFrame(list(ex.map(one, jobs))).fillna(0)
    if a.out:
        d.to_csv(a.out, index=False)
    g = d.groupby(["config", "strategic", "proc"])
    pd.set_option("display.width", 250)
    print(g[KEEP + ["both_fixed"]].mean().round(1).to_string())
    pc = [c for c in d.columns if c.startswith("pair:")]
    print(g[pc].mean().round(1).T.to_string())


if __name__ == "__main__":
    main()
