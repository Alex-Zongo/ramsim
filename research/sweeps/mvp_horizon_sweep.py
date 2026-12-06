"""Tactical-layer sweep: MVP as an ATC-style advisory (branch terminal-procedures, 2026-12-04).

Settings, each on the scheduler_risk configuration (130 flights/h, 6 h) with
the terminal procedure on, so MVP is judged on the traffic it is responsible
for (the procedure separates holding, joining and approach):
  ref      : the paper's MVP -- detect 180 s, act at t_cpa <= 60 s, act on the
             first detection, bare 600 m zone, re-solve every 8 s;
  H<h>_m<m>: detect AND act over the same horizon h (60/120/180/300 s), act
             only on a conflict confirmed on 2 consecutive updates, lateral
             protection zone 600 m x m (1.0/1.1/1.2), one advisory per
             encounter held until it clears (re-solved on a new intruder or if
             the conflict persists 30 s).

    uv run python research/sweeps/mvp_horizon_sweep.py --seeds 5 6 7 --jobs 10
    uv run python research/sweeps/mvp_horizon_sweep.py --seeds 5 6 7 8 9 10 11 12 13 14 \
        --settings ref H120_m1.0 H180_m1.0 --tag mvp_horizon_s10 --jobs 10
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "mvp_horizon_2026-12-04")

SETTINGS = {"ref": {}}
for h in (60, 120, 180, 300):
    for m in (1.0, 1.1, 1.2):
        SETTINGS[f"H{h}_m{m}"] = dict(lookahead_s=float(h), tactical_horizon_s=float(h),
                                      confirm_cycles=2, detect_margin=m,
                                      advisory_mode=True)
NETS = [("tn_vhatt", "direct"), ("tn_vhatt_routed", "routed")]
STRATS = ("terminal", "rbs")
KEEP = ["served_pct", "n_intrusions", "intr_within_600m", "n_resolutions",
        "hold_min", "pct_arr_below_reserve"]


def one(args):
    name, net, tag, strat, seed = args
    os.environ["RAMSIM_TERMINAL_PROC"] = "1"
    import ramsim.network_sim as ns
    import scheduler_risk as sr
    over = SETTINGS[name]
    orig_sp, orig_run = ns.SimParams, ns.NetworkSim.run
    cap = {}

    def SP(**kw):
        kw.update(over)
        return orig_sp(**kw)

    def run(self, *a, **k):
        r = orig_run(self, *a, **k)
        cap["sim"], cap["r"] = self, r
        return r
    ns.SimParams, ns.NetworkSim.run = SP, run
    try:
        row = sr.one((net, tag, strat, seed, 130.0))[0]
    finally:
        ns.SimParams, ns.NetworkSim.run = orig_sp, orig_run
    sim = cap["sim"]
    r = cap["r"] if isinstance(cap["r"], dict) else vars(cap["r"])
    ev = sim.events_df()
    out = dict(setting=name, config=tag, strategic=strat, seed=seed)
    out.update({k: row.get(k) for k in KEEP})
    out["manoeuvre_wh_per_manoeuvred"] = r.get("manoeuvre_energy_wh", 0.0)
    out["manoeuvre_pct_energy"] = r.get("manoeuvre_energy_pct", 0.0)
    out["mean_energy_kwh"] = r.get("mean_energy_kwh", 0.0)
    out["n_saturated"] = int((ev.kind == "resolution_saturated").sum()) if len(ev) else 0
    out["n_los_energy"] = int((ev.kind == "los_energy").sum()) if len(ev) else 0
    it = ev[ev.kind == "intrusion"] if len(ev) else ev
    out["los_min_sep_m"] = float(it.sep_m.min()) if len(it) else None
    out["los_median_sep_m"] = float(it.sep_m.median()) if len(it) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--tag", default="mvp_horizon")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, n, t, st, seed) for s in a.settings for n, t in NETS
            for st in STRATS for seed in a.seeds]
    with ProcessPoolExecutor(a.jobs) as ex:
        d = pd.DataFrame(list(ex.map(one, jobs)))
    d.to_csv(os.path.join(OUT, a.tag + ".csv"), index=False)
    cols = KEEP + ["manoeuvre_pct_energy", "mean_energy_kwh", "n_saturated",
                   "los_median_sep_m"]
    g = d.groupby(["config", "strategic", "setting"])[cols].mean().round(2)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    txt = g.to_string()
    open(os.path.join(OUT, a.tag + ".md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
