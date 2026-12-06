"""
ops_sweep_real.py -- the operational-lever sweep run on the ACTUAL filed schedules
rather than synthetic Poisson demand.

WHY SEPARATELY FROM ops_sweep.py. Synthetic demand is smooth and range-filtered by
construction: build_schedule only emits legs the vehicle can fly. The real Task 4A
schedule is neither -- 66% of its TN legs exceed range and expand into multi-hop
chains, and every agent departs at t=0. Those two properties sit UPSTREAM of every
lever swept here, so the synthetic answer ("only reserve matters on TN") may not
survive contact with the filed schedule. This script checks that.

    SWEEP_NETWORK=tn  python research/sweeps/ops_sweep_real.py
    SWEEP_NETWORK=nyc python research/sweeps/ops_sweep_real.py

Single run per point: the schedule is fixed, so there is no seed to average over.
Report differences between points, not error bars.
"""
from __future__ import annotations
import os
import sys
import io
import json
import contextlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))

from ramsim.networks import load_network
from ramsim.build_models import build_joby
from ramsim.network_sim import (NetworkSim, SimParams, load_agent_schedule,
                                set_operational_altitude, PowerTable, ResolutionTable)
from ramsim.deconfliction import VertiportCapacityAwareStrategic
from ramsim.vertiport import OpsParams
from ramsim.fleet import AnticipatoryDispatcher

NETWORK = os.environ.get("SWEEP_NETWORK", "tn")
SCHEDULE = os.environ.get("SWEEP_SCHEDULE", {
    "tn": "examples/schedule_sample_tn_1.json",
    "nyc": "examples/schedule_nyc.json"}[NETWORK])
OUT = os.environ.get("SWEEP_OUT", f"docs/tikz/data_real_{NETWORK}")

M = set_operational_altitude(build_joby("current"))
PT, RT = PowerTable(M), ResolutionTable(M, M.ac.v_cruise)
NET = load_network(NETWORK)
BASE = dict(charger_kw=400.0, reserve=10.0, ground_scale=1.0, slack=1.5)
COLS = ["served", "served_of_filed", "delay", "hold", "intr", "soc", "flown"]

with open(SCHEDULE) as f:
    N_FILED = sum(len(a["segments"]) for a in json.load(f))


def run_one(charger_kw, reserve, ground_scale, slack):
    M.bat.reserve_min_cruise = reserve
    codes = {c for c in NET.codes}
    sched, fleet, _ = load_agent_schedule(
        SCHEDULE, code_map={c: c.strip().upper() for c in
                            {s[k] for a in json.load(open(SCHEDULE))
                             for s in a["segments"] for k in ("origin", "destination")}},
        model=M, net=NET)
    hours = max(t for t, *_ in sched) / 3600.0 + 0.6
    ops = OpsParams(charger_power_kw=charger_kw,
                    fato_arrival_s=45.0 * ground_scale,
                    fato_departure_s=45.0 * ground_scale,
                    fato_separation_s=60.0 * ground_scale,
                    taxi_s=25.0 * ground_scale,
                    board_s_per_pax=45.0 * ground_scale,
                    deboard_s_per_pax=30.0 * ground_scale)
    sp = SimParams(dt=4.0, record_tracks=False, fleet_size=fleet,
                   fleet_repositioning=True)
    sim = NetworkSim(M, sp, ops=ops, seed=1, net=NET,
                     strategic=VertiportCapacityAwareStrategic(slack),
                     dispatcher=AnticipatoryDispatcher(), pt=PT, rt=RT)
    r = sim.run(sched, hours * 3600.0)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    dep = dem[dem.actual_dep_s.notna()]
    n = max(len(dem), 1)
    served = int((dem.status == "served").sum())
    return dict(served=100 * served / n,
                served_of_filed=100 * served / N_FILED,
                delay=dep.dep_delay_s.mean() / 60.0 if len(dep) else 0.0,
                hold=dep.hold_min.mean() if len(dep) else 0.0,
                intr=r["n_intrusions"],
                soc=100 * float(np.nanmean(dem.soc_arr.to_numpy(float)))
                if dem.soc_arr.notna().any() else float("nan"),
                flown=len(dem))


def sweep(name, key, vals):
    rows = []
    for v in vals:
        cfg = dict(BASE)
        cfg[key] = v
        with contextlib.redirect_stdout(io.StringIO()):
            m = run_one(**cfg)
        rows.append((v, m))
        print(f"  {name} {key}={v}: served {m['served']:5.1f}% of flown "
              f"({m['served_of_filed']:5.1f}% of {N_FILED} filed)  "
              f"delay {m['delay']:6.2f}m  hold {m['hold']:5.2f}m  "
              f"intr {m['intr']:4.0f}  SoC {m['soc']:5.1f}%  flown {m['flown']}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"sweep_{name}.dat"), "w") as f:
        f.write("# " + key + " " + " ".join(COLS) + "\n")
        for v, m in rows:
            f.write(f"{v} " + " ".join(f"{m[c]:.3f}" for c in COLS) + "\n")
    print(f"  wrote {OUT}/sweep_{name}.dat")


if __name__ == "__main__":
    print(f"{NET.summary()}")
    print(f"schedule {SCHEDULE}: {N_FILED} filed segments")
    sweep("charger", "charger_kw", [200.0, 400.0, 600.0, 1000.0])
    sweep("reserve", "reserve", [10.0, 15.0, 20.0, 25.0])
    sweep("ground", "ground_scale", [0.5, 0.75, 1.0, 1.5])
    sweep("slack", "slack", [1.0, 1.5, 2.0, 3.0])
    print("DONE")
