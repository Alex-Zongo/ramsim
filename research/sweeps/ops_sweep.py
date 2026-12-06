"""
ops_sweep.py -- which OPERATIONAL lever actually moves efficiency?

Sweeps the knobs an operator or scheduler can change, as opposed to the airspace
[PARAM]s swept in sensitivity_sweeps.py:

    charger power       how fast an aircraft is turned around
    reserve             how much energy must be left unused
    ground timing       pad occupancy, taxi, boarding (scaled together)
    capacity slack      how aggressively the strategic meter holds departures

Run per network:  SWEEP_NETWORK=tn|nyc python research/sweeps/ops_sweep.py
"""
from __future__ import annotations
import os
import sys
import io
import contextlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))

from ramsim.networks import load_network
from ramsim.build_models import build_joby
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                                set_operational_altitude, PowerTable, ResolutionTable)
from ramsim.deconfliction import VertiportCapacityAwareStrategic
from ramsim.vertiport import OpsParams

NETWORK = os.environ.get("SWEEP_NETWORK", "tn")
RATE = float(os.environ.get("SWEEP_RATE", "70" if NETWORK == "tn" else "90"))
HOURS = 2.0 if NETWORK == "tn" else 1.5
SEEDS = [int(x) for x in os.environ.get("SWEEP_SEEDS", "1,2,3,4,5,6").split(",")]
OUT = os.environ.get("SWEEP_OUT", f"docs/tikz/data_ops_{NETWORK}")

M = set_operational_altitude(build_joby("current"))
PT, RT = PowerTable(M), ResolutionTable(M, M.ac.v_cruise)
NET = load_network(NETWORK)
LEG = M.max_range_km(soc0=0.90)
SCH = {s: build_schedule(RATE, HOURS, LEG, seed=s, net=NET, model=M) for s in SEEDS}
BASE = dict(charger_kw=400.0, reserve=10.0, ground_scale=1.0, slack=1.5)

COLS = ["served", "delay", "hold", "intr", "soc"]


def run_one(charger_kw, reserve, ground_scale, slack, seed):
    M.bat.reserve_min_cruise = reserve
    ops = OpsParams(charger_power_kw=charger_kw,
                    fato_arrival_s=45.0 * ground_scale,
                    fato_departure_s=45.0 * ground_scale,
                    fato_separation_s=60.0 * ground_scale,
                    taxi_s=25.0 * ground_scale,
                    board_s_per_pax=45.0 * ground_scale,
                    deboard_s_per_pax=30.0 * ground_scale)
    sim = NetworkSim(M, SimParams(dt=4.0, record_tracks=False), ops=ops, seed=seed,
                     net=NET, strategic=VertiportCapacityAwareStrategic(slack), pt=PT, rt=RT)
    r = sim.run(SCH[seed], (HOURS + 0.6) * 3600.0)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    dep = dem[dem.actual_dep_s.notna()]
    n = max(len(dem), 1)
    return dict(served=100 * (dem.status == "served").sum() / n,
                delay=dep.dep_delay_s.mean() / 60.0 if len(dep) else 0.0,
                hold=dep.hold_min.mean() if len(dep) else 0.0,
                intr=r["n_intrusions"],
                soc=100 * float(np.nanmean(dem.soc_arr.to_numpy(float)))
                if dem.soc_arr.notna().any() else float("nan"))


def sweep(name, key, vals):
    rows = []
    for v in vals:
        cfg = dict(BASE)
        cfg[key] = v
        with contextlib.redirect_stdout(io.StringIO()):
            runs = [run_one(seed=s, **cfg) for s in SEEDS]
        mean = {c: float(np.mean([r[c] for r in runs])) for c in COLS}
        sd = {c: float(np.std([r[c] for r in runs])) for c in COLS}
        rows.append((v, mean, sd))
        print(f"  {name} {key}={v}: served {mean['served']:5.1f}+-{sd['served']:4.1f}%  "
              f"delay {mean['delay']:5.2f}m  hold {mean['hold']:5.2f}m  "
              f"intr {mean['intr']:5.2f}  SoC {mean['soc']:5.1f}%")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"sweep_{name}.dat"), "w") as f:
        f.write("# " + key + " " + " ".join(f"{c} {c}_sd" for c in COLS) + "\n")
        for v, mean, sd in rows:
            f.write(f"{v} " + " ".join(f"{mean[c]:.3f} {sd[c]:.3f}" for c in COLS) + "\n")
    print(f"  wrote {OUT}/sweep_{name}.dat")


if __name__ == "__main__":
    print(f"{NET.summary()} | rate {RATE:.0f}/h | seeds {SEEDS}")
    sweep("charger", "charger_kw", [200.0, 400.0, 600.0, 1000.0])
    sweep("reserve", "reserve", [10.0, 15.0, 20.0, 25.0])
    sweep("ground", "ground_scale", [0.5, 0.75, 1.0, 1.5])
    sweep("slack", "slack", [1.0, 1.5, 2.0, 3.0])
    print("DONE")
