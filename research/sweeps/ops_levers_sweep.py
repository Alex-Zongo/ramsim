"""
ops_levers_sweep.py
===================
Which operational lever actually moves the outcome — on all four configurations.

REPLACES ops_sweep.py, which ran one network per invocation through an
environment variable, on the pre-recalibration vehicle and a 10-minute
reserve. The levers are the ones an operator or scheduler controls, as
distinct from the airspace parameters in separation_sweep.py.

  charger_kw     how fast an aircraft is turned around. The charger is the
                 binding resource in the accept rate, so this is the one with
                 a direct line to throughput.
  reserve_min    how much energy is held back. 20 min is the FAA powered-lift
                 SFAR VFR requirement; the sweep shows what the rule costs.
  ground_scale   pad occupancy, taxi and boarding times, scaled together.
  cruise_kt      the operating cruise speed, now a per-route input. Faster
                 buys block time and costs energy and range.

Writes a tidy CSV; research/figures/make_tikz_ops.py draws from it.

USAGE
    python research/sweeps/ops_levers_sweep.py --out research/sweeps/out
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import ramsim.evtol_dynamics_v2 as v2                                 # noqa: E402
from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402

CFG = {"nyc": dict(rate=60.0, hours=3.0), "tn": dict(rate=90.0, hours=6.0)}
BASE = dict(charger_kw=400.0, reserve_min=20.0, ground_scale=1.0, cruise_kt=112.0)
LEVERS = {
    "charger_kw":   [200.0, 300.0, 400.0, 600.0],
    "reserve_min":  [10.0, 15.0, 20.0, 30.0],
    "ground_scale": [0.6, 0.8, 1.0, 1.4],
    "cruise_kt":    [95.0, 112.0, 130.0, 145.0],
}


def one(network, seed, charger_kw, reserve_min, ground_scale, cruise_kt):
    c = CFG[network.replace("_direct", "")]
    m = set_operational_altitude(build_joby(reserve_min_cruise=reserve_min))
    m.ac.v_cruise = cruise_kt * 0.514444
    m.ac.__post_init__()
    m = v2.EVTOLModel(ac=m.ac, bat=m.bat, env=m.env, dt=0.25)

    net = load_network(network)
    routed = bool(net.routes)
    for r in getattr(net, "routes", []):
        r.cruise_speed_kt = cruise_kt
    sched = build_schedule(rate_per_hr=c["rate"], hours=c["hours"],
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=routed)
    if isinstance(sched, tuple):
        sched = sched[0]

    net = load_network(network)
    for r in getattr(net, "routes", []):
        r.cruise_speed_kt = cruise_kt
    net.defaults.charger_power_kw = charger_kw
    for fld in ("fato_arrival_s", "fato_departure_s", "fato_separation_s",
                "taxi_s", "board_s_per_pax", "deboard_s_per_pax"):
        setattr(net.defaults, fld, getattr(net.defaults, fld) * ground_scale)

    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=seed, net=net,
                     strategic=RationBySchedule(), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), c["hours"] * 3600.0 + 3600.0)
    res = res if isinstance(res, dict) else vars(res)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    dep = dem[dem.actual_dep_s.notna()]
    n = max(res["n_flights"], 1)
    return dict(network=network, seed=seed, charger_kw=charger_kw,
                reserve_min=reserve_min, ground_scale=ground_scale,
                cruise_kt=cruise_kt,
                served_pct=100.0 * res["n_done"] / n,
                n_intrusions=res["n_intrusions"],
                n_resolutions=res["n_resolutions"],
                dep_delay_min=float(dep.dep_delay_s.mean() / 60) if len(dep) else 0.0,
                hold_min=res["mean_hold_s"] / 60.0,
                block_min=res["mean_block_min"],
                energy_kwh=res["mean_energy_kwh"],
                range_km=m.max_range_km(soc0=0.90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/sweeps/out")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    nets = ["nyc", "nyc_direct", "tn", "tn_direct"]
    seeds = [1, 2, 3] if not args.quick else [1]
    rows, t0 = [], time.time()

    for lever, vals in LEVERS.items():
        print(f"\n{lever.upper()}")
        for net, v, s in itertools.product(nets, vals, seeds):
            cfg = dict(BASE); cfg[lever] = v
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r = one(network=net, seed=s, **cfg)
            r["lever"] = lever
            rows.append(r)
            print(f"  [{time.time()-t0:5.0f}s] {net:<11} {lever}={v:<7g} s={s} "
                  f"-> served {r['served_pct']:5.1f}%  delay {r['dep_delay_min']:5.1f} "
                  f"min  energy {r['energy_kwh']:5.1f} kWh  range {r['range_km']:5.0f} km",
                  flush=True)

    df = pd.DataFrame(rows)
    path = os.path.join(out, "ops_levers.csv")
    df.to_csv(path, index=False)
    print(f"\nwrote {path}  ({len(df)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
