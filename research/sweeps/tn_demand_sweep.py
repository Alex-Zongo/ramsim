"""
tn_demand_sweep.py
==================
Tennessee results on INTERNALLY GENERATED demand.

Why not the filed schedule: `examples/schedule_sample_tn_1.json` was produced
without a capacity constraint, so it files roughly an order of magnitude more
demand than ten vertiports absorb and nearly all of it is cancelled before
departure. A service rate measured against it says more about the cancellation
threshold than about the network. Until the revised Task 4A file lands,
Tennessee is driven from demand generated here, swept across rate so the
network's own throughput ceiling is what the curve shows.

WHAT IT PRODUCES (a tidy CSV; figures are a separate step, so they can be
redrawn without re-running):

  1. demand sweep        service and conflict rate vs offered demand,
                         on the routed network and its direct counterfactual
  2. strategic layers    terminal / rbs / scm2 at a fixed demand
  3. tactical layers     bluesky / rightofway at a fixed demand
  4. wind                several realisations at a fixed demand

Range feasibility is measured along the FLOWN distance (`routed=True`) for the
routed network, because an operator dispatches against the filed route and not
the great circle -- scheduling on the great circle while flying 1.19x routes
fills the day with legs that run out of energy en route.

USAGE
    python research/sweeps/tn_demand_sweep.py --out research/sweeps/out
    python research/sweeps/tn_demand_sweep.py --out ... --quick   # fewer points
"""
from __future__ import annotations

import argparse
import io
import contextlib
import itertools
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude, od_link_status)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import (VertiportCapacityAwareStrategic, RationBySchedule,  # noqa: E402
                                  MeteringFixCapacityAwareStrategic, BlueSkyMVP,
                                  RightOfWayMVP)
from ramsim.wind import WindParams, WindField                         # noqa: E402

HOURS = 6.0
# The schedulable leg is DERIVED from the vehicle at its real departure SoC, not
# hard-coded. It was 180 km, set when the airframe flew 145 kt on a 10-minute
# reserve; the recalibrated build cruises at 112 kt and carries the SFAR
# 20-minute VFR reserve, which puts it at ~137 km. Leaving the old constant in
# place would have filed legs the aircraft cannot complete and read the
# resulting diversions as a network result.
MAXLEG_KM = set_operational_altitude(build_joby()).max_range_km(soc0=0.90)

STRATEGIC = {"terminal": lambda: VertiportCapacityAwareStrategic(1.5),
             "rbs": RationBySchedule,
             "scm2": MeteringFixCapacityAwareStrategic}
TACTICAL = {"bluesky": BlueSkyMVP, "rightofway": RightOfWayMVP}


def one(network, rate, seed, strategic="rbs", tactical="rightofway", wind=None):
    """A single run. Returns a flat dict of everything worth plotting."""
    routed = not network.endswith("_direct")
    net = load_network(network)
    m = set_operational_altitude(build_joby("current"))
    sched = build_schedule(rate_per_hr=rate, hours=HOURS, max_leg_km=MAXLEG_KM,
                           net=net, seed=seed, routed=routed)
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)                 # fresh, so state cannot carry over
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False, wind=wind),
                     seed=seed, net=net,
                     strategic=STRATEGIC[strategic](),
                     tactical=TACTICAL[tactical](),
                     dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), HOURS * 3600.0 + 3600.0)
    res = res if isinstance(res, dict) else vars(res)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    dep = dem[dem.actual_dep_s.notna()]
    n = max(res["n_flights"], 1)
    return dict(
        network=network, rate_per_hr=rate, seed=seed,
        strategic=strategic, tactical=tactical,
        wind_kt=(wind.summary()["speed_ref_kt"] if wind is not None else 0.0),
        n_filed=res["n_flights"],
        served_pct=100.0 * res["n_done"] / n,
        # offered demand as flights/h actually filed, which drifts from `rate`
        # because the generator only files pairs that are in range
        filed_per_hr=res["n_flights"] / HOURS,
        served_per_hr=res["n_done"] / HOURS,
        n_intrusions=res["n_intrusions"],
        n_resolutions=res["n_resolutions"],
        n_los=res["n_los"],
        intrusions_per_100=100.0 * res["n_intrusions"] / n,
        resolutions_per_flight=res["n_resolutions"] / n,
        n_diverted=res["n_diverted"],
        n_divert_energy=res["n_divert_energy"],
        n_not_departed=int((dem.status == "not_departed").sum()),
        n_airborne_at_end=int((dem.status == "airborne_at_end").sum()),
        dep_delay_min=float(dep.dep_delay_s.mean() / 60) if len(dep) else 0.0,
        strategic_delay_min=float(dep.strategic_delay_s.mean() / 60) if len(dep) else 0.0,
        hold_min=res["mean_hold_s"] / 60.0,
        block_min=res["mean_block_min"],
        energy_kwh=res["mean_energy_kwh"],
        manoeuvre_wh=float(dem.manoeuvre_wh.mean()) if len(dem) else 0.0,
        soc_arr=res["soc_arr_mean"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/sweeps/out")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)

    # Pushed well past the plausible operating point on purpose: Tennessee is
    # sparse, and at 40/hr it still shows single-digit intrusions. The knee has
    # to be in the sweep or the curve says nothing about where the network
    # actually saturates.
    rates = ([6, 12, 24, 40, 60, 90, 130, 180] if not args.quick
             else [12, 24, 40])
    seeds = [1, 2, 3] if not args.quick else [1]
    hold_rate = 90                       # the fixed demand for the layer comparisons

    # how much of the network is reachable at all, before any traffic
    for netname in ("tn", "tn_direct"):
        net = load_network(netname)
        feas, infeas = od_link_status(MAXLEG_KM, net=net,
                                      routed=not netname.endswith("_direct"))
        print(f"[{netname}] {len(feas)} of {len(feas)+len(infeas)} vertiport pairs "
              f"within {MAXLEG_KM:.0f} km (the vehicle's 90%-SoC range)")

    rows, t0 = [], time.time()

    def run(tag, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = one(**kw)
        r["experiment"] = tag
        rows.append(r)
        print(f"  [{time.time()-t0:6.0f}s] {tag:<10} {kw['network']:<10} "
              f"rate={kw.get('rate'):>3} seed={kw.get('seed')} "
              f"{kw.get('strategic','rbs'):<8} {kw.get('tactical','rightofway'):<10} "
              f"-> served {r['served_pct']:5.1f}%  intr {r['n_intrusions']:3d}  "
              f"resol {r['n_resolutions']:4d}", flush=True)

    print("\n1. DEMAND SWEEP (defaults: rbs + rightofway)")
    for netname, rate, seed in itertools.product(("tn", "tn_direct"), rates, seeds):
        run("demand", network=netname, rate=rate, seed=seed)

    # Every experiment runs on BOTH network configurations. The route
    # structure is an input, not a setting, and the direct network is the
    # counterfactual that says what it costs -- running the layer comparisons
    # on the routed network alone answers "which layer is best here" while
    # leaving "does the structure change the answer" unasked. It does: on New
    # York the same schedule needs 984 resolution manoeuvres routed and 212
    # direct.
    nets = ("tn", "tn_direct")

    print("\n2. STRATEGIC LAYERS (fixed demand, both configurations)")
    for netname, st, seed in itertools.product(nets, ("terminal", "rbs", "scm2"), seeds):
        run("strategic", network=netname, rate=hold_rate, seed=seed, strategic=st)

    print("\n3. TACTICAL LAYERS (fixed demand, both configurations)")
    for netname, ta, seed in itertools.product(nets, ("bluesky", "rightofway"), seeds):
        run("tactical", network=netname, rate=hold_rate, seed=seed, tactical=ta)

    print("\n4. WIND REALISATIONS (fixed demand, both configurations)")
    for netname in nets:
        for wseed in ([0, 1, 2, 3, 4, 5] if not args.quick else [1, 2]):
            w = WindField(WindParams(), seed=wseed)
            run("wind", network=netname, rate=hold_rate, seed=1, wind=w)

    df = pd.DataFrame(rows)
    path = os.path.join(out, "tn_sweep.csv")
    df.to_csv(path, index=False)
    print(f"\nwrote {path}  ({len(df)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
