"""
separation_sweep.py
===================
What the separation minimum costs, on both network configurations.

This is the sweep behind the claim that gets repeated whenever anyone quotes
a conflict rate from this package: across the defensible range of separation
minima the conflict count moves by about an order of magnitude while service
barely moves at all. There is no UAM separation standard, so the minimum is a
modelling choice, and a conflict rate without the minimum it was measured
against is not a result.

Run on the routed network AND its direct counterfactual, because the route
structure concentrates traffic and could plausibly change the shape of the
curve -- on New York it already multiplies the manoeuvring by 4.6x.

Writes a tidy CSV; research/figures/make_tikz_sensitivity.py draws from it.

USAGE
    python research/sweeps/separation_sweep.py --network nyc --out research/sweeps/out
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

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402

# The defensible range. 600 m is our default, from the RTCA DO-365B terminal
# DWC; 1852 m is 1 NM, which is what several UAM concept studies assume; the
# low end is what a tightly-managed corridor might permit.
SEP_LATERAL_M = [150.0, 300.0, 450.0, 600.0, 900.0, 1200.0, 1852.0]
SEP_VERTICAL_M = [30.0, 60.0, 137.0, 300.0]


def one(network, rate, hours, seed, sep_lat=None, sep_vert=None):
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    routed = bool(net.routes)
    sched = build_schedule(rate_per_hr=rate, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=routed)
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    kw = {}
    if sep_lat is not None:
        kw["sep_lateral_m"] = sep_lat
    if sep_vert is not None:
        kw["sep_vertical_m"] = sep_vert
    sp = SimParams(dt=4.0, record_tracks=False, **kw)
    sim = NetworkSim(m, sp, seed=seed, net=net,
                     strategic=RationBySchedule(), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), hours * 3600.0 + 3600.0)
    res = res if isinstance(res, dict) else vars(res)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    dep = dem[dem.actual_dep_s.notna()]
    n = max(res["n_flights"], 1)
    return dict(
        network=network, seed=seed,
        sep_lateral_m=sp.sep_lateral_m, sep_vertical_m=sp.sep_vertical_m,
        n_filed=res["n_flights"],
        served_pct=100.0 * res["n_done"] / n,
        n_intrusions=res["n_intrusions"],
        n_resolutions=res["n_resolutions"],
        n_los=res["n_los"],
        intrusions_per_100=100.0 * res["n_intrusions"] / n,
        resolutions_per_flight=res["n_resolutions"] / n,
        dep_delay_min=float(dep.dep_delay_s.mean() / 60) if len(dep) else 0.0,
        hold_min=res["mean_hold_s"] / 60.0,
        energy_kwh=res["mean_energy_kwh"],
        manoeuvre_wh=float(dem.manoeuvre_wh.mean()) if len(dem) else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="nyc", choices=["nyc", "tn"],
                    help="the ROUTED network; its _direct twin is swept too")
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="research/sweeps/out")
    args = ap.parse_args()
    rate = args.rate if args.rate else (60.0 if args.network == "nyc" else 90.0)
    hours = args.hours if args.hours else (3.0 if args.network == "nyc" else 6.0)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)

    nets = (args.network, f"{args.network}_direct")
    seeds = list(range(1, args.seeds + 1))
    rows, t0 = [], time.time()

    def go(tag, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = one(hours=hours, rate=rate, **kw)
        r["experiment"] = tag
        rows.append(r)
        print(f"  [{time.time()-t0:5.0f}s] {tag:<9} {kw['network']:<11} "
              f"lat={r['sep_lateral_m']:6.0f} vert={r['sep_vertical_m']:5.0f} "
              f"seed={kw['seed']} -> served {r['served_pct']:5.1f}%  "
              f"intr {r['n_intrusions']:4d}  resol {r['n_resolutions']:5d}",
              flush=True)

    print(f"\nLATERAL minimum sweep ({rate:.0f}/hr, {hours:.0f} h, "
          f"{len(seeds)} seeds, both configurations)")
    for net, s, seed in itertools.product(nets, SEP_LATERAL_M, seeds):
        go("lateral", network=net, seed=seed, sep_lat=s)

    print(f"\nVERTICAL minimum sweep")
    for net, s, seed in itertools.product(nets, SEP_VERTICAL_M, seeds):
        go("vertical", network=net, seed=seed, sep_vert=s)

    df = pd.DataFrame(rows)
    path = os.path.join(out, f"separation_sweep_{args.network}.csv")
    df.to_csv(path, index=False)
    print(f"\nwrote {path}  ({len(df)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
