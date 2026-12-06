"""
mvp_tuning.py
=============
Tactical-layer parameter sweep, on every network configuration.

REPLACES an earlier version that swept the reduced `MVPResolver` on New York
alone, under the old `terminal` strategic default and the pre-recalibration
vehicle. None of those are current: the default resolver is `RightOfWayMVP`,
the default strategic layer is `rbs`, and Tennessee has a route structure.
Tuning on one configuration also cannot see the thing that matters most here
-- corridors concentrate traffic, and New York needs 4.6x the manoeuvring
routed that it does direct.

WHAT IS SWEPT
  tactical_horizon_s  act on a conflict once time-to-CPA falls below this.
                      Bounded above by SimParams.lookahead_s (180 s): beyond
                      that the conflict has not been detected yet.
  resofach            over-restoration factor on the commanded manoeuvre.
  grace_s             how long the giving-way aircraft holds its manoeuvre
                      before the pair is re-evaluated (right-of-way only).
  vertical            whether the resolver may use the vertical channel.

WHAT IS MEASURED
  n_intrusions   measured separation violations -- the safety objective
  n_los          occasions the resolver could not command a manoeuvre at all
  n_resolutions  manoeuvres commanded (lower is cheaper)
  manoeuvre_wh   energy spent manoeuvring, per flight
  served_pct     must not regress

USAGE
    python research/sweeps/mvp_tuning.py --out research/sweeps/out
    python research/sweeps/mvp_tuning.py --quick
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
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP, BlueSkyMVP  # noqa: E402

CFG = {"nyc": dict(rate=60.0, hours=3.0), "tn": dict(rate=90.0, hours=6.0)}


def one(network, rate, hours, seed, horizon=None, resofach=1.05,
        grace=3.0, vertical=False, resolver="rightofway"):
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
    if horizon is not None:
        kw["tactical_horizon_s"] = horizon
    sp = SimParams(dt=4.0, record_tracks=False, **kw)
    tac = (RightOfWayMVP(grace_s=grace, resofach=resofach, vertical=vertical)
           if resolver == "rightofway"
           else BlueSkyMVP(resofach=resofach, vertical=vertical))
    sim = NetworkSim(m, sp, seed=seed, net=net, strategic=RationBySchedule(),
                     tactical=tac, dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), hours * 3600.0 + 3600.0)
    res = res if isinstance(res, dict) else vars(res)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    n = max(res["n_flights"], 1)
    return dict(network=network, seed=seed, resolver=resolver,
                horizon_s=sp.tactical_horizon_s, resofach=resofach,
                grace_s=grace, vertical=vertical,
                served_pct=100.0 * res["n_done"] / n,
                n_intrusions=res["n_intrusions"], n_los=res["n_los"],
                n_resolutions=res["n_resolutions"],
                manoeuvre_wh=float(dem.manoeuvre_wh.mean()) if len(dem) else 0.0,
                energy_kwh=res["mean_energy_kwh"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research/sweeps/out")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)

    nets = ["nyc", "nyc_direct", "tn", "tn_direct"]
    seeds = [1, 2, 3] if not args.quick else [1]
    horizons = [30, 60, 90, 120, 175] if not args.quick else [60, 120]
    resofachs = [1.00, 1.05, 1.15, 1.30] if not args.quick else [1.05]
    graces = [0.0, 3.0, 8.0] if not args.quick else [3.0]

    rows, t0 = [], time.time()

    def go(tag, **kw):
        base = kw.pop("network")
        c = CFG[base.replace("_direct", "")]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = one(network=base, rate=c["rate"], hours=c["hours"], **kw)
        r["experiment"] = tag
        rows.append(r)
        print(f"  [{time.time()-t0:5.0f}s] {tag:<9} {base:<11} "
              f"h={r['horizon_s']:5.0f} rf={r['resofach']:.2f} "
              f"g={r['grace_s']:.0f} vert={str(r['vertical'])[0]} s={kw['seed']} "
              f"-> intr {r['n_intrusions']:4d}  resol {r['n_resolutions']:5d}  "
              f"served {r['served_pct']:5.1f}%", flush=True)

    print(f"\n1. DETECTION HORIZON ({len(seeds)} seeds, all four configurations)")
    for net, h, s in itertools.product(nets, horizons, seeds):
        go("horizon", network=net, seed=s, horizon=h)

    print(f"\n2. OVER-RESTORATION FACTOR")
    for net, rf, s in itertools.product(nets, resofachs, seeds):
        go("resofach", network=net, seed=s, resofach=rf)

    print(f"\n3. RIGHT-OF-WAY GRACE PERIOD")
    for net, g, s in itertools.product(nets, graces, seeds):
        go("grace", network=net, seed=s, grace=g)

    print(f"\n4. VERTICAL CHANNEL, and the cooperative comparator")
    for net, s in itertools.product(nets, seeds):
        go("vertical", network=net, seed=s, vertical=True)
        go("cooperative", network=net, seed=s, resolver="bluesky")

    df = pd.DataFrame(rows)
    path = os.path.join(out, "mvp_tuning.csv")
    df.to_csv(path, index=False)
    print(f"\nwrote {path}  ({len(df)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
