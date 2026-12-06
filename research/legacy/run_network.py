#!/usr/bin/env python3
"""
run_network.py
==============
Command-line runner for the Tennessee RAM network simulation.

QUICK START
-----------
    python3 run_network.py                          # default scenario
    python3 run_network.py --rate 50 --hours 3      # heavier demand
    python3 run_network.py --no-strategic           # tactical only
    python3 run_network.py --levels 1               # single flight level
    python3 run_network.py --plot                   # also write figures
    python3 run_network.py --factorial              # run the 2x2 experiment
    python3 run_network.py --sweep                  # demand sweep

WHAT TO EXPECT (defaults: NASA 6TR-E, 25 dep/hr, 3 h, 6 levels, both layers on)
------------------------------------------------------------------------------
    runtime            ~1-3 s
    scheduled flights  ~70
    completed          ~33            <- saturates; the NETWORK is ground-limited
    diverted           ~45%           <- mostly holding for a vertiport
    conflicts          ~4             <- airspace has spare capacity
    ground delay       ~15 min/flight <- strategic layer absorbing conflicts

Do NOT expect completed flights to track demand. Throughput plateaus near 38
regardless of how many you schedule; that plateau is the headline result.

INTERPRETING THE OUTPUT
-----------------------
    n_done / n_diverted     completion vs diversion
    n_resolutions / n_los   conflicts resolved vs unresolved losses of separation
    resolution_rate         fraction of conflicts the tactical layer cleared
    mean_ground_delay_s     strategic delay (FREE -- aircraft still on charge)
    mean_hold_s             airborne holding (EXPENSIVE -- burns reserve)
    manoeuvre_energy_wh     mean energy spent on avoidance turns
"""
from __future__ import annotations

import argparse
import time
import numpy as np
import pandas as pd

from ramsim.network_sim import NetworkSim, SimParams, build_schedule
from ramsim.build_models import build_nasa, build_joby
from ramsim.vertiport import OpsParams

pd.set_option("display.width", 250)


def make_sim(args, seed: int):
    model = build_nasa() if args.vehicle == "nasa" else build_joby(args.battery)
    sp = SimParams(dt=args.dt, n_fl=args.levels,
                   strategic_on=not args.no_strategic,
                   tactical_on=not args.no_tactical,
                   sep_lateral_m=args.sep_lateral,
                   sep_vertical_m=args.sep_vertical,
                   record_tracks=args.plot)
    ops = OpsParams(n_fato=args.pads, n_gates=args.gates, n_chargers=args.chargers)
    return model, NetworkSim(model, sp, ops, seed=seed)


def single(args) -> dict:
    t0 = time.time()
    model, sim = make_sim(args, args.seed)
    rng_km = model.max_range_km()
    sched = build_schedule(args.rate, args.hours, rng_km, seed=args.seed)
    res = sim.run(sched, (args.hours + 0.6) * 3600)
    wall = time.time() - t0

    print("=" * 74)
    print(f"TN RAM NETWORK SIM   vehicle={args.vehicle}  range={rng_km:.0f} km")
    print(f"  demand {args.rate}/hr x {args.hours} h   levels={args.levels}   "
          f"strategic={not args.no_strategic}  tactical={not args.no_tactical}")
    print(f"  vertiports: {args.pads} pad / {args.gates} gates / {args.chargers} chargers")
    print(f"  separation: {args.sep_lateral:.0f} m lateral, {args.sep_vertical:.0f} m vertical")
    print("=" * 74)
    for k, v in res.items():
        print(f"  {k:24s} {v:12,.3f}" if isinstance(v, float) else f"  {k:24s} {v:>12}")
    print(f"\n  wall-clock {wall:.2f} s  ({args.hours*3600/args.dt:.0f} steps, "
          f"{len(sched)} flights)")

    ev = sim.events_df()
    if len(ev):
        print("\n  EVENT BREAKDOWN")
        for k, n in ev.kind.value_counts().items():
            print(f"    {k:20s} {n}")
    if args.plot:
        import plot_network
        plot_network.make_all(sim, res, tag=args.tag)
        print("\n  figures written: v2_fig8_network_*.png")
    return res


def factorial(args):
    print("=" * 74)
    print(f"2x2 FACTORIAL -- deconfliction layers  ({args.rate}/hr, {args.seeds} seeds)")
    print("=" * 74)
    rows = []
    for st in (False, True):
        for ta in (False, True):
            a = []
            for sd in range(1, args.seeds + 1):
                args.no_strategic, args.no_tactical = (not st), (not ta)
                args.seed = sd
                model, sim = make_sim(args, sd)
                a.append(sim.run(build_schedule(args.rate, args.hours,
                                                model.max_range_km(), seed=sd),
                                 (args.hours + 0.6) * 3600))
            rows.append(dict(strategic=st, tactical=ta,
                             done=np.mean([x["n_done"] for x in a]),
                             conflicts=np.mean([x["n_resolutions"] + x["n_los"] for x in a]),
                             LOS=np.mean([x["n_los"] for x in a]),
                             res_pct=100 * np.mean([x["resolution_rate"] for x in a]),
                             gnd_s=np.mean([x["mean_ground_delay_s"] for x in a]),
                             hold_s=np.mean([x["mean_hold_s"] for x in a]),
                             man_Wh=np.mean([x["manoeuvre_energy_wh"] for x in a])))
    df = pd.DataFrame(rows).round(1)
    print(df.to_string(index=False))
    return df


def sweep(args):
    print("=" * 74)
    print(f"DEMAND SWEEP  ({args.seeds} seeds each)")
    print("=" * 74)
    rows = []
    for rate in (10, 25, 50, 100, 200):
        a = []
        for sd in range(1, args.seeds + 1):
            args.rate, args.seed = rate, sd
            model, sim = make_sim(args, sd)
            a.append(sim.run(build_schedule(rate, args.hours,
                                            model.max_range_km(), seed=sd),
                             (args.hours + 0.6) * 3600))
        rows.append(dict(rate=rate,
                         scheduled=np.mean([x["n_flights"] for x in a]),
                         done=np.mean([x["n_done"] for x in a]),
                         div_pct=100 * np.mean([x["divert_rate"] for x in a]),
                         conflicts=np.mean([x["n_resolutions"] + x["n_los"] for x in a]),
                         gnd_s=np.mean([x["mean_ground_delay_s"] for x in a]),
                         hold_s=np.mean([x["mean_hold_s"] for x in a])))
    df = pd.DataFrame(rows).round(1)
    print(df.to_string(index=False))
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rate", type=float, default=25.0, help="departures per hour")
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--dt", type=float, default=4.0, help="timestep [s]")
    p.add_argument("--levels", type=int, default=6, help="flight levels per direction")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3, help="replications for --factorial/--sweep")
    p.add_argument("--vehicle", choices=["nasa", "joby"], default="nasa")
    p.add_argument("--battery", choices=["current", "nasa_advanced"], default="current")
    p.add_argument("--pads", type=int, default=1)
    p.add_argument("--gates", type=int, default=4)
    p.add_argument("--chargers", type=int, default=3)
    p.add_argument("--sep-lateral", type=float, default=600.0)
    p.add_argument("--sep-vertical", type=float, default=45.0)
    p.add_argument("--no-strategic", action="store_true")
    p.add_argument("--no-tactical", action="store_true")
    p.add_argument("--plot", action="store_true", help="write figures")
    p.add_argument("--tag", default="", help="suffix for figure filenames")
    p.add_argument("--factorial", action="store_true")
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()

    if args.factorial:
        factorial(args)
    elif args.sweep:
        sweep(args)
    else:
        single(args)


if __name__ == "__main__":
    main()