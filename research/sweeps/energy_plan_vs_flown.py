"""
energy_plan_vs_flown.py
=======================
How well does the energy the schedule PLANS for a leg match the energy the
simulation FLIES? (2026-11-30)

Departure charge is max(random draw ~ N(0.90, 0.04), planned need), where the
planned need is `leg_soc_needed`: climb to 450 m, cruise, descend, a 5% margin
and the reserve. Some long-leg flights still reach the reserve en route. This
script measures the gap, per flight, as state of charge:

  planned   = leg_soc_needed(...) - reserve - margin   (flight energy only)
  flown     = SoC at departure - SoC at touchdown
  flown_ex  = flown minus the holding energy (what holding alone cannot explain)

Also counts empty repositioning legs, to confirm what the unlimited-fleet runs
actually fly.

USAGE
    python research/sweeps/energy_plan_vs_flown.py [--jobs 3]
    -> research/sweeps/out/energy_plan_vs_flown.csv   (one row per served flight)
       research/sweeps/out/energy_plan_vs_flown.md    (summary by network, layer, distance)
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
# RAMSIM_OUT redirects outputs (e.g. the 10-seed study); unset = the default folder.
OUT = os.environ.get("RAMSIM_OUT") or os.path.join(ROOT, "research", "sweeps", "out")
# Ten schedule seeds, 5-14 (2026-12-02; was 5-7). RAMSIM_SEEDS="5 6 7" overrides.
SEEDS = tuple(int(s) for s in os.environ.get("RAMSIM_SEEDS", " ".join(map(str, range(5, 15)))).split())
MARGIN = 0.05                     # leg_soc_needed's default margin
BANDS = [0, 40, 80, 100, 120, 140]


def one(args):
    network, strat, seed, rate = args
    from ramsim.build_models import build_joby
    from ramsim.deconfliction import (RationBySchedule, RightOfWayMVP,
                                      VertiportCapacityAwareStrategic)
    from ramsim.fleet import AnticipatoryDispatcher
    from ramsim.network_sim import (NetworkSim, SimParams, _leg_powers,
                                    build_schedule, leg_soc_needed, load_leg_energy,
                                    od_matrix_km, set_operational_altitude)
    from ramsim.networks import load_network
    S = {"rbs": RationBySchedule, "terminal": VertiportCapacityAwareStrategic}
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    routed = bool(net.routes)
    sched = build_schedule(rate_per_hr=rate, hours=6.0,
                           max_leg_km=m.max_range_km(soc0=0.90), net=net,
                           seed=seed, routed=routed)
    if isinstance(sched, tuple):
        sched = sched[0]
    M = od_matrix_km(net, routed=routed)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1,
                     net=load_network(network), strategic=S[strat](),
                     tactical=RightOfWayMVP(), dispatcher=AnticipatoryDispatcher())
    sim.start(list(sched))
    soc0 = {f.fid: f.soc for f in sim.flights}
    while sim.t < 7 * 3600.0:
        sim.step()
    soc0.update({f.fid: f.soc for f in sim.flights if f.fid not in soc0})
    powers = _leg_powers(m)
    tab = load_leg_energy(net)
    rows = []
    for f in sim.flights:
        if f.is_reposition or not sim._landed_at_requested(f) or f.soc_arr is None:
            continue
        d_km = float(M.loc[f.origin, f.dest0 or f.dest])
        need = leg_soc_needed(d_km * 1000.0, powers, m.ac, sim.usable_j, sim.reserve)
        planned = need - sim.reserve - MARGIN
        flown = soc0[f.fid] - f.soc_arr
        hold = f.hold_energy_j / sim.usable_j
        table_soc = tab["soc"].get((f.origin, f.dest0 or f.dest)) if tab else None
        rows.append(dict(network=network, strategic=strat, seed=seed, fid=f.fid,
                         origin=f.origin, dest=f.dest, leg_km=d_km,
                         soc_dep=soc0[f.fid], soc_arr=f.soc_arr,
                         planned_soc=planned,
                         table_soc=(table_soc if table_soc is not None else float("nan")),
                         flown_soc=flown, hold_soc=hold,
                         flown_ex_hold_soc=flown - hold,
                         reserve_priority=bool(f.reserve_priority),
                         below_reserve=bool(f.soc_arr < sim.reserve)))
    n_repo = sum(1 for f in sim.flights if f.is_reposition)
    return rows, dict(network=network, strategic=strat, seed=seed,
                      n_reposition=n_repo, fleet_size=sim.sp.fleet_size)


def summarize(d: pd.DataFrame, repo: pd.DataFrame) -> str:
    d = d.copy()
    d["band"] = pd.cut(d.leg_km, BANDS, right=False,
                       labels=[f"{a}-{b} km" for a, b in zip(BANDS, BANDS[1:])])
    d["ratio"] = d.flown_ex_hold_soc / d.planned_soc
    d["gap_pp"] = 100 * (d.flown_ex_hold_soc - d.planned_soc)
    d["gap_table_pp"] = 100 * (d.flown_ex_hold_soc - d.table_soc)
    lines = [f"# Planned vs flown leg energy (served flights, 130 flights/h, seeds {d.seed.min()}-{d.seed.max()})", "",
             "SoC in percentage points of usable energy. `Old plan` = the cruise-only",
             "estimate (`leg_soc_needed`, no longer used for Tennessee); `Table` = the",
             "measured unimpeded leg energy the schedule now plans with. Gaps are flown",
             "(excluding holding) minus plan; positive = the plan underestimates.", "",
             "| Network | Layer | Leg band | Flights | Old plan | Table | Flown ex. hold | Gap vs old | Gap vs table | Holding | Below reserve | Reached reserve en route |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (n, s, b), g in d.groupby(["network", "strategic", "band"], observed=True):
        lines.append(f"| {n} | {s} | {b} | {len(g)} | {100*g.planned_soc.mean():.1f} | "
                     f"{100*g.table_soc.mean():.1f} | "
                     f"{100*g.flown_ex_hold_soc.mean():.1f} | {g.gap_pp.mean():+.1f} | "
                     f"{g.gap_table_pp.mean():+.1f} | {100*g.hold_soc.mean():.1f} | "
                     f"{100*g.below_reserve.mean():.0f}% | {int(g.reserve_priority.sum())} |")
    lines += ["", "Empty repositioning legs per run (unlimited fleet):", ""]
    for _, r in repo.iterrows():
        lines.append(f"- {r.network} {r.strategic} seed {r.seed}: {r.n_reposition} "
                     f"(fleet_size={r.fleet_size})")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--rate", type=float, default=130.0)
    a = ap.parse_args()
    jobs = [(n, s, sd, a.rate) for n in ("tn_vhatt", os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed"))
            for s in ("rbs", "terminal") for sd in SEEDS]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, jobs))
    d = pd.DataFrame([r for rows, _ in res for r in rows])
    repo = pd.DataFrame([x for _, x in res])
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "energy_plan_vs_flown.csv"), index=False)
    md = summarize(d, repo)
    open(os.path.join(OUT, "energy_plan_vs_flown.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
