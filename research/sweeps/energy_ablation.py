"""
energy_ablation.py
==================
Does making deconfliction ENERGY-AWARE change the outcome? The SciTech paper's
method claim, measured.

The simulator's deconfliction uses energy in two decisions:

  tactical gate      a resolution is flown only if, after its manoeuvre energy and
                     the rest of the leg, the aircraft still lands above reserve;
                     otherwise it is downgraded to heading-only, or refused
                     (`SimParams.energy_aware_tactical`)
  arrival sequencing converging arrivals land in order of remaining holding
                     endurance, not first-come (`SimParams.arrival_priority`)

Four arms, a 2x2 so each decision's effect can be separated:

  aware          both on (the default)
  blind_tac      tactical gate off: every resolution flown in full
  blind_seq      first-come arrival sequencing
  blind          both off: energy-blind deconfliction

Physics is the same in every arm. Energy is still integrated, and an aircraft
that reaches reserve en route still diverts. Only the decisions are blind.

Tennessee V-HATT, direct and routed, RBS + right-of-way MVP (the defaults), the
same schedules and seeds as vhatt_sweep.py.

USAGE
    python research/sweeps/energy_ablation.py [--rates 90 130 180] [--jobs 4]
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
NETS = [("tn_vhatt", "direct"), (os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed"), "routed")]   # RAMSIM_NET_STR: structured variant
# Ten schedule seeds, 5-14 (2026-12-02; was 5-7). RAMSIM_SEEDS="5 6 7" overrides.
SEEDS = tuple(int(s) for s in os.environ.get("RAMSIM_SEEDS", " ".join(map(str, range(5, 15)))).split())
HOURS = 6.0
ARMS = {"aware": (True, "endurance"), "blind_tac": (False, "endurance"),
        "blind_seq": (True, "fifo"), "blind": (False, "fifo")}


def one(args):
    network, tag, arm, rate, seed = args
    from ramsim.networks import load_network
    from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                                    set_operational_altitude)
    from ramsim.build_models import build_joby
    from ramsim.fleet import AnticipatoryDispatcher
    from ramsim.deconfliction import RationBySchedule, RightOfWayMVP
    gate, prio = ARMS[arm]
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=rate, hours=HOURS,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    sp = SimParams(dt=4.0, record_tracks=False, energy_aware_tactical=gate,
                   arrival_priority=prio)
    sim = NetworkSim(m, sp, seed=1, net=net, strategic=RationBySchedule(),
                     tactical=RightOfWayMVP(), dispatcher=AnticipatoryDispatcher())
    r = sim.run(list(sched), HOURS * 3600.0 + 3600.0)
    r = r if isinstance(r, dict) else vars(r)
    ev = sim.events_df()
    kinds = ev.kind.value_counts().to_dict() if len(ev) else {}
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    done = dem[dem.status == "served"]
    marg = (done.soc_arr - sim.reserve) * 100.0
    return dict(network=network, config=tag, arm=arm, rate=rate, seed=seed,
                n_filed=r["n_flights"], n_done=r["n_done"],
                served_pct=100.0 * r["n_done"] / max(r["n_flights"], 1),
                n_intrusions=r.get("n_intrusions", 0),
                n_resolutions=r.get("n_resolutions", 0),
                n_los=r.get("n_los", 0), n_los_energy=r.get("n_los_energy", 0),
                n_res_below_reserve=int(kinds.get("resolution_below_reserve", 0)),
                n_hdg_only=int(kinds.get("resolution_downgraded_hdg_only", 0)),
                n_divert_energy=r.get("n_divert_energy", 0),
                n_reserve_breach=r.get("n_reserve_breach", 0),
                n_hold_exhausted=r.get("n_hold_exhausted", 0),
                pct_arr_below_reserve=float(100.0 * (marg < 0).mean()) if len(marg) else 0.0,
                median_margin_pp=float(marg.median()) if len(marg) else np.nan,
                p10_margin_pp=float(np.percentile(marg, 10)) if len(marg) else np.nan,
                mean_hold_min=r["mean_hold_s"] / 60.0, hold_max_min=r.get("hold_max_min"),
                hold_left_worst_min=r.get("hold_left_worst_min"),
                ground_delay_min=r["mean_ground_delay_s"] / 60.0,
                mean_energy_kwh=r["mean_energy_kwh"],
                manoeuvre_wh=r.get("manoeuvre_energy_wh"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", nargs="*", type=float, default=[90.0, 130.0, 180.0])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(n, t, arm, rate, s) for n, t in NETS for arm in ARMS
            for rate in a.rates for s in SEEDS]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = []
        for i, r in enumerate(ex.map(one, jobs), 1):
            rows.append(r)
            print(f"  [{i:3d}/{len(jobs)}] {r['config']:<7} {r['arm']:<10} {r['rate']:5.0f} "
                  f"s{r['seed']} served {r['served_pct']:5.1f}% intr {r['n_intrusions']:4d} "
                  f"below-res arr {r['pct_arr_below_reserve']:5.1f}%", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "energy_ablation.csv")
    df.to_csv(p, index=False)
    print("wrote", p)


if __name__ == "__main__":
    main()
