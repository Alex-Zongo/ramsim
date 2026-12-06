"""
slot_scale_sweep.py
===================
Re-tune RationBySchedule's slot comb against the V-HATT vertiport capacity.

`slot_scale` multiplies the spacing between booked landings:

    accept  = min(FATO rate, gate rate)          [landings/s, from capacity]
    spacing = slot_scale / accept                [s between consecutive landings]

So 1.0 prices slots at exactly the capacity rate, and anything above 1.0 is
deliberately conservative. The shipped 1.3 was tuned on the OLD vertiport --
one FATO, four gates, a 165 kWh pack -- and has never been re-checked against
2 FATOs, 8 gates and a 300 kW charger. At the current capacity it prices 20.6
landings/hour against a 26.7/hour ceiling, i.e. 23% slack, which is why its
strategic delay at 90 flights/hour is 0.69 min against 15.4 for the other
layers: the comb is looser than the demand and almost never binds.

This sweeps it at a demand where the network is ACTUALLY saturating, so the
comb has something to do.

    python research/sweeps/slot_scale_sweep.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402

OUT = os.path.join(ROOT, "research", "sweeps", "out")
NETS = [("tn_vhatt", "direct"), ("tn_vhatt_routed", "routed")]
SCALES = [1.0, 1.1, 1.2, 1.3, 1.5]
SEEDS = (5, 6, 7)
RATE = 110.0          # the knee: throughput starts falling behind demand here
HOURS = 6.0


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    n = 0
    for net, tag in NETS:
        for sc in SCALES:
            for seed in SEEDS:
                m = set_operational_altitude(build_joby())
                nt = load_network(net)
                sched = build_schedule(rate_per_hr=RATE, hours=HOURS,
                                       max_leg_km=m.max_range_km(soc0=0.90),
                                       net=nt, seed=seed, routed=bool(nt.routes))
                if isinstance(sched, tuple):
                    sched = sched[0]
                nt = load_network(net)
                sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1,
                                 net=nt, strategic=RationBySchedule(slot_scale=sc),
                                 tactical=RightOfWayMVP(),
                                 dispatcher=AnticipatoryDispatcher())
                r = sim.run(list(sched), HOURS * 3600.0 + 3600.0)
                r = r if isinstance(r, dict) else vars(r)
                soc = [f.soc for f in sim.flights if f.t_arr is not None]
                n += 1
                rows.append(dict(config=tag, slot_scale=sc, seed=seed,
                                 n_filed=r["n_flights"], n_done=r["n_done"],
                                 served_pct=100.0 * r["n_done"] / max(r["n_flights"], 1),
                                 n_intrusions=r.get("n_intrusions", 0),
                                 ground_delay_min=r["mean_ground_delay_s"] / 60.0,
                                 strategic_delay_min=r["mean_strategic_delay_s"] / 60.0,
                                 hold_min=r["mean_hold_s"] / 60.0,
                                 soc_arr_pct=100.0 * sum(soc) / max(len(soc), 1)))
                print(f"  [{n:2d}] {tag:<7} scale {sc:.2f} seed {seed} -> "
                      f"served {r['n_done']:4d} intr {r.get('n_intrusions',0):3d} "
                      f"strat {r['mean_strategic_delay_s']/60:5.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "slot_scale.csv"), index=False)
    print(f"\n  {len(df)} runs -> research/sweeps/out/slot_scale.csv\n")
    g = df.groupby(["config", "slot_scale"])[
        ["served_pct", "n_intrusions", "strategic_delay_min", "hold_min", "soc_arr_pct"]].mean()
    print(g.round(2).to_string())


if __name__ == "__main__":
    main()
