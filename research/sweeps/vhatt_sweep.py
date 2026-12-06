"""
vhatt_sweep.py
==============
One sweep feeding every V-HATT Tennessee figure.

Runs both configurations over several demand rates and all three strategic
layers, ten seeds each (5-14), and writes ONE csv plus per-run detail for the
figures that need event-level data. Replaces the per-figure inline runs, which
were single-seed and therefore not quotable.

    python research/sweeps/vhatt_sweep.py            # ~55 runs
    python research/sweeps/vhatt_sweep.py --quick    # fewer rates, for a smoke test
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import (RationBySchedule, RightOfWayMVP,     # noqa: E402
                                  VertiportCapacityAwareStrategic,
                                  MeteringFixCapacityAwareStrategic)

# RAMSIM_OUT redirects outputs (e.g. the 10-seed study); unset = the default folder.
OUT = os.environ.get("RAMSIM_OUT") or os.path.join(ROOT, "research", "sweeps", "out")
NETS = [("tn_vhatt", "direct"), (os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed"), "routed")]   # RAMSIM_NET_STR: structured variant
STRAT = {"terminal": VertiportCapacityAwareStrategic,
         "rbs": RationBySchedule,
         "scm2": MeteringFixCapacityAwareStrategic}
# Ten schedule seeds, 5-14 (2026-12-02; was 5-7). RAMSIM_SEEDS="5 6 7" overrides.
SEEDS = tuple(int(s) for s in os.environ.get("RAMSIM_SEEDS", " ".join(map(str, range(5, 15)))).split())
HOURS = 6.0
RATE_REF = 130.0           # the operating point every study figure uses.
#
# Moved 90 -> 130, after working out where each ceiling actually engages. THA
# takes about 18-20% of network arrivals rather than its uniform tenth, so with
# the comb at 20.5/h, the FATO at 24.0/h and the gate at 26.7/h:
#
#   network   THA arr/h (direct/routed)   what THA exceeds
#      90        16.1 / 17.9              nothing
#     110        19.7 / 21.9              the comb, routed only
#     130        23.3 / 25.9              the comb; and the FATO on routed
#     150        26.8 / 29.8              all three, but service falls to ~75%
#
# At 90 the layers were being compared where nothing binds. 130 is past the knee
# for both configurations (84% and 82% served), throughput is still rising, and
# the routed network crosses the FATO ceiling -- the constraint the whole
# capacity argument rests on. 150 would engage every ceiling but the network is
# collapsing there rather than merely stressed.
TERMINAL = {"vertical_climb", "transition_out", "transition_in",
            "vertical_descent", "approach", "tma_hold"}
PHASES = ["climb", "cruise", "descent", "tma_hold", "approach", "other"]
EDGES = np.array([0, 5, 10, 20, 40, 80, 200]) * 1000.0


def bucket(p):
    p = str(p)
    return p if p in PHASES else ("other" if p not in TERMINAL else "approach")


def one(network, strategic, seed, rate, hours=HOURS):
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=rate, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net,
                     strategic=STRAT[strategic](), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), hours * 3600.0 + 3600.0)
    return sim, (res if isinstance(res, dict) else vars(res))


def detail(sim):
    """Event- and vertiport-level detail, for the study figures."""
    ev = sim.events_df()
    it = ev[ev.kind == "intrusion"] if len(ev) else ev
    rs = ev[ev.kind == "resolved"] if len(ev) else ev
    sat = ev[ev.kind == "resolution_saturated"] if len(ev) else ev
    codes = sorted(sim.net.codes)

    def nearest(x, y):
        best, bd = None, 1e18
        for c in codes:
            n = sim.nodes[c]
            d = math.hypot(x - n.x, y - n.y)
            if d < bd:
                best, bd = c, d
        return best, bd

    ph = collections.Counter()
    # a run can have no LoS at all (procedure + scenario battery): no phase columns
    for a, b in (zip(it.phase_a, it.phase_b) if len(it) and "phase_a" in it else ()):
        ph[bucket(a)] += 1
        ph[bucket(b)] += 1
    di = np.array([nearest(x, y)[1] for x, y in zip(it.x, it.y)]) if len(it) else np.array([])
    dist = (np.histogram(di, bins=EDGES)[0] if len(di) else np.zeros(len(EDGES) - 1)).tolist()
    near = collections.Counter(nearest(x, y)[0] for x, y in zip(it.x, it.y)) if len(it) else collections.Counter()
    geom = collections.Counter(str(g) for g in it.geometry) if "geometry" in it else collections.Counter()

    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    done = dem[dem.status == "served"]
    port = {}
    for c in codes:
        arr = done[done.landed_at == c]
        dep = dem[dem.origin == c]
        marg = (arr.soc_arr - sim.reserve) * 100.0
        port[c] = dict(
            arrivals=int(len(arr)), departures=int(len(dep)),
            median_margin=float(marg.median()) if len(marg) else None,
            pct_borrowed=float(100.0 * (marg < 0).mean()) if len(marg) else 0.0,
            strat_min=float(dep.strategic_delay_s.fillna(0).mean() / 60.0) if len(dep) else 0.0,
            ground_min=float((dep.dep_delay_s.fillna(0) - dep.strategic_delay_s.fillna(0)).clip(lower=0).mean() / 60.0) if len(dep) else 0.0,
            hold_min=float(arr.hold_min.fillna(0).mean()) if len(arr) else 0.0,
        )
    return dict(codes=codes, phase=dict(ph), dist=dist, near=dict(near),
                geometry=dict(geom), n_resolved=int(len(rs)),
                n_clipped=int(len(sat)), port=port)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rate-ref", type=float, default=None,
                    help="demand at which the study figures are taken")
    a = ap.parse_args()
    ref = a.rate_ref if a.rate_ref is not None else RATE_REF
    rates = ([24.0, 60.0, ref, 130.0] if a.quick
             else sorted({12.0, 24.0, 40.0, 60.0, 90.0, ref, 130.0, 180.0}))
    os.makedirs(OUT, exist_ok=True)
    rows, details = [], {}
    n = 0
    for net, tag in NETS:
        for strategic in STRAT:
            # the demand CURVE only needs rbs; the other layers only at the ref rate
            use = rates if strategic == "rbs" else [ref]
            for rate in use:
                for seed in SEEDS:
                    sim, r = one(net, strategic, seed, rate)
                    n += 1
                    rows.append(dict(network=net, config=tag, strategic=strategic,
                                     rate=rate, seed=seed,
                                     n_filed=r["n_flights"], n_done=r["n_done"],
                                     served_pct=100.0 * r["n_done"] / max(r["n_flights"], 1),
                                     served_per_hr=r["n_done"] / HOURS,
                                     n_intrusions=r.get("n_intrusions", 0),
                                     n_resolutions=r.get("n_resolutions", 0),
                                     ground_delay_min=r["mean_ground_delay_s"] / 60.0,
                                     strategic_delay_min=r["mean_strategic_delay_s"] / 60.0,
                                     hold_min=r["mean_hold_s"] / 60.0))
                    print(f"  [{n:3d}] {tag:<7} {strategic:<8} rate {rate:5.0f} seed {seed} "
                          f"-> served {r['n_done']:4d} intr {r.get('n_intrusions',0):3d}",
                          flush=True)
                    if rate == ref:
                        details.setdefault(f"{tag}|{strategic}", []).append(detail(sim))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "vhatt_sweep.csv"), index=False)
    with open(os.path.join(OUT, "vhatt_detail.json"), "w") as f:
        json.dump(details, f)
    print(f"\n  {len(df)} runs -> research/sweeps/out/vhatt_sweep.csv")
    print(f"  detail for {len(details)} (config, strategic) pairs -> vhatt_detail.json")


if __name__ == "__main__":
    main()
