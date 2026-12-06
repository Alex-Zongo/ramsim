"""Measure the unimpeded leg-energy tables used by build_schedule (2026-11-30).

    python research/sweeps/build_leg_energy.py [tn_vhatt tn_vhatt_routed] [--jobs 8]

Writes src/ramsim/data/leg_energy/<network>.json and prints, per network, the
schedulable pairs under the old cruise-only estimate and under the table.
Re-run whenever the vehicle, the network file or the flight procedures change.
"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("networks", nargs="*", default=["tn_vhatt", "tn_vhatt_routed"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    from ramsim.network_sim import leg_energy_table, od_matrix_km, set_operational_altitude
    from ramsim.networks import load_network
    from ramsim.build_models import build_joby
    m = set_operational_altitude(build_joby())
    rng_km = m.max_range_km(soc0=0.90)
    for key in a.networks:
        doc = leg_energy_table(key, jobs=a.jobs)
        net = load_network(key)
        M = od_matrix_km(net, routed=bool(net.routes))
        res = doc["reserve_soc"]
        old = {(o, d) for o in M.index for d in M.index if o != d and 0 < M.loc[o, d] <= rng_km}
        new = {tuple(k.split("-", 1)) for k, v in doc["soc"].items() if res + v <= 0.90}
        print(f"\n{key}: schedulable ordered pairs  old (<= {rng_km:.1f} km) {len(old)}  ->  measured {len(new)}")
        for o, d in sorted(old - new):
            k = f"{o}-{d}"
            e = doc["soc"].get(k)
            print(f"   dropped {k:8s} {M.loc[o, d]:6.1f} km  needs {'n/a' if e is None else f'{100*(res+e):.1f}% SoC'}")
        for o, d in sorted(new - old):
            print(f"   added   {o}-{d}  {M.loc[o, d]:6.1f} km")
