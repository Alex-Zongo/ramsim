"""
Stochastic wind sweep: one run per wind REALISATION, both networks.

A filed schedule is deterministic -- repeating a run with a different simulation
seed changes nothing. What varies an operational outcome is the weather, so the
unit of a stochastic sweep here is a wind realisation, not a seed.

    python research/sweeps/wind_sweep.py [n_realisations]
"""
from __future__ import annotations
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "tikz", "data_wind")

from ramsim.networks import load_network                                  # noqa: E402
from ramsim.build_models import build_joby                                # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, load_agent_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.deconfliction import VertiportCapacityAwareStrategic                   # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                           # noqa: E402
from ramsim.wind import WindParams, WindField                             # noqa: E402

CASES = [("nyc", "examples/schedule_NY_1_vertiport-throughput_converted.json"),
         ("tn", "examples/schedule_sample_tn_1.json")]
# A moderate coastal/urban climate: 10 kt mean at 10 m, prevailing westerly,
# loosely concentrated so realisations genuinely differ in direction.
CLIMATE = WindParams(mean_speed_ms=10.0 * 0.514444, prevailing_deg=270.0,
                     direction_concentration=1.5, turbulence_intensity=0.12)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    os.makedirs(OUT, exist_ok=True)
    m = set_operational_altitude(build_joby("current"))
    for netname, SCH in CASES:
        net = load_network(netname)
        path = os.path.join(ROOT, SCH)
        codes = {s[k] for a in json.load(open(path)) for s in a["segments"]
                 for k in ("origin", "destination")}
        sched, fleet, _ = load_agent_schedule(
            path, code_map={c: c.upper() for c in codes}, model=m, net=net)
        hours = max(t for t, *_ in sched) / 3600.0 + 0.6
        rows = []
        print(f"\n{netname}: {len(sched)} legs, fleet {fleet}, {n} wind realisations")
        print(f"  {'real':>4} {'kt':>6} {'dir':>5} {'served%':>8} {'intr':>5} "
              f"{'resol':>6} {'kWh/leg':>8} {'hold_min':>9} {'delay_min':>10}")
        for k in range(n + 1):
            wind = None if k == 0 else WindField(params=CLIMATE, seed=k)
            sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False,
                                          fleet_size=fleet, wind=wind),
                             seed=1, net=net,
                             strategic=VertiportCapacityAwareStrategic(1.5),
                             dispatcher=AnticipatoryDispatcher())
            r = sim.run(sched, hours * 3600.0)
            w = wind.summary() if wind else dict(speed_ref_kt=0.0, direction_deg=0.0)
            served = 100 * r["n_done"] / max(r["n_flights"], 1)
            rows.append((k, w["speed_ref_kt"], w["direction_deg"], served,
                         r["n_intrusions"], r["n_resolutions"],
                         r["mean_energy_kwh"], r["mean_hold_s"] / 60,
                         r["mean_ground_delay_s"] / 60))
            print(f"  {k:>4} {w['speed_ref_kt']:6.1f} {w['direction_deg']:5.0f} "
                  f"{served:8.1f} {r['n_intrusions']:5d} {r['n_resolutions']:6d} "
                  f"{r['mean_energy_kwh']:8.2f} {r['mean_hold_s']/60:9.2f} "
                  f"{r['mean_ground_delay_s']/60:10.2f}", flush=True)
        with open(os.path.join(OUT, f"{netname}.dat"), "w") as f:
            f.write("# realisation wind_kt dir_deg served_pct intrusions "
                    "resolutions kwh_per_leg hold_min delay_min\n")
            for r in rows:
                f.write(" ".join(f"{x:.3f}" if isinstance(x, float) else str(x)
                                 for x in r) + "\n")
        wind_rows = rows[1:]
        if wind_rows:
            print(f"\n  still air: served {rows[0][3]:.1f}%, "
                  f"{rows[0][6]:.2f} kWh/leg")
            print(f"  with wind: served {st.mean(r[3] for r in wind_rows):.1f}"
                  f" +- {st.stdev(r[3] for r in wind_rows):.1f}%, "
                  f"{st.mean(r[6] for r in wind_rows):.2f}"
                  f" +- {st.stdev(r[6] for r in wind_rows):.2f} kWh/leg")
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
