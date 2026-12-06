"""
Fly the battery team's baseline mission on their vehicle AND on ours.

The battery-modelling task (Aurora reference deck, 2026) specifies a baseline
eVTOL and a baseline mission with reserve, and quotes 112 kWh consumed. This runs
that exact mission profile -- their segment times, ranges and altitudes -- through
our first-principles power model, on their vehicle and on our Joby build, so the
two tasks can be reconciled on identical inputs.

    python research/sweeps/aurora_baseline_check.py
"""
from __future__ import annotations
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.build_models import build_aurora_baseline, build_joby   # noqa: E402

FT = 0.3048
# (name, duration_s, ground_range_km, alt_start_ft, alt_end_ft) -- verbatim from
# the deck's "Baseline mission with Reserve" table and profile diagram.
MISSION = [
    ("Ground idle",           90,  0.0,  0,    0),
    ("Hover",                 30,  0.0,  0,  250),
    ("Climb",                180,  9.0, 250, 2500),
    ("Cruise",               540, 36.0, 2500, 2500),
    ("Descent",              180,  9.0, 2500, 250),
    ("Landing hover",         30,  0.0, 250,    0),
]
RESERVE = [
    ("Reserve climb",         56,  2.8, 250, 1500),
    ("Reserve cruise",       150, 10.0, 1500, 1500),
    ("Reserve descent",       60,  3.0, 1500, 250),
    ("Reserve landing hover", 30,  0.0, 250,    0),
]
STATED_MISSION_KWH = 112.0
STATED_RESERVE_KWH = 27.0


def segment_power(m, name, dur, rng_km, h0_ft, h1_ft, soc=0.6):
    """Pack power for one segment, flown exactly as the deck specifies it."""
    ac = m.ac
    h0, h1 = h0_ft * FT, h1_ft * FT
    h_mid = 0.5 * (h0 + h1)
    vs = (h1 - h0) / dur                      # implied vertical speed
    v_h = rng_km * 1000.0 / dur               # implied ground speed
    if name == "Ground idle":
        return ac.p_hotel, v_h, vs
    if "over" in name:                        # hover / landing hover
        return m.evaluate(max(h_mid, 1.0), 0.0, 0.0, 0, vs, soc)["p_drawn"], v_h, vs
    gamma = math.atan2(vs, max(v_h, 1e-3))
    v_air = math.hypot(v_h, vs)
    return m.evaluate(max(h_mid, 1.0), v_air, gamma, 0, vs, soc)["p_drawn"], v_air, vs


def fly(m, label):
    ac = m.ac
    print(f"\n{'='*78}\n{label}  --  {ac.name}")
    print(f"  mass {ac.mass_empty + ac.mass_payload:.0f} kg | "
          f"L/D {m.evaluate(ac.alt_cruise, ac.v_cruise, 0,0,0,0.6)['ld']:.2f} | "
          f"pack {m.bat.capacity_kwh:.0f} kWh | installed "
          f"{ac.lim.shaft_power_per_rotor*ac.n_rotors/1e3:.0f} kW")
    print(f"  {'segment':22s}{'s':>5}{'km':>7}{'v_air':>8}{'vs':>7}{'kW':>9}{'kWh':>8}")
    totals = {}
    for tag, segs in (("mission", MISSION), ("reserve", RESERVE)):
        tot = 0.0
        for (name, dur, rng, h0, h1) in segs:
            p, v, vs = segment_power(m, name, dur, rng, h0, h1)
            e = p * dur / 3.6e6
            tot += e
            print(f"  {name:22s}{dur:5d}{rng:7.1f}{v:8.1f}{vs:7.2f}"
                  f"{p/1e3:9.1f}{e:8.2f}")
        totals[tag] = tot
        print(f"  {'':22s}{'':5}{'':7}{'':8}{'':7}{tag + ' total':>9}{tot:8.2f}")
    return totals


def main():
    print("Battery-team baseline mission, flown through our power model.")
    print(f"Deck states: {STATED_MISSION_KWH:.0f} kWh consumed, "
          f"{STATED_RESERVE_KWH:.0f} kWh consumable reserve.")

    # internal consistency of the deck's own numbers
    print("\nImplied rates vs the deck's stated vehicle limits:")
    for (name, dur, rng, h0, h1) in MISSION + RESERVE:
        vs = (h1 - h0) * FT / dur
        if abs(vs) > 1e-6:
            lim = 4.0 if vs > 0 else -3.8
            flag = "  <-- EXCEEDS stated limit" if abs(vs) > abs(lim) + 1e-6 else ""
            print(f"  {name:22s} implied {vs:+.2f} m/s vs stated "
                  f"{lim:+.1f} m/s{flag}")

    results = {}
    for label, m in (("THEIR VEHICLE", build_aurora_baseline()),
                     ("OUR JOBY BUILD", build_joby("current"))):
        results[label] = fly(m, label)

    a, j = results["THEIR VEHICLE"], results["OUR JOBY BUILD"]
    print(f"\n{'='*78}\nRECONCILIATION\n")
    print(f"  {'':22s}{'their vehicle':>16}{'our Joby':>12}{'deck':>9}")
    print(f"  {'mission energy [kWh]':22s}{a['mission']:16.1f}{j['mission']:12.1f}"
          f"{STATED_MISSION_KWH:9.1f}")
    print(f"  {'reserve energy [kWh]':22s}{a['reserve']:16.1f}{j['reserve']:12.1f}"
          f"{STATED_RESERVE_KWH:9.1f}")
    print(f"  {'total [kWh]':22s}{a['mission']+a['reserve']:16.1f}"
          f"{j['mission']+j['reserve']:12.1f}"
          f"{STATED_MISSION_KWH+STATED_RESERVE_KWH:9.1f}")
    km = sum(s[2] for s in MISSION)
    print(f"\n  mission ground range {km:.0f} km")
    print(f"  energy per km: their vehicle {a['mission']/km:.2f} kWh/km, "
          f"our Joby {j['mission']/km:.2f} kWh/km "
          f"({a['mission']/max(j['mission'],1e-9):.2f}x)")
    print(f"  vs deck: their vehicle {100*a['mission']/STATED_MISSION_KWH-100:+.1f}%, "
          f"our Joby {100*j['mission']/STATED_MISSION_KWH-100:+.1f}%")


if __name__ == "__main__":
    main()
