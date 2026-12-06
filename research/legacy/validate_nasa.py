"""
validate_nasa.py
================
Builds the NASA six-tiltrotor full-electric reference vehicle [NASA-6TR] inside
evtol_dynamics_v2 and validates the model against NASA's published performance:
D/q, best-range speed, maximum speed, mission energy and block time.

Then rescales to a Joby-S4-class vehicle at CURRENT battery technology and
re-derives the Tennessee network consequences.

Run:  python3 validate_nasa.py
"""
import math
import numpy as np
import pandas as pd

import ramsim.evtol_config as cfg
import ramsim.evtol_dynamics_v2 as v2
from ramsim.build_models import build_nasa, build_joby

KT = 0.514444
N = cfg.NASA_6TR_E


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Vehicle construction is delegated to build_models.py so that every script in
# the project instantiates IDENTICAL vehicles. This module previously carried a
# duplicate NASA builder; the two were verified identical at the time of the
# refactor (0 differing fields) but nothing prevented them drifting apart.
# `build_nasa_6tr` is retained as a backwards-compatible alias.
# ---------------------------------------------------------------------------
build_nasa_6tr = build_nasa


# ---------------------------------------------------------------------------
def speed_sweep(m: v2.EVTOLModel, vmin=30.0, vmax=115.0, n=90) -> pd.DataFrame:
    rows = []
    for v in np.linspace(vmin, vmax, n):
        ev = m.evaluate(m.ac.alt_cruise, v, 0.0, 0.0, 0.0, 0.9)
        rows.append(dict(v=v, v_kt=v / KT, p_kw=ev["p_drawn"] / 1e3,
                         ld=ev["ld"], eta=ev["eta_prop_eff"],
                         p_avail_kw=ev["p_avail"] / 1e3,
                         range_param=v / max(ev["p_drawn"], 1.0)))
    return pd.DataFrame(rows)


def main():
    print(cfg.summary_table())
    print()
    m = build_nasa_6tr()
    ac = m.ac

    # ---- 1. drag ----
    rho, _, a = m.env.state(ac.alt_cruise)
    V = N["v_br_kt"] * KT
    d = v2.cd_cruise_build(ac, rho, V, a, 0.0, math.radians(4.0))
    dq = sum(d.values()) * ac.geom.wing_area * ac.cal.cd_scale
    print("=" * 70)
    print("VALIDATION 1 -- parasite drag")
    print(f"  model D/q  {dq:.4f} m^2 ({dq/0.09290:.3f} ft^2)")
    print(f"  NASA  D/q  {N['drag_d_over_q_m2']:.4f} m^2 (4.750 ft^2)")
    print(f"  error      {100*(dq-N['drag_d_over_q_m2'])/N['drag_d_over_q_m2']:+.1f}%")

    # ---- 2. best range speed & max speed ----
    sw = speed_sweep(m)
    i_br = sw.range_param.idxmax()
    v_br = sw.loc[i_br, "v_kt"]
    feas = sw[sw.p_kw <= sw.p_avail_kw]
    v_max = feas.v_kt.max() if len(feas) else float("nan")
    print()
    print("VALIDATION 2 -- speeds")
    print(f"  {'':12s} {'model':>9s} {'NASA':>9s} {'error':>9s}")
    print(f"  {'V_br [kt]':12s} {v_br:9.1f} {N['v_br_kt']:9.1f} {100*(v_br-N['v_br_kt'])/N['v_br_kt']:+8.1f}%")
    print(f"  {'V_max [kt]':12s} {v_max:9.1f} {N['v_max_kt']:9.1f} {100*(v_max-N['v_max_kt'])/N['v_max_kt']:+8.1f}%")
    ev_br = m.evaluate(ac.alt_cruise, N["v_br_kt"] * KT, 0, 0, 0, 0.9)
    print(f"  at V_br: P={ev_br['p_drawn']/1e3:.0f} kW, L/D={ev_br['ld']:.1f}, "
          f"eta_p={ev_br['eta_prop_eff']:.3f}, rpm={ev_br['rpm']:.0f}, "
          f"tip={ev_br['rpm']*2*math.pi/60*ac.rotor_radius:.0f} m/s")

    # ---- 3. mission energy vs NASA sizing mission ----
    trip_m = N["mission_trip_nm"] * 1852.0
    r1 = m.fly(trip_m)
    e_two_trips = 2 * r1.summary["energy_kwh"]
    p_cruise = m.cruise_power_w()
    e_reserve = p_cruise * N["reserve_cruise_min"] * 60.0 / 3.6e6
    e_total = e_two_trips + e_reserve
    print()
    print("VALIDATION 3 -- sizing mission energy (2 x 37.5 nm + 20 min reserve)")
    print(f"  model: 2 trips {e_two_trips:6.1f} kWh + reserve {e_reserve:5.1f} kWh = {e_total:6.1f} kWh")
    print(f"  NASA published energy burn                          = {N['energy_burn_j']/3.6e6:6.1f} kWh")
    print(f"  error {100*(e_two_trips-N['energy_burn_j']/3.6e6)/(N['energy_burn_j']/3.6e6):+.1f}% "
          f"(NASA 'energy burn' excludes the unused reserve)")
    print(f"  block time model {2*r1.summary['block_time_min']:.1f} min vs NASA {N['block_time_min']:.1f} min")

    print()
    print("  phase breakdown, one 37.5 nm trip:")
    print(r1.phase_summary.round(2).to_string(index=False))

    # ---- 4. Joby-class at current battery tech ----
    print()
    print("=" * 70)
    print("RESCALED: Joby-S4-class, TWO battery technology levels")
    for tech in ("nasa_advanced", "current"):
        m2 = build_joby(tech)          # canonical constructor
        rng = m2.max_range_km()
        print(f"\n  --- {m2.tech_label} ---")
        print(f"      battery pack {m2.bat.capacity_kwh:.0f} kWh")
        print(f"      hover {m2.hover_power_w()/1e3:.0f} kW | cruise {m2.cruise_power_w()/1e3:.0f} kW"
              f" | reserve {100*m2.reserve_soc():.0f}%")
        print(f"      RANGE {rng:.0f} km")
        M = v2.od_matrix_km(); ids = list(M.index)
        pairs = [(i, j, M.loc[i, j]) for a_, i in enumerate(ids) for j in ids[a_+1:]]
        ok = [p_ for p_ in pairs if p_[2] <= rng]
        print(f"      TN network: {len(ok)}/45 direct legs feasible")
        for dd in (30, 60, 100):
            if dd < rng:
                print(f"        hold budget @ {dd:3d} km: {m2.max_hold_s(dd*1e3):5.0f} s")


if __name__ == "__main__":
    main()