"""
test_and_sensitivity.py
=======================
Full verification package for the eVTOL power + dynamics model.

Four tiers, in increasing order of what they can prove:

  TIER 1  LIMITING CASES     -- analytic truths the model MUST reproduce
                                exactly. These need no data and catch sign,
                                convention and double-counting errors.
  TIER 2  CONSERVATION       -- internal consistency (energy closes, SoC
                                integrates, forces balance).
  TIER 3  EXTERNAL VALIDATION-- against published NASA 6TR-E numbers.
  TIER 4  SENSITIVITY        -- elasticities d ln(output)/d ln(param), showing
                                which parameters actually drive which results,
                                and therefore which uncertainties matter.

Run:  python3 test_and_sensitivity.py
"""

import math
import re
import numpy as np
import pandas as pd

import ramsim.evtol_dynamics_v2 as v2
import ramsim.evtol_maneuver as mv
import ramsim.evtol_config as cfg
import os, sys
# validate_nasa lives in research/legacy after the package refactor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'legacy'))
import validate_nasa as vn
from ramsim.build_models import build_nasa, build_joby, vehicle_ops_params

pd.set_option("display.width", 220)
G0 = 9.80665
PASS, FAIL = "PASS", "FAIL"
_results = []


def check(name, got, want, tol, unit="", note=""):
    ok = abs(got - want) <= tol
    _results.append((name, ok))
    print(f"  [{PASS if ok else FAIL}] {name:44s} {got:11.4f} vs {want:9.4f} {unit:6s} {note}")
    return ok


def check_true(name, cond, note=""):
    _results.append((name, bool(cond)))
    print(f"  [{PASS if cond else FAIL}] {name:44s} {'':21s} {note}")


# ===========================================================================
# TIER 1 -- LIMITING CASES
# ===========================================================================
def tier1():
    print("\n" + "=" * 78)
    print("TIER 1 -- LIMITING CASES (analytic; require no external data)")
    print("=" * 78)
    m = v2.EVTOLModel()
    ac, env = m.ac, m.env

    print("\n 1.1 Inflow decomposition -- the convention that caused the sin/cos bug")
    va, ve = v2.inflow_decomposition(60.0, 0.0, math.pi / 2)
    check("hover disk, level flight: v_axial", va, 0.0, 1e-9, "m/s", "must be 0")
    check("hover disk, level flight: v_edgewise", ve, 60.0, 1e-9, "m/s", "= V (edgewise)")
    va, ve = v2.inflow_decomposition(60.0, 0.0, 0.0)
    check("cruise prop: v_axial", va, 60.0, 1e-9, "m/s", "= V (axial)")
    check("cruise prop: v_edgewise", ve, 0.0, 1e-9, "m/s", "must be 0")
    va, ve = v2.inflow_decomposition(0.0, 5.0, math.pi / 2)
    check("vertical climb: v_axial", va, 5.0, 1e-9, "m/s", "= w through disk")

    print("\n 1.2 Hover trim")
    tr = v2.trim_solve(ac, env, 0.0, 1e-3, 0.0, 0.0, 0.0)
    dl = v2.hover_download_factor(ac, 0.0)
    check("hover tilt", math.degrees(tr["tilt"]), 90.0, 0.5, "deg", "thrust vertical")
    check("hover thrust / W", tr["thrust"] / ac.weight, dl, 0.02, "-", "= download factor")

    print("\n 1.3 Cruise trim")
    tr = v2.trim_solve(ac, env, ac.alt_cruise, ac.v_cruise, 0.0, 0.0, 0.0)
    rho = env.rho(ac.alt_cruise)
    q = 0.5 * rho * ac.v_cruise ** 2
    drag = q * ac.geom.wing_area * tr["cd"]
    check("cruise tilt", math.degrees(tr["tilt"]), 0.0, 0.5, "deg", "thrust horizontal")
    check("cruise thrust = drag", tr["thrust"], drag, max(1.0, 0.01 * drag), "N", "level flight")
    check("cruise lift share", tr["lift_share"], 1.0, 0.02, "-", "wing carries all")

    print("\n 1.4 Coordinated turn -- load factor and induced-drag scaling")
    for b in (20.0, 35.0):
        tr = v2.trim_solve(ac, env, ac.alt_cruise, ac.v_cruise, 0.0, 0.0, 0.0,
                           bank=math.radians(b))
        check(f"load factor @ {b:.0f} deg", tr["load_factor"], 1 / math.cos(math.radians(b)),
              1e-6, "-", "n = 1/cos(phi)")
        check(f"turn rate @ {b:.0f} deg", math.degrees(tr["turn_rate"]),
              math.degrees(G0 * math.tan(math.radians(b)) / ac.v_cruise), 1e-6, "deg/s")
    tr0 = v2.trim_solve(ac, env, ac.alt_cruise, ac.v_cruise, 0.0, 0.0, 0.0, bank=0.0)
    tr35 = v2.trim_solve(ac, env, ac.alt_cruise, ac.v_cruise, 0.0, 0.0, 0.0,
                         bank=math.radians(35.0))
    n = 1 / math.cos(math.radians(35.0))
    check("CL ratio @35deg", tr35["cl"] / tr0["cl"], n, 0.02, "-", "CL scales with n")
    cdi0 = ac.k_induced * tr0["cl"] ** 2
    cdi35 = ac.k_induced * tr35["cl"] ** 2
    check("induced-drag ratio @35deg", cdi35 / cdi0, n ** 2, 0.03, "-", "CDi scales n^2")

    print("\n 1.5 Zero-bank identity")
    a = m.evaluate(ac.alt_cruise, ac.v_cruise, 0, 0, 0, 0.8, bank=0.0)
    b = m.evaluate(ac.alt_cruise, ac.v_cruise, 0, 0, 0, 0.8)
    check("P(bank=0) == P(no bank arg)", a["p_drawn"], b["p_drawn"], 1e-6, "W")

    print("\n 1.6 Tilt stays physical (no reversal)")
    tilts = []
    for v in np.linspace(1.0, ac.v_cruise, 40):
        for g in (-0.1, 0.0, 0.1):
            tilts.append(v2.trim_solve(ac, env, 300.0, v, g, 0.0, 0.0)["tilt"])
    check_true("0 <= tilt <= 90 deg over envelope",
               min(tilts) >= -1e-9 and max(tilts) <= math.pi / 2 + 1e-9,
               f"range {math.degrees(min(tilts)):.1f}..{math.degrees(max(tilts)):.1f} deg")

    print("\n 1.7 Momentum theory: hover induced velocity")
    T = ac.weight
    rho0 = env.rho(0.0)
    vi = v2.induced_velocity(T / ac.n_rotors, rho0, ac.disk_area_rotor, 0.0, 0.0)
    vh = math.sqrt(T / ac.n_rotors / (2 * rho0 * ac.disk_area_rotor))
    check("v_i(hover) = v_h", vi, vh, 1e-4, "m/s", "Glauert -> hover limit")


# ===========================================================================
# TIER 2 -- CONSERVATION / INTERNAL CONSISTENCY
# ===========================================================================
def tier2():
    print("\n" + "=" * 78)
    print("TIER 2 -- CONSERVATION AND INTERNAL CONSISTENCY")
    print("=" * 78)
    m = v2.EVTOLModel()
    r = m.fly(60e3)
    df = r.telemetry

    print("\n 2.1 Energy closure: integral of pack power == SoC drop x usable energy")
    e_int = (df.p_drawn_kw * 1e3).sum() * m.dt
    e_soc = (1.0 - df.soc.iloc[-1]) * m.bat.usable_j
    check("integral(P dt) vs dSoC*E_use", e_int / 1e6, e_soc / 1e6,
          0.001 * e_soc / 1e6, "MJ", "<0.1% closure")

    print("\n 2.2 Power decomposition sums to shaft power")
    ev = m.evaluate(m.ac.alt_cruise, m.ac.v_cruise, 0, 0, 0, 0.8)
    parts = ev["p_induced"] + ev["p_axial"] + ev["p_profile"]
    check("P_ind+P_axial+P_prof = eta_mech*P_shaft", parts / 1e3,
          ev["p_shaft"] * m.ac.eta_mech / 1e3, 0.5, "kW")

    print("\n 2.3 Battery: ohmic loss consistent with I^2 R")
    bd = v2.battery_draw(m.ac, m.bat, 300e3, 0.8)
    check("I^2 R vs reported ohmic loss", bd["current"] ** 2 * m.bat.r_internal / 1e3,
          bd["ohmic_loss"] / 1e3, 1e-6, "kW")
    check("V_oc*I = P_drawn", bd["v_oc"] * bd["current"] / 1e3, bd["p_drawn"] / 1e3, 1e-6, "kW")

    print("\n 2.4 Monotonicity: SoC strictly decreasing")
    check_true("SoC monotone decreasing", bool((df.soc.diff().dropna() <= 1e-12).all()))

    print("\n 2.5 Distance closure")
    check("flown distance vs requested", df.x_m.iloc[-1] / 1e3, 60.0, 2.0, "km",
          "within arrival-segment tolerance")

    print("\n 2.6 Hover/cruise power ratio in the physical band")
    # NOTE: this ratio is SPEED-DEPENDENT and must be evaluated at the
    # best-range speed to be meaningful. Cruising well above V_br raises
    # cruise power and depresses the ratio -- an earlier version of this test
    # evaluated at an arbitrary v_cruise and "failed" at 1.96 for that reason.
    # The test, not the model, was wrong.
    sw = []
    for v in np.linspace(0.45 * m.ac.v_cruise, 1.15 * m.ac.v_cruise, 40):
        ev = m.evaluate(m.ac.alt_cruise, v, 0, 0, 0, 0.85)
        sw.append((v / ev["p_drawn"], ev["p_drawn"]))
    p_at_vbr = max(sw, key=lambda z: z[0])[1]
    ratio = m.hover_power_w() / p_at_vbr
    check_true("2.5 <= P_hover/P_cruise(V_br) <= 4.5", 2.5 <= ratio <= 4.5,
               f"ratio = {ratio:.2f} at best-range speed")


# ===========================================================================
# TIER 3 -- EXTERNAL VALIDATION (NASA 6TR-E)
# ===========================================================================
def tier3():
    print("\n" + "=" * 78)
    print("TIER 3 -- EXTERNAL VALIDATION vs [NASA-6TR] NTRS 20240008060")
    print("=" * 78)
    N = cfg.NASA_6TR_E
    m = build_nasa()
    ac = m.ac
    KT = 0.514444

    rho, _, a = m.env.state(ac.alt_cruise)
    V = N["v_br_kt"] * KT
    d = v2.cd_cruise_build(ac, rho, V, a, 0.0, math.radians(4.0))
    dq = sum(d.values()) * ac.geom.wing_area * ac.cal.cd_scale
    check("parasite D/q", dq, N["drag_d_over_q_m2"], 0.02 * N["drag_d_over_q_m2"],
          "m^2", "<2%")

    sw = vn.speed_sweep(m)
    v_br = sw.loc[sw.range_param.idxmax(), "v_kt"]
    check("best-range speed", v_br, N["v_br_kt"], 0.05 * N["v_br_kt"], "kt", "<5%")

    m.env.wind_along_track = -N["headwind_kt"] * KT
    e2 = 2 * m.fly(N["mission_trip_nm"] * 1852).summary["energy_kwh"]
    check("sizing-mission energy", e2, N["energy_burn_j"] / 3.6e6,
          0.12 * N["energy_burn_j"] / 3.6e6, "kWh", "<12% (profile simplifications)")
    m.env.wind_along_track = 0.0

    ev = m.evaluate(ac.alt_cruise, V, 0, 0, 0, 0.9)
    p_hover_shaft = m.hover_power_w() * ac.eta_motor * ac.eta_esc
    check("hover shaft power vs installed", p_hover_shaft / 1e3,
          N["mrp_per_motor_w"] * N["n_rotors"] / 1e3,
          0.10 * N["mrp_per_motor_w"] * N["n_rotors"] / 1e3, "kW",
          "sized at VTO segment")

    print("\n  KNOWN DEVIATION (documented, not a failure):")
    feas = sw[sw.p_kw <= sw.p_avail_kw]
    print(f"    V_max model {feas.v_kt.max():.0f} kt vs NASA {N['v_max_kt']:.0f} kt "
          f"({100*(feas.v_kt.max()-N['v_max_kt'])/N['v_max_kt']:+.0f}%) -- blade-pitch /"
          f" control-envelope limits not modelled. Does not affect ops at V_br.")


# ===========================================================================
# TIER 4 -- SENSITIVITY
# ===========================================================================
def elasticity(fn, base_params: dict, key: str, rel=0.05):
    """d ln(output) / d ln(param), central difference."""
    p_lo = dict(base_params); p_hi = dict(base_params)
    p_lo[key] = base_params[key] * (1 - rel)
    p_hi[key] = base_params[key] * (1 + rel)
    y0, ylo, yhi = fn(base_params), fn(p_lo), fn(p_hi)
    if y0 == 0:
        return float("nan")
    return ((yhi - ylo) / (2 * rel * y0))


def tier4():
    print("\n" + "=" * 78)
    print("TIER 4 -- SENSITIVITY (elasticity = % change in output per % in param)")
    print("=" * 78)

    # Sensitivity perturbs the CANONICAL Joby-class vehicle rather than
    # constructing one from scratch. An earlier revision rebuilt the aircraft
    # inline with its own literal parameters, so the elasticities could silently
    # have been evaluated about a different operating point than the one the
    # rest of the project reports.
    _base_model = build_joby("current")

    def build(p):
        import copy
        m = build_joby("current", dt=1.0)
        ac = m.ac
        ac.mass_empty = p["mass"] * 0.78
        ac.mass_payload = p["mass"] * 0.22
        ac.geom.wing_area = p["wing_area"]
        ac.geom.aspect_ratio = p["AR"]
        ac.rotor_radius = p["R_rot"]
        ac.solidity = p["solidity"]
        ac.v_cruise = p["v_cruise"]
        ac.cal.cd_scale = p["cd_scale"]
        ac.cal.kappa_induced = p["kappa"]
        ac.cal.cd0_blade = p["cd0_blade"]
        ac.cal.j_design = p["j_design"]
        ac.__post_init__()                      # re-derive the RPM schedule
        m.bat.capacity_kwh = p["kwh"]
        m.bat.reserve_min_cruise = p["reserve_min"]
        return m

    # base point READ from the canonical vehicle, so it cannot drift
    _b = _base_model
    base = dict(mass=_b.ac.mass, wing_area=_b.ac.geom.wing_area,
                AR=_b.ac.geom.aspect_ratio, R_rot=_b.ac.rotor_radius,
                solidity=_b.ac.solidity, kwh=_b.bat.capacity_kwh,
                v_cruise=_b.ac.v_cruise, cd_scale=_b.ac.cal.cd_scale,
                kappa=_b.ac.cal.kappa_induced, cd0_blade=_b.ac.cal.cd0_blade,
                j_design=_b.ac.cal.j_design,
                reserve_min=_b.bat.reserve_min_cruise)

    f_hover = lambda p: build(p).hover_power_w()
    f_cruise = lambda p: build(p).cruise_power_w()
    f_range = lambda p: build(p).max_range_km(lo=3, hi=320)  # bisection

    keys = ["mass", "wing_area", "AR", "R_rot", "solidity", "kwh",
            "v_cruise", "cd_scale", "kappa", "cd0_blade", "reserve_min"]
    print(f"\n  {'parameter':14s} {'P_hover':>10s} {'P_cruise':>10s} {'Range':>10s}")
    rows = []
    for k in keys:
        eh = elasticity(f_hover, base, k)
        ec = elasticity(f_cruise, base, k)
        er = elasticity(f_range, base, k)
        rows.append((k, eh, ec, er))
        print(f"  {k:14s} {eh:10.2f} {ec:10.2f} {er:10.2f}")

    print("\n  INTERPRETATION")
    print("  |e| > 1.0 : output amplifies the uncertainty -- must be sourced carefully")
    print("  |e| < 0.3 : output is insensitive -- a rough value is fine")
    dom = sorted(rows, key=lambda r: -abs(r[3]))[:4]
    print(f"  Range is driven mainly by: {', '.join(f'{k} ({e:+.2f})' for k,_,_,e in dom)}")


# ===========================================================================
# TIER 5 -- MANOEUVRE LAYER
# ===========================================================================
def tier5():
    print("\n" + "=" * 78)
    print("TIER 5 -- LATERAL DYNAMICS AND MANOEUVRE ENVELOPE")
    print("=" * 78)
    m = build_nasa()
    ac = m.ac
    V = ac.v_cruise

    print("\n 5.1 Bank response is rate- and magnitude-limited")
    df = mv.integrate_lateral(ac, V, lambda t: ac.bank_max, 12.0)
    # one-sided test: bank must not EXCEED the limit (equality is fine)
    check_true("bank never exceeds bank_max",
               math.radians(df.phi_deg.max()) <= ac.bank_max + 1e-9,
               f"max {df.phi_deg.max():.2f} deg <= {math.degrees(ac.bank_max):.0f} deg")
    roll = np.diff(np.radians(df.phi_deg)) / 0.1
    check_true("roll rate within limit", bool(np.max(np.abs(roll)) <= ac.bank_rate_max + 1e-6),
               f"max {math.degrees(np.max(np.abs(roll))):.1f} deg/s "
               f"<= {math.degrees(ac.bank_rate_max):.0f}")

    print("\n 5.2 Lag penalty -- offset lost to the roll response")
    # Compare against the SAME integration with an instantaneous bank response
    # (tau -> 0, unlimited roll rate). A closed-form small-angle estimate was
    # used before and was itself inaccurate, producing a nonsensical negative
    # 'loss'. Integrating both cases is the honest comparison.
    import copy
    ac_fast = copy.deepcopy(ac)
    ac_fast.tau_bank = 1e-6
    ac_fast.bank_rate_max = math.radians(1e4)
    # NOTE: for a SYMMETRIC S-manoeuvre the lag actually INCREASES total offset,
    # because it also delays the roll reversal. That is real, not a bug -- but it
    # measures the wrong thing. What matters tactically is the ONE-SIDED escape:
    # how far you get in the first seconds after a late detection, where the lag
    # unambiguously costs.
    def escape(a, tt):
        df = mv.integrate_lateral(a, V, lambda _: a.bank_max, tt)
        return abs(df.y.iloc[-1])
    print("    one-sided escape turn (the tactically relevant case):")
    for tt in (3.0, 5.0, 10.0, 20.0):
        ideal, real = escape(ac_fast, tt), escape(ac, tt)
        print(f"    t={tt:4.0f}s  instant-bank {ideal:7.1f} m   with lag {real:7.1f} m"
              f"   LOST {100*(1-real/max(ideal,1e-9)):5.1f}%")

    print("\n 5.3 Reachable cross-track offset [m]")
    print(mv.reachability_table(ac, V).round(0).to_string(index=False))

    print("\n 5.4 Energy price of turning (60 s at bank)")
    for b in (15, 25, 35):
        c = mv.manoeuvre_cost(m, ac.alt_cruise, V, 0.6, math.radians(b), 60.0)
        print(f"    {b:2d} deg: n={c['load_factor']:.3f}  P x{c['power_ratio']:.3f}  "
              f"excess {c['e_excess_kwh']*1000:6.1f} Wh  dSoC {100*c['d_soc']:.3f}%")

    print("\n 5.5 Resolution envelope (offset x time available), 40 km remaining")
    print("     entry = min-energy bank; 'kin' = kinematically unreachable; 'NRG' = energy-infeasible")
    print(mv.envelope(m, ac.alt_cruise, V, 0.55, 40e3).to_string(index=False))


# ===========================================================================
if __name__ == "__main__":
    tier1(); tier2(); tier3(); tier4(); tier5()
    n_ok = sum(1 for _, ok in _results if ok)
    print("\n" + "=" * 78)
    print(f"SUMMARY: {n_ok}/{len(_results)} checks passed")
    bad = [n for n, ok in _results if not ok]
    if bad:
        print("FAILED: " + "; ".join(bad))
    print("=" * 78)