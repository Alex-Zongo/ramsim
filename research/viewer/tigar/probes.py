"""
probes.py -- model interrogation, independent of any running simulation.

The viewer needs to show what the vehicle, battery and power models DO, not
just what one scenario produced. These functions take parameters and return
curves, so the browser can plot a power envelope or a discharge profile without
a simulation being underway.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.build_models import build_joby, best_range_speed              # noqa: E402
from ramsim.vertiport import OpsParams, charge_time_s                     # noqa: E402

KT = 0.514444


def _model(battery_kwh=198.0, cd_scale=None, cruise_kt=112.0, reserve_min=20.0):
    m = build_joby(battery_kwh=battery_kwh, reserve_min_cruise=reserve_min)
    if cd_scale is not None:
        m.cal.cd_scale = float(cd_scale)
    m.ac.v_cruise = cruise_kt * KT
    return m


def power_curve(alt_m=450.0, **kw) -> Dict[str, Any]:
    """Shaft and drawn power against airspeed, with the two speeds marked."""
    m = _model(**kw)
    vs = [v for v in range(10, 101, 2)]
    shaft, drawn, ld = [], [], []
    for v in vs:
        ev = m.evaluate(alt_m, float(v), 0.0, 0.0, 0.0, 0.6)
        shaft.append(round(ev["p_shaft"] / 1e3, 1))
        drawn.append(round(ev["p_drawn"] / 1e3, 1))
        ld.append(round(m.ac.mass * 9.80665 / max(ev["drag"], 1e-6), 2))
    vbr = best_range_speed(m)
    return dict(v=vs, shaft=shaft, drawn=drawn, ld=ld,
                v_cruise=round(m.ac.v_cruise / KT, 1),
                v_best=round(vbr / KT, 1), alt=alt_m)


def altitude_curve(v_kt=112.0, **kw) -> Dict[str, Any]:
    m = _model(cruise_kt=v_kt, **{k: v for k, v in kw.items() if k != "cruise_kt"})
    alts = list(range(0, 2601, 100))
    p = [round(m.evaluate(float(a), v_kt * KT, 0, 0, 0, 0.6)["p_shaft"] / 1e3, 1) for a in alts]
    return dict(alt=alts, shaft=p, v_kt=v_kt)


def battery_curve(network: str = "tn_vhatt", **kw) -> Dict[str, Any]:
    """Charge time from a given arrival state of charge, and the implied
    turnaround and vertiport ceilings -- read from the NETWORK's own vertiport
    configuration, not from library defaults."""
    try:
        from ramsim.networks import load_network
        _n = load_network(network)
        o = _n.ops_for(sorted(_n.codes)[0])
    except Exception:
        o = OpsParams()
    cap = float(kw.get("battery_kwh", 198.0))
    # usable_frac lives on the Battery, not on OpsParams
    usable = cap * _model(battery_kwh=cap).bat.usable_frac
    kwr = float(kw.get("charger_kw", o.charger_power_kw))
    socs = [s / 100.0 for s in range(20, 86, 5)]
    tmin, gate_h = [], []
    for s in socs:
        t = charge_time_s(s, o.charge_target_soc, usable, kwr, o.charge_taper_soc)
        tmin.append(round(t / 60.0, 2))
        gt = 2 * o.taxi_s + o.deboard_s_per_pax * o.n_seats + max(o.board_s_per_pax * o.n_seats, t)
        gate_h.append(round(3600.0 * o.n_gates / gt, 1))
    fato_h = 3600.0 * o.n_fato / o.fato_slot_s / 2.0
    return dict(soc=[round(100 * s) for s in socs], charge_min=tmin, gate_per_h=gate_h,
                fato_per_h=round(fato_h, 1), usable_kwh=round(usable, 1),
                charger_kw=kwr, c_rate=round(kwr / cap, 2))


def range_curve(**kw) -> Dict[str, Any]:
    m = _model(**kw)
    socs = [s / 100.0 for s in range(40, 101, 5)]
    km = []
    for s in socs:
        try:
            km.append(round(m.max_range_km(soc0=s), 1))
        except Exception:
            km.append(None)
    return dict(soc=[round(100 * s) for s in socs], km=km,
                reserve_pct=round(100 * m.reserve_soc(), 1))


def mission(dist_km=120.0, hold_s=0.0, **kw) -> Dict[str, Any]:
    """One flight flown end to end: the power trace, the altitude profile, the
    phase bands behind them, and the summary the mission model reports."""
    m = _model(**kw)
    r = m.fly(float(dist_km) * 1000.0, hold_s=float(hold_s))
    d = r.telemetry
    # telemetry reports power already in kW and altitude in m
    pcol, dcol, acol = "p_shaft_kw", "p_drawn_kw", "alt_m"
    step = max(1, len(d) // 700)
    q = d.iloc[::step]
    # phase bands: compress consecutive identical phases into (t0, t1, name)
    bands, cur, t0 = [], None, 0.0
    for t, ph in zip(d["t"], d["phase"]):
        ph = str(ph)
        if ph != cur:
            if cur is not None:
                bands.append([round(t0, 1), round(float(t), 1), cur])
            cur, t0 = ph, float(t)
    if cur is not None:
        bands.append([round(t0, 1), round(float(d["t"].iloc[-1]), 1), cur])
    su = {k: (round(float(v), 3) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
          for k, v in r.summary.items()}
    ph = [dict(phase=str(row["phase"]), dur_s=round(float(row["duration_s"]), 1),
               dist_km=round(float(row["dist_km"]), 2),
               energy_pct=round(float(row["energy_pct"]), 1))
          for _, row in r.phase_summary.iterrows()]
    return dict(t=[round(float(x), 1) for x in q["t"]],
                shaft=[round(float(x), 1) for x in q[pcol]],
                drawn=[round(float(x), 1) for x in q[dcol]],
                alt=[round(float(x), 1) for x in q[acol]],
                bands=bands, summary=su, phases=ph, dist_km=float(dist_km))


def tilt_curve(alt_m=450.0, **kw) -> Dict[str, Any]:
    """Nacelle tilt against airspeed, from the TRIM SOLUTION.

    Not a prescribed schedule. ramsim.vehicle.dynamics makes tilt an OUTPUT
    of the force balance -- tilt = atan2(T_vert, T_horiz) -- so the angle
    here is whatever the vehicle has to do to hold the aircraft up at that
    speed, with the drag buildup and rotor model in the loop. Inventing a
    second schedule for the viewer would mean two tilt models that could
    disagree, and the picture is the one people would believe.

    `lift_share` is the fraction of weight carried by the wing, which is the
    other half of the same story: the rotors unload as the wing loads up.
    """
    m = _model(**kw)
    v_kt, tilt, share, regime = [], [], [], []
    for kt in range(0, 141, 2):
        ev = m.evaluate(alt_m, kt * KT, 0.0, 0.0, 0.0, 0.6)
        v_kt.append(kt)
        tilt.append(round(math.degrees(ev["tilt"]), 2))
        share.append(round(ev["lift_share"], 4))
        regime.append([round(ev["w_vtol"], 3), round(ev["w_trans"], 3),
                       round(ev["w_cruise"], 3)])
    return {"v_kt": v_kt, "tilt_deg": tilt, "lift_share": share,
            "regime_weights": regime,
            "regime_order": ["vtol", "transition", "cruise"],
            "source": "ramsim.vehicle.dynamics trim solution",
            "manufacturer_transition_kt": [45, 90],
            "note": "Joby states a 45-90 kt transition band and propeller "
                    "positions of 0 deg (cruise) and 90 deg (vertical). This "
                    "curve is our calibrated model's answer, not Joby's: it "
                    "holds 90 deg further and completes the tilt nearer "
                    "100 kt. The disagreement is real and worth keeping "
                    "visible."}


PROBES = dict(tilt=tilt_curve, power=power_curve, altitude=altitude_curve, battery=battery_curve,
              range=range_curve, mission=mission)
