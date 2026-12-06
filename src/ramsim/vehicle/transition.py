"""
The conversion corridor: at which airspeeds each nacelle tilt can be held in
steady level flight, and what it costs.

    from ramsim.vehicle.assemble import assemble
    from ramsim.vehicle.transition import corridor
    grid = corridor(assemble())

A tiltrotor does not choose its tilt freely. At low speed the wing cannot
lift the aircraft, so the rotors must point up; at high speed thrust pointed
up is wasted and the drag cannot be overcome, so they must point forward. In
between there is a band -- the corridor -- bounded on the slow side by the
wing (stall, or rotor thrust and power running out as the wing stops
helping) and on the fast side by the rotors (forward force, attitude). The
transition schedule the guidance layer flies must stay inside it.

Each point is a full 6DoF trim (rotors resolved, wing at any angle,
slipstream on wing and tail), pitch trimmed by fore/aft differential
collective with the ruddervator at zero, so the same effector works from
hover to cruise. A point is FEASIBLE when the trim converges and
    wing below stall            (stall fraction < 0.5)
    |pitch attitude| <= 15 deg  (passengers, and the table's range)
    0 <= every rotor's thrust <= 7 kN, power <= 236 kW (build_joby limits)
    |fore/aft differential collective| <= 5 deg
Neighbouring solutions seed each trim (continuation), which is what gets
Newton through the low-speed points where a cold start stalls.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["corridor", "LIMITS"]

KT = 0.514444
LIMITS = {"thrust_max_n": 7000.0, "power_max_w": 236e3, "theta_max_deg": 15.0,
          "fa_max_deg": 5.0, "stall_max": 0.5}


def _check(m, tr):
    r = tr.rotor
    s = float(m.aero.stall_fraction(np.array(tr.state.alpha))) \
        if hasattr(m.aero, "stall_fraction") else 0.0
    why = []
    if not tr.converged:
        why.append("no trim")
    if s > LIMITS["stall_max"]:
        why.append("wing stalled")
    if abs(math.degrees(tr.state.theta)) > LIMITS["theta_max_deg"]:
        why.append("attitude")
    if max(r["thrust_n"]) > LIMITS["thrust_max_n"] or min(r["thrust_n"]) < 0:
        why.append("rotor thrust")
    if max(r["power_w"]) > LIMITS["power_max_w"]:
        why.append("rotor power")
    if r["pitch_mode"] == "rotors" and abs(r["fa_collective_deg"]) > LIMITS["fa_max_deg"]:
        why.append("pitch control")
    return why, s


def _pm_omega(V):
    """The point-mass model's airspeed schedule (rad/s), independent of any
    installed 6DoF schedule."""
    from ramsim.vehicle import build_joby
    from ramsim.vehicle.dynamics import regime_weights
    ac = build_joby("current").ac
    _, wv, wt, wc = regime_weights(ac, float(V))
    return (wv * ac.rpm_hover + wt * ac.rpm_transition + wc * ac.rpm_cruise) * 2 * math.pi / 60


def corridor(m, speeds_kt=None, tilts_deg=None, alt_m=0.0, rpm_levels=(0.0, 1 / 3, 2 / 3, 1.0)):
    """Trim on a speed x tilt grid. At each point the rotor speed is chosen
    from `rpm_levels` -- fractions of the way from the point-mass model's
    airspeed schedule up to hover rpm -- for least power among the feasible
    trims: rotor speed is an operating choice, and an operator runs the
    slowest rotors that can still make the thrust."""
    speeds_kt = speeds_kt if speeds_kt is not None else list(range(0, 130, 10))
    tilts_deg = tilts_deg if tilts_deg is not None else list(range(0, 100, 10))
    rows = []
    W = m.m * 9.80665
    for td in tilts_deg:
        tilt = math.radians(td)
        x_prev = None
        # sweep from the end where this tilt is most natural: high tilt from
        # hover upward, low tilt from cruise downward
        order = speeds_kt if td >= 45 else list(reversed(speeds_kt))
        for kt in order:
            V = kt * KT
            om_lo, om_hi = _pm_omega(V), _pm_omega(0.0)
            cands = []
            for fr in rpm_levels:
                om = om_lo + fr * (om_hi - om_lo)
                best = None
                for x0 in ([x_prev] if x_prev else []) + [None, [math.radians(-3), None, 0.0],
                                                          [math.radians(6), None, 0.0]]:
                    try:
                        if x0 is not None and x0[1] is None:
                            tr0 = m.trim(V, alt_m, tilt=tilt, pitch="rotors", max_iter=1, omega=om)
                            x0 = [x0[0], tr0.rotor["x"][1], 0.0]
                        tr = m.trim(V, alt_m, tilt=tilt, pitch="rotors", x0=x0, max_iter=80,
                                    omega=om)
                    except Exception:                            # noqa: BLE001
                        continue
                    if best is None or tr.residual < best.residual:
                        best = tr
                    if tr.converged:
                        break
                if best is not None:
                    w_, s_ = _check(m, best)
                    cands.append((len(w_) > 0, best.rotor["power_total_w"], best, om, w_, s_))
            if not cands:
                rows.append({"kt": kt, "tilt_deg": td, "feasible": False, "why": ["no trim"]})
                continue
            cands.sort(key=lambda c: (c[0], c[1]))
            _, _, tr, om_used, why, s = cands[0]
            mode = "rotors"
            # at speed the aircraft trims pitch with the ruddervator; fore/aft
            # collective alone can drive the tail rotors to negative thrust
            if why and set(why) <= {"rotor thrust", "pitch control", "no trim"} and kt >= 40:
                try:
                    tr2 = m.trim(V, alt_m, tilt=tilt, pitch="surface", max_iter=80, omega=om_used)
                    w2, s2 = _check(m, tr2)
                    de = abs(math.degrees(list(tr2.controls.deltas.values())[0]))
                    if de > 20.0:
                        w2 = w2 + ["surface travel"]
                    if len(w2) < len(why) or (tr2.converged and not w2):
                        tr, why, s, mode = tr2, w2, s2, "surface"
                except Exception:                                # noqa: BLE001
                    pass
            r = tr.rotor
            if tr.converged:
                x_prev = r["x"]
            lift_wing = -(r["slip_F"][2]) if r.get("slip_F") else 0.0
            T = np.array(r["thrust_n"])
            rows.append({
                "kt": kt, "tilt_deg": td, "feasible": not why, "why": why, "pitch_mode": mode,
                "omega": float(om_used), "rpm": float(om_used * 60 / (2 * math.pi)),
                "delta_deg": math.degrees(list(tr.controls.deltas.values())[0]),
                "converged": bool(tr.converged), "theta_deg": math.degrees(tr.state.theta),
                "collective_deg": r["collective_deg"], "fa_deg": r["fa_collective_deg"],
                "thrust_max_n": float(T.max()), "thrust_min_n": float(T.min()),
                "thrust_total_n": float(T.sum()), "power_kw": r["power_total_w"] / 1e3,
                "power_max_rotor_kw": max(r["power_w"]) / 1e3,
                "rotor_lift_share": float(T.sum() * math.sin(tilt + tr.state.theta)) / W,
                "slip_lift_n": float(lift_wing), "stall": float(s)})
    # the least-power feasible tilt at each speed: a candidate schedule
    sched = []
    for kt in speeds_kt:
        ok = [r for r in rows if r["kt"] == kt and r["feasible"]]
        if ok:
            b = min(ok, key=lambda r: r["power_kw"])
            sched.append({"kt": kt, "tilt_deg": b["tilt_deg"], "power_kw": b["power_kw"],
                          "theta_deg": b["theta_deg"], "omega": b["omega"], "rpm": b["rpm"]})
    return {"rows": rows, "speeds_kt": speeds_kt, "tilts_deg": tilts_deg,
            "limits": LIMITS, "mass_kg": m.m, "min_power_schedule": sched,
            "note": "'no trim' means Newton did not converge from the seeds tried: "
                    "not a proof that no trim exists."}
