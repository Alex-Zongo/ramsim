"""
ramsim.vehicle.maneuver
=======================
Lateral/directional dynamics and the tactical manoeuvre envelope.

This is the QUERY INTERFACE the multi-agent deconfliction layer will call.
For any aircraft state it answers three questions:

    1. What lateral offsets are KINEMATICALLY reachable in time t?
       -> reachable_offset()          (bank limit, roll rate, command lag)
    2. What does a given resolution COST in energy?
       -> manoeuvre_cost()            (load factor -> induced drag -> power)
    3. Is that resolution ADMISSIBLE given remaining SoC and thrust margin?
       -> resolution_feasible()       (energy + thrust + power, jointly)

DESIGN SCOPE
------------
3-DOF point mass with coordinated-turn kinematics. NOT 6-DOF. Attitude dynamics
belong to the inner loop; a trajectory-level deconfliction planner cannot
observe them. What it CAN observe, and what is modelled here:

    psi_dot = g*tan(phi)/V              coordinated turn rate
    n       = 1/cos(phi)                load factor
    phi_dot = (phi_cmd - phi)/tau_phi   first-order roll response, rate-limited

The load factor feeds trim_solve() [C25], so induced drag scales as n^2 and the
energy cost of turning is priced in the same currency as the holding budget.

WHY THE LAG MATTERS
-------------------
At 66 m/s a 1.5 s bank lag means ~100 m of along-track travel before the turn
develops. Against typical separation minima that is not negligible, and it is
what makes tactical resolution LATE rather than instantaneous.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

import ramsim.vehicle.dynamics as v2

G0 = 9.80665


# ============================================================================
# Lateral state and dynamics
# ============================================================================
@dataclass
class LateralState:
    psi: float = 0.0      # heading [rad]
    phi: float = 0.0      # bank [rad]
    y: float = 0.0        # cross-track offset from the original track [m]
    x: float = 0.0        # along-track distance [m]


def bank_step(ac: v2.Aircraft, phi: float, phi_cmd: float, dt: float) -> float:
    """First-order bank response with roll-rate and bank-angle limits."""
    phi_cmd = max(-ac.bank_max, min(ac.bank_max, phi_cmd))
    response = 1.0 - math.exp(-dt / max(ac.tau_bank, 1e-9))  # [LAT-DYN] Reason: Euler overshot when dt > tau; effect: stable exact first-order lag.
    dphi = (phi_cmd - phi) * response  # [LAT-DYN] Move monotonically toward the command before applying the roll-rate limit.
    dphi = max(-ac.bank_rate_max * dt, min(ac.bank_rate_max * dt, dphi))
    return max(-ac.bank_max, min(ac.bank_max, phi + dphi))


def turn_rate(v: float, phi: float) -> float:
    """Coordinated-turn rate [rad/s]."""
    return G0 * math.tan(phi) / max(v, 1e-3)


def load_factor(phi: float) -> float:
    return 1.0 / max(math.cos(phi), 1e-3)


def turn_radius(v: float, phi: float) -> float:
    t = math.tan(phi)
    return v ** 2 / (G0 * t) if abs(t) > 1e-9 else float("inf")


def integrate_lateral(ac: v2.Aircraft, v: float, phi_cmd_fn, t_end: float,
                      dt: float = 0.1, st: Optional[LateralState] = None) -> pd.DataFrame:
    """Integrate coordinated-turn kinematics under a bank-command schedule.

    phi_cmd_fn : callable t -> commanded bank [rad]
    """
    st = st or LateralState()
    rec = []
    t = 0.0
    while t < t_end - 1e-9:
        phi_cmd = phi_cmd_fn(t)
        st.phi = bank_step(ac, st.phi, phi_cmd, dt)
        r = turn_rate(v, st.phi)
        st.psi += r * dt
        st.x += v * math.cos(st.psi) * dt
        st.y += v * math.sin(st.psi) * dt
        t += dt
        rec.append(dict(t=t, phi_deg=math.degrees(st.phi), psi_deg=math.degrees(st.psi),
                        x=st.x, y=st.y, n=load_factor(st.phi),
                        turn_rate_deg=math.degrees(r)))
    return pd.DataFrame(rec)


# ============================================================================
# 1. Kinematic reachability
# ============================================================================
def reachable_offset(ac: v2.Aircraft, v: float, t: float,
                     phi_cmd: Optional[float] = None, dt: float = 0.1) -> float:
    """Max cross-track offset achievable in time `t` via a turn-out/turn-back.

    Uses the true rate-limited, lagged bank response, so short-horizon results
    correctly reflect that the aircraft cannot bank instantaneously.
    """
    phi_cmd = ac.bank_max if phi_cmd is None else phi_cmd
    half = t / 2.0
    df = integrate_lateral(ac, v, lambda tt: phi_cmd if tt < half else -phi_cmd,
                           t, dt)
    return abs(df.y.iloc[-1]) if len(df) else 0.0


def reachability_table(ac: v2.Aircraft, v: float,
                       times=(5, 10, 15, 20, 30, 45, 60),
                       banks_deg=(15, 25, 35)) -> pd.DataFrame:
    rows = []
    for t in times:
        r = dict(t_s=t)
        for b in banks_deg:
            r[f"phi{b}_m"] = reachable_offset(ac, v, t, math.radians(b))
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================
# 2. Energy cost of a resolution
# ============================================================================
def manoeuvre_cost(model: v2.EVTOLModel, alt: float, v: float, soc: float,
                   phi: float, duration: float) -> dict:
    """Energy cost of holding bank `phi` for `duration`, vs straight flight."""
    ev_turn = model.evaluate(alt, v, 0.0, 0.0, 0.0, soc, bank=phi)
    ev_str = model.evaluate(alt, v, 0.0, 0.0, 0.0, soc, bank=0.0)
    e_turn = ev_turn["p_drawn"] * duration
    e_str = ev_str["p_drawn"] * duration
    return dict(
        e_turn_j=e_turn, e_straight_j=e_str, e_excess_j=e_turn - e_str,
        e_excess_kwh=(e_turn - e_str) / 3.6e6,
        d_soc=(e_turn - e_str) / model.bat.usable_j,
        power_ratio=ev_turn["p_drawn"] / max(ev_str["p_drawn"], 1.0),
        load_factor=ev_turn["load_factor"],
        thrust_margin=ev_turn["thrust_margin"],
        saturated=bool(ev_turn["thrust_saturated"] or ev_turn["power_saturated"]),
    )


def _min_time_for_offset(ac: v2.Aircraft, v: float, phi: float, offset: float,
                         t_max: float, dt: float = 0.2) -> Optional[float]:
    """Smallest S-manoeuvre duration at bank `phi` that achieves `offset`.

    FIX: an earlier version computed the reach over the FULL time available and
    then charged energy for a scaled-down duration. Kinematics and energetics
    then described different manoeuvres, which made the resolution envelope
    non-monotonic in time (feasible at 30 s, infeasible at 45 s, feasible again
    at 60 s). Here the SAME manoeuvre is used for both.
    """
    lo, hi = dt, t_max
    if reachable_offset(ac, v, hi, phi, dt) < offset:
        return None
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if reachable_offset(ac, v, mid, phi, dt) >= offset:
            hi = mid
        else:
            lo = mid
    return hi


def offset_cost(model: v2.EVTOLModel, alt: float, v: float, soc: float,
                offset: float, t_avail: float, dt: float = 0.2) -> dict:
    """Minimum-energy S-manoeuvre achieving `offset` within `t_avail`.

    For each candidate bank, finds the MINIMUM duration that achieves the
    offset, then charges energy for exactly that duration. Minimises over bank.
    Energy cost is therefore monotone non-increasing in time available.
    """
    ac = model.ac
    best = None
    for phi_d in np.arange(3.0, math.degrees(ac.bank_max) + 0.01, 1.0):
        phi = math.radians(phi_d)
        t_need = _min_time_for_offset(ac, v, phi, offset, t_avail, dt)
        if t_need is None:
            continue
        c = manoeuvre_cost(model, alt, v, soc, phi, t_need)
        if c["saturated"]:
            continue
        if best is None or c["e_excess_j"] < best["e_excess_j"]:
            best = dict(**c, bank_deg=phi_d, t_active=t_need,
                        reach_m=reachable_offset(ac, v, t_need, phi, dt))
    if best is None:
        return dict(feasible=False, reason="kinematically unreachable or saturated",
                    max_reach_m=reachable_offset(ac, v, t_avail, ac.bank_max, dt))
    return dict(feasible=True, **best)


# ============================================================================
# 3. Joint admissibility
# ============================================================================
def resolution_feasible(model: v2.EVTOLModel, alt: float, v: float, soc: float,
                        offset: float, t_avail: float,
                        dist_remaining_m: float) -> dict:
    """Is a resolution admissible on ALL THREE counts?

        kinematic : offset reachable within t_avail under bank/rate/lag limits
        thrust    : commanded thrust within T_max at this density and power
        energy    : SoC still above reserve after the manoeuvre AND after
                    completing the remaining leg

    This is the tactical analogue of the strategic holding budget: it prices a
    resolution in the same currency and applies the same reserve floor.
    """
    c = offset_cost(model, alt, v, soc, offset, t_avail)
    if not c.get("feasible"):
        return dict(admissible=False, stage="kinematic", **c)

    # energy to finish the leg after the manoeuvre
    ev = model.evaluate(alt, v, 0.0, 0.0, 0.0, soc)
    e_finish = ev["p_drawn"] * (dist_remaining_m / max(v, 1e-3))
    soc_after = soc - (c["e_turn_j"] + e_finish) / model.bat.usable_j
    res = model.reserve_soc()
    return dict(admissible=bool(soc_after >= res), stage="energy",
                soc_after=soc_after, reserve=res, margin=soc_after - res,
                **c)


def envelope(model: v2.EVTOLModel, alt: float, v: float, soc: float,
             dist_remaining_m: float,
             offsets=(100, 250, 500, 1000, 1500),
             times=(10, 20, 30, 45, 60)) -> pd.DataFrame:
    """Admissibility grid over (required offset x time available)."""
    rows = []
    for off in offsets:
        r = dict(offset_m=off)
        for t in times:
            f = resolution_feasible(model, alt, v, soc, off, t, dist_remaining_m)
            if not f.get("feasible", True) and f.get("stage") == "kinematic":
                r[f"t{t}"] = "kin"
            elif f["admissible"]:
                r[f"t{t}"] = f"{f['bank_deg']:.0f}d"
            else:
                r[f"t{t}"] = "NRG"
        rows.append(r)
    return pd.DataFrame(rows)
