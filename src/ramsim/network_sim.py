"""
network_sim.py
==============
Multi-agent Tennessee RAM network simulation with strategic and tactical
deconfliction, energy-coupled throughout.

WHAT THIS TIES TOGETHER
-----------------------
    evtol_dynamics_v2  ->  energy and power for every flight second
    evtol_maneuver     ->  what avoidance manoeuvres are reachable and affordable
    vertiport          ->  pad / gate / charger resources at each node
    evtol_config       ->  referenced vehicle and network parameters

THE CENTRAL PREMISE BEING TESTED
--------------------------------
Conflict resolution is normally posed in (x, y, z, t). Here state of charge is
carried as a fourth coordinate, so a resolution must be admissible in
(x, y, z, t, e). Three consequences fall out that an airspace-only model cannot
produce:

  1. A geometrically valid resolution can be ENERGY-infeasible.
  2. Ground congestion at the destination propagates backwards into airborne
     holding, consumes reserve, and converts into diversions.
  3. The cheapest resolution is not the shortest one -- turning costs n^2 in
     induced drag, so the planner trades geometry against energy.

ARCHITECTURE
------------
Fixed-timestep simulation (conflict detection needs regular sampling).

    t -> t+dt:
      1. release scheduled departures  (vertiport resource + strategic check)
      2. propagate airborne flights    (kinematics + energy from lookup)
      3. detect conflicts              (vectorised closest-point-of-approach)
      4. resolve tactically            (manoeuvre envelope, energy-aware)
      5. process arrivals              (TMA hold -> pad -> gate)
      6. run vertiport ground clocks

DECONFLICTION LAYERS
--------------------
STRATEGIC (pre-departure): corridor + flight-level assignment by heading
    (hemispheric rule), then a 4D sweep of the planned trajectory against all
    active and planned trajectories. Conflicts are absorbed by ground delay,
    which is free -- the aircraft is still plugged in.

TACTICAL (in flight): predicted losses of separation inside the tactical
    horizon are resolved by lateral offset, chosen as the minimum-ENERGY
    admissible manoeuvre. If none is admissible the event is logged as an
    unresolved loss of separation.

SEPARATION MINIMA -- NOTE
-------------------------
There is no established UAM separation standard. Defaults here (600 m lateral,
45 m vertical) follow the values used in the UAM scheduling literature, where
600 m is taken as a minimum lateral separation. They are PARAMETERS, not
standards, and results should be reported with them stated.

Units: SI. Local ENU frame in metres, origin at the network centroid.
"""

from __future__ import annotations

import heapq
import json
import os
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import ramsim.evtol_dynamics_v2 as v2
import ramsim.evtol_maneuver as mv
from ramsim.build_models import build_nasa, build_joby, vehicle_ops_params, min_power_speed
from ramsim.vertiport import OpsParams, charge_time_s
from ramsim.wind import ground_speed as wind_ground_speed
from ramsim.wind import airspeed_for_ground_speed as wind_airspeed_for_gs
from ramsim.deconfliction import (StrategicDeconfliction, TacticalResolver,
                           CorridorStrategic, VertiportCapacityAwareStrategic,
                           RationBySchedule, NullStrategic, MVPResolver,
                           BlueSkyMVP, RightOfWayMVP, NullTactical,
                           ArrivalFlowControl)
from ramsim.fleet import FleetDispatcher, StaticDispatcher, AnticipatoryDispatcher

G0 = 9.80665
# Course change beyond which a fix is flown OVER rather than flown BY. Fly-by
# anticipation diverges as the turn approaches a reversal; published procedures
# stop using it at roughly this angle for the same reason.
FLY_BY_MAX_TURN = math.radians(120.0)
# Bank actually flown through a published RF arc. Below the 25 degree operating
# limit so the turn has margin for wind and for a tactical correction without
# exceeding what passengers should feel.
RF_DESIGN_BANK = math.radians(20.0)
KT = 0.514444
FT = 0.3048


# ============================================================================
# Route-aware energy: SoC a leg needs, and which pairs are directly feasible
# ============================================================================
def leg_soc_needed(dist_m: float, powers: Tuple[float, float, float], ac,
                   usable_j: float, reserve: float,
                   cruise_alt_m: float = 450.0, margin: float = 0.05) -> float:
    """State of charge required to fly a direct leg of `dist_m` and still land
    with the reserve intact -- climb to cruise, cruise the remaining distance,
    descend, plus a small margin. `powers` = (p_climb, p_descent, p_cruise) [W],
    supplied once by the caller so this stays pure arithmetic (no trim solves in
    the loop). This is what "charge enough for the next route" means: charge to
    THIS, not a flat 90%."""
    p_cl, p_de, p_cr = powers
    t_cl = cruise_alt_m / max(ac.roc_wing, 1e-3)
    t_de = cruise_alt_m / max(ac.rod_wing, 1e-3)
    d_cr = max(dist_m - ac.v_climb * t_cl - ac.v_descent * t_de, 0.0)
    e = p_cl * t_cl + p_de * t_de + p_cr * d_cr / max(ac.v_cruise, 1e-3)
    return min(1.0, reserve + e / max(usable_j, 1.0) + margin)


def _leg_powers(m) -> Tuple[float, float, float]:
    """(p_climb, p_descent, p_cruise) [W] for the leg-energy estimate, evaluated
    once from the vehicle model."""
    ac = m.ac
    p_cl = m.evaluate(ac.alt_cruise * 0.5, ac.v_climb,
                      math.asin(min(ac.roc_wing / ac.v_climb, 0.5)),
                      0, ac.roc_wing, PowerTable.SOC_REF)["p_drawn"]
    p_de = m.evaluate(ac.alt_cruise * 0.5, ac.v_descent,
                      -math.asin(min(ac.rod_wing / ac.v_descent, 0.5)),
                      0, -ac.rod_wing, PowerTable.SOC_REF)["p_drawn"]
    p_cr = m.evaluate(ac.alt_cruise, ac.v_cruise, 0.0, 0, 0.0,
                      PowerTable.SOC_REF)["p_drawn"]     # battery power, like the others
    return p_cl, p_de, p_cr


# The vertical-segment geometry belongs to the AIRCRAFT; SimParams mirrors it so
# that plotting code which never builds a simulation still reads one value.
ALT_TRANSITION_M = v2.Aircraft().alt_transition

# ---- operating altitude ----------------------------------------------------
# Tennessee vertiport field elevations run ~165 m (Smyrna) to ~486 m (Elizabethton)
# MSL; 250 m is a representative middle. The vehicle *builds* at the NASA 6000 ft
# sizing altitude for validation, so the network retunes it to real TN terrain.
TN_FIELD_ELEV_M = 250.0
# Representative operational cruise altitude AGL: ~600 m (~2000 ft AGL) sits in the
# AAM corridor band and mid the 450-825 m flight-level range.
#
# ONE ALTITUDE FOR EVERY FLIGHT, and why. Cruise power falls monotonically with
# altitude (~0.8%/100 m for this airframe), but only 1.3% separates the lowest and
# highest flight level we use (450 -> 724 m), which is inside model fidelity. So the
# power model is evaluated here rather than per assigned level. NOTE this means the
# energy model's altitude and the SEPARATION geometry's altitudes are decoupled: a
# flight cruising at FL2 (724 m) is still costed at 600 m.
#
# SHOULD IT VARY BY LEG DISTANCE? Measured on this model, optimising cruise altitude
# per leg (climb + cruise + descent, energy evaluated at the chosen altitude) buys:
#     15 km -> best 450 m, -1.5%      80 km -> best 1200 m, -0.5%
#     50 km -> best  600 m,  0.0%    180 km -> best 3000 m, -3.6%
#                                    250 km -> best 3000 m, -5.2%
# So it is worth nothing on NYC (13-91 km legs; 600 m is already near-optimal) and up
# to ~5% on TN's longest legs -- which matters there, because TN is range-limited and
# 5% energy is ~5% range. But the optima for those legs sit at 2000-3000 m AGL, well
# above the UAM corridor band this concept operates in, so that saving is not
# available without leaving the corridor structure. Hence: single altitude.
TN_CRUISE_ALT_AGL_M = 600.0


def set_operational_altitude(model, field_elev_m: float = TN_FIELD_ELEV_M,
                             cruise_alt_agl_m: float = TN_CRUISE_ALT_AGL_M):
    """Retune a validation-configured vehicle to its NETWORK operating altitude:
    real terrain field elevation + the operational cruise level, so the power
    model is evaluated where the aircraft actually flies. Mutates and returns the
    model; idempotent for a fixed (field_elev, cruise_alt)."""
    model.env.field_elev = field_elev_m
    model.ac.alt_cruise = cruise_alt_agl_m
    return model


def efficient_single_level(net, model, sp=None, lo_m: float = 150.0,
                           hi_m: float = 1200.0, n: int = 36) -> tuple:
    """The best SINGLE cruise altitude for a whole network and vehicle.

    A multi-level structure exists to separate traffic, not to save energy: the
    measured spread across levels is under 1% (see assign_fl). On a network whose
    legs are short, the levels can therefore cost more than they return -- a short
    hop climbs to a level it barely uses. This finds the one altitude that
    minimises TOTAL energy over every O-D pair the network actually flies, so a
    single-level configuration can be tested against a layered one on its merits.

    Returns (altitude_m, total_energy_J_at_that_altitude). Use it as:

        alt, _ = efficient_single_level(net, model)
        sp = SimParams(n_fl=1, fl_base_m=alt)

    Note n_fl=1 removes the hemispheric rule's vertical separation entirely, so
    opposing traffic shares one level and the lateral corridor offset becomes the
    only structural separation. That is the thing to measure, not to assume.
    """
    from ramsim.vertiport import OpsParams
    sp = sp or SimParams()
    ac = model.ac
    pt = PowerTable(model, alt_max_m=max(hi_m * 1.2, 900.0))
    M = od_matrix_km(net)
    pairs = [M.loc[i, j] * 1000.0 for i in M.index for j in M.columns if i != j]
    best = (float("inf"), lo_m)
    for h in np.linspace(lo_m, hi_m, n):
        h = float(h)
        t_cl = max(h - sp.alt_transition_m, 0.0) / max(ac.roc_wing, 1e-3)
        t_de = max(h - ac.alt_decel, 0.0) / max(ac.rod_wing, 1e-3)
        d_cl, d_de = ac.v_climb * t_cl, ac.v_descent * t_de
        e_fixed = (pt.climb(0.5 * (h + sp.alt_transition_m)) * t_cl
                   + pt.descent(0.5 * (h + ac.alt_decel)) * t_de)
        p_cr = pt.cruise(ac.v_cruise, 0.0, h)
        tot = 0.0
        for d in pairs:
            d_cr = max(d - d_cl - d_de, 0.0)
            tot += e_fixed + p_cr * d_cr / max(ac.v_cruise, 1e-3)
        if tot < best[0]:
            best = (tot, h)
    return best[1], best[0]


def od_matrix_km(net=None, routed: bool = False):
    """Pair-distance matrix [km] for a `networks.Network`, or the built-in TN set.

    Single point of truth for "which vertiports exist and how far apart are they",
    so a different region is one argument rather than an edit to this file.

    `routed=True` returns the distance FLOWN along the published route structure
    instead of the great circle.  That matters wherever this matrix feeds a range
    check: an operator dispatches against the filed route, not the direct line.
    On the Tennessee network the structure adds 19% on average and 76% at worst,
    so scheduling against great-circle distance filled the day with legs that
    then ran out of energy en route -- 37 of 66 flights diverted, against 6 on
    the same schedule flown direct.  Pairs the structure cannot route fall back
    to the great circle rather than vanishing from the matrix.
    """
    if net is None:
        return v2.od_matrix_km()
    ids = net.codes
    M = pd.DataFrame(0.0, index=ids, columns=ids)
    use_routes = routed and getattr(net, "routes", None)
    for i in ids:
        for j in ids:
            if i == j:
                continue
            d = net.distance_km(i, j)
            if use_routes:
                got = net.path_for(i, j)
                if got is not None:
                    d = net.route_length_km(got[0])
            M.loc[i, j] = d
    return M


def od_link_status(max_leg_km: float, net=None, routed: bool = False):
    """Split the vertiport pairs into directly-connectable and out-of-range under
    `max_leg_km` (the schedulable-leg range at the real departure SoC). Returns
    (feasible, infeasible), each a list of (i, j, dist_km) with i<j.

    `routed=True` measures along the published routes -- see `od_matrix_km`.

    When the network has a measured leg-energy table (load_leg_energy), a pair
    is feasible when BOTH directions fit reserve + leg energy in 90% SoC -- the
    same rule build_schedule applies -- and `max_leg_km` is not used."""
    M = od_matrix_km(net, routed=routed)
    ids = list(M.index)
    tab = load_leg_energy(net)
    feas, infeas = [], []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            d = float(M.loc[i, j])
            if tab is not None:
                r, e = tab["reserve_soc"], tab["soc"]
                ok = all(k in e and r + e[k] <= 0.90 for k in ((i, j), (j, i)))
            else:
                ok = d <= max_leg_km
            (feas if ok else infeas).append((i, j, d))
    return feas, infeas


# ============================================================================
# Geometry
# ============================================================================
def hold_stack_capacity(fl_base_m: float, hold_base_m: float,
                        sep_vertical_m: float,
                        clearance_m: Optional[float] = None) -> int:
    """How many holding levels fit BELOW the lowest cruise level.

    The stack must clear the cruise base by the vertical minimum, and its own
    levels must be at least that far apart:

        hold_base + (n-1)*sep + sep  <=  fl_base

    WHY THIS EXISTS. `derive_levels` fixed the CRUISE stack against the vertical
    minimum but nothing checked the HOLDING stack, which was left at a 90 m layer
    spacing under a 137 m minimum and a 300 m base that put its top (570 m) above
    the cruise base (450 m). Holders and transiting traffic were therefore assigned
    altitudes as little as 17 m apart -- the level structure generating the
    conflicts it exists to prevent, exactly as the cruise stack once did."""
    # The gap to the cruise base can be asked to exceed the bare minimum, but
    # never to fall below it: a clearance under the vertical separation minimum
    # is a separation violation by construction, whatever it is called.
    clear = (sep_vertical_m if clearance_m is None
             else max(clearance_m, sep_vertical_m))
    usable = fl_base_m - hold_base_m - clear
    return max(int(usable // max(sep_vertical_m, 1e-6)) + 1, 0)


def derive_levels(band_m: float, sep_vertical_m: float,
                  margin: float = 1.0) -> Tuple[int, float]:
    """(n_fl, fl_step_m) that FIT a usable vertical band at a given separation.

    Levels must be at least `sep_vertical_m` apart or aircraft on adjacent assigned
    levels are in permanent conflict. So the spacing is the separation minimum (times
    an optional buffer for altimetry / flight-technical error) and the number of
    levels is however many fit:

        step  = sep_vertical_m * margin
        n_fl  = floor(band / step) + 1          (always at least 1)

    WHY THIS MATTERS. Treating n_fl and sep_vertical_m as independent knobs lets a
    sweep ask for 8 levels at 137 m separation, which needs a 959 m band -- far more
    than the ~375 m our cruise structure actually has. Those points are unrealisable
    and should not be reported. Sweep the BAND, and let the levels follow."""
    step = max(float(sep_vertical_m) * float(margin), 1e-6)
    return max(int(band_m // step) + 1, 1), step


def to_enu(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    """Equirectangular projection to a local ENU frame [m]. Adequate over ~400 km."""
    R = 6371008.8
    x = math.radians(lon - lon0) * R * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R
    return x, y


@dataclass
class Node:
    code: str
    x: float
    y: float
    ops: OpsParams
    # ground resources
    # ONE ENTRY PER FATO. This was a single float, which serialised every
    # movement at the vertiport regardless of n_fato -- the same bug that was
    # fixed in VertiportSim. Built lazily in _fato_pads below.
    fato_free_at: list = field(default_factory=list)
    # Active reservations on each FATO (see NetworkSim._reserve_fato). Without
    # an owner per reservation, touchdown could not find the pad its own
    # approach reserved and booked the earliest-free pad instead: one arrival
    # then held both pads, and a booking could overwrite another aircraft's.
    fato_res: list = field(default_factory=list)
    last_dep_t: float = -1e18      # when this vertiport last launched anything
    last_move_t: float = -1e18      # last MOVEMENT: a launch or an approach start
    gates_used: int = 0
    chargers_used: int = 0
    resident: int = 0
    available_aircraft: int = 0     # charged airframes parked here (finite-fleet mode)
    # ---- terminal procedure (one arrival path per vertiport) ---------------
    # Bearing FROM the pad TO the initial approach fix, as a maths angle. Every
    # arrival, whatever its origin, joins at the IAF and flies the one final
    # approach course inbound -- a STAR and an approach, rather than ten lanes
    # converging on a point. Set in _build_terminal_procedures.
    appr_qdr: float = 0.0
    iaf_x: float = 0.0
    iaf_y: float = 0.0
    # priority arrivals waiting for a FATO (terminal procedure only): while
    # this is non-empty no ordinary arrival or departure is cleared here
    priority_wait: set = field(default_factory=set)
    # slotted holding pattern (terminal procedure): slots[level][k] is the fid
    # holding or joining slot k of that level, or None; geometry in `carousel`
    slots: list = field(default_factory=list)
    joiners: dict = field(default_factory=dict)   # fid -> (gate, time at gate, bearing in)
    carousel: Optional[dict] = None


# ============================================================================
# Flight
# ============================================================================
class Phase(str, Enum):
    SCHEDULED = "scheduled"
    CLIMB     = "climb"
    CRUISE    = "cruise"
    DESCENT   = "descent"
    TMA_HOLD  = "tma_hold"
    APPROACH  = "approach"
    GROUND    = "ground"
    DONE      = "done"
    DIVERTED  = "diverted"


@dataclass
class Flight:
    fid: int
    origin: str
    dest: str
    dep_time: float
    soc: float
    phase: Phase = Phase.SCHEDULED
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    psi: float = 0.0
    route_psi: float = 0.0            # [LAT-NET] Fixed direct-route bearing used to measure cross-track displacement.
    route_ox: float = 0.0            # route-origin POSITION (a divert resets it to mid-air)
    route_oy: float = 0.0
    diverting: bool = False          # flying to an alternate on reserve after an energy shortfall
    reserve_priority: bool = False   # reached the reserve en route; cleared straight in with priority
    fato_rec: Optional[dict] = None  # this arrival's open FATO reservation (closed at touchdown)
    v: float = 0.0
    fl: int = 0                     # assigned flight level index
    v_cruise: Optional[float] = None    # cruise airspeed for THIS leg [m/s],
                                        # from the route's cruise_speed_kt;
                                        # None = the vehicle's own v_cruise
    fl_base_m: Optional[float] = None   # tier base [m] for the leg as a whole:
                                        # the tier carrying most of its distance,
                                        # None = the network's default base
    wp_tier: tuple = ()                 # ((frac_of_leg_complete, tier_base), ...)
                                        # what each published segment cruises
                                        # at, so a path crossing tiers steps
                                        # between them instead of holding one
                                        # altitude the whole way. Keyed on
                                        # distance flown, not waypoint index:
                                        # `wp_i` only advances when the path
                                        # follower is NOT driving, so indexing
                                        # on it left the tier frozen at the
                                        # first segment for every routed flight
    dist_done: float = 0.0
    dist_total: float = 0.0
    t_dep_actual: Optional[float] = None
    t_arr: Optional[float] = None
    soc_arr: Optional[float] = None   # SoC at touchdown, before any ground recharge
    soc_min: float = 1.0              # lowest SoC seen in flight (energy margin low-water)
    strategic_delay_s: float = 0.0    # ground delay specifically due to strategic hold
    ctd: Optional[float] = None   # controlled departure time [s], from a slot-allocating strategic layer
    sta: Optional[float] = None   # scheduled time of arrival [s], a booked FATO slot
    ground_delay: float = 0.0
    flow_v: Optional[float] = None    # airspeed the flow layer wants [m/s]
    vs_now: float = 0.0              # dz/dt ACHIEVED last step [m/s], for detection
    appr_leg: int = 1                # 0 = transit to the IAF, 1 = final inbound
    # terminal arrival (terminal procedure only): fixes still to fly, at the
    # holding altitude, from leaving the route to the holding fix
    term_wps: list = field(default_factory=list)
    dep_clear: bool = False          # on course: clear of the origin's protected area (procedure)
    dep_capfree: bool = False        # beyond iaf_dist of the origin: altitude cap lifted
    dep_turned: bool = False         # turned off the departure course (procedure)
    dep_via: Optional[tuple] = None  # behind-the-pad turn point (procedure departures)
    dep_side: int = 0                # +-1 once a perpendicular departure is chosen
    appr_rta: Optional[float] = None  # APPROACH CLEARANCE: scheduled time at the IAF
    hold_time: float = 0.0
    # ---- what holding costs this flight -------------------------------------
    # hold_time alone cannot answer "is the reserve under pressure": a minute
    # held at a low stack level in wind is not a minute held high in calm air.
    # These price it in joules and, more usefully, in the unit the arrival
    # problem is posed in -- minutes of holding still available.
    hold_energy_j: float = 0.0       # energy burned in the pattern
    hold_left_worst_s: float = None  # least holding left before the reserve [s]
    soc_hold_entry: float = None     # SoC on entering the stack
    hold_affordable_s: float = None  # holding affordable AT entry, before reserve
    hold_exhausted: bool = False     # ran out of discretionary energy holding
    reserve_breach_t: Optional[float] = None   # when it first crossed the reserve
    energy_j: float = 0.0
    manoeuvre_energy_j: float = 0.0
    adv_set: set = field(default_factory=set)   # intruders the held advisory answers
    n_resolutions: int = 0
    offset_cmd: float = 0.0         # commanded lateral offset [m]
    offset_now: float = 0.0
    bank: float = 0.0
    divert_reason: str = ""
    dest0: str = ""                  # ORIGINAL requested destination (a divert overwrites `dest`)
    los_events: int = 0
    last_conflict_t: float = -1e9   # last time a conflict was acting on this flight
    last_resolve_t: float = -1e9    # last time a resolution was applied (dt-invariant rate limit)
    is_reposition: bool = False     # empty deadhead leg (fleet rebalancing, no demand served)
    # ---- terminal / holding state ------------------------------------------
    # Velocity-vector resolution (BlueSkyMVP): absolute track/speed to fly while a
    # conflict is live. Cleared after resume_holdoff_s, after which normal route
    # guidance recaptures the corridor -- the analogue of BlueSky handing control
    # back to LNAV when the conflict clears.
    res_track: Optional[float] = None   # rad
    res_vs: Optional[float] = None      # m/s, tactical vertical speed
    res_speed: Optional[float] = None   # m/s
    commit_t: Optional[float] = None  # time committed to arrival (top of descent); FIFO key
    arr_level: int = 0             # arrival-stack level (0 = lowest / next to land)
    hold_s: float = 0.0            # arc-length progress along the racetrack [m]
    hold_psi0: float = 0.0        # racetrack orientation = inbound course [rad]
    # slotted holding pattern (terminal procedure): the (level, k) slot this
    # arrival joins or holds in, the gate it joins at, and when its slot is
    # at that gate
    slot: Optional[tuple] = None
    slot_gate: str = ""
    slot_t: Optional[float] = None
    # ---- ground turnaround state (deboard -> charge -> board -> depart) -----
    ground_state: str = ""         # "", deboard, wait_charger, charge, board
    ground_until: float = 0.0      # time the current ground sub-phase completes
    has_charger: bool = False      # holds a charger this instant
    # Published route being flown, as local-frame waypoints AFTER the origin and
    # up to and including the destination. Empty = direct great-circle, which is
    # what every network without a `routes:` block still does.
    wps: list = field(default_factory=list)
    wp_i: int = 0                  # index of the waypoint currently being flown to
    seg_wp: tuple = ()             # for each path segment, the index into `wps`
                                   # it is flying toward. `_follow_path` drives
                                   # `seg_i`, so without this `wp_i` never moves
                                   # on a routed flight and anything keyed on it
                                   # silently reads the first waypoint forever
    # Path as ARINC-424-style segments: ("TF", x0,y0, x1,y1) straight legs and
    # ("RF", cx,cy, R, psi_in, psi_out, sign) constant-radius arcs. Built once at
    # departure; the arc geometry is part of the ROUTE, not an artefact of what
    # the controller happened to fly.
    segs: list = field(default_factory=list)
    seg_i: int = 0
    route_names: tuple = ()        # which published routes this path chains
    gs: float = 0.0                # GROUND speed this step [m/s]. With wind this
    #   differs from `v` (true airspeed); conflict detection must use it, because
    #   aircraft close on each other over the ground, not through the air.
    in_transition: bool = True     # departure transition-out (hover -> climb speed)
    #   not yet complete; see _propagate
    p_now: float = 0.0             # pack power applied THIS step [W], so an
    #   analysis can read the sim's own number instead of reconstructing it


@dataclass
class SimParams:
    dt: float = 4.0                     # s
    sep_lateral_m: float = 600.0        # [PARAM] no UAM standard exists
    sep_vertical_m: float = 137.0       # RTCA DO-365 terminal DWC vertical (450 ft).
    #   Was 45 m, which was half the smallest value in any published UAM study and
    #   inconsistent with fl_step_m. Humphrey et al. (DASC 2025) use 450 ft and
    #   300 ft, and classify an encounter as vertical only beyond 300 ft.
    lookahead_s: float = 180.0          # conflict detection horizon (CPA extrapolation)
    # Tactical speed band for velocity-vector resolution (BlueSkyMVP). A speed
    # command is only useful inside the aircraft's usable cruise envelope.
    #   floor: 1.2 x stall = 42.0 m/s, which for this airframe is exactly its
    #          MINIMUM-POWER (loiter) speed -- the slowest it ever legitimately
    #          flies wing-borne -- and is the standard approach-speed margin
    #          (FAR 25.125 certifies at 1.23 Vs).
    #          WAS 1.3 x stall = 45.5 m/s, the en-route manoeuvre margin. That sat
    #          ABOVE the 42.0 m/s loiter speed, so the resolver could not command
    #          any aircraft to fly at its own best-endurance speed, and every speed
    #          command issued to a holder was a commanded ACCELERATION. Conflicts
    #          near vertiports happen at terminal-area speeds, not cruise speeds,
    #          and the floor has to admit them.
    #          NOT adopted: the 50 kt floor of Chen et al. (ICNS 2024). It is 25.7
    #          m/s, below this airframe's 35 m/s stall, so it is not a bound for
    #          this vehicle -- their airframe must stall lower.
    #   ceiling: +15% on cruise -- a [PARAM]; the true limit is available power,
    #          which PowerTable already knows, so this is deliberately conservative.
    # Headwind allowance on every cruise segment [m/s]. NOT a wind field -- a
    # SIZING MARGIN, which is how the reference work applies it: Hartman, Hartman &
    # Foster (AIAA 2023-0548) size NASA's UAM reference vehicles with "a 10-knot
    # headwind during each cruise segment". 10 kt = 5.14 m/s. Applied as a ground-
    # speed penalty while power is charged at true airspeed, so a leg takes longer
    # and costs more. Default 0 keeps published results comparable; set it to
    # 5.144 for the sizing convention. A directional wind field is different work
    # and is not this.
    headwind_margin_ms: float = 0.0
    # A wind REALISATION (ramsim.wind.WindField), or None for still air. This is
    # the operational model: directional, sheared, with correlated gusts, so a leg
    # and its return are affected oppositely. Sweeping over realisations is how to
    # get a distribution of outcomes -- sweeping over simulation seeds is not,
    # because a filed schedule is deterministic. Mutually exclusive in spirit with
    # headwind_margin_ms, which is a sizing margin rather than a wind.
    wind: object = None
    v_min_frac_stall: float = 1.2
    v_max_frac_cruise: float = 1.15
    tactical_horizon_s: float = 60.0    # resolve only inside this t_cpa.
    #   CORRECTED (mvp_tuning.py): an earlier note here claimed acting EARLIER was
    #   the effective lever. The grid shows the opposite for the metric that matters.
    #   Raising the horizon 60 -> 175 s nearly TRIPLES the number of resolutions
    #   (55 -> 152 on NYC) without reducing loss of separation (18.7 -> 20.7): each
    #   early manoeuvre is a track excursion that seeds new encounters. Acting late
    #   and small beats acting early and big. Bounded above by lookahead_s (180 s).
    # ---- vertical structure -------------------------------------------------
    # GEOMETRY MUST BE CONSISTENT. `fl_step_m` is the physical spacing between
    # cruise levels; `sep_vertical_m` is the threshold below which two aircraft are
    # in conflict. If fl_step_m < sep_vertical_m then two aircraft correctly flying
    # ADJACENT ASSIGNED LEVELS are permanently in conflict -- the level structure
    # generates the conflicts it exists to prevent. Set `fl_band_m` to derive a
    # consistent (n_fl, fl_step_m) from the usable band instead of setting them
    # independently; see derive_levels().
    # How a cruise level is picked among those the hemispheric rule permits:
    # "balanced" spreads traffic vertically, "range" sorts short-haul low and
    # long-haul high. See NetworkSim.assign_fl.
    #
    # A third mode, "capped", does both: a leg is never sent ABOVE the level its
    # own energy wants, but among the levels at or below it still takes the least
    # busy one.
    #
    # THE DEFAULT STAYS "balanced", AGAINST EXPECTATION. Sorting by range is the
    # conventional structure and it removes a visible artefact -- under load,
    # balancing pushes SHORT
    # legs onto the top level, and a traced 13.5 km flight climbed to 695 m,
    # cruised for 16 s and descended again, paying a climb it gave straight back.
    # But MEASURED on both full schedules, neither alternative pays for itself:
    #
    #   NYC capped (149 legs)   served   intrusions   resolutions   kWh/leg
    #     balanced               94.0%        2            67         41.6
    #     range                  93.3%        4            50         41.8
    #     capped                 93.3%        5            49         42.1
    #   Tennessee (1490 legs)
    #     balanced               10.7%        5            37         76.4
    #     range                  10.6%       10            57         68.2
    #     capped                  9.7%        5            24         78.8
    #
    # Balanced wins on SERVICE and on INTRUSIONS everywhere. The alternatives cut
    # the resolution COUNT on NYC while raising intrusions, which is the wrong
    # trade -- fewer manoeuvres are not better if more separation is lost.
    # Tennessee explains why: its 691 filed segments expand to ~1490 short hops,
    # and pinning those low crowds the bottom level.
    #
    # (TN "range" shows 11% less energy per leg, but the served SET differs between
    # runs so that comparison is confounded; do not quote it as an energy saving.)
    #
    # An earlier measurement of mine appeared to favour "range" (intrusions 6 -> 3).
    # It was taken before the vehicle mass was corrected and does not reproduce.
    # Revisit if the level structure widens -- the argument is sound, the current
    # three-level band is just too narrow for it to pay.
    fl_assignment: str = "balanced"
    # Optional per-O-D cruise altitude, {("ORIG","DEST"): altitude_m_AGL}. When a
    # pair is present its altitude overrides the assigned flight level, so a study
    # can fly every connection at its own energy optimum (see
    # research/figures/make_altitude_matrix.py, which emits exactly this mapping).
    # The hemispheric rule and the level structure still govern SEPARATION; this
    # only changes what the aircraft climbs to.
    # Take the flight levels, holding and band from the network, which owns them.
    # Set False to keep whatever the caller configured -- sweeps that vary the
    # level structure deliberately must do this or the network will overwrite them.
    airspace_from_network: bool = True
    cruise_alt_by_od: dict = None
    # Optional per-O-D vertical PROFILE, {("O","D"): (alt_m, roc_ms, rod_ms)}.
    # Supersedes cruise_alt_by_od for any pair present. Lets a study fly each
    # connection at its own cruise altitude AND its own climb and descent rates,
    # which is the pair that actually determines the shape of a short leg: altitude
    # alone, with the rates fixed, drives the optimum toward profiles that are all
    # climb and descent (see research/figures/make_altitude_matrix.py).
    profile_by_od: dict = None
    fl_base_m: float = 450.0            # lowest cruise level AGL
    fl_step_m: float = 137.0            # == sep_vertical_m: levels may never be
    #                                     closer than the separation minimum
    n_fl: int = 3                       # levels TOTAL (halved per direction by the
    #                                     hemispheric rule in assign_fl)
    fl_band_m: Optional[float] = None   # usable vertical band; when set, n_fl and
    #                                     fl_step_m are DERIVED from it and
    #                                     sep_vertical_m, and any values above are
    #                                     overwritten.
    # ---- operating altitude (feeds the power model; see set_operational_altitude) --
    op_field_elev_m: float = TN_FIELD_ELEV_M       # TN terrain, not the 6000 ft NASA sizing baseline
    op_cruise_alt_agl_m: float = TN_CRUISE_ALT_AGL_M  # representative operational cruise level
    strategic_on: bool = True
    tactical_on: bool = True
    # How converging arrivals are ordered at a vertiport: "endurance" puts the
    # aircraft with the least remaining holding time first; "fifo" orders by top
    # of descent and ignores energy (the previous behaviour, kept for comparison).
    arrival_priority: str = "endurance"
    # ENERGY-BLIND ABLATION. False removes the tactical layer's energy gate: a
    # resolution is flown in full whatever it leaves above the reserve (no refusal,
    # no heading-only downgrade). Its energy is still charged, and the en-route
    # reserve-breach diversion still applies, so the physics is unchanged and only
    # the decision is blind. Pair it with arrival_priority="fifo" for a fully
    # energy-blind deconfliction (see energy_blind_params()).
    energy_aware_tactical: bool = True
    max_ground_delay_s: float = 1800.0
    tma_radius_m: float = 8000.0        # terminal area radius
    climb_frac: float = 0.10            # fraction of leg spent climbing
    descent_frac: float = 0.12
    # ---- SID/STAR terminal procedures (optional) ----------------------------
    sid_star_on: bool = False           # separate departure/arrival flows vertically
    procedure_alt_m: float = 200.0      # departures level off here inside the terminal
    #   (climb-BELOW); arrivals stay at the holding altitude ABOVE it until final
    #   approach (descend-ABOVE), so climbing and descending traffic don't mix.
    # Transition altitude: below it the eVTOL is on the rotors (vertical take-off /
    # landing, hover); above it it is wing-borne. A departure climbs straight up to
    # here before wing climb; an arrival descends to here then drops vertically.
    # DERIVED, not restated: Aircraft.alt_transition is the single source of truth
    # (100 ft, NASA's UAM reference mission -- see evtol_dynamics_v2.Aircraft).
    # These were set independently once and drifted to 60 m and 75 m, with the
    # simulation silently ignoring the aircraft's own value.
    alt_transition_m: float = ALT_TRANSITION_M
    # ---- holding pattern (now physically flown as a racetrack) --------------
    # HOLDING STACK. Layers are spaced by the vertical minimum so two holders are
    # never assigned altitudes inside the separation standard; the 90 m spacing this
    # replaces was 47 m inside a 137 m minimum.
    #
    # The 300 m BASE is load-bearing and was verified, not assumed. The stack is
    # squeezed from BOTH sides: from above by the cruise band (base + minimum must
    # clear 450 m), and from BELOW by the departure/approach corridor. Lowering the
    # base to 150 m to fit more levels DOUBLED measured intrusions (NYC 9.67 -> 19.17,
    # TN 2.33 -> 7.67 over 6 seeds) by putting holders in the climb-out path. At
    # 300 m / 137 m: NYC 9.67 -> 5.33, TN 2.33 -> 1.33, service unchanged.
    #
    # Consequence: only ONE level fits below the cruise base (300 + 137 = 437 < 450).
    # That is acceptable because the stack is never deeper in practice -- tma_capacity
    # 2 and 4 give bit-identical results, so the cap has never bound -- but it means
    # holding DEPTH cannot come from altitude in this band. See hold_stack_capacity().
    hold_alt_agl_m: float = 300.0       # base (lowest) holding altitude AGL
    hold_layer_m: float = 137.0         # == sep_vertical_m, checked at construction
    # Vertical gap demanded between the TOP of the holding stack and the lowest
    # cruise level. None means the bare separation minimum; a larger value buys
    # margin at the cost of stack depth. Never honoured below sep_vertical_m.
    hold_clearance_m: Optional[float] = None
    hold_radius_m: float = 1600.0       # racetrack turn radius (~2 deg/s at loiter)
    hold_leg_m: float = 2400.0          # racetrack straight-leg length
    hold_direction: int = 1             # +1 right-hand turns, -1 left-hand
    hold_speed_frac: float = 1.0        # multiply the min-power loiter speed
    hold_offset_m: float = 2500.0       # shift the pattern this far off the fix along
    #   the inbound course, so holders orbit BESIDE the pad -- clear of the vertical
    #   approach/departure column. Cuts holder-vs-arrival/departure terminal conflicts.
    record_tracks: bool = False           # retain airborne states for plotting/viewers
    track_every_s: float = 4.0            # track sampling interval
    corridor_offset_m: float = 500.0      # keep-RIGHT lane: every flight cruises this far
    #   right of its direct centreline, so opposing legs (A->B vs B->A) and a vertiport's
    #   climb-out vs approach flows are laterally separated (like one-way airways). 0 = off.
    lateral_lookahead_m: float = 3000.0   # [LAT-NET] Reason: avoid bang-bang offset capture; effect: smooth intercept headings.
    # --- STA speed control (ICNS 2024, Alg. 1) ---------------------------
    # A strategic layer that books a FATO slot gives each flight an STA. Absorb
    # the difference by SLOWING DOWN first and holding only the remainder:
    # slowing toward best range costs less energy, holding costs more.
    # DEPARTURE SEPARATION. Minimum interval between successive launches from one
    # vertiport, across ALL of its FATOs. n_fato buys parallel GROUND capacity,
    # not parallel capacity into the airspace above: the FATOs of a vertiport are
    # metres apart, so two aircraft released together are not separated from each
    # other whatever pad they used. None derives it from the climb kinematics --
    # see departure_headway_s.
    dep_headway_s: Optional[float] = None
    # VOLUME-CLEAR DEPARTURES. True gates a departure on the last MOVEMENT at the
    # vertiport -- an arrival starting its final counts as much as a launch --
    # rather than on the last departure alone. With n_fato > 1 an arrival books
    # one pad while a departure uses the other, so they are simultaneous in the
    # shared airspace above; pads are parallel, the volume over them is not.
    # Departures yield because they are on the ground and free to wait, while an
    # arrival is airborne and spending reserve.
    volume_clear_departures: bool = True
    # ONE ARRIVAL PATH PER VERTIPORT. Off, every arrival flew straight at the pad
    # from its own bearing and held on a racetrack aligned to its own inbound
    # course, so a five-origin hub ran five overlapping patterns at one altitude
    # and the lane structure gave nothing in the last two kilometres. On, all
    # arrivals join at an initial approach fix and fly one final approach course,
    # sequenced in trail -- which is what the sequencing layers can actually
    # separate.
    # DEFAULT OFF, against expectation, because it is measured to cost more than
    # it buys in this configuration. See _build_terminal_procedures: at one cruise
    # level and one holding level it raises intrusions at 100 flights/hour from 34
    # to 60 (direct) and 45 to 86 (routed). It replaces separation that bearing
    # diversity was supplying for free with a MERGE at the IAF, and a merge needs
    # sequencing the current layers do not deliver. With three holding levels the
    # penalty falls from +26 to +8, which identifies stack depth as the missing
    # ingredient rather than the procedure being wrong.
    # DEFAULT ON since 2026-12-06: the coordinated terminal procedure is the
    # simulator's default (the comment above records why the FIRST version was
    # off). RAMSIM_TERMINAL_PROC=0 selects the simplified reference without it.
    # None = decide per network (see terminal_procedure_default); True/False forces it.
    terminal_procedure: Optional[bool] = None
    iaf_dist_m: float = 4000.0       # initial approach fix, out along appr_qdr
    # Terminal-procedure sensitivity (branch terminal-procedures, 2026-12-04).
    # All of these act only when terminal_procedure is on.
    term_radius_m: float = 16000.0   # arrivals leave their route inside this radius
                                     # (beyond the far end of the holding pattern)
    gate_nearest_slot: bool = False  # a join reaching its gate more than half a slot
                                     # off takes the nearest free slot instead of being
                                     # placed on its own (about 1 join in 240). Off in
                                     # v0.2.0 so the SciTech 2027 results reproduce exactly.
    dep_behind_m: float = 1200.0     # departure blocked by its own pattern turns 1, 2 or 3x
                                     # this far behind the pad (2026-12-05)
    term_fixed_m: float = 3000.0     # a joiner is procedure-separated (no tactical
                                     # manoeuvre) within this of its pre-point
    hold_exit_beyond_iaf_m: float = 1500.0   # exit point, this far beyond the IAF
    term_slot_spacing_lat: float = 1.5  # slot spacing on the pattern, x sep_lateral
    term_stack_levels: int = 2       # slotted levels: 300 m, then 437 m as overflow
    term_join_m: float = 2400.0      # straight join segment, on a leg's extension
    term_protect_m: float = 700.0    # protected margin round the pattern for routing
    term_hold_R_m: float = 1200.0    # procedure pattern turn radius (11 deg bank at 94 kt)
    term_hold_Lg_m: float = 1200.0   # procedure pattern straight legs
    hold_side_offset_lat: float = 1.5   # holding pattern offset from final, x sep_lateral
    pad_interlock_lat: float = 2.5   # no departure while an arrival on approach is
                                     # within this many sep_lateral of the pad
    flow_on: bool = True             # en-route speed metering (ArrivalFlowControl)
    sta_speed_control: bool = True
    # Floor for speed-based delay absorption. Was 50 kt, taken from the ICNS
    # paper, which is below this airframe's 68 kt stall -- unflyable -- and burns
    # 232 kW against the holding pattern's 139 kW, so it was slower AND more
    # expensive than the thing it was avoiding. None takes the vehicle's
    # min-power speed (94 kt here), which is the real floor: above it slowing is
    # free, below it holding is strictly better.
    v_min_sta_kt: Optional[float] = None
    #                                  which is ruinous, so the rest becomes holding
    heading_response_s: float = 5.0       # [LAT-NET] Reason: limit yaw-command aggressiveness; effect: passenger-scaled bank demand.
    resume_holdoff_s: float = 20.0        # after a conflict clears, wait this long, then resume direct track
    # ATC-advisory tactical mode (MVP sweep, 2026-12-04). Defaults reproduce the
    # paper: confirm on first detection, detect at the bare lateral minimum,
    # re-solve every resolve_cooldown_s.
    confirm_cycles: int = 1          # consecutive detections before an advisory
    detect_margin: float = 1.0       # lateral protection zone = sep_lateral_m x this
    advisory_mode: bool = False      # one advisory per encounter, held until it
                                     # clears; re-solved on a new intruder or if
                                     # the conflict persists advisory_recheck_s
    advisory_recheck_s: float = 30.0
    resolve_cooldown_s: float = 8.0       # min time between resolutions on one aircraft, so the
    #   resolution rate (and offset magnitude) is INVARIANT to dt -- set >= dt. Without it,
    #   a small dt re-resolves the same conflict every step and over-steers.
    fleet_size: Optional[int] = None      # None = unlimited aircraft; else a finite fleet conditions departures
    # ---- fleet repositioning (empty deadhead legs; needs a finite fleet) -----
    fleet_repositioning: bool = False     # anticipatory empty repositioning of idle airframes
    fleet_reposition_every_s: float = 300.0   # how often the rebalancer runs
    fleet_demand_horizon_s: float = 900.0     # look-ahead for per-vertiport demand
    fleet_reposition_max_per_cycle: int = 3   # cap deadheads dispatched per cycle


# ============================================================================
# Power lookup (avoids calling the full trim solver every step for every agent)
# ============================================================================
class PowerTable:
    """Pre-tabulated pack power P(altitude, V, bank), plus loiter/climb/descent/hover.

    trim_solve() runs a fixed-point iteration; calling it for every agent every
    timestep is the dominant cost, so the flight envelope is tabulated once and
    queried by interpolation.

    WHY ALTITUDE IS AN AXIS. This table was previously built at a single altitude
    (`ac.alt_cruise`), so every flight was costed at 600 m whatever level it held
    and whatever altitude it was climbing or descending through. That is wrong in
    two ways. The smaller one is the ~1.3% spread across the cruise levels in use.
    The larger one is that the altitude dependence DOES NOT FACTOR OUT: the ratio
    P(h)/P(h_ref) varies by up to 6.9% with speed and bank, and changes sign --
    below the minimum-drag speed, induced drag dominates and denser (lower) air is
    cheaper; above it, parasite drag dominates and thinner (higher) air is cheaper.
    A scalar altitude correction would therefore be wrong at one end of the speed
    range whichever way it was fitted. Hence a real 3-D table.

    Interpolation is bilinear in (V, bank) at the two bracketing altitudes, then
    linear in altitude. Building it costs ~0.1 s.

    REFERENCE STATE OF CHARGE. Power is tabulated at SOC_REF; each aircraft's SoC
    still falls as it flies, but the battery losses in the tables do not follow
    it. Measured over SoC 0.1-1.0 the drawn power differs from the table by at
    most 0.9% (hover, transition) and 0.4% (cruise, climb, holding), and no tabulated
    condition reaches the power or thrust limit (tests/test_power_table_soc.py).
    The climb-rate tables are solved AT the power limit, at CLIMB_SOC_REF: the
    steady climb never reaches it at any SoC, the transition climb-out does at
    8-12 m/s, less so at the ~0.9 SoC of a departure (so conservative there).
    """

    SOC_REF = 0.6          # power tables
    CLIMB_SOC_REF = 0.5    # achievable-climb-rate tables

    def __init__(self, model: v2.EVTOLModel, n_v: int = 24, n_b: int = 9,
                 n_alt: int = 9, alt_max_m: float = 900.0):
        self.m = model
        ac = model.ac
        # Speed axis spans ZERO to 1.25 x cruise. It used to start at 0.45 x cruise,
        # which was fine while nothing flew slower, but the approach now decelerates
        # through the transition regime to a hover and np.interp would have clamped
        # every one of those samples to the 33.6 m/s value -- pricing a 10 m/s
        # transition at 105 kW instead of 394 kW. The low-speed half is sampled
        # finely because power changes fast there (476 kW at rest, 79 kW at 45 m/s).
        self.vs = np.concatenate([
            np.linspace(0.0, 0.45 * ac.v_cruise, 12, endpoint=False),
            np.linspace(0.45 * ac.v_cruise, 1.25 * ac.v_cruise, n_v)])
        self.bs = np.linspace(0.0, ac.bank_max, n_b)
        # 0 m AGL (the pad) up through the top of any plausible level structure
        self.alts = np.linspace(0.0, max(alt_max_m, ac.alt_cruise * 1.2), n_alt)
        self.alt_ref = ac.alt_cruise          # fallback when a caller has no altitude

        self.P = np.zeros((n_alt, len(self.vs), n_b))
        for k, h in enumerate(self.alts):
            hh = max(h, 1.0)                  # the atmosphere model wants h > 0
            for i, v in enumerate(self.vs):
                for j, bb in enumerate(self.bs):
                    self.P[k, i, j] = model.evaluate(hh, v, 0, 0, 0, self.SOC_REF,
                                                     bank=bb)["p_drawn"]

        # loiter power vs (altitude, bank), so a flown holding pattern (banked in
        # the turns) is priced consistently rather than at a single value
        self.v_loiter, self.p_loiter = min_power_speed(model)
        self.p_loiter_ab = np.array(
            [[model.evaluate(max(h, 1.0), self.v_loiter, 0, 0, 0, self.SOC_REF,
                             bank=bb)["p_drawn"] for bb in self.bs]
             for h in self.alts])

        g_cl = math.asin(min(ac.roc_wing / ac.v_climb, 0.5))
        g_de = -math.asin(min(ac.rod_wing / ac.v_descent, 0.5))
        self.p_climb_a = np.array(
            [model.evaluate(max(h, 1.0), ac.v_climb, g_cl, 0, ac.roc_wing,
                            self.SOC_REF)["p_drawn"] for h in self.alts])
        self.p_descent_a = np.array(
            [model.evaluate(max(h, 1.0), ac.v_descent, g_de, 0, -ac.rod_wing,
                            self.SOC_REF)["p_drawn"] for h in self.alts])
        # Three distinct rotor-borne states, not one. Station-keeping hover is
        # NOT what a vertical take-off or landing costs: climbing at roc_vertical
        # is 16% dearer and descending at rod_vertical is 7% cheaper. Both used to
        # be priced as station hover, so every take-off was under-charged and every
        # landing over-charged.
        self.p_hover_a = np.array(
            [model.evaluate(max(h, 1.0), 0.0, 0.0, 0, 0, self.SOC_REF)["p_drawn"]
             for h in self.alts])
        self.p_vclimb_a = np.array(
            [model.evaluate(max(h, 1.0), 0.0, 0.0, 0, ac.roc_vertical, self.SOC_REF)["p_drawn"]
             for h in self.alts])
        self.p_vdescent_a = np.array(
            [model.evaluate(max(h, 1.0), 0.0, 0.0, 0, -ac.rod_vertical, self.SOC_REF)["p_drawn"]
             for h in self.alts])

        # Representative scalars, for planning code that reasons about a leg rather
        # than an instant (leg_soc_needed, endurance, slot sizing). These keep the
        # pre-altitude semantics: climb and descent at mid-climb, hover at the pad.
        self.p_climb = float(np.interp(ac.alt_cruise * 0.5, self.alts, self.p_climb_a))
        self.p_descent = float(np.interp(ac.alt_cruise * 0.5, self.alts,
                                         self.p_descent_a))
        self.p_hover = float(self.p_hover_a[0])
        # Power saved by trading height for thrust at rod_wing, measured from the
        # model rather than assumed: it lets a decelerating descent be priced as
        # level power at the current speed minus this credit, keeping the whole
        # approach on one consistent curve as speed bleeds off.
        self.descent_credit = max(
            self.cruise(ac.v_descent, 0.0, ac.alt_cruise * 0.5) - self.p_descent, 0.0)
        # TRANSITION-OUT table over (altitude, speed): the power drawn while
        # accelerating at accel_transition, AND the rate of climb that is actually
        # achievable while doing so.
        #
        # ROC IS SOLVED, NOT ASSUMED. Demanding roc_wing throughout the transition
        # saturates this airframe (821 kW at 12 m/s against 778 kW available),
        # because holding 5 m/s at 12 m/s airspeed is a 25 degree climb path. Nor
        # can the climb be priced with a constant efficiency: the ratio of ideal
        # W*ROC to actual power increment runs 0.26 at 12 m/s and 0.75 at 60 m/s,
        # a factor of three. So for each (altitude, speed) the largest ROC that
        # stays inside the power available is found by bisection at build time.
        # The aircraft therefore climbs away shallowly while slow and steepens as
        # the wing takes over -- which is what a transition actually looks like,
        # and is self-limiting rather than needing to be flown level.
        self.vs_trans = np.linspace(0.0, ac.v_climb, 16)
        self.p_trans_av = np.zeros((n_alt, len(self.vs_trans)))
        self.roc_trans_av = np.zeros((n_alt, len(self.vs_trans)))
        _soc_ref = self.CLIMB_SOC_REF        # mid-pack: p_avail varies <5% with SoC
        for k, h in enumerate(self.alts):
            hh = max(h, 1.0)
            for i, v in enumerate(self.vs_trans):
                vv = max(v, 0.3)

                def _ev(roc):
                    # (v, roc) = horizontal and vertical speed, as flown below;
                    # the trim derives the path angle from them (earth axes)
                    return model.evaluate(hh, vv, 0.0, ac.accel_transition, roc, _soc_ref)

                r = _ev(ac.roc_wing)
                if not (r["power_saturated"] or r["thrust_saturated"]):
                    roc, res = ac.roc_wing, r
                else:
                    lo, hi = 0.0, ac.roc_wing
                    for _ in range(10):
                        mid = 0.5 * (lo + hi)
                        rm = _ev(mid)
                        if rm["power_saturated"] or rm["thrust_saturated"]:
                            hi = mid
                        else:
                            lo = mid
                    roc, res = lo, _ev(lo)
                self.roc_trans_av[k, i] = roc
                self.p_trans_av[k, i] = res["p_drawn"]

        # STEADY CLIMB table over (altitude, speed): power drawn and the rate of
        # climb actually achievable, solved the same way. This replaces a scalar
        # rate that varied only with state of charge and assumed a fixed 0.85 of
        # ideal W*ROC -- a figure higher than the best the model ever achieves
        # (0.75 at 60 m/s) and nearly three times what it achieves at 12 m/s.
        # A real climb is slower when slow, slower when high, and the schedule
        # below lets the aircraft accelerate toward cruise speed as it climbs
        # rather than stepping to it at the top.
        self.vs_climb = np.linspace(0.55 * ac.v_cruise, ac.v_cruise, 12)
        self.p_climb_av = np.zeros((n_alt, len(self.vs_climb)))
        self.roc_climb_av = np.zeros((n_alt, len(self.vs_climb)))
        for k, h in enumerate(self.alts):
            hh = max(h, 1.0)
            for i, v in enumerate(self.vs_climb):
                vv = float(v)

                def _evc(roc):
                    return model.evaluate(hh, vv, 0.0, 0.0, roc, _soc_ref)

                r = _evc(ac.roc_wing)
                if not (r["power_saturated"] or r["thrust_saturated"]):
                    roc, res = ac.roc_wing, r
                else:
                    lo, hi = 0.0, ac.roc_wing
                    for _ in range(10):
                        mid = 0.5 * (lo + hi)
                        rm = _evc(mid)
                        if rm["power_saturated"] or rm["thrust_saturated"]:
                            hi = mid
                        else:
                            lo = mid
                    roc, res = lo, _evc(lo)
                self.roc_climb_av[k, i] = roc
                self.p_climb_av[k, i] = res["p_drawn"]
        self.p_loiter = float(np.interp(ac.alt_cruise * 0.5, self.alts,
                                        self.p_loiter_ab[:, 0]))

    # ---- interpolation ------------------------------------------------------
    def _alt_bracket(self, alt):
        """(k, weight) such that value = T[k]*(1-w) + T[k+1]*w."""
        a = min(max(alt if alt is not None else self.alt_ref,
                    self.alts[0]), self.alts[-1])
        k = int(np.searchsorted(self.alts, a, side="right") - 1)
        k = min(max(k, 0), len(self.alts) - 2)
        w = (a - self.alts[k]) / (self.alts[k + 1] - self.alts[k])
        return k, w

    def cruise(self, v: float, bank: float, alt: float = None) -> float:
        k, w = self._alt_bracket(alt)

        def plane(K):
            return np.interp(bank, self.bs, [np.interp(v, self.vs, self.P[K][:, j])
                                             for j in range(len(self.bs))])
        return float(plane(k) * (1.0 - w) + plane(k + 1) * w)

    def loiter(self, bank: float, alt: float = None) -> float:
        """Pack power holding at the min-power loiter speed with the given bank."""
        k, w = self._alt_bracket(alt)
        lo = np.interp(abs(bank), self.bs, self.p_loiter_ab[k])
        hi = np.interp(abs(bank), self.bs, self.p_loiter_ab[k + 1])
        return float(lo * (1.0 - w) + hi * w)

    def climb(self, alt: float = None) -> float:
        return float(np.interp(alt if alt is not None else self.alt_ref,
                               self.alts, self.p_climb_a))

    def descent(self, alt: float = None) -> float:
        return float(np.interp(alt if alt is not None else self.alt_ref,
                               self.alts, self.p_descent_a))

    def descending(self, v: float, bank: float, alt: float) -> float:
        """Power descending at rod_wing at an ARBITRARY speed: level power at that
        speed less the height-for-thrust credit, floored at idle."""
        return max(self.cruise(v, bank, alt) - self.descent_credit,
                   0.05 * self.p_hover)

    def climb_at(self, v: float, alt: float):
        """Steady wing-borne climb at this (speed, altitude): (power_drawn, roc).
        Both fall out of the vehicle's own envelope rather than being assumed."""
        k, w = self._alt_bracket(alt)
        def _ip(T):
            return (np.interp(v, self.vs_climb, T[k]) * (1.0 - w)
                    + np.interp(v, self.vs_climb, T[k + 1]) * w)
        return float(_ip(self.p_climb_av)), float(_ip(self.roc_climb_av))

    def transition_out(self, v: float, alt: float):
        """Departure transition at this (speed, altitude): returns (power_drawn,
        achievable_roc). The climb rate is power-limited -- shallow while slow,
        steepening to roc_wing as the wing takes over."""
        k, w = self._alt_bracket(alt)
        def _ip(T):
            return (np.interp(v, self.vs_trans, T[k]) * (1.0 - w)
                    + np.interp(v, self.vs_trans, T[k + 1]) * w)
        return float(_ip(self.p_trans_av)), float(_ip(self.roc_trans_av))

    def hover(self, alt: float = None) -> float:
        return float(np.interp(alt if alt is not None else 0.0,
                               self.alts, self.p_hover_a))

    def vertical_climb(self, alt: float = None) -> float:
        return float(np.interp(alt if alt is not None else 0.0,
                               self.alts, self.p_vclimb_a))

    def vertical_descent(self, alt: float = None) -> float:
        return float(np.interp(alt if alt is not None else 0.0,
                               self.alts, self.p_vdescent_a))


class ResolutionTable:
    """Pre-tabulated tactical manoeuvre envelope.

    WHY THIS EXISTS
    ---------------
    `evtol_maneuver.offset_cost()` sweeps 33 bank angles, each with a 24-step
    bisection, each integrating ~300 kinematic steps -- about 238,000 integration
    steps and ~0.22 s PER QUERY. That is fine for offline envelope analysis but
    roughly 10^5x too slow to sit inside a multi-agent loop; with vertical
    structure removed the conflict count rises and the simulation stalls
    outright.

    Reachability depends only on (aircraft, speed, bank, time) -- NOT on state
    of charge or position. So it is tabulated once at construction, and an
    online query becomes an interpolation plus a scalar energy check.
    Measured speed-up: ~4 orders of magnitude, with identical results.
    """

    def __init__(self, model: v2.EVTOLModel, v: float,
                 t_max: float = 120.0, n_t: int = 25, n_b: int = 17):
        ac = model.ac
        self.ts = np.linspace(2.0, t_max, n_t)
        self.bs = np.linspace(math.radians(3.0), ac.bank_max, n_b)
        self.off = np.zeros((n_t, n_b))
        for i, t in enumerate(self.ts):
            for j, b in enumerate(self.bs):
                self.off[i, j] = mv.reachable_offset(ac, v, float(t), float(b), dt=0.5)
        self.v = v

    def min_bank_for(self, offset: float, t_avail: float) -> Optional[float]:
        """Smallest bank achieving `offset` within `t_avail` (cheapest in energy,
        since induced drag rises monotonically with bank). None if unreachable."""
        t = float(np.clip(t_avail, self.ts[0], self.ts[-1]))
        row = np.array([np.interp(t, self.ts, self.off[:, j])
                        for j in range(len(self.bs))])
        idx = np.where(row >= offset)[0]
        return float(self.bs[idx[0]]) if len(idx) else None

    def max_offset(self, t_avail: float) -> float:
        t = float(np.clip(t_avail, self.ts[0], self.ts[-1]))
        return float(np.interp(t, self.ts, self.off[:, -1]))


# ============================================================================
# Network simulation
# ============================================================================
class NetworkSim:
    def __init__(self, model: v2.EVTOLModel, sp: SimParams = None,
                 ops: OpsParams = None, seed: int = 0,
                 strategic: StrategicDeconfliction = None,
                 tactical: TacticalResolver = None,
                 dispatcher: FleetDispatcher = None,
                 flow: "ArrivalFlowControl" = None,
                 pt: "PowerTable" = None, rt: "ResolutionTable" = None,
                 net=None):
        self.m = model
        self.sp = sp or SimParams()
        # Terminal procedure: on by default, unless the environment says
        # otherwise or the network declares its geometry unsuitable.
        if self.sp.terminal_procedure is None:
            self.sp.terminal_procedure = terminal_procedure_default(net)
        # `net` is a networks.Network (see networks.py). It carries the vertiport
        # set AND each vertiport's own capacity, so the same study runs over a
        # different region by passing a different network. An explicit `ops=`
        # overrides every vertiport uniformly, which is what the sweeps want.
        self.net = net
        ops_override = ops is not None
        self.ops = ops or (net.defaults if net is not None else OpsParams())
        # THE NETWORK OWNS ITS AIRSPACE. Flight levels, holding and the usable
        # band are properties of the region, not global defaults: New York is
        # bounded by its Special Flight Rules Area, Tennessee is not. A caller who
        # has deliberately set these keeps them (`airspace_from_network=False`).
        if net is not None and getattr(net, "airspace", None) is not None \
                and self.sp.airspace_from_network:
            a = net.airspace
            self.sp.fl_base_m = a.fl_base_m
            self.sp.fl_step_m = a.fl_step_m
            self.sp.n_fl = a.n_fl
            self.sp.hold_alt_agl_m = a.hold_alt_agl_m
            self.sp.hold_layer_m = a.hold_layer_m
            # the holding stack is airspace too: tma_capacity used to be an ops
            # default of 2, which did not fit under a 450 m cruise base and made
            # the simulator warn on every single run
            self.ops.tma_capacity = a.tma_capacity
            problem = a.fits(tier_bases={r.cruise_alt_m
                                         for r in getattr(net, "routes", [])})
            if problem:
                print(f"!! {net.name} airspace does not fit its own band: {problem}")
            # One cruise level means the hemispheric rule gives no vertical
            # separation, so opposing traffic has to be separated laterally.
            # That IS modelled -- a flight on a published route holds half the
            # corridor's track separation off centreline, so reciprocal traffic
            # sits a full track separation apart (measured: 1852.0 m against
            # 1852.0 m designed, on the Tennessee trunk). Warn only when there
            # is nothing to do it with.
            if a.lateral_separation and a.n_fl < 2:
                # What is actually available to separate reciprocal traffic, in
                # metres. A published corridor gives a full track separation; a
                # network without routes still flies the keep-RIGHT lane, so an
                # outbound and its return sit TWICE the lane offset apart. The
                # check used to demand published routes and so cried wolf at a
                # single-level direct network whose 500 m lane already gives
                # 1000 m against a 600 m minimum -- precisely the configuration
                # a single-level test wants to run.
                corr = getattr(net, "corridor", None)
                if getattr(net, "routes", None) and corr is not None:
                    have = corr.track_separation_m
                    how = "uni-directional tracks"
                else:
                    have = 2.0 * getattr(a, "corridor_offset_m",
                                         self.sp.corridor_offset_m)
                    how = "the keep-right lane"
                if have < self.sp.sep_lateral_m:
                    print(f"!! {net.name}: ONE cruise level, and {how} gives only "
                          f"{have:.0f} m between reciprocal traffic against a "
                          f"{self.sp.sep_lateral_m:.0f} m lateral minimum -- "
                          f"opposing traffic is unseparated "
                          f"(docs/AIRSPACE_DESIGN.md)")

        # VERTICAL GEOMETRY. Derive levels from the band when asked, and otherwise
        # refuse to run silently on an inconsistent stack (see derive_levels).
        if self.sp.fl_band_m is not None:
            self.sp.n_fl, self.sp.fl_step_m = derive_levels(
                self.sp.fl_band_m, self.sp.sep_vertical_m)
        # holding stack must also respect the vertical minimum -- both within
        # itself and against the lowest cruise level
        _cap = hold_stack_capacity(self.sp.fl_base_m, self.sp.hold_alt_agl_m,
                                   self.sp.sep_vertical_m, self.sp.hold_clearance_m)
        if self.sp.hold_layer_m < self.sp.sep_vertical_m:
            print(f"!! holding levels are {self.sp.hold_layer_m:.0f} m apart but the "
                  f"vertical minimum is {self.sp.sep_vertical_m:.0f} m -- holders in "
                  f"adjacent stack levels are in permanent conflict.")
        # CLAMP, do not merely warn. A declared capacity deeper than the airspace
        # can hold is not a capacity, it is a separation violation waiting to be
        # assigned -- and warning about it had exactly that effect: every network
        # went on stacking holders straight up through the cruise band.
        if self.ops.tma_capacity > _cap:
            print(f"!! TMA capacity {self.ops.tma_capacity} exceeds the {_cap} holding "
                  f"level(s) that fit below the {self.sp.fl_base_m:.0f} m cruise base "
                  f"at a {self.sp.sep_vertical_m:.0f} m minimum; clamped to {_cap}.")
            self.ops.tma_capacity = _cap
        if _cap < 1:
            # NO level fits at all. The sim still has to put holders somewhere,
            # so it uses the declared base, but that base is closer to the cruise
            # level than the vertical minimum allows and the run is NOT separated.
            # Said loudly with the arithmetic, because the fix is a choice between
            # two numbers and only the user can make it.
            need = self.sp.hold_alt_agl_m + self.sp.sep_vertical_m
            print(f"!! NO holding level fits: a {self.sp.hold_alt_agl_m:.0f} m stack "
                  f"base needs a cruise base of at least {need:.0f} m at a "
                  f"{self.sp.sep_vertical_m:.0f} m minimum, but the cruise base is "
                  f"{self.sp.fl_base_m:.0f} m. Holding at {self.sp.hold_alt_agl_m:.0f} m "
                  f"anyway, {self.sp.fl_base_m - self.sp.hold_alt_agl_m:.0f} m under "
                  f"cruise -- NOT separated. Lower hold_alt_agl_m to "
                  f"{self.sp.fl_base_m - self.sp.sep_vertical_m:.0f} m or raise "
                  f"fl_base_m to {need:.0f} m.")
        self.tma_capacity = max(self.ops.tma_capacity, 1)
        # after the vehicle and the separation minima are both known
        self._dep_headway = self.departure_headway_s()
        self.hold_top_m = (self.sp.hold_alt_agl_m
                           + (self.tma_capacity - 1) * self.sp.hold_layer_m)
        if self.sp.fl_step_m < self.sp.sep_vertical_m:
            print(f"!! flight levels are {self.sp.fl_step_m:.0f} m apart but vertical "
                  f"separation is {self.sp.sep_vertical_m:.0f} m: aircraft on adjacent "
                  f"ASSIGNED levels are in permanent conflict. Set fl_band_m to derive "
                  f"a consistent stack.")
        self.rng = random.Random(seed)
        # OPERATING ALTITUDE. The vehicle build reproduces the NASA 6000 ft SIZING
        # mission (so validate_nasa matches published targets), but the TN network
        # flies over Tennessee terrain at its cruise level -- the power model must
        # be evaluated THERE for correct energy. Retune the model to the network's
        # operating altitude BEFORE tabulating power / reserve. Idempotent, so a
        # caller that already retuned (and passed a matching `pt`) is unaffected.
        set_operational_altitude(self.m, self.sp.op_field_elev_m,
                                 self.sp.op_cruise_alt_agl_m)
        # The AIRCRAFT owns the transition altitude. SimParams only mirrors it, so
        # adopt the model's value whenever a caller has supplied a vehicle whose
        # geometry differs from the default -- and say so, rather than silently
        # flying one number while the vehicle is configured for another.
        if abs(self.sp.alt_transition_m - model.ac.alt_transition) > 1e-9:
            print(f"!! SimParams.alt_transition_m ({self.sp.alt_transition_m:.1f} m) "
                  f"differs from the aircraft's alt_transition "
                  f"({model.ac.alt_transition:.1f} m); using the aircraft's.")
            self.sp.alt_transition_m = model.ac.alt_transition

        # tables depend only on the (fixed) vehicle; a batch harness can build
        # them once and pass them in to skip the costly ResolutionTable rebuild.
        self.pt = pt or PowerTable(model)
        self.rt = rt or ResolutionTable(model, model.ac.v_cruise)
        self.vp = vehicle_ops_params(model)
        self.reserve = self.vp["reserve"]
        self.usable_j = self.vp["usable_j"]
        # measured unimpeded leg energy (the table that plans departures); the
        # maneuver reserve check prices the rest of a leg with it (_finish_soc)
        self._leg_tab = (load_leg_energy(net, self.sp.terminal_procedure)
                         if net is not None else None)
        self._hold_p_cache = {}          # orbit-average hold power by (z, wind)
        self._tma_over = {}              # deepest queue seen per fix, for reporting

        # pluggable deconfliction layers (see deconfliction.py). The SimParams
        # on/off flags pick the default algorithm vs a pass-through null layer;
        # pass explicit objects to swap in a different algorithm entirely.
        # DEFAULT STRATEGIC: RationBySchedule, which is NASA's Resource
        # Scheduling from the SCM taxonomy (Guerreiro et al.,
        # NASA/TM-20220017551) -- both the standards-traceable choice and the
        # best measured one. Across nyc / tn / tn_direct it gives the highest
        # completion (84.7% and 89.7% on the two TN cases against 83.1% and
        # 87.1% for terminal metering), the fewest intrusions on NYC, and about
        # a third of the ground delay. `MeteringFixCapacityAwareStrategic` ("scm2")
        # beats it on airborne manoeuvring in a dense routed network -- NYC
        # resolutions 288 -> 190 -- and is the right choice there, but it buys
        # nothing on a sparse one and is selectable rather than default.
        self.strategic = strategic or (RationBySchedule()
                                       if self.sp.strategic_on else NullStrategic())
        # DEFAULT TACTICAL: right-of-way (14 CFR 91.113, RTCA DO-365) -- one
        # aircraft gives way, the other holds course. It dominates the
        # cooperative MVP on every case measured, with equal or fewer
        # intrusions and always fewer manoeuvres (NYC 198 -> 147 under terminal
        # metering, 288 -> 225 under RS, 190 -> 139 under SCM2; TN 21 -> 13).
        # One decisive manoeuvre beats two half ones that each have to be
        # re-evaluated on the next step. `BlueSkyMVP()` remains the cooperative
        # comparator and `MVPResolver()` the reduced single-ship baseline.
        self.tactical = tactical or (RightOfWayMVP() if self.sp.tactical_on
                                     else NullTactical())
        # FLOW: en-route speed metering, between strategic (ground, open-loop)
        # and tactical (pairs, seconds out). Default on, because absorbing a wait
        # between cruise and the min-power speed is strictly cheaper than holding
        # it -- see ArrivalFlowControl. Pass flow=NullFlow() to disable.
        self.flow = flow if flow is not None else (
            ArrivalFlowControl() if self.sp.flow_on else None)
        self.strategic.bind(self)
        self.tactical.bind(self)
        if self.flow is not None:
            self.flow.bind(self)

        # pluggable fleet dispatcher (finite fleet only). The repositioning flag
        # selects the anticipatory policy vs the static (no-reposition) default;
        # pass an explicit dispatcher to plug in a different one.
        if self.sp.fleet_size is None:
            self.dispatcher = None
        else:
            self.dispatcher = dispatcher or (
                AnticipatoryDispatcher(
                    horizon_s=self.sp.fleet_demand_horizon_s,
                    max_per_cycle=self.sp.fleet_reposition_max_per_cycle)
                if self.sp.fleet_repositioning else StaticDispatcher())
            self.dispatcher.bind(self)

        # holding-pattern geometry (a physically flown racetrack)
        self.hold_R = self.sp.hold_radius_m
        self.hold_Lg = self.sp.hold_leg_m
        self.hold_P = 2 * self.hold_Lg + 2 * math.pi * self.hold_R
        self.hold_v = self.pt.v_loiter * self.sp.hold_speed_frac
        # level-flight shaft power at climb speed -- excess over this drives the
        # physics-based rate of climb (see _climb_rate)
        self._p_climb_level = self.m.evaluate(self.m.ac.alt_cruise * 0.5,
                                              self.m.ac.v_climb, 0, 0, 0, PowerTable.SOC_REF)["p_shaft_used"]
        # route-aware charging: (p_climb, p_descent, p_cruise) for the leg-energy
        # estimate, so a dispatched airframe is charged to what its leg needs.
        self._leg_powers = (self.pt.p_climb, self.pt.p_descent,
                            self.pt.cruise(self.m.ac.v_cruise, 0.0))

        # nodes in a local ENU frame. `self.net` is a networks.Network when one was
        # supplied (so each vertiport gets ITS OWN capacity, and the region is
        # swappable: TN, NYC, ...); otherwise fall back to the built-in TN dict with
        # one shared OpsParams, which is the historical behaviour.
        self.nodes: Dict[str, Node] = {}
        self._pad_warned = set()
        if self.net is not None:
            self.lat0, self.lon0 = self.net.centroid()
            for vp in self.net:
                x, y = to_enu(vp.lat, vp.lon, self.lat0, self.lon0)
                # ops_for() folds the network default together with this vertiport's
                # overrides (pads/gates/chargers, SISO interlock)
                node_ops = self.ops if ops_override else self.net.ops_for(vp.code)
                # n_fato IS NOT MODELLED. A Node carries one `pad_free_at`
                # timestamp, so every vertiport serialises its pad movements
                # whatever the count says, and RationBySchedule's accept rate is
                # derived the same way (gates and chargers DO scale with their
                # n_fato is now HONOURED: VertiportSim keeps one next-free time
                # per FATO instead of a single scalar, so declaring 2 really does
                # give two parallel movement streams. The warning that used to
                # live here, saying the count was ignored, is gone with the cause.
                self.nodes[vp.code] = Node(vp.code, x, y, node_ops)
        else:
            lats = [d["lat"] for d in v2.TN_VERTIPORTS.values()]
            lons = [d["lon"] for d in v2.TN_VERTIPORTS.values()]
            self.lat0, self.lon0 = float(np.mean(lats)), float(np.mean(lons))
            for code, d in v2.TN_VERTIPORTS.items():
                x, y = to_enu(d["lat"], d["lon"], self.lat0, self.lon0)
                self.nodes[code] = Node(code, x, y, self.ops)

        # needs every node placed, so it runs here rather than with the rest of
        # the airspace derivation above
        self._build_terminal_procedures()

        self.flights: List[Flight] = []
        self.t = 0.0
        self.log: List[dict] = []
        # MEASURED separation violations: distinct aircraft pairs that were ACTUALLY
        # closer than the minima at some instant. `n_los` counts resolver FAILURES,
        # which is not the same thing -- a resolver that commands a manoeuvre still
        # counts as a success there even if the manoeuvre proves insufficient. Any
        # change that makes the resolver refuse less must be judged against THIS.
        self._rf_warned: set = set()   # route fixes already reported as too tight
        self._intrusions: set = set()
        # pair -> (closest lateral separation seen while co-altitude, x, y)
        self._min_sep: dict = {}
        self.events: List[dict] = []
        # FATO reservation audit (see _reserve_fato): every reservation ever
        # made, and the two overlap counts. Ordinary overlaps must stay zero.
        self.fato_history: List[dict] = []
        self.n_fato_priority_overlap = 0
        self.n_fato_ordinary_overlap = 0
        # landings with every gate already taken (only priority arrivals skip
        # the gate check). Counted in every run; under the terminal procedure
        # the gate counter is also allowed past n_gates so the overflow
        # aircraft does not free a gate it never had when it leaves.
        self.n_gate_overflow = 0
        self._conf: Dict[frozenset, int] = {}  # consecutive detections per pair
        self.slot_miss: List[float] = []      # metered merge: distance to the slot at the gate [m]
        self.tracks: List[dict] = []
        # Public incremental-run state.  A browser, notebook, or hardware-in-the-
        # loop harness can call start() once and advance() repeatedly without
        # reimplementing the simulator's release/propagation/logging sequence.
        self._started = False
        self._next_log_t = 0.0
        self._next_track_t = 0.0
        self._next_reposition_t = 0.0
        self._log_every_s = 60.0

    # ---- flight-level assignment -------------------------------------------
    def assign_fl(self, psi: float, dist_m: float = None,
                  base_m: float = None) -> int:
        """Hemispheric rule first, then a preference within the permitted levels.

        DIRECTION IS THE HARD RULE (eastbound even levels, westbound odd), as in
        conventional practice. What varies is how a level is chosen among those the
        direction permits:

          "balanced" (default) -- the LEAST-OCCUPIED permitted level, so traffic
              spreads vertically. Without this every same-direction flight stacked
              on the lowest level, n_fl did nothing and corridors were dense.
          "range" -- the level with the lowest estimated leg energy FOR THIS
              VEHICLE (see optimal_cruise_level), which is how altitude is assigned
              in conventional ATC: short sectors stay low, long ones climb. The
              crossover is computed from the vehicle's own power table rather than
              fitted, so a different airframe, battery or level structure moves it
              without any constant needing to change. On the Joby build the energy
              it buys is UNDER 1%, because the climb to a higher level costs most
              of what the thinner air returns. Its real effect is structural -- it
              sorts short-haul low and long-haul high -- and it trades away the
              vertical load balancing, so corridor density per level rises.
        """
        east = (-math.pi / 2) <= math.atan2(math.sin(psi), math.cos(psi)) < (math.pi / 2)
        cand = [i for i in range(self.sp.n_fl) if (i % 2 == 0) == east]
        if not cand:
            return 0
        if dist_m is not None and self.sp.fl_assignment in ("range", "capped"):
            best = self.optimal_cruise_level(dist_m, cand, base_m)
            if self.sp.fl_assignment == "range":
                return best
            # "capped": a short leg is never sent ABOVE the level its own energy
            # wants, but among the levels at or below that it still takes the
            # least busy one. Keeps the short-leg benefit without giving up the
            # vertical spreading that long-leg networks depend on.
            cand = [c for c in cand
                    if self.fl_alt(c, base_m) <= self.fl_alt(best, base_m) + 1e-6]
        air = (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT)
        occ = {c: 0 for c in cand}
        for g in self.flights:
            if g.phase in air and g.fl in occ:
                occ[g.fl] += 1
        return min(cand, key=lambda c: (occ[c], c))     # least busy, tie-break lowest

    def leg_energy_at_level(self, dist_m: float, fl: int,
                            base_m: float = None) -> float:
        """Estimated energy [J] to fly `dist_m` cruising at level `fl`.

        Climb to the level, cruise the remainder, descend to the deceleration gate
        -- all priced from THIS vehicle's own power table at the true altitudes.
        Used to choose a cruise level by range; the shared take-off, transition and
        arrival segments are omitted because they are identical across levels and
        cannot change the comparison."""
        ac, sp = self.m.ac, self.sp
        h = self.fl_alt(fl, base_m)
        h0 = sp.alt_transition_m
        t_cl = max(h - h0, 0.0) / max(ac.roc_wing, 1e-3)
        t_de = max(h - ac.alt_decel, 0.0) / max(ac.rod_wing, 1e-3)
        d_cl = ac.v_climb * t_cl
        d_de = ac.v_descent * t_de
        d_cr = max(dist_m - d_cl - d_de, 0.0)
        return (self.pt.climb(0.5 * (h + h0)) * t_cl
                + self.pt.descent(0.5 * (h + ac.alt_decel)) * t_de
                + self.pt.cruise(ac.v_cruise, 0.0, h) * d_cr / max(ac.v_cruise, 1e-3))

    def optimal_cruise_level(self, dist_m: float, cand, base_m: float = None) -> int:
        """The permitted level whose estimated leg energy is lowest, for THIS
        vehicle. No fitted crossover distance -- a different airframe, battery or
        level structure moves the answer on its own."""
        return min(cand,
                   key=lambda c: (self.leg_energy_at_level(dist_m, c, base_m), c))

    def fl_alt(self, fl: int, base_m: float = None) -> float:
        """Altitude of level `fl` above a tier base.

        Flight levels stack on top of whichever TIER the leg is flying, not on a
        single network-wide base. Tennessee publishes two: local spurs at 450 m,
        below the 2,200 ft airway floor, and trunk segments at 1500 m inside the
        Victor band. With one base the three levels came out 450/587/724 m and
        the trunk tier in the route file was never flown -- only drawn on the
        maps. With the tier base they come out 450/587/724 on the spurs and
        1500/1637/1774 on the trunk, both inside the 300-2000 m band, and the
        directional and load-balancing assignment still works the same way
        inside each tier."""
        return (self.sp.fl_base_m if base_m is None else base_m) \
            + fl * self.sp.fl_step_m

    def _soc_needed(self, dist_m: float, cruise_alt_m: float = None) -> float:
        """SoC a dispatched airframe should carry to fly a leg of `dist_m` and
        keep its reserve -- the route-aware charge target (see leg_soc_needed).
        Floored at the flat charge target, capped at a full pack.

        `cruise_alt_m` is the altitude the leg will actually climb to. It used
        to be hard-wired to `sp.fl_base_m`, which is right only on a
        single-tier network: on Tennessee a trunk flight climbing to 1637 m was
        dispatched with the charge for a 450 m leg, so it left under-fuelled
        for the climb it was about to make and the shortfall came back as an
        en-route energy diversion.
        """
        need = leg_soc_needed(dist_m, self._leg_powers, self.m.ac,
                              self.usable_j, self.reserve,
                              cruise_alt_m=(self.sp.fl_base_m
                                            if cruise_alt_m is None
                                            else cruise_alt_m))
        return min(1.0, max(self.ops.charge_target_soc, need))

    def _leg_cruise_alt(self, f: Flight) -> float:
        """Highest altitude this leg will hold [m].

        The charge target has to cover the climb the leg actually makes, and a
        path crossing tiers pays for the HIGHEST one it reaches whichever tier
        carries most of its distance.
        """
        base = self.sp.fl_base_m if f.fl_base_m is None else f.fl_base_m
        if f.wp_tier:
            base = max([t for _, t in f.wp_tier if t is not None] or [base])
        return self.fl_alt(f.fl, base)

    def _attach_route(self, f: Flight, on, dn) -> None:
        """Give a flight its path: the published route if the network has one for
        this O-D pair, otherwise the direct leg. Sets the first reference line,
        the total distance and the waypoint list."""
        f.wps, f.wp_i, f.route_names, f.seg_wp = [], 0, (), ()
        if self.net is not None and getattr(self.net, "routes", None):
            got = self.net.path_for(f.origin, f.dest)
            if got is not None:
                names, pts = got[1], got[0]
                xy = []
                for code in pts[1:]:                 # skip the origin itself
                    la, lo = self.net.point(code)
                    xy.append(to_enu(la, lo, self.lat0, self.lon0))
                if xy:
                    f.wps, f.route_names = xy, tuple(names)
                    f.fl_base_m = self._tier_base(names, pts)
                    f.v_cruise = self._leg_speed(names)
                    f.wp_tier = self._leg_tiers(pts, names,
                                                [(on.x, on.y)] + xy)
                    f.segs = self._build_path(f, [(on.x, on.y)] + xy)
                    f.seg_i = 0
                    f.dist_total = sum(
                        math.hypot(g[3] - g[1], g[4] - g[2]) if g[0] == "TF"
                        else g[3] * abs(g[5]) for g in f.segs)
                    tx, ty = xy[0]
                    f.psi = math.atan2(ty - on.y, tx - on.x)
                    f.route_psi = f.psi
                    return
        # no published route: the vehicle's own cruise speed, network default alt
        f.fl_base_m, f.wp_tier, f.v_cruise = None, (), None
        f.dist_total = math.hypot(dn.x - on.x, dn.y - on.y)
        f.psi = math.atan2(dn.y - on.y, dn.x - on.x)
        f.route_psi = f.psi

    def _leg_tiers(self, pts, names, xy=None) -> tuple:
        """Where each tier change falls along the path, as (fraction, tier).

        A path that crosses tiers should cross them in the air too. CHA-M54 is
        102 km of trunk and then 108 km of local spur; flown at one altitude,
        half of it is at the wrong one. Across the whole network 52 of 90 pairs
        span both tiers and 8.1% of all distance was being flown at a tier its
        own route does not publish, up to 48.6% on the worst pair.

        Positions are FRACTIONS of the path rather than waypoint indices. The
        obvious implementation keys on `wp_i`, which is wrong in a way that is
        easy to miss: `_sequence_waypoint` only runs when `_follow_path` returns
        nothing, so on any flight actually following the published RF path
        `wp_i` stays at 0 and the tier never changes. Distance flown is what
        both the arrival trigger and the top-of-descent already use.

        A leg no published route claims inherits the previous one, so there are
        no holes.
        """
        by_pair = {}
        for r in getattr(self.net, "routes", []):
            for a, b in zip(r.waypoints, r.waypoints[1:]):
                by_pair[(a, b)] = r.cruise_alt_m
                if getattr(r, "bidirectional", True):
                    by_pair[(b, a)] = r.cruise_alt_m
        if xy is None or len(xy) != len(pts):
            return ()
        tiers, lens, prev = [], [], None
        for k, (a, b) in enumerate(zip(pts, pts[1:])):
            t = by_pair.get((a, b), prev)
            tiers.append(t)
            prev = t
            lens.append(math.hypot(xy[k + 1][0] - xy[k][0], xy[k + 1][1] - xy[k][1]))
        total = sum(lens) or 1.0
        out, run = [], 0.0
        for t, L in zip(tiers, lens):
            run += L
            if out and out[-1][1] == t:          # merge consecutive equal tiers
                out[-1] = (run / total, t)
            else:
                out.append((run / total, t))
        return tuple(out)

    def _leg_speed(self, names) -> Optional[float]:
        """Cruise airspeed for this leg [m/s], from the routes it flies.

        One speed per leg, from the route carrying the most distance. Unlike
        altitude, which steps per segment because separation requires it,
        there is no reason to change speed at a junction and doing so costs
        energy for nothing. None when no route publishes one, which leaves the
        vehicle's own cruise speed in place.
        """
        if self.net is None:
            return None
        by = {r.name: r for r in getattr(self.net, "routes", [])}
        per = {}
        for nm in names:
            r = by.get(nm)
            if r is None or r.cruise_speed_kt is None:
                continue
            per[r.cruise_speed_kt] = (per.get(r.cruise_speed_kt, 0.0)
                                      + self.net.route_length_km(r.waypoints))
        if not per:
            return None
        return max(per, key=lambda k: (per[k], k)) * KT

    def _tier_base(self, names, pts) -> Optional[float]:
        """Which published tier this leg flies, by distance.

        A leg can span tiers -- MQY-DKX is three trunk segments and then the
        local KnoxSpur -- but the vertical plan carries ONE cruise altitude, so
        a leg has to pick. It takes the tier carrying the most of its distance
        rather than the highest tier it touches: on this airframe a 20 km leg
        flown at 1500 m costs +83%, so letting one short trunk segment drag a
        mostly-local leg up to the airway band would be the expensive mistake,
        and the climb and descent geometry already handles the ends.

        Returns None when the routes publish no altitude, which leaves the
        network default base in place.
        """
        if self.net is None:
            return None
        by_route = {r.name: r for r in getattr(self.net, "routes", [])}
        per_tier = {}
        for nm in names:
            r = by_route.get(nm)
            if r is None:
                continue
            d = self.net.route_length_km(r.waypoints)
            per_tier[r.cruise_alt_m] = per_tier.get(r.cruise_alt_m, 0.0) + d
        if not per_tier:
            return None
        base = max(per_tier, key=lambda k: (per_tier[k], k or 0.0))
        return base      # None here means "the network default", deliberately

    def turn_anticipation_m(self, f: Flight, theta: float, v: float = None) -> float:
        """How far before a fix a FLY-BY turn must begin [m].

            R = v^2 / (g tan phi_max)        turn radius at the bank limit
            d = R tan(theta/2)               distance from the fix to the tangent

        This is standard RNAV turn anticipation. A fly-by waypoint is turned
        BEFORE the fix so the arc is tangent to both legs and the aircraft never
        overflies it; a fly-OVER waypoint is overflown and then turned.

        RETURNS 0 FOR A SHARP TURN, which means fly-over. tan(theta/2) diverges as
        the course change approaches a reversal, so anticipating a 170 degree turn
        would begin it 11 radii -- about 9 km -- before the fix, cutting an
        enormous corner. Measured, that was WORSE than overflying: the maximum
        cross-track went from 1389 m to 2708 m. Real procedures do not fly-by a
        course reversal either; beyond roughly 120 degrees they are fly-over or a
        procedure turn. The anticipation is also capped at the corridor half-width
        so it can never cut outside the corridor it is meant to keep us inside.
        """
        if abs(theta) > FLY_BY_MAX_TURN:
            return 0.0
        v = f.v if v is None else v
        r = v * v / max(G0 * math.tan(self.m.ac.bank_max), 1e-6)
        d = r * math.tan(abs(theta) / 2.0)
        if self.net is not None and getattr(self.net, "corridor", None):
            d = min(d, 4.0 * self.net.corridor.half_width_m)
        return d

    def turn_speed_limit(self, f: Flight, theta: float, half_width_m: float) -> float:
        """Speed at which a fly-by turn still fits inside the corridor [m/s].

        Turn anticipation alone is not always enough: a sharp fix needs a radius
        the corridor cannot contain whatever the aircraft does, and then the only
        remaining lever is speed -- which is what a flight management system does
        when a turn is too tight for the planned speed. The containment condition
        for a tangent arc is R(1 - cos(theta/2)) <= half_width.
        """
        h = max(1.0 - math.cos(min(abs(theta), math.radians(170.0)) / 2.0), 1e-6)
        r_max = half_width_m / h
        return math.sqrt(max(r_max * G0 * math.tan(self.m.ac.bank_max), 1.0))

    def _build_path(self, f: Flight, pts_xy) -> list:
        """Turn a waypoint polyline into TF legs joined by RF arcs.

        For each intermediate fix the arc radius is chosen to be flyable at cruise
        AND contained by the corridor: R >= v^2/(g tan phi_max), and
        R(1 - cos(theta/2)) <= half_width - lane_offset. A route may override it
        per fix. If the two bounds cross -- a turn too sharp for the corridor at
        any flyable radius -- the flyable minimum wins and the arc is logged as
        non-containable rather than silently clipped.
        """
        ac = self.m.ac
        v_cr = f.v_cruise or ac.v_cruise          # this leg's cruise speed
        r_min = v_cr ** 2 / max(G0 * math.tan(ac.bank_max), 1e-6)
        corr = getattr(self.net, "corridor", None) if self.net else None
        room = (corr.half_width_m - 0.5 * corr.track_separation_m) if corr else 1e9
        segs, seg_wp, cur = [], [], pts_xy[0]
        for i in range(1, len(pts_xy) - 1):
            a, b, c = cur, pts_xy[i], pts_xy[i + 1]
            psi_in = math.atan2(b[1] - a[1], b[0] - a[0])
            psi_out = math.atan2(c[1] - b[1], c[0] - b[0])
            theta = math.atan2(math.sin(psi_out - psi_in), math.cos(psi_out - psi_in))
            if abs(theta) < math.radians(3.0):
                continue                               # effectively straight
            dev = max(1.0 - math.cos(abs(theta) / 2.0), 1e-6)
            r = r_min if room / dev < r_min else min(max(r_min, 0.0), room / dev)
            tangent = r * math.tan(min(abs(theta), math.radians(170.0)) / 2.0)
            # do not eat more than half of either adjacent leg
            tangent = min(tangent, 0.45 * math.hypot(b[0] - a[0], b[1] - a[1]),
                          0.45 * math.hypot(c[0] - b[0], c[1] - b[1]))
            r = tangent / max(math.tan(abs(theta) / 2.0), 1e-6)
            t_in = (b[0] - tangent * math.cos(psi_in), b[1] - tangent * math.sin(psi_in))
            t_out = (b[0] + tangent * math.cos(psi_out), b[1] + tangent * math.sin(psi_out))
            sign = 1.0 if theta > 0 else -1.0          # left turn positive
            cx = t_in[0] - sign * r * math.sin(psi_in)
            cy = t_in[1] + sign * r * math.cos(psi_in)
            beta0 = math.atan2(t_in[1] - cy, t_in[0] - cx)   # where the arc starts
            # DESIGN SPEED for the arc. The route fixes the radius; the aircraft
            # flies it at whatever speed keeps the bank at the comfort target,
            # v = sqrt(R g tan phi), never above cruise. This is why a turn is
            # flown slowly and level and then accelerated out of, rather than
            # carved at cruise speed -- the published radius comes first.
            v_arc = min(v_cr,
                        math.sqrt(max(r * G0 * math.tan(RF_DESIGN_BANK), 1.0)))
            # FEASIBILITY, judged at the speed the arc is actually flown.
            #
            # An earlier version compared the radius against the minimum flyable
            # at CRUISE speed and warned whenever it fell short. That is the
            # wrong comparison, because the aircraft does not fly the arc at
            # cruise: it decelerates into it and holds v_arc. On the Battery arc
            # around the southern tip of Manhattan the old test demanded the
            # fixes be moved 2.6 km apart and reported 37 degrees of bank, while
            # the flight as flown peaked at 24.1 degrees against a 25 degree
            # limit. Moving fixes that follow a real shoreline to satisfy that
            # would have made the route less realistic, not more.
            #
            # What does have to hold, and is checked here:
            #   bank at v_arc is within the limit, and
            #   the deceleration from cruise to v_arc fits in the run-in leg,
            #     otherwise the arc is entered fast and banks past the limit.
            bank_arc = math.degrees(math.atan(v_arc ** 2 / max(G0 * r, 1e-6)))
            d_decel = (max(v_cr ** 2 - v_arc ** 2, 0.0)
                       / max(2.0 * ac.accel_transition, 1e-6))
            run_in = math.hypot(t_in[0] - cur[0], t_in[1] - cur[1])
            why = []
            if bank_arc > math.degrees(ac.bank_max) + 0.5:
                why.append(f"needs {bank_arc:.0f} deg of bank at its "
                           f"{v_arc:.0f} m/s design speed, limit "
                           f"{math.degrees(ac.bank_max):.0f}")
            if d_decel > run_in:
                why.append(f"needs {d_decel/1000:.1f} km to slow from "
                           f"{v_cr:.0f} to {v_arc:.0f} m/s but the leg "
                           f"into it is only {run_in/1000:.1f} km")
            v_floor = self.sp.v_min_frac_stall * ac.v_stall
            if v_arc < v_floor:
                why.append(f"design speed {v_arc:.0f} m/s is below the "
                           f"{self.sp.v_min_frac_stall:.2f}x stall floor "
                           f"({v_floor:.0f} m/s)")
            if why:
                key = (f.origin, f.dest, i)
                if key not in self._rf_warned:
                    self._rf_warned.add(key)
                    print(f"!! {f.origin}->{f.dest} fix {i}: "
                          f"{math.degrees(abs(theta)):.0f} degree turn, R={r:.0f} m "
                          f"-- " + "; ".join(why))
            segs.append(("TF", cur[0], cur[1], t_in[0], t_in[1], v_cr))
            segs.append(("RF", cx, cy, r, beta0, sign * abs(theta), sign, v_arc))
            # pts_xy is [origin] + wps, so pts_xy[i] is wps[i - 1]: both the
            # run-in and the arc are flying AT that waypoint.
            seg_wp.extend([i - 1, i - 1])
            cur = t_out
        segs.append(("TF", cur[0], cur[1], pts_xy[-1][0], pts_xy[-1][1], v_cr))
        seg_wp.append(len(pts_xy) - 2)          # the run-in to the destination
        f.seg_wp = tuple(seg_wp)
        return segs

    def _follow_path(self, f: Flight):
        """Guidance reference for the active ARINC-424 segment.

        Returns (psi_ref, v_cmd) or None when the flight has no path. On a TF leg
        the reference is the straight line, as before. On an RF arc it is the
        TANGENT at the aircraft's angular position, corrected toward the published
        radius -- so the aircraft flies the arc the route specifies rather than an
        arc its controller happens to produce."""
        if not f.segs or f.seg_i >= len(f.segs):
            return None
        sp = self.sp
        if f.seg_wp and f.seg_i < len(f.seg_wp):
            f.wp_i = f.seg_wp[f.seg_i]       # keep wp_i meaningful; see Flight
        sg = f.segs[f.seg_i]
        if sg[0] == "TF":
            _, x0, y0, x1, y1, vcmd = sg
            psi_leg = math.atan2(y1 - y0, x1 - x0)
            f.route_ox, f.route_oy, f.route_psi = x0, y0, psi_leg
            along = (x1 - f.x) * math.cos(psi_leg) + (y1 - f.y) * math.sin(psi_leg)
            if along <= 0.0 and f.seg_i < len(f.segs) - 1:
                f.seg_i += 1
                return self._follow_path(f)
            # DECELERATE BEFORE THE TURN, not in it. Slowing only once the arc is
            # active meant the aircraft entered at 71.6 m/s against a 65.9 m/s
            # design speed and held 25 degrees of bank -- the operating limit --
            # instead of the 20 it was designed for. Start braking one
            # deceleration-distance out, as an aircraft actually would.
            nxt = f.segs[f.seg_i + 1] if f.seg_i + 1 < len(f.segs) else None
            if nxt is not None and nxt[0] == "RF":
                v_arc = nxt[7]
                if v_arc < vcmd:
                    d_brake = ((f.v ** 2 - v_arc ** 2)
                               / (2.0 * max(self.m.ac.accel_transition, 1e-3)))
                    if along <= d_brake * 1.15:
                        return psi_leg, v_arc
            return psi_leg, vcmd
        _, cx, cy, r, beta0, sweep, sign, v_arc = sg
        beta = math.atan2(f.y - cy, f.x - cx)
        swept = math.atan2(math.sin(beta - beta0), math.cos(beta - beta0))
        if sign > 0 and swept < -1e-3:
            swept += 2 * math.pi
        if sign < 0 and swept > 1e-3:
            swept -= 2 * math.pi
        if abs(swept) >= abs(sweep) - 1e-3:
            if f.seg_i < len(f.segs) - 1:
                f.seg_i += 1
                return self._follow_path(f)
        # tangent, plus a correction toward the published radius
        radial = math.hypot(f.x - cx, f.y - cy)
        err = radial - r                      # positive = outside the arc
        psi_ref = (beta + sign * math.pi / 2
                   + sign * math.atan2(err, max(sp.lateral_lookahead_m, 1.0)))
        f.route_psi = beta + sign * math.pi / 2
        f.route_ox, f.route_oy = f.x, f.y     # cross-track is radial here
        return psi_ref, v_arc

    def _sequence_waypoint(self, f: Flight) -> None:
        """FLY-BY sequencing: switch to the next leg at the turn-anticipation
        distance before the fix, so the bank-limited turn is tangent to both legs
        instead of overshooting past the fix."""
        if not f.wps or f.wp_i >= len(f.wps) - 1:
            return
        tx, ty = f.wps[f.wp_i]
        nx, ny = f.wps[f.wp_i + 1]
        nxt_psi = math.atan2(ny - ty, nx - tx)
        theta = math.atan2(math.sin(nxt_psi - f.route_psi),
                           math.cos(nxt_psi - f.route_psi))
        remaining = ((tx - f.x) * math.cos(f.route_psi)
                     + (ty - f.y) * math.sin(f.route_psi))
        if remaining > self.turn_anticipation_m(f, theta):
            return
        f.wp_i += 1
        f.route_ox, f.route_oy = tx, ty
        f.route_psi = nxt_psi
        self._event("waypoint", f, wp=f.wp_i, route="+".join(f.route_names),
                    turn_deg=math.degrees(theta))

    def _turn_speed_cap(self, f: Flight):
        """Speed cap while approaching a fix whose turn will not fit the corridor,
        or None when no cap is needed. Applied only inside the distance the turn
        itself needs, so the aircraft does not fly the whole leg slowly."""
        if self.net is None or not getattr(self.net, "corridor", None):
            return None
        tx, ty = f.wps[f.wp_i]
        nx, ny = f.wps[f.wp_i + 1]
        nxt_psi = math.atan2(ny - ty, nx - tx)
        theta = math.atan2(math.sin(nxt_psi - f.route_psi),
                           math.cos(nxt_psi - f.route_psi))
        if abs(theta) < math.radians(10.0):
            return None
        half = self.net.corridor.half_width_m
        vlim = self.turn_speed_limit(f, theta, half)
        if vlim >= self.m.ac.v_cruise:
            return None
        d = math.hypot(tx - f.x, ty - f.y)
        # start decelerating a couple of anticipation distances out
        if d > 3.0 * self.turn_anticipation_m(f, theta, vlim):
            return None
        return vlim

    def _ground_speed(self, f: Flight) -> float:
        """Ground speed along this flight's current course, given wind."""
        return self._gs_on_course(f.v, f.psi, f.z)

    def _airspeed_for_gs(self, gs: float, course: float, z: float) -> float:
        """Airspeed needed to make good `gs` along `course`, given the wind.

        The inverse of _gs_on_course, and what a speed-control law needs:
        metering is posed over the ground but commanded in the air."""
        sp = self.sp
        if sp.wind is None:
            return gs + sp.headwind_margin_ms
        wx, wy = sp.wind.vector(z)
        v = wind_airspeed_for_gs(gs, course, wx, wy)
        return v if v > 0.0 else self.vp["v_loiter"]

    def _gs_on_course(self, v: float, course: float, z: float) -> float:
        """Ground speed for an arbitrary airspeed/course/height.

        Factored out of _ground_speed so the holding-endurance calculation can
        march a whole pattern through exactly the same wind treatment the
        propagation uses -- including the scalar margin, which is heading-blind
        by construction and so applies to every course alike."""
        sp = self.sp
        if sp.wind is None:
            return max(v - sp.headwind_margin_ms, 0.1)
        wx, wy = sp.wind.vector(z)
        return wind_ground_speed(v, course, wx, wy)

    # ---- what a hold costs, and how long one can last ----------------------
    def hold_power_w(self, z: float = None, n: int = 180) -> float:
        """Time-averaged shaft power for one lap of the holding pattern [W].

        This is the exchange rate between a state of charge and MINUTES OF
        HOLDING, which is the unit the arrival problem is actually posed in.

        Averaged over the lap weighted by TIME, not distance. The aircraft banks
        hardest downwind, which is exactly where it spends the least time, so a
        distance average overstates the wind penalty substantially."""
        z = self._hold_alt(0) if z is None else z
        sp = self.sp
        if sp.wind is None:
            key = (round(z, 1), round(sp.headwind_margin_ms, 2))
        else:
            wx, wy = sp.wind.vector(z)
            key = (round(z, 1), round(wx, 2), round(wy, 2))
        hit = self._hold_p_cache.get(key)
        if hit is not None:
            return hit
        V, R, P = self.hold_v, self.hold_R, self.hold_P
        e = tt = 0.0
        for i in range(n):
            _, _, tang, on_turn = self._racetrack(P * i / n)
            gs = self._gs_on_course(V, tang, z)
            bank = (min(math.atan(gs * gs / (G0 * R)), self.m.ac.bank_max)
                    if on_turn else 0.0)
            dt_i = (P / n) / gs
            e += self.pt.loiter(bank, z) * dt_i
            tt += dt_i
        p = e / max(tt, 1e-9)
        self._hold_p_cache[key] = p
        return p

    def hold_endurance_s(self, soc: float, z: float = None,
                         to_floor: bool = False) -> float:
        """How long an aircraft at this SoC could hold [s].

        To the RESERVE line by default, which is the operationally meaningful
        number: holding stops there and the aircraft takes a priority landing.
        `to_floor` instead gives the absolute limit, which is only reachable by
        spending the diversion reserve."""
        floor = self.m.bat.soc_floor if to_floor else self.reserve
        return (max(soc - floor, 0.0) * self.usable_j
                / max(self.hold_power_w(z), 1.0))

    def hold_left_s(self, f: Flight) -> float:
        """Holding still available to this flight before the reserve line [s]."""
        return self.hold_endurance_s(f.soc, f.z if f.z > 1.0 else None)

    # ---- conflict detection -------------------------------------------------
    def detect(self, air: List[Flight]) -> List[Tuple[int, int, float, float]]:
        """Vectorised closest-point-of-approach over all airborne pairs.

        Returns (i, j, t_cpa, d_cpa) for pairs projected to violate separation
        within the lookahead. Straight-line extrapolation, which is the standard
        assumption for short horizons.
        """
        n = len(air)
        if n < 2:
            return []
        P = np.array([[f.x, f.y] for f in air])
        Z = np.array([f.z for f in air])
        # GROUND velocity: aircraft close on each other over the ground. With a
        # wind realisation this is not v*(cos,sin) -- two aircraft on reciprocal
        # tracks have different ground speeds, which changes the closest point of
        # approach and therefore which conflicts are detected at all. Computed
        # here rather than read from Flight.gs, which only the en-route propagation
        # refreshes and so would be stale for anything holding or on approach.
        V = np.array([[self._ground_speed(f) * math.cos(f.psi),
                       self._ground_speed(f) * math.sin(f.psi)] for f in air])

        dP = P[:, None, :] - P[None, :, :]
        dV = V[:, None, :] - V[None, :, :]
        dZ = np.abs(Z[:, None] - Z[None, :])            # separation RIGHT NOW
        # VERTICAL CLOSURE. dcpa below projects the horizontal geometry forward,
        # but the vertical test used dZ as it stands -- so a departure climbing at
        # 5 m/s into an arrival descending at 5 m/s was declared separated right up
        # to the moment it was not, and no resolution was ever commanded. It is why
        # 25 of 36 intrusions on the one-level configuration were pairs the resolver
        # had classified "vertical", at a median 120 m apart against a 137 m
        # minimum with only 340 m of lateral margin that nobody had built.
        #
        # Project it the same way: both aircraft hold their achieved vertical rate
        # to the horizontal CPA. Straight-line in the vertical exactly as the
        # horizontal is straight-line, which is the standard assumption and the one
        # the lookahead is sized for.
        W = np.array([f.vs_now for f in air])
        dW = W[:, None] - W[None, :]
        dz_signed = Z[:, None] - Z[None, :]

        vv = np.einsum("ijk,ijk->ij", dV, dV)
        pv = np.einsum("ijk,ijk->ij", dP, dV)
        with np.errstate(divide="ignore", invalid="ignore"):
            tcpa = np.where(vv > 1e-9, -pv / vv, 0.0)
        tcpa = np.clip(tcpa, 0.0, self.sp.lookahead_s)
        Pc = dP + dV * tcpa[:, :, None]
        dcpa = np.sqrt(np.einsum("ijk,ijk->ij", Pc, Pc))
        dnow = np.sqrt(np.einsum("ijk,ijk->ij", dP, dP))   # separation RIGHT NOW
        dZ_cpa = np.abs(dz_signed + dW * tcpa)             # vertical AT that CPA

        iu = np.triu_indices(n, 1)
        out = []
        near = 3.0 * self.sp.sep_lateral_m      # "came close" band, for the
        #   separation distribution: intrusions alone are too rare to plot, but
        #   how close co-altitude traffic actually got is a continuous measure of
        #   how hard the separation standard is working.
        for i, j in zip(*iu):
            if dZ[i, j] < self.sp.sep_vertical_m and dnow[i, j] < near:
                key = frozenset((air[i].fid, air[j].fid))
                prev = self._min_sep.get(key)
                if prev is None or dnow[i, j] < prev[0]:
                    self._min_sep[key] = (float(dnow[i, j]), air[i].x, air[i].y)
            # measured intrusion: both minima breached at this instant
            if dnow[i, j] < self.sp.sep_lateral_m and dZ[i, j] < self.sp.sep_vertical_m:
                key = frozenset((air[i].fid, air[j].fid))
                # record each intruding pair ONCE, where and in what phase it began,
                # so intrusions can be attributed to a vertiport and to holding vs
                # climb-out vs approach. The set alone carries no position.
                if key not in self._intrusions:
                    geom = (self.tactical.classify(air[i], air[j])
                            if hasattr(self.tactical, "classify") else None)
                    self._event("intrusion", air[i], other=air[j].fid,
                                sep_m=float(dnow[i, j]), sep_z_m=float(dZ[i, j]),
                                geometry=geom,
                                phase_a=air[i].phase.value, phase_b=air[j].phase.value)
                self._intrusions.add(key)
            # Conflict = both minima breached AT the projected closest approach.
            # The intrusion record above stays on the instantaneous separation,
            # which is the measurement of an actual violation; this is the
            # prediction that drives resolution, and the two are not the same test.
            if (dcpa[i, j] < self.sp.sep_lateral_m * self.sp.detect_margin
                    and dZ_cpa[i, j] < self.sp.sep_vertical_m):
                out.append((i, j, float(tcpa[i, j]), float(dcpa[i, j])))
        return out

    # ---- tactical resolution -------------------------------------------------
    # ---- FATO slots -------------------------------------------------------
    # The ICNS slot (`fato_slot_s`, 150 s) is what a movement occupies, NOT the
    # old fato_arrival_s + fato_separation_s (105 s). Those two are kept only for
    # configs written against them; the slot is the operational number, sized so
    # one aircraft's approach uncertainty does not cascade into the next.
    def _fato_slot(self, node) -> float:
        return getattr(node.ops, "fato_slot_s",
                       node.ops.fato_arrival_s + node.ops.fato_separation_s)

    # ---- FATO reservation lifecycle ------------------------------------------
    # The rules, in one place (docs/ASSUMPTIONS.md, "FATO reservation lifecycle"):
    #
    #   R1  DEPARTURE. Released only when a pad is free (can_depart). It reserves
    #       that pad for [takeoff, takeoff + slot]: the slot is the WHOLE
    #       departure occupancy.
    #   R2  ORDINARY ARRIVAL. Cleared onto final only when a pad is free
    #       (can_land). It reserves that pad from approach start with an OPEN end:
    #       the pad stays committed to it however long the approach takes, and
    #       no estimate of the approach time is involved.
    #   R3  TOUCHDOWN closes the arrival's OWN reservation at touchdown + slot:
    #       for an arrival the slot is the occupancy AFTER touchdown (landing
    #       roll-out, hover-taxi clear of the pad). Total arrival occupancy is
    #       therefore approach time + slot. Touchdown never reads or writes any
    #       other reservation.
    #   R4  PRIORITY ARRIVAL (reserve reached en route, or holding exhausted)
    #       skips can_land and is NOT delayed for a pad. It takes the pad that
    #       frees earliest; if that pad is still reserved, the two reservations
    #       overlap, and the overlap is counted (n_fato_priority_overlap) rather
    #       than hidden. This is a stated model limitation.
    #   R5  An aircraft removed during its approach (battery floor) releases its
    #       reservation at the moment of removal.
    #
    # Invariant (tested): reservations on one pad never overlap unless one of
    # them is a priority arrival; a reservation is only ever modified by the
    # flight that holds it.
    def _fato_pads(self, node) -> None:
        n = max(node.ops.n_fato, 1)
        if len(node.fato_free_at) != n:
            node.fato_free_at = [0.0] * n
        if len(node.fato_res) != n:
            node.fato_res = [[] for _ in range(n)]

    def _fato_refresh(self, node, i: int) -> None:
        """Pad i is free at the end of its latest reservation (never, while one
        is still open). Reservations that have ended are dropped from the
        active list; the full record stays in self.fato_history."""
        act = [r for r in node.fato_res[i] if r["end"] is None or r["end"] > self.t]
        node.fato_res[i] = act
        ends = [math.inf if r["end"] is None else r["end"] for r in act]
        node.fato_free_at[i] = max(ends) if ends else min(node.fato_free_at[i], self.t)

    def _fato_free(self, node) -> bool:
        self._fato_pads(node)
        return min(node.fato_free_at) <= self.t

    def _reserve_fato(self, node, f: Flight, kind: str, priority: bool = False) -> dict:
        """R1 (kind='dep') or R2/R4 (kind='arr'). Returns the reservation."""
        self._fato_pads(node)
        i = min(range(len(node.fato_free_at)), key=lambda k: node.fato_free_at[k])
        overlap = node.fato_free_at[i] > self.t
        if overlap:
            if priority:
                self.n_fato_priority_overlap += 1
            else:                                 # R1/R2 are only cleared onto a free pad
                self.n_fato_ordinary_overlap += 1
        rec = dict(node=node.code, pad=i, fid=f.fid, kind=kind, priority=priority,
                   start=self.t, end=(self.t + self._fato_slot(node)) if kind == "dep" else None,
                   overlap=overlap)
        node.fato_res[i].append(rec)
        self.fato_history.append(rec)
        self._fato_refresh(node, i)
        return rec

    def _close_fato(self, f: Flight, node: Node, at_touchdown: bool) -> None:
        """R3 (touchdown) or R5 (removed on approach). Closes ONLY f's own
        reservation."""
        rec = f.fato_rec
        f.fato_rec = None
        if rec is None:
            return
        rec["end"] = self.t + (self._fato_slot(node) if at_touchdown else 0.0)
        self._fato_refresh(self.nodes[rec["node"]], rec["pad"])

    def _event(self, kind: str, f: Flight, **extra):
        """Append an event stamped with the aircraft's position, so downstream
        tools can place conflicts/LoS/diversions in space without re-deriving."""
        self.events.append(dict(t=self.t, kind=kind, fid=f.fid,
                                x=f.x, y=f.y, z=f.z,
                                # stamp the phase on EVERY event. Without it only
                                # `intrusion` carried phase (as phase_a/phase_b) and
                                # anything grouping other event kinds by phase got a
                                # NaN column that silently bucketed to "other".
                                phase=f.phase.value, **extra))

    def resolve(self, f: Flight, other: Flight, t_cpa: float, d_cpa: float):
        """Delegate the manoeuvre decision to the pluggable tactical resolver,
        then admit it only if it is BOTH kinematically reachable AND energy
        feasible. The resolver decides direction and magnitude of the lateral
        offset; the sim owns the battery-coupled admissibility that an
        airspace-only planner cannot see."""
        # velocity-vector resolvers (BlueSkyMVP) command an absolute track+speed;
        # the reduced lateral resolver commands a cross-track offset. Both go
        # through the same kinematic and energy admissibility gates.
        if hasattr(self.tactical, "command_v"):
            return self._resolve_velocity(f, other, t_cpa, d_cpa)
        delta = self.tactical.command(f, other, t_cpa, d_cpa)
        if delta is None:
            f.los_events += 1
            self._event("los_no_tactical", f, other=other.fid)
            return
        need = abs(delta)
        t_avail = max(t_cpa, 10.0)
        dist_left = max(f.dist_total - f.dist_done, 0.0)

        # (a) KINEMATIC admissibility -- table lookup [see ResolutionTable]
        bank = self.rt.min_bank_for(need, t_avail)
        if bank is None:
            f.los_events += 1
            self._event("los_kinematic", f, other=other.fid, need=need, t_avail=t_avail, soc=f.soc)
            return

        # (b) ENERGY admissibility -- manoeuvre cost plus completing the leg,
        #     both measured against the reserve floor.
        p_turn = self.pt.cruise(f.v, bank, f.z)
        p_str = self.pt.cruise(f.v, 0.0, f.z)
        e_excess = (p_turn - p_str) * t_avail
        soc_after = f.soc - e_excess / self.usable_j - self._finish_soc(f, dist_left)
        if soc_after < self.reserve:
            if self.sp.energy_aware_tactical:
                f.los_events += 1
                self._event("los_energy", f, other=other.fid, need=need, t_avail=t_avail,
                            soc=f.soc, soc_after=soc_after)
                return
            self._event("resolution_below_reserve", f, other=other.fid, soc=f.soc,
                        soc_after=soc_after)

        f.offset_cmd += delta
        f.manoeuvre_energy_j += e_excess
        f.n_resolutions += 1
        self._event("resolved", f, rtype="lateral-offset", offset=need,
                    bank=math.degrees(bank), e_excess_wh=e_excess / 3600.0)


    def _finish_soc(self, f: Flight, dist_left: float) -> float:
        """SoC the flight still needs to finish its leg, for the maneuver
        reserve check.

        The planned leg energy -- the measured unimpeded value that also sets
        the departure charge (load_leg_energy) -- minus the leg energy already
        flown, not counting holding or earlier maneuvers (neither is progress
        along the leg). Never less than level flight over the remaining
        distance at the leg's cruise speed, which is also the estimate when the
        table has no entry or the flight is diverting.

        FIXED 2026-12-03. The check used to price the rest of the leg as level
        flight at the INSTANTANEOUS airspeed, p(v) * dist_left / v. During
        lift-off and transition that airspeed is 0-42 m/s (cruise 58 m/s), so
        every check made in the climb overpriced the leg -- 0.64-0.68 of usable
        charge against 0.49-0.55 actually flown, and ~1e5 at v = 0 on the pad --
        and refused resolutions on aircraft charged to 82-92%. A pro-rata share
        of the table by distance was tried and rejected: the climb spends its
        energy first, so pro rata overprices the remainder in cruise by about
        the 5-point planning margin and still refused at the floor. Measured on
        tn_vhatt_routed, 90/h, seed 12 (docs/PAPER_SCITECH_RESULTS.md).
        """
        v = f.v_cruise or self.m.ac.v_cruise
        level = self.pt.cruise(v, 0.0, f.z) * dist_left / v / self.usable_j
        tab = self._leg_tab
        if tab is not None and not f.diverting:
            need = tab["soc"].get((f.origin, f.dest0 or f.dest))
            if need is not None:
                flown = (f.energy_j - f.hold_energy_j - f.manoeuvre_energy_j) / self.usable_j
                return max(need - flown, level)
        return level

    def _resolve_velocity(self, f: Flight, other: Flight, t_cpa: float,
                          d_cpa: float, dv=None):
        """Admit a BlueSky-style (track, speed) command, gated exactly like the
        lateral one: the turn must be flyable, and the aircraft must be able to
        AFFORD the manoeuvre plus the rest of the leg against its reserve floor."""
        # `dv` given -> it is the SUM over every intruder (see _step); otherwise
        # fall back to the single-intruder command.
        cmd = (self.tactical.apply_dv(f, dv) if dv is not None
               else self.tactical.command_v(f, other, t_cpa, d_cpa))
        if cmd is None:
            f.los_events += 1
            self._event("los_no_tactical", f, other=other.fid)
            return
        ac = self.m.ac
        new_psi, new_v, new_vs = cmd
        # vertical resolution is bounded by the airframe's own climb/descent rates
        new_vs = max(-ac.rod_wing, min(ac.roc_wing, new_vs))
        v_lo = self.sp.v_min_frac_stall * ac.v_stall
        v_hi = self.sp.v_max_frac_cruise * ac.v_cruise
        new_v = min(max(new_v, v_lo), v_hi)
        t_avail = max(t_cpa, 10.0)
        dpsi = math.atan2(math.sin(new_psi - f.psi), math.cos(new_psi - f.psi))

        # (a) KINEMATIC -- the heading change must be flyable within t_avail at a
        #     bank the aircraft actually has. (The lateral path uses the offset
        #     reachability table; here the command is a turn rate directly.)
        omega = abs(dpsi) / t_avail
        bank = math.atan(new_v * omega / G0)
        if bank > ac.bank_max:
            # SATURATE, DO NOT REFUSE. MVP's magnitude divides by time-to-CPA, so a
            # late conflict demands an unflyable turn (measured: median 79 deg, up to
            # 147 deg, needing 46 deg of bank against a 35 deg limit, in 88% of cases).
            # Rejecting outright threw away the partial turn the aircraft COULD fly.
            # BlueSky never refuses either -- it caps the command (`newgscapped`,
            # `vscapped`) and lets the aircraft turn at its own rate limit.
            bank = ac.bank_max
            omega_max = G0 * math.tan(bank) / max(new_v, 1e-3)
            dpsi = math.copysign(omega_max * t_avail, dpsi)
            new_psi = f.psi + dpsi
            self._event("resolution_saturated", f, other=other.fid,
                        dpsi_deg=math.degrees(dpsi), t_avail=t_avail)

        # (b) ENERGY -- cost of turning AND of flying the remainder at the new speed,
        #     both against the reserve. A speed change is priced here, which the
        #     lateral resolver never had to do.
        dist_left = max(f.dist_total - f.dist_done, 0.0)
        p_str = self.pt.cruise(f.v, 0.0, f.z)
        # a climb command is priced at climb power; a descent is free (or better)
        p_vert = max(self.pt.climb(f.z) - self.pt.cruise(f.v, 0.0, f.z), 0.0) * (
            abs(new_vs) / max(ac.roc_wing, 1e-3) if new_vs > 0 else 0.0)

        fin = self._finish_soc(f, dist_left)      # rest of the leg, as SoC

        def cost(v_try):
            p_t = self.pt.cruise(v_try, bank, f.z) + p_vert
            e_x = (p_t - p_str) * t_avail
            return e_x, f.soc - e_x / self.usable_j - fin

        e_excess, soc_after = cost(new_v)
        if soc_after < self.reserve and not self.sp.energy_aware_tactical:
            # energy-blind ablation: fly the full command anyway, and record that
            # it was flown into the reserve
            self._event("resolution_below_reserve", f, other=other.fid, soc=f.soc,
                        soc_after=soc_after)
        elif soc_after < self.reserve:
            # ENERGY FALLBACK -- BlueSky's HDG-only mode. The speed component is the
            # expensive half (power goes roughly as v^3, and the command speeds up
            # 56% of the time), so when the full velocity change is unaffordable,
            # retry the SAME heading at the CURRENT speed rather than giving up.
            # Without this, long-leg/thin-margin cases refuse manoeuvres they could
            # partly have flown: measured on TN at a 20 min reserve, energy-infeasible
            # conflicts rose 4.17 -> 14.50 against the reduced lateral resolver.
            new_v = f.v
            e_excess, soc_after = cost(new_v)
            if soc_after < self.reserve:
                f.los_events += 1
                self._event("los_energy", f, other=other.fid, dpsi_deg=math.degrees(dpsi),
                            t_avail=t_avail, soc=f.soc, soc_after=soc_after)
                return
            self._event("resolution_downgraded_hdg_only", f, soc=f.soc)

        f.res_track, f.res_speed = new_psi, new_v
        f.res_vs = new_vs
        f.manoeuvre_energy_j += max(e_excess, 0.0)
        f.n_resolutions += 1
        self._event("resolved", f, rtype="velocity-vector",
                    dpsi_deg=math.degrees(dpsi),
                    dv_ms=new_v - f.v, bank=math.degrees(bank),
                    e_excess_wh=max(e_excess, 0.0) / 3600.0)

    # ---- vertiport coupling ---------------------------------------------------
    def can_land(self, node: Node, d_from: float = None) -> bool:
        o = self.ops
        if self.sp.terminal_procedure and node.priority_wait:
            return False                         # a priority arrival is next
        if self.sp.terminal_procedure:
            # PARALLEL FATOS BUY CONCURRENCY, NOT INDEPENDENCE. n_fato aircraft may
            # be established on the approach at once -- that is what the second pad
            # is for -- but they share ONE final approach course, because FATOs at a
            # vertiport are metres apart and a 600 m lateral minimum cannot be met
            # between two tracks that land on them. So the pads run in parallel and
            # the approach runs in trail, which is the honest reading of a
            # two-FATO vertiport and is why real single-runway capacity is set by
            # the approach rather than by the number of exits.
            if not self._approach_spacing_ok(node, d_from):
                return False
            # No movement headway for arrivals (removed 2026-12-04): under the
            # procedure departures leave on the far side and below the hold,
            # and the pad interlock in can_depart covers the one shared volume.
        if not self._fato_free(node):
            return False
        if node.gates_used >= o.n_gates:
            return False
        if o.max_resident_aircraft is not None and node.resident >= o.max_resident_aircraft:
            return False
        return True

    def _build_terminal_procedures(self) -> None:
        """Give every vertiport ONE arrival path: an IAF and a final approach course.

        WHY. Each leg already flies a keep-right lane, so an O-D pair and its
        reciprocal are a kilometre apart and the en-route structure holds -- zero
        intrusions beyond 10 km of a vertiport. But a hub has one inbound lane per
        origin (five at THA), and every lane's offset is measured from a different
        centreline that ends at the SAME point, so the separation decays to nothing
        in the last two kilometres. 85% of intrusions land there. Holding made it
        worse: the racetrack was aligned to each arrival's own inbound course, so a
        five-origin hub ran five overlapping patterns at one altitude.

        The fix is what every airport does. All arrivals, whatever their origin,
        join at one initial approach fix and fly one final approach course inbound,
        in trail. Separation on that path is longitudinal, which is exactly what
        the sequencing layers can deliver -- and the holding pattern is anchored at
        the IAF on the same course, so leaving the hold IS joining the approach.

        CHOOSING THE BEARING. A vertiport may declare `approach_qdr_deg`, as a real
        one would from wind, terrain and noise. Otherwise it is derived as the
        circular mean of the bearings to every other vertiport it can reach, so
        arrivals -- which are the energy-critical traffic, spending reserve -- turn
        least on average, and departures, which are full and cheap to turn, absorb
        the rest. That asymmetry is deliberate and matches the priority the rest of
        the model gives arrivals.
        """
        if not self.sp.terminal_procedure:
            # Leave the fix ON the pad rather than at the default (0, 0), which is
            # the ENU origin and so reads as a fix a hundred-odd km away. Nothing
            # consumes it while the procedure is off, and this keeps it that way
            # if something ever does.
            for node in self.nodes.values():
                node.iaf_x, node.iaf_y = node.x, node.y
            return
        codes = list(self.nodes)
        for code, node in self.nodes.items():
            declared = None
            if self.net is not None:
                vp = next((v for v in self.net if v.code == code), None)
                declared = getattr(vp, "approach_qdr_deg", None) if vp else None
            if declared is not None:
                qdr = math.radians(float(declared))
            else:
                sx = sy = 0.0
                for other in codes:
                    if other == code:
                        continue
                    o = self.nodes[other]
                    b = math.atan2(o.y - node.y, o.x - node.x)
                    sx += math.cos(b)
                    sy += math.sin(b)
                qdr = math.atan2(sy, sx) if (sx or sy) else 0.0
            node.appr_qdr = qdr
            node.iaf_x = node.x + self.sp.iaf_dist_m * math.cos(qdr)
            node.iaf_y = node.y + self.sp.iaf_dist_m * math.sin(qdr)
            node.carousel = None
            n_slots = self._carousel(node)["N"]
            node.slots = [[None] * n_slots
                          for _ in range(max(self.sp.term_stack_levels, 1))]

    def final_course(self, node: Node) -> float:
        """Course flown INBOUND on final: from the IAF toward the pad."""
        return node.appr_qdr + math.pi

    def _dep_cap(self, f: Flight) -> Optional[float]:
        """Departure altitude cap under the terminal procedure: one vertical
        minimum below the base holding level while within iaf_dist of the
        origin, so the climb-out passes under arriving and holding traffic."""
        # by distance from the origin, not by phase: the cap itself turns a
        # CLIMB into a level-off, and keying it on CLIMB made it alternate
        # (climb 20 m, step back down) every other step. Once out, it is out.
        if f.dep_capfree or f.diverting:
            return None
        o = self.nodes[f.origin]
        if math.hypot(f.x - o.x, f.y - o.y) >= self.sp.iaf_dist_m:
            f.dep_capfree = True             # once out, out
            return None
        return self.sp.hold_alt_agl_m - self.sp.sep_vertical_m

    def _hold_frame(self, node: Node) -> dict:
        """Geometry of the procedure's holding pattern at `node`: laid OUTBOUND
        of the IAF and offset hold_side_offset_lat lateral minima to one side of
        the final course, clear of final and of the pad. Local frame: u from
        the pad toward the IAF, w toward the pattern side. The holding fix (the
        pattern's entry, s = 0) is abeam the IAF."""
        q = node.appr_qdr
        eu = (math.cos(q), math.sin(q))
        d = self.sp.hold_direction
        ew = (d * math.sin(q), -d * math.cos(q))
        off = self.sp.hold_side_offset_lat * self.sp.sep_lateral_m
        P = lambda u, w: (node.x + u * eu[0] + w * ew[0],
                          node.y + u * eu[1] + w * ew[1])
        return dict(eu=eu, ew=ew, P=P, off=off,
                    hf=P(self.sp.iaf_dist_m, off))

    def _app_alt(self) -> float:
        """Approach altitude under the procedure: one vertical minimum (+3 m)
        below the base holding level. A cleared holder descends to it IN the
        pattern before leaving for the IAF, so an aircraft on approach is never
        level with the stack."""
        return self.sp.hold_alt_agl_m - self.sp.sep_vertical_m - 3.0

    # ---- slotted holding pattern (terminal procedure) ------------------------
    # One racetrack per vertiport, beside final and beyond the IAF, carrying N
    # SLOTS that move round it at holding speed, 1.5 lateral minima apart. A
    # holder occupies a slot and moves with it, so holders on one level are
    # separated by construction. Arrivals are given a free slot when they leave
    # their route and are speed-metered to meet it at one of two gates, joining
    # along the extension of a straight leg. A holder leaves only at the EXIT, the
    # end of the inbound leg, after completing the pattern, and descends to the
    # IAF. A second level, one vertical minimum up, is used only when no 300 m
    # slot can be reached; its holders step down into the slot below as it
    # frees. Frame: u from the pad toward the IAF, w toward the pattern side.

    def _carousel(self, node: Node) -> dict:
        if node.carousel is not None:
            return node.carousel
        sp = self.sp
        g = self._hold_frame(node)
        R, Lg = sp.term_hold_R_m, sp.term_hold_Lg_m
        Ux = sp.iaf_dist_m + sp.hold_exit_beyond_iaf_m
        Win = g["off"]
        Pl = 2.0 * Lg + 2.0 * math.pi * R
        N = max(int(Pl // (sp.term_slot_spacing_lat * sp.sep_lateral_m)), 1)
        J, m = sp.term_join_m, sp.term_protect_m
        c = dict(eu=g["eu"], ew=g["ew"], Ux=Ux, Win=Win, R=R, Lg=Lg, Pl=Pl, N=N,
                 dS=Pl / N, J=J, sX=Lg,
                 gates={"A": dict(s=0.0, gate=(Ux + Lg, Win), pre=(Ux + Lg + J, Win)),
                        "O": dict(s=Lg + math.pi * R, gate=(Ux, Win + 2 * R),
                                  pre=(Ux - J, Win + 2 * R))},
                 rect=(Ux - R - m, Ux + Lg + R + m, -m, Win + 2 * R + m))
        node.carousel = c
        return c

    def _uw(self, node: Node, x: float, y: float):
        c = self._carousel(node)
        rx, ry = x - node.x, y - node.y
        return (rx * c["eu"][0] + ry * c["eu"][1], rx * c["ew"][0] + ry * c["ew"][1])

    def _xy(self, node: Node, u: float, w: float):
        c = self._carousel(node)
        return (node.x + u * c["eu"][0] + w * c["ew"][0],
                node.y + u * c["eu"][1] + w * c["ew"][1])

    def _cpose(self, node: Node, s: float):
        """(x, y, psi, on_turn) at arc-length s on the slotted pattern. s = 0 is
        gate A, the start of the inbound leg; the exit is at s = Lg."""
        c = self._carousel(node)
        Ux, Win, R, Lg = c["Ux"], c["Win"], c["R"], c["Lg"]
        s %= c["Pl"]
        if s < Lg:
            u, w, du, dw, turn = Ux + Lg - s, Win, -1.0, 0.0, False
        elif s < Lg + math.pi * R:
            th = (s - Lg) / R
            u, w = Ux - R * math.sin(th), Win + R - R * math.cos(th)
            du, dw, turn = -math.cos(th), math.sin(th), True
        elif s < 2 * Lg + math.pi * R:
            u, w, du, dw, turn = Ux + (s - Lg - math.pi * R), Win + 2 * R, 1.0, 0.0, False
        else:
            th = (s - 2 * Lg - math.pi * R) / R
            u, w = Ux + Lg + R * math.sin(th), Win + R + R * math.cos(th)
            du, dw, turn = math.cos(th), -math.sin(th), True
        x, y = self._xy(node, u, w)
        vx = du * c["eu"][0] + dw * c["ew"][0]
        vy = du * c["eu"][1] + dw * c["ew"][1]
        return x, y, math.atan2(vy, vx), turn

    def _slot_s(self, node: Node, k: int, t: float) -> float:
        c = self._carousel(node)
        return (self.hold_v * t + k * c["dS"]) % c["Pl"]

    def _level_alt(self, level: int) -> float:
        return self.sp.hold_alt_agl_m + level * self.sp.hold_layer_m

    def _term_route(self, f: Flight, node: Node):
        """Shortest legal route from the aircraft to a gate's pre-point: around
        the protected rectangle that holds the pattern, the exit and the IAF,
        crossing final only between the pad and the IAF (at or above the
        holding level, over approaches at 160 m and departures under 163 m) or
        beyond the pattern. Returns (fixes in x/y, gate key)."""
        c = self._carousel(node)
        u0, w0 = self._uw(node, f.x, f.y)
        a0, a1, b0, b1 = c["rect"]
        corners = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]

        def hits(p, q):      # segment through the rectangle's interior?
            e = 1.0
            lo, hi = 0.0, 1.0
            du, dw = q[0] - p[0], q[1] - p[1]
            for pp, qq in ((-du, p[0] - (a0 + e)), (du, (a1 - e) - p[0]),
                           (-dw, p[1] - (b0 + e)), (dw, (b1 - e) - p[1])):
                if abs(pp) < 1e-12:
                    if qq < 0:
                        return False
                    continue
                r = qq / pp
                if pp < 0:
                    lo = max(lo, r)
                else:
                    hi = min(hi, r)
                if lo > hi:
                    return False
            return hi - lo > 1e-6

        inside = a0 < u0 < a1 and b0 < w0 < b1
        best = None
        for gk, gd in c["gates"].items():
            pre = gd["pre"]
            cands = [[pre]] + [[k_, pre] for k_ in corners] + \
                    [[corners[i], corners[(i + d) % 4], pre]
                     for i in range(4) for d in (1, 3)]
            for path in cands:
                pts = [(u0, w0)] + path
                ok = all(not hits(pts[i], pts[i + 1])
                         for i in range(1 if inside else 0, len(pts) - 1))
                if not ok:
                    continue
                L = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                        for i in range(len(pts) - 1))
                if best is None or L < best[0]:
                    best = (L, path, gk)
        if best is None:                      # cannot happen outside the rectangle
            best = (0.0, [c["gates"]["A"]["pre"]], "A")
        _, path, gk = best
        fixes = [self._xy(node, *p) for p in path]
        fixes.append(self._xy(node, *c["gates"][gk]["gate"]))
        return fixes, gk

    def _seg_hits_rect(self, node: Node, p, q, rect=None) -> bool:
        """Does the segment p-q (x/y) pass through the interior of node's
        protected pattern rectangle (or `rect`, in its u/w frame)?"""
        a0, a1, b0, b1 = rect or self._carousel(node)["rect"]
        pu, pw = self._uw(node, *p)
        qu, qw = self._uw(node, *q)
        e, lo, hi = 1.0, 0.0, 1.0
        du, dw = qu - pu, qw - pw
        for pp, qq in ((-du, pu - (a0 + e)), (du, (a1 - e) - pu),
                       (-dw, pw - (b0 + e)), (dw, (b1 - e) - pw)):
            if abs(pp) < 1e-12:
                if qq < 0:
                    return False
                continue
            r = qq / pp
            if pp < 0:
                lo = max(lo, r)
            else:
                hi = min(hi, r)
            if lo > hi:
                return False
        return hi - lo > 1e-6

    def _join_fixed(self, f: Flight) -> bool:
        """Is this joiner on the final part of its terminal arrival, where the
        slot timing separates it (the join leg, or within term_fixed_m of the
        pre-point)? Before that it is ordinary traffic for the tactical layer."""
        if f.slot is None or not f.term_wps:
            return False
        if len(f.term_wps) == 1:
            return True
        if len(f.term_wps) == 2:
            px, py = f.term_wps[0]
            return math.hypot(px - f.x, py - f.y) < self.sp.term_fixed_m
        return False

    def _path_len(self, f: Flight) -> float:
        L, px, py = 0.0, f.x, f.y
        for (x, y) in f.term_wps:
            L += math.hypot(x - px, y - py)
            px, py = x, y
        return L

    def _assign_slot(self, f: Flight, node: Node) -> None:
        """Give a joining arrival the earliest free slot it can meet at its gate
        within its speed range (1.2 x stall to descent speed): level 0 first,
        then the overflow level. None reachable: the earliest free slot at all
        (it flies the floor speed and is re-planned). No free slot: none, and it
        is re-planned every step."""
        c = self._carousel(node)
        sp, ac = self.sp, self.m.ac
        # plan INSIDE the speed range, so the metering has authority left
        # for the acceleration from cruise speed and the slow-down to the
        # holding speed at the pre-point
        v_lo = 1.1 * sp.v_min_frac_stall * ac.v_stall
        v_hi = 0.9 * ac.v_descent
        L = self._path_len(f)
        Lpre = max(L - c["J"], 0.0)
        tj = c["J"] / self.hold_v
        t_lo, t_hi = self.t + Lpre / v_hi + tj, self.t + Lpre / v_lo + tj
        sg = c["gates"][f.slot_gate]["s"]
        # joiners already metered to this gate: keep two slot intervals
        # between gate times, so converging joiners stay apart before the gate
        # one slot interval in trail; two if the joiners converge on the
        # pre-point from more than 90 degrees apart (one slot keeps them a
        # lateral minimum apart only below ~99 degrees of convergence)
        pre = f.term_wps[-2] if len(f.term_wps) >= 2 else f.term_wps[-1]
        prev = f.term_wps[-3] if len(f.term_wps) >= 3 else (f.x, f.y)
        brg = math.atan2(pre[1] - prev[1], pre[0] - prev[0])
        one = c["dS"] / self.hold_v - 1e-6
        taken = [(t, b) for (gk, t, b) in node.joiners.values() if gk == f.slot_gate]

        def gap(b):
            d = abs(math.atan2(math.sin(b - brg), math.cos(b - brg)))
            return 2.0 * one if d > 0.5 * math.pi else one
        best = None
        for lvl in range(len(node.slots)):
            # a joiner below the stack only takes level 0: climbing to a
            # higher level it would pass through the holder in the column below
            if lvl > 0 and f.z < self._level_alt(lvl - 1) + 1.0:
                continue
            for k in range(c["N"]):
                if node.slots[lvl][k] is not None:
                    continue
                n = math.ceil((t_lo * self.hold_v - sg + k * c["dS"]) / c["Pl"])
                tau = (sg - k * c["dS"] + n * c["Pl"]) / self.hold_v
                spaced = not any(abs(tau - t) < gap(b) for t, b in taken)
                key = (tau > t_hi, not spaced, lvl if tau <= t_hi else 0, tau)
                if best is None or key < best[0]:
                    best = (key, lvl, k, tau)
        if best is None:
            return
        _, lvl, k, tau = best
        node.slots[lvl][k] = f.fid
        f.slot, f.slot_t = (node.code, lvl, k), tau
        node.joiners[f.fid] = (f.slot_gate, tau, brg)

    def _free_slot(self, f: Flight) -> None:
        if f.slot is not None:
            code, lvl, k = f.slot
            node = self.nodes[code]
            node.joiners.pop(f.fid, None)
            if node.slots and node.slots[lvl][k] == f.fid:
                node.slots[lvl][k] = None
            f.slot = None

    def _dep_course(self, on: Node) -> float:
        """Departure course under the terminal procedure: perpendicular to
        final, on the side WITHOUT the holding pattern. It leaves the pad
        sideways off the approach, so no departure flies out along final or
        away from the network and back."""
        return on.appr_qdr + math.pi - self.sp.hold_direction * 0.5 * math.pi

    def _dep_heading(self, f: Flight, on: Node, psi_ref: float) -> float:
        """Departure heading under the terminal procedure. Out on the
        departure course for 2 lateral minima, then on course as soon as that
        course clears the protected area -- the holding pattern plus final,
        from the pad out to the pattern; until it does, on along the departure
        course (never beyond 15 km). The altitude cap (_dep_cap) is separate:
        under 163 m to 4 km whatever the heading."""
        sp = self.sp
        dep = self._dep_course(on)
        r0 = math.hypot(f.x - on.x, f.y - on.y)
        if not f.dep_turned and r0 < 2.0 * sp.sep_lateral_m:
            return dep
        f.dep_turned = True
        a0, a1, b0, b1 = self._carousel(on)["rect"]
        # the course is DIRECT to the next point of the route (its first leg's
        # end, or the destination): the centreline guidance would otherwise
        # pull the aircraft back onto a route line that starts at the pad
        seg = (f.segs[f.seg_i] if f.segs and f.seg_i < len(f.segs)
               and f.segs[f.seg_i][0] == "TF" else None)
        if seg is not None:
            tx, ty = seg[3], seg[4]
        else:
            dn = self.nodes[f.dest]
            tx, ty = dn.x, dn.y
        # or OVER THE TOP: one vertical minimum above the highest occupied
        # holding level (cruise at 450 m is, while only 300 m is in use)
        top = max([lv for lv in range(len(on.slots))
                   if any(x is not None for x in on.slots[lv])], default=0)
        above = (f.dep_capfree
                 and f.z >= self._level_alt(top) + sp.sep_vertical_m - 1.0)
        if (above or r0 > 15000.0
                or not self._seg_hits_rect(on, (f.x, f.y), (tx, ty), (0.0, a1, b0, b1))):
            f.dep_clear = True
            # DIRECT-TO: the route restarts here
            if seg is not None:
                f.segs[f.seg_i] = ("TF", f.x, f.y) + tuple(seg[3:])
            else:
                f.route_ox, f.route_oy = f.x, f.y
                f.route_psi = math.atan2(ty - f.y, tx - f.x)
            return math.atan2(ty - f.y, tx - f.x)
        # BEHIND THE PAD (2026-12-05). The course is blocked by this vertiport's
        # own pattern: rather than fly on out until clear of the holding levels
        # (up to 11 km out and back -- RZR->DKX paid 15.7 km), turn back behind
        # the pad, on the extended final course where no procedure traffic flies
        # (approaches arrive from the IAF side; arrivals from behind cross at or
        # above 300 m, departures stay under 163 m), and go on course once the
        # course clears the protected area.
        if f.dep_via is None:
            f.dep_via = ()                # behind the pad does not help
            for k in (1, 2, 3):           # 1.2, 2.4, 3.6 km behind: the nearest that clears
                vx, vy = self._xy(on, -k * sp.dep_behind_m, 0.0)
                if not self._seg_hits_rect(on, (vx, vy), (tx, ty), (0.0, a1, b0, b1)):
                    f.dep_via = (vx, vy)
                    break
        if f.dep_via:
            vx, vy = f.dep_via
            return math.atan2(vy - f.y, vx - f.x)
        return dep

    def _hold_pose(self, f: Flight, node: Node):
        """(x, y, psi, bank) at f.hold_s on this vertiport's pattern."""
        sp = self.sp
        lx, ly, tang, on_turn = self._racetrack(f.hold_s)
        if sp.terminal_procedure:
            ax, ay = node.iaf_x, node.iaf_y
            ly -= sp.hold_direction * sp.hold_side_offset_lat * sp.sep_lateral_m
        else:
            ax, ay = node.x, node.y
            lx += sp.hold_offset_m
        c, s_ = math.cos(f.hold_psi0), math.sin(f.hold_psi0)
        return (ax + lx * c - ly * s_, ay + lx * s_ + ly * c,
                tang + f.hold_psi0, on_turn)

    def departure_headway_s(self) -> float:
        """Minimum interval between successive departures from one vertiport [s].

        DERIVED FROM THE CLIMB, not from pad occupancy. Two aircraft leaving the
        same vertiport are over the same point on the ground, so for the first
        seconds of the climb NOTHING separates them laterally and the vertical
        minimum has to do the whole job:

            dt >= sep_vertical / roc_vertical          (while over the pad)
            dt >= sep_lateral  / v_cruise              (once both fly level)

        On this airframe that is max(137/5.0, 600/57.6) = 27.4 s, and the first
        term binds -- which is why diverging the departure tracks does not help.
        The conflict happens before the tracks have gone anywhere.

        This is INDEPENDENT of n_fato. The FATO gate alone let two aircraft
        launch in the same timestep from two free pads, and 9.7% of measured
        departure gaps came in under this figure.
        """
        if self.sp.dep_headway_s is not None:
            return self.sp.dep_headway_s
        ac, sp = self.m.ac, self.sp
        h = max(sp.sep_vertical_m / max(ac.roc_vertical, 1e-6),
                sp.sep_lateral_m / max(ac.v_cruise, 1e-6))
        if sp.terminal_procedure:
            # ONE DEPARTURE TRACK. Under the procedure every departure leaves on
            # the same course, so the follower lifts off under the leader's
            # track and the leader must already be a lateral minimum (+10%)
            # down it: vertical climb to the transition altitude, then
            # accelerating at accel_transition from rest.
            t_v = sp.alt_transition_m / max(ac.roc_vertical, 1e-6)
            h = max(h, t_v + math.sqrt(2.0 * 1.1 * sp.sep_lateral_m
                                       / max(ac.accel_transition, 1e-6)))
        return h

    def can_depart(self, node: Node) -> bool:
        since = (node.last_move_t if self.sp.volume_clear_departures
                 else node.last_dep_t)
        if self.t - since < self._dep_headway:
            return False
        if self.sp.terminal_procedure:
            if node.priority_wait:
                return False                     # a priority arrival is next
            # PAD INTERLOCK. Both FATOs sit at one point, so a departure lifting
            # off while an arrival is on short final to the other pad has no
            # lateral separation from it. Hold departures until it is down.
            # TIME-BASED: a departure lifts off only if it will be beyond the
            # interlock radius before any aircraft on approach gets inside it.
            r = self.sp.pad_interlock_lat * self.sp.sep_lateral_m
            t_dc = self._dep_clear_time() + 2.0 * self.sp.dt
            for g in self.flights:
                if g.phase is Phase.APPROACH and g.dest == node.code:
                    d = self._appr_togo(g, node)
                    if d <= r or self._t_to_radius(d, r) < t_dc:
                        return False
        return self._fato_free(node)

    # ---- main loop -------------------------------------------------------------
    def start(self, schedule: List[Tuple[float, str, str, float]],
              log_every: float = 60.0):
        """Initialise an incremental run and return ``self``.

        ``schedule`` is a list of ``(dep_time, origin, dest, initial_soc)``.
        Call :meth:`advance` from an interactive client, or :meth:`run` for the
        traditional batch execution.  A ``NetworkSim`` instance represents one
        experiment and therefore cannot be started twice.
        """
        if self._started:
            raise RuntimeError("this NetworkSim has already been started")
        for i, (td, o, d, soc) in enumerate(schedule):
            f = Flight(fid=i, origin=o, dest=d, dep_time=td, soc=soc)
            f.dest0 = d
            on, dn = self.nodes[o], self.nodes[d]
            self._attach_route(f, on, dn)
            f.x, f.y = on.x, on.y
            f.route_ox, f.route_oy = on.x, on.y
            self.flights.append(f)
            dn.resident += 0

        self._next_fid = len(schedule)           # ids for dynamically dispatched deadheads
        if self.dispatcher is not None:
            for code, n in self.dispatcher.initial_allocation(schedule).items():
                self.nodes[code].available_aircraft = n

        self._next_log_t = 0.0
        self._next_track_t = 0.0
        self._next_reposition_t = 0.0
        self._log_every_s = log_every
        self._started = True
        return self

    def step(self) -> None:
        """Advance the complete coupled model by one fixed time step.

        This is the supported live-simulation seam.  It performs the same fleet,
        flight, deconfliction, energy, vertiport, track, and log updates used by
        :meth:`run`; clients must not call the private ``_step`` routine directly.
        """
        if not self._started:
            raise RuntimeError("call start(schedule) before step()")
        if self.dispatcher is not None and self.t >= self._next_reposition_t:
            for origin, dest in self.dispatcher.reposition():
                self._dispatch_reposition(origin, dest)
            self._next_reposition_t += self.sp.fleet_reposition_every_s
        self._step()
        if self.sp.record_tracks and self.t >= self._next_track_t:
            for f in self.flights:
                if f.phase in (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT,
                               Phase.TMA_HOLD, Phase.APPROACH):
                    self.tracks.append(dict(t=self.t, fid=f.fid, x=f.x, y=f.y,
                                            z=f.z, phase=f.phase.value, soc=f.soc,
                                            bank=f.bank))
            self._next_track_t += max(self.sp.track_every_s, self.sp.dt)
        if self.t >= self._next_log_t:
            air = [f for f in self.flights if f.phase in
                   (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT, Phase.TMA_HOLD,
                    Phase.APPROACH)]
            self.log.append(dict(t=self.t, airborne=len(air),
                                 holding=sum(1 for f in air if f.phase == Phase.TMA_HOLD),
                                 done=sum(1 for f in self.flights if f.phase == Phase.DONE),
                                 diverted=sum(1 for f in self.flights if f.phase == Phase.DIVERTED)))
            self._next_log_t += self._log_every_s
        self.t += self.sp.dt

    def advance(self, n_steps: int = 1) -> None:
        """Advance ``n_steps`` model steps; intended for live clients."""
        for _ in range(max(int(n_steps), 0)):
            self.step()

    def run(self, schedule: List[Tuple[float, str, str, float]], t_end: float,
            log_every: float = 60.0) -> dict:
        """Run a schedule to ``t_end`` using the same public incremental API."""
        self.start(schedule, log_every=log_every)

        while self.t < t_end:
            self.step()
        return self.summary()

    def _step(self):
        sp, dt = self.sp, self.sp.dt
        if sp.wind is not None:
            sp.wind.step(dt)             # one air mass, advanced once per step

        # 1) departures
        for f in self.flights:
            if f.phase != Phase.SCHEDULED or self.t < f.dep_time:
                continue
            node = self.nodes[f.origin]
            if not self.can_depart(node):
                f.ground_delay += dt
                continue
            # finite fleet: an airframe must be parked (and charged) at the origin
            if sp.fleet_size is not None and node.available_aircraft <= 0:
                f.ground_delay += dt
                if f.ground_delay > sp.max_ground_delay_s:
                    f.phase = Phase.DIVERTED
                    f.divert_reason = "no aircraft (fleet)"
                continue
            f.fl = self.assign_fl(f.psi, f.dist_total, f.fl_base_m)
            if not self.strategic.clear(f, self.t):
                f.ground_delay += dt
                f.strategic_delay_s += dt        # attribute this hold to strategic
                if f.ground_delay > sp.max_ground_delay_s:
                    f.phase = Phase.DIVERTED
                    f.divert_reason = "ground delay cap"
                continue
            f.phase = Phase.CLIMB
            f.t_dep_actual = self.t
            f.v = self.m.ac.v_climb
            f.z = 0.0
            if sp.fleet_size is not None:
                node.available_aircraft -= 1     # this airframe is now flying
                # route-aware charge: charged to what THIS leg needs (a long leg
                # departs above the flat 90%), not a fixed target -- see _soc_needed.
                f.soc = self._soc_needed(f.dist_total,
                                         self._leg_cruise_alt(f))
            self._reserve_fato(node, f, "dep")
            node.last_dep_t = self.t         # starts the departure-separation clock
            node.last_move_t = self.t
            self.strategic.register(f, self.t)

        # 2) terminal sequencing -- assign each arrival its stack level (FIFO by
        #    commit time) BEFORE propagating, so a descending aircraft already
        #    knows the altitude to level off at and enters the hold smoothly
        #    instead of descending to the pad and climbing back into the stack.
        self._manage_terminals()

        # EN-ROUTE SPEED METERING, before propagation so the commanded speed is
        # what this step actually flies. Runs ahead of conflict detection too:
        # the flow layer reshapes the arrival stream, the tactical layer then
        # resolves whatever is left, and tactical outranks it inside the
        # propagation (res_speed is checked before flow_v).
        if self.flow is not None:
            self.flow.advise()

        # 3) propagate by phase
        for f in self.flights:
            f._z0 = f.z                  # for the achieved vertical rate, below
        for f in self.flights:
            if f.phase in (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT):
                self._propagate(f, dt)
            elif f.phase == Phase.TMA_HOLD:
                self._propagate_hold(f, dt)
            elif f.phase == Phase.APPROACH:
                self._propagate_approach(f, dt)
            else:
                continue
            f.soc_min = min(f.soc_min, f.soc)    # track the in-flight energy low-water
            # CROSSING THE RESERVE, recorded once, with where and when. Only the
            # holding case emitted anything before (hold_exhausted), so a flight
            # that ate into its diversion reserve en route or on approach did so
            # silently and showed up in no count but soc_min. This is the event a
            # safety map needs: it is the moment the flight stopped having an
            # alternate in hand.
            if f.reserve_breach_t is None and f.soc <= self.reserve:
                f.reserve_breach_t = self.t
                self._event("reserve_breach", f, soc=round(f.soc, 4),
                            reserve=round(self.reserve, 4),
                            hold_min=round(f.hold_time / 60.0, 2))
            # ACHIEVED vertical rate, not a per-phase nominal. Conflict detection
            # needs the rate the aircraft actually made -- derated climbs, a level
            # capture, a stack step-down -- so it is measured rather than assumed.
            f.vs_now = (f.z - getattr(f, "_z0", f.z)) / dt

        # 4) conflicts -- ALL airborne flights participate (climb/cruise/descent,
        #    holders and final approaches), so arrivals, departures and en-route
        #    traffic really conflict with the holding patterns. A holder flies a
        #    predictable pattern and is treated as an obstacle: the transiting
        #    (non-holding) aircraft is the one that manoeuvres.
        air = [f for f in self.flights if f.phase in
               (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT, Phase.TMA_HOLD,
                Phase.APPROACH)]
        fixed = (Phase.TMA_HOLD, Phase.APPROACH)
        # Velocity-vector resolvers accumulate dv across ALL of an aircraft's
        # conflicts before acting (as BlueSky does); the lateral resolver acts
        # pair-by-pair. `pending` holds fid -> [aircraft, dv_sum, most-urgent
        # intruder, its t_cpa, its d_cpa].
        accumulate = hasattr(self.tactical, 'dv_for')
        pending: Dict[int, list] = {}
        found = self.detect(air)
        # CONFIRMATION: a pair is acted on only once predicted on confirm_cycles
        # consecutive updates (detection itself runs every step)
        seen = {frozenset((air[i].fid, air[j].fid)) for (i, j, tc, dc) in found}
        self._conf = {k: self._conf.get(k, 0) + 1 for k in seen}
        intruders: Dict[int, set] = {}
        for (i, j, tc, dc) in found:
            if tc > sp.tactical_horizon_s:
                continue
            if self._conf[frozenset((air[i].fid, air[j].fid))] < sp.confirm_cycles:
                continue
            fi, fj = air[i], air[j]
            row_joins = False      # set by a right-of-way resolver past its grace
            # under the terminal procedure an arrival metered to its slot is
            # flying the procedure too: neither it nor a holder is vectored by
            # the tactical layer against the other (it would break the slot
            # timing); traffic outside the procedure gives way to both
            hi = fi.phase in fixed or self._join_fixed(fi)
            hj = fj.phase in fixed or self._join_fixed(fj)
            if hi and hj:
                continue                        # procedurally separated in the stack
            if hi:
                own, intr = fj, fi              # only the transiting aircraft manoeuvres
            elif hj:
                own, intr = fi, fj
            else:
                row = getattr(self.tactical, 'give_way', None)
                if row is not None:
                    # right-of-way resolvers choose the giver from the encounter
                    # geometry (14 CFR 91.113 / ICAO Doc 4444), not from SoC
                    giver, joins = row(fi, fj, self.t)
                    own, intr = ((fi, fj) if giver is fi else (fj, fi))
                    row_joins = joins
                else:
                    # higher SoC manoeuvres (more able to absorb the induced drag)
                    own, intr = (fi, fj) if fi.soc >= fj.soc else (fj, fi)
            own.last_conflict_t = self.t     # keeps the avoidance offset active every step
            # COOPERATIVE resolution: BlueSky runs ASAS on every aircraft, so both
            # members of a pair manoeuvre and each takes half the geometry (the
            # resolver's `coop` factor). The reduced lateral resolver stays
            # single-ship, which is why only it consults the holder/SoC priority.
            # ... but NOT at the cost of the procedural exemption. An aircraft in
            # the holding stack or on final is flying a published pattern and is
            # procedurally separated; it is an obstacle, not a participant. Making
            # the cooperative path symmetric regardless vectored holders out of
            # their own pattern, and -- since the tactical speed floor sat above
            # the loiter speed -- commanded them to ACCELERATE out of it. 16% of
            # all resolutions were of this kind before this guard.
            intruders.setdefault(own.fid, set()).add(intr.fid)
            pairs = [(own, intr)]
            if ((getattr(self.tactical, 'cooperative', False) or row_joins)
                    and intr.phase not in fixed
                    and not self._join_fixed(intr)):
                pairs.append((intr, own))
            for a, b in pairs:
                a.last_conflict_t = self.t
                intruders.setdefault(a.fid, set()).add(b.fid)
                if accumulate:
                    # BANK the contribution; it is applied once, after every pair
                    # has been seen, so an aircraft between two intruders answers
                    # both instead of whichever was processed last.
                    dv = self.tactical.dv_for(a, b, tc)
                    if dv is not None:
                        acc = pending.setdefault(a.fid, [a, [0.0, 0.0, 0.0], b, tc, dc])
                        for k in range(3):
                            acc[1][k] += dv[k]
                        if tc < acc[3]:      # keep the most urgent pair for the gates
                            acc[2], acc[3], acc[4] = b, tc, dc
                elif self.t - a.last_resolve_t >= sp.resolve_cooldown_s:
                    # rate-limit the actual resolution so behaviour is dt-invariant
                    a.last_resolve_t = self.t
                    self.resolve(a, b, tc, dc)

        # apply the accumulated velocity changes, one resolution per aircraft
        for a, dv, intr, tc, dc in pending.values():
            if sp.advisory_mode:
                # ONE ADVISORY PER ENCOUNTER: hold the current one while its set
                # of intruders is unchanged; re-solve on a new intruder, or if
                # the conflict is still predicted advisory_recheck_s after it
                # was issued (the advisory is not working)
                cur = intruders.get(a.fid, set())
                held = (a.res_track is not None and cur <= a.adv_set
                        and self.t - a.last_resolve_t < sp.advisory_recheck_s)
                if held:
                    continue
                a.adv_set = set(cur)
            elif self.t - a.last_resolve_t < sp.resolve_cooldown_s:
                continue
            a.last_resolve_t = self.t
            self._resolve_velocity(a, intr, tc, dc, dv=tuple(dv))

        # 5) arrivals handled inside _propagate / _propagate_hold / _propagate_approach

        # 6) vertiport ground clocks -- advance turnarounds, free gates/chargers
        self._process_ground()

    def _propagate(self, f: Flight, dt: float):
        sp = self.sp
        ac = self.m.ac
        if f.term_wps:
            self._propagate_terminal(f, dt)
            return
        # Vertical take-off / transition-out: straight up on the rotors to the
        # transition altitude BEFORE any wing-borne (horizontal) flight. No
        # horizontal progress and hover-class power until wing-borne.
        if f.dist_done <= 0.0 and f.z < sp.alt_transition_m:
            f.phase, f.v, f.bank = Phase.CLIMB, 0.0, 0.0
            f.z = min(sp.alt_transition_m, f.z + ac.roc_vertical * dt)
            p_hov = self.pt.vertical_climb(f.z)
            f.p_now = p_hov
            f.soc -= p_hov * dt / self.usable_j
            f.energy_j += p_hov * dt
            if f.soc <= self.reserve:
                f.phase = Phase.DIVERTED
                f.divert_reason = "energy (take-off)"
                self._event("divert_enroute", f)
            return

        # TRANSITION-OUT. Accelerate from the hover to climb speed at the
        # vehicle's own accel_transition, climbing away as hard as the available
        # power allows (see PowerTable's transition table). Without it the aircraft
        # stepped from 0 to v_climb (60 m/s) in a single timestep -- an infinite
        # acceleration, and a departure free of any transition cost.
        if f.in_transition:
            if f.v >= ac.v_climb - 1e-6:
                f.in_transition = False
            else:
                f.phase, f.bank = Phase.CLIMB, 0.0
                f.psi = f.route_psi
                cap = None
                if sp.terminal_procedure:
                    # leave on the departure course, away from the IAF, below
                    # the holding stack (see _dep_cap)
                    f.psi = self._dep_course(self.nodes[f.origin])
                    cap = self._dep_cap(f)
                f.v = min(f.v + ac.accel_transition * dt, ac.v_climb)
                step = f.v * dt
                f.x += step * math.cos(f.psi)
                f.y += step * math.sin(f.psi)
                # progress along the O-D axis only, as en route: the departure
                # course may point away from the destination
                f.dist_done += step * (max(math.cos(f.psi - f.route_psi), 0.0)
                                       if sp.terminal_procedure else 1.0)
                p, roc = self.pt.transition_out(f.v, f.z)
                f.z += roc * dt              # power-limited climb, not level
                if cap is not None:
                    f.z = min(f.z, max(cap, sp.alt_transition_m))
                f.p_now = p
                f.soc -= p * dt / self.usable_j
                f.energy_j += p * dt
                if f.soc <= self.reserve:
                    f.phase = Phase.DIVERTED
                    f.divert_reason = "energy (transition)"
                    self._event("divert_enroute", f)
                return

        # Trajectory-dependent vertical plan. The cruise level is the assigned route
        # level, but capped so climb-up + descend-down actually FIT the leg (short
        # legs cruise lower). Top of descent is then a geometry, not a fixed 12%:
        # the horizontal distance to descend from the cruise level to the terminal
        # altitude at the descent rate/speed.
        base_alt = sp.hold_alt_agl_m
        per_m_climb = ac.v_climb / max(ac.roc_wing, 1e-3)      # ground-m per m of climb
        per_m_desc = ac.v_descent / max(ac.rod_wing, 1e-3)     # ground-m per m of descent
        # (recomputed below once any per-O-D rates are known)
        fit_alt = (f.dist_total + base_alt * per_m_desc) / (per_m_climb + per_m_desc)
        # The tier of the leg being flown RIGHT NOW, not of the leg as a whole:
        # a path crossing tiers step-climbs and step-descends between them at
        # the junction, the way an aircraft changing airway segments does.
        seg_base = f.fl_base_m
        if f.wp_tier:
            done = f.dist_done / max(f.dist_total, 1.0)
            seg_base = f.wp_tier[-1][1]
            for frac_end, tier in f.wp_tier:
                if done <= frac_end:
                    seg_base = tier
                    break
        cruise_alt = self.fl_alt(f.fl, seg_base)
        roc_leg, rod_leg = ac.roc_wing, ac.rod_wing
        if sp.cruise_alt_by_od:
            cruise_alt = sp.cruise_alt_by_od.get((f.origin, f.dest), cruise_alt)
        if sp.profile_by_od:
            prof = sp.profile_by_od.get((f.origin, f.dest))
            if prof:
                cruise_alt, roc_leg, rod_leg = prof
                per_m_climb = ac.v_climb / max(roc_leg, 1e-3)
                per_m_desc = ac.v_descent / max(rod_leg, 1e-3)

        climb_target = max(base_alt, min(cruise_alt, fit_alt))
        if f.diverting:
            climb_target = min(climb_target, f.z)   # a diversion never climbs -- glide to the alternate
        # SID: departures level off at the procedure altitude while inside the
        # origin terminal (climb-below), then climb to the route level once clear --
        # keeping the low climb-out under the high arrival flow.
        if sp.sid_star_on:
            o = self.nodes[f.origin]
            if math.hypot(f.x - o.x, f.y - o.y) < sp.tma_radius_m:
                climb_target = min(climb_target, sp.procedure_alt_m)
        if sp.terminal_procedure:
            cap = self._dep_cap(f)
            if cap is not None:
                climb_target = min(climb_target, cap)
        d_desc = (climb_target - base_alt) * per_m_desc        # top-of-descent distance

        # Follow the published ARINC-424 path: TF legs and RF arcs. Returns the
        # reference heading and the speed the segment is flown at -- an arc has a
        # design speed below cruise, which is how a turn is flown smoothly and
        # level instead of carved at cruise.
        guide = self._follow_path(f)
        if guide is None:
            self._sequence_waypoint(f)
        # [LAT-NET] Reason: the former scalar offset never changed x/y or psi; effect: guidance now flies the commanded offset.
        rel_x, rel_y = f.x - f.route_ox, f.y - f.route_oy  # cross-track measured from the route origin POSITION (a divert resets it mid-air)
        normal_x, normal_y = -math.sin(f.route_psi), math.cos(f.route_psi)  # [LAT-NET] Construct the signed route-normal unit vector.
        f.offset_now = rel_x * normal_x + rel_y * normal_y  # [LAT-NET] Measure actual cross-track position from world coordinates.
        dist_left = max(f.dist_total - f.dist_done, 0.0)  # [LAT-NET] Determine when arrival-path recapture must begin.
        # resume own navigation: once clear of any predicted conflict for a
        # hold-off, drop the avoidance offset so the aircraft returns smoothly to
        # its direct track (the bounded intercept below flies it back) instead of
        # holding a parallel offset all the way to the terminal recapture zone.
        if self.t - f.last_conflict_t > sp.resume_holdoff_s:
            f.offset_cmd = 0.0
            f.res_track = f.res_speed = f.res_vs = None   # hand back to route guidance
        # keep-RIGHT lane: fly `corridor` right of the direct centreline the whole
        # way (offset_now is left-positive, so right is negative). Opposing legs and
        # a vertiport's departure vs arrival flows end up on opposite sides. The pad
        # itself is reached by the departure climb-out and the flown-in final approach,
        # so we stay in the lane through the terminal rather than recapturing centreline.
        # Uni-directional track: on a published route the lane offset is half the
        # track separation the airspace defines (2000 ft in the reference), so
        # opposing traffic on the same centreline is laterally separated. Off-route
        # it falls back to the generic keep-right corridor offset.
        if f.wps and self.net is not None and getattr(self.net, "corridor", None):
            corridor = -0.5 * self.net.corridor.track_separation_m
        else:
            # Off-route (direct legs): the network's own lane offset if it
            # declares one, else the simulator default.
            air = getattr(self.net, "airspace", None) if self.net is not None else None
            corridor = -getattr(air, "corridor_offset_m", sp.corridor_offset_m)
        target_offset = corridor + f.offset_cmd
        recapture_m = max(2.0 * d_desc, sp.lateral_lookahead_m)
        if dist_left < recapture_m:              # drop the deconfliction offset, hold the lane
            target_offset = corridor
        offset_err = target_offset - f.offset_now  # [LAT-NET] Convert resolver intent into a measurable guidance error.
        intercept = math.atan2(offset_err, max(sp.lateral_lookahead_m, 1.0))  # [LAT-NET] Produce a bounded, smooth intercept angle.
        # A velocity-vector resolution overrides route guidance while it is live.
        if guide is not None:
            # on a published path the follower already produced the reference,
            # including the radial correction on an arc; only the deconfliction
            # offset is layered on top
            psi_ref = (f.res_track if f.res_track is not None
                       else guide[0] + (intercept if f.segs[f.seg_i][0] == "TF"
                                        else 0.0))
        else:
            psi_ref = (f.res_track if f.res_track is not None
                       else f.route_psi + intercept)  # [LAT-NET] desired heading
        # DEPARTURE CORRIDOR. A published arrival procedure concentrates every
        # arrival onto one track; leaving departures free to cross it makes things
        # WORSE, not better, because a departure that used to cross a stream spread
        # over 360 degrees now crosses a dense single lane. So departures climb out
        # on the reciprocal of the arrival course -- the far side of the vertiport
        # from the IAF -- until clear of the terminal area, then turn on course.
        #
        # Safe against the arrival trigger because route_progress is counted along
        # the origin-destination axis with a max(.., 0) clamp, so the dogleg adds
        # no spurious progress; it costs real distance and time instead, which is
        # what a standard instrument departure costs.
        if (sp.terminal_procedure and f.res_track is None
                and not f.dep_clear and not f.diverting):
            on = self.nodes.get(f.origin)
            if on is not None:
                psi_ref = self._dep_heading(f, on, psi_ref)
        psi_err = math.atan2(math.sin(psi_ref - f.psi), math.cos(psi_ref - f.psi))  # [LAT-NET] Wrap heading error without a +/-pi jump.
        yaw_rate_cmd = psi_err / max(sp.heading_response_s, dt)  # [LAT-NET] Turn heading error into a timestep-stable yaw-rate request.
        phi_cmd = math.atan(f.v * yaw_rate_cmd / G0)  # [LAT-NET] Invert coordinated-turn kinematics to obtain bank command.
        f.bank = mv.bank_step(ac, f.bank, phi_cmd, dt)  # [LAT-NET] Apply configured bank lag, rate, and magnitude limits.

        # Vertical profile is ALTITUDE-driven with a physics climb rate and a
        # geometric top of descent -- no snap. Priority: descend if past TOD and
        # above the arrival altitude; else climb if below the (leg-capped) level;
        # else cruise.
        # Through _hold_alt, not the raw formula: this line was a second copy of
        # the ladder and so inherited the same unbounded climb into the cruise
        # band -- arrivals were descending TO an illegal altitude.
        descent_target = self._hold_alt(f.arr_level)
        if dist_left <= d_desc and f.z > descent_target + 1.0:
            if f.commit_t is None:               # top of descent: commit to arrival
                f.commit_t = self.t
            f.phase, f.v, p = Phase.DESCENT, ac.v_descent, self.pt.descent(f.z)
            f.z = max(descent_target, f.z - rod_leg * dt)
        elif f.z > climb_target + 1.0 and dist_left > d_desc:
            # STEP DESCENT between tiers. A path leaving the trunk for a local
            # spur has to come down for it, and the arrival branch above cannot
            # do that: it only fires inside the top-of-descent distance from the
            # destination. Without this the aircraft held the higher tier all
            # the way in and the step profile only ever stepped up.
            f.phase = Phase.DESCENT
            f.v = max(f.v, ac.v_descent)
            p = self.pt.descent(f.z)
            f.z = max(climb_target, f.z - rod_leg * dt)
        elif f.z < climb_target - 1.0 and dist_left > d_desc:
            # VARIABLE-SPEED CLIMB. Speed ramps from v_climb at the top of the
            # transition to v_cruise at the cruise level, so the aircraft arrives
            # in cruise already at cruise speed instead of stepping to it. Rate of
            # climb is whatever the power left over at THAT speed and altitude
            # supports, so it sags when slow, when high, and when the pack is low.
            span = max(climb_target - sp.alt_transition_m, 1.0)
            frac = min(max((f.z - sp.alt_transition_m) / span, 0.0), 1.0)
            f.phase = Phase.CLIMB
            f.v = ac.v_climb + frac * ((f.v_cruise or ac.v_cruise) - ac.v_climb)
            # No SoC derate: the steady climb is not power-limited at any SoC in
            # 0.1-1.0 (tests/test_power_table_soc.py). A derate by the ratio of
            # available shaft power, referenced to SoC 0.5, used to slow climbs
            # below half charge that the model says are feasible (removed
            # 2026-12-04).
            p, roc = self.pt.climb_at(f.v, f.z)
            f.z = min(climb_target, f.z + min(roc, roc_leg) * dt)
        else:                                    # cruise at the reached altitude
            f.phase = Phase.CRUISE
            # Do NOT snap to cruise speed when a path is being followed: the ramp
            # below has to start from the speed actually being flown. Resetting
            # here first meant the aircraft could only ever shed one timestep of
            # deceleration, so it entered every arc at 71.6 m/s against a 65.9
            # design and sat on the bank limit.
            if f.res_speed is not None:
                # RAMP to the commanded speed at the vehicle's own acceleration,
                # do not step to it. The route-following branch below always did
                # this; the deconfliction branch did not, so an MVP speed command
                # was satisfied instantly however large it was -- a 15 m/s change
                # appeared in one 4 s timestep, which is 3.75 m/s^2 against the
                # 1.5 m/s^2 this airframe actually has. The conflict then cleared
                # sooner than the aircraft could have made it clear.
                dv = ac.accel_transition * dt
                f.v = (min(f.v + dv, f.res_speed) if f.v < f.res_speed
                       else max(f.v - dv, f.res_speed))
            elif guide is None:
                f.v = f.v_cruise or ac.v_cruise
            # STA SPEED CONTROL. If a FATO slot was booked for this flight,
            # trim cruise speed so it arrives on the slot. Tactical resolution
            # outranks it (res_speed is checked first above), and the floor is
            # v_min_sta_kt -- below that the aircraft would be loitering, so the
            # remaining delay is left for the holding stack to absorb.
            v_lo = (self.vp["v_loiter"] if sp.v_min_sta_kt is None
                    else sp.v_min_sta_kt * 0.514444)
            if f.res_speed is None and f.flow_v is not None:
                # FLOW layer command: live, sequenced against the destination's
                # actual queue. Takes precedence over the open-loop STA trim
                # below, which is laid once over the filed schedule.
                #
                # Backstopped at the STALL MARGIN, not at v_min_sta_kt. The flow
                # layer owns its own floor and defaults it to the min-power
                # speed on energy grounds; clamping its command to the legacy STA
                # floor as well made its v_floor_ms silently inoperative -- an
                # 85 kt floor produced results identical to a 94 kt one. The
                # aerodynamic limit is the only one that should override a layer.
                f.v = max(min(f.flow_v, f.v_cruise or ac.v_cruise),
                          sp.v_min_frac_stall * ac.v_stall)
            elif (sp.sta_speed_control and f.res_speed is None
                    and getattr(f, "sta", None) is not None):
                left = max(f.dist_total - f.dist_done, 0.0)
                togo = f.sta - self.t
                if left > 1.0 and togo > 1.0:
                    # left/togo is a GROUND speed requirement; this used to be
                    # assigned straight to airspeed, which into a headwind
                    # commands the aircraft too slow by the whole along-course
                    # component and makes it late having been told to hurry.
                    gs_need = left / togo
                    v_need = (gs_need if sp.wind is None and not sp.headwind_margin_ms
                              else self._airspeed_for_gs(gs_need, f.psi, f.z))
                    v_hi = f.v_cruise or ac.v_cruise
                    f.v = max(min(v_need, v_hi), v_lo)

            # Fly the segment's speed: cruise on a straight leg, the arc's
            # design speed through a turn, reached by accelerating or
            # decelerating at the vehicle's own accel_transition rather than
            # stepping. Altitude is unchanged through the turn.
            if f.res_speed is None and guide is not None:
                v_target = max(guide[1], sp.v_min_frac_stall * ac.v_stall)
                dv = ac.accel_transition * dt
                f.v = (min(f.v + dv, v_target) if f.v < v_target
                       else max(f.v - dv, v_target))
            elif f.res_speed is None and f.wps and f.wp_i < len(f.wps) - 1:
                vlim = self._turn_speed_cap(f)
                if vlim is not None:
                    f.v = max(min(f.v, vlim),
                              sp.v_min_frac_stall * ac.v_stall)
            if f.res_vs:            # tactical vertical resolution
                f.z = max(sp.hold_alt_agl_m, f.z + f.res_vs * dt)
            p = self.pt.cruise(f.v, abs(f.bank), f.z)

        # Ground speed, not airspeed. POWER was charged at true airspeed above;
        # what the aircraft covers over the ground is a different number whenever
        # there is wind. A headwind margin is a scalar penalty; a wind realisation
        # is a vector resolved against this leg's course, so the return leg gains
        # what the outbound lost.
        f.gs = self._ground_speed(f)
        step = f.gs * dt
        psi_old = f.psi  # [LAT-NET] Save the step-entry heading for midpoint position integration.
        f.psi += mv.turn_rate(f.v, f.bank) * dt  # [LAT-NET] Evolve heading from the actual rate-limited bank state.
        psi_mid = 0.5 * (psi_old + f.psi)  # [LAT-NET] Reduce integration bias while turning.
        route_progress = step * max(math.cos(psi_mid - f.route_psi), 0.0)  # [LAT-NET] Count progress along the origin-destination axis, not curved-path length.
        f.dist_done += route_progress  # [LAT-NET] Delay arrival naturally when a turn reduces forward progress.
        f.x += step * math.cos(psi_mid)  # [LAT-NET] Move the world east coordinate along the actual heading.
        f.y += step * math.sin(psi_mid)  # [LAT-NET] Move the world north coordinate so resolutions alter conflict geometry.
        f.p_now = p
        f.soc -= p * dt / self.usable_j
        f.energy_j += p * dt

        # energy shortfall en route: peel off to the nearest reachable vertiport on
        # the reserve (a real diversion) rather than vanishing. Only give up if even
        # that is unreachable, or the reserve itself is spent.
        if not f.diverting and f.soc <= self.reserve:
            if not self._divert_to_alternate(f):
                f.phase = Phase.DIVERTED
                f.divert_reason = "energy (no alternate)"
                self._event("divert_enroute", f)
            return
        if f.diverting and f.soc <= self.m.bat.soc_floor:
            f.phase = Phase.DIVERTED
            f.divert_reason = "energy (reserve spent)"
            self._event("divert_enroute", f)
            return

        # ARRIVAL. Distance flown alone is not enough once a route is being
        # followed: fly-by turns cut the corner, so the flown path is SHORTER
        # than the published route length and dist_done never reaches
        # dist_total -- the aircraft sailed past LaGuardia in a straight line,
        # 2.7 km off the corridor, waiting for a distance it could not accrue.
        # Arrive on whichever comes first: the planned distance, or being abeam
        # the destination with it behind us.
        node_d = self.nodes[f.dest]
        d_to_dest = math.hypot(node_d.x - f.x, node_d.y - f.y)
        past = ((node_d.x - f.x) * math.cos(f.psi)
                + (node_d.y - f.y) * math.sin(f.psi)) <= 0.0
        # Only on the FINAL leg: a first cut tested proximity alone, and a route
        # that passes within a few kilometres of its own destination mid-path
        # arrived there -- TTB->LGR finished in 5.0 min instead of 11.8.
        on_last_leg = bool(f.wps) and f.wp_i >= len(f.wps) - 1
        at_dest = on_last_leg and (d_to_dest < sp.lateral_lookahead_m or past)
        # every arrival enters the procedure: inside the radius on its last
        # leg, or arrived by distance flown (a routed flight that cut its
        # corners), never through the hold entry below
        if sp.terminal_procedure and not ((f.dep_clear and f.dep_capfree)
                                          or f.diverting):
            return                     # still in the origin's departure area
        # (inside the radius in every case: "destination behind us" is true of
        # a departure flying its outbound leg away from its destination)
        if sp.terminal_procedure and d_to_dest < sp.term_radius_m and (
                (not f.wps) or on_last_leg or f.dist_done >= f.dist_total):
            # TERMINAL ARRIVAL: leave the route for the holding fix
            f.bank = 0.0
            f.term_wps, f.slot_gate = self._term_route(f, node_d)
            self._assign_slot(f, node_d)
            return
        if sp.terminal_procedure:
            return       # every arrival goes through the procedure, inside the radius
        if f.dist_done >= f.dist_total or at_dest:
            node = self.nodes[f.dest]
            f.bank = 0.0                          # end the coordinated turn
            # do NOT snap x,y to the fix: the aircraft is abeam the pad in its
            # arrival corridor. The flown-in final approach / hold entry position it
            # from here, so departure and arrival corridors stay separated.
            if f.diverting or (f.arr_level == 0 and self.can_land(node)):
                self._begin_approach(f, node)    # cleared straight in (diversions get priority)
            else:
                self._enter_hold(f)              # join the stack at the assigned level

    # ---- ground turnaround (frees the gate/charger so the network sustains) --
    def _deboard_s(self) -> float:
        return self.ops.deboard_s_per_pax * self.ops.n_seats

    def _board_s(self) -> float:
        return self.ops.board_s_per_pax * self.ops.n_seats

    def _charge_s(self, soc: float) -> float:
        return charge_time_s(soc, self.ops.charge_target_soc,
                             self.usable_j / 3.6e6, self.ops.charger_power_kw,
                             self.ops.charge_taper_soc)

    def _land(self, f: Flight, node: Node):
        """Touch down and occupy a gate. The aircraft is now ARRIVED (t_arr set)
        but enters a ground turnaround -- it holds the gate (and, while charging,
        a charger) until deboard/charge/board complete, then departs and frees
        the resources so later arrivals can land."""
        f.phase = Phase.GROUND
        f.t_arr = self.t
        f.soc_arr = f.soc                         # energy margin on arrival (pre-charge)
        self._close_fato(f, node, at_touchdown=True)
        if node.gates_used >= self.ops.n_gates:
            self.n_gate_overflow += 1
            self._event("gate_overflow", f)
        node.gates_used = (node.gates_used + 1 if self.sp.terminal_procedure
                           else min(self.ops.n_gates, node.gates_used + 1))
        node.resident += 1
        f.ground_state = "deboard"
        f.ground_until = self.t + self._deboard_s()

    def _divert_to_alternate(self, f: Flight, exclude: str = None) -> bool:
        """Redirect a fuel-short airborne flight to the NEAREST vertiport it can
        still reach on the energy remaining above the hard floor. `exclude` skips a
        pad (e.g. the one it is already holding over). Returns False (the caller then
        removes it) only if even the nearest reachable pad is out of range."""
        best, bd = None, 1e18
        for code, n in self.nodes.items():
            if code == exclude:
                continue
            d = math.hypot(f.x - n.x, f.y - n.y)
            if d < bd:
                bd, best = d, code
        # cruise-reach on the energy above the hard floor, MINUS a slice reserved for
        # the descent + vertical landing at the alternate (else it lands short).
        arr_margin = 0.06                        # SoC kept for the arrival at the alternate
        usable = max(f.soc - self.m.bat.soc_floor - arr_margin, 0.0) * self.usable_j
        p_cr = self.pt.cruise(self.m.ac.v_cruise, 0.0)
        reach = usable * self.m.ac.v_cruise / max(p_cr, 1.0)
        if best is None or bd > 0.85 * reach:
            return False
        n = self.nodes[best]
        if not f.dest0:
            f.dest0 = f.dest                     # keep the ORIGINAL destination for reporting
        f.dest = best                            # new straight route from HERE to the alternate
        f.route_ox, f.route_oy = f.x, f.y
        f.route_psi = math.atan2(n.y - f.y, n.x - f.x)
        f.psi = f.route_psi
        f.dist_total, f.dist_done = bd, 0.0
        f.offset_cmd, f.commit_t, f.arr_level = 0.0, None, 0
        f.fl_base_m = None                  # off the published route now, so the
                                            # tier goes with it; a diversion never
                                            # climbs anyway, it glides to the field
        f.fl = self.assign_fl(f.route_psi, base_m=f.fl_base_m)
        f.diverting = True
        if best == (f.dest0 or best):
            # The nearest reachable pad IS the requested destination: the flight
            # is not diverting anywhere, it is landing where it was going, on
            # its reserve, with priority. Record that separately; it still
            # serves its demand (see summary / executed_schedule).
            f.reserve_priority = True
            f.divert_reason = "reserve reached en route (priority to destination)"
            self._event("reserve_priority", f)
        else:
            f.divert_reason = "diverted to alternate"
            self._event("divert_alternate", f)
        return True

    def _process_ground(self):
        """Advance every grounded aircraft's turnaround one step. Chargers are a
        shared, capacity-limited resource (n_chargers < n_gates), so a low-SoC
        arrival can be gate-blocked waiting for a charger -- the energy-coupled
        ground congestion the model is built to expose."""
        o = self.ops
        for f in self.flights:
            if f.phase != Phase.GROUND or self.t < f.ground_until:
                continue
            node = self.nodes[f.dest]
            st = f.ground_state
            if st == "deboard":
                if f.soc >= o.charge_target_soc:         # no charge needed
                    f.ground_state, f.ground_until = "board", self.t + self._board_s()
                else:
                    f.ground_state, f.ground_until = "wait_charger", self.t
            elif st == "wait_charger":
                if node.chargers_used < o.n_chargers:
                    node.chargers_used += 1
                    f.has_charger = True
                    dur = self._charge_s(f.soc)
                    f.soc = o.charge_target_soc
                    f.ground_state, f.ground_until = "charge", self.t + dur
                else:
                    f.ground_until = self.t + self.sp.dt   # recheck next step
            elif st == "charge":
                node.chargers_used = max(0, node.chargers_used - 1)
                f.has_charger = False
                if o.parallel_charge_and_board:            # boarding overlapped the charge
                    self._begin_idle(f)
                else:
                    f.ground_state, f.ground_until = "board", self.t + self._board_s()
            elif st == "board":
                self._begin_idle(f)
            elif st == "idle":
                self._depart_ground(f, node)

    def _begin_idle(self, f: Flight):
        """Pre-flight check with systems powered and rotors stopped. Hotel load
        only, but it occupies the gate and precedes the flight's highest-rate
        discharge, which is what makes it worth modelling for cell work."""
        idle = self.ops.ground_idle_s
        if idle <= 0.0:
            self._depart_ground(f, self.nodes[f.dest])
            return
        f.soc -= self.m.ac.p_hotel * idle / self.usable_j
        f.energy_j += self.m.ac.p_hotel * idle
        f.ground_state, f.ground_until = "idle", self.t + idle

    def _depart_ground(self, f: Flight, node: Node):
        """Turnaround complete: release the gate and depart (frees terminal space).
        In finite-fleet mode the charged airframe is now parked and available at
        this vertiport for a subsequent departure."""
        node.gates_used = max(0, node.gates_used - 1)
        node.resident = max(0, node.resident - 1)
        # No FATO booking here. Leaving the gate is not a pad movement: with an
        # unlimited fleet the airframe leaves the simulation, and with a finite
        # fleet it parks until a scheduled departure takes it, which books its
        # own pad at takeoff. Booking here as well was a phantom departure that
        # cost one pad slot per turnaround.
        if self.sp.fleet_size is not None:
            node.available_aircraft += 1
        f.ground_state = ""
        f.phase = Phase.DONE

    def _dispatch_reposition(self, origin: str, dest: str):
        """Create an empty deadhead flight origin->dest, launched now; the normal
        departure logic will consume an airframe at the origin next step."""
        on, dn = self.nodes[origin], self.nodes[dest]
        f = Flight(fid=self._next_fid, origin=origin, dest=dest, dep_time=self.t,
                   soc=self.ops.charge_target_soc, is_reposition=True)
        f.dest0 = dest
        f.dist_total = math.hypot(dn.x - on.x, dn.y - on.y)
        f.soc = self._soc_needed(f.dist_total)    # route-aware charge for the deadhead
        f.psi = math.atan2(dn.y - on.y, dn.x - on.x)
        f.route_psi = f.psi
        f.x, f.y = on.x, on.y
        f.route_ox, f.route_oy = on.x, on.y
        self.flights.append(f)
        self._next_fid += 1

    # ---- holding pattern (physically flown racetrack) ----------------------

    def _enter_hold(self, f: Flight, s0: float = 0.0):
        """Begin holding at the destination fix: anchor a racetrack oriented on
        the inbound course and start at the pattern entry (arc-length 0)."""
        node = self.nodes[f.dest]
        f.phase = Phase.TMA_HOLD
        f.hold_s = s0
        if self.sp.terminal_procedure:
            # the slotted pattern: the aircraft takes its slot's position
            f.hold_psi0 = node.appr_qdr
            if f.slot is not None:
                _, lvl, k = f.slot
                f.hold_s = self._slot_s(node, k, self.t)
                node.joiners.pop(f.fid, None)
        else:
            f.hold_psi0 = f.route_psi            # racetrack aligned to inbound course
        f.v = self.hold_v
        # Record the entry state ONCE. How much holding an aircraft can afford as
        # it joins the stack is the quantity a strategic layer has to respect:
        # a slot handed out beyond this is a slot the aircraft cannot keep.
        if f.soc_hold_entry is None:
            f.soc_hold_entry = f.soc
            f.hold_affordable_s = self.hold_endurance_s(f.soc, f.z)

    def _racetrack(self, s: float):
        """Local (x, y), tangent heading, and turn flag at arc-length `s` on the
        racetrack, entered at the origin (s=0) heading +x, flown per hold_direction.
        Two straight legs of length hold_Lg joined by two 180 deg turns of radius
        hold_R."""
        R, Lg = self.hold_R, self.hold_Lg
        arc = math.pi * R
        if s < Lg:                               # first straight leg
            x, y, h, turn = -Lg / 2 + s, R, 0.0, False
        elif s < Lg + arc:                       # first turn
            phi = math.pi / 2 - (s - Lg) / R
            x, y = Lg / 2 + R * math.cos(phi), R * math.sin(phi)
            h, turn = math.atan2(-math.cos(phi), math.sin(phi)), True
        elif s < 2 * Lg + arc:                   # second straight leg
            x, y, h, turn = Lg / 2 - (s - Lg - arc), -R, math.pi, False
        else:                                    # second turn
            phi = -math.pi / 2 - (s - 2 * Lg - arc) / R
            x, y = -Lg / 2 + R * math.cos(phi), R * math.sin(phi)
            h, turn = math.atan2(-math.cos(phi), math.sin(phi)), True
        x += Lg / 2                              # shift so s=0 sits at the fix
        y -= R
        if self.sp.hold_direction < 0:           # mirror to a left-hand pattern
            y, h = -y, -h
        return x, y, h, turn

    def endurance_s(self, f: Flight) -> float:
        """How long `f` can keep holding before it reaches its reserve floor [s].

        This is the quantity Chen et al. (ICNS 2024) call `d_max` and use as the
        latest-arrival constraint in their arrival-management MILP. There it is an
        input; here it is computed from the aircraft's actual state of charge and
        the real loiter power, which is what having an energy model buys.

        Holding is priced at wing-borne loiter power, not hover -- a tilt-rotor with
        a wing flies a racetrack at minimum-power speed, roughly 3.7x cheaper than
        hovering. Pricing it at hover would overstate the cost about fourfold."""
        margin = (f.soc - self.reserve) * self.usable_j
        if margin <= 0.0:
            return 0.0
        return margin / max(self.pt.p_loiter, 1.0)

    def _manage_terminals(self):
        """Terminal arrival sequencing. At each destination, order every inbound
        aircraft that is descending, holding, or on final approach and assign a
        stack level 0..n. Level 0 is the bottom -- next to land; higher levels hold
        above. Because the level is known before and during descent, an arrival
        levels off at its slot and steps down as the stack drains, rather than
        diving to the pad and climbing back up.

        ORDERING (`SimParams.arrival_priority`):

        "endurance" (default) -- least remaining holding time lands first. An
            aircraft with 8 minutes of margin is sequenced ahead of one with 40,
            regardless of who arrived first. This is the energy-coupled form of the
            rule every real terminal uses: low fuel gets priority.

        "fifo" -- order by commit time (top of descent). This was the previous
            behaviour and is kept for comparison, because the claim that energy
            ordering helps should be measurable rather than assumed. FIFO ignores
            state of charge entirely, so an aircraft at 22% SoC queues behind one at
            70% purely because the latter got there first.

        Aircraft already committed to a final approach stay at the bottom under
        either rule: re-sequencing an aircraft that is on short final would be
        neither realistic nor safe.
        """
        seq = (Phase.DESCENT, Phase.TMA_HOLD, Phase.APPROACH)
        by_fix: Dict[str, List[Flight]] = {}
        for f in self.flights:
            if f.phase in seq:
                by_fix.setdefault(f.dest, []).append(f)
        endurance = self.sp.arrival_priority == "endurance"
        for stack in by_fix.values():
            if endurance:
                # tie-break on commit time so the order is deterministic when two
                # aircraft have equal margin
                stack.sort(key=lambda f: (f.phase != Phase.APPROACH,
                                          self.endurance_s(f),
                                          f.commit_t if f.commit_t is not None else self.t))
            else:
                stack.sort(key=lambda f: (f.phase != Phase.APPROACH,
                                          f.commit_t if f.commit_t is not None else self.t))
            for level, f in enumerate(stack):
                f.arr_level = level
            # Queue deeper than the stack has levels: the surplus shares the top
            # level in trail. Recorded once per fix per occurrence so the
            # strategic layer can be judged on how often it lets this happen --
            # it is the airside equivalent of an oversold flight.
            depth = len(stack)
            if depth > self.tma_capacity:
                code = stack[0].dest
                if self._tma_over.get(code, 0) < depth:
                    self._tma_over[code] = depth
                    self._event("tma_oversubscribed", stack[-1],
                                depth=depth, capacity=self.tma_capacity)

    def _hold_alt(self, level: int) -> float:
        """Altitude of a stack level, CLAMPED to the stack that actually fits.

        `arr_level` is a queue position and is deliberately unbounded -- it is
        what orders the arrivals, and level 0 lands next. Mapping it straight
        onto an altitude ladder was the mistake: an eleven-deep queue became a
        holder at 1670 m, nearly four times the 450 m cruise base and squarely
        inside the cruise band, which is the one thing the level structure exists
        to prevent. Queue position beyond the top level now shares that level,
        in trail, where the tactical layer separates it like any other pair."""
        lvl = min(max(level, 0), self.tma_capacity - 1)
        return self.sp.hold_alt_agl_m + lvl * self.sp.hold_layer_m

    def _begin_approach(self, f: Flight, node: Node):
        """Clear the aircraft from the bottom of the stack onto a final approach:
        reserve the pad and fly a real descent from the hold altitude to the
        ground before touchdown."""
        f.phase = Phase.APPROACH
        f.bank = 0.0
        if self.sp.terminal_procedure:
            # Every approach first descends in the pattern to the approach
            # altitude, then flies to the IAF, then final (_propagate_approach).
            f.appr_leg = 0
        # R2/R4: reserve a pad for the whole approach, open-ended until
        # touchdown, so nobody else is cleared onto it. A flight that skipped
        # can_land (reserve reached en route, or holding exhausted) is a
        # priority arrival.
        priority = bool(f.diverting or f.hold_exhausted)
        f.fato_rec = self._reserve_fato(node, f, "arr", priority=priority)
        # An arrival entering the final is a movement in the vertiport's airspace,
        # so it starts the same clock a launch does -- see volume_clear_departures.
        node.last_move_t = self.t

    def _propagate_approach(self, f: Flight, dt: float):
        """Final approach: wing-borne descent flown IN toward the pad while above the
        transition altitude, then a straight-down vertical descent (transition-in)
        on the rotors to touchdown."""
        sp, ac, node = self.sp, self.m.ac, self.nodes[f.dest]
        if sp.terminal_procedure and f.appr_leg == 0:
            app_alt = self._app_alt()
            f.bank = 0.0
            # FROM THE EXIT TO THE IAF, descending from the holding level to
            # the approach altitude (one vertical minimum under the pattern).
            f.v = ac.v_descent
            dx, dy = node.iaf_x - f.x, node.iaf_y - f.y
            dist = math.hypot(dx, dy)
            step = f.v * dt
            if dist > step and dist > 1e-6:
                f.x += step * dx / dist
                f.y += step * dy / dist
                f.psi = math.atan2(dy, dx)
            else:
                f.x, f.y = node.iaf_x, node.iaf_y
                f.appr_leg = 1                   # established: turn onto final
                f.psi = self.final_course(node)
            f.z = max(app_alt, f.z - ac.rod_wing * dt)
            p = self.pt.cruise(f.v, 0.0, f.z)
            f.p_now = p
            f.soc -= p * dt / self.usable_j
            f.energy_j += p * dt
            if f.soc <= self.m.bat.soc_floor:
                f.phase = Phase.DIVERTED
                f.divert_reason = "energy (approach)"
                self._close_fato(f, node, at_touchdown=False)      # R5
                self._event("divert_enroute", f)
            return
        if f.z > sp.alt_transition_m:            # wing-borne, still flying in
            # Descent speed down to alt_decel, then a decelerating low-speed
            # descent. The deceleration is the VEHICLE's, accel_transition -- an
            # earlier cut ramped speed linearly with altitude, which worked out at
            # 2.67 m/s^2 against a 1.50 m/s^2 limit.
            dx, dy = node.x - f.x, node.y - f.y
            dist = math.hypot(dx, dy)
            if sp.terminal_procedure:
                # FINAL BY DISTANCE, not altitude. Final now starts low (the
                # approach altitude, below alt_decel), so the altitude rules
                # below decelerated at the IAF and came to a hover ~2.5 km
                # out -- and the vertical descent then put the aircraft on the
                # pad in one step. Hold descent speed until the stopping
                # distance, and glide so as to reach the transition altitude
                # there.
                d_stop = f.v * f.v / (2.0 * ac.accel_transition)
                if dist <= d_stop + f.v * dt:
                    f.v = max(f.v - ac.accel_transition * dt, 0.0)
                else:
                    f.v = ac.v_descent
                t_go = max((dist - d_stop) / max(f.v, 1.0), dt)
                rate = min(ac.rod_wing, (f.z - sp.alt_transition_m) / t_go)
            else:
                if f.z <= ac.alt_decel:
                    f.v = max(f.v - ac.accel_transition * dt, 0.0)
                else:
                    f.v = ac.v_descent
                rate = ac.rod_wing
            step = f.v * dt
            if dist > step and dist > 1e-6:
                f.x += step * dx / dist
                f.y += step * dy / dist
                f.psi = math.atan2(dy, dx)
            else:
                f.x, f.y = node.x, node.y
            f.z = max(sp.alt_transition_m, f.z - rate * dt)
            p = self.pt.descending(f.v, 0.0, f.z)
        elif f.v > 0.5:
            # WING-BORNE DECELERATION TO HOVER, level at the transition altitude.
            # The reference profile decelerates to hover AT 100 ft before any
            # vertical descent; the band above cannot absorb all of it within the
            # vehicle's deceleration limit (65 -> 28 m/s is all it has room for),
            # so the remainder is flown off here. Power is level-flight power at the
            # current speed, which climbs toward hover as the wing stops working.
            f.v = max(f.v - ac.accel_transition * dt, 0.0)
            dx, dy = node.x - f.x, node.y - f.y
            dist = math.hypot(dx, dy)
            step = f.v * dt
            if dist > step and dist > 1e-6:
                f.x += step * dx / dist
                f.y += step * dy / dist
                f.psi = math.atan2(dy, dx)
            else:
                f.x, f.y = node.x, node.y
            p = self.pt.cruise(f.v, 0.0, f.z)
        else:                                    # vertical descent to the pad
            f.x, f.y, f.v = node.x, node.y, 0.0
            f.z = max(0.0, f.z - ac.rod_vertical * dt)   # descent rate, not climb
            p = self.pt.vertical_descent(f.z)
        f.p_now = p
        f.soc -= p * dt / self.usable_j
        f.energy_j += p * dt
        # on final approach the aircraft is committed to the pad (seconds away): it
        # lands or it doesn't. Diverting AWAY here is never right -- whether it is a
        # normal arrival, a priority-landing holder spending its reserve, or an
        # aircraft that already diverted to this alternate -- so only fail at the
        # hard battery floor.
        if f.soc <= self.m.bat.soc_floor:
            f.phase = Phase.DIVERTED
            f.divert_reason = "energy (reserve spent)" if f.diverting else "energy (approach)"
            self._close_fato(f, node, at_touchdown=False)          # R5
            self._event("divert_enroute", f)
            return
        if f.z <= 1.0:
            self._land(f, node)

    def _propagate_terminal(self, f: Flight, dt: float):
        """Terminal arrival (terminal procedure): fly the fixes from _term_route
        to the gate, descending to the slot's level, at the speed that meets the
        slot there (1.2 x stall to descent speed). At the gate it is in its slot
        and holding. Phase stays DESCENT; the tactical layer leaves it to the
        procedure while it has a slot (traffic outside the procedure gives way)."""
        sp, ac = self.sp, self.m.ac
        node = self.nodes[f.dest]
        f.phase = Phase.DESCENT
        if f.slot is None:
            self._assign_slot(f, node)
        v_lo = sp.v_min_frac_stall * ac.v_stall
        L = self._path_len(f)
        if f.slot is not None and not self._join_fixed(f) and len(f.term_wps) >= 2:
            # RE-PLAN if a manoeuvre (or anything else) has put the slot out of
            # reach of the speed range: take the best slot from here instead
            J0 = self._carousel(node)["J"]
            t_pre = f.slot_t - J0 / self.hold_v - self.t
            if t_pre <= dt or not (v_lo <= (L - J0) / t_pre <= ac.v_descent):
                self._free_slot(f)
                self._assign_slot(f, node)
        if f.slot is not None:
            # meter to the PRE-POINT, arriving at holding speed, then fly the
            # join leg in step with the slot (trimmed by +-10% to null the error)
            J = self._carousel(node)["J"]
            tau = f.slot_t - self.t
            if len(f.term_wps) == 1:
                v_t = min(max(L / max(tau, dt), 0.85 * self.hold_v), 1.15 * self.hold_v)
            else:
                v_t = min(max((L - J) / max(tau - J / self.hold_v, dt), v_lo),
                          ac.v_descent)
                # arrive at the pre-point AT holding speed: start slowing in time
                d_pre = L - J
                if f.v > self.hold_v and d_pre <= (
                        (f.v ** 2 - self.hold_v ** 2) / (2.0 * ac.accel_transition)
                        + f.v * dt):
                    v_t = min(v_t, self.hold_v)
        else:
            v_t = v_lo                          # no free slot yet: slowest
        fixed_now = self._join_fixed(f)
        if f.res_speed is not None and not fixed_now:
            v_t = f.res_speed                   # a tactical manoeuvre, far out
        dv = ac.accel_transition * dt
        f.v = min(f.v + dv, v_t) if f.v < v_t else max(f.v - dv, v_t)
        tx, ty = f.term_wps[0]
        if fixed_now or self.t - f.last_conflict_t > sp.resume_holdoff_s:
            f.res_track = f.res_speed = f.res_vs = None
        f.psi = (f.res_track if f.res_track is not None
                 else math.atan2(ty - f.y, tx - f.x))
        f.bank = 0.0
        target = self._level_alt(f.slot[1] if f.slot is not None
                                 else len(node.slots) - 1)
        # DESCEND LATE: on a path that reaches the level at the pre-point,
        # so a joiner does not fly kilometres at the holding level through
        # other traffic (a neighbouring vertiport's arrivals and departures)
        L_pre = max(L - self._carousel(node)["J"], 0.0)
        z_path = target + 0.85 * L_pre * ac.rod_wing / max(f.v, 1.0)
        if f.z > target:
            target = max(target, min(f.z, z_path))
        if f.z > target:
            f.z = max(target, f.z - ac.rod_wing * dt)
            p = self.pt.descending(f.v, 0.0, f.z)
        else:
            f.z = min(target, f.z + ac.roc_wing * dt)
            p = self.pt.cruise(f.v, 0.0, f.z)
        f.gs = self._ground_speed(f)
        step = f.gs * dt
        f.p_now = p
        f.soc -= p * dt / self.usable_j
        f.energy_j += p * dt
        if f.soc <= self.m.bat.soc_floor:
            f.phase = Phase.DIVERTED
            f.term_wps = []
            self._free_slot(f)
            f.divert_reason = ("energy (reserve spent)" if f.diverting
                               else "energy (terminal)")
            self._event("divert_enroute", f)
            return
        # fly the step along the fixes, turning at each
        left = step
        while left > 0.0 and f.term_wps:
            tx, ty = f.term_wps[0]
            d = math.hypot(tx - f.x, ty - f.y)
            if f.res_track is not None:
                f.x += left * math.cos(f.psi)
                f.y += left * math.sin(f.psi)
                break
            if d > left:
                f.x += left * (tx - f.x) / d
                f.y += left * (ty - f.y) / d
                f.psi = math.atan2(ty - f.y, tx - f.x)
                break
            f.x, f.y = tx, ty
            left -= d
            f.term_wps.pop(0)
        if not f.term_wps:
            # AT THE GATE: in the slot. The miss is how far the slot is from
            # the aircraft, i.e. how well the metering worked.
            if f.slot is None:
                self._assign_slot(f, node)   # last chance; else join behind
            if f.slot is None:
                self._event("stack_full", f)
                f.phase = Phase.DESCENT
                f.term_wps = [self._xy(node, *self._carousel(node)["gates"]["A"]["pre"]),
                              self._xy(node, *self._carousel(node)["gates"]["A"]["gate"])]
                f.slot_gate = "A"
                return
            _, lvl, k = f.slot
            # along-track miss: where the aircraft would be with the rest of
            # this step flown on round the pattern, against its slot
            c = self._carousel(node)
            s_ac = c["gates"][f.slot_gate]["s"] + max(left, 0.0)
            d = (self._slot_s(node, k, self.t + dt) - s_ac) % c["Pl"]
            miss = min(d, c["Pl"] - d)
            if miss > 0.5 * c["dS"] and self.sp.gate_nearest_slot:
                # FAR FROM ITS SLOT (rare: a slot assigned at the gate after the
                # planned one was released). Entering would snap the aircraft
                # onto the slot -- a jump of up to half a lap. Take the free slot
                # on the same level nearest to where the aircraft actually is
                # instead; keep the old one only if none is nearer.
                best = None
                for kk in range(c["N"]):
                    if node.slots[lvl][kk] is not None and kk != k:
                        continue
                    dd = (self._slot_s(node, kk, self.t + dt) - s_ac) % c["Pl"]
                    mm = min(dd, c["Pl"] - dd)
                    if best is None or mm < best[0]:
                        best = (mm, kk)
                if best is not None and best[1] != k and best[0] < miss:
                    self._free_slot(f)
                    node.slots[lvl][best[1]] = f.fid
                    f.slot = (node.code, lvl, best[1])
                    miss = best[0]
            self.slot_miss.append(miss)
            if miss > 0.5 * c["dS"]:
                self._event("slot_miss", f, miss_m=round(miss, 1))
            self._enter_hold(f)

    def _release_ok(self, f: Flight, node: Node, x: float, y: float) -> bool:
        """May this holder, on the inbound leg at (x, y), leave for the IAF?"""
        d_from = math.hypot(node.iaf_x - x, node.iaf_y - y) + self.sp.iaf_dist_m
        if f.fid in node.priority_wait:
            return self._fato_free(node) and self._approach_spacing_ok(node, d_from)
        return self.can_land(node, d_from)

    # Time-based spacing on the approach. Distances do not separate an
    # aircraft from one that is slowing to a hover over the pad; times do.
    def _ttg(self, d: float, v: float = None, z: float = None) -> float:
        """Time to touchdown from `d` metres of approach path to go: descent
        speed to the stopping distance, decelerate, vertical descent."""
        ac = self.m.ac
        vd, a = ac.v_descent, ac.accel_transition
        d_stop = vd * vd / (2.0 * a)
        t_v = self.sp.alt_transition_m / max(ac.rod_vertical, 1e-3)
        if v is not None and d <= 1.0 and v < 0.5:          # in the vertical descent
            return max(z or 0.0, 0.0) / max(ac.rod_vertical, 1e-3)
        if d > d_stop:
            return (d - d_stop) / vd + vd / a + t_v
        vv = v if v is not None else math.sqrt(2.0 * a * max(d, 0.0))
        return vv / a + t_v

    def _appr_togo(self, g: Flight, node: Node) -> float:
        """Approach path to go [m] for an aircraft on approach to node."""
        if g.appr_leg == 0:
            return math.hypot(node.iaf_x - g.x, node.iaf_y - g.y) + self.sp.iaf_dist_m
        return math.hypot(node.x - g.x, node.y - g.y)

    def _appr_ttg(self, g: Flight, node: Node) -> float:
        d = self._appr_togo(g, node)
        return self._ttg(d, g.v if g.appr_leg == 1 else None, g.z)

    def _t_to_radius(self, d_from: float, r: float) -> float:
        """Time to fly the approach from d_from metres to go until r to go."""
        return max(self._ttg(d_from) - self._ttg(r), 0.0)

    def _exit_togo(self, node: Node) -> float:
        c = self._carousel(node)
        xx, xy = self._xy(node, c["Ux"], c["Win"])
        return math.hypot(node.iaf_x - xx, node.iaf_y - xy) + self.sp.iaf_dist_m

    def _dep_clear_time(self) -> float:
        """Lift-off to the interlock radius: vertical climb, then the
        transition acceleration to climb speed."""
        ac, sp = self.m.ac, self.sp
        r = sp.pad_interlock_lat * sp.sep_lateral_m
        a, vc = ac.accel_transition, ac.v_climb
        t_v = sp.alt_transition_m / max(ac.roc_vertical, 1e-3)
        s_acc = vc * vc / (2.0 * a)
        t_h = math.sqrt(2.0 * r / a) if r <= s_acc else vc / a + (r - s_acc) / vc
        return t_v + t_h

    def _approach_spacing_ok(self, node: Node, d_from: float = None) -> bool:
        """Release from the exit: at most n_fato on the approach, every one
        ahead DOWN before this one comes within 1.1 lateral minima of the pad,
        and no departure still inside the interlock radius when it gets there."""
        sp = self.sp
        margin = 2.0 * sp.dt
        on_appr = [g for g in self.flights
                   if g.dest == node.code and g.phase is Phase.APPROACH]
        if len(on_appr) >= max(self.ops.n_fato, 1):
            return False
        dX = self._exit_togo(node) if d_from is None else d_from
        t_near = self._t_to_radius(dX, 1.1 * sp.sep_lateral_m)
        for g in on_appr:
            if self._appr_ttg(g, node) + margin > t_near:
                return False
        r_int = sp.pad_interlock_lat * sp.sep_lateral_m
        t_int = self._t_to_radius(dX, r_int)
        t_dc = self._dep_clear_time()
        for g in self.flights:
            if (g.origin == node.code and g.phase is Phase.CLIMB
                    and g.t_dep_actual is not None
                    and math.hypot(g.x - node.x, g.y - node.y) < r_int):
                if max(t_dc - (self.t - g.t_dep_actual), 0.0) + margin > t_int:
                    return False
        return True

    def _propagate_carousel(self, f: Flight, dt: float):
        """Hold in the slot: move with it round the pattern, step down to the
        level below when that slot is free, and leave ONLY at the exit (end of
        the inbound leg), on level 0, when cleared. Reaching the reserve makes
        the aircraft a priority arrival: once on level 0 it is next to land
        (priority_wait closes everything else at this vertiport) and leaves at
        its next pass of the exit with a FATO free."""
        sp, ac = self.sp, self.m.ac
        node = self.nodes[f.dest]
        c = self._carousel(node)
        if f.slot is None or f.slot[0] != node.code:
            # should not happen; keep it flying the pattern from where it is
            self._free_slot(f)
            f.slot_gate = f.slot_gate or "A"
            self._assign_slot(f, node)
            if f.slot is None:
                return
        code, lvl, k = f.slot
        f.v = self.hold_v
        s_prev = f.hold_s
        f.hold_s = self._slot_s(node, k, self.t + dt)
        f.x, f.y, f.psi, on_turn = self._cpose(node, f.hold_s)
        f.gs = self.hold_v
        bank = min(math.atan(self.hold_v ** 2 / (G0 * c["R"])), ac.bank_max) if on_turn else 0.0
        f.bank = bank
        # the stack drains downward, slot by slot, in the same column
        # (never on the inbound leg -- the exit window -- nor in the 900 m
        # after it, where the aircraft that vacated the slot below is
        # descending away under it)
        past_exit = (f.hold_s - c["sX"]) % c["Pl"]
        if (lvl > 0 and node.slots[lvl - 1][k] is None
                and sp.term_slot_spacing_lat * sp.sep_lateral_m <= past_exit
                <= c["Pl"] - c["sX"]):
            node.slots[lvl][k] = None
            node.slots[lvl - 1][k] = f.fid
            lvl -= 1
            f.slot = (code, lvl, k)
        target = self._level_alt(lvl)
        if f.z > target:
            f.z = max(target, f.z - ac.rod_wing * dt)
        elif f.z < target:
            f.z = min(target, f.z + ac.roc_wing * dt)
        p = self.pt.loiter(bank, f.z)
        f.hold_time += dt
        f.p_now = p
        f.soc -= p * dt / self.usable_j
        f.energy_j += p * dt
        f.hold_energy_j += p * dt
        left = self.hold_left_s(f)
        if f.hold_left_worst_s is None or left < f.hold_left_worst_s:
            f.hold_left_worst_s = left
        if f.soc <= self.reserve or f.diverting:
            if not f.hold_exhausted and not f.diverting:
                self._event("hold_exhausted", f,
                            hold_min=round(f.hold_time / 60.0, 2),
                            hold_kwh=round(f.hold_energy_j / 3.6e6, 3))
                f.hold_exhausted = True
            if f.soc <= self.m.bat.soc_floor:
                node.priority_wait.discard(f.fid)
                self._free_slot(f)
                f.phase = Phase.DIVERTED
                f.divert_reason = "energy (reserve spent)"
                self._event("divert_enroute", f)
                return
            if lvl == 0 and f.fid not in node.priority_wait:
                node.priority_wait.add(f.fid)
                self._event("priority_wait", f)
        # THE EXIT WINDOW is the inbound leg (s from 0 to sX): it points at
        # the pad, so a cleared holder leaves it with a turn of 13-30 degrees
        # toward the IAF, never back across the pattern. On level 0, settled,
        # cleared; otherwise it flies on round and tries again next lap.
        on_inbound = f.hold_s <= c["sX"]
        if (on_inbound and lvl == 0 and abs(f.z - sp.hold_alt_agl_m) < 1.0
                and self._release_ok(f, node, f.x, f.y)):
            node.priority_wait.discard(f.fid)
            self._free_slot(f)
            f.bank = 0.0
            self._begin_approach(f, node)

    def _propagate_hold(self, f: Flight, dt: float):
        """Fly one step of the racetrack: advance along the pattern at loiter
        speed, settle toward the assigned stack level, price the loiter (banked
        in the turns), and start a final approach once at the bottom of the
        stack with a free pad."""
        if self.sp.terminal_procedure:
            self._propagate_carousel(f, dt)
            return
        sp, ac = self.sp, self.m.ac
        node = self.nodes[f.dest]

        # WIND IN THE HOLD. The pattern is flown over the GROUND -- position is
        # set from the racetrack geometry below -- so both how fast the aircraft
        # works round it and the bank it needs are governed by GROUND speed, not
        # airspeed. Both were taken from airspeed, which meant a holding aircraft
        # felt no wind at all: it worked the pattern at the same rate and banked
        # the same amount whatever the air was doing. Holding is where the
        # reserve is spent, so that omission flattered every reserve figure
        # quoted under wind.
        #
        # In still air ground speed equals airspeed and nothing below changes.
        f.v = self.hold_v
        # Solve the triangle for the course the aircraft is on NOW, before
        # stepping it: the racetrack IS the course, and _ground_speed crabs onto
        # whatever course it is handed.
        f.psi = self._racetrack(f.hold_s)[2] + f.hold_psi0
        gs_hold = self._ground_speed(f)
        f.gs = gs_hold
        f.hold_s = (f.hold_s + gs_hold * dt) % self.hold_P
        f.x, f.y, f.psi, on_turn = self._hold_pose(f, node)
        # Holding a GROUND radius at ground speed GS needs atan(GS^2 / gR). Going
        # downwind GS is airspeed plus the tailwind, and the turn tightens
        # accordingly -- which is the real cost of holding in wind, paid as
        # induced drag rather than as extra time.
        bank = math.atan(gs_hold ** 2 / (G0 * self.hold_R)) if on_turn else 0.0
        over = bank > ac.bank_max
        if over:
            # Cannot hold the published radius at this ground speed. The aircraft
            # flies the limit and the pattern widens; recorded rather than hidden
            # because it means the hold is no longer where the chart says.
            bank = ac.bank_max
            if not getattr(f, "_hold_wind_warned", False):
                f._hold_wind_warned = True
                self._event("hold_wind_limited", f,
                            gs_kt=round(gs_hold / 0.514444, 1),
                            bank_deg=round(math.degrees(ac.bank_max), 1))
        f.bank = self.sp.hold_direction * bank

        # settle toward the assigned level (steps down as the stack drains)
        target = self._hold_alt(f.arr_level)
        if f.z < target:
            f.z = min(target, f.z + ac.roc_wing * dt)
        elif f.z > target:
            f.z = max(target, f.z - ac.rod_wing * dt)

        p = self.pt.loiter(bank, f.z)
        f.hold_time += dt
        f.p_now = p
        f.soc -= p * dt / self.usable_j
        f.energy_j += p * dt
        f.hold_energy_j += p * dt
        # Low-water mark in the unit that matters: not "how much charge is left"
        # but "how much more HOLDING that buys". Recorded while holding, so it
        # answers how close the stack came to forcing this aircraft down.
        left = self.hold_left_s(f)
        if f.hold_left_worst_s is None or left < f.hold_left_worst_s:
            f.hold_left_worst_s = left

        # low on hold time: this aircraft is ALREADY over its destination, so the
        # cheap, safe action is to land HERE with priority -- not fly off to an
        # alternate (that only makes sense for a fuel-short aircraft still en route,
        # far from any pad). Jump to the bottom of the stack and start the approach
        # now, an emergency clearance that bypasses the normal pad/queue gating.
        if f.soc <= self.reserve or (sp.terminal_procedure and f.diverting):
            # Out of DISCRETIONARY energy: everything left is the diversion
            # reserve. The aircraft is forced down out of turn, which is the
            # clearest evidence the arrival stack is oversubscribed -- so it is
            # now counted and emitted rather than happening silently.
            f.arr_level = 0
            if not f.hold_exhausted and not f.diverting:
                self._event("hold_exhausted", f,
                            hold_min=round(f.hold_time / 60.0, 2),
                            hold_kwh=round(f.hold_energy_j / 3.6e6, 3))
            f.hold_exhausted = not f.diverting or f.hold_exhausted
            if sp.terminal_procedure:
                # PRIORITY WITHOUT DOUBLE-BOOKING. The aircraft is next, ahead
                # of every ordinary arrival and departure here (priority_wait
                # closes can_land and can_depart), but it waits for a FATO to
                # come free instead of taking one that is reserved. It keeps
                # holding, on its reserve, until then; at the battery floor it
                # is lost as anywhere else.
                if f.soc <= self.m.bat.soc_floor:
                    node.priority_wait.discard(f.fid)
                    f.phase = Phase.DIVERTED
                    f.divert_reason = "energy (reserve spent)"
                    self._event("divert_enroute", f)
                    return
                if not self._fato_free(node):
                    if f.fid not in node.priority_wait:
                        node.priority_wait.add(f.fid)
                        self._event("priority_wait", f)
                    return
                node.priority_wait.discard(f.fid)
            self._begin_approach(f, node)
            return
        # bottom of the stack, settled at the base level, with a free pad -> land
        if (f.arr_level == 0 and abs(f.z - sp.hold_alt_agl_m) < 1.0
                and self.can_land(node)):
            # NO RTA GATE HERE, deliberately. Holding a holder back to its
            # scheduled slot was tried and is a measured regression: it raised
            # mean holding from 3.3 to 7.2 min and reserve exhaustions from 9 to
            # 36 while leaving intrusions unchanged, because a holder is already
            # AT the merge and the approach-path check below is the real
            # constraint. Reserve spent waiting for a slot buys nothing that
            # can_land does not already enforce.
            self._begin_approach(f, node)

    # ---- reporting ---------------------------------------------------------
    def _hold_stats(self, F: List[Flight]) -> dict:
        """How hard holding is leaning on the reserve.

        `mean_hold_s` averages over every demand flight, most of which never
        hold, so it dilutes toward zero and says little about the aircraft that
        DO hold. Everything here is conditional on having held, plus the tail,
        which is what sizes the reserve -- a mean of 11 min with a maximum of 38
        is a different design problem from a mean of 11 with a maximum of 13.

        The endurance figures are the capability side of the same question: how
        long the pattern CAN be flown, so that holding observed can be read
        against holding affordable."""
        held = [f for f in F if f.hold_time > 0.0]
        p_hold = self.hold_power_w()
        # Capability: from a nominal 90% departure and from the mean SoC actually
        # seen on arrival, how much holding is affordable before the reserve.
        arr = [f.soc_arr for f in F if f.soc_arr is not None]
        soc_arr = float(np.mean(arr)) if arr else float("nan")
        out = dict(
            hold_power_kw=round(p_hold / 1000.0, 1),
            hold_kwh_per_min=round(p_hold * 60.0 / 3.6e6, 4),
            # how long a hold can last: discretionary charge / burn rate
            hold_endurance_full_min=round(self.hold_endurance_s(0.90) / 60.0, 1),
            hold_endurance_floor_min=round(
                self.hold_endurance_s(0.90, to_floor=True) / 60.0, 1),
            n_held=len(held),
            frac_held=round(len(held) / len(F), 4) if F else 0.0,
            n_hold_exhausted=sum(1 for f in F if f.hold_exhausted),
            # Flights that crossed the reserve floor at any point, whether or not
            # they were holding at the time. n_hold_exhausted is the subset that
            # was forced out of the pattern by it; this is the full exposure, and
            # it is the number an operator would be asked about.
            n_reserve_breach=sum(1 for f in F if f.reserve_breach_t is not None),
            tma_capacity=self.tma_capacity,
            hold_base_m=round(self.sp.hold_alt_agl_m, 1),
            hold_top_m=round(self.hold_top_m, 1),
            hold_clearance_m=round(self.sp.fl_base_m - self.hold_top_m, 1),
            # how far past its level structure the busiest stack was driven
            tma_depth_max=max(self._tma_over.values(), default=self.tma_capacity),
            n_tma_oversubscribed=sum(1 for e in self.events
                                     if e["kind"] == "tma_oversubscribed"),
        )
        if not np.isnan(soc_arr):
            # NOT "endurance on arrival in the terminal area": soc_arr is taken at
            # TOUCHDOWN, so this is the holding still in the tank once the flight
            # is already down -- the residual margin, which is what a late
            # go-around would have to come out of.
            out["hold_left_at_touchdown_min"] = round(
                self.hold_endurance_s(soc_arr) / 60.0, 1)
        aff = [f.hold_affordable_s for f in F if f.hold_affordable_s is not None]
        if aff:
            a = np.array(aff, dtype=float)
            out.update(
                # the budget side: what the aircraft could afford as it joined
                hold_affordable_mean_min=round(float(a.mean()) / 60.0, 2),
                hold_affordable_p10_min=round(float(np.percentile(a, 10)) / 60.0, 2),
                hold_affordable_min_min=round(float(a.min()) / 60.0, 2),
            )
        if held:
            h = np.array([f.hold_time for f in held], dtype=float)
            e = np.array([f.hold_energy_j for f in held], dtype=float)
            tot = np.array([f.energy_j for f in held], dtype=float)
            worst = np.array([f.hold_left_worst_s for f in held
                              if f.hold_left_worst_s is not None], dtype=float)
            out.update(
                hold_mean_min=round(float(h.mean()) / 60.0, 2),
                hold_sd_min=round(float(h.std()) / 60.0, 2),
                hold_p50_min=round(float(np.percentile(h, 50)) / 60.0, 2),
                hold_p90_min=round(float(np.percentile(h, 90)) / 60.0, 2),
                hold_max_min=round(float(h.max()) / 60.0, 2),
                hold_kwh_mean=round(float(e.mean()) / 3.6e6, 3),
                hold_kwh_max=round(float(e.max()) / 3.6e6, 3),
                # the headline: what share of the energy a holding flight burns
                # is spent going nowhere
                hold_energy_frac=round(float((e / np.maximum(tot, 1.0)).mean()), 4),
                # and what share of the whole usable pack that is
                hold_pack_frac=round(float(e.mean() / self.usable_j), 4),
                # tail risk: the least holding any flight had left, and how much
                # of the fleet got within 5 minutes of being forced down
                hold_left_worst_min=(round(float(worst.min()) / 60.0, 2)
                                     if len(worst) else None),
                hold_left_p10_min=(round(float(np.percentile(worst, 10)) / 60.0, 2)
                                   if len(worst) else None),
                n_hold_left_under_5min=int((worst < 300.0).sum()) if len(worst) else 0,
            )
        return out

    def _flight_by_fid(self, fid: int) -> "Flight":
        if getattr(self, "_fid_index", None) is None or len(self._fid_index) != len(self.flights):
            self._fid_index = {f.fid: f for f in self.flights}
        return self._fid_index[fid]

    def _fato_overlap_seconds(self) -> float:
        """Total time priority reservations overlapped another reservation on
        the same FATO. An open reservation counts up to the current time."""
        by_pad = {}
        for r in self.fato_history:
            by_pad.setdefault((r["node"], r["pad"]), []).append(r)
        tot = 0.0
        for recs in by_pad.values():
            for r in recs:
                if not r["overlap"]:
                    continue
                r_end = self.t if r["end"] is None else r["end"]
                for q in recs:
                    if q is r:
                        continue
                    q_end = self.t if q["end"] is None else q["end"]
                    lo, hi = max(r["start"], q["start"]), min(r_end, q_end)
                    if hi > lo:
                        tot += hi - lo
        return tot

    @staticmethod
    def _landed_at_requested(f: "Flight") -> bool:
        """Touched down (and was not removed) at the originally requested
        destination. This, not the `diverting` flag, defines a served flight."""
        return (f.t_arr is not None and f.phase != Phase.DIVERTED
                and f.dest == (f.dest0 or f.dest))

    def summary(self) -> dict:
        # headline metrics are about DEMAND flights; empty deadheads are overhead
        F = [f for f in self.flights if not f.is_reposition]
        repo = [f for f in self.flights if f.is_reposition]
        # "served" = landed at the ORIGINAL requested destination (turnaround-safe
        # via t_arr), however it got there. A flight that reached its reserve en
        # route and was cleared straight in to its own destination SERVED its
        # demand (it is counted separately as n_reserve_priority); only a landing
        # at a DIFFERENT vertiport is a diversion (recovered at an alternate).
        # Classifying by the `diverting` flag instead dropped those destination
        # landings from served and from every arrival-reserve statistic.
        served = [f for f in F if self._landed_at_requested(f)]
        arrived = served                          # backward-compatible alias
        turning = [f for f in F if f.phase == Phase.GROUND]
        div_lost = [f for f in F if f.phase == Phase.DIVERTED]      # removed from sim
        div_alt = [f for f in F if f.t_arr is not None and f.phase != Phase.DIVERTED
                   and not self._landed_at_requested(f)]           # landed elsewhere
        div = div_lost + div_alt
        # diversion breakdown by cause
        def _n(reason): return sum(1 for f in div if f.divert_reason == reason)
        res = sum(f.n_resolutions for f in self.flights)
        los = sum(f.los_events for f in self.flights)
        me = [f.manoeuvre_energy_j for f in self.flights if f.manoeuvre_energy_j > 0]
        # WHY each loss of separation happened. This is the task's central claim:
        # some conflicts are unresolvable not because the manoeuvre is unreachable
        # (kinematic) but because the aircraft cannot AFFORD it against the reserve
        # floor (energy). Splitting the count is what makes that claim measurable
        # rather than inferred -- see docs/ASSUMPTIONS.md sec 8b.
        def _ev(kind): return sum(1 for e in self.events if e["kind"] == kind)
        # PER-CONFLICT count. n_los above is per AIRCRAFT (the convention in the
        # DAA literature), so a cooperative resolver that commands BOTH aircraft
        # logs two events for one conflict and looks twice as bad as a single-ship
        # one. De-duplicating by aircraft pair makes the two comparable.
        _pairs = {frozenset((e["fid"], e["other"])) for e in self.events
                  if str(e["kind"]).startswith("los") and e.get("other") is not None}
        los_energy, los_kin = _ev("los_energy"), _ev("los_kinematic")
        los_none = _ev("los_no_tactical")
        return dict(
            n_flights=len(F), n_done=len(served), n_diverted=len(div),
            n_turning_around=len(turning),
            n_divert_alternate=len(div_alt),      # landed at a DIFFERENT vertiport
            # ---- reserve and priority counts: each with an explicit population ----
            # served DEMAND flights whose SoC reached the reserve en route (then
            # cleared straight in to their requested destination)
            n_served_reserve_enroute=sum(1 for f in served if f.reserve_priority),
            n_reserve_priority=sum(1 for f in served if f.reserve_priority),  # old name, same count
            # (n_hold_exhausted above: DEMAND flights whose SoC reached the
            #  reserve while holding, forced out of the stack with priority)
            # priority ARRIVALS (all flights; repositioning legs included, of
            # which there are none with an unlimited fleet) assigned a FATO that
            # was still reserved: one count per arriving flight, not per pair
            n_fato_priority_overlap=self.n_fato_priority_overlap,
            n_fato_priority_overlap_demand=sum(
                1 for r in self.fato_history if r["overlap"]
                and not self._flight_by_fid(r["fid"]).is_reposition),
            # total time [s] those priority reservations overlapped another
            # reservation on the same FATO
            fato_priority_overlap_s=self._fato_overlap_seconds(),
            n_fato_ordinary_overlap=self.n_fato_ordinary_overlap,   # must be 0
            n_gate_overflow=self.n_gate_overflow,
            slot_miss_p95_m=(float(np.percentile(self.slot_miss, 95)) if self.slot_miss else None),
            slot_miss_max_m=(max(self.slot_miss) if self.slot_miss else None),
            n_slot_miss=sum(1 for e in self.events if e["kind"] == "slot_miss"),
            n_stack_full=sum(1 for e in self.events if e["kind"] == "stack_full"),
            n_divert_lost=len(div_lost),          # removed (no reachable pad / reserve spent)
            n_divert_energy=_n("energy (no alternate)") + _n("energy (reserve spent)")
            + _n("energy (holding)") + _n("energy (approach)"),
            n_divert_ground_cap=_n("ground delay cap"),
            n_no_aircraft=sum(1 for f in div if f.divert_reason == "no aircraft (fleet)"),
            n_reposition=len(repo),
            n_reposition_done=sum(1 for f in repo if f.t_arr is not None
                                  and f.phase != Phase.DIVERTED),
            divert_rate=len(div) / max(len(F), 1),
            n_resolutions=res, n_los=los,
            resolution_rate=res / max(res + los, 1),
            n_los_pairs=len(_pairs),        # distinct aircraft PAIRS left unresolved
            n_intrusions=len(self._intrusions),   # MEASURED separation violations
            n_los_energy=los_energy,        # manoeuvre existed but was unaffordable
            n_los_kinematic=los_kin,        # manoeuvre was not reachable in time
            n_los_no_tactical=los_none,     # resolver declined to command anything
            los_energy_frac=los_energy / max(los, 1),
            mean_ground_delay_s=float(np.mean([f.ground_delay for f in F])) if F else 0.0,
            mean_strategic_delay_s=float(np.mean([f.strategic_delay_s for f in F])) if F else 0.0,
            mean_hold_s=float(np.mean([f.hold_time for f in F])) if F else 0.0,
            **self._hold_stats(F),
            soc_arr_mean=float(np.mean([f.soc_arr for f in arrived])) if arrived else float("nan"),
            soc_min_mean=float(np.mean([f.soc_min for f in arrived])) if arrived else float("nan"),
            mean_energy_kwh=float(np.mean([f.energy_j for f in arrived])) / 3.6e6 if arrived else 0.0,
            manoeuvre_energy_wh=float(np.mean(me)) / 3600.0 if me else 0.0,
            manoeuvre_energy_pct=(100 * float(np.sum(me)) /
                                  max(float(np.sum([f.energy_j for f in F])), 1.0)),
            mean_block_min=float(np.mean([(f.t_arr - f.t_dep_actual) / 60
                                          for f in arrived if f.t_arr and f.t_dep_actual]))
            if arrived else 0.0,
        )

    def log_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)

    def events_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.events)

    def tracks_df(self) -> pd.DataFrame:
        """Recorded airborne states, with stable columns even when empty."""
        return pd.DataFrame(self.tracks,
                            columns=["t", "fid", "x", "y", "z", "phase", "soc", "bank"])

    def node_xy(self) -> pd.DataFrame:
        """Vertiport locations in the simulation's local ENU frame."""
        return pd.DataFrame((dict(code=n.code, x=n.x, y=n.y)
                             for n in self.nodes.values()),
                            columns=["code", "x", "y"])

    def executed_schedule(self) -> pd.DataFrame:
        """The OUTPUT schedule: what the deconfliction actually produced, one row
        per flight, alongside what was REQUESTED. This is the deliverable that
        answers 'a revised schedule due to conflict resolution?' -- yes: the
        strategic layer revises departure times (a ground-delay program) and the
        tactical layer amends trajectories (extra path/energy); both show up here
        as the delta from the filed request.

        Columns (per flight/leg):
          requested_dep, actual_dep, dep_delay_s   -- strategic slot revision
          strategic_delay_s                        -- part of the delay owed to metering
          assigned_fl, cruise_alt_m                -- level index AND the altitude
                                                      it means: with two tiers an
                                                      index alone is ambiguous,
                                                      level 1 being 587 m on a
                                                      local spur and 1637 m on
                                                      the trunk
          route                                    -- published routes flown, or
                                                      "direct"
          landed_at, arr_time_s, block_min, hold_min
          hold_kwh, hold_left_worst_min, hold_exhausted
                                                   -- what holding cost: energy
                                                      burned in the pattern, the
                                                      least holding it had left
                                                      before the reserve, and
                                                      whether it ran out and was
                                                      forced down out of turn
          n_resolutions, los_events, manoeuvre_wh  -- tactical trajectory amendment
          soc_dep, soc_arr, soc_min, energy_kwh    -- energy outcome
          status  in {served, recovered_alt, lost, airborne_at_end, not_departed, deadhead}
          divert_reason
        """
        rows = []
        for f in self.flights:
            departed = f.t_dep_actual is not None
            if f.is_reposition:
                status = "deadhead"
            elif self._landed_at_requested(f):
                status = "served"                       # landed at the requested dest
            elif f.t_arr is not None and f.phase != Phase.DIVERTED:
                status = "recovered_alt"                 # landed at a different vertiport
            elif f.phase == Phase.DIVERTED:
                status = "lost" if departed else "not_departed"
            else:
                status = "airborne_at_end"               # sim ended mid-flight
            block = ((f.t_arr - f.t_dep_actual) / 60.0
                     if (f.t_arr is not None and departed) else None)
            rows.append(dict(
                fid=f.fid, origin=f.origin, requested_dest=f.dest0 or f.dest,
                landed_at=(f.dest if f.t_arr is not None else None),
                requested_dep_s=f.dep_time,
                actual_dep_s=f.t_dep_actual,
                dep_delay_s=(f.t_dep_actual - f.dep_time) if departed else None,
                strategic_delay_s=f.strategic_delay_s,
                assigned_fl=f.fl if departed else None,
                cruise_alt_m=(round(self._leg_cruise_alt(f), 1)
                              if departed else None),
                route=("+".join(f.route_names) if f.route_names
                       else ("direct" if departed else None)),
                arr_time_s=f.t_arr,
                block_min=block,
                hold_min=f.hold_time / 60.0,
                hold_kwh=f.hold_energy_j / 3.6e6,
                hold_left_worst_min=(f.hold_left_worst_s / 60.0
                                     if f.hold_left_worst_s is not None else None),
                hold_affordable_min=(f.hold_affordable_s / 60.0
                                     if f.hold_affordable_s is not None else None),
                soc_hold_entry=f.soc_hold_entry,
                hold_exhausted=f.hold_exhausted,
                reserve_priority=f.reserve_priority,
                n_resolutions=f.n_resolutions,
                los_events=f.los_events,
                manoeuvre_wh=f.manoeuvre_energy_j / 3600.0,
                soc_dep=f.soc if not departed else None,   # initial (pre-departure) SoC
                soc_arr=f.soc_arr,
                soc_min=f.soc_min if departed else None,
                energy_kwh=f.energy_j / 3.6e6,
                status=status,
                divert_reason=f.divert_reason or None,
                is_reposition=f.is_reposition,
            ))
        # An explicit order, so the CSV reads the same every run. It also drops
        # anything missing from it, so a new field added above must be added
        # here too or it silently never reaches the file.
        cols = ["fid", "origin", "requested_dest", "landed_at", "route",
                "requested_dep_s", "actual_dep_s", "dep_delay_s",
                "strategic_delay_s", "assigned_fl", "cruise_alt_m",
                "arr_time_s", "block_min", "hold_min", "hold_kwh",
                "hold_left_worst_min", "hold_affordable_min", "soc_hold_entry",
                "hold_exhausted", "reserve_priority",
                "n_resolutions", "los_events",
                "manoeuvre_wh", "soc_dep", "soc_arr", "soc_min", "energy_kwh",
                "status", "divert_reason", "is_reposition"]
        return pd.DataFrame(rows, columns=cols).sort_values("requested_dep_s")


# ============================================================================
# Demand
# ============================================================================
def _route(o: str, d: str, M: pd.DataFrame, max_leg_km: float,
           max_legs: int) -> Optional[List[str]]:
    """Fewest-hop path o->d over the within-range graph (ties broken by distance),
    limited to `max_legs` hops. Returns the node list [o, ..., d] or None.

    Minimises HOPS first so that a path is returned whenever one exists inside the
    hop budget. (An earlier version minimised total DISTANCE with a hop cap, using a
    settle-by-distance `seen` set; that could discard a hop-feasible path in favour
    of a distance-shorter one that then exceeded the cap -- falsely reporting some
    pairs 'unreachable' even though the network is connected.)"""
    if o == d:
        return None
    ids = list(M.index)
    adj = {i: [(j, M.loc[i, j]) for j in ids
               if j != i and 0 < M.loc[i, j] <= max_leg_km] for i in ids}
    best = {o: (0, 0.0)}                       # node -> best (hops, distance) seen
    pq = [(0, 0.0, o, [o])]                    # (hops, distance, node, path)
    while pq:
        hops, dist, u, path = heapq.heappop(pq)
        if u == d:
            return path
        if hops >= max_legs or best.get(u, (hops, dist)) < (hops, dist):
            continue
        for v, w in adj[u]:
            nc = (hops + 1, dist + w)
            if v not in best or nc < best[v]:
                best[v] = nc
                heapq.heappush(pq, (hops + 1, dist + w, v, path + [v]))
    return None


def build_schedule(rate_per_hr: float, hours: float, max_leg_km: float,
                   soc_mean=0.90, soc_sd=0.04, seed=0,
                   hub: str = None, hub_bias: float = 0.75,
                   multileg: bool = False, max_legs: int = 3,
                   transfer_s: float = 300.0, net=None, model=None,
                   routed: bool = False) -> List[Tuple]:
    """Poisson departures over feasible O-D pairs (legs within range).

    multileg=False -- O-D restricted to single-leg-within-range pairs (default).
    multileg=True  -- ALL vertiport pairs are demandable; an out-of-range trip is
                      routed through intermediate stops (up to `max_legs` hops) and
                      emitted as chained legs, each departing `transfer_s` after the
                      previous leg's estimated arrival. Connects far-apart vertiports.

    Demand pattern:
      hub is None  -- uniform random O-D (spatially balanced; the default).
      hub set      -- an ASYMMETRIC commuter pattern that biases traffic toward a
                      hub, then reverses after the midpoint. In the first half a
                      fraction `hub_bias` of flights terminate AT the hub (inbound
                      rush); in the second half the same fraction ORIGINATE at the
                      hub (outbound). This deliberately drains airframes to the hub
                      and starves the spokes -- the imbalance repositioning is for.
    """
    rng = random.Random(seed)
    # `net` selects the region; `routed` decides whether the range filter measures
    # the great circle or the distance actually flown along the published routes.
    M = od_matrix_km(net, routed=routed)
    ids = list(M.index)
    # The energy estimate must use the vehicle the sim will actually fly; defaulting
    # to the NASA model while the sim runs a Joby silently mis-sizes departure SoC.
    m = set_operational_altitude(model or build_nasa())
    v_cruise = m.ac.v_cruise
    # route-aware charge: powers + reserve/usable for the leg-energy estimate, so a
    # flight departs with the SoC ITS leg needs (bumped above the random draw for a
    # long leg), never a flat 90% that leaves a long leg short.
    powers = _leg_powers(m)
    reserve, usable_j = m.reserve_soc(), m.bat.usable_j
    # UNIMPEDED LEG ENERGY. When the network has a measured table (see
    # leg_energy_table), schedulability and the departure charge come from the
    # energy a lone aircraft actually spends on the leg in this simulator --
    # vertical segments, transitions, terminal procedure, the real route and
    # cruise level -- instead of the cruise-only estimate below, which
    # under-planned flown energy by 9-15 points of SoC (2026-11-30). A pair is
    # schedulable when reserve + leg energy fits in `soc_mean` (the 90% plan
    # charge); `max_leg_km` is then not used. Holding and conflict manoeuvres
    # stay OUT of the plan: they are the risks the experiments measure.
    table = None if multileg else load_leg_energy(net)
    if table is not None:
        reserve = table["reserve_soc"]
        leg_soc = {(o, d): v for (o, d), v in table["soc"].items()}
        direct = [(i, j) for i in ids for j in ids
                  if i != j and (i, j) in leg_soc
                  and reserve + leg_soc[(i, j)] <= soc_mean]
    else:
        leg_soc = None
        direct = [(i, j) for i in ids for j in ids
                  if i != j and 0 < M.loc[i, j] <= max_leg_km]
    # demandable pairs: single-leg only, or every pair that is routable in <=max_legs
    if multileg:
        routes = {(i, j): _route(i, j, M, max_leg_km, max_legs)
                  for i in ids for j in ids if i != j}
        pairs = [k for k, p in routes.items() if p is not None]
    else:
        pairs = direct
    if not pairs:
        raise ValueError("no feasible O-D pairs")
    if hub is not None and hub not in ids:
        raise ValueError(f"hub {hub!r} not a known vertiport")
    to_hub = [(i, j) for (i, j) in pairs if j == hub]
    from_hub = [(i, j) for (i, j) in pairs if i == hub]
    half = hours * 3600.0 / 2.0

    def pick(t):
        if hub is None or rng.random() > hub_bias:
            return rng.choice(pairs)
        biased = to_hub if t < half else from_hub   # inbound rush, then outbound
        return rng.choice(biased or pairs)

    def soc():
        return min(0.98, max(0.55, rng.gauss(soc_mean, soc_sd)))

    out, t = [], 0.0
    while t < hours * 3600.0:
        t += rng.expovariate(rate_per_hr / 3600.0)
        if t >= hours * 3600.0:
            break
        o, d = pick(t)
        path = routes[(o, d)] if multileg else [o, d]
        # emit each hop as a leg; a downstream leg departs after the previous
        # leg's estimated arrival plus a transfer/turnaround buffer
        dep = t
        for a, b in zip(path[:-1], path[1:]):
            if leg_soc is not None:
                need = min(1.0, reserve + leg_soc[(a, b)] + LEG_PLAN_MARGIN)
            else:
                need = leg_soc_needed(M.loc[a, b] * 1000.0, powers, m.ac, usable_j, reserve)
            out.append((dep, a, b, min(0.99, max(soc(), need))))  # charge for THIS leg
            dep += M.loc[a, b] * 1000.0 / v_cruise + transfer_s
    out.sort(key=lambda r: r[0])
    return out


# ---- unimpeded leg energy ----------------------------------------------------
LEG_ENERGY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "data", "leg_energy")
LEG_PLAN_MARGIN = 0.05        # same margin leg_soc_needed adds


def terminal_procedure_default(net=None) -> bool:
    """Whether the coordinated terminal procedure is on, when not set explicitly.

    1. RAMSIM_TERMINAL_PROC, if set: 0/false/off selects the simplified
       reference, anything else the procedure (one switch for a whole sweep).
    2. Otherwise the network's own `airspace.terminal_procedure`, if it
       declares one: the procedure's fixed geometry (holding pattern out to
       about 10 km from the pad) needs vertiports roughly 12 km or more apart,
       so dense urban networks such as New York declare it unsuitable.
    3. Otherwise on."""
    v = os.environ.get("RAMSIM_TERMINAL_PROC")
    if v is not None and v.strip():
        return v.strip().lower() not in ("0", "false", "off", "no")
    pref = getattr(getattr(net, "airspace", None), "terminal_procedure", None)
    return True if pref is None else bool(pref)


_terminal_proc_env = terminal_procedure_default      # old name, kept for scripts


def _leg_energy_path(key: str, proc: Optional[bool] = None, net=None) -> str:
    """Planning table for `key`: the procedure's own measured table when the
    procedure is flown (<key>_proc.json), the reference table otherwise."""
    if proc is None:
        proc = terminal_procedure_default(net)
    suffix = "_proc" if proc else ""
    from ramsim.vehicle.build import battery_scale
    b = battery_scale()
    if abs(b - 1.0) > 1e-9:                 # next-generation battery scenario
        suffix += f"_b{int(round(100 * b))}"
    return os.path.join(LEG_ENERGY_DIR, f"{key}{suffix}.json")


def load_leg_energy(net, proc: Optional[bool] = None) -> Optional[dict]:
    """The measured unimpeded leg-energy table for `net`, or None.
    `proc` picks the procedure or reference table (default: the default).
    Returns {"reserve_soc": float, "soc": {(o, d): SoC spent}, "meta": {...}}."""
    key = getattr(net, "key", "") if net is not None else ""
    path = _leg_energy_path(key, proc, net) if key else ""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        doc = json.load(f)
    soc = {tuple(k.split("-", 1)): v for k, v in doc["soc"].items()}
    return {"reserve_soc": doc["reserve_soc"], "soc": soc, "meta": doc.get("meta", {})}


def _fly_alone(args) -> Tuple[str, str, Optional[float], Optional[float]]:
    """One aircraft, no other traffic: SoC spent from departure to touchdown on
    the leg o->d, and the flown time. None when it does not reach d."""
    key, o, d = args
    from ramsim.networks import load_network
    from ramsim.build_models import build_joby
    m = set_operational_altitude(build_joby())
    net = load_network(key)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False,
                                  terminal_procedure=terminal_procedure_default(net)),
                     seed=1, net=net)
    soc0 = 0.99
    sim.run([(0.0, o, d, soc0)], 5 * 3600.0)
    f = sim.flights[0]
    if not sim._landed_at_requested(f) or f.soc_arr is None:
        return o, d, None, None
    return o, d, soc0 - f.soc_arr, (f.t_arr - f.t_dep_actual)


def leg_energy_table(key: str, jobs: int = 4, write: bool = True) -> dict:
    """Fly every ordered pair of network `key` alone through the simulator and
    record the SoC it spends. Pairs that cannot be completed from 99% SoC are
    omitted. Written to src/ramsim/data/leg_energy/<key>.json."""
    from concurrent.futures import ProcessPoolExecutor
    from ramsim.networks import load_network
    from ramsim.build_models import build_joby
    net = load_network(key)
    codes = sorted(net.codes)
    pairs = [(key, o, d) for o in codes for d in codes if o != d]
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_fly_alone, pairs))
    m = set_operational_altitude(build_joby())
    doc = {"meta": {"network": key, "vehicle": "joby (set_operational_altitude)",
                    "method": "one aircraft alone, NetworkSim defaults, dt 4 s, "
                              "departure SoC 0.99; SoC spent departure->touchdown"
                              + (", terminal_procedure=True" if terminal_procedure_default(net) else ""),
                    "flown_s": {f"{o}-{d}": t for o, d, e, t in res if e is not None}},
           "reserve_soc": float(m.reserve_soc()),
           "soc": {f"{o}-{d}": e for o, d, e, t in res if e is not None}}
    if write:
        os.makedirs(LEG_ENERGY_DIR, exist_ok=True)
        with open(_leg_energy_path(key, net=net), "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
    return doc


def load_agent_schedule(path: str, code_map: Dict[str, str] = None,
                        include_deadheads: bool = True, soc: float = 0.90,
                        time_unit_s: float = 60.0, route: bool = True,
                        max_legs: int = 4, transfer_s: float = 300.0,
                        model=None, net=None):
    """Ingest an external per-agent itinerary file (like schedule_TN.json) and
    flatten it into our (dep_time, origin, dest, soc) schedule, plus the implied
    fleet size (one airframe per agent).

    Format expected: a JSON list of {agent_id, segments:[{origin, destination,
    departure_time, arrival_time, people_transported}, ...]}. Times are assumed to
    be in minutes (`time_unit_s`).

    NOTE ON GEOGRAPHY. The file carries vertiport CODES but no coordinates, and its
    codes need not be ours. `code_map` maps each external code to one of our TN
    vertiports; if omitted, external codes are assigned to our nodes in sorted order
    (a placeholder -- supply a real map, or their coordinates, for a faithful test).
    Their arrival_times are NOT used: our power/energy model recomputes each leg, so
    running their plan under our physics is exactly the point.

    RANGE. Their legs may be far longer than our eVTOL can fly (schedule_TN's
    median leg is ~177 km vs our ~127 km range -- their plan assumed a
    longer-range vehicle). With `route=True` (default) each out-of-range leg is
    broken into feasible intermediate hops (<= `max_legs`) so it can be flown on
    our aircraft; unroutable legs are dropped.

    Returns (schedule, fleet_size, code_map_used). This flattens agent chains into
    independent demand served by a finite fleet; it preserves the leg set, the fleet
    count and the timing, but not which airframe flies which chain (that needs a
    per-agent itinerary mode -- a follow-up)."""
    import json
    agents = json.load(open(path))
    ext_codes = sorted({s[k] for a in agents for s in a["segments"]
                        for k in ("origin", "destination")})
    if code_map is None:
        # Recovered by matching the schedule's leg-time distance structure to our
        # node distances (corr 0.96 -- it IS our network, renamed; see _find_map).
        known = {"dtm": "THA", "jfk": "RZR", "lgr": "CHA", "lima": "0A9",
                 "nli": "MQY", "rep": "GKT", "ttb": "MBT"}
        # `net` selects the region; without it this silently assumed Tennessee,
        # so an NYC schedule failed on the first unknown code.
        ours = list(net.codes) if net is not None else list(v2.TN_VERTIPORTS.keys())
        code_map = {c: known.get(c, ours[i % len(ours)])
                    for i, c in enumerate(ext_codes)}
    # feasibility filter uses the SIM VEHICLE's range (so a longer-range aircraft
    # isn't over-filtered against NASA's range); retuned to TN operating altitude
    m = set_operational_altitude(model if model is not None else build_nasa())
    M = od_matrix_km(net)
    max_leg_km = m.max_range_km(soc0=soc)     # feasibility at the real departure SoC
    v_cruise = m.ac.v_cruise
    powers = _leg_powers(m)
    reserve, usable_j = m.reserve_soc(), m.bat.usable_j
    sched, dropped = [], 0
    for a in agents:
        for s in a["segments"]:
            if not include_deadheads and s.get("people_transported", 0) == 0:
                continue
            o, d = code_map[s["origin"]], code_map[s["destination"]]
            if o == d:
                continue                          # collapsed by the code map
            dep = float(s["departure_time"]) * time_unit_s
            if route and M.loc[o, d] > max_leg_km:
                path = _route(o, d, M, max_leg_km, max_legs)
                if path is None:
                    dropped += 1
                    continue
            else:
                path = [o, d]
            for aa, bb in zip(path[:-1], path[1:]):   # chain feasible hops
                need = leg_soc_needed(M.loc[aa, bb] * 1000.0, powers, m.ac,
                                      usable_j, reserve)
                sched.append((dep, aa, bb, min(0.99, max(soc, need))))
                dep += M.loc[aa, bb] * 1000.0 / v_cruise + transfer_s
    if dropped:
        print(f"load_agent_schedule: dropped {dropped} legs unroutable within "
              f"{max_legs} hops")
    sched.sort(key=lambda r: r[0])
    return sched, len(agents), code_map
