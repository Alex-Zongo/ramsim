"""
ramsim.vehicle.dynamics
=======================
Merged tilt-rotor eVTOL dynamics + power model.

Base structure  : evtol_dynamics.py (phase state machine, force-balance trim,
                  I^2R battery, mission integrator).
Physics upgrades: PowerModel.jl (component drag buildup, regime-dependent drag,
                  variable rotor RPM, blade-loading profile drag, power/thrust
                  availability limits).

================================================================================
CHANGE LOG vs v1  (each entry: WHAT / WHY / WHERE)
================================================================================

[C1] RENAMED INFLOW COMPONENTS  ->  v_axial / v_edgewise
     WHY   : v1 called the through-disk component `v_perp`; the Julia model
             called the IN-PLANE component `Vperp`. Same name, opposite
             referent. That collision is what produced the sin/cos swap.
             New names are unambiguous and carry no "perp" at all.
     WHERE : inflow_decomposition()

[C2] INFLOW NOW INCLUDES VERTICAL SPEED  (carried from Julia)
     WHY   : v1 ignored climb/descent rate inside thrust_borne_power and
             patched it separately for hover only. Vertical speed is part of
             the freestream seen by the disk at ANY tilt.
     FORM  : v_axial    = V*cos(tilt) + w*sin(tilt)
             v_edgewise = |V*sin(tilt) - w*cos(tilt)|
     WHERE : inflow_decomposition()

[C3] COMPONENT PARASITE DRAG BUILDUP  (carried from Julia)
     WHY   : v1 used a single tuned cd0=0.030 at every speed and attitude.
             C_D0 is now DERIVED from wing/tail/fuselage/gear/pod geometry via
             form-factor x skin-friction x wetted-area ratio (Raymer method),
             with Reynolds-dependent Cf. Rotating-pod drag varies with tilt,
             which a lumped constant cannot represent.
     WHERE : cd_cruise_build(), skin_friction_cf(), form_factor_*()

[C4] REGIME-DEPENDENT DRAG: bluff-body VTOL vs streamlined cruise (from Julia)
     WHY   : at low speed the wing sits near 90 deg incidence and behaves as a
             bluff body (Cd ~ 1.35), not a lifting surface. v1 applied the same
             cd0 at 2 m/s and 85 m/s, which is simply wrong in hover/transition.
     WHERE : cd_vtol_build(), cd_transition_build(), blended_parasite_cd()

[C5] BLUFF ANGLE TIED TO THE FORCE BALANCE, NOT A SEPARATE SCHEDULE
     WHY   : Julia interpolated a `transition_gamma` from 60->0 deg on a speed
             schedule, needing 2 more tuned parameters. Here the wing's
             effective incidence follows the lift share that the trim solver
             already computes:  delta_wing = 90*(1-lift_share) + alpha*lift_share
             At V=0 the wing is fully bluff; fully wing-borne it sits at alpha.
     WHERE : cd_transition_build()

[C6] VARIABLE ROTOR RPM SCHEDULE  (carried from Julia)
     WHY   : v1 fixed tip_speed=150 m/s everywhere. Profile power ~ Omega^3, so
             a fixed tip speed overpredicts CRUISE profile power by ~12x.
             Real tilt-rotors slow the rotor in cruise.
     WHERE : rotor_speed()

[C7] BLADE-LOADING-DEPENDENT PROFILE DRAG  (carried from Julia)
     WHY   : cd_eff = cd0*(1 + k_lift*(CT/sigma)^2) captures profile power rise
             as blades approach stall at high loading (hover, transition).
             v1 used a constant blade cd0 and missed it exactly where it bites.
     WHERE : rotor_power()

[C8] POWER / THRUST AVAILABILITY LIMITS  (carried from Julia)
     WHY   : v1 would happily command impossible thrust. Limits define MANEUVER
             AUTHORITY, which is a first-class constraint for deconfliction:
             an avoidance maneuver must be thrust-feasible, not just
             energy-feasible. Saturation is now flagged in telemetry.
     WHERE : Limits, available_shaft_power(), max_thrust()

[C9] DROPPED: the 10-parameter trim-relief gate stack  (Julia)
     WHY   : those gates existed only to suppress a 1/sin(tilt) singularity
             created by PRESCRIBING tilt then solving for thrust. v1's force
             balance makes tilt an OUTPUT:
                 T = hypot(T_vert, T_horiz),  tilt = atan2(T_vert, T_horiz)
             No division by sin(tilt) => no singularity => no gates needed.
     WHERE : trim_solve()

[C10] DROPPED: smooth_max(T_vert, T_fwd) for thrust magnitude  (Julia)
     WHY   : a single tiltable thrust vector needs sqrt(Tv^2 + Th^2), not
             max(). Measured error up to 18.5% thrust under-prediction
             mid-transition -- precisely where the power hump lives.
     WHERE : trim_solve()

[C11] ANGLE OF ATTACK IS NOW A TRIM VARIABLE  (gap in BOTH models)
     WHY   : both v1 and the Julia model assumed the wing makes whatever C_L is
             required, never checking the implied alpha, and Julia passed
             alpha_pitch_deg=0.0 into every drag term it had parameterized on
             alpha. alpha now closes the loop: it sets pod incidence and is
             checked against stall.
     WHERE : trim_solve(), wing_alpha()

[C12] DRAG<->TILT COUPLING SOLVED BY FIXED-POINT ITERATION
     WHY   : parasite drag depends on tilt; tilt depends on drag through the
             force balance. v1 ignored the coupling; Julia broke it by
             prescribing tilt. Here it is iterated to convergence (3-6 iters).
     WHERE : trim_solve()

[C13] UNIFIED PROPULSIVE ACCOUNTING; eta_prop IS NOW AN OUTPUT
     WHY   : v1 used D*V/eta_prop with a GUESSED eta_prop=0.82, double-counting
             against momentum theory. Now
                 P_shaft = kappa*T*v_i + T*v_axial + P_profile
             which yields parasite power AND climb power automatically
             (T*v_axial -> D*V in cruise, -> W*w in vertical climb).
             Propulsive efficiency emerges and is REPORTED for validation.
     WHERE : rotor_power(), telemetry column `eta_prop_eff`

[C14] BATTERY: SoC-DEPENDENT OPEN-CIRCUIT VOLTAGE added to the I^2R model
     WHY   : v1 held V_oc constant, understating late-flight cost. As SoC
             falls, V_oc falls, current rises for the same power, and I^2R loss
             grows -- so a hold late in a leg costs more than the same hold
             early. That asymmetry matters for the holding-budget result.
     WHERE : Battery.open_circuit_voltage(), battery_draw()

[C15] TIME-BASED RESERVE  (replaces both v1's flat floor and Julia's 5% multiplier)
     WHY   : Julia's reserve = 5% of trip energy shrinks exactly when margin is
             most needed (short legs). Aviation reserves are absolute. Reserve
             is now max(SoC floor, energy for N minutes of hover).
     WHERE : Battery.reserve_soc()

[C16] CALIBRATION KNOBS CUT FROM 13 TO 3
     WHY   : Julia had drag_scale, parasite_scale, induced_drag_scale,
             profile_scale, induced_power_scale, transition_drag_scale,
             vtol_drag_scale + 6 component scales -- mathematically degenerate
             and unidentifiable from one calibration point (V_br, P@V_br).
             Retained: cd_scale, kappa_induced, cd0_blade. Dead parameters
             (vtol_drag_offset, transition_drag_offset, v_stall_mps) removed.
     WHERE : Calibration

[C17] SCALE-AWARE SMOOTHING
     WHY   : Julia's smooth_max(k=5) on forces ~2e4 N had a smoothing width of
             ~0.2 N -- a hard max. Meaningful only on O(1) coefficients.
             Smoothing now takes an explicit characteristic scale.
     WHERE : soft_min()

Units: SI (m, s, kg, N, W, J, V, A). SoC dimensionless [0,1]. Angles in
radians internally, degrees only in telemetry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

G0 = 9.80665


# ============================================================================
# Phases
# ============================================================================
class Phase(str, Enum):
    IDLE            = "idle"
    VERT_CLIMB      = "vertical_climb"
    TRANSITION_OUT  = "transition_out"
    CLIMB           = "climb"
    CRUISE          = "cruise"
    DESCENT         = "descent"
    TRANSITION_IN   = "transition_in"
    VERT_DESCENT    = "vertical_descent"
    HOVER_HOLD      = "hover_hold"
    LANDED          = "landed"


# ============================================================================
# Parameters
# ============================================================================
@dataclass
class Geometry:
    """Component geometry for the drag buildup [C3]. Joby-S4-like tilt-rotor."""
    wing_area:        float = 10.83   # m^2 reference area
    aspect_ratio:     float = 10.8
    wing_tc:          float = 0.18    # thickness/chord
    oswald_e:         float = 0.80

    tail_area:        float = 4.72    # m^2
    tail_tc:          float = 0.10
    tail_dihedral_deg: float = 31.5   # V-tail

    fus_length:       float = 7.04    # m
    fus_diameter:     float = 1.67    # m
    fus_wetted:       float = 27.0    # m^2

    gear_width:       float = 0.091   # m
    gear_depth:       float = 0.243   # m
    n_gear:           int   = 3

    pod_fixed_d:      float = 0.22    # m  (non-tilting nacelles)
    pod_fixed_l:      float = 2.28
    n_pod_fixed:      int   = 2
    pod_rot_d:        float = 0.16    # m  (tilting nacelles)
    pod_rot_l:        float = 1.67
    n_pod_rot:        int   = 4


@dataclass
class Calibration:
    """The ONLY tuning knobs [C16]. Four, each identifiable from a distinct
    observable, so they are not degenerate with one another:

        cd_scale       <- cruise drag / best-range speed
        eta_installed  <- cruise power at V_br            [C20]
        kappa_induced  <- hover power
        cd0_blade      <- power lapse with rotor speed
    """
    cd_scale:       float = 1.00   # overall parasite multiplier
    # [C20] SUPERSEDED BY [C24]: a single constant eta_installed applied to ALL
    # power terms double-counted hover losses and left best-range speed 18%
    # high. Replaced by prop_efficiency(J) applied to the propulsive term only.
    eta_installed:  float = 0.88   # retained for backward compatibility; unused
    kappa_induced:  float = 1.15   # rotor induced power factor
    cd0_blade:      float = 0.012  # blade profile drag coefficient
    # [C24] propeller efficiency vs advance ratio J = V/(nD)
    eta_peak:       float = 0.88   # peak propulsive efficiency
    j_design:       float = 1.802  # J at peak. CALIBRATED against [NASA-6TR]
                                   # V_br = 129.3 kt; model reproduces 129.2 kt.
                                   # One parameter, one observable.
    j_falloff:      float = 0.55   # curvature of the efficiency bucket


@dataclass
class Limits:
    """Power / thrust availability [C8] -> maneuver authority."""
    shaft_power_per_rotor: float = 115_000.0   # W
    thrust_per_rotor_max:  float = 3_850.0     # N
    motor_torque_peak:     float = 1_677.0     # N*m
    rpm_max:               float = 800.0


@dataclass
class Aircraft:
    name: str = "TiltRotor-4pax-v2"

    mass_empty:   float = 1727.0   # kg
    mass_payload: float = 450.0    # kg -> 2177 kg total (MTOM case)
    mass_max:     float = 2400.0

    geom:  Geometry    = field(default_factory=Geometry)
    cal:   Calibration = field(default_factory=Calibration)
    lim:   Limits      = field(default_factory=Limits)

    # --- rotors ---
    n_rotors:     int   = 6
    rotor_radius: float = 1.45     # m (2.9 m diameter)
    n_blades:     int   = 5
    solidity:     float = 0.2284   # [NASA-6TR] Table 8, thrust-weighted
                                   # (earlier guess of 0.083 was 2.75x low)
    figure_of_merit: float = 0.75
    k_lift_profile:  float = 6.0   # blade-loading profile rise [C7]
    k_mu_profile:    float = 4.65  # advance-ratio profile rise

    # RPM schedule [C6][C18]
    # [NASA-6TR] Sec. III.B: 550 ft/s hover tip speed (NASA fleet standard),
    # "cruise (with a 50% reduction)". Converted for rotor_radius below.
    tip_speed_hover: float = 167.64        # m/s = 550 ft/s
    tip_speed_cruise_frac: float = 0.50
    rpm_hover:      float = 1118.0         # derived; overwritten in __post_init__
    rpm_transition: float = 839.0
    rpm_cruise:     float = 559.0
    ct_max_hover:      float = 0.12
    ct_max_transition: float = 0.12
    ct_max_cruise:     float = 0.20
    advance_ratio_max: float = 3.0   # [C18] J = V/(n*D) ceiling; keeps blade
                                     # helix angles physical in cruise

    # --- wing ---
    cl_max:    float = 1.50
    alpha_0:   float = math.radians(-2.0)   # zero-lift angle
    alpha_stall: float = math.radians(14.0)
    download_frac: float = 0.06   # [C21] rotor download on wing in hover
    idle_thrust_frac: float = 0.15  # [C22] idle thrust floor, fraction of drag

    # --- lateral / directional [C25] ---
    # 25 degrees, the bank commercial passenger operations actually use. 35 was
    # an airframe limit, not an operating one: it is what the aircraft can do, not
    # what you fly with people aboard. The cost is turn radius, which grows as
    # 1/tan(phi) -- 810 m at 35 degrees becomes 1217 m at 25 at cruise speed -- and
    # is paid back by slowing through the turn (see the RF arc design speed).
    bank_max:      float = math.radians(25.0)   # passenger-comfort operating limit
    bank_max_structural: float = math.radians(35.0)   # what the airframe allows
    bank_rate_max: float = math.radians(15.0)   # rad/s roll rate limit
    tau_bank:      float = 1.5                  # s, first-order bank lag
    nacelle_rate_max: float = math.radians(7.0) # rad/s nacelle tilt rate [C26]

    # --- drivetrain ---
    eta_motor: float = 0.95
    eta_esc:   float = 0.97
    eta_mech:  float = 0.97        # gearbox/shaft; aero efficiency emerges [C13]

    # --- regime blend speeds ---
    v_hover_regime:  float = 20.0 * 0.514444   # m/s
    v_cruise_regime: float = 70.0 * 0.514444

    # --- operating envelope ---
    v_cruise:   float = 80.8       # m/s (~157 kt)
    v_stall:    float = 35.0
    v_climb:    float = 60.0
    v_descent:  float = 65.0
    roc_wing:   float = 5.0
    rod_wing:   float = 5.0
    # ---- rotor-borne vertical segment ---------------------------------------
    # THE SINGLE SOURCE OF TRUTH for the vertical take-off / landing segment.
    # network_sim.SimParams.alt_transition_m derives its default from here; do not
    # set the two independently (they drifted to 60 m and 75 m once already).
    #
    # Rates. The binding operational constraint on VERTICAL DESCENT is the vortex
    # ring state, which a rotor enters when its descent rate approaches its own
    # hover induced velocity; the hazardous band is roughly 0.5 < Vd/vi < 1.5. For
    # this vehicle vi = 15.2 m/s in hover (509 N/m^2 disk loading), so Vd/vi is
    # 0.33 at 5.0 m/s and 0.16 at 2.5 m/s -- both clear of onset, with the descent
    # rate held to half the climb rate for margin, as rotorcraft practice does.
    #
    # NOT adopted: Hartman, Hartman & Foster (AIAA 2023-0548) specify +/-100 ft/min
    # (0.51 m/s) vertical ascent and descent for NASA's UAM reference vehicles.
    # That is a SIZING requirement -- it sets motor power at a 6,000 ft density
    # altitude -- not an operational rate. Flying it would put each vertical segment
    # at 60 s and 9.0 kWh, so take-off plus landing alone would consume 12.9% of the
    # usable pack, which no UAM concept of operations contemplates.
    roc_vertical: float = 5.0        # m/s (984 ft/min) vertical climb
    rod_vertical: float = 2.5        # m/s (492 ft/min) vertical descent; VRS margin
    accel_transition: float = 1.5
    # Transition altitude: 100 ft, the height at which NASA's UAM reference mission
    # transitions between rotor-borne and wing-borne flight -- "a vertical climb to
    # 100 ft" on departure, and on arrival "a deceleration to hover at 100 ft, and
    # finally a vertical descent to the surface" (Hartman, Hartman & Foster, AIAA
    # 2023-0548, NASA). Was 60 m here and 75 m in the simulation, neither sourced.
    alt_transition:   float = 30.5
    # Deceleration gate, 500 ft. The same reference mission does NOT fly descent
    # speed to the transition altitude: it is "a nominal descent at cruise speed to
    # 500 ft, transition to a 'low-speed' descent to 100 ft, a deceleration to hover
    # at 100 ft, and finally a vertical descent to the surface". Below alt_decel the
    # approach bleeds speed so that it arrives at alt_transition in a hover.
    # Omitting this while adopting the 100 ft transition altitude would fly 126 kt at
    # 100 ft AGL, which tripled terminal-area conflict counts -- an artifact of the
    # missing segment, not a property of the airspace.
    alt_decel:        float = 152.4
    alt_cruise:       float = 610.0   # m (~2000 ft)

    p_hotel: float = 3000.0

    def __post_init__(self):
        """Derive the RPM schedule from the referenced tip speeds."""
        rpm_h = self.tip_speed_hover / self.rotor_radius * 60.0 / (2.0 * math.pi)
        self.rpm_hover = rpm_h
        self.rpm_cruise = rpm_h * self.tip_speed_cruise_frac
        self.rpm_transition = 0.5 * (self.rpm_hover + self.rpm_cruise)

    @property
    def disk_area_total(self) -> float:
        return self.n_rotors * math.pi * self.rotor_radius ** 2

    @property
    def disk_area_rotor(self) -> float:
        return math.pi * self.rotor_radius ** 2

    @property
    def mass(self) -> float:
        return self.mass_empty + self.mass_payload

    @property
    def weight(self) -> float:
        return self.mass * G0

    @property
    def k_induced(self) -> float:
        return 1.0 / (math.pi * self.geom.aspect_ratio * self.geom.oswald_e)

    @property
    def cl_alpha(self) -> float:
        """Finite-wing lift-curve slope [1/rad]."""
        ar = self.geom.aspect_ratio
        return 2 * math.pi * ar / (ar + 2.0)


@dataclass
class Battery:
    """I^2R pack with SoC-dependent open-circuit voltage [C14]."""
    capacity_kwh: float = 136.0
    usable_frac:  float = 0.85
    v_nominal:    float = 800.0
    r_internal:   float = 0.060
    soc_initial:  float = 1.00

    # reserve policy [C15][C19]
    #   Reserve is an ABSOLUTE floor, not a fraction of trip energy.
    #   [C19] Because hover costs ~2.8x cruise, a hover-dominated reserve is
    #   punishing: 5 min of hover alone is ~35% of a 136 kWh pack. The default
    #   below is a defensible diversion reserve (cruise to an alternate plus a
    #   short approach hover). Use reserve_policy() to run sensitivity -- the
    #   choice moves usable range by tens of km and is a first-order
    #   assumption, not a detail.
    c_rate_max:         float = 5.0    # [C23] pack discharge C-rate limit
    soc_floor:          float = 0.10   # hard floor
    reserve_min_cruise: float = 10.0   # minutes of cruise (diversion)
    reserve_min_hover:  float = 1.0    # minutes of hover (approach margin)

    @property
    def usable_j(self) -> float:
        return self.capacity_kwh * 3.6e6 * self.usable_frac   # 1 kWh = 3.6e6 J

    def open_circuit_voltage(self, soc: float) -> float:
        """Mild Li-ion OCV curve: ~+8% at full, ~-5% near empty."""
        s = min(max(soc, 0.0), 1.0)
        return self.v_nominal * (0.94 + 0.14 * s)

    def reserve_soc(self, hover_power_w: float, cruise_power_w: float) -> float:
        """Reserve line = hard floor + diversion cruise + approach hover [C15][C19].

        The powers are BATTERY (drawn) powers, the quantity the simulation
        drains SoC with, and the reserve energy sits ABOVE `soc_floor`, the
        state at which the simulation ends normal flight. So an aircraft at the
        reserve line can fly `reserve_min_cruise` minutes of cruise (plus
        `reserve_min_hover` of hover) before reaching the floor.

        (Until 2026-12-07 this was max(floor, E_shaft/E_usable): shaft power, and
        counted down to SoC 0 rather than to the floor, which gave 8.8 min of
        cruise above the floor for a nominal 20 min reserve.)"""
        e = (cruise_power_w * self.reserve_min_cruise
             + hover_power_w * self.reserve_min_hover) * 60.0
        return self.soc_floor + e / self.usable_j


@dataclass
class Environment:
    temp_sl: float = 288.15
    rho_sl:  float = 1.225
    p_sl:    float = 101325.0
    lapse:   float = 0.0065
    r_air:   float = 287.05
    wind_along_track: float = 0.0
    field_elev: float = 250.0

    def state(self, alt_agl: float) -> tuple:
        """Returns (rho, T, speed_of_sound). ISA troposphere."""
        h = self.field_elev + alt_agl
        t = max(self.temp_sl - self.lapse * h, 216.65)
        p = self.p_sl * (t / self.temp_sl) ** 5.2561
        rho = p / (self.r_air * t)
        a = math.sqrt(1.4 * self.r_air * t)
        return rho, t, a

    def rho(self, alt_agl: float) -> float:
        return self.state(alt_agl)[0]


# ============================================================================
# Utilities
# ============================================================================
def soft_min(a: float, b: float, scale: float) -> float:
    """Scale-aware smooth minimum [C17]. `scale` = characteristic magnitude."""
    if scale <= 0:
        return min(a, b)
    k = 1.0 / scale
    m = min(a, b)
    return m - math.log(math.exp(-k * (a - m)) + math.exp(-k * (b - m))) / k


def skin_friction_cf(re: float) -> float:
    """Turbulent flat-plate skin friction (Prandtl-Schlichting)."""
    return 0.455 / (math.log10(max(re, 1e4)) ** 2.58)


def reynolds(rho: float, v: float, length: float, mu: float = 1.81e-5) -> float:
    return rho * max(v, 1e-6) * length / mu


def form_factor_wing(mach: float, tc: float) -> float:
    z = (2.0 - mach ** 2) / math.sqrt(max(1.0 - mach ** 2, 1e-6))
    return 1.0 + z * tc + 100.0 * tc ** 4


def form_factor_body(fineness: float) -> float:
    return 1.0 + 60.0 / fineness ** 3 + fineness / 400.0


# ============================================================================
# Parasite drag buildup  [C3][C4][C5]
# ============================================================================
def cd_cruise_build(ac: Aircraft, rho: float, v: float, a_sound: float,
                    tilt: float, alpha: float) -> dict:
    """Streamlined (wing-borne) parasite drag, component by component."""
    g = ac.geom
    sref = g.wing_area
    mach = min(v / a_sound, 0.85)

    re_w = reynolds(rho, v, math.sqrt(sref / g.aspect_ratio))
    cd_wing = form_factor_wing(mach, g.wing_tc) * skin_friction_cf(re_w) * (2.0 * sref / sref)

    re_t = reynolds(rho, v, math.sqrt(g.tail_area / g.aspect_ratio))
    cd_tail = form_factor_wing(mach, g.tail_tc) * skin_friction_cf(re_t) * (2.0 * g.tail_area / sref)

    re_f = reynolds(rho, v, g.fus_length)
    cd_fus = (form_factor_body(g.fus_length / g.fus_diameter)
              * skin_friction_cf(re_f) * (g.fus_wetted / sref))

    cd_gear = 1.16 * (g.gear_width * g.gear_depth) / sref * g.n_gear

    cdp_fix = (1.1 * math.sin(alpha) ** 3 + 0.0204) * (g.pod_fixed_l * g.pod_fixed_d) / sref
    cd_pod_fixed = cdp_fix * g.n_pod_fixed

    delta = tilt - alpha                                    # [C11] alpha closes the loop
    cdp_rot = (1.1 * abs(math.sin(delta)) ** 3 + 0.0204) * (g.pod_rot_l * g.pod_rot_d) / sref
    cd_pod_rot = cdp_rot * g.n_pod_rot

    return dict(wing=cd_wing, tail=cd_tail, fuselage=cd_fus, gear=cd_gear,
                pod_fixed=cd_pod_fixed, pod_rot=cd_pod_rot)


def cd_vtol_build(ac: Aircraft, tilt: float, alpha: float) -> dict:
    """Bluff-body drag with the airframe broadside to the flow [C4]."""
    g = ac.geom
    sref = g.wing_area

    cd_wing = 1.35                                           # flat-plate wing
    cd_tail = 1.18 * math.sin(math.radians(g.tail_dihedral_deg)) * g.tail_area / sref
    s_fus_frontal = math.pi * g.fus_diameter ** 2 / 4.0
    cd_fus = 1.65 * s_fus_frontal / sref
    cd_gear = 0.0                                            # shielded in hover

    cdp_fix = (1.1 * abs(math.sin(alpha)) ** 3 + 0.0204) * (g.pod_fixed_l * g.pod_fixed_d) / sref
    delta = tilt - alpha
    cdp_rot = (1.1 * abs(math.sin(delta)) ** 3 + 0.0204) * (g.pod_rot_l * g.pod_rot_d) / sref

    return dict(wing=cd_wing, tail=cd_tail, fuselage=cd_fus, gear=cd_gear,
                pod_fixed=cdp_fix * g.n_pod_fixed, pod_rot=cdp_rot * g.n_pod_rot)


def cd_transition_build(ac: Aircraft, tilt: float, alpha: float,
                        lift_share: float, flap_deploy: float) -> dict:
    """Transition drag: streamlined airframe + tilted pods + deployed flaps.

    [C5-REVISED][C21] IMPORTANT CORRECTION -- this is a TILT-ROTOR, not a
    TILT-WING. The wing is FIXED; only the nacelles rotate. So the wing sits at
    the aircraft's angle of attack (modest, ~0-14 deg) throughout transition and
    is NOT broadside to the freestream at mid-transition.

    The earlier formulation (delta_wing = 90deg*(1-lift_share) + alpha*lift_share,
    inherited from the Julia regime blend) put the wing at ~45 deg incidence at
    mid-transition, producing C_D ~ 1.2 and ~16.5 kN of drag -- comparable to
    aircraft weight. That drove a spurious 741 kW transition spike which
    SATURATED installed power. It is a tilt-WING model, not a tilt-ROTOR model.

    Broadside/bluff effects in a tilt-rotor are real but act VERTICALLY:
    rotor download on the upper wing surface in hover, plus bluff drag on any
    vertical velocity. Those are handled in trim_solve() as a thrust penalty
    and a vertical drag term, NOT as horizontal parasite drag.
    """
    g = ac.geom
    sref = g.wing_area

    # wing/tail/fuselage remain streamwise; use post-stall rise only if alpha
    # actually exceeds the stall angle.
    a_eff = abs(alpha)
    stall_excess = max(a_eff - ac.alpha_stall, 0.0)
    cd_wing = 0.012 + 2.0 * math.sin(stall_excess) ** 2       # separated-flow rise
    cd_tail = 0.008 * (g.tail_area / sref)
    cd_fus = 0.10 * (math.pi * g.fus_diameter ** 2 / 4.0) / sref

    cd_gear = 1.16 * (g.gear_width * g.gear_depth) / sref * g.n_gear

    cdp_fix = (1.1 * abs(math.sin(alpha)) ** 3 + 0.0204) * (g.pod_fixed_l * g.pod_fixed_d) / sref
    delta_p = tilt - alpha                       # nacelle incidence: the real tilt effect
    cdp_rot = (1.1 * abs(math.sin(delta_p)) ** 3 + 0.0204) * (g.pod_rot_l * g.pod_rot_d) / sref

    cd_flap = 0.025 * flap_deploy

    return dict(wing=cd_wing, tail=cd_tail, fuselage=cd_fus, gear=cd_gear,
                pod_fixed=cdp_fix * g.n_pod_fixed, pod_rot=cdp_rot * g.n_pod_rot,
                flap=cd_flap)


def vertical_bluff_drag(ac: Aircraft, rho: float, w_vert: float) -> float:
    """[C21] Bluff-body drag on VERTICAL motion (flow normal to the wing plane).

    This is where the 1.35 flat-plate coefficient legitimately belongs: a
    horizontal wing moving vertically presents its planform broadside. Applying
    it to horizontal flow (as the inherited regime blend did) is wrong.
    """
    return 0.5 * rho * w_vert ** 2 * ac.geom.wing_area * 1.35 * (1.0 if w_vert else 0.0)


def hover_download_factor(ac: Aircraft, v: float) -> float:
    """[C21] Rotor download on the wing in hover: rotors must lift W plus the
    downwash load on the wing beneath them. ~6% of thrust in hover, decaying as
    the wake blows clear with forward speed."""
    _, wv, _, _ = regime_weights(ac, v)
    return 1.0 + ac.download_frac * wv


def regime_weights(ac: Aircraft, v: float) -> tuple:
    """Smooth hover/transition/cruise blend weights (mu, w_vtol, w_trans, w_cruise)."""
    v1, v2 = ac.v_hover_regime, ac.v_cruise_regime
    vmid = 0.5 * (v1 + v2)
    dv = max((v2 - v1) / (2.0 * math.log(9.0)), 1e-9)
    mu = 1.0 / (1.0 + math.exp(-(v - vmid) / dv))
    mu = min(max(mu, 0.0), 1.0)
    raw_v = (1.0 - mu) ** 3
    raw_c = mu ** 3
    raw_t = (4.0 * mu * (1.0 - mu)) ** 2
    z = max(raw_v + raw_t + raw_c, 1e-12)
    return mu, raw_v / z, raw_t / z, raw_c / z


def blended_parasite_cd(ac: Aircraft, rho: float, v: float, a_sound: float,
                        tilt: float, alpha: float, lift_share: float) -> tuple:
    """Regime-blended parasite C_D. Returns (cd_total, breakdown_dict)."""
    mu, wv, wt, wc = regime_weights(ac, v)
    flap = 0.5 * (1.0 - mu)

    d_c = cd_cruise_build(ac, rho, max(v, 1.0), a_sound, tilt, alpha)
    d_t = cd_transition_build(ac, tilt, alpha, lift_share, flap)

    # [C21] The VTOL bluff build is NOT blended into horizontal parasite drag.
    # Broadside effects act on vertical motion and are applied in trim_solve()
    # via vertical_bluff_drag() and hover_download_factor().
    cd = ((wv + wt) * sum(d_t.values()) + wc * sum(d_c.values()))
    cd *= ac.cal.cd_scale
    return cd, dict(w_vtol=wv, w_trans=wt, w_cruise=wc,
                    cd_trans=sum(d_t.values()), cd_cruise=sum(d_c.values()))


# ============================================================================
# Wing
# ============================================================================
def wing_alpha(ac: Aircraft, cl: float) -> tuple:
    """Angle of attack from C_L via the linear lift curve [C11].
    Returns (alpha_rad, stalled_flag)."""
    alpha = ac.alpha_0 + cl / ac.cl_alpha
    return alpha, bool(alpha > ac.alpha_stall)


# ============================================================================
# Rotor
# ============================================================================
def inflow_decomposition(v_air: float, w_vert: float, tilt: float) -> tuple:
    """Freestream resolved onto the rotor disk [C1][C2].

    tilt : thrust-vector angle from HORIZONTAL.
           pi/2 -> thrust up (disk horizontal);  0 -> thrust forward (disk vertical).

    Returns (v_axial, v_edgewise):
      v_axial    : component ALONG the thrust axis, i.e. THROUGH the disk.
      v_edgewise : component IN the disk plane.

    Limit checks (this is where the v1 sin/cos bug was caught):
      tilt=90deg, level flight -> v_axial=0,  v_edgewise=V   (helicopter, edgewise)
      tilt= 0deg, level flight -> v_axial=V,  v_edgewise=0   (propeller, axial)
    """
    ct, st = math.cos(tilt), math.sin(tilt)
    v_axial = v_air * ct + w_vert * st
    v_edgewise = abs(v_air * st - w_vert * ct)
    return v_axial, v_edgewise


def induced_velocity(thrust: float, rho: float, area: float,
                     v_axial: float, v_edgewise: float,
                     tol: float = 1e-6, itmax: int = 200) -> float:
    """Glauert induced velocity, damped fixed point."""
    if thrust <= 0.0:
        return 0.0
    vh2 = thrust / (2.0 * rho * area)
    vi = math.sqrt(vh2)
    for _ in range(itmax):
        den = math.sqrt(v_edgewise ** 2 + (v_axial + vi) ** 2)
        vn = vh2 / den if den > 1e-9 else math.sqrt(vh2)
        nxt = vi + 0.5 * (vn - vi)
        if abs(nxt - vi) < tol:
            return max(nxt, 0.0)
        vi = nxt
    return max(vi, 0.0)


def rotor_speed(ac: Aircraft, v: float, thrust_per_rotor: float, rho: float) -> float:
    """Scheduled rotor speed with two physical floors [C6][C18]. Returns Omega [rad/s].

    Floor 1 (C_T ceiling): the disk cannot exceed a blade-loading limit.
    Floor 2 (advance ratio) [C18]: J = V/(n*D) must stay below ~3, otherwise the
        blade helix angle becomes unphysical. The Julia model scheduled 300 rpm
        in cruise, giving J = 5.6 and a near-zero profile power -- which in turn
        produced an implausible 0.96 propulsive efficiency. Real high-speed
        propellers hold J < 3.
    """
    _, wv, wt, wc = regime_weights(ac, v)
    rpm2rad = 2.0 * math.pi / 60.0
    om_sched = (wv * ac.rpm_hover + wt * ac.rpm_transition + wc * ac.rpm_cruise) * rpm2rad

    ct_max = wv * ac.ct_max_hover + wt * ac.ct_max_transition + wc * ac.ct_max_cruise
    om_ct = math.sqrt(max(thrust_per_rotor, 0.0)
                      / max(ct_max * rho * ac.disk_area_rotor, 1e-9)) / max(ac.rotor_radius, 1e-9)

    diam = 2.0 * ac.rotor_radius
    n_rev = max(v, 0.0) / max(ac.advance_ratio_max * diam, 1e-9)   # rev/s
    om_j = 2.0 * math.pi * n_rev

    return min(max(om_sched, om_ct, om_j), ac.lim.rpm_max * rpm2rad)


def prop_efficiency(ac: Aircraft, v_air: float, omega: float) -> tuple:
    """Propulsive efficiency vs advance ratio [C24].

    WHY: with a constant eta the model put best-range speed 18% ABOVE the NASA
    published V_br, because nothing penalised high-speed operation. Real
    propellers have an efficiency bucket: eta peaks near a design advance ratio
    and falls either side. That falloff is what pulls V_br down to the
    published value. j_design is calibrated against [NASA-6TR] V_br = 129.3 kt
    -- one parameter, one observable, so it is identifiable.

    Returns (eta, J).
    """
    n_rev = omega / (2.0 * math.pi)
    diam = 2.0 * ac.rotor_radius
    if n_rev < 1e-6 or v_air < 1e-6:
        return ac.cal.eta_peak, 0.0
    j = v_air / (n_rev * diam)
    jd = max(ac.cal.j_design, 1e-6)
    eta = ac.cal.eta_peak * (1.0 - ac.cal.j_falloff * ((j - jd) / jd) ** 2)
    return min(max(eta, 0.35), 0.95), j


def rotor_power(ac: Aircraft, rho: float, thrust: float, tilt: float,
                v_air: float, w_vert: float) -> dict:
    """Shaft power for the rotor system [C13].

        P_shaft = kappa*T*v_i  +  T*v_axial  +  P_profile

    T*v_axial yields parasite power in cruise (T=D, v_axial=V) AND climb power
    in vertical flight (T=W, v_axial=w). No separate eta_prop is imposed;
    propulsive efficiency emerges and is reported.
    """
    n = ac.n_rotors
    t_rotor = max(thrust, 0.0) / n
    a_rotor = ac.disk_area_rotor

    v_ax, v_edge = inflow_decomposition(v_air, w_vert, tilt)
    vi = induced_velocity(t_rotor, rho, a_rotor, v_ax, v_edge)

    p_ind = ac.cal.kappa_induced * t_rotor * vi * n
    om_pre = rotor_speed(ac, v_air, t_rotor, rho)
    eta_p, j_adv = prop_efficiency(ac, v_air, om_pre)      # [C24]
    # [C24] eta applies to PROPULSIVE work only. In hover v_axial ~ 0 so it has
    # no effect there, which is correct: hover losses are already carried by
    # kappa_induced and the figure-of-merit floor. Applying a cruise propeller
    # efficiency in hover (as the previous revision did) double-counted and
    # overpredicted hover power by ~14%.
    p_axial = thrust * v_ax / eta_p

    om = rotor_speed(ac, v_air, t_rotor, rho)
    vtip = om * ac.rotor_radius
    sigma = ac.solidity
    mu_adv = v_edge / max(vtip, 1e-9)
    ct = t_rotor / max(rho * a_rotor * vtip ** 2, 1e-9)
    cd_eff = ac.cal.cd0_blade * (1.0 + ac.k_lift_profile * (ct / max(sigma, 1e-9)) ** 2)  # [C7]
    cp0 = (cd_eff * sigma / 8.0) * (1.0 + ac.k_mu_profile * mu_adv ** 2)
    p_prof = cp0 * rho * a_rotor * vtip ** 3 * n

    # [C20] eta_installed lumps swirl, tip and blade-element losses that
    # momentum theory + a single profile term do not represent.
    p_shaft = (p_ind + p_axial + p_prof) / ac.eta_mech

    # figure-of-merit floor near hover, where FM is the standard metric
    if v_air < 5.0 and abs(w_vert) < 1.0:
        p_ideal = thrust * math.sqrt(max(thrust, 0.0) / (2.0 * rho * ac.disk_area_total))
        p_shaft = max(p_shaft, p_ideal / ac.figure_of_merit)

    eta_eff = (thrust * v_air / p_shaft) if p_shaft > 1.0 and v_air > 1.0 else float("nan")
    return dict(p_shaft=p_shaft, p_induced=p_ind, p_axial=p_axial, p_profile=p_prof,
                v_i=vi, v_axial=v_ax, v_edgewise=v_edge, omega=om, rpm=om / (2 * math.pi / 60),
                ct=ct, mu_adv=mu_adv, eta_prop_eff=eta_eff, eta_prop_model=eta_p,
                advance_ratio=j_adv)


# ============================================================================
# Availability limits [C8]
# ============================================================================
def available_shaft_power(ac: Aircraft, soc: float, bat: "Battery" = None) -> float:
    """Installed shaft power available now [C8][C23].

    [C23] The Julia model used Pavail = P_rated * soc, i.e. power falls
    LINEARLY with state of charge. That is wrong: a pack at 40% SoC still
    delivers near-full power. The real limits are (a) motor rating, (b) motor
    torque, (c) pack C-rate at the sagging open-circuit voltage. Modelled here
    as min of the three. The linear-in-SoC form produced a spurious 0.77 thrust
    margin (saturation) during the final vertical descent of every leg.
    """
    p_rated = ac.lim.shaft_power_per_rotor * ac.n_rotors
    om_max = ac.lim.rpm_max * 2.0 * math.pi / 60.0
    p_torque = ac.lim.motor_torque_peak * om_max * ac.n_rotors
    p_lim = min(p_rated, p_torque)
    if bat is not None:
        amp_hours = bat.capacity_kwh * 1000.0 / bat.v_nominal
        i_max = bat.c_rate_max * amp_hours
        p_batt = bat.open_circuit_voltage(soc) * i_max
        p_lim = min(p_lim, p_batt * ac.eta_motor * ac.eta_esc)
    return p_lim


def max_thrust(ac: Aircraft, rho: float, p_avail: float) -> float:
    """Momentum-theory thrust ceiling at available power, capped by structure."""
    t_power = (p_avail * math.sqrt(max(2.0 * rho * ac.disk_area_total, 1e-9))) ** (2.0 / 3.0)
    return min(t_power, ac.lim.thrust_per_rotor_max * ac.n_rotors)


# ============================================================================
# Trim solver  [C9][C10][C11][C12]
# ============================================================================
def trim_solve(ac: Aircraft, env: Environment, alt: float, v_air: float,
               gamma: float, accel: float, w_vert: float, bank: float = 0.0,
               itmax: int = 12, tol: float = 1e-4) -> dict:
    """Solve the longitudinal force balance for thrust, tilt and alpha.

    EARTH AXES (2026-12-07). The flight condition is the air-relative velocity
    (v_air, w_vert): v_air the HORIZONTAL speed, w_vert the VERTICAL speed,
    exactly as the network simulation integrates position (x += v dt,
    z += w dt). The path angle is derived, gamma_p = atan2(w, v_air); the
    `gamma` argument is accepted for backward compatibility and NOT used (every
    caller passes w_vert consistent with it, except where the old 0.99 cap on
    asin(roc/V) made it inconsistent at low speed).

    Forces, x horizontal forward, z up, total speed V = hypot(v_air, w):
      lift L      normal to the velocity, up to W_eff*cos(gamma_p), C_Lmax-capped
      drag D      along -velocity: (parasite + induced) on the streamwise
                  dynamic pressure q_s (below)
      broadside   D_v = 1/2 rho w_n|w_n| S 1.35, along -z (opposes w_n, signed)
      weight      W_eff = W * download(v) * load factor, along -z
      inertia     m*accel along x (the prescribed acceleration is horizontal)

      T_x = m*accel + D cos(gamma_p) + L sin(gamma_p)
      T_z = W_eff - L cos(gamma_p) + D sin(gamma_p) + D_v

        T    = hypot(T_z, T_x)               <- [C10] vector magnitude
        tilt = atan2(T_z, T_x)               <- [C9] FROM THE HORIZONTAL, the same
                                                angle inflow_decomposition() uses

    Broadside flow. In rotor-borne flight the airframe stays level, so vertical
    motion meets the wing planform broadside; in wing-borne flight the airframe
    pitches onto its path and vertical speed is only a change of angle of
    attack, already carried by L and D. The vertical speed treated as broadside
    is w_n = (1 - mu) w, with mu the same hover->cruise blend weight used for
    the parasite drag, and the remaining dynamic pressure is streamwise:
    q_s = 1/2 rho (V^2 - w_n^2). Nothing is counted twice: in vertical flight
    q_s = 0 and only D_v acts; in wing-borne flight D_v -> 0.

    Rotor thrust cannot reverse: T_x is floored at the idle fraction of drag
    [C22] and T_z at zero, so tilt stays in [0, pi/2].

    Level flight (w = 0, accel = 0) is algebraically identical to the previous
    path-axis formulation, so hover, cruise, loiter and banked power -- and the
    drag calibration -- are unchanged.

    Drag depends on tilt and alpha; tilt depends on drag. Iterated to
    convergence [C12].
    """
    rho, _, a_snd = env.state(alt)
    w = ac.weight
    s = ac.geom.wing_area
    v_h = max(v_air, 0.0)
    gam = math.atan2(w_vert, v_h) if (v_h > 1e-9 or abs(w_vert) > 1e-9) else 0.0
    cg, sg = math.cos(gam), math.sin(gam)
    mu_r = regime_weights(ac, v_h)[0]
    w_n = (1.0 - mu_r) * w_vert                       # broadside vertical speed
    d_v = 0.5 * rho * w_n * abs(w_n) * s * 1.35       # signed, + when climbing
    q = 0.5 * rho * max(v_h * v_h + w_vert * w_vert - w_n * w_n, 1e-6)

    tilt = math.pi / 2.0 * (1.0 - mu_r)               # initial guess
    alpha, stalled, cd_total = 0.0, False, 0.0
    lift_share = 0.0
    thrust = w
    blend = {}

    for _ in range(itmax):
        # --- wing lift: what it can produce, capped by C_Lmax ---
        # [C25] Coordinated turn: lift must support n*W, n = 1/cos(bank).
        # Induced drag then scales as n^2, which is the energy cost of turning.
        load_factor = 1.0 / max(math.cos(bank), 1e-3)
        w_eff = w * hover_download_factor(ac, v_air) * load_factor
        cl_req = w_eff * cg / max(q * s, 1e-9)
        cl = soft_min(cl_req, ac.cl_max, scale=0.05)     # [C17] scale-aware
        cl = max(cl, 0.0)
        lift_deficit = cl_req > ac.cl_max                # meaningful stall test
        lift_wing = q * s * cl
        lift_wing = min(lift_wing, w_eff * cg)
        lift_share = lift_wing / max(w_eff, 1e-9)

        alpha, _ = wing_alpha(ac, cl)                    # [C11]
        # [C21] stall now means "the wing cannot make the required lift",
        # not merely "operating at C_Lmax" (which is true throughout hover).
        stalled = bool(lift_deficit and lift_share > 0.98)

        # --- drag at current tilt/alpha ---
        # the parasite build takes the thrust axis relative to the flow, as before
        cd_p, blend = blended_parasite_cd(ac, rho, v_h, a_snd, tilt - gam,
                                          alpha, lift_share)
        cd_i = ac.k_induced * cl ** 2
        cd_total = cd_p + cd_i
        drag = q * s * cd_total

        # --- force balance, earth axes ---
        t_vert = max(w_eff - lift_wing * cg + drag * sg + d_v, 0.0)
        t_horiz_raw = ac.mass * accel + drag * cg + lift_wing * sg
        # [C22] In descent/deceleration the required forward force can go
        # NEGATIVE (the aircraft needs drag, not thrust). Left unclamped,
        # atan2(t_vert, negative) returns tilt -> 180 deg, i.e. the model flips
        # the rotors around backwards. Clamp to an idle floor instead.
        t_idle = ac.idle_thrust_frac * max(drag, 0.0)
        t_horiz = max(t_horiz_raw, t_idle)
        thrust = math.hypot(t_vert, t_horiz)
        tilt_new = (math.atan2(t_vert, t_horiz)
                    if (t_vert > 1e-9 or t_horiz > 1e-9) else tilt)
        tilt_new = min(max(tilt_new, 0.0), math.pi / 2.0)      # [C22] physical range

        if abs(tilt_new - tilt) < tol:
            tilt = tilt_new
            break
        tilt = tilt + 0.6 * (tilt_new - tilt)             # damped

    return dict(thrust=thrust, tilt=tilt, alpha=alpha, stalled=stalled,
                bank=bank, load_factor=1.0 / max(math.cos(bank), 1e-3),
                turn_rate=G0 * math.tan(bank) / max(v_air, 1e-3),
                lift_share=lift_share, cd=cd_total, cl=cl,
                ld=(cl / cd_total if cd_total > 1e-9 else 0.0),
                drag=q * s * cd_total, **blend)


# ============================================================================
# Battery [C14]
# ============================================================================
def battery_draw(ac: Aircraft, bat: Battery, p_shaft: float, soc: float) -> dict:
    """Pack power drawn, including I^2R with SoC-dependent V_oc."""
    p_elec = p_shaft / (ac.eta_motor * ac.eta_esc) + ac.p_hotel
    voc = bat.open_circuit_voltage(soc)
    r = bat.r_internal
    disc = voc ** 2 - 4.0 * r * p_elec
    if disc <= 0.0:
        current = voc / (2.0 * r)
        limited = True
    else:
        current = (voc - math.sqrt(disc)) / (2.0 * r)
        limited = False
    p_drawn = voc * current
    return dict(p_drawn=p_drawn, current=current, v_oc=voc,
                ohmic_loss=current ** 2 * r, power_limited=limited)


# ============================================================================
# Mission integrator
# ============================================================================
@dataclass
class MissionResult:
    telemetry: pd.DataFrame
    summary: dict
    phase_summary: pd.DataFrame
    feasible: bool


class EVTOLModel:
    def __init__(self, ac: Aircraft = None, bat: Battery = None,
                 env: Environment = None, dt: float = 0.2):
        self.ac = ac or Aircraft()
        self.bat = bat or Battery()
        self.env = env or Environment()
        self.dt = dt

    # ---- core evaluation at a flight condition ----
    def evaluate(self, alt: float, v_air: float, gamma: float,
                 accel: float, w_vert: float, soc: float, bank: float = 0.0) -> dict:
        rho = self.env.rho(alt)
        tr = trim_solve(self.ac, self.env, alt, v_air, gamma, accel, w_vert, bank)

        p_avail = available_shaft_power(self.ac, soc, self.bat)   # [C8][C23]
        t_max = max_thrust(self.ac, rho, p_avail)
        thrust_cmd = tr["thrust"]
        thrust_used = min(thrust_cmd, t_max)
        thrust_saturated = thrust_cmd > t_max * 1.0001

        rp = rotor_power(self.ac, rho, thrust_used, tr["tilt"], v_air, w_vert)
        p_shaft = min(rp["p_shaft"], p_avail)
        power_saturated = rp["p_shaft"] > p_avail * 1.0001

        bd = battery_draw(self.ac, self.bat, p_shaft, soc)
        return dict(**tr, **rp, **bd, p_shaft_used=p_shaft, p_avail=p_avail,
                    thrust_used=thrust_used, thrust_cmd=thrust_cmd,
                    thrust_saturated=thrust_saturated, power_saturated=power_saturated,
                    thrust_margin=t_max / max(thrust_cmd, 1e-9))

    def _log(self, rec, t, phase, x, alt, v, soc, ev):
        soc = soc - ev["p_drawn"] * self.dt / self.bat.usable_j
        rec.append(dict(
            t=t, phase=phase.value, x_m=x, alt_m=alt, v_mps=v, soc=soc,
            p_shaft_kw=ev["p_shaft_used"] / 1e3, p_drawn_kw=ev["p_drawn"] / 1e3,
            p_induced_kw=ev["p_induced"] / 1e3, p_profile_kw=ev["p_profile"] / 1e3,
            p_axial_kw=ev["p_axial"] / 1e3, ohmic_kw=ev["ohmic_loss"] / 1e3,
            current_a=ev["current"], v_oc=ev["v_oc"],
            tilt_deg=math.degrees(ev["tilt"]), alpha_deg=math.degrees(ev["alpha"]),
            lift_share=ev["lift_share"], cl=ev["cl"], cd=ev["cd"], ld=ev["ld"],
            rpm=ev["rpm"], ct=ev["ct"], mu_adv=ev["mu_adv"],
            v_axial=ev["v_axial"], v_edgewise=ev["v_edgewise"],
            eta_prop_eff=ev["eta_prop_eff"], thrust_n=ev["thrust_used"],
            thrust_margin=ev["thrust_margin"], stalled=ev["stalled"],
            thrust_sat=ev["thrust_saturated"], power_sat=ev["power_saturated"],
            w_vtol=ev["w_vtol"], w_trans=ev["w_trans"], w_cruise=ev["w_cruise"],
        ))
        return soc

    def hover_power_w(self, alt: float = 0.0, soc: float = 1.0) -> float:
        return self.evaluate(alt, 0.0, 0.0, 0.0, 0.0, soc)["p_shaft"]

    def cruise_power_w(self, soc: float = 0.8) -> float:
        """Level cruise SHAFT power at the design cruise point (reporting)."""
        return self.evaluate(self.ac.alt_cruise, self.ac.v_cruise,
                             0.0, 0.0, 0.0, soc)["p_shaft"]

    def reserve_powers_w(self) -> tuple:
        """(hover, cruise) BATTERY power for reserve sizing.

        Drawn power, not shaft power: the simulation drains SoC with drawn
        power (`soc -= p_drawn*dt/usable_j`), so the reserve must be sized in
        the same currency or it buys less flying than it promises (shaft-based
        sizing gave 17.6 min instead of 20). Evaluated at a state of charge
        just above the floor, where reserve energy is actually spent; drawn
        power varies by <0.2% over SoC 0.2-0.8 in this model."""
        soc = self.bat.soc_floor + 0.1
        p_c = self.evaluate(self.ac.alt_cruise, self.ac.v_cruise, 0.0, 0.0, 0.0, soc)["p_drawn"]
        p_h = self.evaluate(0.0, 0.0, 0.0, 0.0, 0.0, soc)["p_drawn"]
        return p_h, p_c

    def reserve_soc(self) -> float:
        p_h, p_c = self.reserve_powers_w()
        return self.bat.reserve_soc(p_h, p_c)

    def fly(self, distance_m: float, hold_s: float = 0.0,
            payload_kg: Optional[float] = None,
            soc_initial: Optional[float] = None) -> MissionResult:
        ac, bat, env, dt = self.ac, self.bat, self.env, self.dt
        if payload_kg is not None:
            ac.mass_payload = payload_kg

        soc = soc_initial if soc_initial is not None else bat.soc_initial
        t, x, alt, v = 0.0, 0.0, 0.0, 0.0
        rec = []
        wind = env.wind_along_track

        # 1. vertical climb -------------------------------------------------
        while alt < ac.alt_transition - 1e-9:
            ev = self.evaluate(alt, 0.0, 0.0, 0.0, ac.roc_vertical, soc)
            alt = min(alt + ac.roc_vertical * dt, ac.alt_transition)
            x += wind * dt; t += dt
            soc = self._log(rec, t, Phase.VERT_CLIMB, x, alt, 0.0, soc, ev)

        # 2. optional hold ---------------------------------------------------
        th = 0.0
        while th < hold_s - 1e-9:
            ev = self.evaluate(alt, 0.0, 0.0, 0.0, 0.0, soc)
            th += dt; x += wind * dt; t += dt
            soc = self._log(rec, t, Phase.HOVER_HOLD, x, alt, 0.0, soc, ev)

        # 3. transition out (level acceleration) -----------------------------
        rho0 = env.rho(alt)
        v_trans = math.sqrt(2.0 * ac.weight / (rho0 * ac.geom.wing_area * ac.cl_max))
        while v < v_trans - 1e-9:
            ev = self.evaluate(alt, max(v, 2.0), 0.0, ac.accel_transition, 0.0, soc)
            v = min(v + ac.accel_transition * dt, v_trans)
            x += (v + wind) * dt; t += dt
            soc = self._log(rec, t, Phase.TRANSITION_OUT, x, alt, v, soc, ev)

        # 4. wing-borne climb ------------------------------------------------
        while alt < ac.alt_cruise - 1e-9:
            v = min(v + 0.5 * dt, ac.v_climb)
            gamma = math.asin(min(ac.roc_wing / max(v, 1.0), 0.5))
            ev = self.evaluate(alt, v, gamma, 0.0, ac.roc_wing, soc)
            alt = min(alt + ac.roc_wing * dt, ac.alt_cruise)
            x += (v * math.cos(gamma) + wind) * dt; t += dt
            soc = self._log(rec, t, Phase.CLIMB, x, alt, v, soc, ev)

        # geometry: reserve arrival distance ---------------------------------
        d_desc = (ac.alt_cruise - ac.alt_transition) / ac.rod_wing * ac.v_descent
        d_tin = v_trans ** 2 / (2.0 * ac.accel_transition)
        d_rem = max(distance_m - x - d_desc - d_tin, 0.0)

        # 5. cruise -----------------------------------------------------------
        dc = 0.0
        while dc < d_rem - 1e-9:
            v = min(v + 1.0 * dt, ac.v_cruise)
            ev = self.evaluate(alt, v, 0.0, 0.0, 0.0, soc)
            step = (v + wind) * dt
            dc += step; x += step; t += dt
            soc = self._log(rec, t, Phase.CRUISE, x, alt, v, soc, ev)

        # 6. wing-borne descent ------------------------------------------------
        while alt > ac.alt_transition + 1e-9:
            v = max(v - 0.5 * dt, ac.v_descent)
            gamma = -math.asin(min(ac.rod_wing / max(v, 1.0), 0.5))
            ev = self.evaluate(alt, v, gamma, 0.0, -ac.rod_wing, soc)
            alt = max(alt - ac.rod_wing * dt, ac.alt_transition)
            x += (v * math.cos(gamma) + wind) * dt; t += dt
            soc = self._log(rec, t, Phase.DESCENT, x, alt, v, soc, ev)

        # 7. transition in -----------------------------------------------------
        while v > 2.0:
            ev = self.evaluate(alt, max(v, 2.0), 0.0, -ac.accel_transition, 0.0, soc)
            v = max(v - ac.accel_transition * dt, 0.0)
            x += (v + wind) * dt; t += dt
            soc = self._log(rec, t, Phase.TRANSITION_IN, x, alt, v, soc, ev)

        # 8. vertical descent --------------------------------------------------
        while alt > 1e-9:
            ev = self.evaluate(alt, 0.0, 0.0, 0.0, -ac.rod_vertical, soc)
            alt = max(alt - ac.rod_vertical * dt, 0.0)
            x += wind * dt; t += dt
            soc = self._log(rec, t, Phase.VERT_DESCENT, x, alt, 0.0, soc, ev)

        df = pd.DataFrame(rec)
        ps = (df.groupby("phase", sort=False)
                .agg(duration_s=("t", "size"),
                     energy_kwh=("p_drawn_kw", lambda s: s.sum() * dt / 3600.0),
                     mean_p_kw=("p_drawn_kw", "mean"),
                     peak_p_kw=("p_drawn_kw", "max"),
                     mean_rpm=("rpm", "mean"),
                     dist_km=("x_m", lambda s: (s.iloc[-1] - s.iloc[0]) / 1000.0))
                .reset_index())
        ps["duration_s"] *= dt
        ps["energy_pct"] = 100 * ps.energy_kwh / ps.energy_kwh.sum()

        e_used = (1.0 - df.soc.iloc[-1]) * bat.usable_j / 3.6e6
        dkm = distance_m / 1000.0
        res = self.reserve_soc()
        summary = dict(
            distance_km=dkm, block_time_min=t / 60.0, energy_kwh=e_used,
            soc_final=df.soc.iloc[-1], reserve_soc=res,
            soc_margin=df.soc.iloc[-1] - res,
            wh_per_km=e_used * 1e3 / dkm if dkm > 0 else np.nan,
            wh_per_pax_km=e_used * 1e3 / dkm / 4.0 if dkm > 0 else np.nan,
            peak_power_kw=df.p_drawn_kw.max(),
            mean_cruise_ld=df.loc[df.phase == "cruise", "ld"].mean(),
            mean_cruise_eta=df.loc[df.phase == "cruise", "eta_prop_eff"].mean(),
            min_thrust_margin=df.thrust_margin.min(),
            any_saturation=bool(df.thrust_sat.any() or df.power_sat.any()),
            any_stall=bool(df.stalled.any()),
            ohmic_loss_kwh=df.ohmic_kw.sum() * dt / 3600.0,
            feasible=bool(df.soc.iloc[-1] >= res),
        )
        return MissionResult(df, summary, ps, summary["feasible"])

    def max_range_km(self, lo: float = 5.0, hi: float = 400.0,
                     soc0: float = None) -> float:
        """Range with reserve. `soc0` is the STARTING state of charge; None uses
        the battery's nominal initial SoC (typically 1.0). Aircraft depart at
        ~0.90, not 100%, so the schedulable-leg range should be computed at the
        real departure SoC -- otherwise legs that only close from a full pack get
        scheduled and burn into reserve / divert."""
        res = self.reserve_soc()
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if self.fly(mid * 1000.0, soc_initial=soc0).summary["soc_final"] >= res:
                lo = mid
            else:
                hi = mid
        return lo

    def max_hold_s(self, distance_m: float, lo: float = 0.0, hi: float = 1200.0) -> float:
        res = self.reserve_soc()
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if self.fly(distance_m, hold_s=mid).summary["soc_final"] >= res:
                lo = mid
            else:
                hi = mid
        return lo


# ============================================================================
# Tennessee network (unchanged from v1)
# ============================================================================
TN_VERTIPORTS = {
    "TRI": dict(city="Bristol/Johnson/Kingsport", name="Tri-Cities Regional",    lat=36.4752, lon=-82.4074),
    "CHA": dict(city="Chattanooga",               name="Lovell Field",           lat=35.0353, lon=-85.2038),
    "RZR": dict(city="Cleveland",                 name="Cleveland Rgnl Jetport", lat=35.1899, lon=-84.8099),
    "0A9": dict(city="Elizabethton",              name="Elizabethton Muni",      lat=36.3712, lon=-82.1733),
    "DKX": dict(city="Knoxville",                 name="Knoxville Downtown Is.", lat=35.9637, lon=-83.8738),
    "MBT": dict(city="Murfreesboro",              name="Murfreesboro Muni",      lat=35.8741, lon=-86.3797),
    "GKT": dict(city="Sevierville",               name="Gatlinburg-Pigeon Forge",lat=35.8579, lon=-83.5279),
    "M54": dict(city="Lebanon",                   name="Lebanon Muni",           lat=36.1822, lon=-86.3167),
    "MQY": dict(city="Smyrna",                    name="Smyrna Airport",         lat=36.0090, lon=-86.5202),
    "THA": dict(city="Tullahoma",                 name="Tullahoma Rgnl",         lat=35.3800, lon=-86.2463),
}


def haversine_km(a: tuple, b: tuple) -> float:
    R = 6371.0088
    la1, lo1 = map(math.radians, a)
    la2, lo2 = map(math.radians, b)
    dla, dlo = la2 - la1, lo2 - lo1
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def od_matrix_km() -> pd.DataFrame:
    ids = list(TN_VERTIPORTS)
    M = pd.DataFrame(0.0, index=ids, columns=ids)
    for i in ids:
        for j in ids:
            if i != j:
                M.loc[i, j] = haversine_km(
                    (TN_VERTIPORTS[i]["lat"], TN_VERTIPORTS[i]["lon"]),
                    (TN_VERTIPORTS[j]["lat"], TN_VERTIPORTS[j]["lon"]))
    return M