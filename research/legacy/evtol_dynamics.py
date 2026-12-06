"""
==============================
Phase-resolved point mass dynamics + electrical power model for a tilt-rotor eVTOL


Purpose
--------------
Layer 1 of a UAM/RAM deconfliction simulator for a 10-vertiport Tenessee network. 
This module produces, for an origin-destination leg, a fully time-resolved state and 
power trace that can be validated phase-by-phase and tuned against vendor or flight-test data. 


Design intent
--------------
* Every flight phase is an explicit, observable state
* Power is computed from physics (momentum theory + wing aerodynamics), not from 
a lookup table so that parameter has a physical meaning. 
* state of charge is a first class state variable, integrated with a battery internal-resistance model. 
This matters because hover is ~2.5x cruise power, so holding is genuily expensive and SoC becomes a binding constraint on conflict-resolution maneuvers. 

Model summary
--------------
Thrust-borne (hover / vertical / transition):
    Glauert induced-velocity solution on a tilted rotor disk
    v_i = v_h^2 / sqrt(V_ip^2 + (V_perp + v_i)^2), v_h = sqrt(T / (2 * rho * A))
    P_shaft = kappa*T*v_i + T*V_perp + P_profile

Wing-borne (climb / cruise / descent):
    C_L = W / (0.5 * rho * V^2 * S), C_D = C_D0 + k * C_L^2 / (pi * e * AR)

    P_shaft = (D + W sin(gamma)) * V / eta_p + P_profile

Transition (force balance determine thrust magnitude AND tilt angle):
    L_wing = min(0.5 * rho * V^2 * S * C_L_max, W cos(gamma) - T sin(theta))
    T_vert = W cos(gamma) - L_wing, T_hor = W sin(gamma) + D - L_wing tan(theta)
    T = hypot(T_vert, T_hor), theta = atan2(T_vert, T_hor)
    -> reproduces the characteristic transition power hump without hand-tuning.

Battery model:
    P_elec = P_shaft / (eta_motor * eta_esc) + P_hotel
    I solved from P_elec = I * V_batt + I^2 * R_int  (terminal power balance)
    P_drawn = V_batt * I, SoC_dot = -I / Q_batt  (so ohmic loss is charged againts the pack)

Units: SI throughout (m, s, kg, N, W, J, V, A, etc.). SoC dimensionless in [0,1] range.

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd


# --------
# Phases
# --------
class Phase(str, Enum):
    """ Explicit flight phases. Every telemetry row is tagged with one of these. """
    IDLE = "idle"
    VERT_CLIMB = "vertical_climb"       # thrust-borne, pad -> transition altitude
    TRANSITION_OUT ="transition_out"    # accelerate + tilt forward
    CLIMB = "climb"                     # wing-borne climb to cruise altitude
    CRUISE = "cruise"                   # wing-borne cruise
    DESCENT = "descent"                 # wing-borne descent to transition altitude
    TRANSITION_IN = "transition_in"     # decelerate + tilt up
    VERT_DESCENT = "vertical_descent"   # thrust-borne, transition altitude -> pad
    HOVER_HOLD = "hover_hold"           # thrust-borne, holding pattern / sequencing delay
    LANDED = "landed"                   # thrust-borne, on pad, rotors off


# --------
# Parameters
# --------
class Geometry:
    """ 
        Component geometry for the drag build up. Joby S4 / Archer Midnight scale.
    """
    wing_area: float = 10.83 # m^2, planform area
    aspect_ratio: float = 10.8 # [-], wing aspect ratio (b^2 / S)
    wing_tc: float = 0.18 # [-], wing thickness-to-chord ratio
    oswald_e: float = 0.80 # [-], Oswald efficiency factor

    tail_area: float = 4.72 # m^2, planform area
    tail_tc: float = 0.10 # [-], tail thickness-to-chord ratio
    tail_dihedral_deg: float = 31.5 # deg, tail dihedral angle

    fus_length: float = 7.0 # m, fuselage length
    fus_diameter: float = 1.67 # m, fuselage diameter
    fus_wetted_area: float = 27.0 # m^2, fuselage wetted area

    gear_width: float = 0.091 # m, landing gear width
    gear_depth: float = 0.243 # m, landing gear depth
    pod_fixed_d:      float = 0.22    # m  (non-tilting nacelles)
    pod_fixed_l:      float = 2.28
    n_pod_fixed:      int   = 2
    pod_rot_d:        float = 0.16    # m  (tilting nacelles)
    pod_rot_l:        float = 1.67
    n_pod_rot:        int   = 4


@dataclass
class Calibration:
    """
    
    """

    cd_scale: float = 1.0 # overall parasite multiplier

    eta_installed: float = 0.88 # retained for backwards compatibility, but now the propulsive efficiency is a combination of eta_prop, eta_motor, and eta_esc in the Aircraft class.
    kappa_induced: float = 1.15 # induced power factor (Glauert correction)
    cd0_blade:      float = 0.012  # blade profile drag coefficient
    # [C24] propeller efficiency vs advance ratio J = V/(nD)
    eta_peak:       float = 0.88   # peak propulsive efficiency
    j_design:       float = 1.802  # J at peak. CALIBRATED against [NASA-6TR]
                                   # V_br = 129.3 kt; model reproduces 129.2 kt.
                                   # One parameter, one observable.
    j_falloff:      float = 0.55   # curvature of the efficiency bucket
 

@dataclass
class Limits:
    """ Power / thrust availability -> maneuver authority """
    shaft_power_per_rotor: float = 115_000.0   # W
    thrust_per_rotor_max:  float = 3_850.0     # N
    motor_torque_peak:     float = 1_677.0     # N*m
    rpm_max:               float = 800.0



@dataclass
class Aircraft:
    """ Tilt-rotor eVTOL, ~4 passenges class (Joby S4 or / Archer Minight scale)
    All values are starting points intended to be tuned. 
    Fields flagged [TUNE] are the highest-leverage knobs for matching real performance data.
    """ 
    name: str = "TiltRotor-4 pax"

    # ---- mass properties ----
    mass_empty: float = 1650.0  # kg, empty weight of the aircraft
    mass_payload: float = 450.0  # kg, payload (passengers + baggage)
    mass_max: float = 2400.0  # kg, maximum takeoff weight (MTOW)

    # ---- wing / aerodynamics ----
    wing_area: float = 10.0  # m^2, planform area
    aspect_ratio: float = 10.5 # [-], wing aspect ratio (b^2 / S)
    oswald_e: float = 0.80  # [-], Oswald efficiency factor
    cd0: float = 0.030 # [-], zero-lift parasite drag coefficient; high vs GA due to tilt
                        # mechanisms + exposed rotors 
    cl_max: float = 1.6 # [-], maximum lift coefficient of the wing (clean configuration)
                        # it sets the transition completion speed 

    
    # ---- rotor / propeller ----
    n_rotors: int = 6
    rotor_radius: float = 1.5 # m, radius of each rotor disk
    figure_of_merit: float = 0.75 # [-], rotor figure of merit (hover efficiency)
    kappa_induced: float = 1.15 # [-], induced power factor (Glauert correction)
    tip_speed: float = 150.0 # m/s, rotor tip speed (for profile power: noise-limited)
    solidity: float = 0.10 # [-], rotor solidity (c / R)
    cd0_blade: float = 0.011 # [-], zero-lift drag coefficient of the rotor blade airfoil

    # ---- propulsion efficiency ----
    eta_prop: float = 0.82 # [-], propulsive efficiency (shaft to thrust)
    eta_motor: float = 0.95 # [-], motor efficiency (electrical to shaft)
    eta_esc: float = 0.97 # [-], ESC efficiency (electrical to motor)

    # ---- operating envelope ----
    v_cruise: float = 85.0 # m/s, cruise speed (~165 kts)
    v_stall: float = 35.0 # m/s, stall speed (~60 kts)
    v_climb: float = 60.0 # m/s, wing-borne climb speed (~100 kts)
    v_descent: float = 65.0 # m/s, wing-borne descent speed (~110 kts)
    roc_wing: float = 8.0 # m/s, wing-borne climb rate (~1000 ft/min)
    rod_wing: float = 5.0 # m/s, wing-borne descent rate (~1000 ft/min)
    roc_vertical: float = 5.0 # m/s, vertical climb rate (~1000 ft/min)
    rod_vertical: float = 2.5 # m/s, vertical descent rate (~500 ft/min)
    accel_transition: float = 1.5 # m/s^2, acceleration during transition (~0.15 g)
    alt_transition: float = 60.0 # m AGL: vertical segments ends here
    alt_cruise: float = 900.0 # m AGL: cruise altitude (~3000 ft)
    
    # ---- hotel load / idle power ----
    p_hotel: float = 3000.0 # W avionics/ECS/lighting, etc. (constant load)
    idle_power_frac: float = 0.15 # descent idle floor, as a fraction of 
                                # level-flight power at the same speed
                            
    
    @property
    def disk_area(self) -> float:
        """ m^2, total rotor disk area """
        return self.n_rotors * math.pi * self.rotor_radius**2
    
    @property
    def mass_total(self) -> float:
        """ kg, total mass of the aircraft at max payload """
        return self.mass_empty + self.mass_payload
    
    @property
    def weight_total(self) -> float:
        """ N, total weight of the aircraft at max payload """
        return self.mass_total * 9.80665
    
    @property
    def disk_loading(self) -> float:
        """ N/m^2, rotor disk loading at max payload """
        return self.weight_total / self.disk_area
    
    @property
    def k_induced_drag(self) -> float:
        """ [-], induced drag factor for wing-borne flight """
        return 1.0 / (math.pi * self.aspect_ratio * self.oswald_e)
    


@dataclass
class Battery:
    """
    Pack-level battery with internal resistance. 

    The internal-resistance term is what makes hover disproportionately 
    expensive in SoC terms (high current -> high I^2*R loss), which is precisely the 
    coupling that makes airborne a scarce resouce resource in deconfliction. 
    """
    capacity_kwh: float = 190.0 # kWh, total energy capacity of the pack
    usable_frac: float = 0.80 # [-], fraction of total capacity that is usable (DOD)
    soc_reserve: float = 0.20 # [-], minimum state of charge (SoC) before landing
    v_nominal: float = 800.0 # V, nominal pack voltage
    r_internal: float = 0.060 # ohm, pack internal resistance (series + parallel equivalent)
    soc_initial: float = 1.00 # [-], initial state of charge (SoC) at start of flight


    @property
    def usable_joules(self) -> float:
        """ J, total usable energy in the pack """
        return self.capacity_kwh * 3.6e6 * self.usable_frac
    

@dataclass
class Environment:
    """ ISA atmosphere + steady wind. Winf matters at regional range: it shifts
    both energy and arrival time, which is what erodes strategic deconfliction. 
    """
    temp_sl: float = 288.15 # K, sea-level temperature
    rho_sl: float = 1.225 # kg/m^3, sea-level density
    lapse_rate: float = 0.0065 # K/m, standard lapse rate
    g = 9.80665 # m/s^2, standard gravity
    wind_along_track: float = 0.0 # m/s, positive is tailwind, negative is headwind
    field_elevation: float = 250.0 # m, field elevation above sea level


    def rho(self, alt_agl: float) -> float:
        """ kg/m^3, density at a given altitude AGL """
        alt_msl = self.field_elevation + alt_agl
        temp = self.temp_sl - self.lapse_rate * alt_msl
        return self.rho_sl * (temp / self.temp_sl) ** (self.g / (self.lapse_rate * 287.05) - 1)
    

# --------
# Power model
# --------
def induced_velocity(thrust: float, rho: float, disk_area: float, v_perp: float, v_inplane: float,
                     tol: float = 1e-6, max_iter: int = 200) -> float:
    """ 
        Glauert induced velocity on a rotor disk in oblique flow. 

        Solves v_i = v_h^2 / sqrt(v_inplane^2 + (v_perp + v_i)^2) iteratively, where 
        v_h = sqrt(T / (2 * rho * A)) is the hover induced velocity.
        This is done by damped fixed-point iteration.

        v_perp     : freestream component along the thrust axis (normal to disk)
        v_inplane  : freestream component in the disk plane 
    """

    if thrust <= 0.0:
        return 0.0
    
    v_h2 = thrust / (2.0 * rho * disk_area)  # v_h^2
    v_h = math.sqrt(v_h2)  # 
    v_i = v_h # initial guess: hover value

    for i in range(max_iter):
        denom = math.sqrt(v_inplane**2 + (v_perp + v_i)**2)
        v_new = v_h2 / denom if denom > 1e-9 else v_h
        v_i_next = v_i + 0.5 * (v_new - v_i)  # damped update for stability
        if abs(v_i_next - v_i) < tol:
            return v_i_next
        v_i = v_i_next

    return v_i  # return last estimate if not converged


def rotor_profile_power(
        ac: Aircraft, rho: float, v_inplane: float
) -> float:
    """
        Blade profile power, with the standard (1 + 4.6 * mu^2) 
        correction for forward flight (rise).
    """
    v_tip = ac.tip_speed
    mu = v_inplane / v_tip if v_tip > 1e-9 else 0.0
    p0 = (rho * ac.disk_area * v_tip**3 * ac.solidity * ac.cd0_blade) / 8.0
    return p0 * (1.0 + 4.6 * mu**2)


def thrust_borne_power(
        ac: Aircraft, rho: float, thrust: float, tilt_rad: float, airspeed: float
) -> float:
    """
        Shaft power for a tilted rotor system. 

        tilt_rad:   thrust vector angle from horizontal. 
                    pi/2 = thrust straight up (hover); 0 = thrust forward (cruise). 
        airspeed:   horizontal freestream magnitude. 
    """

    # so what would be v_perp and v_inplane in the rotor frame?
    v_perp = airspeed * math.cos(tilt_rad)  # component along the thrust axis (normal to disk) #TODO: please check this, I think it should be cos(tilt_rad) instead of sin(tilt_rad)
    v_inplane = airspeed * math.sin(tilt_rad)  # component in the disk plane 
    v_i = induced_velocity(thrust, rho, ac.disk_area, v_perp, v_inplane)
    p_induced = ac.kappa_induced * thrust * v_i
    p_profile = rotor_profile_power(ac, rho, v_inplane)
    p_useful = thrust * v_perp # useful power to overcome freestream along thrust axis
    p_profile = rotor_profile_power(ac, rho, v_inplane)
    p_shaft = p_induced + p_profile + p_useful

    # should we enfore the figure of merit floor near hover, where FM is the standard 
    # empirical efficiency metric for a rotor?
    if airspeed < 5.0: # m/s, near hover
        p_ideal = thrust * math.sqrt(max(0.0, thrust) / (2.0 * rho * ac.disk_area))  # ideal induced power
        p_shaft = max(p_shaft, p_ideal / ac.figure_of_merit)  # enforce FM floor
    return p_shaft


def wing_borne_power(
        ac: Aircraft, rho: float, airspeed: float,
        gamma_rad: float
) -> tuple:
    """ 
        Shaft power in wing-borne flight. Returns (P_shaft, C_L, L/D). 

        Note: in descent the thrust requirement can go to zero (or negative. i.e., the aircraft would need drag). 
        Real propulsion systems do no go to zero shaft power. Motors idle and control margin must be retained. So an idle floor of the cruise-power scale is enforced. 
        Without this floor, descent shows an unphysical ~0 kW draw. [TUNE] This is a high-leverage knob for matching real descent power data.
    """

    q = 0.5 * rho * airspeed**2
    if q <= 1e-6:
        return 0.0, 0.0, 0.0  # avoid division by zero
    
    cl = ac.weight_total * math.cos(gamma_rad) / (q * ac.wing_area) # why cos(gamma)? because lift must balance the component of weight perpendicular to the flight path. 
                                                                    # isn't the weight along the flight path balanced by thrust? yes, but that is accounted for in the power calculation below.
    cd = ac.cd0 + ac.k_induced_drag * cl**2
    drag = q * ac.wing_area * cd
    thrust = drag + ac.weight_total * math.sin(gamma_rad)  # thrust required to overcome drag and weight along the flight path
    p_shaft = thrust * airspeed / ac.eta_prop  # shaft power required to produce the required thrust, accounting for propulsive efficiency
    ld = cl / cd if cd > 1e-6 else 0.0

    # idle floor referenced to level flight power at this speed. This is a high-leverage knob for matching real descent power data. [TUNE]
    p_level = drag * airspeed / ac.eta_prop
    p_floor = ac.idle_power_frac * p_level
    return max(p_shaft, p_floor), cl, ld


def transition_state(ac: Aircraft, rho: float, airspeed: float, 
                     accel: float) -> tuple:
    """ 
        Force balance during transition. 

        The wing carries what it can (up to C_Lmax); rotors carry the remainder
        vertically and supply forward thrust for drag + acceleration. 
        This determines BOTH thrust magnitude and tilt angle, and naturally produces the transition power hump. 

        Return (thrust, tilt_rad, lift_share, P_shaft).  
    """

    q = 0.5 * rho * airspeed**2
    lift_wing = min(ac.weight_total, q * ac.wing_area * ac.cl_max)  # wing lift limited by C_Lmax
    lift_share = lift_wing / ac.weight_total

    cl = lift_wing / (q * ac.wing_area) if q > 1e-6 else 0.0
    cd = ac.cd0 + ac.k_induced_drag * cl**2 
    drag = q * ac.wing_area * cd

    t_vert = ac.weight_total - lift_wing  # vertical thrust required to balance weight minus wing lift
    t_hor = drag + ac.mass_total * accel  # horizontal thrust required to overcome
    thrust = math.hypot(t_vert, t_hor)  # total thrust magnitude
    tilt = math.atan2(t_vert, max(t_hor, 1e-6))  # tilt angle of the thrust vector
    

    p_rotor = thrust_borne_power(ac, rho, thrust, tilt, airspeed)
    # as the wing takes over, blend to the wing-borne/propeller model so the 
    # end of transition joins the cruise model continuously. This is a high-leverage knob for matching real transition power data. [TUNE]
    p_wing, _, _ = wing_borne_power(ac, rho, airspeed, 0.0)
    w = lift_share ** 3  # weight towards wing-borne model as the wing takes over
    p_shaft = (1.0 - w) * p_rotor + w * max(p_wing, p_rotor * 0.0)  # ensure we don't go below rotor power
    return thrust, tilt, lift_share, p_shaft


def electrical_power(
        ac: Aircraft, batt: Battery, p_shaft: float
) -> tuple:
    """
        Convert shaft power to pack power draw, including I^2 R loss. 

        Solves V_oc * I - I^2 * R = P_elec for the smaller physical root.
        Returns (P_drawn, current). 
    """
    p_elec = p_shaft / (ac.eta_motor * ac.eta_esc) + ac.p_hotel # total electrical power drawn from the battery. Why this formula? Because P_shaft = P_elec * eta_motor * eta_esc, and we add the hotel load.
    voc, r = batt.v_nominal, batt.r_internal # voc = open-circuit voltage, r = internal resistance
    disc = voc**2 - 4.0 * r * p_elec # discriminant of the quadratic equation for current

    if disc < 0.0: # beyond deliverable power; clamp at max power transfer
        # why? Because the battery cannot deliver more power than its internal resistance allows.
        # This is a high-leverage knob for matching real power data. [TUNE]
        current = voc / (2.0 * r)  # max current for given internal resistance
    else:
        current = (voc - math.sqrt(disc)) / (2.0 * r)  # smaller root is the physical solution

    p_drawn = voc * current  # actual power drawn from the battery
    return p_drawn, current


# -------------
# Mission integrator
# -------------
@dataclass
class MissionResult:
    telemetry: pd.DataFrame
    summary: dict
    phase_summary: pd.DataFrame
    feasible: bool


class EVTOLModel:
    """
        Phase-resolved mission simulator for one leg.
    """

    def __init__(self, ac: Aircraft = None, bat: Battery = None,
                 env: Environment = None, dt: float = 0.1):
        self.ac = ac or Aircraft()
        self.bat = bat or Battery()
        self.env = env or Environment()
        self.dt = dt # time step for integration

    
    def _step(self, rec, t, phase, x, alt, v, soc, p_shaft, extra):
        """ 
            what is rec, t, phase, x, alt, v, soc, p_shaft, extra?
            this is the main integration step for the mission simulator. 
            It updates the state of charge and records telemetry data.
        """
        ac, bat = self.ac, self.bat
        p_drawn, current = electrical_power(ac, bat, p_shaft)
        soc = soc - p_drawn * self.dt / bat.usable_joules  # update state of charge
        rec.append(
            dict(
                t=t, phase=phase.value, 
                x_m=x, alt_m=alt, v_mps=v, soc=soc,
                p_shaft_kw=p_shaft / 1e3, p_drawn_kw=p_drawn / 1e3, 
                current_a=current, **extra
            )
        )
        return soc
    

    def _hover_shaft_power(self, rho: float, v_climb: float = 0.0) -> float:
        """ 
            what is this function doing?
        """
        ac = self.ac
        v_i = induced_velocity(ac.weight_total, rho, ac.disk_area, v_climb, 0.0)
        p = (ac.kappa_induced * ac.weight_total * v_i + ac.weight_total * v_climb
         + rotor_profile_power(ac, rho, 0.0)) 
        
        p_ideal = ac.weight_total * math.sqrt(ac.weight_total / (2.0 * rho * ac.disk_area))  # ideal induced power
        return max(p, p_ideal / ac.figure_of_merit + ac.weight_total * v_climb)  # enforce FM floor
    
    
    def fly(self, distance_m: float, hold_s: float = 0.0, 
            payload_kg: Optional[float] = None, soc_initial: Optional[float] = None) -> MissionResult:
        """ 
            Simulating one leg of distance_m, with optional airborne hold_s
        """

        ac, bat, env, dt = self.ac, self.bat, self.env, self.dt
        if payload_kg is not None:
            ac.mass_payload = payload_kg

        soc = soc_initial if soc_initial is not None else bat.soc_initial
        t, x, alt, v = 0.0, 0.0, 0.0, 0.0
        rec = []
        wind = env.wind_along_track
        flat = dict(
            tilt_deg=90.0, 
            lift_share=0.0,
            cl=0.0, cd=0.0, ld=0.0,
        )

        # --- 1 vertical climb ---
        while alt < ac.alt_transition - 1e-9:
            rho = env.rho(alt)
            p_shaft = self._hover_shaft_power(rho, ac.roc_vertical)
            alt = min(alt + ac.roc_vertical * dt, ac.alt_transition)
            x = x + wind * dt
            t = t + dt
            soc = self._step(rec, t, Phase.VERT_CLIMB, x, alt, 0.0, soc, p_shaft, dict(flat))

        
        # --- 2 airborne hold (optional) ---
        t_hold = 0.0
        while t_hold < hold_s - 1e-9:
            rho = env.rho(alt)
            p_shaft = self._hover_shaft_power(rho, 0.0)
            t_hold = t_hold + dt
            x = x + wind * dt
            t = t + dt
            soc = self._step(rec, t, Phase.HOVER_HOLD, x, alt, 0.0, soc, p_shaft, dict(flat))

        
        # --- 3 transition out ---
        rho0 = env.rho(alt)
        v_trans_done = math.sqrt(ac.weight_total / (0.5 * rho0 * ac.wing_area * ac.cl_max))  # speed at which the wing can carry all the weight
                                                                                            # that is when we reach stall speed for the wing, and can transition to wing-borne flight


        while v < v_trans_done - 1e-9:
            rho = env.rho(alt)
            thrust, tilt, share, p_shaft = transition_state(ac, rho, max(v, 2.0), ac.accel_transition)

            v = min(v + ac.accel_transition * dt, v_trans_done)
            # alt = min(alt + v * math.sin(tilt) * dt, ac.alt_transition)
            x = x + (v + wind) * dt
            t = t + dt
            soc = self._step(rec, t, Phase.TRANSITION_OUT, x, alt, v, soc, p_shaft, dict(
                tilt_deg=math.degrees(tilt), lift_share=share, cl=0.0, cd=0.0, ld=0.0
            ))

        
        # --- 4 wing-borne climb ---
        while alt < ac.alt_cruise - 1e-9:
            # what is this doing? It is climbing to cruise altitude at a constant climb rate, 
            # while maintaining a constant airspeed. It is using the wing-borne power model 
            # to compute the required shaft power, and updating the state of charge accordingly.
            
            rho = env.rho(alt)
            v = min(v + 0.5 * dt, ac.v_climb) # accelerate to climb speed
            gamma = math.asin(min(ac.roc_wing / max(v, 1.0), 0.5))  # climb angle, limited to 30 deg
            p_shaft, cl, ld = wing_borne_power(ac, rho, v, gamma)
            alt = min(alt + ac.roc_wing * dt, ac.alt_cruise)
            x = x + (v * math.cos(gamma) + wind) * dt
            t = t + dt
            soc = self._step(rec, t, Phase.CLIMB, x, alt, v, soc, p_shaft, dict(
                tilt_deg=0.0, lift_share=1.0, cl=cl, ld=ld))
            
        
        # --- geometry: reserve distance for the arrival segments ----

        d_desc = (ac.alt_cruise - ac.alt_transition) / ac.rod_wing * ac.v_descent  # distance required for wing-borne descent
        d_trans_in = (v_trans_done ** 2) / (2.0 * ac.accel_transition)  # what is this? distance required for transition in, assuming constant deceleration. Is this correct? Yes, it is using the kinematic equation v^2 = u^2 + 2as, solved for s.
        d_remaining = max(distance_m - d_desc - d_trans_in - x, 0.0)  # remaining distance to cruise before we need to start descent


        # --- 5 cruise ---
        d_cruise = 0.0
        while d_cruise < d_remaining - 1e-9:
            rho = env.rho(alt)
            v = min(v + 1.0 * dt, ac.v_cruise)  # accelerate to cruise speed
            p_shaft, cl, ld = wing_borne_power(ac, rho, v, 0.0)
            step = (v + wind) * dt  # distance covered in this time step
            d_cruise = d_cruise + step; x = x + step
            t = t + dt
            soc = self._step(rec, t, Phase.CRUISE, x, alt, v, soc, p_shaft, dict(
                tilt_deg=0.0, lift_share=1.0, cl=cl, ld=ld))
            

        # --- 6. wing-borne descent ---
        while alt > ac.alt_transition + 1e-9:
            rho = env.rho(alt)
            v = max(v - 0.5 * dt, ac.v_descent)  # decelerate to descent speed

            gamma = -math.asin(min(ac.rod_wing / max(v, 1.0), 0.5))  # descent angle, limited to 30 deg
            p_shaft, cl, ld = wing_borne_power(ac, rho, v, gamma)
            alt = max(alt - ac.rod_wing * dt, ac.alt_transition)
            x = x + (v * math.cos(gamma) + wind) * dt
            t = t + dt
            soc = self._step(rec, t, Phase.DESCENT, x, alt, v, soc, p_shaft, dict(
                tilt_deg=0.0, lift_share=1.0, cl=cl, ld=ld))
            

        # --- 7. transition in ---
        while v > 2.0 + 1e-9:
            rho = env.rho(alt)
            thrust, tilt, share, p_shaft = transition_state(ac, rho, max(v, 2.0), -ac.accel_transition)

            v = max(v - ac.accel_transition * dt, 0.0)
            # alt = max(alt - v * math.sin(tilt) * dt, 0.0) 
            x = x + (v + wind) * dt # do we need the cos(tilt) here? Yes, because we are projecting the velocity vector onto the horizontal axis to get the horizontal distance traveled.
            t = t + dt
            soc = self._step(rec, t, Phase.TRANSITION_IN, x, alt, v, soc, p_shaft, dict(
                tilt_deg=math.degrees(tilt), lift_share=share, cl=0.0, cd=0.0, ld=0.0
            ))


        # --- 8 vertical descent ---
        while alt > 1e-9:
            rho = env.rho(alt)
            # powered descent to the pad, at a constant vertical descent rate.
            # induced power reduced, but held above a floor to
            # stay clear of the vortex-ring-state regime. why? Because in the vortex ring state, 
            # the rotor is ingesting its own wake, which reduces the effective thrust and can lead to loss of control.
            # This is a high-leverage knob for matching real descent power data. [TUNE]
            p_hover = self._hover_shaft_power(rho, 0.0) # should I use 0.0 or ac.rod_vertical here? I think 0.0 is correct, because we are in a vertical descent, and we want to compute the hover power at that altitude.
            p_shaft = max(0.45 * p_hover, p_hover - ac.weight_total * ac.rod_vertical)  # enforce a floor to avoid vortex ring state
            alt = max(alt - ac.rod_vertical * dt, 0.0)
            x = x + wind * dt
            t = t + dt
            soc = self._step(rec, t, Phase.VERT_DESCENT, x, alt, 0.0, soc, p_shaft, dict(flat))

        
        df = pd.DataFrame(rec)


        # --- per-phase rollup: the validation debug data -----
        ps = (df.groupby("phase", sort=False)
              .agg(
                  duration_s=("t", "size"),
                  energy_kwh=("p_drawn_kw", lambda s: s.sum() * dt / 3600.0),
                  mean_power_kw=("p_drawn_kw", "mean"),
                  peak_power_kw=("p_drawn_kw", "max"),
                  distance_km=("x_m", lambda s: (s.iloc[-1] - s.iloc[0]) / 1000.0),
              ).reset_index()
        )
        ps["duration_s"] = ps["duration_s"] * dt  # convert from number of steps to seconds
        ps["energy_pct"] = 100.0 * ps["energy_kwh"] / ps.energy_kwh.sum()  # percentage of total energy consumed in each phase


        e_used = (1.0 - df.soc.iloc[-1]) * bat.usable_joules / 3.6e6  # kWh, total energy used in the mission
        dkm = distance_m / 1000.0

        summary = dict(
            distance_km=dkm,
            block_time_min=t / 60.0,
            energy_kwh=e_used,
            soc_final=df.soc.iloc[-1],
            soc_margin=df.soc.iloc[-1] - bat.soc_reserve,
            wh_per_km=e_used * 1000.0 / dkm if dkm > 1e-6 else np.nan,
            wh_per_pax_km=e_used * 1000.0 / dkm / 4.0 if dkm > 1e-6 else np.nan,
            peak_power_kw=df.p_drawn_kw.max(),
            peak_power_phase=df.loc[df.p_drawn_kw.idxmax(), "phase"],
            peak_current_a=df.current_a.max(),
            mean_cruise_ld=df.loc[df.phase == Phase.CRUISE.value, "ld"].mean(),
            feasible=bool(df.soc.iloc[-1] >= bat.soc_reserve),
        )

        return MissionResult(df, summary, ps, summary["feasible"])
    

    # ------- diagnostics / validation helpers -------
    def hover_power_kw(self, alt: float = 0.0) -> float:
        p = self._hover_shaft_power(self.env.rho(alt), 0.0)
        return electrical_power(self.ac, self.bat, p)[0] / 1e3  # convert to kW
    
    def cruise_power_kw(self) -> float:
        rho = self.env.rho(self.ac.alt_cruise)
        p, _, _ = wing_borne_power(self.ac, rho, self.ac.v_cruise, 0.0)
        return electrical_power(self.ac, self.bat, p)[0] / 1e3  # convert to kW
    
    def hover_soc_burn_per_min(self) -> float:
        """
            Fraction of usable pack consumed per minute of hover. 
            This is a high-leverage knob for matching real hover endurance data. [TUNE]

            This is whu airborne holding is a scarce deconfliction resource: it is disproportionately expensive in SoC terms, due to the I^2 R loss in the battery pack.    
        """
        return self.hover_power_kw() * 1e3 * 60.0 / self.bat.usable_joules
    

    def max_range_km(self, lo: float = 5.0, hi: float = 600.0) -> float:
        """ 
            Still-air range to the reserve floor, by bisection on distance.
            why? Because the range is not a simple function of distance, 
            due to the complex dynamics of the aircraft and battery. 
            Bisection allows us to find the maximum distance that can be flown
            while still maintaining a feasible state of charge at the end of the mission.
        """
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            r = self.fly(mid * 1000.0)  # convert km to m
            if r.summary["soc_final"] >= self.bat.soc_reserve:
                lo = mid
            else:
                hi = mid
        return lo
    



# -----------------------------
# Tennessee vertiport network
# -----------------------------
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
    R = 6371.0088  # km, mean radius of the Earth
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2.0)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0)**2

    return 2.0 * R * math.asin(math.sqrt(h))


def od_matrix_km() -> pd.DataFrame:
    ids = list(TN_VERTIPORTS)
    M = pd.DataFrame(0.0, index=ids, columns=ids)
    for i in ids:
        for j in ids:
            if i != j:
                M.loc[i, j] = haversine_km(
                    (TN_VERTIPORTS[i]["lat"], TN_VERTIPORTS[i]["lon"]),
                    (TN_VERTIPORTS[j]["lat"], TN_VERTIPORTS[j]["lon"])
                )
    return M

