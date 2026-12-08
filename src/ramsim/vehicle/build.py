"""
ramsim.vehicle.build
====================
Canonical constructors for the two reference configurations, so every script
(validation, plotting, sensitivity, the future multi-agent sim) instantiates
identical vehicles.

  build_nasa()          NASA 6TR-E, full-electric  [NASA-6TR]
  build_joby(tech=...)  Joby-S4-class, CALIBRATED to demonstrated performance
  build_joby_uncalibrated()  the same airframe before that calibration, kept
                        so the two can be plotted against each other
  build_aurora_baseline()    the battery team's reference vehicle
"""
from __future__ import annotations
import math
import ramsim.vehicle.config as cfg
import ramsim.vehicle.dynamics as v2

KT = 0.514444
N = cfg.NASA_6TR_E
J = cfg.JOBY_S4_CLASS


def build_nasa(dt: float = 0.25) -> v2.EVTOLModel:
    """NASA six-tiltrotor, full-electric. Every parameter from the published tables."""
    g = v2.Geometry(
        wing_area=N["wing_area_m2"], aspect_ratio=N["wing_ar"], wing_tc=0.20,
        oswald_e=0.80, tail_area=N["tail_area_m2"], tail_tc=0.23,
        tail_dihedral_deg=N["tail_dihedral_deg"],
        fus_length=7.04, fus_diameter=1.67, fus_wetted=27.0)
    cal = v2.Calibration(cd_scale=1.052, kappa_induced=1.15,
                         cd0_blade=0.012, j_design=1.802)
    lim = v2.Limits(shaft_power_per_rotor=N["mrp_per_motor_w"],
                    thrust_per_rotor_max=6000.0,
                    motor_torque_peak=2400.0, rpm_max=1300.0)
    ac = v2.Aircraft(name="NASA 6TR-E", geom=g, cal=cal, lim=lim)
    ac.mass_empty = N["dgw_kg"] - N["payload_kg"]
    ac.mass_payload = N["payload_kg"]
    ac.n_rotors = N["n_rotors"]
    ac.rotor_radius = N["rotor_radius_m"]
    ac.n_blades = N["n_blades"]
    ac.solidity = N["solidity"]
    ac.tip_speed_hover = N["tip_speed_hover"]
    ac.tip_speed_cruise_frac = N["tip_speed_cruise_frac"]
    ac.__post_init__()
    ac.p_hotel = N["accessory_loss_w"]
    ac.v_cruise = N["v_br_kt"] * KT
    ac.alt_cruise = 150.0
    ac.cl_max = 1.60
    bat = v2.Battery(capacity_kwh=N["battery_capacity_j"] / 3.6e6, usable_frac=0.85,
                     v_nominal=800.0, r_internal=0.040,
                     reserve_min_cruise=N["reserve_cruise_min"], reserve_min_hover=0.0)
    env = v2.Environment(field_elev=N["mission_alt_ft"] * 0.3048)
    return v2.EVTOLModel(ac=ac, bat=bat, env=env, dt=dt)


def battery_scale() -> float:
    """Pack-energy multiplier of the next-generation battery scenario
    (env RAMSIM_BATTERY_SCALE, default 1.0 = the calibrated Joby S4)."""
    import os
    return float(os.environ.get("RAMSIM_BATTERY_SCALE") or 1.0)


def build_joby(tech: str = "current", dt: float = 0.25,
               reserve_min_cruise: float = 20.0,
               battery_kwh: float = 198.0) -> v2.EVTOLModel:
    """Joby S4, CALIBRATED to the company's demonstrated performance.

    Sources (2024): Joby "completed a flight of more than 150 miles" -- 154.6 sm
    (249 km) on a single charge, 1 h 17 min aloft, up to 200 mph, pilot + 4 pax,
    NMC811 / graphite cells; the aircraft carries a **150-180 kWh** pack and quotes
    ~**100 mi (161 km) operational range with reserves**; six motors, ~1,416 kW
    installed. (jobyaviation.com; FAA JAS4-1 special-class criteria; evtol.news.)

    An earlier version derived the pack from the NASA battery mass fraction and gave
    a 122 kWh pack that -- crushed by a 20-min cruise reserve (60% of a small pack!)
    -- flew only ~38 km. This build instead sets the pack, installed power, weight
    and cruise to Joby's published numbers, and tunes the airframe (higher aspect
    ratio, cleaner drag) so THIS model's first-principles trim reproduces Joby's
    range: L/D ~16, cruise ~160 kW at 145 kt, range@90% ~150 km -- matching the
    100-mile operational spec. (Our conservative trim lands ~20% under the 154-mile
    to-empty DEMO, the same gap we see against simplified manufacturer/Breguet range
    claims; the demo is a single-charge stunt to near-empty, not an operational range.)

    `battery_kwh` overrides the pack (150-180 kWh band); `reserve_min_cruise`
    defaults to a realistic 10 min (per the Joule eVTOL-battery study). `tech` is
    retained for interface compatibility and only labels the vehicle.
    """
    # WING: the published planform. 35 ft span (10.67 m) at AR 10 gives
    # 11.38 m^2. The 35 ft is Joby's published figure and is also what the
    # Gonzalez & Huynh OpenVSP parametric model uses (AIAA 2025-3637,
    # doi:10.2514/6.2025-3637), from which the rest of the geometry comes.
    #
    # This replaces a 14.5 m^2 / AR 12.5 wing that implied a 13.46 m (44.2 ft)
    # span -- 26% wider than the aircraft -- and bought about a third of the
    # old range match from span the S4 does not have.
    g = v2.Geometry(wing_area=11.38, aspect_ratio=10.0, wing_tc=0.15, oswald_e=0.85,
                    tail_area=3.0, tail_tc=0.18, tail_dihedral_deg=37.0,
                    fus_length=6.4, fus_diameter=1.5, fus_wetted=22.0)
    # THE ONE TUNED NUMBER. cd_scale is calibrated against LIFT-TO-DRAG, not
    # against power or range directly: L/D is purely aerodynamic, so it is the
    # observable this knob actually controls. Power couples L/D, mass and
    # propulsive efficiency, and fitting one knob to two observables is
    # over-determined.
    #
    # Solved so the aircraft makes its published 161 km (100 mi) operational
    # range at 112 kt from a full pack with the SFAR 20-minute VFR reserve
    # intact. The answer is 1.091 -- within 9% of the generic first-principles
    # calibration, i.e. no special pleading about cleanliness -- and gives
    # L/D 13.5, between the 12.5 of the published study point and the 13.7 this
    # model produces untuned.
    cal = v2.Calibration(cd_scale=1.091, kappa_induced=1.12, cd0_blade=0.011,
                         j_design=1.802)
    lim = v2.Limits(shaft_power_per_rotor=236e3, thrust_per_rotor_max=7000.0,
                    motor_torque_peak=2600.0, rpm_max=1500.0)   # 6 x 236 = 1416 kW
    ac = v2.Aircraft(name="Joby S4 (calibrated)", geom=g, cal=cal, lim=lim)
    # PUBLISHED masses, not a rounded guess. Joby's production prototype is
    # specified at MTOW 5,300 lb (2,404 kg), empty 4,300 lb (1,950 kg), max payload
    # 1,000 lb (453 kg) -- 1 pilot + 4 passengers. (evtol.news S4 production
    # prototype; The Air Current, production-spec disclosure.) A fully booked
    # flight is therefore 2,403 kg, i.e. at MTOW.
    #   WAS 2,200 kg MTOW / 1,746 kg empty, which is 8.5% light and made every
    #   energy and range number optimistic by roughly that much.
    ac.mass_empty = 1950.0
    ac.mass_payload = 453.0
    ac.n_rotors = 6
    ac.rotor_radius = 1.50
    ac.n_blades = 5
    ac.solidity = N["solidity"]
    ac.tip_speed_hover = N["tip_speed_hover"]
    ac.tip_speed_cruise_frac = 0.55
    ac.__post_init__()
    ac.p_hotel = 5000.0
    # 112 kt, near this model's best-range speed, and the condition at which
    # the published cruise-performance point (98 kW, L/D 12.5) is quoted. Joby
    # publishes a 200 mph (174 kt) MAXIMUM; there is no published cruise speed.
    # The network can override this per O-D pair (`cruise_speed_kt` on a route),
    # the same way it overrides altitude -- long legs should fly nearer best
    # range for energy margin. See docs/CONFIGURATION.md section 2.
    ac.v_cruise = 112.0 * KT
    ac.alt_cruise = 460.0
    ac.cl_max = 1.55
    # NEXT-GENERATION BATTERY SCENARIO: RAMSIM_BATTERY_SCALE scales the pack's
    # ENERGY at unchanged pack and vehicle mass, i.e. higher cell specific
    # energy (scale s: pack ~235*s Wh/kg, cell ~288*s Wh/kg at the same
    # packaging fraction). Unset = the calibrated S4. The 20-min reserve stays a
    # fixed amount of energy, so its share of the pack falls.
    #
    # PACK POWER IS HELD at the calibrated pack's value (2026-12-07): the
    # discharge limit is c_rate * capacity, so scaling energy at a fixed C-rate
    # would also raise available power by the same factor -- an unstated
    # assumption that energy-dense cells deliver proportionally more power.
    # Same mass and the same specific power is the neutral assumption, so the
    # C-rate limit is divided by s. Internal resistance is likewise unchanged.
    s_bat = battery_scale()
    battery_kwh = battery_kwh * s_bat
    bat = v2.Battery(capacity_kwh=battery_kwh, usable_frac=0.85, v_nominal=800.0,
                     r_internal=0.045, reserve_min_cruise=reserve_min_cruise,
                     reserve_min_hover=0.0)
    bat.c_rate_max = bat.c_rate_max / s_bat
    env = v2.Environment(field_elev=250.0)
    m = v2.EVTOLModel(ac=ac, bat=bat, env=env, dt=dt)
    m.tech_label = f"Joby S4 ({battery_kwh:.0f} kWh, {tech})"
    return m


def build_joby_uncalibrated(tech: str = "current", dt: float = 0.25,
                           reserve_min_cruise: float = 20.0) -> v2.EVTOLModel:
    """The Joby build BEFORE calibration, kept so the calibration can be shown.

    This is the original construction, reproduced verbatim from the first
    version of this file. It is first-principles throughout: battery mass is
    the NASA 6TR-E mass fraction (24% of gross) converted at the technology
    level's pack specific energy, and the airframe is the published planform
    with a generic drag calibration. Nothing is fitted to Joby's demonstrated
    performance.

    WHAT IT GETS WRONG, and why it is worth a slide. The mass fraction gives a
    122 kWh pack. A 20-minute cruise reserve then takes about 60% of a pack
    that small, and the aircraft flies roughly 38 km -- against the ~160 km
    Joby quotes operationally and the 249 km they have demonstrated. The error
    is not in the physics; it is in sizing the battery from another aircraft's
    mass fraction and then applying an absolute reserve to it.

    `build_joby` instead sets pack, installed power, mass and cruise speed to
    Joby's published figures and tunes ONE aerodynamic knob so the model's own
    trim reproduces their range. The two builds together are the argument for
    doing that: identical physics, different inputs, and only one of them
    matches an aircraft that exists.

    Not for use in a simulation. It is here to be plotted against
    `build_joby`, and `research/figures/make_power_model_figs.py` does.
    """
    t = cfg.BATTERY_TECH[tech]
    bat_mass = J["mtow_kg"] * (N["battery_mass_kg"] / N["dgw_kg"])
    kwh = cfg.pack_energy_kwh(bat_mass, tech)

    g = v2.Geometry(wing_area=J["wing_area_m2"], aspect_ratio=J["wing_ar_assumed"],
                    wing_tc=0.18, tail_area=3.5, tail_tc=0.20,
                    tail_dihedral_deg=37.0, fus_length=6.4, fus_diameter=1.6,
                    fus_wetted=24.0)
    cal = v2.Calibration(cd_scale=1.052, kappa_induced=1.15,
                         cd0_blade=0.012, j_design=1.802)
    lim = v2.Limits(shaft_power_per_rotor=150e3, thrust_per_rotor_max=6500.0,
                    motor_torque_peak=2400.0, rpm_max=1300.0)
    ac = v2.Aircraft(name=f"Joby-class, uncalibrated ({tech})",
                     geom=g, cal=cal, lim=lim)
    ac.mass_empty = J["mtow_kg"] - J["payload_kg"]
    ac.mass_payload = J["payload_kg"]
    ac.n_rotors = J["n_rotors"]
    ac.rotor_radius = 1.50
    ac.n_blades = 5
    ac.solidity = N["solidity"]
    ac.tip_speed_hover = N["tip_speed_hover"]
    ac.tip_speed_cruise_frac = 0.50
    ac.__post_init__()
    ac.v_cruise = 130.0 * KT
    ac.alt_cruise = 610.0
    ac.cl_max = 1.55
    bat = v2.Battery(capacity_kwh=kwh, usable_frac=t["usable_frac"],
                     v_nominal=800.0, r_internal=0.050,
                     reserve_min_cruise=reserve_min_cruise, reserve_min_hover=0.0)
    env = v2.Environment(field_elev=250.0)
    m = v2.EVTOLModel(ac=ac, bat=bat, env=env, dt=dt)
    m.battery_mass_kg = bat_mass
    m.tech_label = t["label"]
    return m


def build_paper_ref(dt: float = 0.25, alt_cruise_m: float = 305.0,
                    field_elev_m: float = 250.0,
                    reserve_min_cruise: float = 10.0) -> v2.EVTOLModel:
    """A TODAY-technology reference vehicle, purpose-built around a 200 Wh/kg pack.

    Source: Yang, Liu, Ge, Rountree & Wang, *"Challenges and key requirements of
    batteries for eVTOL aircraft,"* Joule 5, 1644-1659 (2021), Table S1 -- a
    sample 150-km-range eVTOL with a **200 Wh/kg pack** (achievable with today's
    cells + cell-to-pack integration). This is the honest "current technology"
    counterpoint to swapping cells into the heavy NASA airframe (which strands the
    fleet): a vehicle DESIGNED for the battery, not retrofitted to it.

    Table S1 design inputs matched here: GTOM 2000 kg, payload 400 kg, battery
    120 kWh (200 Wh/kg x 600 kg, omega_bat 0.30), disk loading 343 N/m^2, cruise
    L/D ~14, cruise 240 km/h, and the paper's 1000 ft (305 m) operating altitude
    with a 10-min cruise reserve. The airframe geometry is chosen to REPRODUCE the
    paper's disk loading and L/D; the resulting power and range then come out of
    THIS model's first-principles trim (not the paper's lumped-efficiency Breguet
    model), so the two range numbers are an independent cross-check, not a fit.
    """
    GTOM, payload, sigma, n_rot = 2000.0, 400.0, 343.0, 6
    R = math.sqrt(GTOM * 9.80665 / (n_rot * math.pi * sigma))   # radius for sigma
    g = v2.Geometry(wing_area=14.0, aspect_ratio=11.0, wing_tc=0.15,
                    oswald_e=0.82, tail_area=2.5, tail_tc=0.20,
                    tail_dihedral_deg=37.0, fus_length=6.0, fus_diameter=1.5,
                    fus_wetted=20.0)
    cal = v2.Calibration(cd_scale=1.0, kappa_induced=1.15, cd0_blade=0.012,
                         j_design=1.802)
    lim = v2.Limits(shaft_power_per_rotor=140e3, thrust_per_rotor_max=6500.0,
                    motor_torque_peak=2400.0, rpm_max=1300.0)
    ac = v2.Aircraft(name="Paper-ref 200Wh/kg (Joule Table S1)", geom=g, cal=cal,
                     lim=lim)
    ac.mass_empty = GTOM - payload            # structure + 600 kg battery
    ac.mass_payload = payload
    ac.n_rotors = n_rot
    ac.rotor_radius = R
    ac.n_blades = 5
    ac.solidity = N["solidity"]
    ac.tip_speed_hover = N["tip_speed_hover"]
    ac.tip_speed_cruise_frac = 0.50
    ac.__post_init__()
    ac.p_hotel = 8000.0                        # smaller 4-seat vehicle
    ac.v_cruise = 240.0 / 3.6                  # 66.7 m/s (240 km/h)
    ac.alt_cruise = alt_cruise_m               # 1000 ft, the paper's altitude
    ac.cl_max = 1.55
    bat = v2.Battery(capacity_kwh=120.0, usable_frac=0.85, v_nominal=800.0,
                     r_internal=0.050, reserve_min_cruise=reserve_min_cruise,
                     reserve_min_hover=0.0)
    env = v2.Environment(field_elev=field_elev_m)
    return v2.EVTOLModel(ac=ac, bat=bat, env=env, dt=dt)


def best_range_speed(model: v2.EVTOLModel, lo=0.4, hi=1.4, n=70):
    """V_br = argmax V/P (equivalently min drag for a constant-mass electric)."""
    import numpy as np
    best = (-1.0, model.ac.v_cruise)
    for v in np.linspace(lo * model.ac.v_cruise, hi * model.ac.v_cruise, n):
        ev = model.evaluate(model.ac.alt_cruise, v, 0, 0, 0, 0.85)
        r = v / max(ev["p_drawn"], 1.0)
        if r > best[0]:
            best = (r, v)
    return best[1]


def min_power_speed(model: v2.EVTOLModel, lo=0.35, hi=1.4, n=80):
    """Minimum-power (loiter/endurance) speed and the power there.

    This is the speed a tilt-rotor flies in a terminal-area holding pattern.
    It is NOT the hover condition: a wing-borne racetrack costs roughly a
    quarter of hovering, so pricing airborne holding at hover power
    overstates its cost by ~4x.

    Returns (V_loiter [m/s], P_loiter [W]).
    """
    import numpy as np
    best = (float("inf"), model.ac.v_cruise)
    for v in np.linspace(lo * model.ac.v_cruise, hi * model.ac.v_cruise, n):
        ev = model.evaluate(model.ac.alt_cruise, v, 0, 0, 0, 0.60)
        if ev["p_drawn"] < best[0]:
            best = (ev["p_drawn"], v)
    return best[1], best[0]


def vehicle_ops_params(model: v2.EVTOLModel) -> dict:
    """Vehicle parameters the vertiport simulation needs, DERIVED from the model.

    Replaces an earlier `vp_params.json` that was written by an ad-hoc inline
    command and read by plot_vertiport.py -- an orphan artefact that existed on
    disk but was generated by no committed script, so a clean checkout would
    fail. Everything here is now computed on demand from the vehicle model, so
    the vertiport results cannot silently drift from the dynamics they assume.
    """
    v_loiter, p_loiter = min_power_speed(model)
    return dict(
        p_loiter=p_loiter,                       # W, wing-borne holding
        p_hover=model.hover_power_w(),           # W, thrust-borne, short final
        v_loiter=v_loiter,                       # m/s
        usable_j=model.bat.usable_j,             # J
        reserve=model.reserve_soc(),             # SoC fraction
        capacity_kwh=model.bat.capacity_kwh,     # kWh nameplate
        loiter_hover_ratio=model.hover_power_w() / max(p_loiter, 1.0),
    )

def build_aurora_baseline(dt: float = 0.25, battery_kwh: float = 145.0,
                          reserve_min_cruise: float = 10.0) -> v2.EVTOLModel:
    """Task-wide BASELINE eVTOL as specified by the battery-modelling team (Aurora
    Flight Sciences, 2026 reference deck). Built so our power model can be run on
    THEIR vehicle, for cross-task comparison.

    Given directly by that deck, and used verbatim:
        gross take-off mass 3175 kg, payload 400 kg, battery mass 800 kg
        12 rotors, propulsion power loading 4 kg/kW  -> 794 kW installed
        L/D 9.5, cruise 240 km/h (66.7 m/s), cruise altitude 2500 ft (762 m)
        climb 4 m/s, descent 3.8 m/s, hover 30 s at each end

    INFERRED, because the deck does not state them:
      - Pack energy. The deck quotes 112 kWh consumed and a 27 kWh reserve that is
        "25% available energy at EOL", with cruise sized "to maintain 90% DOD at
        the 85% EOL condition". Taking usable = 0.90 x 0.85 x nameplate gives a
        ~145 kWh nameplate, which at 800 kg is 181 Wh/kg at pack level -- a
        consistent figure for today's cells, so the three statements close.
      - Wing geometry. Sized for the mass at the stated cruise speed; `cd_scale`
        is then calibrated so this model's own trim reproduces the stated L/D of
        9.5 at cruise. One knob against one observable, as build_joby does.
      - Rotor radius 1.70 m. Not stated, and it dominates hover power. Swept
        against the deck's own 4 kg/kW power loading: 1.70 m minimises hover
        shaft power (676 kW, a 286 N/m^2 disk loading). Smaller rotors cannot
        hover inside the installed power at all.

    HOVER IS MARGINAL AS SPECIFIED, and this is worth raising with that team.
    A 4 kg/kW power loading on 3175 kg gives 794 kW installed, and the best-case
    hover needs 676 kW shaft -- 85% of installed, before any manoeuvre margin.
    The battery is tighter still: a 145 kWh pack at the 5C default yields ~725 kW,
    against ~775 kW drawn in hover, so this model cannot hover the vehicle at a
    0.5 state of charge. Three inferred numbers drive that (pack energy, C-rate,
    rotor diameter), so it is a question rather than a verdict -- but the stated
    power loading leaves no room for any of them to be pessimistic.

    THE L/D IS THE HEADLINE DIFFERENCE. 9.5 against the Joby build's 16.2 is a
    different class of aircraft: a 12-rotor lift+cruise carries its lift rotors as
    dead parasite drag in cruise, where a 6-rotor tiltrotor tilts them into
    propulsors. Expect roughly double the cruise energy per km.
    """
    g = v2.Geometry(wing_area=18.5, aspect_ratio=9.0, wing_tc=0.15, oswald_e=0.80,
                    tail_area=4.0, tail_tc=0.18, tail_dihedral_deg=0.0,
                    fus_length=7.5, fus_diameter=1.8, fus_wetted=30.0,
                    pod_fixed_d=0.30, pod_fixed_l=2.6, n_pod_fixed=8,
                    pod_rot_d=0.22, pod_rot_l=1.9, n_pod_rot=4)
    cal = v2.Calibration(cd_scale=1.0, kappa_induced=1.15, cd0_blade=0.013,
                         j_design=1.6)
    lim = v2.Limits(shaft_power_per_rotor=794e3 / 12.0, thrust_per_rotor_max=4500.0,
                    motor_torque_peak=1800.0, rpm_max=1800.0)
    ac = v2.Aircraft(name="Aurora baseline eVTOL (task reference)",
                     geom=g, cal=cal, lim=lim)
    ac.mass_empty = 3175.0 - 400.0
    ac.mass_payload = 400.0
    ac.n_rotors = 12
    ac.rotor_radius = 1.70
    ac.n_blades = 5
    ac.__post_init__()
    ac.p_hotel = 5000.0
    ac.v_cruise = 240.0 / 3.6                 # 66.67 m/s
    ac.alt_cruise = 762.0                     # 2500 ft
    ac.roc_wing = 4.0
    ac.rod_wing = 3.8
    ac.cl_max = 1.55
    bat = v2.Battery(capacity_kwh=battery_kwh, usable_frac=0.85, v_nominal=800.0,
                     r_internal=0.045, reserve_min_cruise=reserve_min_cruise,
                     reserve_min_hover=0.0)
    env = v2.Environment(field_elev=0.0)      # deck quotes AGL from sea level
    m = v2.EVTOLModel(ac=ac, bat=bat, env=env, dt=dt)

    # calibrate cd_scale to the stated L/D = 9.5 at cruise (one knob, one observable)
    lo, hi = 0.3, 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ac.cal.cd_scale = mid
        ld = m.evaluate(ac.alt_cruise, ac.v_cruise, 0, 0, 0, 0.6)["ld"]
        if ld > 9.5:
            lo = mid                          # too clean -> more drag
        else:
            hi = mid
    ac.cal.cd_scale = 0.5 * (lo + hi)
    m.tech_label = f"Aurora baseline ({battery_kwh:.0f} kWh)"
    return m
