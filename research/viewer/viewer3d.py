"""
viewer3d.py
===========
Interactive 3D viewer for the eVTOL model, in the spirit of BlueSky's traffic
display but three-dimensional and eVTOL-aware.

TWO SCENES, ONE VIEWER
----------------------
  MISSION  -- one aircraft flying a full phase-resolved mission (vertical climb,
              transition, cruise, turn, descent, vertical landing). The nacelles
              tilt with the trim solution; a HUD shows tilt, power, SoC, phase.
  NETWORK  -- the whole TN RAM network: many aircraft at their flight levels,
              vertiports on the ground, conflicts flashing, holding stacks.

You can fly the camera from the network scene down to follow one aircraft, which
is what "both in one viewer" means here.

WHAT THIS IS AND IS NOT
-----------------------
This is for INSPECTION and COMMUNICATION -- watching that transition looks
right, that trajectories are sane, that conflicts occur where expected. It is
NOT quantitative validation; the numbers are validated against NASA elsewhere
(validate_nasa.py). A 3D render proves plausibility, not correctness.

RUNNING IT
----------
Interactive (on your machine, opens a window):
    python3 viewer3d.py mission        # single eVTOL, all phases
    python3 viewer3d.py network        # TN network, live
    python3 viewer3d.py                 # network, then zoom into one flight

Controls (interactive):
    left-drag        orbit / rotate the camera
    scroll           zoom in / out            (also + / - keys)
    shift+left-drag  pan                       (also middle-drag)
    space            play / pause
    . / ,            step forward / back one frame
    [ / ]            slower / faster
    f                cycle the followed aircraft (network scene)
    r                reset camera
    q                quit

Headless (no display -- writes an MP4/GIF for sharing or verification):
    xvfb-run -a python3 viewer3d.py mission --render mission.mp4
    xvfb-run -a python3 viewer3d.py network --render network.gif --frames 150

Requires: pyvista, imageio (+ imageio-ffmpeg for MP4).
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
import pyvista as pv

import ramsim.evtol_dynamics_v2 as v2
from ramsim.build_models import build_nasa, build_joby, build_paper_ref

_VEHICLES = {"nasa": build_nasa, "joby": lambda: build_joby("current"),
             "paper": build_paper_ref}
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule, Phase,
                         od_link_status, set_operational_altitude)
from ramsim.networks import load_network, available as available_networks

# ---------------------------------------------------------------------------
# Palette -- shared with the 2D plots, plus a professional neutral scene kit
# ---------------------------------------------------------------------------
PHASE_RGB = {
    "vertical_climb": (0.30, 0.45, 0.69), "hover_hold": (0.58, 0.47, 0.38),
    "transition_out": (0.87, 0.52, 0.32), "climb": (0.33, 0.66, 0.41),
    "cruise": (0.30, 0.45, 0.69), "descent": (0.51, 0.45, 0.70),
    "transition_in": (0.85, 0.55, 0.76), "vertical_descent": (0.39, 0.71, 0.80),
    "tma_hold": (0.77, 0.31, 0.32), "approach": (0.90, 0.62, 0.20),
    "done": (0.6, 0.6, 0.6),
}
PHASE_LABEL = {
    "vertical_climb": "Vertical climb", "hover_hold": "Hover hold",
    "transition_out": "Transition out", "climb": "Climb", "cruise": "Cruise",
    "descent": "Descent", "transition_in": "Transition in",
    "vertical_descent": "Vertical descent", "tma_hold": "TMA hold",
    "approach": "Final approach",
}

# scene colours (a calm, professional light theme)
SKY_TOP = "#c9d6e8"
SKY_BOTTOM = "#f4f6f9"
GROUND = "#e9ede4"
GRID = "#c4ccbf"
INK = "#242a33"
SUBTLE = "#5b6470"

# aircraft materials -- brushed-metal fuselage, painted surfaces, dark nacelles
MAT_FUSELAGE = dict(color="#e2e6ea", smooth_shading=True, specular=0.55,
                    specular_power=28, ambient=0.30, diffuse=0.75)
MAT_WING = dict(color="#c3cbd4", smooth_shading=True, specular=0.35,
                specular_power=18, ambient=0.32, diffuse=0.75)
MAT_NACELLE = dict(color="#39404b", smooth_shading=True, specular=0.45,
                   specular_power=22, ambient=0.28, diffuse=0.7)


# ===========================================================================
# eVTOL glyph -- a hero-quality tilt-rotor, built as material groups
# ===========================================================================
def build_evtol_parts(scale: float = 1.0, tilt_deg: float = 0.0) -> Dict[str, pv.PolyData]:
    """A recognisable six-rotor tilt-rotor, returned as separate meshes keyed by
    material group so each can be shaded differently:

        fuselage, wing, nacelle, rotor

    Rotor layout: FOUR on the main wing, TWO on the tail booms. All six
    nacelles/rotors pitch about the wing (y) axis with `tilt_deg` (90 = rotors
    up / hover, 0 = rotors forward / cruise). `rotor` is returned so the caller
    can colour it by flight phase -- the tilting rotors are exactly what the
    phase is about.
    """
    s = scale
    L = 8.0 * s
    span = 12.0 * s
    # (x, y, z) hub centres: four along the wing, two on the tail booms
    wing_hubs = [(0.25 * s, yb * s, 0.18 * s) for yb in (-4.9, -1.9, 1.9, 4.9)]
    tail_hubs = [(-L * 0.40, yb * s, 0.65 * s) for yb in (-2.0, 2.0)]
    hubs = wing_hubs + tail_hubs

    # ---- fuselage: a tapered capsule (cylinder body + nose cone + tail cone) --
    body = pv.Cylinder(center=(0, 0, 0), direction=(1, 0, 0), radius=0.78 * s,
                       height=L * 0.72, resolution=28, capping=True)
    nose = pv.Cone(center=(L * 0.36 + 0.9 * s, 0, 0), direction=(1, 0, 0),
                   radius=0.78 * s, height=1.9 * s, resolution=28)
    tailcone = pv.Cone(center=(-L * 0.36 - 0.55 * s, 0, 0), direction=(-1, 0, 0),
                       radius=0.6 * s, height=1.3 * s, resolution=24)
    canopy = pv.Sphere(radius=0.62 * s, center=(L * 0.22, 0, 0.42 * s),
                       theta_resolution=20, phi_resolution=20)
    fuselage = body.merge([nose, tailcone, canopy])

    # ---- main wing (thin, gently swept box) + V-tail ------------------------
    wing = pv.Cube(center=(-0.2 * s, 0, 0.05 * s), x_length=1.7 * s,
                   y_length=span, z_length=0.16 * s)
    # V-tail: two fins angled up-and-out
    vtail = []
    for sgn in (-1, 1):
        fin = pv.Cube(center=(0, 0, 0), x_length=1.1 * s,
                      y_length=2.6 * s, z_length=0.14 * s)
        fin.rotate_x(sgn * 40, inplace=True)
        fin.translate((-L * 0.42, sgn * 0.9 * s, 0.85 * s), inplace=True)
        vtail.append(fin)
    # tail booms -- slim beams carrying the two rear nacelles back from the wing
    booms = []
    for (bx, by, bz) in tail_hubs:
        p0 = np.array([0.1 * s, by, 0.25 * s])
        p1 = np.array([bx, by, bz])
        mid = (p0 + p1) / 2
        d = p1 - p0
        booms.append(pv.Cylinder(center=tuple(mid), direction=tuple(d),
                                 radius=0.14 * s, height=float(np.linalg.norm(d)),
                                 resolution=14))
    wing_group = wing.merge(vtail + booms)

    # ---- nacelles + rotor disks, pitched by tilt ----------------------------
    t = math.radians(tilt_deg)
    axis = (math.cos(t), 0.0, math.sin(t))     # 90deg -> up (0,0,1); 0deg -> fwd
    nacelles, rotors = [], []
    for (cx, cy, cz) in hubs:
        # nacelle pod -- a short cylinder along the rotor axis
        nac = pv.Cylinder(center=(cx, cy, cz), direction=axis, radius=0.34 * s,
                          height=1.3 * s, resolution=18, capping=True)
        # spinner at the front of the pod
        fx, fy, fz = cx + axis[0] * 0.8 * s, cy, cz + axis[2] * 0.8 * s
        spin = pv.Cone(center=(fx, fy, fz), direction=axis, radius=0.3 * s,
                       height=0.5 * s, resolution=18)
        nacelles.append(nac.merge(spin))
        # rotor disk -- thin cylinder normal to the rotor axis
        disk = pv.Cylinder(center=(fx, fy, fz), direction=axis, radius=1.45 * s,
                           height=0.05 * s, resolution=36, capping=True)
        rotors.append(disk)

    return {
        "fuselage": fuselage,
        "wing": wing_group,
        "nacelle": nacelles[0].merge(nacelles[1:]),
        "rotor": rotors[0].merge(rotors[1:]),
    }


def build_arrow(scale: float = 1.0) -> pv.PolyData:
    """A flat BlueSky-style aircraft symbol: a filled chevron/arrowhead pointing
    +x, given a slight thickness so it stays legible from oblique angles. Cheap
    enough to instance across dozens of aircraft and unambiguously directional."""
    s = scale
    verts = np.array([
        [1.7, 0.0, 0.0],    # nose
        [-1.0, 1.15, 0.0],  # left wingtip
        [-0.35, 0.0, 0.0],  # trailing notch
        [-1.0, -1.15, 0.0],  # right wingtip
    ]) * s
    faces = np.hstack([[3, 0, 1, 2], [3, 0, 2, 3]])
    tri = pv.PolyData(verts, faces)
    return tri.extrude((0, 0, 0.14 * s), capping=True).triangulate()


def build_vertiport(radius: float, height: float) -> Dict[str, pv.PolyData]:
    """A vertiport pad: a raised structure with a concrete deck, a painted FATO
    ring and a touchdown 'H'. Returned as material groups (base, deck, mark).

    The deck/ring/'H' are given a real vertical gap (a few % of the pad height) so
    they do NOT sit on nearly-coplanar planes -- otherwise the depth buffer, which
    spans the whole (tens-of-km) scene, cannot separate them and they z-fight
    (flicker) when you zoom in."""
    r = radius
    g = max(0.06 * height, 20.0)                  # vertical gap that beats z-fighting
    base = pv.Cylinder(center=(0, 0, height / 2), direction=(0, 0, 1),
                       radius=r, height=height, resolution=48, capping=True)
    deck = pv.Disc(center=(0, 0, height + g), inner=0.0, outer=r * 0.98,
                   normal=(0, 0, 1), r_res=1, c_res=48)
    # painted FATO ring, sitting a clear gap above the deck
    ring = pv.Disc(center=(0, 0, height + 2 * g), inner=r * 0.74, outer=r * 0.82,
                   normal=(0, 0, 1), r_res=1, c_res=48)
    # touchdown 'H', a solid slab at the ring's level (thick enough to read)
    zc, zt = height + 2 * g, g
    bar_l = pv.Cube(center=(0, -r * 0.30, zc), x_length=r * 0.62,
                    y_length=r * 0.10, z_length=zt)
    bar_r = pv.Cube(center=(0, r * 0.30, zc), x_length=r * 0.62,
                    y_length=r * 0.10, z_length=zt)
    bar_c = pv.Cube(center=(0, 0, zc), x_length=r * 0.12,
                    y_length=r * 0.60, z_length=zt)
    mark = ring.merge([bar_l, bar_r, bar_c])
    return {"base": base, "deck": deck, "mark": mark}


# ===========================================================================
# Data producers
# ===========================================================================
def _coordinated_s_turn(df: pd.DataFrame, m: v2.EVTOLModel, amplitude_m: float,  # [LAT-PATH] Centralize smooth mission-turn generation.
                        duration_s: float) -> pd.DataFrame:  # [LAT-PATH] Make turn duration an explicit physical input.
    """Add a smooth, constant-speed S-turn and its coordinated-bank state.

    [LAT-PATH] Reason: the former Boolean-gated sine jumped about 729 m in one
    frame. Effect: heading, position, and bank now enter and leave continuously.
    """
    out = df.copy()  # [LAT-PATH] Preserve the longitudinal solver output for comparison.
    out["X"] = out.x_m.astype(float)  # [LAT-PATH] Seed world east position from mission range.
    out["Y"] = 0.0  # [LAT-PATH] Seed a straight ground track outside the manoeuvre.
    out["Z"] = out.alt_m.astype(float)  # [LAT-PATH] Preserve true altitude for the viewer.
    out["heading_rad"] = 0.0  # [LAT-ATT] Provide an explicit continuous heading state.
    out["bank_rad"] = 0.0  # [LAT-ATT] Provide coordinated roll for rendering and power.
    out["bank_deg"] = 0.0  # [LAT-ATT] Keep straight/short missions compatible with the bank HUD field.

    cruise_idx = np.flatnonzero(out.phase.to_numpy() == "cruise")  # [LAT-PATH] Restrict the turn to wing-borne cruise.
    if amplitude_m <= 0.0 or duration_s <= 0.0 or len(cruise_idx) < 5:  # [LAT-PATH] Keep zero/short cases safely straight.
        return out  # [LAT-PATH] Avoid ill-conditioned gradients when no turn is requested.

    cruise_t = out.t.to_numpy(float)[cruise_idx]  # [LAT-PATH] Use physical simulation time, not frame number.
    available_s = float(cruise_t[-1] - cruise_t[0])  # [LAT-PATH] Measure usable cruise time for the manoeuvre.
    active_s = min(float(duration_s), available_s)  # [LAT-PATH] Fit the requested turn inside short missions.
    centre_s = 0.5 * float(cruise_t[0] + cruise_t[-1])  # [LAT-PATH] Centre the demonstration away from transitions.
    active = cruise_idx[(cruise_t >= centre_s - 0.5 * active_s) &  # [LAT-PATH] Select a contiguous physical-time window.
                        (cruise_t <= centre_s + 0.5 * active_s)]  # [LAT-PATH] Close the symmetric window without hard position gating.
    if len(active) < 5:  # [LAT-PATH] Guard against an undersampled manoeuvre window.
        return out  # [LAT-PATH] Retain the valid straight mission rather than fabricate a jump.

    t = out.t.to_numpy(float)[active]  # [LAT-PATH] Extract timestamps used by the kinematic integration.
    u = (t - t[0]) / max(float(t[-1] - t[0]), 1e-9)  # [LAT-PATH] Normalize manoeuvre progress to [0, 1].
    shape = np.sin(2.0 * math.pi * u) * np.sin(math.pi * u) ** 2  # [LAT-PATH] Zero heading and heading-rate at both ends.
    shape /= max(float(np.max(np.abs(shape))), 1e-12)  # [LAT-PATH] Make amplitude tuning independent of sampling.
    speed = out.v_mps.to_numpy(float)[active]  # [LAT-PATH] Preserve the solver's true airspeed magnitude.

    def peak_offset(heading_peak: float) -> float:  # [LAT-PATH] Map heading amplitude to achieved lateral excursion.
        psi_trial = heading_peak * shape  # [LAT-PATH] Form a smooth antisymmetric heading history.
        y_trial = np.zeros(len(active))  # [LAT-PATH] Start the trial on the original route centreline.
        for k in range(1, len(active)):  # [LAT-PATH] Integrate at the mission telemetry cadence.
            dt = float(t[k] - t[k - 1])  # [LAT-PATH] Respect any nonuniform final mission step.
            v_mid = 0.5 * float(speed[k] + speed[k - 1])  # [LAT-PATH] Trapezoidal speed gives stable displacement.
            psi_mid = 0.5 * float(psi_trial[k] + psi_trial[k - 1])  # [LAT-PATH] Midpoint heading avoids directional bias.
            y_trial[k] = y_trial[k - 1] + v_mid * math.sin(psi_mid) * dt  # [LAT-PATH] Integrate coordinated lateral velocity.
        return float(np.max(np.abs(y_trial)))  # [LAT-PATH] Supply the value used to solve the requested offset.

    lo, hi = 0.0, math.radians(70.0)  # [LAT-PATH] Bound the heading search below a near-sideways trajectory.
    if peak_offset(hi) < amplitude_m:  # [LAT-PATH] Detect requests impossible in the available distance.
        raise ValueError("turn amplitude/duration requires more than 70 deg heading")  # [LAT-PATH] Fail explicitly instead of clipping geometry.
    for _ in range(40):  # [LAT-PATH] Solve heading amplitude deterministically to sub-millimetre offset accuracy.
        mid = 0.5 * (lo + hi)  # [LAT-PATH] Bisect the monotonic heading-to-offset relationship.
        if peak_offset(mid) < amplitude_m:  # [LAT-PATH] Increase heading when the trial offset is too small.
            lo = mid  # [LAT-PATH] Retain the lower infeasible bound.
        else:  # [LAT-PATH] Reduce heading when the requested offset is met.
            hi = mid  # [LAT-PATH] Retain the upper feasible bound.
    psi = hi * shape  # [LAT-PATH] Use the solved continuous heading history.

    turn_rate = np.gradient(psi, t, edge_order=2)  # [LAT-ATT] Differentiate heading to obtain coordinated yaw rate.
    bank = np.arctan(speed * turn_rate / v2.G0)  # [LAT-ATT] Enforce psi_dot = g*tan(phi)/V.
    bank_rate = np.gradient(bank, t, edge_order=2)  # [LAT-ATT] Check that the prescribed roll history is achievable.
    if np.max(np.abs(bank)) > m.ac.bank_max + 1e-9:  # [LAT-ATT] Reject turns beyond the configured comfort/certification limit.
        raise ValueError("turn amplitude/duration exceeds aircraft bank_max")  # [LAT-ATT] Report the physical constraint clearly.
    if np.max(np.abs(bank_rate)) > m.ac.bank_rate_max + 1e-9:  # [LAT-ATT] Reject turns that demand excessive roll rate.
        raise ValueError("turn amplitude/duration exceeds aircraft bank_rate_max")  # [LAT-ATT] Prevent visually smooth but unreachable motion.

    x_track = out.X.to_numpy(float).copy()  # [LAT-PATH] Make a writable baseline east-position array for trajectory construction.
    y_track = out.Y.to_numpy(float).copy()  # [LAT-PATH] Make a writable centreline array for lateral integration.
    x_track[active[0]] = out.x_m.iloc[active[0]]  # [LAT-PATH] Anchor the manoeuvre to the longitudinal solution.
    for k in range(1, len(active)):  # [LAT-PATH] Integrate the constant-speed ground path from heading.
        i0, i1 = int(active[k - 1]), int(active[k])  # [LAT-PATH] Address consecutive telemetry rows explicitly.
        dt = float(t[k] - t[k - 1])  # [LAT-PATH] Use physical elapsed time for displacement.
        v_mid = 0.5 * float(speed[k] + speed[k - 1])  # [LAT-PATH] Preserve airspeed magnitude through the turn.
        psi_mid = 0.5 * float(psi[k] + psi[k - 1])  # [LAT-PATH] Use midpoint heading for second-order integration.
        x_track[i1] = x_track[i0] + (v_mid * math.cos(psi_mid) + m.env.wind_along_track) * dt  # [LAT-PATH] Advance east without artificial speed gain.
        y_track[i1] = y_track[i0] + v_mid * math.sin(psi_mid) * dt  # [LAT-PATH] Advance laterally from the same velocity vector.
    after = np.arange(int(active[-1]) + 1, len(out))  # [LAT-PATH] Identify the remainder of the longitudinal mission.
    if len(after):  # [LAT-PATH] Continue the straight route from the manoeuvre endpoint.
        x_shift = x_track[active[-1]] - float(out.x_m.iloc[active[-1]])  # [LAT-PATH] Preserve positional continuity after reduced forward progress.
        x_track[after] = out.x_m.to_numpy(float)[after] + x_shift  # [LAT-PATH] Carry the physically accumulated range offset forward.
        y_track[after] = y_track[active[-1]]  # [LAT-PATH] Preserve the zero final cross-track state without a jump.
    out["X"] = x_track  # [LAT-PATH] Publish the integrated east coordinate to the viewer.
    out["Y"] = y_track  # [LAT-PATH] Publish the integrated lateral coordinate to the viewer.
    out.loc[active, "heading_rad"] = psi  # [LAT-ATT] Publish continuous yaw instead of finite-difference snapping.
    out.loc[active, "bank_rad"] = bank  # [LAT-ATT] Publish coordinated roll for rendering and power coupling.
    out["bank_deg"] = np.degrees(out.bank_rad)  # [LAT-ATT] Expose a readable bank value in telemetry and HUD.
    return out  # [LAT-PATH] Return one coherent position/attitude trajectory.


def _apply_turn_power(df: pd.DataFrame, m: v2.EVTOLModel) -> pd.DataFrame:  # [LAT-POWER] Couple display-bank history to existing physics.
    """Price the displayed bank with the existing unified trim/power model.

    [LAT-POWER] Reason: the old display turn retained straight-flight power.
    Effect: cruise power and downstream SoC include the incremental bank cost.
    """
    out = df.copy()  # [LAT-POWER] Keep the caller's telemetry immutable.
    extra_j = 0.0  # [LAT-POWER] Accumulate only the energy difference caused by bank.
    physics_columns = {  # [LAT-POWER] Map evaluator outputs onto existing telemetry fields.
        "p_shaft_kw": ("p_shaft_used", 1e-3), "p_drawn_kw": ("p_drawn", 1e-3),  # [LAT-POWER] Refresh shaft and pack power.
        "p_induced_kw": ("p_induced", 1e-3), "p_profile_kw": ("p_profile", 1e-3),  # [LAT-POWER] Refresh rotor power components.
        "p_axial_kw": ("p_axial", 1e-3), "ohmic_kw": ("ohmic_loss", 1e-3),  # [LAT-POWER] Refresh propulsive and battery-loss power.
        "current_a": ("current", 1.0), "v_oc": ("v_oc", 1.0),  # [LAT-POWER] Refresh electrical operating state.
        "tilt_deg": ("tilt", 180.0 / math.pi), "alpha_deg": ("alpha", 180.0 / math.pi),  # [LAT-POWER] Refresh banked trim attitude.
        "lift_share": ("lift_share", 1.0), "cl": ("cl", 1.0), "cd": ("cd", 1.0),  # [LAT-POWER] Refresh bank-sensitive aerodynamics.
        "ld": ("ld", 1.0), "rpm": ("rpm", 1.0), "ct": ("ct", 1.0),  # [LAT-POWER] Refresh efficiency and rotor state.
        "mu_adv": ("mu_adv", 1.0), "v_axial": ("v_axial", 1.0),  # [LAT-POWER] Refresh inflow nondimensional and axial terms.
        "v_edgewise": ("v_edgewise", 1.0), "eta_prop_eff": ("eta_prop_eff", 1.0),  # [LAT-POWER] Refresh edgewise inflow and efficiency.
        "thrust_n": ("thrust_used", 1.0), "thrust_margin": ("thrust_margin", 1.0),  # [LAT-POWER] Refresh turn thrust and margin.
        "stalled": ("stalled", 1.0), "thrust_sat": ("thrust_saturated", 1.0),  # [LAT-POWER] Refresh aerodynamic/thrust feasibility flags.
        "power_sat": ("power_saturated", 1.0), "w_vtol": ("w_vtol", 1.0),  # [LAT-POWER] Refresh power feasibility and regime weight.
        "w_trans": ("w_trans", 1.0), "w_cruise": ("w_cruise", 1.0),  # [LAT-POWER] Refresh remaining regime weights.
    }  # [LAT-POWER] Keep HUD and diagnostic fields mutually consistent.
    extra_after_row = np.zeros(len(out))  # [LAT-POWER] Store cumulative turn energy for downstream SoC correction.
    for i in range(len(out)):  # [LAT-POWER] Process rows chronologically because battery voltage depends on SoC.
        phi = float(out.bank_rad.iloc[i])  # [LAT-POWER] Read the bank associated with the displayed trajectory.
        if out.phase.iloc[i] == "cruise" and abs(phi) > 1e-10:  # [LAT-POWER] Re-trim only rows whose physics changed.
            soc_in = float(out.soc.iloc[i]) - extra_j / m.bat.usable_j  # [LAT-POWER] Evaluate at the bank-adjusted battery state.
            straight = m.evaluate(float(out.alt_m.iloc[i]), float(out.v_mps.iloc[i]), 0.0, 0.0, 0.0, soc_in, bank=0.0)  # [LAT-POWER] Establish the same-state straight-flight baseline.
            turned = m.evaluate(float(out.alt_m.iloc[i]), float(out.v_mps.iloc[i]), 0.0, 0.0, 0.0, soc_in, bank=phi)  # [LAT-POWER] Evaluate coordinated-turn trim and electrical draw.
            extra_j += (turned["p_drawn"] - straight["p_drawn"]) * m.dt  # [LAT-POWER] Integrate only the incremental maneuver energy.
            for column, (key, scale) in physics_columns.items():  # [LAT-POWER] Refresh every displayed/diagnostic physics field.
                value = bool(turned[key]) if out[column].dtype == bool else turned[key] * scale  # [LAT-POWER] Preserve Boolean diagnostic dtypes while scaling numeric fields.
                out.at[i, column] = value  # [LAT-POWER] Replace straight values with bank-aware evaluator output.
        extra_after_row[i] = extra_j  # [LAT-POWER] Record cumulative cost after the current timestep.
    out["soc"] = out.soc.to_numpy(float) - extra_after_row / m.bat.usable_j  # [LAT-POWER] Propagate turn energy through the remainder of the mission.
    out["turn_extra_wh"] = extra_after_row / 3600.0  # [LAT-POWER] Expose cumulative maneuver cost for inspection.
    return out  # [LAT-POWER] Return telemetry consistent with the displayed bank history.


def mission_telemetry(distance_km: float = 60.0, add_turn: bool = True,  # [LAT-PATH] Retain the existing mission and on/off interface.
                      turn_amplitude_m: float = 900.0,  # [LAT-PATH] Expose maximum cross-track displacement as a tuning input.
                      turn_duration_s: float = 180.0) -> pd.DataFrame:  # [LAT-PATH] Expose maneuver timescale as a tuning input.
    """High-resolution mission telemetry with an optional coordinated S-turn. [LAT-PATH]"""
    m = build_nasa()
    r = m.fly(distance_km * 1e3)
    amplitude = turn_amplitude_m if add_turn else 0.0  # [LAT-PATH] Preserve the public add_turn switch without discontinuous masking.
    df = _coordinated_s_turn(r.telemetry, m, amplitude, turn_duration_s)  # [LAT-PATH] Build a dynamically coherent constant-speed ground track.
    return _apply_turn_power(df, m)  # [LAT-POWER] Couple the resulting bank to existing power and SoC calculations.


def network_scene(rate=50, hours=2.0, levels=2, strategic=True, seed=1,
                  fleet=None, reposition=False, hub=None, multileg=False, ext=None,
                  dt=4.0, max_leg_km=None, sid_star=False, vehicle="nasa",
                  network="tn"):
    # strategic ON by default: terminal-aware ground metering (see deconfliction.py)
    # smooths the arrival flow so aircraft descend into a slot instead of stacking
    # deep; tactical resolution is MVP. Both are swappable via NetworkSim(...).
    # fleet=None keeps an unlimited fleet; set an int for a finite fleet that
    # conditions departures on airframe availability. reposition=True adds empty
    # deadhead legs that rebalance a finite fleet back toward starved vertiports.
    # hub=<code> makes demand asymmetric; multileg routes far pairs through hops.
    # ext=<path> loads an external per-agent schedule (fixes the fleet to its agents).
    m = set_operational_altitude(_VEHICLES[vehicle]())   # TN operating altitude for energy
    # `network` selects the region (see networks.py / networks/*.yaml). It carries
    # each vertiport's own pad/gate/charger counts, so the scene is not TN-specific.
    net = load_network(network)
    print(f"vehicle: {vehicle}  (range@90% {m.max_range_km(soc0=0.90):.0f} km)")
    print(net.summary())
    # schedulable-leg range at the REAL departure SoC (~0.90), not a full pack --
    # so no leg that only closes from 100% ever gets scheduled (consistency fix).
    leg_km = max_leg_km or m.max_range_km(soc0=0.90)
    feas, infeas = od_link_status(leg_km, net=net)
    if infeas:
        print(f"direct-route range {leg_km:.0f} km: {len(feas)} pairs connectable, "
              f"{len(infeas)} out of range (need a hop):")
        for i, j, d in sorted(infeas, key=lambda r: r[2]):
            print(f"    {i}-{j}  {d:.0f} km")
    if ext:
        from ramsim.network_sim import load_agent_schedule
        sched, ext_fleet, cmap = load_agent_schedule(ext, model=m)
        fleet = fleet or ext_fleet
        hours = max(t for t, *_ in sched) / 3600.0 + 0.5
        print(f"external schedule {ext}: {len(sched)} legs, fleet {fleet}, map {cmap}")
    else:
        sched = build_schedule(rate, hours, leg_km, seed=seed, hub=hub,
                               multileg=multileg, net=net, model=m)
    sp = SimParams(strategic_on=strategic, tactical_on=True, n_fl=levels,
                   dt=dt, record_tracks=True, track_every_s=dt, fleet_size=fleet,
                   fleet_repositioning=reposition, sid_star_on=sid_star)
    sim = NetworkSim(m, sp, seed=seed, net=net)
    res = sim.run(sched, (hours + 0.6) * 3600)
    return sim, res, infeas


# ===========================================================================
# Viewer
# ===========================================================================
class Viewer3D:
    def __init__(self, off_screen: bool = False, window=(1600, 950)):
        self.p = pv.Plotter(off_screen=off_screen, window_size=window,
                            lighting="none")
        self.p.set_background(SKY_BOTTOM, top=SKY_TOP)
        self._setup_lighting()
        try:
            self.p.enable_anti_aliasing("ssaa")
        except Exception:
            try:
                self.p.enable_anti_aliasing("fxaa")
            except Exception:
                pass
        self.frame = 0
        self.playing = True
        self.speed = 1
        self.mode = "mission"
        self._actors: Dict[str, object] = {}
        self.follow_fid: Optional[int] = None

    def _setup_lighting(self):
        """A soft three-point studio kit: a warm key, a cool fill, a rim, plus a
        gentle headlight so nothing that faces the camera goes fully black."""
        key = pv.Light(position=(1, -1, 2), focal_point=(0, 0, 0),
                       color="#fff4e6", intensity=0.85)
        key.positional = False
        fill = pv.Light(position=(-1.4, 0.6, 0.7), focal_point=(0, 0, 0),
                        color="#dfe8f5", intensity=0.45)
        fill.positional = False
        rim = pv.Light(position=(-0.5, 1.2, 1.0), focal_point=(0, 0, 0),
                       color="#ffffff", intensity=0.35)
        rim.positional = False
        for lt in (key, fill, rim):
            self.p.add_light(lt)
        head = pv.Light(light_type="headlight", intensity=0.25)
        self.p.add_light(head)

    # ---------------- shared scenery ----------------
    def _ground_grid(self, xmin, xmax, ymin, ymax, spacing):
        """Filled ground plane + a faint measured grid -- reads as a chart floor
        and gives the eye a sense of scale and motion."""
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        isize, jsize = (xmax - xmin), (ymax - ymin)
        plane = pv.Plane(center=(cx, cy, -1.0), i_size=isize, j_size=jsize)
        # flat-lit floor so it reads as the intended soft sage, not a blown-out
        # white sheet under the studio lights
        self.p.add_mesh(plane, color=GROUND, opacity=1.0, name="ground",
                        lighting=False)
        # grid lines
        xs = np.arange(math.floor(xmin / spacing) * spacing, xmax + spacing, spacing)
        ys = np.arange(math.floor(ymin / spacing) * spacing, ymax + spacing, spacing)
        segs = []
        for gx in xs:
            segs.append([[gx, ymin, 0.0], [gx, ymax, 0.0]])
        for gy in ys:
            segs.append([[xmin, gy, 0.0], [xmax, gy, 0.0]])
        if segs:
            pts = np.array(segs, dtype=float).reshape(-1, 3)
            n = len(segs)
            cells = np.hstack([[2, 2 * i, 2 * i + 1] for i in range(n)]).astype(np.int64)
            grid = pv.PolyData(pts, lines=cells)
            self.p.add_mesh(grid, color=GRID, line_width=1, opacity=0.7,
                            name="grid", lighting=False)

    def _phase_legend(self, phases, events=False):
        entries = [[PHASE_LABEL.get(p, p), PHASE_RGB.get(p, (0.5, 0.5, 0.5))]
                   for p in phases]
        if events:                               # the flashing-sphere event markers
            # colours chosen to NOT collide with any phase colour: resolved is teal
            # (final approach is amber), LoS is magenta (TMA hold is muted red)
            entries += [["— markers —", (1.0, 1.0, 1.0)],
                        ["resolved conflict", (0.16, 0.71, 0.76)],
                        ["loss of separation", (0.86, 0.15, 0.60)],
                        ["diverted -> alternate", (0.30, 0.62, 0.42)],
                        ["diverted (removed)", (0.35, 0.38, 0.42)]]
        self.p.add_legend(entries, bcolor="#ffffffcc", border=False,
                          size=(0.17, 0.028 * len(entries) + 0.02),
                          loc="lower right", face="circle", font_family="arial")

    def _set_hud(self, text):
        """Update the HUD regardless of whether add_text returned a pyvista.Text
        wrapper (viewport positions) or a raw vtkTextActor."""
        if hasattr(self.hud, "input"):
            self.hud.input = text
        else:
            self.hud.SetText(0, text)

    def _controls_overlay(self):
        self.p.add_text(
            "drag: orbit   scroll/+-: zoom   shift-drag: pan   click: inspect aircraft\n"
            "space: play   ,/.: step   [ ]: speed   f: follow   r: reset   q: quit",
            position="lower_left", font_size=8, color=SUBTLE, name="ctrls")

    # ---------------- MISSION ----------------
    def load_mission(self, df: pd.DataFrame, glyph_scale=None, z_exag=25.0):
        """z_exag: the mission is ~60 km long but <1 km tall (66:1). Without
        vertical exaggeration the climb/transition/descent collapse to a flat
        line. The altitude axis is scaled by z_exag FOR DISPLAY ONLY; the HUD
        always shows true values."""
        self.mode = "mission"
        self.mdf = df.reset_index(drop=True)
        self.mframes = len(self.mdf)
        self.z_exag = z_exag
        self.pitch_gain = 1.6   # amplify the true climb angle so it reads clearly
        span = float(self.mdf.X.max() - self.mdf.X.min())
        self.glyph_scale = glyph_scale if glyph_scale else max(span / 90.0, 120.0)

        pts = self.mdf[["X", "Y", "Z"]].values.copy()
        pts[:, 2] *= self.z_exag

        # ground + measured grid
        xmin, xmax = pts[:, 0].min() - 3000, pts[:, 0].max() + 3000
        ymin, ymax = pts[:, 1].min() - 4000, pts[:, 1].max() + 4000
        self._ground_grid(xmin, xmax, ymin, ymax, spacing=5000)

        # full trajectory as a fat tube coloured by phase
        poly = pv.lines_from_points(pts)
        cols = np.array([PHASE_RGB.get(ph, (0.5, 0.5, 0.5)) for ph in self.mdf.phase])
        poly["colors"] = (np.vstack([cols, cols[-1]])[:len(pts)] * 255).astype(np.uint8)
        tube = poly.tube(radius=self.glyph_scale * 0.18, n_sides=12)
        self.p.add_mesh(tube, scalars="colors", rgb=True, name="traj",
                        smooth_shading=True, specular=0.2)
        # a faint shadow of the track on the ground
        gpts = pts.copy(); gpts[:, 2] = 0.0
        shadow = pv.lines_from_points(gpts)
        self.p.add_mesh(shadow, color="#9aa4b0", line_width=2, opacity=0.5,
                        name="traj_shadow", lighting=False)

        self._mission_hud()
        self._phase_legend([p for p in PHASE_LABEL if (self.mdf.phase == p).any()])
        self._controls_overlay()
        self.update_mission(0)
        self.p.add_text(f"vertical exaggeration  x{self.z_exag:.0f}",
                        position="lower_right", font_size=9, color=SUBTLE,
                        name="zx")
        self.p.reset_camera()
        self.p.camera_position = "iso"
        self.p.camera.elevation = 8
        self.p.camera.zoom(1.25)

    def _mission_hud(self):
        self.p.add_text("eVTOL MISSION", position=(0.012, 0.945),
                        viewport=True, font_size=15, color=INK, name="title")
        self.p.add_text("phase-resolved flight", position=(0.012, 0.918),
                        viewport=True, font_size=9, color=SUBTLE, name="subtitle")
        self.hud = self.p.add_text("", position=(0.012, 0.62), viewport=True,
                                   font_size=11, color=INK, font="courier",
                                   name="hud")

    def _place(self, meshes: Dict[str, pv.PolyData], pitch, roll, yaw, X, Y, Z):  # [LAT-ATT] Accept coordinated roll alongside pitch/yaw.
        """Apply body pitch/roll, world yaw, then translation. [LAT-ATT]"""
        for m in meshes.values():
            if pitch:
                m.rotate_y(-pitch, inplace=True)   # +pitch = nose up (climb)
            if roll:  # [LAT-ATT] Reason: wings-level turning looked unnatural; effect: show coordinated bank.
                m.rotate_x(roll, inplace=True)  # [LAT-ATT] Roll about the aircraft's longitudinal body axis before yaw.
            m.rotate_z(yaw, inplace=True)
            m.translate((X, Y, Z), inplace=True)

    def _flight_path_angle(self, i):
        """True flight-path angle (deg) from the *unexaggerated* trajectory, used
        to pitch the airframe in wing-borne climb/descent. Zero in the vertical
        and transition phases, where a tilt-rotor keeps its fuselage level."""
        row = self.mdf.iloc[i]
        if i == 0 or row.phase not in ("climb", "cruise", "descent"):
            return 0.0
        prev = self.mdf.iloc[i - 1]
        dh = math.hypot(row.X - prev.X, row.Y - prev.Y)
        dz = float(row.alt_m - prev.alt_m)
        if dh < 1e-6:
            return 0.0
        gamma = math.degrees(math.atan2(dz, dh)) * self.pitch_gain
        return max(-22.0, min(22.0, gamma))

    def update_mission(self, i):
        i = max(0, min(i, self.mframes - 1))
        row = self.mdf.iloc[i]
        parts = build_evtol_parts(self.glyph_scale, tilt_deg=float(row.tilt_deg))
        yaw = math.degrees(float(row.heading_rad))  # [LAT-ATT] Use continuous simulated heading instead of a snapping one-frame difference.
        roll = math.degrees(float(row.bank_rad))  # [LAT-ATT] Render the same bank angle sent to the power model.
        pitch = self._flight_path_angle(i)
        self._place(parts, pitch, roll, yaw, row.X, row.Y, row.Z * self.z_exag)  # [LAT-ATT] Apply the complete coordinated attitude.
        col = PHASE_RGB.get(row.phase, (0.5, 0.5, 0.5))
        self.p.add_mesh(parts["fuselage"], name="ac_fus", **MAT_FUSELAGE)
        self.p.add_mesh(parts["wing"], name="ac_wing", **MAT_WING)
        self.p.add_mesh(parts["nacelle"], name="ac_nac", **MAT_NACELLE)
        self.p.add_mesh(parts["rotor"], name="ac_rot", color=col, opacity=0.72,
                        smooth_shading=True, specular=0.3, specular_power=15)

        soc = row.soc * 100
        self._set_hud(
            f" t      {row.t:7.1f} s\n"
            f" phase  {row.phase}\n"
            f" alt    {row.alt_m:7.0f} m\n"
            f" speed  {row.v_mps:7.1f} m/s\n"
            f" bank   {row.bank_deg:7.1f} deg\n"  # [LAT-ATT] Make the commanded/displayed roll directly inspectable.
            f" tilt   {row.tilt_deg:7.1f} deg\n"
            f" power  {row.p_drawn_kw:7.0f} kW\n"
            f" SoC    {soc:7.1f} %")

    # ---------------- NETWORK ----------------
    def load_network(self, sim, res, glyph_scale=2200.0, z_exag=30.0,
                     infeasible=None):
        self.mode = "network"
        self.sim = sim
        self.tr = sim.tracks_df()
        self.ev = sim.events_df()
        self.nodes = sim.node_xy()
        self.infeasible = infeasible or []
        # static per-flight facts for the click-to-inspect readout (OD stays the
        # ORIGINAL origin; dest/diverting reflect the final plan after any divert)
        self._flight_info = {f.fid: dict(origin=f.origin, dest=f.dest,
                                         los=f.los_events, diverting=f.diverting,
                                         reason=f.divert_reason,
                                         reposition=f.is_reposition)
                             for f in sim.flights}
        self._cur_snap = None
        self.pick_fid: Optional[int] = None
        self.glyph_scale = glyph_scale
        self.z_net = z_exag
        self.res = res
        self.times = np.sort(self.tr.t.unique())
        self.nframes = len(self.times)
        self.arrow = build_arrow(glyph_scale)
        self.trail_s = 360.0    # length of the fading trail behind each aircraft

        # per-aircraft heading, derived from consecutive track samples -- holders
        # fly a real racetrack now, so this yields the correct pattern tangent too
        self.tr = self.tr.sort_values(["fid", "t"]).reset_index(drop=True)
        hx = self.tr.groupby("fid").x.diff()
        hy = self.tr.groupby("fid").y.diff()
        hz = self.tr.groupby("fid").z.diff()
        ht = self.tr.groupby("fid").t.diff()
        head = np.arctan2(hy, hx)
        head = head.groupby(self.tr.fid).bfill().fillna(0.0)
        self.tr["heading"] = head.values
        # ground/air speed from consecutive samples, for the click-to-inspect readout
        spd = np.hypot(np.hypot(hx, hy), hz) / ht.replace(0.0, np.nan)
        spd = spd.groupby(self.tr.fid).bfill().fillna(0.0)
        self.tr["speed"] = spd.values

        # deconfliction events (the sim stamps each with a position)
        self.evp = self._locate_events(self.ev)

        # ground + measured grid over the network footprint
        allx = np.concatenate([self.tr.x.values, self.nodes.x.values])
        ally = np.concatenate([self.tr.y.values, self.nodes.y.values])
        pad = 20000
        self._ground_grid(allx.min() - pad, allx.max() + pad,
                          ally.min() - pad, ally.max() + pad, spacing=25000)

        # vertiports. The pad THICKNESS is tied to the vertical exaggeration so it
        # stays well below where aircraft fly (the 75 m transition altitude displays
        # at 75*z_net); a fixed 700 m pad would otherwise hide the low vertical
        # take-off/landing when z_exag is small.
        pad_h = 12.0 * self.z_net
        for _, n in self.nodes.iterrows():
            vp = build_vertiport(radius=4500, height=pad_h)
            for m in vp.values():
                m.translate((n.x, n.y, 0), inplace=True)
            self.p.add_mesh(vp["base"], color="#4a5058", name=f"vpb_{n.code}",
                            smooth_shading=True, specular=0.2)
            self.p.add_mesh(vp["deck"], color="#c3c8cd", name=f"vpd_{n.code}",
                            ambient=0.4, diffuse=0.7)
            self.p.add_mesh(vp["mark"], color="#f2c14e", name=f"vpm_{n.code}",
                            lighting=False)
            self.p.add_point_labels([[n.x, n.y, 6500]], [n.code], font_size=14,
                                    text_color=INK, shape_color="#ffffff",
                                    shape_opacity=0.65, margin=3,
                                    name=f"lbl_{n.code}", always_visible=True)

        # out-of-range direct O-D pairs: a faint dashed line on the ground marks
        # each pair too far to fly directly (must be routed through a hop), so the
        # connectivity gaps behind the schedule are visible in the scene itself
        nx = {n.code: (n.x, n.y) for _, n in self.nodes.iterrows()}
        segs = []
        for i, j, d in self.infeasible:
            if i in nx and j in nx:
                (x0, y0), (x1, y1) = nx[i], nx[j]
                # dash the segment so it reads as a "no direct link" marker
                for k in range(0, 20, 2):
                    a, b = k / 20.0, (k + 1) / 20.0
                    segs.append([[x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, 30.0],
                                 [x0 + (x1 - x0) * b, y0 + (y1 - y0) * b, 30.0]])
        if segs:
            pts = np.array(segs, float).reshape(-1, 3)
            cells = np.hstack([[2, 2 * k, 2 * k + 1]
                               for k in range(len(segs))]).astype(np.int64)
            self.p.add_mesh(pv.PolyData(pts, lines=cells), color="#c76b6b",
                            line_width=2, opacity=0.5, name="infeas",
                            lighting=False)

        # HUD
        # title follows the loaded network rather than assuming Tennessee
        net = getattr(sim, "net", None)
        title = (net.name.upper() if net is not None else "TN RAM NETWORK")
        self.p.add_text(title, position=(0.012, 0.945),
                        viewport=True, font_size=15, color=INK, name="title")
        self.p.add_text("live traffic", position=(0.012, 0.918),
                        viewport=True, font_size=9, color=SUBTLE, name="subtitle")
        self.hud = self.p.add_text("", position=(0.012, 0.46), viewport=True,
                                   font_size=11, color=INK, font="courier",
                                   name="hud")
        # click-to-inspect readout (top-right); populated by _refresh_pick
        self.pick_txt = self.p.add_text("click an aircraft", position=(0.70, 0.945),
                                        viewport=True, font_size=10, color=SUBTLE,
                                        font="courier", name="pick")
        self._phase_legend([p for p in PHASE_LABEL
                            if (self.tr.phase == p).any()], events=True)
        self._controls_overlay()
        self.update_network(0)
        self.p.reset_camera()
        self.p.camera_position = "iso"
        self.p.camera.elevation = -18
        self.p.camera.zoom(1.15)

    def load_adsb(self, path, stride=4, max_tracks=None, color="#3f3a34",
                  opacity=0.75, line_width=2, max_alt_m=4000.0):
        """Overlay REAL rotorcraft ADS-B tracks (an `opensky_ingest.py` output) on
        the network scene, in the same local ENU frame the simulation uses.

        This is the reality check on the synthetic demand: it shows where helicopters
        ACTUALLY fly around these ten vertiports, next to the corridors the simulated
        traffic flies. Read it as geometry, not as density -- the real rotorcraft
        count is orders of magnitude below the simulated departure rate, so the two
        are not comparable as traffic loads (see docs/ASSUMPTIONS.md 8b).

        `stride` decimates points per track (rendering only; 4 keeps the shape).
        `max_alt_m` drops whole tracks that cruise above it: the rotorcraft filter
        joins on the aircraft-DB typecode, which has wrong entries, and a "helicopter"
        at 20,000 ft is a misclassified fixed-wing rather than real rotorcraft.
        Calibration (out_pilot_wed, 91 tracks): median track cruises at ~900 m, a
        handful of military types reach 2.8-3.3 km, and one outlier sat at 5.5 km --
        so 4 km separates the bad row from the real high-flyers. Tracks that survive
        are drawn at true altitude, so tall spikes in the scene are REAL climbs seen
        at the scene's vertical exaggeration, not artefacts."""
        import opensky_ingest as osi
        df = pd.read_csv(path, parse_dates=["timestamp"])
        need = {"latitude", "longitude", "icao24", "timestamp"} - set(df.columns)
        if need:
            print(f"!! {path}: missing columns {sorted(need)} -- skipping overlay")
            return 0
        # re-split: the CSV concatenates every trajectory, so the same airframe's
        # separate flights would otherwise be joined by one long bogus segment
        tracks = osi._split_flights(df)
        if max_tracks:
            tracks = sorted(tracks, key=lambda t: -len(t.data))[:max_tracks]
        lat0, lon0 = self.sim.lat0, self.sim.lon0
        elev = getattr(getattr(self.sim, "sp", None), "op_field_elev_m", 0.0) or 0.0
        R, pts, cells, n0, nseg, dropped = 6371008.8, [], [], 0, 0, 0
        for tr in tracks:
            g = tr.data.iloc[::max(int(stride), 1)]
            if len(g) < 2:
                continue
            # same equirectangular projection as network_sim.to_enu, vectorised
            x = np.radians(g.longitude.to_numpy(float) - lon0) * R * math.cos(math.radians(lat0))
            y = np.radians(g.latitude.to_numpy(float) - lat0) * R
            alt = osi._alt_col(g)                       # metres MSL (no conversion)
            z = (alt.to_numpy(float) if alt is not None else np.zeros(len(g)))
            z = np.nan_to_num(z, nan=0.0)
            if max_alt_m and np.percentile(z, 90) > max_alt_m:
                dropped += 1
                continue
            # DATUM: ADS-B altitude is MSL; the scene's z is height above the pad.
            # Subtract the field elevation so real tracks sit in the same vertical
            # frame as simulated traffic instead of floating ~250 m above it.
            z = np.maximum(z - elev, 0.0) * self.z_net
            P = np.column_stack([x, y, z])
            pts.append(P)
            cells.append(np.concatenate([[len(P)], np.arange(len(P)) + n0]))
            n0 += len(P); nseg += 1
        if dropped:
            print(f"  dropped {dropped} track(s) cruising above {max_alt_m:.0f} m "
                  f"(misclassified fixed-wing, not rotorcraft)")
        if not pts:
            print(f"!! {path}: no usable tracks -- skipping overlay")
            return 0
        mesh = pv.PolyData(np.vstack(pts),
                           lines=np.concatenate(cells).astype(np.int64))
        self._adsb_actor = self.p.add_mesh(mesh, color=color, line_width=line_width,
                                           opacity=opacity, name="adsb",
                                           lighting=False)
        self.p.add_key_event("a", self._toggle_adsb)
        self.p.add_text(f"real ADS-B rotorcraft tracks: {nseg}   [a] toggle",
                        position=(0.012, 0.893), viewport=True, font_size=9,
                        color=color, name="adsb_note")
        print(f"ADS-B overlay: {nseg} real rotorcraft tracks from {path}")
        return nseg

    def _toggle_adsb(self):
        a = getattr(self, "_adsb_actor", None)
        if a is not None:
            a.SetVisibility(not a.GetVisibility())
            self.p.render()

    def _network_trails(self, t):
        """Fading corridor trails behind each aircraft: the recent track history
        (last `trail_s` seconds) drawn as phase-coloured polylines, so the path
        each vehicle is following through the network reads at a glance."""
        sub = self.tr[(self.tr.t <= t) & (self.tr.t > t - self.trail_s)]
        allpts, conn, allcol, base = [], [], [], 0
        for _, g in sub.groupby("fid", sort=False):
            if len(g) < 2:
                continue
            P = np.column_stack([g.x.values, g.y.values, g.z.values * self.z_net])
            n = len(P)
            allpts.append(P)
            conn.append(np.hstack([[n], np.arange(base, base + n)]))
            allcol.append(np.array([PHASE_RGB.get(ph, (0.5, 0.5, 0.5))
                                    for ph in g.phase]))
            base += n
        if not allpts:
            self.p.remove_actor("trails", render=False)
            return
        poly = pv.PolyData(np.vstack(allpts),
                           lines=np.hstack(conn).astype(np.int64))
        poly["colors"] = (np.vstack(allcol) * 255).astype(np.uint8)
        self.p.add_mesh(poly, scalars="colors", rgb=True, line_width=2,
                        opacity=0.55, name="trails", lighting=False)

    # ---------------- conflict / LoS telemetry -----------------------------
    def _locate_events(self, ev):
        """Classify deconfliction events (the sim already stamps each with a
        position) into los / resolved / divert flags for flashing and counting,
        and carry the MVP resolution action (offset, bank) plus the divert kind so
        the live HUD can average and break them down."""
        cols = ["t", "kind", "fid", "x", "y", "z", "los", "resolved",
                "divert", "divert_alt", "offset", "bank"]
        if ev is None or not len(ev) or "x" not in ev.columns:
            return pd.DataFrame(columns=cols)
        e = ev.dropna(subset=["x"]).copy()
        kind = e.kind.astype(str)
        e["los"] = kind.str.startswith("los")
        e["resolved"] = kind == "resolved"
        # airborne diversion outcomes: recovered at an alternate vs removed (lost)
        e["divert_alt"] = kind == "divert_alternate"
        e["divert"] = kind.str.startswith("divert") & ~e["divert_alt"]
        for c in ("offset", "bank"):              # present only on resolved rows
            e[c] = e[c] if c in e.columns else np.nan
        return e[cols].reset_index(drop=True)

    def _conflict_flash(self, t, win=10.0):
        """Flash resolved conflicts (amber) and losses of separation (red) at
        their reconstructed locations, within +/- `win` seconds of now."""
        if not len(self.evp):
            return
        near = self.evp[(self.evp.t >= t - win) & (self.evp.t <= t + win)]
        res, los = near[near.resolved], near[near.los]
        if len(res):                              # resolved: teal (not approach-amber)
            cp = np.column_stack([res.x, res.y, res.z * self.z_net])
            self.p.add_mesh(pv.PolyData(cp).glyph(
                geom=pv.Sphere(radius=self.glyph_scale * 1.3), scale=False,
                orient=False),
                color="#29b5c2", opacity=0.6, name="conf", lighting=False)
        else:
            self.p.remove_actor("conf", render=False)
        if len(los):                              # LoS: magenta (not TMA-hold red)
            lp = np.column_stack([los.x, los.y, los.z * self.z_net])
            self.p.add_mesh(pv.PolyData(lp).glyph(
                geom=pv.Sphere(radius=self.glyph_scale * 1.9), scale=False,
                orient=False),
                color="#dc2699", opacity=0.72, name="los", lighting=False)
        else:
            self.p.remove_actor("los", render=False)
        # a flight that hits the reserve floor with no reachable pad is removed from
        # the sky -- flash a dark marker where it happened so it doesn't just vanish
        div = near[near.divert]
        if len(div):
            dp = np.column_stack([div.x, div.y, div.z * self.z_net])
            self.p.add_mesh(pv.PolyData(dp).glyph(
                geom=pv.Sphere(radius=self.glyph_scale * 1.6), scale=False,
                orient=False),
                color="#595e6b", opacity=0.6, name="divert", lighting=False)
        else:
            self.p.remove_actor("divert", render=False)
        # a flight that peels off to an alternate (recovered) -- green marker at the
        # point it turned, so the recovery reads differently from a loss
        dalt = near[near.divert_alt]
        if len(dalt):
            ap = np.column_stack([dalt.x, dalt.y, dalt.z * self.z_net])
            self.p.add_mesh(pv.PolyData(ap).glyph(
                geom=pv.Sphere(radius=self.glyph_scale * 1.5), scale=False,
                orient=False),
                color="#4c9e6a", opacity=0.6, name="divert_alt", lighting=False)
        else:
            self.p.remove_actor("divert_alt", render=False)

    def update_network(self, i):
        i = max(0, min(i, self.nframes - 1))
        t = self.times[i]
        self._network_trails(t)
        snap = self.tr[self.tr.t == t].reset_index(drop=True)
        hold = snap[snap.phase == "tma_hold"]
        if len(snap):
            # holders now fly a real racetrack in the sim, so their recorded
            # positions/headings are plotted directly like any other traffic
            X = snap.x.to_numpy(float)
            Y = snap.y.to_numpy(float)
            Z = snap.z.to_numpy(float)
            H = snap["heading"].to_numpy(float)

            pts = np.column_stack([X, Y, Z * self.z_net])
            cloud = pv.PolyData(pts)
            cloud["vectors"] = np.column_stack([np.cos(H), np.sin(H),
                                                np.zeros(len(H))])
            cloud.set_active_vectors("vectors")
            cols = np.array([PHASE_RGB.get(ph, (0.5, 0.5, 0.5)) for ph in snap.phase])
            cloud["colors"] = (cols * 255).astype(np.uint8)
            glyph = cloud.glyph(orient="vectors", scale=False, geom=self.arrow)
            reps = glyph.n_points // cloud.n_points if cloud.n_points else 1
            glyph["colors"] = np.repeat(cloud["colors"], reps, axis=0)[:glyph.n_points]
            # flat-shaded so it reads as a clean BlueSky-style traffic symbol
            self.p.add_mesh(glyph, scalars="colors", rgb=True, name="ac",
                            lighting=False)

            # faint drop lines to the ground -- crucial depth cue for altitude
            dl = np.empty((2 * len(snap), 3))
            dl[0::2] = pts
            dl[1::2] = np.column_stack([X, Y, np.zeros(len(snap))])
            cells = np.hstack([[2, 2 * k, 2 * k + 1]
                               for k in range(len(snap))]).astype(np.int64)
            drops = pv.PolyData(dl, lines=cells)
            self.p.add_mesh(drops, color="#8f99a6", line_width=1, opacity=0.35,
                            name="drops", lighting=False)
        else:
            for a in ("ac", "drops"):
                self.p.remove_actor(a, render=False)

        self._conflict_flash(t)

        # live telemetry, including cumulative deconfliction outcomes up to now
        n_air = len(snap)
        n_hold = len(hold)
        et = self.evp[self.evp.t <= t] if len(self.evp) else self.evp
        res_cum = int(et.resolved.sum()) if len(et) else 0
        los_cum = int(et.los.sum()) if len(et) else 0
        alt_cum = int(et.divert_alt.sum()) if len(et) else 0   # peeled off, recovered
        lost_cum = int(et.divert.sum()) if len(et) else 0      # removed from the sky
        # MVP resolution ACTIONS so far: mean commanded lateral offset and bank
        rrows = et[et.resolved] if len(et) else et
        avg_off = float(rrows.offset.mean()) if len(rrows) and rrows.offset.notna().any() else 0.0
        avg_bank = float(rrows.bank.mean()) if len(rrows) and rrows.bank.notna().any() else 0.0
        active = 0
        if len(self.evp):
            m = ((self.evp.t >= t - 10) & (self.evp.t <= t + 10) &
                 (self.evp.resolved | self.evp.los))
            active = int(m.sum())
        soc_air = 100 * float(snap.soc.mean()) if n_air else float("nan")
        soc_lo = 100 * float(snap.soc.min()) if n_air else float("nan")
        # run-level totals the sim reports (final breakdown of every diversion cause)
        sd = self.res.get("mean_strategic_delay_s", 0.0)
        arr = self.res.get("soc_arr_mean", float("nan"))
        d_en = self.res.get("n_divert_energy", 0)
        d_gc = self.res.get("n_divert_ground_cap", 0)
        d_na = self.res.get("n_no_aircraft", 0)
        self._set_hud(
            f" t          {t/60:7.1f} min\n"
            f" airborne   {n_air:7d}\n"
            f" holding    {n_hold:7d}\n"
            f" SoC air    {soc_air:6.0f} %   (min {soc_lo:.0f})\n"
            f" --- deconfliction ---\n"
            f" conflicts  {res_cum + los_cum:7d}\n"
            f"  resolved  {res_cum:7d}\n"
            f"  LoS       {los_cum:7d}\n"
            f"  active    {active:7d}\n"
            f" MVP action {avg_off:5.0f} m /{avg_bank:3.0f} deg\n"
            f" --- diversions (live) ---\n"
            f"  -> altern {alt_cum:7d}\n"
            f"  lost      {lost_cum:7d}\n"
            f" --- run totals ---\n"
            f" cause: en {d_en}  gcap {d_gc}  nAC {d_na}\n"
            f" strat delay {sd:6.0f} s\n"
            f" arrival SoC {100*arr:5.0f} %")
        self._cur_snap = snap
        self._refresh_pick()
        if self.follow_fid is not None and len(snap):
            row = snap[snap.fid == self.follow_fid]
            if len(row):
                r = row.iloc[0]
                self.p.camera.focal_point = (r.x, r.y, r.z * self.z_net)

    # ---------------- click to inspect an aircraft --------------------------
    def _set_pick_text(self, text, color=INK):
        if hasattr(self.pick_txt, "input"):
            self.pick_txt.input = text
        else:
            self.pick_txt.SetText(3, text)        # 3 = upper-right corner

    def _pick(self, *args):
        """Point-pick callback: select the aircraft nearest (in the ground plane) to
        the clicked world point, then let _refresh_pick keep its readout live as it
        flies. Depending on the pyvista/VTK version the callback is handed either the
        picked xyz or the vtk picker itself, so accept both."""
        obj = args[-1] if args else None
        if hasattr(obj, "GetPickPosition"):           # a vtk picker was handed to us
            pt = obj.GetPickPosition()
        elif obj is not None and np.ndim(obj) >= 1:    # already a coordinate triple
            pt = obj
        else:
            pt = getattr(self.p, "picked_point", None)
        if pt is None or self._cur_snap is None or not len(self._cur_snap):
            return
        pt = np.asarray(pt, float).ravel()
        if pt.size < 2 or not np.all(np.isfinite(pt[:2])):
            return
        s = self._cur_snap
        d = np.hypot(s.x.to_numpy(float) - pt[0], s.y.to_numpy(float) - pt[1])
        k = int(np.argmin(d))
        if d[k] > 6.0 * self.glyph_scale:         # clicked empty space -> deselect
            self.pick_fid = None
        else:
            self.pick_fid = int(s.iloc[k].fid)
        self._refresh_pick()

    def _refresh_pick(self):
        """Redraw the selected aircraft's readout and highlight for the current
        frame (so SoC/speed/alt/phase update as it moves). Static facts (OD, LoS,
        diverting) come from the sim's per-flight record."""
        if self.mode != "network" or self.pick_fid is None:
            self.p.remove_actor("pick_hl", render=False)
            self._set_pick_text("click an aircraft")
            return
        info = self._flight_info.get(self.pick_fid, {})
        od = f"{info.get('origin','?')} -> {info.get('dest','?')}"
        tag = "  [reposition]" if info.get("reposition") else ""
        row = (self._cur_snap[self._cur_snap.fid == self.pick_fid]
               if self._cur_snap is not None else None)
        if row is None or not len(row):           # selected AC not airborne this frame
            self.p.remove_actor("pick_hl", render=False)
            self._set_pick_text(
                f" AIRCRAFT {self.pick_fid}{tag}\n"
                f" OD    {od}\n"
                f" phase not airborne now\n"
                f" LoS   {int(info.get('los',0))}")
            return
        r = row.iloc[0]
        div = "  DIVERTING" if info.get("diverting") else ""
        self._set_pick_text(
            f" AIRCRAFT {self.pick_fid}{tag}{div}\n"
            f" OD     {od}\n"
            f" phase  {r.phase}\n"
            f" SoC    {100*float(r.soc):5.0f} %\n"
            f" speed  {float(r.speed):5.0f} m/s\n"
            f" alt    {float(r.z):5.0f} m\n"
            f" LoS    {int(info.get('los',0))}")
        # ring the selected aircraft so it's findable in the traffic
        hp = np.array([[float(r.x), float(r.y), float(r.z) * self.z_net]])
        self.p.add_mesh(pv.PolyData(hp).glyph(
            geom=pv.Sphere(radius=self.glyph_scale * 1.1), scale=False, orient=False),
            color="#f2c14e", opacity=0.35, name="pick_hl", lighting=False)

    # ---------------- animation ----------------
    def _n(self):
        return self.mframes if self.mode == "mission" else self.nframes

    def _update(self, i):
        if self.mode == "mission":
            self.update_mission(i)
        else:
            self.update_network(i)

    def render_movie(self, path: str, frames: int = 200, fps: int = 20,
                     quality: int = 5):
        """`quality` is PyVista's 1-10 encoder setting (default 5). The scene is
        mostly flat colour, so it compresses hard and a low bitrate looks fine on
        the terrain -- but the HUD text and the aircraft glyphs are exactly the
        fine detail that degrades first. Use 8-9 for anything shown to an
        audience."""
        total = self._n()
        idx = np.linspace(0, total - 1, min(frames, total)).astype(int)
        if path.endswith(".gif"):
            self.p.open_gif(path, fps=fps)
        else:
            self.p.open_movie(path, framerate=fps, quality=quality)
        for i in idx:
            self._update(int(i))
            self.p.render()   # force HUD text + mesh to refresh before capture
            self.p.write_frame()
        self.p.close()

    def show_interactive(self):
        self.p.add_key_event("space", lambda: setattr(self, "playing", not self.playing))
        self.p.add_key_event("period", lambda: self._step(+1))
        self.p.add_key_event("comma", lambda: self._step(-1))
        self.p.add_key_event("bracketright", lambda: setattr(self, "speed", min(self.speed + 1, 8)))
        self.p.add_key_event("bracketleft", lambda: setattr(self, "speed", max(self.speed - 1, 1)))
        self.p.add_key_event("f", self._cycle_follow)
        self.p.add_key_event("r", self._reset_cam)
        self.p.add_key_event("plus", lambda: self.p.camera.zoom(1.15))
        self.p.add_key_event("equal", lambda: self.p.camera.zoom(1.15))
        self.p.add_key_event("minus", lambda: self.p.camera.zoom(0.87))
        # click an aircraft to inspect it (OD, SoC, speed, alt, phase, LoS, diverting)
        if self.mode == "network":
            # 'hardware' picks the world point under the cursor on ANY surface
            # (glyph, its drop line, a trail, the ground), so a click near an
            # aircraft resolves to it -- far more forgiving than vertex picking.
            try:
                self.p.enable_point_picking(callback=self._pick, use_picker="hardware",
                                            show_point=False, show_message=False,
                                            left_clicking=True)
            except Exception:
                try:
                    self.p.enable_point_picking(callback=self._pick,
                                                show_point=False, show_message=False,
                                                left_clicking=True)
                except Exception:
                    pass

        def tick(_timer_step):
            if self.playing:
                self.frame = (self.frame + self.speed) % self._n()
                self._update(self.frame)
        self.p.add_timer_event(max_steps=10**9, duration=40, callback=tick)
        self.p.show()

    def _reset_cam(self):
        self.p.reset_camera()
        self.p.camera_position = "iso"
        self.p.camera.elevation = 8 if self.mode == "mission" else -18
        self.p.render()

    def _step(self, d):
        self.playing = False
        self.frame = (self.frame + d) % self._n()
        self._update(self.frame)

    def _cycle_follow(self):
        if self.mode != "network":
            return
        fids = sorted(self.tr.fid.unique())
        if self.follow_fid is None:
            self.follow_fid = fids[0]
        else:
            k = (fids.index(self.follow_fid) + 1) % (len(fids) + 1)
            self.follow_fid = fids[k] if k < len(fids) else None


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?", default="network",
                    choices=["mission", "network"])
    ap.add_argument("--render", default=None, help="write mp4/gif instead of showing")
    ap.add_argument("--window", default="1600x950",
                    help="render resolution WxH, e.g. 1920x1080 or 2560x1440. "
                         "mp4 encoders need even dimensions; odd values are rounded down.")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--quality", type=int, default=5,
                    help="mp4 encoder quality 1-10 (default 5). Use 8-9 for "
                         "demos: HUD text degrades before the terrain does.")
    ap.add_argument("--distance", type=float, default=60.0)
    ap.add_argument("--rate", type=float, default=50.0, help="network demand [departures/hr]")
    ap.add_argument("--hours", type=float, default=2.0, help="network demand duration [h]")
    ap.add_argument("--levels", type=int, default=2,
                    help="cruise flight levels per direction (more = fewer en-route conflicts)")
    ap.add_argument("--dt", type=float, default=2.0,
                    help="sim time step [s]; smaller = more accurate turns/energy, ~1/dt slower")
    ap.add_argument("--max-leg-km", type=float, default=None,
                    help="max direct-leg distance [km]; default = power-model range-with-reserve")
    ap.add_argument("--z-exag", type=float, default=30.0,
                    help="vertical exaggeration for display (lower = truer climb/descent angles)")
    ap.add_argument("--glyph-scale", type=float, default=2200.0,
                    help="aircraft glyph size [m]; lower it to see the trajectory under the glyph")
    ap.add_argument("--fleet", type=int, default=None,
                    help="finite fleet size (airframes); omit for an unlimited fleet")
    ap.add_argument("--reposition", action="store_true",
                    help="empty repositioning legs to rebalance a finite fleet")
    ap.add_argument("--hub", default=None,
                    help="vertiport code for asymmetric commuter demand (rush to/from it)")
    ap.add_argument("--multileg", action="store_true",
                    help="route out-of-range trips through intermediate hops")
    ap.add_argument("--sid-star", action="store_true",
                    help="SID/STAR terminal procedures (departures climb-below, arrivals descend-above)")
    ap.add_argument("--ext-schedule", default=None,
                    help="load an external per-agent schedule JSON (e.g. schedule_TN.json)")
    ap.add_argument("--no-strategic", action="store_true",
                    help="disable strategic (terminal-aware) ground metering")
    ap.add_argument("--adsb", default=None,
                    help="overlay REAL rotorcraft tracks from an opensky_ingest.py "
                         "run, e.g. out_pilot_wed/opensky_trajectories.csv")
    ap.add_argument("--adsb-stride", type=int, default=4,
                    help="decimate ADS-B points for rendering (higher = lighter)")
    ap.add_argument("--adsb-max-tracks", type=int, default=None,
                    help="keep only the N longest ADS-B tracks")
    ap.add_argument("--adsb-max-alt", type=float, default=4000.0,
                    help="drop ADS-B tracks cruising above this [m] -- they are "
                         "aircraft-DB typecode errors, not rotorcraft")
    ap.add_argument("--network", default="tn",
                    help="region to fly: a name under networks/ (tn, nyc) "
                         "or a path to your own YAML")
    ap.add_argument("--vehicle", default="nasa", choices=list(_VEHICLES),
                    help="aircraft: nasa (6TR-E), joby (calibrated S4), or paper (200 Wh/kg)")
    ap.add_argument("--turn-amplitude", type=float, default=1000.0, help="mission S-turn maximum cross-track offset [m]")  # [LAT-PATH] Expose lateral excursion without source edits.
    ap.add_argument("--turn-duration", type=float, default=300.0, help="mission S-turn duration [s]")  # [LAT-PATH] Expose turn crispness/required bank without source edits.
    ap.add_argument("--no-turn", action="store_true", help="disable the mission S-turn")  # [LAT-PATH] Provide a straight-flight comparison from the CLI.
    args = ap.parse_args()

    off = args.render is not None
    try:
        _w, _h = (int(v) for v in args.window.lower().split('x'))
    except ValueError:
        raise SystemExit(f"--window must look like 1920x1080, got {args.window!r}")
    # h264 requires even width/height; rounding here beats an opaque encoder error
    _w, _h = _w - _w % 2, _h - _h % 2
    vw = Viewer3D(off_screen=off, window=(_w, _h))
    if args.scene == "mission":
        vw.load_mission(mission_telemetry(args.distance, add_turn=not args.no_turn,  # [LAT-PATH] Route CLI intent into trajectory generation.
                                          turn_amplitude_m=args.turn_amplitude,  # [LAT-PATH] Apply the requested maximum offset.
                                          turn_duration_s=args.turn_duration))  # [LAT-PATH] Apply the requested maneuver time.
    else:
        sim, res, infeas = network_scene(
            rate=args.rate, hours=args.hours, levels=args.levels,
            strategic=not args.no_strategic, fleet=args.fleet,
            reposition=args.reposition, hub=args.hub,
            multileg=args.multileg, ext=args.ext_schedule, dt=args.dt,
            max_leg_km=args.max_leg_km, sid_star=args.sid_star, vehicle=args.vehicle,
            network=args.network)
        print(f"network: done={res['n_done']} diverted={res['n_diverted']}"
              f" (alt={res.get('n_divert_alternate', 0)} lost={res.get('n_divert_lost', 0)})"
              f" no_aircraft={res.get('n_no_aircraft', 0)}"
              f" deadheads={res.get('n_reposition', 0)}")
        vw.load_network(sim, res, glyph_scale=args.glyph_scale, z_exag=args.z_exag,
                        infeasible=infeas)
        if args.adsb:
            vw.load_adsb(args.adsb, stride=args.adsb_stride,
                         max_tracks=args.adsb_max_tracks,
                         max_alt_m=args.adsb_max_alt)

    if off:
        vw.render_movie(args.render, frames=args.frames, fps=args.fps,
                        quality=args.quality)
        print("wrote", args.render)
    else:
        vw.show_interactive()


if __name__ == "__main__":
    main()
