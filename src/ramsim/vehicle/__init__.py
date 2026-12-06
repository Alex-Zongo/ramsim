"""
ramsim.vehicle -- the eVTOL vehicle model, as a module that stands on its own.

WHY THIS IS A PACKAGE. The dynamics, the power model and the manoeuvre envelope
were written for this simulator, but nothing in them knows that a simulator
exists: they take a vehicle state and return forces, power and feasibility. That
makes them useful to anyone studying eVTOL operations who wants a referenced
vehicle rather than a thrust-equals-drag placeholder, and useless to couple to
our traffic layer by import. Separating the package is what lets the vehicle be
released, tested and cited on its own, and what stops the traffic layers from
reaching into its internals.

LAYOUT
------
    config      REFERENCED vehicle parameters. Every number traces to a
                published source (NASA NDARC six-tiltrotor, Joby S4 class).
    dynamics    Force-balance trim, rotor inflow, component drag buildup,
                I^2R battery, mission integrator. 3-DOF point mass.
    maneuver    Lateral/directional envelope: what offsets are reachable, what
                they cost in energy, whether they are affordable. This is the
                query interface the deconfliction layers call.
    build       Canonical constructors, so every study instantiates identical
                vehicles. Start here.
    aero        Aerodynamic baselines, including the OpenVSP/VSPAERO pipeline
                that replaces the drag buildup with a swept table. Optional:
                nothing above imports it.
    mass        Weight and balance from a loading: mass, CG, inertia, hover
                thrust split.
    rotor       Blade-element rotors (numpy, vectorisable): force and moment
                of each of the six rotors from its own inflow.
    sixdof      Twelve-state rigid body on TableAero + rotors: trim,
                linearisation, mode classification. Design path, not traffic.
    geometry    Outlines, planform areas, lifting-surface strips, off the mesh.
    slipstream  Rotor slipstream on wing and V-tail (vortex lattice, swirl).
    transition  The conversion corridor and a least-power tilt schedule.
    batch       The same 6DoF for N aircraft as arrays; rotor map for speed.
    assemble    One call that builds the complete vehicle model.
    report      Grades all of the above against independent references;
                feeds the Vehicle and Primer tabs of the architecture page.

TWO TIERS OF API
----------------
Most users want one call:

    from ramsim.vehicle import build_joby
    m = build_joby("current")
    m.cruise_power_w(v_mps=72.0, z_m=450.0)      # one number, one state

Users customising actuators, controls or the power model want the classes:

    from ramsim.vehicle.dynamics import EVTOLModel, Rotor, Battery
    from ramsim.vehicle import config as cfg

The names re-exported here are the first tier and are the supported surface.
Reaching into a submodule is allowed and expected for the second tier; it is
simply not covered by the stability promise that this file is.

COMPATIBILITY. These modules used to live at ramsim.evtol_config,
ramsim.evtol_dynamics_v2, ramsim.evtol_maneuver and ramsim.build_models. Those
four paths still import, and resolve to the very same module objects -- see the
shims at the old paths. Nothing in the repo needed rewriting for the move, which
is how the move was proven neutral.

STATUS, LIMITATIONS AND NEXT STEPS: docs/HANDOFF_VEHICLE.md
"""
from __future__ import annotations

from ramsim.vehicle.build import (                                # noqa: F401
    build_nasa, build_joby, build_joby_uncalibrated, build_paper_ref,
    build_aurora_baseline, best_range_speed, min_power_speed,
    vehicle_ops_params, KT,
)

__all__ = ["build_nasa", "build_joby", "build_joby_uncalibrated",
           "build_paper_ref", "build_aurora_baseline", "best_range_speed",
           "min_power_speed", "vehicle_ops_params", "KT"]
