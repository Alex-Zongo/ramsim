"""Flight control on the batched 6DoF (ramsim.vehicle.control): pilot model,
INDI + allocation, protections, and the closed-loop scenarios that justify
them."""
import math
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
needs_data = pytest.mark.skipif(
    not (os.path.exists(os.path.join(ROOT, "build", "aero", "jobys4evtol.json"))
         and os.path.exists(os.path.join(ROOT, "research", "viewer", "tigar", "static",
                                         "mesh", "jobys4evtol", "manifest.json"))),
    reason="needs the swept table and the exported mesh (both gitignored)")
KT = 0.514444


def test_pilot_delays_follow_the_acas_medians():
    from ramsim.vehicle.control import Pilot
    p = Pilot(4000, mode="human", seed=1)
    p.issue(0.0, list(range(2000)), "heading", 33.0)
    p.issue(0.0, list(range(2000, 4000)), "heading", 33.0)
    p.issue(10.0, list(range(2000, 4000)), "alt", 512.0)       # follow-ups within 30 s
    first = np.array([l["t_apply"] - l["t_issue"] for l in p.log[:4000]])
    nxt = np.array([l["t_apply"] - l["t_issue"] for l in p.log[4000:]])
    assert np.median(first) == pytest.approx(5.0, rel=0.05)
    assert np.median(nxt) == pytest.approx(2.5, rel=0.05)
    # targets are entered in whole increments
    assert {l["set"] for l in p.log[:10]} == {35.0}
    a = Pilot(3, mode="autonomous")
    a.issue(0.0, [0, 1, 2], "speed", 101.0)
    assert all(l["t_apply"] == 0.5 and l["set"] == 101.0 for l in a.log)


def test_actuators_respect_rate_and_position_limits():
    from ramsim.vehicle.control import Actuators
    act = Actuators()
    u = np.zeros((1, 15))
    cmd = np.full((1, 15), 2.0)                     # far beyond every limit
    u1 = act.step(u, cmd, 0.02)
    assert np.all(u1 <= act.rate * 0.02 + 1e-12)
    for _ in range(2000):
        u = act.step(u, cmd, 0.02)
    assert np.allclose(u, act.hi)


@pytest.fixture(scope="module")
def m():
    from ramsim.vehicle.assemble import assemble
    return assemble()


@needs_data
def test_hover_holds_and_turns_with_differential_tilt(m):
    from ramsim.vehicle.control import ClosedLoop
    cl = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous")
    h = cl.run(20.0, events=[(2.0, lambda c: c.pilot.issue(2.0, 0, "heading", 90.0))])
    assert abs(h["psi"][-1, 0] - 90.0) < 2.0
    assert np.abs(h["h"][:, 0]).max() < 0.5
    assert h["V"][:, 0].max() < 0.5
    assert np.abs(h["tilt_diff"]).max() > 0.5       # yaw came from the nacelles


@needs_data
def test_crosswind_hover_yaw_needs_differential_tilt(m):
    """In a 15 kt crosswind, differential nacelle tilt turns the aircraft
    90 deg and holds height. Torque alone cannot: with mirror-symmetric spin
    every rotor on one side turns the same way, so yaw torque needs more
    thrust on one side -- which rolls the aircraft as hard as it yaws."""
    from ramsim.vehicle.control import ClosedLoop
    res = {}
    for yt in (True, False):
        cl = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous", yaw_tilt=yt,
                        wind=[0.0, -15 * KT, 0.0])
        h = cl.run(20.0, events=[(2.0, lambda c: c.pilot.issue(2.0, 0, "heading", 90.0))])
        res[yt] = (h["psi"][-1, 0], np.abs(h["h"][:, 0]).max(), h["T_max"].max(),
                   np.abs(h["phi"][:, 0]).max())
    assert abs(res[True][0] - 90) < 3
    assert res[True][1] < 1.0
    assert res[True][2] < 7000.0
    assert res[True][3] < 10.0
    # torque only: the aircraft departs -- it loses height by tens of metres
    # and rolls well past what the tilt case needs (its final heading means
    # nothing once it has departed)
    assert res[False][1] > 10.0 and res[False][3] > 2 * res[True][3]


@needs_data
def test_cruise_turn_is_standard_rate_and_coordinated(m):
    from ramsim.vehicle.control import ClosedLoop
    cl = ClosedLoop(m, n=1, start="cruise", pilot_mode="autonomous", alt_m=460.0)
    h = cl.run(25.0, events=[(1.0, lambda c: c.pilot.issue(1.0, 0, "heading", 45.0))])
    V = 112 * KT
    bank = math.degrees(math.atan(V * math.radians(3.0) / 9.80665))
    assert np.abs(h["phi"][:, 0]).max() == pytest.approx(bank, abs=2.5)
    assert np.abs(h["h"][:, 0] - 460.0).max() < 10.0
    assert np.abs(h["V"][:, 0] - V).max() < 1.5


@needs_data
def test_human_pilot_is_slower_than_autonomous(m):
    from ramsim.vehicle.control import ClosedLoop
    t_start = {}
    for mode in ("human", "autonomous"):
        cl = ClosedLoop(m, n=1, start="cruise", pilot_mode=mode, alt_m=460.0, seed=0)
        h = cl.run(25.0, events=[(1.0, lambda c: c.pilot.issue(1.0, 0, "heading", 30.0))])
        t_start[mode] = float(h["t"][np.argmax(h["psi"][:, 0] >= 1.0)])
    assert t_start["human"] > t_start["autonomous"] + 1.0


@needs_data
def test_transition_hover_to_cruise_completes_inside_limits(m):
    from ramsim.vehicle.control import ClosedLoop
    cl = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous")
    h = cl.run(170.0, events=[(2.0, lambda c: (c.pilot.issue(2.0, 0, "speed", 112.0),
                                               c.pilot.issue(2.0, 0, "alt", 460.0)))],
               record=1.0)
    V, alt, P = h["V"][:, 0], h["h"][:, 0], h["P_kW"][:, 0]
    assert V[-1] == pytest.approx(112 * KT, abs=1.0)
    assert alt[-1] == pytest.approx(460.0, abs=5.0)
    assert alt.min() > -5.0                          # never sinks below the start
    # converting while climbing gives no height back (it lost ~100 m before
    # the rotor-speed governor and the flight-path pitch feedforward)
    conv = V < 50.0
    assert (np.maximum.accumulate(alt) - alt)[conv].max() < 5.0
    assert h["theta"][:, 0].min() > -10.0
    assert P[-1] == pytest.approx(m.trim(112 * KT, 460.0).rotor["power_total_w"] / 1e3, rel=0.1)
    assert P.max() < 0.95 * 6 * 236.0 + 50           # within installed power
    assert h["alpha"][h["V"][:, 0] > 25, 0].max() < math.degrees(m.aero.alpha_stall)


@needs_data
def test_stall_protection_bounds_collective(m):
    """Commanding absurd collective must be clipped to the 0.75 R inflow
    angle + 10 deg, the attached side of the thrust peak."""
    from ramsim.vehicle.control import ClosedLoop
    cl = ClosedLoop(m, n=1, start="cruise", alt_m=460.0)
    ctl = cl.ctl
    U = ctl.U_of(cl.u)
    Xd, info = cl.b.derivative(cl.X, U, info=True)
    ctl.effectiveness(cl.X, cl.u)
    nu = ctl.nu_of(Xd, info)
    nu_big = nu.copy()
    nu_big[:, 0] += 50.0                              # ask for 5 g of thrust
    u_cmd, _ = ctl.command(cl.X, Xd, nu - (nu_big - nu), cl.u, cl.pilot.update(0.0),
                           cl.pilot.a_v, 0.02, T_rotor=info["T"], P_rotor=info["P"],
                           phi75=info["phi75"])
    assert np.all(u_cmd[:, :6] <= info["phi75"] + ctl.stall_margin + 1e-9)
