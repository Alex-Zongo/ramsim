"""Closed-loop stability of the controlled 6DoF (ramsim.vehicle.stability),
the sensor chain, and Dryden turbulence (ramsim.vehicle.dryden)."""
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


def test_dryden_matches_mil_f_8785c_intensities():
    from ramsim.vehicle.dryden import Dryden
    for V, h in ((57.6, 460.0), (10.0, 15.0)):
        d = Dryden(300, "moderate", seed=3)
        g = np.array([d.step(np.full(300, V), np.zeros(300), np.full(300, h))
                      for _ in range(2500)]).reshape(-1, 3)
        Luv, Lw, suv, sw = d.scales(h)
        assert g.std(0) == pytest.approx([suv, suv, sw], rel=0.06)
    # moderate: W20 = 30 kt, sigma_w = 0.1 W20
    assert Dryden(1, "moderate").scales(460.0)[3] == pytest.approx(0.1 * 30 * KT)


@pytest.fixture(scope="module")
def m():
    from ramsim.vehicle.assemble import assemble
    return assemble()


@pytest.fixture(scope="module")
def pts(m):
    from ramsim.vehicle import stability as st
    return st.equilibria(m, hover_speeds=(0.0, 30.0), cruise_speeds=(112 * KT,), settle=40.0)


@needs_data
def test_equilibria_are_fixed_points_and_symmetric(pts):
    for c in pts:
        assert c.residual < 1e-3
        u = np.degrees(c.u[0])
        assert np.abs(u[12:]).max() < 12.0             # no surface parked on a stop
        assert np.abs(u[0:6:2] - u[1:6:2]).max() < 0.5  # left = right collective


@needs_data
def test_closed_loop_is_stable_with_margins(pts):
    from ramsim.vehicle import stability as st
    for c in pts:
        a = st.analyse(c, with_margins=True)
        assert a["rho"] <= 1.0 + 1e-6, a["kt"]
        mg = a["margins"]
        assert mg["gain_up"] is None or mg["gain_up"] > 2.0
        assert mg["gain_down"] is None or mg["gain_down"] < 0.5
        assert mg["delay_s"] is None or mg["delay_s"] >= 0.1


@needs_data
def test_indi_needs_synchronised_filtering(pts):
    """Filtering the measured acceleration but not the actuator positions it
    is compared with destabilises hover; filtering both does not."""
    from ramsim.vehicle import stability as st
    from ramsim.vehicle.control import Sensors
    hov = pts[0]
    r_sync, _ = st.rho_max(st.with_sensors(hov, Sensors.typical(1, noise=False)))
    r_uns, _ = st.rho_max(st.with_sensors(hov, Sensors.typical(1, noise=False, sync=False)))
    assert r_sync <= 1.0 + 1e-6
    assert r_uns > 1.0 + 1e-4


@needs_data
def test_perfect_sensors_change_nothing(m):
    from ramsim.vehicle.control import ClosedLoop, Sensors
    a = ClosedLoop(m, n=1, start="cruise", alt_m=460.0, pilot_mode="autonomous")
    b = ClosedLoop(m, n=1, start="cruise", alt_m=460.0, pilot_mode="autonomous",
                   sensors=Sensors(1))
    ev = [(0.5, lambda c: c.pilot.issue(0.5, 0, "heading", 20.0))]
    ha, hb = a.run(4.0, events=list(ev)), b.run(4.0, events=list(ev))
    assert np.allclose(ha["psi"], hb["psi"]) and np.allclose(ha["h"], hb["h"])
