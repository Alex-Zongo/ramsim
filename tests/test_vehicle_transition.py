"""Transition: wide-angle airframe, rotor slipstream on the lifting surfaces,
tilting rotors, hover trim, the conversion corridor, and the batched 6DoF.

Each test pins a piece to something it must reproduce independently: the
table inside its swept range, flat-plate values, momentum-theory download
bands, the hinge geometry, the scalar 6DoF (for the batch), or VSPAERO where
its actuator disk is valid.
"""
import json
import math
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh",
                        "jobys4evtol", "manifest.json")
TABLE = os.path.join(ROOT, "build", "aero", "jobys4evtol.json")
DISK = os.path.join(ROOT, "build", "aero", "disk", "results.json")
needs_data = pytest.mark.skipif(
    not (os.path.exists(MANIFEST) and os.path.exists(TABLE)),
    reason="needs the swept table and the exported mesh (both gitignored)")
KT = 0.514444


@pytest.fixture(scope="module")
def P():
    from ramsim.vehicle.assemble import parts
    return parts()


@pytest.fixture(scope="module")
def m():
    from ramsim.vehicle.assemble import assemble
    return assemble()


@needs_data
def test_wide_aero_is_the_table_where_the_table_exists(P):
    t, w = P["table"], P["wide"]
    for ad in (-6.0, -2.0, 0.0, 3.0, 6.0):
        a = math.radians(ad)
        for bd in (0.0, 5.0):
            b = math.radians(bd)
            ct = t.coeffs(a, b, deltas={"pitch": 0.05})
            cw = w.coeffs(a, b, deltas={"pitch": 0.05})
            for k in ("CL", "CD", "Cm", "CY", "Cl", "Cn"):
                assert cw[k] == pytest.approx(ct[k], abs=1e-9), (ad, bd, k)


@needs_data
def test_wide_aero_is_a_flat_plate_broadside(P):
    w = P["wide"]
    c = w.coeffs(math.radians(90.0))
    assert abs(c["CL"]) < 0.05
    assert c["CD"] == pytest.approx(w.CD0 + w.CN90, rel=0.02)
    # continuous all the way round
    a = np.radians(np.linspace(-180, 180, 721))
    co = w.coeffs_v(a, 0.0)
    # 0.5 deg steps: no jumps. The stall break in Cm is steep (the separated
    # normal force acts at the planform centroid, 0.7 MAC behind the
    # reference) but blended over 4 deg.
    for k, lim in (("CL", 0.1), ("CD", 0.1), ("Cm", 0.2)):
        assert np.max(np.abs(np.diff(co[k]))) < lim, k
    # past stall, lift falls but not to the bare plate's value
    assert 1.1 < w.coeffs(math.radians(15.0))["CL"] < w.cl_max


@needs_data
def test_lattice_reproduces_the_table_lift_slope(P):
    from ramsim.vehicle.slipstream import Lattice
    L, t = P["layout"], P["table"]
    lat = Lattice(P["strips"], (L.moment_ref_x, 0.0, L.wing_z))
    V = 50.0

    def cl(a):
        U = np.tile([-V * math.cos(a), 0, -V * math.sin(a)], (P["strips"].n, 1))
        F = lat.forces(U, U, 1.0)
        return (-F[:, 2].sum() * math.cos(a) + F[:, 0].sum() * math.sin(a)) / (0.5 * V * V * t.S)
    slope = (cl(math.radians(4)) - cl(0.0)) / math.radians(4)
    assert slope == pytest.approx(t.CL_alpha_mean, rel=0.15)


@needs_data
def test_hubs_swing_about_their_hinges(m):
    rs = m.rotors
    d0 = np.linalg.norm(rs.hubs_vsp - rs.hinges_vsp, axis=1)
    for td in (30.0, 60.0, 90.0):
        h = rs.hubs_at_tilt(math.radians(td))
        assert np.allclose(np.linalg.norm(h - rs.hinges_vsp, axis=1), d0)
        # forward-tilting units rise as they tilt up
        assert np.all(h[:, 2] >= rs.hubs_vsp[:, 2] - 1e-9)


@needs_data
def test_slipstream_cruise_gain_and_hover_download_are_in_band(m):
    W = m.m * 9.80665
    tr = m.trim(112 * KT, 1524.0)
    lift = -tr.rotor["slip_F"][2]
    assert 0.0 < lift < 0.10 * W                     # a few per cent in cruise
    trh = m.trim(0.0, 0.0, tilt=math.radians(90), pitch="rotors")
    assert trh.converged
    down = tr_h = trh.rotor["slip_F"][2]             # + = downward on the wing
    assert 0.05 * W < down < 0.15 * W                # tiltrotor hover download ~10%
    # thrust carries the weight plus the download
    assert trh.rotor["thrust_total_n"] == pytest.approx(W + down, rel=0.03)
    assert abs(trh.rotor["fa_collective_deg"]) < 5.0


@needs_data
def test_inboard_up_swirl_lifts_the_wing_more_than_the_reverse(m, P):
    from ramsim.vehicle.sixdof import SixDOF
    from ramsim.vehicle.rotor import RotorSet
    rs = m.rotors
    rev = RotorSet(rs.blade, rs.names, rs.hubs_vsp, -rs.spin, rs.up_per_cl,
                   hinges_vsp=rs.hinges_vsp)
    kw = m.mass_result.sixdof_kwargs(rotors=False)
    m2 = SixDOF(P["wide"], rotors=rev, strips=P["strips"], **kw)
    a = m.trim(112 * KT, 1524.0)
    b = m2.trim(112 * KT, 1524.0)
    assert -a.rotor["slip_F"][2] > -b.rotor["slip_F"][2]


@needs_data
def test_corridor_edges_fall_where_physics_puts_them(m):
    from ramsim.vehicle.transition import corridor
    g = corridor(m, speeds_kt=[0, 60, 110], tilts_deg=[0, 90])
    R = {(r["kt"], r["tilt_deg"]): r for r in g["rows"]}
    assert R[(0, 90)]["feasible"]                    # hover
    assert R[(110, 0)]["feasible"]                   # cruise
    assert not R[(60, 0)]["feasible"]                # wing cannot carry it at 60 kt
    assert not R[(0, 0)]["feasible"]                 # no hover with rotors forward


@needs_data
def test_batch_matches_the_scalar_6dof(m):
    from ramsim.vehicle.batch import BatchSixDOF
    from ramsim.vehicle.sixdof import State, Controls
    tr = m.trim(112 * KT, 1524.0)
    b = BatchSixDOF(m, rotor_model="bet")
    X, U = BatchSixDOF.from_trim(tr, 3, m.aero.channels, m.rotors.n)
    rng = np.random.default_rng(1)
    X = X + rng.normal(0, 1, X.shape) * np.array([2, 1, 1, .05, .05, .05, .05, .03, .1, 0, 0, 0])
    D = b.derivative(X, U, rho=m.rho)
    for i in range(3):
        c = Controls(deltas={k: float(v[i]) for k, v in U["deltas"].items()},
                     collective=list(U["collective"][i]), tilt=list(U["tilt"][i]))
        ds = np.array(m.derivative(State.from_vec(list(X[i])), c))
        assert np.allclose(D[i], ds, rtol=1e-5, atol=1e-6)


@needs_data
def test_rotor_map_is_close_to_blade_element_and_steps_stably(m):
    from ramsim.vehicle.batch import BatchSixDOF
    tr = m.trim(112 * KT, 1524.0)
    bb, bm = BatchSixDOF(m, "bet"), BatchSixDOF(m, "map")
    X, U = BatchSixDOF.from_trim(tr, 50, m.aero.channels, m.rotors.n)
    X[:, 11] = -1524.0
    rng = np.random.default_rng(2)
    X[:, 3:6] += rng.normal(0, 0.05, (50, 3))
    Db, Dm = bb.derivative(X, U, rho=m.rho), bm.derivative(X, U, rho=m.rho)
    # forces to a few per cent of g; moments to a few per cent of a 0.05 rad/s rate's damping
    assert np.max(np.abs(Dm[:, :3] - Db[:, :3])) < 0.05 * 9.81
    assert np.max(np.abs(Dm[:, 3:6] - Db[:, 3:6])) < 0.03
    for _ in range(25):
        X = bm.step(X, U, 0.02, rho=m.rho)
    assert np.all(np.isfinite(X))


@needs_data
@pytest.mark.skipif(not os.path.exists(DISK), reason="needs the VSPAERO disk runs")
def test_slipstream_agrees_with_vspaero_in_cruise():
    """Where VSPAERO's actuator disk is valid (axial flow, light loading)
    the lattice slipstream model must land within 30% of it, uncalibrated."""
    from ramsim.vehicle.aero import disk_check as d
    res = json.load(open(DISK))
    rep = d.vsp_comparison({"cruise": res["cruise"]}, k_aug=(1.0, 1.0))
    for r in rep["rows"]:
        assert r["dCL_strip"] == pytest.approx(r["dCL_vsp"], rel=0.30)
