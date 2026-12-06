"""Blade-element rotors (ramsim.vehicle.rotor) and what they do to the 6DoF.

Each test pins the model to something independent of it: momentum theory,
De Young's propeller normal-force correlation, the 2-D vortex limit, mirror
symmetry, or a sign that physics fixes.
"""
import json
import math
import os

import numpy as np
import pytest

from ramsim.vehicle.rotor import Blade, RotorSet, wing_induced_per_cl

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh",
                        "jobys4evtol", "manifest.json")
TABLE = os.path.join(ROOT, "build", "aero", "jobys4evtol.json")
needs_data = pytest.mark.skipif(
    not (os.path.exists(MANIFEST) and os.path.exists(TABLE)),
    reason="needs the swept table and the exported mesh (both gitignored)")


def _single(spin=1.0):
    """One rotor at the origin, no wing."""
    return RotorSet(blade=Blade.joby(), names=["r"], hubs_vsp=np.zeros((1, 3)),
                    spin=np.array([spin]), up_per_cl=np.zeros(1))


def test_blade_matches_nasa_thrust_weighted_solidity():
    b = Blade.joby()
    assert b.solidity_thrust_weighted == pytest.approx(0.2284, rel=1e-6)
    assert 0.2 < b.solidity < 0.3


def test_hover_inflow_is_momentum_theory_and_fm_is_realistic():
    rs = _single()
    rho, T = 1.225, 2404 * 9.80665 / 6
    tilt = np.array([math.pi / 2])
    om = rs.omega_schedule(tilt)
    th = rs.collective_for_thrust(T, np.zeros((1, 3)), np.zeros(3), om, tilt, rho)
    o = rs.loads(np.zeros((1, 3)), np.zeros(3), om, th, tilt, rho, iters=40, warm=False)
    vh = math.sqrt(T / (2 * rho * rs.disk_area))
    assert o["T"][0] == pytest.approx(T, rel=1e-3)
    assert o["vi"][0] == pytest.approx(vh, rel=0.01)
    fm = T * vh / o["P"][0]
    assert 0.6 < fm < 0.8                 # good modern rotors: 0.7-0.8
    # hover thrust is straight up the shaft: no in-plane force
    assert abs(o["F"][0, 0]) < 1e-6 * T and abs(o["F"][0, 1]) < 1e-6 * T


def test_propeller_normal_force_matches_closed_form_strip_theory():
    """A cross-flow v_c changes each section's tangential speed by
    v_c sin(psi); the in-plane force that follows, averaged over azimuth,
    is (independent derivation, linear lift, uniform inflow)

      N / v_c = (B/2) sum 1/2 rho c dr [ 2 U_T (cl sin phi + cd cos phi)
                                        + U_P (a sin phi - cl cos phi + cd sin phi) ]

    The vectorised model must reproduce it; it also carries Pitt-Peters
    skew, which acts at 90 deg to the cross-flow, so agreement is close."""
    rs = _single()
    b = rs.blade
    V, rho, T = 57.6, 1.0556, 290.0
    tilt = np.zeros(1)
    om = rs.omega_schedule(tilt)
    v0 = np.array([[V, 0.0, 0.0]])
    th = rs.collective_for_thrust(T, v0, np.zeros(3), om, tilt, rho)
    a = math.radians(0.5)
    v1 = np.array([[V * math.cos(a), 0.0, V * math.sin(a)]])
    v2 = np.array([[V * math.cos(a), 0.0, -V * math.sin(a)]])
    o0 = rs.loads(v0, np.zeros(3), om, th, tilt, rho, iters=40, warm=False)
    o1 = rs.loads(v1, np.zeros(3), om, th, tilt, rho, iters=40, warm=False)
    o2 = rs.loads(v2, np.zeros(3), om, th, tilt, rho, iters=40, warm=False)
    N_code = -(o1["F"][0, 2] - o2["F"][0, 2]) / (2 * V * math.sin(a))   # N per m/s
    # closed form
    r = b.r_frac * b.radius
    UT = om[0] * r
    UP = V + o0["vi"][0]
    phi = np.arctan2(UP, UT)
    al = th[0] + b.twist - phi
    lift = (b.r_frac <= b.tip_loss).astype(float)
    cl = b.a0 * al * lift
    cd = b.cd0 + b.cd2 * al ** 2
    term = (2 * UT * (cl * np.sin(phi) + cd * np.cos(phi))
            + UP * (b.a0 * lift * np.sin(phi) - cl * np.cos(phi) + cd * np.sin(phi)))
    N_strip = b.n_blades / 2 * np.sum(0.5 * rho * b.chord * b.dr * term)
    assert N_code > 0                     # toward the cross-flow: lift direction
    assert N_code == pytest.approx(N_strip, rel=0.05)
    q = 0.5 * rho * V * V
    cna = N_code * V / (q * rs.disk_area)
    assert 0.4 < cna < 0.8                # per rad, on q x disk area


def test_thrust_falls_with_speed_at_fixed_pitch():
    rs = _single()
    tilt = np.zeros(1)
    om = rs.omega_schedule(tilt)
    th = np.array([math.radians(43)])
    T = [rs.loads(np.array([[V, 0, 0]]), np.zeros(3), om, th, tilt, 1.0556,
                  iters=40, warm=False)["T"][0] for V in (55.0, 60.0)]
    assert T[1] < T[0]


def test_mirrored_pair_cancels_side_force_and_lateral_moments():
    rs = RotorSet(blade=Blade.joby(), names=["R", "L"],
                  hubs_vsp=np.array([[0, 2.0, 0], [0, -2.0, 0]]),
                  spin=np.array([1.0, -1.0]), up_per_cl=np.zeros(2))
    V, a = 57.6, math.radians(4)
    v = np.tile([V * math.cos(a), 0, V * math.sin(a)], (2, 1))
    o = rs.loads(v, np.zeros(3), rs.omega_schedule(np.zeros(2)),
                 np.full(2, math.radians(43)), np.zeros(2), 1.0556, iters=40, warm=False)
    arm = rs.arms_body((0, 0, 0))
    F = o["F"].sum(axis=0)
    M = (o["M"] + np.cross(arm, o["F"])).sum(axis=0)
    assert abs(F[1]) < 1e-6 * abs(F[0])
    assert abs(M[0]) < 1e-6 * abs(F[0]) and abs(M[2]) < 1e-6 * abs(F[0])
    # each one alone has a hub yawing moment at alpha (P-factor) -- cancelled
    assert abs(o["M"][0, 2]) > 10.0


def test_lifting_line_recovers_the_2d_bound_vortex_and_signs():
    span, S = 100.0, 100.0
    w = wing_induced_per_cl(np.array([[-1.0, 0, 0], [1.0, 0, 0]]), span, S, 0.0, 0.0, n=400)
    gamma = 2 * S / (math.pi * span)
    assert w[0] > 0 and w[1] < 0          # upwash ahead, downwash behind
    assert w[0] == pytest.approx(gamma / (2 * math.pi), rel=0.06)


@pytest.fixture(scope="module")
def joby():
    from ramsim.vehicle.aero.table import TableAero
    from ramsim.vehicle.mass import Loading, WeightBalance, layout_from_manifest
    from ramsim.vehicle.sixdof import SixDOF
    with open(MANIFEST) as fh:
        man = json.load(fh)
    t = TableAero.load("jobys4evtol")
    wb = WeightBalance(layout_from_manifest(man, t.meta))
    r = wb.evaluate(Loading())
    m_on = SixDOF(t, **r.sixdof_kwargs())
    m_off = SixDOF(t, **r.sixdof_kwargs(rotors=False))
    return t, r, m_on, m_off, m_on.trim(112 * 0.514444, 1524.0), m_off.trim(112 * 0.514444, 1524.0)


@needs_data
def test_hub_flow_field_upwash_ahead_downwash_at_the_tail(joby):
    t, r, m, *_ = joby
    up = dict(zip(m.rotors.names, m.rotors.up_per_cl))
    assert up["Prop1"] > 0 and up["Prop2-wingtip"] > 0
    assert up["Prop3-tail"] < 0


@needs_data
def test_power_on_trim_balances_with_plausible_rotor_state(joby):
    t, r, m, m_off, tr, tr_off = joby
    assert tr.converged
    ro = tr.rotor
    assert 35 < ro["collective_deg"] < 50            # J ~ 2 propeller pitch
    assert all(200 < x < 400 for x in ro["thrust_n"])
    # the rotors carry some of the lift through their normal force, so the
    # wing flies at lower alpha than with thrust at the CG
    assert tr.alpha_deg < tr_off.alpha_deg
    assert abs(math.degrees(list(tr.controls.deltas.values())[0])) < 8


@needs_data
def test_rotors_move_the_neutral_point_forward_and_add_damping(joby):
    t, r, m, m_off, tr, tr_off = joby
    po = m.power_on(tr)
    assert po["np_on"] < po["np_off"] - 0.1          # four rotors ahead of the CG
    ri = po["increments"]
    assert ri["Cm_q"] < 0 and ri["Cl_p"] < 0 and ri["Cn_r"] < 0
    assert ri["X_u_N_per_mps"] < 0                   # thrust droop with speed


@needs_data
def test_differential_collective_signs(joby):
    """Cruise: more pitch on the LEFT rotors yaws the nose RIGHT."""
    t, r, m, m_off, tr, tr_off = joby
    A, B = m.linearize(tr)
    names = m.input_names
    left = [j for j, nm in enumerate(names) if "mirror" in nm]
    r_dot = sum(B[5][j] for j in left)
    assert r_dot > 0


@needs_data
def test_spin_sense_sets_the_sign_of_cn_p(joby):
    from ramsim.vehicle.sixdof import SixDOF
    t, r, m, *_ = joby
    rs = m.rotors
    rev = RotorSet(rs.blade, rs.names, rs.hubs_vsp, -rs.spin, rs.up_per_cl)
    m2 = SixDOF(t, rotors=rev, **r.sixdof_kwargs(rotors=False))
    a = m.rotor_increments(m.trim(57.6, 1524.0))
    b = m2.rotor_increments(m2.trim(57.6, 1524.0))
    assert a["Cn_p"] * b["Cn_p"] < 0
    assert a["Cl_r"] * b["Cl_r"] < 0
    # symmetric derivatives do not care
    assert a["Cm_alpha"] == pytest.approx(b["Cm_alpha"], rel=0.02)


@needs_data
def test_classifier_names_a_split_short_period(joby):
    """Move the CG well aft: the short period must split into real roots
    and the remaining pair be named the coupled pitch-phugoid."""
    from ramsim.vehicle.sixdof import SixDOF
    t, r, *_ = joby
    kw = r.sixdof_kwargs()
    kw["x_cg_aft_of_ref_m"] += 0.15
    m = SixDOF(t, **kw)
    tr = m.trim(57.6, 1524.0)
    assert m.power_on(tr)["sm_on"] < 0
    md = m.modes(m.linearize(tr)[0], tr.state.V)["named"]
    assert "short_period" not in md
    assert "pitch_phugoid" in md or "pitch_divergence" in md
    # and forward of the neutral point it is a conventional pair
    kw["x_cg_aft_of_ref_m"] -= 0.35
    m = SixDOF(t, **kw)
    tr = m.trim(57.6, 1524.0)
    md = m.modes(m.linearize(tr)[0], tr.state.V)["named"]
    assert "short_period" in md and "phugoid" in md
    assert md["short_period"]["wn_rad_s"] > md["phugoid"]["wn_rad_s"]
