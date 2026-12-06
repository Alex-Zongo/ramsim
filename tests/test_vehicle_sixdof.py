"""
Tests for TableAero and the 6DoF model.

These need no OpenVSP -- they read the swept JSON tables -- but they do need
a table to exist, so most skip cleanly when build/aero/ is empty.

What is pinned here is what was got wrong at least once while building it:
the drag combination rule, the moment-reference transfer, and the refusal to
extrapolate. Each of those produced numbers that looked entirely plausible.
"""
from __future__ import annotations

import math
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "jobys4evtol"


def _table():
    from ramsim.vehicle.aero.table import TableAero
    if KEY not in TableAero.available():
        pytest.skip("no swept table in build/aero/")
    return TableAero.load(KEY)


# --------------------------------------------------------------------------
# TableAero
# --------------------------------------------------------------------------

def test_drag_is_cdi_plus_cd0_not_cdtot_plus_cd0():
    """The rule the class exists to enforce.

    The lattice reports CDo for the lifting surfaces and ParasiteDrag
    reports CD0 for the whole aircraft INCLUDING them, so adding CDtot to
    CD0 counts the wing and tail viscous drag twice. On this table that is
    L/D 10.3 against 13.6 -- a 24% error that reads as a perfectly ordinary
    number.
    """
    _table()
    from ramsim.vehicle.aero.table import TableAero
    a = TableAero.load(KEY, drag_allowances=False)   # the raw combination rule
    al = math.radians(2.0)
    c = a.coeffs(al)
    assert c["CD"] == pytest.approx(c["CDi"] + a.CD0, rel=1e-12)
    # with the allowances the same rule holds on the corrected terms
    ca = _table().coeffs(al)
    assert ca["CD"] == pytest.approx(ca["CDi"] + ca["CD0"], rel=1e-12)
    wrong = c["CDi"] + c["cdo_lattice"] + a.CD0
    assert c["CD"] < wrong, "the lattice CDo must not be in the total"
    assert (wrong - c["CD"]) / c["CD"] > 0.2, \
        "if double-counting were a small error it would not need a rule"


def test_refuses_to_extrapolate():
    """Outside the swept envelope there is no answer, and a lattice has no
    stall model to invent one with."""
    from ramsim.vehicle.aero.table import AeroTableError
    a = _table()
    with pytest.raises(AeroTableError):
        a.coeffs(a.alpha_max + math.radians(5))
    with pytest.raises(AeroTableError):
        a.coeffs(a.alpha_min - math.radians(5))
    with pytest.raises(AeroTableError):
        a.trim_alpha_for_CL(99.0)
    # Clamping is opt-in and must be explicit.
    assert a.coeffs(a.alpha_max + math.radians(5), clamp=True)["CL"] == \
        pytest.approx(a.coeffs(a.alpha_max)["CL"])


def test_rejects_a_table_without_the_sign_convention():
    """A table from before the stability-axis fix has the right magnitudes
    and the wrong signs on roll and yaw. Loading it silently would put a
    sign error into every lateral mode."""
    import copy
    from ramsim.vehicle.aero.table import AeroTableError, TableAero
    a = _table()
    bad = copy.deepcopy(a.data)
    bad["meta"].pop("sign_convention", None)
    with pytest.raises(AeroTableError):
        TableAero(bad)


def test_lateral_signs_are_stable():
    a = _table()
    d = a.derivatives(math.radians(2.0))
    assert d["Cl_beta"] < 0, "dihedral effect"
    assert d["Cn_beta"] > 0, "directional stability"
    assert d["Cm_q"] < 0 and d["Cl_p"] < 0 and d["Cn_r"] < 0, "damping"


def test_derivatives_interpolate_between_reference_alphas():
    a = _table()
    lo, hi = a.derivatives(math.radians(0)), a.derivatives(math.radians(2))
    mid = a.derivatives(math.radians(1))
    assert min(lo["Cm_q"], hi["Cm_q"]) <= mid["Cm_q"] <= max(lo["Cm_q"],
                                                             hi["Cm_q"])


def test_agrees_with_the_calibrated_model():
    """The Phase 2 gate: two independent routes to the same drag polar.

    `build_joby` is an empirical buildup calibrated against demonstrated
    Joby performance. This table is a vortex lattice plus a wetted-area
    buildup on a third-party geometry. They share no code and no data.
    Matched at equal CL they agree to within a few percent through the
    cruise band; if that ever stops being true, one of them has moved.
    """
    import sys
    sys.path.insert(0, os.path.join(ROOT, "research", "viewer", "tigar"))
    try:
        from probes import _model
    except Exception:                                            # noqa: BLE001
        pytest.skip("calibrated model not importable here")
    a = _table()
    m = _model()
    worst = 0.0
    for kt in (100, 112, 130):
        ev = m.evaluate(450.0, kt * 0.514444, 0.0, 0.0, 0.0, 0.6)
        al = a.trim_alpha_for_CL(ev["cl"])
        c = a.coeffs(al)
        rel = abs((c["CL"] / c["CD"]) / ev["ld"] - 1.0)
        worst = max(worst, rel)
    assert worst < 0.06, "L/D disagrees with the calibrated model by %.1f%%" \
        % (100 * worst)


def test_caveats_are_carried():
    a = _table()
    text = " ".join(a.caveats).lower()
    for must in ("lifting surfaces only", "no stall", "fixed-wake"):
        assert must in text, must


# --------------------------------------------------------------------------
# SixDOF
# --------------------------------------------------------------------------

# The weight-and-balance full-load CG (ramsim.vehicle.mass, battery in the
# wing): 0.198 MAC aft of 25% MAC at MTOW. The table's own uniform-density
# CG (0.40 MAC aft) is now BEHIND the body-corrected neutral point, so it is
# no longer a flyable default for these tests.
WB_FULL_CG_FRAC = 0.198


def _model6():
    from ramsim.vehicle.sixdof import SixDOF
    a = _table()
    return SixDOF(a, mass_kg=2404.0, x_cg_aft_of_ref_m=WB_FULL_CG_FRAC * a.c)


def test_moments_are_transferred_to_the_cg():
    """The table's moments are about 25% MAC. Rigid-body dynamics can only
    be written about the CG, and on this aircraft the CG is 0.40 MAC aft --
    the difference between a 0.55 and a 0.15 static margin."""
    m = _model6()
    assert m.dx_cg > 0.1, "the CG is well aft of 25% MAC on this geometry"
    assert m.static_margin < m.np_aft_of_ref_mac
    assert 0.0 < m.static_margin < 0.35, \
        "static margin %.2f MAC is not a flyable aircraft" % m.static_margin


def test_trim_converges_and_stays_within_control_travel():
    """A trim that needs more than a surface can travel is not a trim. The
    aerodynamics give no signal about this -- only the physical limit does,
    which is why it is asserted rather than inspected."""
    m = _model6()
    for kt in (100, 112, 130):
        tr = m.trim(kt * 0.514444, alt_m=1524.0)
        assert tr.converged, (kt, tr.residual, tr.notes)
        assert tr.residual < 1e-3
        de = list(tr.controls.deltas.values())[0]
        assert abs(math.degrees(de)) < 25.0, \
            "%d kt needs %.0f deg of pitch control" % (kt, math.degrees(de))
        assert tr.controls.thrust > 0
        assert 0.0 < tr.alpha_deg < 14.0, tr.alpha_deg


def test_trim_alpha_falls_with_speed():
    m = _model6()
    alphas = [m.trim(kt * 0.514444).alpha_deg for kt in (100, 120, 140)]
    assert alphas[0] > alphas[1] > alphas[2], alphas


def test_modes_are_classified_and_damped():
    """Signs first: anything that should damp must damp. The spiral is
    allowed to diverge -- most aircraft's does."""
    m = _model6()
    tr = m.trim(112 * 0.514444, alt_m=1524.0)
    A, _ = m.linearize(tr)
    md = m.modes(A)
    named = md["named"]
    for want in ("short_period", "phugoid", "dutch_roll", "roll_subsidence"):
        assert want in named, "%s not identified" % want
        assert named[want]["stable"], "%s is divergent" % want
    assert named["short_period"]["wn_rad_s"] > named["phugoid"]["wn_rad_s"], \
        "the short period must be the faster longitudinal mode"
    assert named["phugoid"]["period_s"] > 10.0
    assert 0.5 < named["short_period"]["period_s"] < 10.0


def test_short_period_agrees_with_the_two_degree_of_freedom_estimate():
    """Two routes that share no code: a 12-state numerical Jacobian and the
    textbook 2-DoF approximation. They cannot agree exactly -- the
    approximation drops speed coupling -- but a large gap means one of them
    is wrong, and this caught the moment-reference bug.
    """
    m = _model6()
    v = 130 * 0.514444
    tr = m.trim(v, alt_m=1524.0)
    A, _ = m.linearize(tr)
    full = m.modes(A)["named"]["short_period"]
    approx = m.short_period_estimate(v, tr.state.alpha)
    assert approx["wn_rad_s"], approx
    assert abs(full["wn_rad_s"] / approx["wn_rad_s"] - 1.0) < 0.25
    assert full["zeta"] > 0 and approx["zeta"] > 0


def test_hover_is_refused_rather_than_answered():
    """With no dynamic pressure there is no aerodynamic force, and thrust at
    the CG makes no moment. The model must say so instead of returning a
    state derivative that looks like flight."""
    from ramsim.vehicle.sixdof import Controls, SixDOFError, State
    m = _model6()
    with pytest.raises(SixDOFError):
        m.derivative(State(u=0.0), Controls(thrust=m.m * 9.81, tilt=math.pi / 2))


def test_cg_override_moves_the_static_margin():
    """The CG comes from a uniform-density estimate, so it must be
    overridable, and everything downstream must move with it."""
    from ramsim.vehicle.sixdof import SixDOF
    a = _table()
    fwd = SixDOF(a, x_cg_aft_of_ref_m=0.05)
    aft = SixDOF(a, x_cg_aft_of_ref_m=0.30)
    assert fwd.static_margin > aft.static_margin
    assert fwd.trim(112 * 0.514444).alpha_deg == pytest.approx(
        aft.trim(112 * 0.514444).alpha_deg, abs=2.0), \
        "alpha is set by lift, so it should barely move with the CG"
    # Signed: a forward CG needs the nose held UP harder, i.e. a more
    # negative (trailing-edge-up) ruddervator. With a well-rigged tail the
    # MAGNITUDE need not grow, since trim sits near zero mid-range.
    d_fwd = list(fwd.trim(112 * 0.514444).controls.deltas.values())[0]
    d_aft = list(aft.trim(112 * 0.514444).controls.deltas.values())[0]
    assert d_fwd < d_aft, "a forward CG needs more nose-up pitch control"


# ---------------------------------------------------------------------------
# 2026-11-10: smoothing, quadratic control increments, body correction

from ramsim.vehicle.aero.table import AeroTableError, TableAero  # noqa: E402
from ramsim.vehicle.sixdof import SixDOF  # noqa: E402

needs_table = pytest.mark.skipif(
    KEY not in TableAero.available(), reason="no swept table in build/aero/")

def test_lamb_factor_limits():
    from ramsim.vehicle.aero.table import lamb_k
    assert lamb_k(1.0001) == pytest.approx(0.0, abs=0.01)    # sphere
    assert 0.80 < lamb_k(5.0) < 0.87                         # Lamb's table ~0.83
    assert lamb_k(10.0) > 0.93
    assert lamb_k(4.0) < lamb_k(6.0) < lamb_k(8.0)


@needs_table
def test_smoothed_polar_slope_is_continuous():
    """The cubic fit has no slope jumps: neighbouring local Cm_alpha values
    differ by far less than the x10 jumps the piecewise-linear polar had."""
    a = TableAero.load("jobys4evtol")
    sl = [a.derivatives(math.radians(x))["Cm_alpha"] for x in range(-2, 9)]
    assert max(abs(y - x) for x, y in zip(sl, sl[1:])) < 0.5
    assert a.fit_rms["Cm"] < 0.01 and a.fit_rms["CL"] < 0.01


@needs_table
def test_deflection_drag_follows_the_lattice_not_the_small_slope():
    """At the largest swept deflection the model's dCD matches the lattice
    solve there, where the +/-5 deg slope extrapolated would not."""
    a = TableAero.load("jobys4evtol")
    blk = a.data["by_alpha"]["4"]["controls"]["groups"]["pitch"]
    cv = blk.get("curve")
    if not cv:
        pytest.skip("table swept with one deflection only")
    i = cv["delta_deg"].index(min(cv["delta_deg"]))
    d = math.radians(cv["delta_deg"][i])
    al = math.radians(4.0)
    dcd = (a.coeffs(al, deltas={"pitch": d})["CD"] - a.coeffs(al)["CD"])
    assert dcd == pytest.approx(cv["CD"][i], abs=0.15 * abs(cv["CD"][i]) + 5e-4)
    with pytest.raises(AeroTableError):
        a.coeffs(al, deltas={"pitch": d * 1.5})


@needs_table
def test_bodies_move_the_neutral_point_forward():
    a = TableAero.load("jobys4evtol")
    b = TableAero.load("jobys4evtol", bodies=False)
    if not a.bodies["present"]:
        pytest.skip("table has no bodies block")
    assert a._cma_body > 0 and a._cnb_body < 0            # destabilising
    assert a.np_aft_of_ref_mac < b.np_aft_of_ref_mac
    shift = b.np_aft_of_ref_mac - a.np_aft_of_ref_mac
    assert 0.05 < shift < 0.35


@needs_table
def test_rigged_tail_trims_cruise_with_small_deflection():
    """The point of re-rigging: Cm at CL = 0 positive, and a mid CG trims
    112 kt with the ruddervators inside +/-8 deg."""
    from ramsim.vehicle.report import _alpha_at_cl
    a = TableAero.load("jobys4evtol")
    a0 = _alpha_at_cl(a, 0.0)
    assert a.coeffs(a0)["Cm"] > 0
    m = SixDOF(a, mass_kg=2223.0, x_cg_aft_of_ref_m=0.174 * a.c)
    tr = m.trim(112 * 0.514444, 1524.0)
    assert abs(math.degrees(tr.controls.deltas["pitch"])) < 8.0


@needs_table
def test_quasi_trim_agrees_with_sixdof():
    from ramsim.vehicle.report import quasi_trim
    a = TableAero.load("jobys4evtol")
    frac, mass = 0.17, 2300.0
    m = SixDOF(a, mass_kg=mass, x_cg_aft_of_ref_m=frac * a.c)
    V = 112 * 0.514444
    tr = m.trim(V, 1524.0)
    CL = mass * 9.80665 / (0.5 * m.rho * V * V * a.S)
    q = quasi_trim(a, CL, frac)
    assert q["alpha_deg"] == pytest.approx(tr.alpha_deg, abs=0.5)
    assert q["delta_deg"] == pytest.approx(
        math.degrees(tr.controls.deltas["pitch"]), abs=1.0)
