"""Weight and balance (ramsim.vehicle.mass) and the vehicle report."""
import json
import math
import os

import pytest

from ramsim.vehicle.mass import (AIRFRAME_FRACTIONS, NASA_6TR_E_GROUPS_LB,
                                 Loading, WeightBalance, layout_from_manifest)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh",
                        "jobys4evtol", "manifest.json")
TABLE = os.path.join(ROOT, "build", "aero", "jobys4evtol.json")
needs_data = pytest.mark.skipif(
    not (os.path.exists(MANIFEST) and os.path.exists(TABLE)),
    reason="needs the swept table and the exported mesh (both gitignored)")


def test_nasa_weight_statement_is_transcribed_consistently():
    """Table 6 rows must add up to their printed group totals, which is the
    cheapest guard against a transcription error."""
    t = NASA_6TR_E_GROUPS_LB
    structure = (t["wing_group"] + t["rotor_group"] + t["fuselage_group"]
                 + t["alighting_gear"] + t["nacelle"])
    assert structure == pytest.approx(1731.4, abs=0.05)
    propulsion = t["engine_system"] + t["battery"] + t["drive_system"]
    assert propulsion == pytest.approx(2270.8, abs=0.05)


def test_airframe_fractions_close_and_keep_the_remainders():
    assert sum(AIRFRAME_FRACTIONS.values()) == pytest.approx(1.0, abs=1e-12)
    # The partial statement's gaps are carried, not renormalised away.
    assert AIRFRAME_FRACTIONS["other_equipment"] > 0
    assert AIRFRAME_FRACTIONS["unitemised"] > 0


@pytest.fixture(scope="module")
def wb():
    with open(MANIFEST) as fh:
        man = json.load(fh)
    with open(TABLE) as fh:
        meta = json.load(fh)["meta"]
    return WeightBalance(layout_from_manifest(man, meta))


@needs_data
def test_full_load_is_at_mtow(wb):
    r = wb.evaluate(Loading(pilot=True, pax=4))
    assert r.mass_kg == pytest.approx(2404.0, abs=1.0)
    assert not r.notes


@needs_data
def test_empty_mass_is_mtow_less_design_payload(wb):
    """Empty is derived (2404 - 453), and agrees with Joby's quoted 1950 kg."""
    r = wb.evaluate(Loading(pilot=False, pax=0))
    assert r.mass_kg == pytest.approx(wb.mtow_kg - wb.design_payload_kg, abs=0.5)
    assert r.mass_kg == pytest.approx(1950.0, abs=1.5)


@needs_data
def test_pack_density_recloses_the_airframe_not_the_empty_mass(wb):
    """Within the 250-400 Wh/kg study range the empty mass is fixed; only the
    split between battery and airframe moves."""
    out = []
    for d in (250.0, 300.0, 400.0):
        w = WeightBalance(wb.layout, ref_pack_wh_per_kg=d)
        r = w.evaluate(Loading(pilot=False, pax=0))
        assert r.mass_kg == pytest.approx(w.empty_kg, abs=0.5)
        out.append((w.airframe_kg, r.by_group()["battery"]))
    assert out[0][0] < out[1][0] < out[2][0]          # airframe grows
    assert out[0][1] > out[1][1] > out[2][1]          # battery shrinks


@needs_data
def test_four_battery_packs_two_per_wing_side(wb):
    """AOPA 2023: four packs, two in each wing."""
    packs = [c for c in wb.components(Loading()) if c.group == "battery"]
    assert len(packs) == 4
    assert sum(1 for c in packs if c.pos[1] > 0) == 2
    assert sum(1 for c in packs if c.pos[1] < 0) == 2
    L = wb.layout
    for c in packs:
        # outboard of the fuselage side, inboard of the wingtip
        assert L.fus_halfwidth < abs(c.pos[1]) < 0.5 * L.wing_span
    assert sum(c.mass_kg for c in packs) == pytest.approx(
        1000 * 198.0 / wb.ref_pack_wh_per_kg)


@needs_data
def test_loading_moves_the_cg_toward_what_was_loaded(wb):
    base = wb.evaluate(Loading(pilot=True, pax=0))
    cargo = wb.evaluate(Loading(pilot=True, pax=0, cargo_kg=150.0))
    stn = wb.layout.at(wb.layout.cargo_frac)
    assert abs(cargo.cg_m[0] - stn) < abs(base.cg_m[0] - stn)
    assert cargo.mass_kg - base.mass_kg == pytest.approx(150.0)


@needs_data
def test_over_mtow_is_reported_not_hidden(wb):
    r = wb.evaluate(Loading(pilot=True, pax=4, cargo_kg=100.0))
    assert any("MTOW" in n for n in r.notes)


@needs_data
def test_inertia_is_physical(wb):
    r = wb.evaluate(Loading())
    I = r.inertia_body
    for k in ("Ixx", "Iyy", "Izz"):
        assert I[k] > 0
    # triangle inequalities for any real mass distribution
    assert I["Ixx"] + I["Iyy"] >= I["Izz"]
    assert I["Iyy"] + I["Izz"] >= I["Ixx"]
    assert I["Izz"] + I["Ixx"] >= I["Iyy"]
    # symmetric loading: no Ixy / Iyz
    assert abs(I["Ixy"]) < 1e-6 and abs(I["Iyz"]) < 1e-6
    # wingtip motors make roll inertia a real fraction of yaw
    assert 0.5 < I["Ixx"] / I["Izz"] < 1.0


@needs_data
def test_hover_split_balances_force_and_moment(wb):
    r = wb.evaluate(Loading())
    h = r.hover
    W = r.mass_kg * 9.80665
    F = sum(t * n for t, n in zip(h["thrust_per_rotor_n"], h["n_per_station"]))
    M = sum(t * n * (x - r.cg_m[0]) for t, n, x in
            zip(h["thrust_per_rotor_n"], h["n_per_station"], h["stations_x"]))
    assert F == pytest.approx(W, rel=1e-9)
    assert abs(M) < 1e-6 * W
    lo, hi = h["cg_range_x"]
    assert lo < r.cg_m[0] < hi and h["feasible"]


@needs_data
def test_feeds_sixdof(wb):
    from ramsim.vehicle.sixdof import SixDOF
    from ramsim.vehicle.aero.table import TableAero
    r = wb.evaluate(Loading())
    m = SixDOF(TableAero.load("jobys4evtol"), **r.sixdof_kwargs())
    assert m.m == pytest.approx(r.mass_kg)
    assert m.static_margin == pytest.approx(
        m.aero.np_aft_of_ref_mac - r.cg_frac_mac)
    assert m.static_margin > 0


@needs_data
def test_report_grades_every_check_against_a_reference():
    from ramsim.vehicle.report import build_report
    with open(MANIFEST) as fh:
        rep = build_report("jobys4evtol", json.load(fh), cal_model=None)
    ids = {c["id"] for c in rep["checks"]}
    for must in ("cla", "cm0", "de", "closure", "sp_mono", "fq_dr_zeta",
                 "fq_sp_zeta", "fq_roll_tau", "sm_on", "Cn_r_on"):
        assert must in ids
    for c in rep["checks"]:
        assert c["grade"] in ("ok", "flag", "fail")
        assert c["ref"] and c["why"]
    assert set(rep["trim"]) == {l["label"] for l in rep["mass"]["loadings"]}
    env = rep["envelope"]
    assert env["fwd_frac"] is None or env["fwd_frac"] < env["aft_frac"]
    # the local-slope aft limit can only be tighter than the mean-slope one
    assert env["aft_frac"] <= env["aft_frac_mean_slope"] + 1e-9
    for l in rep["mass"]["loadings"]:
        assert l["cg_frac_mac"] < env["aft_frac_mean_slope"], l["label"]
    # power on: the rotors move the aft limit forward of the power-off one
    assert env["power_on"]["aft_frac"] < env["aft_frac_power_off"]
    walk = [s["np"] for s in rep["rotor"]["np_walk"]]
    assert walk[0] > walk[1]                 # bodies move it forward
    assert walk[3] < walk[2]                 # so do the rotors
    assert len(rep["rotor"]["hover"]["per_rotor"]) == 6
    assert rep["eom"]["A"] and len(rep["eom"]["A"]) == 12
