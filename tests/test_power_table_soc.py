"""The power tables are evaluated at one reference SoC (2026-12-04).

Each aircraft's SoC falls as it flies, but the battery losses in the tables
are those at PowerTable.SOC_REF. These tests pin the size of that
approximation, as stated in the paper (Section III.A): over SoC 0.1-1.0 the
drawn power differs from the table by at most 0.9% in hover and transition,
0.4% in wing-borne flight and holding, and no tabulated condition reaches
the power or thrust limit. They also pin why the steady climb has no SoC
derate: it is not power-limited at any SoC in that range.
"""
import math

import pytest

from ramsim.build_models import build_joby
from ramsim.network_sim import PowerTable, set_operational_altitude

SOCS = (1.0, 0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1)


@pytest.fixture(scope="module")
def setup():
    m = set_operational_altitude(build_joby())
    return m, PowerTable(m)


def _cases(m, pt):
    ac = m.ac
    g_cl = math.asin(min(ac.roc_wing / ac.v_climb, 0.5))
    g_de = -math.asin(min(ac.rod_wing / ac.v_descent, 0.5))
    rotor, wing = [], []
    for h in pt.alts:
        hh = max(h, 1.0)
        for v in pt.vs:
            for b in pt.bs:
                (rotor if v < 0.45 * ac.v_cruise else wing).append(
                    (hh, v, 0.0, 0.0, 0.0, b))
        wing += [(hh, pt.v_loiter, 0.0, 0.0, 0.0, b) for b in pt.bs]
        wing += [(hh, ac.v_climb, g_cl, 0.0, ac.roc_wing, 0.0),
                 (hh, ac.v_descent, g_de, 0.0, -ac.rod_wing, 0.0)]
        rotor += [(hh, 0.0, 0.0, 0.0, w, 0.0)
                  for w in (0.0, ac.roc_vertical, -ac.rod_vertical)]
    return {"rotor-borne": rotor, "wing-borne": wing}


@pytest.mark.parametrize("group,bound", [("rotor-borne", 0.009),
                                         ("wing-borne", 0.004)])
def test_reference_soc_error_and_no_saturation(setup, group, bound):
    m, pt = setup
    worst = 0.0
    for h, v, g, a, w, b in _cases(m, pt)[group]:
        p0 = m.evaluate(h, v, g, a, w, PowerTable.SOC_REF, bank=b)["p_drawn"]
        for s in SOCS:
            r = m.evaluate(h, v, g, a, w, s, bank=b)
            assert not (r["power_saturated"] or r["thrust_saturated"]), (h, v, w, b, s)
            worst = max(worst, abs(r["p_drawn"] / p0 - 1.0))
    assert worst <= bound, f"{group}: {100 * worst:.2f}% > {100 * bound:.1f}%"


def test_tables_use_the_reference_soc(setup):
    m, pt = setup
    ac = m.ac
    assert pt.p_hover_a[0] == pytest.approx(
        m.evaluate(1.0, 0.0, 0.0, 0, 0, PowerTable.SOC_REF)["p_drawn"])
    k = len(pt.alts) // 2
    i = len(pt.vs) - 5
    assert pt.P[k, i, 0] == pytest.approx(
        m.evaluate(max(pt.alts[k], 1.0), pt.vs[i], 0, 0, 0,
                   PowerTable.SOC_REF)["p_drawn"])


def test_steady_climb_is_not_power_limited_at_any_soc(setup):
    """Why NetworkSim applies no SoC derate to the steady climb."""
    m, pt = setup
    ac = m.ac
    assert (pt.roc_climb_av >= ac.roc_wing - 1e-9).all()
    for h in pt.alts:
        for v in pt.vs_climb:
            g = math.asin(min(ac.roc_wing / v, 0.99))
            for s in SOCS:
                r = m.evaluate(max(h, 1.0), float(v), g, 0.0, ac.roc_wing, s)
                assert not (r["power_saturated"] or r["thrust_saturated"]), (h, v, s)


def test_transition_climb_table_is_conservative_at_departure_charge(setup):
    """The climb-out table is solved at the power limit at CLIMB_SOC_REF (0.5).
    A departing aircraft (SoC ~0.9) has more power, so the table's rate is
    achievable: no cell limited at 0.9 is unlimited at the reference."""
    m, pt = setup
    ac = m.ac

    def limited(h, v, s):
        vv = max(v, 0.3)
        g = math.asin(min(ac.roc_wing / vv, 0.99))
        r = m.evaluate(max(h, 1.0), vv, g, ac.accel_transition, ac.roc_wing, s)
        return r["power_saturated"] or r["thrust_saturated"]

    for h in pt.alts:
        for v in pt.vs_trans:
            if limited(h, v, 0.9):
                assert limited(h, v, PowerTable.CLIMB_SOC_REF), (h, v)
