"""
Shorter departure FATO slot (ramsim.dep_slot_variant): rules S1, S2.
"""
from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def sim():
    from ramsim.build_models import build_joby
    from ramsim.deconfliction import RationBySchedule, RightOfWayMVP
    from ramsim.dep_slot_variant import make_dep_slot_sim
    from ramsim.network_sim import SimParams, build_schedule, set_operational_altitude
    from ramsim.networks import load_network
    m = set_operational_altitude(build_joby())
    net = load_network("tn_vhatt")
    sched = build_schedule(rate_per_hr=130, hours=1.5, max_leg_km=1e9, net=net, seed=5)
    Sim = make_dep_slot_sim(60.0)
    s = Sim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=load_network("tn_vhatt"),
            strategic=RationBySchedule(), tactical=RightOfWayMVP())
    s.run(list(sched), 2.5 * 3600.0)
    return s


def test_departures_hold_the_fato_for_the_short_slot(sim):
    deps = [r for r in sim.fato_history if r["kind"] == "dep"]
    assert deps and all(abs((r["end"] - r["start"]) - 60.0) < 1e-6 for r in deps)
    assert not any(r["overlap"] for r in deps)          # S1: released onto a free pad


def test_arrivals_unchanged(sim):
    arr = [r for r in sim.fato_history if r["kind"] == "arr" and r["end"] is not None]
    assert arr and sim.n_fato_ordinary_overlap == 0
    assert sim.summary()["variant"] == "dep_slot_60s"
