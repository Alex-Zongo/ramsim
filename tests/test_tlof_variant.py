"""
TLOF departure variant (ramsim.tlof_variant): rules D1, D2, A1, A2.
The default model is covered by test_fato_accounting.py; these tests check the
variant keeps the FATO invariants and adds TLOF use correctly.
"""
from __future__ import annotations

import collections

import pytest


@pytest.fixture(scope="module", params=["tn_vhatt", "tn_vhatt_routed"])
def sim(request):
    from ramsim.build_models import build_joby
    from ramsim.deconfliction import RationBySchedule, RightOfWayMVP
    from ramsim.network_sim import SimParams, build_schedule, set_operational_altitude
    from ramsim.networks import load_network
    from ramsim.tlof_variant import TlofNetworkSim
    m = set_operational_altitude(build_joby())
    net = load_network(request.param)
    sched = build_schedule(rate_per_hr=130, hours=1.5, max_leg_km=1e9, net=net,
                           seed=5, routed=bool(net.routes))
    s = TlofNetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1,
                       net=load_network(request.param), strategic=RationBySchedule(),
                       tactical=RightOfWayMVP())
    s.run(list(sched), 2.5 * 3600.0)
    return s


def test_departures_reserve_no_fato(sim):
    """D2: no FATO reservation of kind 'dep'; one TLOF booking per take-off."""
    assert not [r for r in sim.fato_history if r["kind"] == "dep"]
    took = sum(1 for f in sim.flights if f.t_dep_actual is not None)
    assert sum(1 for r in sim.tlof_history if r["kind"] == "dep") == took > 0


def test_arrivals_keep_the_fato_lifecycle(sim):
    """A1: arrivals reserve FATOs as in the default; no ordinary overlap."""
    assert sim.n_fato_ordinary_overlap == 0
    landed = sum(1 for f in sim.flights if f.t_arr is not None)
    assert sum(1 for r in sim.fato_history if r["kind"] == "arr") >= landed > 0
    assert sum(1 for r in sim.tlof_history if r["kind"] == "arr") == landed


def test_tlof_capacity_respected_except_counted_overlaps(sim):
    """At no time are more TLOFs in use than exist, apart from counted overlaps."""
    n = {c: int(nd.ops.n_tlof) for c, nd in sim.nodes.items()}
    by_node = collections.defaultdict(list)
    for r in sim.tlof_history:
        by_node[r["node"]].append(r)
    for code, recs in by_node.items():
        events = sorted([(r["start"], 1) for r in recs] + [(r["end"], -1) for r in recs])
        live, peak = 0, 0
        for _, d in events:
            live += d
            peak = max(peak, live)
        assert peak <= n[code] + sum(1 for r in recs if r["overlap"])
    assert sim.n_tlof_overlap == sum(1 for r in sim.tlof_history if r["overlap"])


def test_default_model_unchanged():
    """The variant is a subclass; the default class still books departure FATOs."""
    from ramsim.network_sim import NetworkSim
    from ramsim.tlof_variant import TlofNetworkSim
    assert TlofNetworkSim is not NetworkSim and issubclass(TlofNetworkSim, NetworkSim)
    assert NetworkSim._reserve_fato is not TlofNetworkSim._reserve_fato
