"""
FATO reservation lifecycle and served classification.

Two bugs these tests pin down (found 2026-11-30):

1. FATO pads were not owned. Touchdown booked the earliest-free pad instead of
   the one its approach reserved, so one arrival held both pads and a booking
   could overwrite another aircraft's reservation; the end of every turnaround
   also booked a pad for a departure that never flew.
2. A flight that reached its reserve en route and was cleared straight in to its
   OWN destination was reported as "landed at an alternate", outside demand
   served and outside every arrival-reserve statistic.

The lifecycle rules R1-R5 are documented in NetworkSim._fato_pads and
docs/ASSUMPTIONS.md ("FATO reservation lifecycle").
"""
from __future__ import annotations

import collections
import copy
import math

import pytest


CASES = {
    # id: (network, strategic, energy_aware_tactical, arrival_priority)
    "ptp-cdrbs": ("tn_vhatt", "rbs", True, "endurance"),
    "struct-cdrbs": ("tn_vhatt_routed", "rbs", True, "endurance"),
    "ptp-sdr": ("tn_vhatt", "terminal", True, "endurance"),
    "struct-sdr": ("tn_vhatt_routed", "terminal", True, "endurance"),
    "ptp-ier": ("tn_vhatt", "scm2", True, "endurance"),
    "struct-ier": ("tn_vhatt_routed", "scm2", True, "endurance"),
    # the three non-default ablation configurations (CD-RBS)
    "ptp-blind-seq": ("tn_vhatt", "rbs", True, "fifo"),
    "ptp-blind-tac": ("tn_vhatt", "rbs", False, "endurance"),
    "ptp-blind": ("tn_vhatt", "rbs", False, "fifo"),
}


def _run(network="tn_vhatt", strategic="rbs", gate=True, prio="endurance",
         rate=130.0, hours=1.5, seed=5):
    from ramsim.build_models import build_joby
    from ramsim.deconfliction import (RationBySchedule, RightOfWayMVP,
                                      VertiportCapacityAwareStrategic,
                                      MeteringFixCapacityAwareStrategic)
    from ramsim.fleet import AnticipatoryDispatcher
    from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                                    set_operational_altitude)
    from ramsim.networks import load_network

    foreign_edits = []           # touchdowns that changed someone else's record

    class Audited(NetworkSim):
        def _close_fato(self, f, node, at_touchdown):
            others = [(id(r), copy.copy(r)) for r in self.fato_history
                      if r is not f.fato_rec]
            super()._close_fato(f, node, at_touchdown)
            by_id = {id(r): r for r in self.fato_history}
            for k, old in others:
                if by_id[k] != old:
                    foreign_edits.append((f.fid, old, by_id[k]))

    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=rate, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90), net=net,
                           seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    S = {"rbs": RationBySchedule, "terminal": VertiportCapacityAwareStrategic,
         "scm2": MeteringFixCapacityAwareStrategic}
    sp = SimParams(dt=4.0, record_tracks=False, energy_aware_tactical=gate,
                   arrival_priority=prio)
    sim = Audited(m, sp, seed=1, net=load_network(network), strategic=S[strategic](),
                  tactical=RightOfWayMVP(), dispatcher=AnticipatoryDispatcher())
    sim.run(list(sched), (hours + 1.0) * 3600.0)
    return sim, foreign_edits


_CACHE = {}


@pytest.fixture(params=sorted(CASES), scope="module")
def run(request):
    if request.param not in _CACHE:
        _CACHE[request.param] = _run(*CASES[request.param])
    return _CACHE[request.param]


def _end(r):
    return math.inf if r["end"] is None else r["end"]


def test_reservations_are_one_per_movement(run):
    """R1/R2: one reservation per takeoff and per approach start; leaving a
    gate and touching down book nothing."""
    sim, _ = run
    kinds = collections.Counter(r["kind"] for r in sim.fato_history)
    assert set(kinds) <= {"dep", "arr"}
    assert kinds["dep"] == sum(1 for f in sim.flights if f.t_dep_actual is not None)
    landed = sum(1 for f in sim.flights if f.t_arr is not None)
    assert kinds["arr"] >= landed > 0


def test_ordinary_reservations_never_overlap(run):
    """No two reservations overlap on a pad unless one is a priority arrival."""
    sim, _ = run
    assert sim.n_fato_ordinary_overlap == 0
    pads = collections.defaultdict(list)
    for r in sim.fato_history:
        pads[(r["node"], r["pad"])].append(r)
    for recs in pads.values():
        recs.sort(key=lambda r: r["start"])
        for a, b in zip(recs, recs[1:]):
            if not (a["priority"] or b["priority"]):
                assert b["start"] >= _end(a), (a, b)


def test_touchdown_changes_only_its_own_reservation(run):
    """R3: touchdown never reads or writes another aircraft's reservation."""
    _, foreign = run
    assert not foreign, foreign[:3]


def test_touchdown_releases_one_slot_after_touchdown(run):
    """R3: an arrival's pad is released exactly one slot after its touchdown."""
    sim, _ = run
    slot = sim._fato_slot(next(iter(sim.nodes.values())))
    t_arr = {f.fid: f.t_arr for f in sim.flights if f.t_arr is not None}
    n = 0
    for r in sim.fato_history:
        if r["kind"] == "arr" and r["fid"] in t_arr:
            assert r["end"] == pytest.approx(t_arr[r["fid"]] + slot)
            n += 1
        if r["kind"] == "dep":
            assert r["end"] == pytest.approx(r["start"] + slot)
    assert n > 0


def test_priority_overlap_follows_rule(run):
    """R4: only priority arrivals may meet a reserved pad, and every such case
    is counted."""
    sim, _ = run
    ov = [r for r in sim.fato_history if r["overlap"]]
    assert all(r["priority"] and r["kind"] == "arr" for r in ov)
    assert sim.n_fato_priority_overlap == len(ov)


def test_no_reservation_left_open_by_a_removed_flight(run):
    """R5: an aircraft removed on approach releases its pad."""
    sim, _ = run
    gone = {f.fid for f in sim.flights if f.t_arr is None}
    from ramsim.network_sim import Phase
    on_appr = {f.fid for f in sim.flights if f.phase is Phase.APPROACH}
    for r in sim.fato_history:
        if r["kind"] == "arr" and r["end"] is None:
            assert r["fid"] in on_appr and r["fid"] in gone


def test_served_means_landed_at_requested_destination(run):
    sim, _ = run
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    served = dem[dem.status == "served"]
    alt = dem[dem.status == "recovered_alt"]
    assert (served.landed_at == served.requested_dest).all()
    assert (alt.landed_at != alt.requested_dest).all()
    assert sim.summary()["n_done"] == len(served)
    rp = dem[dem.reserve_priority & dem.landed_at.notna()]
    assert (rp[rp.landed_at == rp.requested_dest].status == "served").all()


def test_reserve_priority_to_own_destination_is_served():
    """Unit check of the classification, independent of whether a short run
    happens to produce a reserve-priority arrival."""
    from ramsim.network_sim import Flight, NetworkSim, Phase
    f = Flight(fid=1, origin="A", dest="B", dep_time=0.0, soc=0.9)
    f.dest0, f.t_arr, f.phase = "B", 100.0, Phase.GROUND
    f.diverting, f.reserve_priority = True, True
    assert NetworkSim._landed_at_requested(f)
    g = Flight(fid=2, origin="A", dest="C", dep_time=0.0, soc=0.9)
    g.dest0, g.t_arr, g.phase, g.diverting = "B", 100.0, Phase.GROUND, True
    assert not NetworkSim._landed_at_requested(g)


def test_schedule_uses_measured_leg_energy():
    """With a leg-energy table, only pairs whose measured need fits in 90% SoC
    are demanded, and every flight departs with at least that need."""
    from ramsim.network_sim import build_schedule, load_leg_energy, LEG_PLAN_MARGIN
    from ramsim.networks import load_network
    for key in ("tn_vhatt", "tn_vhatt_routed"):
        net = load_network(key)
        tab = load_leg_energy(net)
        assert tab is not None, f"missing leg-energy table for {key}"
        sched = build_schedule(rate_per_hr=130, hours=2, max_leg_km=1e9, net=net,
                               seed=5, routed=bool(net.routes))
        res = tab["reserve_soc"]
        for _, o, d, soc0 in sched:
            e = tab["soc"][(o, d)]
            assert res + e <= 0.90
            assert soc0 >= min(0.99, res + e + LEG_PLAN_MARGIN) - 1e-12
