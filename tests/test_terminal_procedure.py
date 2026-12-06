"""Terminal procedure (branch terminal-procedures, 2026-12-04, v2: slotted hold).

SimParams.terminal_procedure gives each vertiport an IAF and one final
approach course, and one racetrack beside final beyond the IAF carrying slots
that move round it at holding speed, 1.5 lateral minima apart. Arrivals leave
their route 16 km out, are given a free slot and speed-metered to meet it at
one of two gates (A: start of the inbound leg; O: start of the outbound leg),
hold in the slot, and leave only from the inbound leg (the exit window, which
points at the pad) when cleared, descending to the IAF at 160 m. A second
level (437 m) is overflow; its holders step down into the slot below as it
frees. Departures leave perpendicular to final away from the pattern, stay
under 163 m to 4 km, and turn on course once it clears the pattern and final.
The approach and the departure interlock are spaced in time. These tests pin
the invariants; the baseline (flag off) is pinned by the golden KPIs.
"""
import math

import pytest

from ramsim.build_models import build_joby
from ramsim.network_sim import (NetworkSim, Phase, SimParams, build_schedule,
                                set_operational_altitude)
from ramsim.networks import load_network


def _sim(key, proc=True, **kw):
    m = set_operational_altitude(build_joby())
    return NetworkSim(m, SimParams(dt=4.0, record_tracks=False,
                                   terminal_procedure=proc),
                      seed=1, net=load_network(key), **kw)


def _watch_exits(sim):
    """Record where every approach starts."""
    starts = []
    orig = sim._begin_approach

    def begin(f, node):
        starts.append((f.fid, node.code, f.x, f.y, f.z))
        return orig(f, node)
    sim._begin_approach = begin
    return starts


def _on_exit_window(sim, code, x, y):
    """Is (x, y) on the inbound leg of code's pattern (the exit window)?"""
    node = sim.nodes[code]
    c = sim._carousel(node)
    u, w = sim._uw(node, x, y)
    return abs(w - c["Win"]) < 1.0 and c["Ux"] - 1.0 <= u <= c["Ux"] + c["Lg"] + 1.0


@pytest.mark.parametrize("key,o,d", [("tn_vhatt", "THA", "MBT"),
                                     ("tn_vhatt", "MBT", "THA"),
                                     ("tn_vhatt", "GKT", "DKX"),
                                     ("tn_vhatt_routed", "MQY", "THA"),
                                     ("tn_vhatt_routed", "THA", "CHA")])
def test_single_leg_holds_less_than_a_lap_and_leaves_from_the_exit_window(key, o, d):
    base = _sim(key, proc=False)
    base.run([(0.0, o, d, 0.99)], 3 * 3600.0)
    sim = _sim(key)
    starts = _watch_exits(sim)
    cap = sim.sp.hold_alt_agl_m - sim.sp.sep_vertical_m
    on = sim.nodes[o]
    worst = [0.0]
    step = sim._step

    def watch():
        step()
        f = sim.flights[0]
        if f.phase in (Phase.CLIMB, Phase.CRUISE) and \
                math.hypot(f.x - on.x, f.y - on.y) < sim.sp.iaf_dist_m and \
                f.t_dep_actual is not None and not f.dep_capfree:
            worst[0] = max(worst[0], f.z)
    sim._step = watch
    sim.run([(0.0, o, d, 0.99)], 3 * 3600.0)
    f, fb = sim.flights[0], base.flights[0]
    assert f.t_arr is not None and f.dest == d
    # alone, it never needs more than the pattern from its gate to the exit
    c = sim._carousel(sim.nodes[d])
    assert f.hold_time <= c["Pl"] / sim.hold_v + 2 * sim.sp.dt
    assert (f.t_arr - f.t_dep_actual) < (fb.t_arr - fb.t_dep_actual) + 12 * 60
    assert worst[0] <= cap + 1.0
    # left the pattern at the exit, at the holding level
    (fid, code, x, y, z), = starts
    assert _on_exit_window(sim, d, x, y) and abs(z - sim.sp.hold_alt_agl_m) < 1.0
    assert sim.slot_miss and max(sim.slot_miss) < 60.0


def test_pattern_is_beside_final_and_slots_are_separated():
    sim = _sim("tn_vhatt")
    for node in sim.nodes.values():
        c = sim._carousel(node)
        n = 600
        for k in range(n):
            x, y, _, _ = sim._cpose(node, c["Pl"] * k / n)
            u, w = sim._uw(node, x, y)
            assert w >= c["Win"] - 1.0                 # off final, pattern side
            assert u >= sim.sp.iaf_dist_m - 1.0        # never inside the IAF
        # slots on one level stay a lateral minimum apart all the way round
        for t in range(0, int(c["Pl"] / sim.hold_v), 3):
            pts = [sim._cpose(node, sim._slot_s(node, k, t))[:2] for k in range(c["N"])]
            dmin = min(math.hypot(a[0] - b[0], a[1] - b[1])
                       for i, a in enumerate(pts) for b in pts[i + 1:])
            assert dmin >= sim.sp.sep_lateral_m


@pytest.fixture(scope="module")
def busy():
    """CD-RBS at 130 flights/h for 2 h: holding, the overflow level and
    priority arrivals all happen."""
    m = set_operational_altitude(build_joby())
    net = load_network("tn_vhatt")
    sched = build_schedule(rate_per_hr=130.0, hours=2.0,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=5, routed=False)
    if isinstance(sched, tuple):
        sched = sched[0]
    from ramsim.deconfliction import RationBySchedule, RightOfWayMVP
    from ramsim.fleet import AnticipatoryDispatcher
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False,
                                  terminal_procedure=True, gate_nearest_slot=True),
                     seed=1, net=load_network("tn_vhatt"),
                     strategic=RationBySchedule(), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    starts = _watch_exits(sim)
    worst = {"same_level": math.inf}
    step = sim._step

    def watch():
        step()
        for node in sim.nodes.values():
            hs = [f for f in sim.flights if f.phase is Phase.TMA_HOLD
                  and f.dest == node.code]
            for i, a in enumerate(hs):
                for b in hs[i + 1:]:
                    if abs(a.z - b.z) < sim.sp.sep_vertical_m:
                        worst["same_level"] = min(worst["same_level"],
                                                  math.hypot(a.x - b.x, a.y - b.y))
    sim._step = watch
    r = sim.run(list(sched), 3 * 3600.0)
    return sim, (r if isinstance(r, dict) else vars(r)), starts, worst


def test_no_fato_double_booking_and_priority_waits(busy):
    sim, r, _, _ = busy
    pri = [e for e in sim.events if e["kind"] in ("priority_wait", "hold_exhausted")]
    assert pri, "the scenario must exercise priority arrivals"
    assert r["n_fato_ordinary_overlap"] == 0
    assert r["n_fato_priority_overlap"] == 0


def test_holders_are_separated_and_every_approach_starts_at_the_exit(busy):
    sim, r, starts, worst = busy
    assert worst["same_level"] >= sim.sp.sep_lateral_m
    assert starts
    for fid, code, x, y, z in starts:
        assert _on_exit_window(sim, code, x, y), (fid, code)
    # metered joins meet their slot (p95 well inside 60 m); a join whose slot
    # was re-planned at the gate takes the nearest free slot, so no join is
    # ever more than half a slot spacing off (no slot_miss event)
    assert r["n_slot_miss"] == 0 and r["slot_miss_p95_m"] < 60.0
    fixed = {"tma_hold", "approach"}
    both = [e for e in sim.events if e["kind"] == "intrusion"
            and e["phase_a"] in fixed and e["phase_b"] in fixed]
    assert not both
