"""
fleet.py
========
Pluggable fleet-dispatch policies for `network_sim` -- the third algorithm seam,
alongside strategic and tactical deconfliction.

A dispatcher owns two decisions for a FINITE fleet of airframes:

  initial_allocation(schedule) -> {vertiport_code: n_airframes}
      How to distribute the fleet across vertiports at t = 0.

  reposition() -> [(origin, dest), ...]
      Which idle airframes to fly empty ("deadhead") to rebalance the fleet.
      Called by the sim on a fixed cadence; return the legs to launch this cycle.

The sim owns geometry, resources, and executing the returned moves; the policy
only decides. Swap it via NetworkSim(..., dispatcher=...). Phases are referenced
by their string values to avoid importing the sim (which imports this module).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Tuple

_AIRBORNE = ("climb", "cruise", "descent", "tma_hold", "approach")


def _largest_remainder(weights: Dict[str, float], n_fleet: int,
                       all_codes) -> Dict[str, int]:
    """Apportion `n_fleet` across codes in proportion to weights (largest
    remainder), guaranteeing the total is exactly n_fleet."""
    alloc = {code: 0 for code in all_codes}
    total = sum(max(w, 0.0) for w in weights.values())
    if total <= 0 or n_fleet == 0:
        return alloc
    rema, assigned = [], 0
    for code, w in weights.items():
        q = n_fleet * max(w, 0.0) / total
        base = int(q)
        alloc[code] = base
        assigned += base
        rema.append((q - base, code))
    for _frac, code in sorted(rema, reverse=True)[:max(0, n_fleet - assigned)]:
        alloc[code] += 1
    return alloc


def demand_proportional(sim, schedule, n_fleet: int) -> Dict[str, int]:
    """Airframes ~ number of departures each vertiport originates."""
    counts = Counter(o for (_td, o, _d, _s) in schedule)
    return _largest_remainder({c: counts.get(c, 0) for c in sim.nodes},
                              n_fleet, sim.nodes)


def uniform_alloc(sim, schedule, n_fleet: int) -> Dict[str, int]:
    """Equal spread across all vertiports (imbalance-agnostic baseline)."""
    return _largest_remainder({c: 1.0 for c in sim.nodes}, n_fleet, sim.nodes)


def netflow_alloc(sim, schedule, n_fleet: int) -> Dict[str, int]:
    """Airframes biased toward NET-SENDER vertiports (departures > arrivals), which
    are the ones that would otherwise starve first -- a demand-anticipating spread.
    A small share of the raw departure count is kept so every origin gets seeded."""
    out = Counter(o for (_td, o, _d, _s) in schedule)
    inn = Counter(d for (_td, _o, d, _s) in schedule)
    w = {c: max(out.get(c, 0) - inn.get(c, 0), 0.0) + 0.25 * out.get(c, 0)
         for c in sim.nodes}
    return _largest_remainder(w, n_fleet, sim.nodes)


ALLOCATIONS = {"proportional": demand_proportional,
               "uniform": uniform_alloc, "netflow": netflow_alloc}


class FleetDispatcher:
    """Base dispatcher: no repositioning, initial spread by `allocation` policy
    (proportional | uniform | netflow -- see ALLOCATIONS)."""
    name = "static"

    def __init__(self, allocation: str = "proportional"):
        self.allocation = allocation

    def bind(self, sim) -> None:
        self.sim = sim

    def initial_allocation(self, schedule) -> Dict[str, int]:
        return ALLOCATIONS[self.allocation](self.sim, schedule,
                                            int(self.sim.sp.fleet_size))

    def reposition(self) -> List[Tuple[str, str]]:
        return []


# `StaticDispatcher` is the readable name for the no-repositioning base policy.
StaticDispatcher = FleetDispatcher


class AnticipatoryDispatcher(FleetDispatcher):
    """Anticipatory empty repositioning with guards so it helps under imbalance
    and does NOT add overhead under saturation.

    Each cycle it estimates, per vertiport:
      demand   -- pending departures within `horizon_s`
      inbound  -- airframes already flying to it (available after turnaround)
      need     -- demand - (idle + inbound)          (unmet, not already covered)
      surplus  -- idle - demand, kept above a buffer  (`surplus_margin`)
    then moves surplus airframes to the neediest reachable vertiports.

    Four guards keep it from hurting a fleet-bound network:
      * system-idle floor -- if almost nothing is idle network-wide, do nothing;
      * source buffer -- never strip an airframe a vertiport will itself need;
      * inbound credit -- don't send to a node that already has airframes coming;
      * destination room -- don't send into a terminal with no gate space.
    """
    name = "anticipatory"

    def __init__(self, horizon_s: float = 900.0, max_per_cycle: int = 3,
                 surplus_margin: int = 1, min_system_idle: int = 2,
                 allocation: str = "proportional"):
        super().__init__(allocation)
        self.horizon_s = horizon_s
        self.max_per_cycle = max_per_cycle
        self.surplus_margin = surplus_margin
        self.min_system_idle = min_system_idle

    def reposition(self) -> List[Tuple[str, str]]:
        sim = self.sim
        nodes = sim.nodes
        if sum(n.available_aircraft for n in nodes.values()) < self.min_system_idle:
            return []                                # saturation guard: no slack

        demand = {c: 0 for c in nodes}
        inbound = {c: 0 for c in nodes}
        committed = {c: 0 for c in nodes}
        for f in sim.flights:
            ph = f.phase.value
            if ph == "scheduled" and not f.is_reposition and f.dep_time <= sim.t + self.horizon_s:
                demand[f.origin] += 1
            elif ph in _AIRBORNE:
                inbound[f.dest] += 1
                if ph in ("descent", "tma_hold", "approach"):
                    committed[f.dest] += 1

        need, surplus = {}, {}
        for c, n in nodes.items():
            avail = n.available_aircraft
            gap = demand[c] - (avail + inbound[c])          # not already covered
            if gap > 0:
                need[c] = gap
            extra = avail - demand[c] - self.surplus_margin  # keep a buffer
            if extra > 0:
                surplus[c] = extra
        if not need or not surplus:
            return []

        max_range = sim.m.max_range_km() * 1000.0
        moves: List[Tuple[str, str]] = []
        for ncode in sorted(need, key=need.get, reverse=True):
            nn = nodes[ncode]
            if nn.gates_used + committed[ncode] >= sim.ops.n_gates:
                continue                             # destination has no room
            want = need[ncode]
            while want > 0 and len(moves) < self.max_per_cycle:
                cand = [(math.hypot(nodes[s].x - nn.x, nodes[s].y - nn.y), s)
                        for s in surplus if surplus[s] > 0 and s != ncode]
                cand = [(d, s) for d, s in cand if 0.0 < d <= max_range]
                if not cand:
                    break
                _d, scode = min(cand)
                moves.append((scode, ncode))
                surplus[scode] -= 1
                want -= 1
            if len(moves) >= self.max_per_cycle:
                break
        return moves
