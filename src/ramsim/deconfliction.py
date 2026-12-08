"""
deconfliction.py
================
Pluggable strategic and tactical deconfliction algorithms for `network_sim`.

There are two extension points, each a small class you subclass or replace. The
simulator owns geometry, energy accounting, and bookkeeping; an algorithm only
*decides*. Swap implementations by passing instances to the simulator:

    NetworkSim(model, sp, strategic=CorridorStrategic(),
                          tactical=MVPResolver())

Design contract
---------------
STRATEGIC (pre-departure). `clear(flight, t_dep)` returns whether a flight may
    depart now; `register(flight, t_dep)` records the cleared plan. The sim
    absorbs a rejection as free ground delay (the aircraft is still charging).

TACTICAL (in flight). `command(own, intruder, t_cpa, d_cpa)` returns the SIGNED
    lateral offset [m] to add to `own.offset_cmd`, or None to decline (which the
    sim logs as an unresolved loss of separation). The sim then checks the
    manoeuvre for kinematic reachability and energy admissibility before
    applying it -- so an algorithm never has to know about the battery model,
    only the conflict geometry. This is exactly the seam a learning-based
    resolver plugs into: implement `command` from state, return an offset.

Everything is stateless with respect to SoC/position except what the algorithm
chooses to remember; `bind(sim)` hands over a back-reference for parameters and
tables (separation minima, vehicle model, etc.).
"""

from __future__ import annotations

import math
from ramsim.wind import airspeed_for_ground_speed as wind_airspeed_for_gs
from typing import Optional


# ===========================================================================
# Strategic (pre-departure)
# ===========================================================================
# The holding stack is a CAPACITATED resource, not an overflow bin. It has as
# many levels as fit below the lowest cruise level, and a queue deeper than that
# puts aircraft in trail at the top level rather than conjuring new altitudes.
# Every strategic layer below therefore treats stack depth as a constraint on
# release: metering a departure costs ground time, which is cheap and recoverable,
# while an oversubscribed stack costs reserve, which is neither.
_STACKED = ("descent", "tma_hold", "approach")


def tma_depth(sim, dest: str) -> int:
    """Aircraft already committed into the arrival stack at `dest`.

    Counts from top of descent inward, not just those orbiting: an aircraft past
    its top of descent is as committed to the stack as one already in it, and
    metering on the orbiting count alone engages a descent too late to help."""
    return sum(1 for g in sim.flights
               if g.dest == dest and g.phase.value in _STACKED)


def tma_has_room(sim, dest: str, slack: float = 1.0) -> bool:
    """Whether another arrival can be released toward `dest`.

    `slack` > 1 tolerates a queue deeper than the level structure, trading
    airborne holding for throughput; 1.0 holds the stack to its levels."""
    cap = max(getattr(sim, "tma_capacity", 1), 1)
    return tma_depth(sim, dest) < cap * slack


class StrategicDeconfliction:
    """Base strategic planner. The default clears everything; subclass to add a
    real pre-departure check and (optionally) a planned-trajectory ledger."""
    name = "base"

    def bind(self, sim) -> None:
        self.sim = sim

    def clear(self, flight, t_dep: float) -> bool:
        """True if `flight` may depart at `t_dep` without a strategic conflict."""
        return True

    def register(self, flight, t_dep: float) -> None:
        """Record the cleared flight's plan so later departures see it."""
        return None


class NullStrategic(StrategicDeconfliction):
    """No strategic layer -- every departure is cleared immediately."""
    name = "none"


class CorridorStrategic(StrategicDeconfliction):
    """Corridor + flight-level 4D check.

    Rejects a departure that shares a corridor endpoint AND flight level with an
    already-planned flight inside a temporal buffer. Flight levels are assigned
    by the sim's hemispheric rule; this planner only owns the ledger and the
    time-overlap test, so the corridor policy can be iterated independently.
    """
    name = "corridor"

    def __init__(self, buffer_s: float = 90.0):
        self.buffer_s = buffer_s
        self.planned = []          # (t0, t1, origin, dest, fl)

    def clear(self, flight, t_dep: float) -> bool:
        sim = self.sim
        o, d = sim.nodes[flight.origin], sim.nodes[flight.dest]
        t1 = t_dep + math.hypot(d.x - o.x, d.y - o.y) / sim.m.ac.v_cruise
        for (p0, p1, po, pd_, pfl) in self.planned:
            if pfl != flight.fl:
                continue
            if not ({po, pd_} & {flight.origin, flight.dest}):
                continue
            if t_dep < p1 + self.buffer_s and p0 < t1 + self.buffer_s:
                return False
        return True

    def register(self, flight, t_dep: float) -> None:
        sim = self.sim
        o, d = sim.nodes[flight.origin], sim.nodes[flight.dest]
        t1 = t_dep + math.hypot(d.x - o.x, d.y - o.y) / sim.m.ac.v_cruise
        self.planned.append((t_dep, t1, flight.origin, flight.dest, flight.fl))


class VertiportCapacityAwareStrategic(StrategicDeconfliction):
    """Flow metering on TWO factors: destination-terminal space AND corridor density.

    The "hold it on the ground until there's room" policy -- a departure waits on
    the ground (free, still charging) until BOTH its destination terminal has a slot
    AND the corridor it will fly is not over-dense. This converts expensive airborne
    holding (which burns reserve and drives diversions) into cheap ground delay.

    TERMINAL SPACE. A destination's remaining parking capacity is its gate (and
      optional resident) limit minus everything already committed to it: airframes
      still turning around on the ground PLUS every airborne flight already inbound
      (climb..approach -- not just those in the terminal yet). Counting the en-route
      inbound makes this predictive rather than reactive: the meter engages before
      the destination saturates. `capacity_slack` scales the accepted headroom
      (tuned to 1.5 -- 1.0 over-meters into ground-cap diversions, 2.0 under-meters).

    CORRIDOR DENSITY (`max_enroute_per_fl`). Caps how many aircraft may share the
      flight's assigned flight level (a directional corridor under the hemispheric
      rule) at once. With the level-balancing FL assignment, per-level occupancy is
      a real corridor-load proxy: more flight levels => more corridor capacity =>
      this bites less. Set None to disable.

    A flight is only cancelled if the ground wait exceeds the sim's `max_ground_delay_s`.
    """
    name = "terminal"

    def __init__(self, capacity_slack: float = 1.5, max_enroute_per_fl: int = 6,
                 tma_slack: float = 2.0):
        self.capacity_slack = capacity_slack
        self.max_enroute_per_fl = max_enroute_per_fl
        # Gates are not the only destination resource: the arrival STACK is
        # finite too, and a vertiport with free gates can still have nowhere to
        # put another holder. Slack > 1 because some queueing is the point of a
        # stack -- 1.0 would meter until no aircraft ever waits, which throws
        # away the buffer that absorbs en-route deviation.
        self.tma_slack = tma_slack

    def bind(self, sim) -> None:
        self.sim = sim

    # every airborne phase that is committed to arrive and will need a gate
    _INBOUND = ("climb", "cruise", "descent", "tma_hold", "approach")

    def clear(self, flight, t_dep: float) -> bool:
        sim = self.sim
        node = sim.nodes[flight.dest]

        # Terminal space = gates the destination can offer minus everything already
        # committed to it: airframes still turning around on the ground, PLUS every
        # airborne flight already inbound (climb..approach -- not just those in the
        # terminal yet). Counting the en-route inbound is what makes this predictive
        # rather than reactive: a flight cleared toward a filling destination is seen
        # by the next departure's decision, so the meter engages before it saturates.
        inbound = sum(1 for g in sim.flights
                      if g.dest == flight.dest and g.phase.value in self._INBOUND)
        capacity = max(sim.ops.n_gates, 1) * self.capacity_slack
        if node.gates_used + inbound >= capacity:
            return False
        if sim.ops.max_resident_aircraft is not None:
            if node.resident + inbound >= sim.ops.max_resident_aircraft:
                return False

        # --- arrival stack depth at the destination ---
        if not tma_has_room(sim, flight.dest, self.tma_slack):
            return False

        # --- corridor density on the flight's assigned level ---
        if self.max_enroute_per_fl is not None:
            on_fl = sum(1 for g in sim.flights
                        if g.fl == flight.fl and g.phase.value in
                        ("climb", "cruise", "descent"))
            if on_fl >= self.max_enroute_per_fl:
                return False
        return True

    def register(self, flight, t_dep: float) -> None:
        return None                              # occupancy is read live from the nodes


class MeteringFixCapacityAwareStrategic(VertiportCapacityAwareStrategic):
    """SCM2: meter at corridor CROSSINGS as well as at vertiports.

    WHY. `VertiportCapacityAwareStrategic` is the paper's baseline SCM1 -- it deconflicts
    flights at vertiports only. Humphrey et al. (DASC 2025) show that adding
    deconfliction at the points where routes merge or cross is where the benefit
    actually is: on their NYC network it cut nuisance alerts from 27/43 to 1/13,
    maximum cross-track deviation from 9007 ft to 1377 ft, and maximum arrival delay
    from 481 s to 118 s, and they report that conflicts "tend to occur near
    intersections". This class is SCM1 plus that check.

    HOW. On bind() the corridor centrelines between every vertiport pair are
    intersected pairwise; each crossing gets an id, and each corridor records its
    along-track distance to it. A departure is cleared only if, at every crossing it
    will pass, its estimated time of arrival is far enough from every ETA already
    booked there. Cleared flights book their ETAs, so the reservation is predictive
    -- the same resource-scheduling idea as the paper's "clearing window".

    THE SPACING IS DERIVED, NOT ASSUMED. For two aircraft at speed v on tracks
    crossing at angle theta, passing the crossing point at times differing by D,
    minimising separation over time gives

        min_sep = v * |D| * cos(theta / 2)

    so staying outside the horizontal minimum S requires

        |D| >= S / (v * cos(theta / 2))

    That is ~11 s at a 90-degree crossing and ~8 s at a shallow 15-degree one, but it
    DIVERGES as theta -> 180. That divergence is physically correct and worth stating:
    timing alone can never separate reciprocal traffic through a common point -- only
    lateral or vertical structure can. Crossings above `max_timeable_angle_deg` are
    therefore left to the lateral corridor offset rather than met with unbounded
    ground delay.
    """
    name = "intersection"

    def __init__(self, capacity_slack: float = 1.5, max_enroute_per_fl: int = 6,
                 buffer_s: float = 5.0, max_timeable_angle_deg: float = 150.0,
                 endpoint_margin: float = 0.02):
        super().__init__(capacity_slack, max_enroute_per_fl)
        self.buffer_s = buffer_s                 # flight-technical-error allowance
        self.max_timeable_angle_deg = max_timeable_angle_deg
        self.endpoint_margin = endpoint_margin   # ignore crossings within this
        #                                          fraction of a corridor's ends --
        #                                          those are vertiport merges, which
        #                                          SCM1 already handles
        self.book: dict = {}                     # crossing id -> [(eta, fid), ...]
        self.cross: dict = {}                    # (a,b) sorted -> [(xid, d_from_a, ang)]
        self.n_crossings = 0

    # -- geometry ----------------------------------------------------------
    def bind(self, sim) -> None:
        # NOTE: bind() runs before NetworkSim has built its nodes, so the geometry
        # is computed lazily on first use rather than here.
        super().bind(sim)
        self.book, self.cross, self._built = {}, {}, False

    def _ensure_geometry(self) -> None:
        """Resource points on the PUBLISHED ROUTE STRUCTURE.

        REWRITTEN. The first version built corridors as straight lines between
        every vertiport pair and intersected those, which was right while every
        flight flew direct and wrong the moment routes existed: it metered
        crossings of imaginary lines nobody flew, so on the routed NYC network it
        changed precisely nothing -- served, intrusions and resolutions were
        identical with and without it, to the digit.

        It also skipped every point where two corridors shared a vertiport, on the
        grounds that SCM1 already handles vertiports. That is the second mistake.
        With ONE cruise level, as New York's SFRA band forces, a shared fix is a
        co-altitude conflict point whether or not it has a pad, and the en-route
        ones have no pad, no holding stack and no procedural separation at all.
        Those merges are the resource worth metering.

        So: resources are every fix or vertiport used by two or more routes (a
        MERGE), plus any genuine crossing of two route segments that share no
        endpoint (a CROSSING). This is resource scheduling applied to
        intersections, which is what Guerreiro et al. describe.
        """
        if self._built:
            return
        self._built = True
        sim = self.sim
        net = getattr(sim, "net", None)
        self.resources = {}      # name -> dict(kind, angle)
        self.on_path = {}        # (origin,dest) -> [(name, dist_m, angle)]
        if net is None or not getattr(net, "routes", None):
            self._legacy_direct_geometry()
            return

        used = {}
        for r in net.routes:
            for w in r.waypoints:
                used.setdefault(w, set()).add(r.name)
        for w, rs in used.items():
            if len(rs) >= 2:
                self.resources[w] = dict(kind="merge", angle=0.0)

        # per O-D path: which resources it passes, and how far along
        for o in net.codes:
            for d in net.codes:
                if o == d:
                    continue
                got = net.path_for(o, d)
                if got is None:
                    continue
                pts = got[0]
                acc, hits = 0.0, []
                for k, w in enumerate(pts):
                    if k > 0:
                        acc += net.route_length_km([pts[k - 1], w]) * 1000.0
                    if w in self.resources and 0 < k < len(pts) - 1:
                        ang = net._junction_turn(pts[k - 1], w, pts[k + 1])
                        hits.append((w, acc, ang))
                if hits:
                    self.on_path[(o, d)] = hits
        self.n_crossings = len(self.resources)

    def _legacy_direct_geometry(self) -> None:
        """Direct point-to-point networks have no published fixes, so fall back to
        intersecting the direct corridors, as before."""
        sim = self.sim
        P = {c: (n.x, n.y) for c, n in sim.nodes.items()}
        codes = sorted(P)
        corridors = [(a, b) for i, a in enumerate(codes) for b in codes[i + 1:]]
        m, xid = self.endpoint_margin, 0
        for i, (a, b) in enumerate(corridors):
            for (c, d) in corridors[i + 1:]:
                if len({a, b, c, d}) < 4:
                    continue
                r = self._intersect(P[a], P[b], P[c], P[d], m)
                if r is None:
                    continue
                t, u, ang = r
                Lab = math.hypot(P[b][0] - P[a][0], P[b][1] - P[a][1])
                Lcd = math.hypot(P[d][0] - P[c][0], P[d][1] - P[c][1])
                name = f"X{xid}"
                self.resources[name] = dict(kind="crossing", angle=ang)
                for (p, q), dd in (((a, b), t * Lab), ((c, d), u * Lcd)):
                    self.on_path.setdefault((p, q), []).append((name, dd, ang))
                    self.on_path.setdefault((q, p), []).append(
                        (name, (Lab if (p, q) == (a, b) else Lcd) - dd, ang))
                xid += 1
        self.n_crossings = len(self.resources)

    @staticmethod
    def _intersect(p1, p2, p3, p4, margin):
        """(t, u, angle_rad) where segments cross strictly inside both, else None."""
        d1 = (p2[0] - p1[0], p2[1] - p1[1])
        d2 = (p4[0] - p3[0], p4[1] - p3[1])
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            return None
        t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
        u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / den
        if not (margin < t < 1 - margin and margin < u < 1 - margin):
            return None
        n1 = math.hypot(*d1) * math.hypot(*d2)
        cosang = (d1[0] * d2[0] + d1[1] * d2[1]) / max(n1, 1e-9)
        return t, u, math.acos(max(-1.0, min(1.0, cosang)))

    # -- timing ------------------------------------------------------------
    def _spacing_s(self, kind: str, ang: float) -> Optional[float]:
        """Required |ETA difference| at a resource.

        At a CROSSING of angle theta, two aircraft at speed v passing D apart in
        time reach a minimum separation of v|D|cos(theta/2), so staying outside
        the horizontal minimum S needs |D| >= S/(v cos(theta/2)). That diverges as
        theta -> 180: timing can never separate reciprocal traffic, only lateral
        or vertical structure can, so those are left to the corridor.

        At a MERGE the two aircraft leave on the SAME track, so the requirement is
        simple in-trail spacing, |D| >= S/v, and it does not diverge -- which is
        why a merge is always meterable and a crossing is not.
        """
        sim = self.sim
        v = max(sim.m.ac.v_cruise, 1.0)
        if kind == "merge":
            return sim.sp.sep_lateral_m / v + self.buffer_s
        if math.degrees(ang) > self.max_timeable_angle_deg:
            return None
        c = math.cos(ang / 2.0)
        return sim.sp.sep_lateral_m / (v * max(c, 1e-3)) + self.buffer_s

    def _eta(self, flight, t_dep: float, dist_m: float) -> float:
        """ETA at `dist_m` along the path, cruise speed with a climb allowance."""
        sim = self.sim
        v = max(sim.m.ac.v_cruise, 1.0)
        climb_pad = sim.sp.climb_frac * getattr(flight, "dist_total", 0.0) / v
        return t_dep + climb_pad + dist_m / v

    def _resources_for(self, flight):
        self._ensure_geometry()
        return self.on_path.get((flight.origin, flight.dest), [])

    # -- interface ---------------------------------------------------------
    def clear(self, flight, t_dep: float) -> bool:
        if not super().clear(flight, t_dep):      # SCM1 first: vertiport capacity
            return False
        for name, dist, ang in self._resources_for(flight):
            need = self._spacing_s(self.resources[name]["kind"], ang)
            if need is None:
                continue
            eta = self._eta(flight, t_dep, dist)
            for t_other, fid in self.book.get(name, ()):
                if fid != flight.fid and abs(eta - t_other) < need:
                    return False
        return True

    def register(self, flight, t_dep: float) -> None:
        legs = self._resources_for(flight)
        if not legs:
            return
        horizon = self.sim.t - 3600.0             # forget stale bookings
        for xid, dist, ang in legs:
            b = [e for e in self.book.get(xid, ()) if e[0] > horizon]
            b.append((self._eta(flight, t_dep, dist), flight.fid))
            self.book[xid] = b


# ---------------------------------------------------------------------------
# Back-compatible aliases. These classes were renamed to say WHICH capacity each
# is aware of, after review feedback that "terminal" and "intersection" named
# the PLACE rather than the constrained resource. The old names still resolve so
# saved configs and external scripts keep working.
TerminalAwareStrategic = VertiportCapacityAwareStrategic
IntersectionAwareStrategic = MeteringFixCapacityAwareStrategic


class RationBySchedule(StrategicDeconfliction):
    """Resource Scheduling (RS) in NASA's SCM taxonomy; Ration-by-Schedule in FAA
    traffic-flow terms. These are the same algorithm named from two traditions.

    WHERE THIS SITS IN THE LITERATURE. Guerreiro, Hagen, Maddalon & Butler
    (NASA/TM-20220017551, 2023) compare five strategic conflict management
    strategies for UAM: none, resource scheduling (RS), resource flow rates (FR),
    area-based flow rates (AR), and 4-D conflict detection and resolution (CR).
    This class implements RS, which that report defines as: a spacing requirement
    at each shared resource; a FIRST-SCHEDULED, FIRST-SERVED discipline using the
    scheduled time of arrival (STA) of already-approved operations; the delay for a
    proposed operation computed from its ETA against those STAs; and that delay
    absorbed as PURE DEPARTURE DELAY. Every one of those properties holds below.
    Humphrey et al. (DASC 2026) build their SCM1/SCM2 on the same approach,
    describing SCM2 as "a minor variation of the resource scheduling approach"
    of that report.

    HOW OURS DEVIATES, deliberately:
      - RESOURCE SET. The TM schedules every vertiport, every corridor entry/exit
        and every crossing/merge point (80 resource points for 34 vertiports). We
        book only the DESTINATION vertiport. Our networks are direct point-to-point
        routes with no published track system, so there are no persistent crossing
        points to schedule -- which is also why MeteringFixCapacityAwareStrategic (our
        SCM2 analogue) measured no benefit. A track-structured network would need
        those intersection resources added here.
      - SPACING. The TM uses a flat 120 s engineering assumption (30 ops/hr/pad).
        We DERIVE spacing from the slowest of the pad, gate and charger service
        rates, because in an energy-coupled model the charger usually binds and a
        flat pad-rate slot over-books the destination, pushing delay into the air.
      - UNCERTAINTY. The TM's headline finding is that accounting for trajectory
        uncertainty is what makes any SCM strategy effective, at a cost in delay
        and throughput, and that a system permitting high uncertainty has limited
        scalability. `uncertainty_s` is that knob; it defaults to 0, the optimistic
        perfectly-conformant end of their trade space.

    The TM found CR (4-D trajectory deconfliction using speed, vertical, lateral and
    departure-delay resolutions) most effective at reducing loss of separation, and
    FR worst. CR is NOT implemented here.

    Mechanism, in FAA terms: instead of reactively holding a departure while its
    destination "looks full" (VertiportCapacityAwareStrategic), RBS builds a RESERVATION BOOK
    of landing slots at each destination and assigns each flight a definite slot,
    then back-propagates a Controlled Departure Time (CTD = slot - flight time).
    The aircraft
    is ground-held until its CTD and flies straight to its reserved slot, so airborne
    holding caused by destination congestion is converted into (cheaper, still-
    charging) ground delay -- exactly the ground-preferred-to-air principle of the
    ground-holding literature (Odoni; Vranas/Bertsimas/Odoni 1992; Ball et al. 2009).

    SLOT COMB. A destination accepts one landing per `spacing` seconds -- its
    SUSTAINED service rate, the slowest of the FATO cycle, the gate turnaround
    and the recharge. Note this is NOT the vertiport's acceptance rate, which is
    airside only (n_fato / FATO slot) and which charging does not affect. `slot_scale` tunes it (>1 = more conservative, fewer slots/hour).

    RATION-BY-SCHEDULE (equity). Slots are handed out in ORIGINAL SCHEDULED-ARRIVAL
    order (dep_time + flight_time), not first-come order, so a flight is never
    leap-frogged past its schedule position -- the equity property analysed by
    Ball et al. The whole filed schedule is planned once up front (a strategic,
    plan-ahead GDP); dynamically dispatched flights (deadhead repositioning) are
    slotted incrementally as pop-ups.

    The sim's `max_ground_delay_s` still applies: if a destination is so oversubscribed
    that a flight's slot lands beyond the cap, that flight is cancelled -- honestly,
    rather than hidden as airborne holding.
    """
    name = "rbs"

    def __init__(self, slot_scale: float = 1.3, uncertainty_s: float = 0.0,
                 tma_slack: float = 2.0):
        # slot_scale widens the analytic (back-to-back) service estimate to the
        # sim's REAL sustained throughput. A slot-calibration sweep on the connected
        # Joby network puts the sweet spot at ~1.3 (~15 landings/hr): tighter
        # over-books destinations -> airborne holding + low arrival SoC; looser
        # under-books -> avoidable cancellations. 1.0 = the pure resource formula.
        self.slot_scale = slot_scale
        # Trajectory-uncertainty allowance [s], added to every booked slot. This is
        # the TM-20220017551 trade: widening slots by the expected arrival-time
        # error reduces loss of separation but costs delay and throughput. 0 =
        # plan on nominal ETAs (perfect conformance). A defensible non-zero value
        # is the s.d. of arrival-time error the fleet actually achieves; we do not
        # yet model that error, so planning for it would be unfounded -- see the
        # stochasticity work item.
        self.uncertainty_s = uncertainty_s
        # Depth of arrival stack tolerated when releasing a departure. The comb
        # is open-loop; this is the live constraint that keeps it honest. 2.0
        # allows a queue twice the level structure before the meter bites, so
        # the stack still does its job of absorbing deviation.
        self.tma_slack = tma_slack
        self.next_slot = {}          # dest -> next free landing-slot time [s]
        self._planned = False

    def bind(self, sim) -> None:
        self.sim = sim
        o = sim.ops
        from ramsim.vertiport import charge_time_s
        # TWO DIFFERENT CEILINGS, and conflating them is the mistake this comment
        # exists to prevent.
        #
        #   ACCEPTANCE RATE (airside) = n_fato / FATO slot. This is what the
        #   vertiport literature means by acceptance rate (Chen, Wei, Krois et
        #   al., ICNS 2024, where arrivals are assigned FATO time slots of length
        #   delta). Charging does NOT enter it.
        #
        #   SUSTAINED THROUGHPUT = the slowest resource in the whole turn cycle,
        #   because in steady state every arrival must also depart, and an
        #   aircraft cannot depart until it has charged. Here the charger usually
        #   binds: n_chargers < n_gates and a recharge dwarfs boarding.
        #
        # Slots are priced on the SUSTAINED rate, not the acceptance rate.
        # Pricing them at the FATO rate over-packs the destination and pushes the
        # delay back into the air -- the failure mode of the first cut.
        usable_kwh = sim.usable_j / 3.6e6
        # REPRESENTATIVE RECHARGE = the energy an arrival must put back: the
        # mean planned (unimpeded) leg energy over the pairs that receive
        # demand (reserve + leg <= 90% charge, sampled uniformly), charged up
        # to the target SoC. Defined in ENERGY, so it does not grow with pack
        # size. The former rule (recharge from a fixed 55% SoC) made the
        # assumed recharge, and so the slot spacing, scale with the pack:
        # 59 / 77 / 92 kWh at battery scale 1.0 / 1.3 / 1.5625, while the
        # energy actually flown per leg is unchanged (2026-12-07). The fixed
        # 55% rule remains the fallback for networks without a leg table.
        tab = getattr(sim, "_leg_tab", None)
        soc0 = 0.55
        if tab is not None:
            legs = [v for v in tab["soc"].values()
                    if v is not None and tab["reserve_soc"] + v <= 0.90]
            if legs:
                soc0 = o.charge_target_soc - sum(legs) / len(legs)
        self.charge_from_soc = soc0
        charge_rep = charge_time_s(soc0, o.charge_target_soc, usable_kwh,
                                   o.charger_power_kw, o.charge_taper_soc)
        gate_turn = (2 * o.taxi_s + o.deboard_s_per_pax * o.n_seats
                     + max(o.board_s_per_pax * o.n_seats, charge_rep))  # board ∥ charge
        # n_fato was previously ignored here -- the rate was hard-wired to a
        # single FATO, so a two-FATO vertiport silently got a one-FATO ceiling.
        rate_fato = max(o.n_fato, 1) / getattr(o, "fato_slot_s",
                                               o.fato_arrival_s + o.fato_separation_s)
        rate_gate = max(o.n_gates, 1) / gate_turn
        rate_charger = max(o.n_chargers, 1) / max(charge_rep, 1.0)
        accept = min(rate_fato, rate_gate, rate_charger)    # SUSTAINED landings / s
        self.spacing = self.slot_scale / accept + self.uncertainty_s

    def _flight_time(self, f) -> float:
        o, d = self.sim.nodes[f.origin], self.sim.nodes[f.dest]
        return math.hypot(d.x - o.x, d.y - o.y) / max(self.sim.m.ac.v_cruise, 1.0)

    def _plan(self) -> None:
        """One-shot Ration-by-Schedule over the filed schedule: per destination,
        order flights by scheduled arrival and lay them into the slot comb."""
        by_dest = {}
        for f in self.sim.flights:
            if f.t_dep_actual is None and not f.is_reposition:   # still scheduled demand
                ft = self._flight_time(f)
                by_dest.setdefault(f.dest, []).append((f.dep_time + ft, ft, f))
        for dest, items in by_dest.items():
            items.sort(key=lambda x: x[0])            # scheduled-arrival order (RBS)
            slot = -math.inf
            for sched_arr, ft, f in items:
                slot = max(slot, sched_arr)           # never before the flight could arrive
                # RECORD the required arrival, do not just consume it. This slot
                # IS the RTA: the controlled departure below is derived from it.
                # It used to be discarded, which left nothing downstream able to
                # ask whether the flight actually met the slot it was given --
                # slot conformance being the obvious measure of whether a
                # ration-by-schedule layer is working.
                f.sta = slot                          # required time of arrival
                f.ctd = slot - ft                     # controlled departure time
                slot += self.spacing                  # book this slot; advance the comb
            self.next_slot[dest] = slot

    def clear(self, flight, t_dep: float) -> bool:
        if not self._planned:
            self._plan()
            self._planned = True
        if flight.ctd is None:                        # pop-up (e.g. deadhead): slot it now
            ft = self._flight_time(flight)
            slot = max(self.next_slot.get(flight.dest, t_dep + ft), t_dep + ft)
            flight.ctd = slot - ft
            self.next_slot[flight.dest] = slot + self.spacing
        if t_dep < flight.ctd:                        # not yet at its slot
            return False
        # THE COMB IS OPEN-LOOP. It is laid once over the filed schedule, on
        # nominal flight times, so it is blind to everything that happens after:
        # wind, tactical vectoring, a turnaround that overran. Those are exactly
        # what fills an arrival stack. Holding the release until the destination
        # stack has room closes the loop with the one control that is still free
        # at this point -- ground time, which is cheap and recoverable, against
        # airborne holding, which is neither.
        return tma_has_room(self.sim, flight.dest, self.tma_slack)

    def register(self, flight, t_dep: float) -> None:
        return None                                   # slots were booked at plan time



class FATOSlotScheduler(StrategicDeconfliction):
    """Arrival and departure management on discrete FATO time slots.

    After Chen, Wei, Krois, Block, Cobb, Louis-Ferdinand & Hyman, "Integrated
    Arrival and Departure Management for Urban Air Mobility Vertiport Operations
    in the New York City Airspace", ICNS 2024.

    WHAT IT IS, in one paragraph. Every vertiport's hour is cut into FATO time
    slots of `fato_slot_s` (150 s in the paper, sized so one aircraft's approach
    uncertainty does not cascade into the next slot). An arrival books a slot at
    its DESTINATION. A departure books a slot at its ORIGIN -- even though it
    lifts off from a TLOF and never overflies the FATO -- because it must know
    the FATO is clear before it goes, which is the conflict the booking prevents.

    TWO PASSES, arrivals first. The paper's reason is ours too: an airborne
    aircraft is spending energy and a parked one is gaining it, so in-air delay
    is strictly more expensive than ground delay.

      pass 1  arrivals, minimising |scheduled - requested|, bounded below by how
              fast the aircraft can fly and ABOVE BY ITS REMAINING ENERGY
      pass 2  departures into what is left, minimising ground delay, never early
              (the aircraft still has to finish charging)

    The energy bound is where our model has something the paper leaves open: it
    writes d_max as "the longest possible airborne duration given the remaining
    energy" without a model to compute it. We have one.

    GREEDY, NOT MILP. The paper solves this with Gurobi. At 24 slots per FATO per
    hour and a few dozen flights per vertiport, taking flights in requested-time
    order and giving each the nearest admissible free slot lands very close, and
    keeps the package solver-free. If the gap ever matters, this is the class to
    replace.
    """
    name = "fato"

    def __init__(self, slot_s: Optional[float] = None, prioritise_arrivals: bool = True,
                 tma_slack: float = 2.0):
        self.slot_s = slot_s              # None -> take the vertiport's own value
        self.prioritise_arrivals = prioritise_arrivals
        self.tma_slack = tma_slack        # arrival-stack depth tolerated on release
        self.booked: dict = {}            # (code, fato_id) -> set of slot indices
        self._planned = False
        self.n_arr_slipped = 0
        self.n_dep_slipped = 0

    def bind(self, sim) -> None:
        self.sim = sim
        self.booked, self._planned = {}, False

    # -- geometry / energy helpers -----------------------------------------
    def _ops(self, code):
        return self.sim.ops_for(code) if hasattr(self.sim, "ops_for") else self.sim.ops

    def _slot_s(self, code) -> float:
        return self.slot_s or getattr(self._ops(code), "fato_slot_s", 150.0)

    def _flight_time(self, f) -> float:
        o, d = self.sim.nodes[f.origin], self.sim.nodes[f.dest]
        return math.hypot(d.x - o.x, d.y - o.y) / max(self.sim.m.ac.v_cruise, 1.0)

    def _max_air_delay(self, f, ft: float) -> float:
        """How long this flight could be held and still land above reserve.

        The paper's d_max, computed rather than assumed. Energy to fly the leg is
        taken from the sim's own estimator; what is left above the reserve floor
        is spent at loiter power.
        """
        sim = self.sim
        try:
            need = sim._soc_needed(ft * sim.m.ac.v_cruise)
        except Exception:
            return 900.0
        spare = max(f.soc - need - sim.reserve, 0.0)
        p_loiter = sim.pt.loiter(0.0, sim.sp.hold_alt_agl_m)
        if p_loiter <= 0.0:
            return 900.0
        return min(spare * sim.usable_j / p_loiter, sim.sp.max_tma_loiter_s
                   if hasattr(sim.sp, "max_tma_loiter_s") else 900.0)

    def _take(self, code, t_want, t_min, t_max):
        """Nearest free FATO slot to t_want inside [t_min, t_max]; None if full."""
        slot = self._slot_s(code)
        n_fato = max(getattr(self._ops(code), "n_fato", 1), 1)
        lo, hi = int(math.floor(t_min / slot)), int(math.ceil(t_max / slot))
        want = int(round(t_want / slot))
        # walk outward from the requested slot -- this is the greedy step
        for d in range(0, max(hi - lo, 0) + 2):
            for k in ((want + d, want - d) if d else (want,)):
                if k < lo or k > hi:
                    continue
                for i in range(n_fato):
                    key = (code, i)
                    used = self.booked.setdefault(key, set())
                    if k not in used:
                        used.add(k)
                        return k * slot
        return None

    # -- the two passes ----------------------------------------------------
    def _plan(self) -> None:
        sim = self.sim
        pending = [f for f in sim.flights
                   if f.t_dep_actual is None and not f.is_reposition]

        # ---- pass 1: arrivals, in requested-arrival order ----
        arr = []
        for f in pending:
            ft = self._flight_time(f)
            arr.append((f.dep_time + ft, ft, f))
        arr.sort(key=lambda x: x[0])
        for want, ft, f in arr:
            # earliest: flying at max speed. latest: what the battery allows.
            speedup = ft * (1.0 - sim.m.ac.v_cruise / max(getattr(sim.m.ac, "v_max", sim.m.ac.v_cruise * 1.2), 1e-6))
            t_min = want - max(speedup, 0.0)
            t_max = want + self._max_air_delay(f, ft)
            got = self._take(f.dest, want, t_min, t_max)
            if got is None:                     # destination full inside the window
                f.sta = None
                continue
            f.sta = got
            if abs(got - want) > 1.0:
                self.n_arr_slipped += 1

        # ---- pass 2: departures into what is left ----
        dep = sorted(pending, key=lambda f: f.dep_time)
        for f in dep:
            ft = self._flight_time(f)
            # the arrival slot, if it got one, sets the departure it implies
            want = (f.sta - ft) if getattr(f, "sta", None) is not None else f.dep_time
            want = max(want, f.dep_time)        # never depart before requested
            got = self._take(f.origin, want, want, want + 6 * 3600.0)
            f.ctd = got if got is not None else want
            if f.ctd > f.dep_time + 1.0:
                self.n_dep_slipped += 1

    def clear(self, flight, t_dep: float) -> bool:
        if not self._planned:
            self._plan()
            self._planned = True
        if flight.ctd is None:                  # pop-up (deadhead): slot it now
            ft = self._flight_time(flight)
            got = self._take(flight.origin, t_dep, t_dep, t_dep + 6 * 3600.0)
            flight.ctd = got if got is not None else t_dep
        if t_dep < flight.ctd:
            return False
        # The booked FATO slot says when this arrival may use the pad; it says
        # nothing about whether there is a level to wait at if it arrives early
        # or late. Both are finite and both have to hold.
        return tma_has_room(self.sim, flight.dest, self.tma_slack)

    def register(self, flight, t_dep: float) -> None:
        return None                             # slots were booked at plan time


# ===========================================================================
# Flow (en-route speed metering, between strategic and tactical)
# ===========================================================================
class ArrivalFlowControl:
    """Speed-based arrival metering: absorb delay EN ROUTE instead of in the hold.

    WHY THIS LAYER EXISTS. The strategic layer meters on the ground, where delay
    is cheapest, but its plan is laid once over the filed schedule and is blind to
    everything that happens afterwards -- wind, tactical vectoring, an overrunning
    turnaround. The tactical layer (MVP, right-of-way) resolves pairs seconds out
    and knows nothing about vertiport capacity. Between them sits the regime this
    layer covers: an aircraft is airborne, its destination is saturated, and the
    only question left is whether it absorbs the wait at cruise or in the stack.

    THE ENERGY CASE IS NOT SYMMETRIC, and it decides the design. On this airframe:

        112 kt (cruise)        149 kW
         94 kt (min power)     138 kW    <- slower AND cheaper
         85 kt                 161 kW
         68 kt (stall)          --
         50 kt                 232 kW    <- 67% MORE than holding

    Holding burns 139 kW making no progress. So between cruise and the min-power
    speed, slowing down is FREE -- it strictly dominates holding, saving both
    energy and a stack level. Below the min-power speed it costs more than
    holding while still being slower, so there is never a reason to go there.
    The floor is therefore the min-power speed, not a stall margin and certainly
    not the 50 kt the first STA control used, which is below this aircraft's
    68 kt stall and so not flyable at all.

    THE LAW. Per destination, arrivals are sequenced by estimated arrival and laid
    into the vertiport's own FATO headway (`fato_slot_s / n_fato`), starting after
    whatever is already committed to the stack. That gives each inbound flight a
    required time of arrival; the commanded airspeed is whatever makes it, solved
    through the wind triangle, clamped to [min-power, cruise]. Delay beyond what
    the band can absorb is left for the stack -- the layer never pretends to have
    absorbed more than it has.

    This is speed advisory in the sense of NASA's terminal sequencing work
    (TBFM / ATD-1) and the "linear holding" of the ATM literature: trade distance
    flown per unit time for position in a queue.

    Tactical resolution outranks it by construction: the propagation checks
    `res_speed` before `flow_v`, so a live conflict always wins.
    """
    name = "speed-metering"

    def __init__(self, v_floor_ms: Optional[float] = None,
                 headway_scale: float = 1.0, max_absorb_s: float = 1800.0):
        # None -> the vehicle's own min-power speed, read at bind time. Passing a
        # number lower than that is allowed but is strictly worse than holding.
        self.v_floor_ms = v_floor_ms
        # widen the headway to leave room for arrival-time error, exactly as
        # RationBySchedule's slot_scale does
        self.headway_scale = headway_scale
        # beyond this there is no point commanding a speed: the aircraft cannot
        # absorb it in the band and the stack has to take it
        self.max_absorb_s = max_absorb_s
        self.n_advised = 0
        self.absorbed_s = 0.0

    _ENROUTE = ("climb", "cruise", "descent")
    _COMMITTED = ("tma_hold", "approach")

    def bind(self, sim) -> None:
        self.sim = sim
        if self.v_floor_ms is None:
            # min-power speed: the same speed the holding pattern is flown at,
            # which is not a coincidence -- both are "go slowest for least power"
            self.v_floor_ms = sim.vp["v_loiter"]

    def _headway(self, code: str) -> float:
        o = self.sim.ops
        n_fato = max(getattr(o, "n_fato", 1), 1)
        slot = getattr(o, "fato_slot_s", 150.0)
        return self.headway_scale * slot / n_fato

    def advise(self) -> None:
        """Issue approach clearances and set `flow_v` to make them. Once per step.

        The sequence is built against the point arrivals actually merge at -- the
        IAF when a published procedure is in force, the pad otherwise -- because
        metering to the pad leaves the merge itself unsequenced, and the merge is
        where a published procedure concentrates everything.

        Each arrival gets `appr_rta`, a scheduled time at that point: the
        approach clearance. The commanded airspeed is whatever makes it.
        """
        sim = self.sim
        by_dest: dict = {}
        holding: dict = {}
        on_appr: dict = {}
        for f in sim.flights:
            ph = f.phase.value
            if ph == "tma_hold":
                holding.setdefault(f.dest, []).append(f)
            elif ph == "approach":
                on_appr[f.dest] = on_appr.get(f.dest, 0) + 1
            elif ph in self._ENROUTE and not f.diverting:
                by_dest.setdefault(f.dest, []).append(f)

        proc = getattr(sim.sp, "terminal_procedure", False)
        for code in set(by_dest) | set(holding):
            inbound = by_dest.get(code, [])
            headway = self._headway(code)
            node = sim.nodes[code]
            # Aircraft already on the approach hold the nearest slots.
            t_free = sim.t + on_appr.get(code, 0) * headway
            # HOLDERS ARE SEQUENCED FIRST, and they are sequenced AT ALL -- an
            # earlier cut walked only the en-route phases, so a holder kept
            # whatever clearance it had been given while still cruising, which by
            # then was in the past. The hold-exit gate read that stale time and did
            # nothing, leaving the one release that matters unmetered. Longest wait
            # goes first: a holder is airborne and spending reserve, so it outranks
            # anything still en route with fuel to trade.
            for f in sorted(holding.get(code, []), key=lambda g: -g.hold_time):
                f.appr_rta = max(sim.t, t_free)
                t_free = f.appr_rta + headway
                f.flow_v = None                  # the pattern sets a holder's speed
            seq = []
            for f in inbound:
                left = max(f.dist_total - f.dist_done, 0.0)
                if proc:
                    # METER TO THE MERGE, not to the pad. With a procedure every
                    # arrival passes the IAF, so that is the resource to sequence;
                    # spacing them at the pad instead leaves them to sort the merge
                    # out between themselves, which is what a merge cannot do.
                    left = max(math.hypot(node.iaf_x - f.x, node.iaf_y - f.y), 0.0)
                gs = max(sim._ground_speed(f), 1.0)
                seq.append((sim.t + left / gs, left, f))
            seq.sort(key=lambda x: x[0])                 # first come, first served
            for eta, left, f in seq:
                rta = max(eta, t_free)
                t_free = rta + headway
                f.appr_rta = rta                         # the approach clearance
                delay = rta - eta
                if delay <= 1.0 or left <= 1.0:
                    f.flow_v = None                      # nothing to absorb
                    continue
                if delay > self.max_absorb_s:
                    f.flow_v = self.v_floor_ms           # slow as far as it pays to
                    self.n_advised += 1
                    continue
                togo = rta - sim.t
                if togo <= 1.0:
                    f.flow_v = None
                    continue
                gs_need = left / togo
                v_need = wind_airspeed_for_gs(
                    gs_need, f.psi, *self._wind(f))
                v_hi = f.v_cruise or sim.m.ac.v_cruise
                v_cmd = max(min(v_need, v_hi), self.v_floor_ms)
                f.flow_v = v_cmd
                if v_cmd < v_hi - 1e-6:
                    self.n_advised += 1
                    # time actually bought, as flown, not as asked
                    self.absorbed_s += sim.sp.dt * (v_hi / max(v_cmd, 1e-6) - 1.0)

    def _wind(self, f) -> tuple:
        sp = self.sim.sp
        if sp.wind is None:
            # a scalar margin is a flat loss of ground speed on every course
            return (0.0, 0.0)
        return sp.wind.vector(f.z)


# ===========================================================================
# Tactical (in flight)
# ===========================================================================
class TacticalResolver:
    """Base tactical resolver. The default declines every conflict (so the sim
    logs a loss of separation). Subclass and implement `command`."""
    name = "base"

    def bind(self, sim) -> None:
        self.sim = sim

    def command(self, own, intruder, t_cpa: float, d_cpa: float) -> Optional[float]:
        """Return the signed lateral offset [m] to add to `own.offset_cmd`, or
        None to decline. Sign convention: positive is along `own`'s route-normal
        n = (-sin(route_psi), cos(route_psi))."""
        return None


class NullTactical(TacticalResolver):
    """No tactical layer -- every predicted conflict becomes a logged LoS."""
    name = "none"


class MVPResolver(TacticalResolver):
    """Modified Voltage Potential (MVP) resolution, cast as a lateral offset.

    MVP treats a predicted conflict as a repulsion: at the closest point of
    approach (CPA) the two aircraft are `d_cpa` apart, short of the PROTECTION
    RADIUS. The resolution pushes `own` off its track, away from the intruder's
    CPA side, by enough to open the miss distance back up to the protection radius
    (with headroom). The push is projected onto the flight's route-normal and
    returned as a parallel-offset command the sim's guidance already flies + costs.

    Parameters and WHERE THEY LIVE (so there's no ambiguity):
      * PROTECTION RADIUS  `R_pz`  -- the separation MVP restores. Defaults to the
        network's lateral minimum `SimParams.sep_lateral_m` (600 m). Override per
        resolver with `protection_m`. (Vertical minimum is `sep_vertical_m`.)
      * LOOKAHEAD          -- `SimParams.lookahead_s` (CPA detection horizon, 120 s)
        and `SimParams.tactical_horizon_s` (only act if t_cpa <= 90 s). These are
        the SIM's; MVP is invoked with the resulting `t_cpa` and never fires
        outside the horizon. Exposed here as read-only `lookahead_s`.
      * `gain`      -- over-restoration factor (>1 leaves headroom because a
        parallel offset only partly converts into extra CPA miss distance).
      * `buffer_m`  -- fixed extra offset so the manoeuvre clears cleanly.

    Resolution magnitude = gain * (R_pz - d_cpa) + buffer_m.

    This is the deterministic, geometry-driven core and the same seam a learned
    policy plugs into -- subclass and reimplement `command`.
    """
    name = "mvp"

    # TUNED (mvp_tuning.py, grid over gain x buffer x horizon, NYC 90/h + TN 70/h).
    # gain 1.0 / buffer 0 = pure geometric restoration, no over-correction. The old
    # 1.4 / 120 m defaults were SELF-DEFEATING in dense airspace: every manoeuvre
    # pushed further off track than the geometry required, and those excursions
    # generated fresh encounters. Measured on NYC: LoS 19.3 -> 8.3 (-57%), manoeuvre
    # energy 45.1 -> 35.0 Wh (-22%), served unchanged at ~92%.
    def __init__(self, gain: float = 1.0, buffer_m: float = 0.0,
                 protection_m: float = None):
        self.gain = gain
        self.buffer_m = buffer_m
        self.protection_m = protection_m

    @property
    def protection_radius(self) -> float:
        return (self.protection_m if self.protection_m is not None
                else self.sim.sp.sep_lateral_m)

    @property
    def lookahead_s(self) -> float:
        return self.sim.sp.tactical_horizon_s

    def command(self, own, intruder, t_cpa: float, d_cpa: float) -> Optional[float]:
        R_pz = self.protection_radius
        # relative position of own w.r.t. intruder, extrapolated to CPA
        ovx, ovy = own.v * math.cos(own.psi), own.v * math.sin(own.psi)
        ivx, ivy = intruder.v * math.cos(intruder.psi), intruder.v * math.sin(intruder.psi)
        rx = (own.x - intruder.x) + (ovx - ivx) * t_cpa
        ry = (own.y - intruder.y) + (ovy - ivy) * t_cpa
        rn = math.hypot(rx, ry)
        # route-normal of own; MVP repulsion direction is the CPA miss vector
        nx, ny = -math.sin(own.route_psi), math.cos(own.route_psi)
        if rn > 1e-6:
            dirx, diry = rx / rn, ry / rn
        else:                                   # near head-on: fall back to +normal
            dirx, diry = nx, ny
        push = max(R_pz - d_cpa, 0.0)           # shortfall in miss distance
        along = dirx * nx + diry * ny           # side of the route to escape toward
        sign = 1.0 if along >= 0.0 else -1.0
        return sign * (self.gain * push + self.buffer_m)


class BlueSkyMVP(MVPResolver):
    """MVP as BlueSky implements it: a repulsive VELOCITY vector, not a lateral offset.

    WHY THIS EXISTS. `MVPResolver` above is a REDUCED MVP: it computes the repulsion
    direction, keeps only its SIGN along the route-normal, and commands a parallel
    cross-track offset. Two things are lost. (1) The along-track (speed) component is
    discarded -- measured on NYC, 36% of conflicts have a repulsion that is more than
    half along-track and 11% are more than 90% along-track, i.e. essentially in-trail,
    where a lateral offset barely changes the miss distance. (2) The magnitude is not
    scaled by the projection, so the full sideways push is applied even when lateral
    motion cannot help.

    BlueSky (`bluesky/traffic/asas/mvp.py`) instead does:

        dv   = repulsion velocity vector (below)
        newv = v + dv
        newtrack = atan2(newv_x, newv_y)      # heading changes
        newgs    = |newv_horizontal|          # AND speed changes

    so heading and speed fall out of one vector. This class reproduces that, returning
    an absolute (track, ground speed) command.

    THE VECTOR (BlueSky MVP(), horizontal part, transcribed):
        drel  = intruder - own                       relative position
        vrel  = v_intruder - v_own
        dcpa  = drel + vrel * t_cpa                  miss vector at CPA
        dabsH = |dcpa|
        iH    = R_pz - dabsH                         horizontal intrusion
        if R_pz < dist and dabsH < dist:             outside the PZ -- add `erratum`
            erratum = cos(asin(R_pz/dist) - asin(dabsH/dist))
            dv = ((R_pz/erratum - dabsH) * dcpa) / (|t_cpa| * dabsH)
        else:
            dv = (iH * dcpa) / (|t_cpa| * dabsH)
    and the ownship applies `-dv` (dcpa points toward the intruder).

    COOPERATIVE. BlueSky runs ASAS per aircraft, so both members of a pair manoeuvre.
    `coop` scales each aircraft's share: 0.5 means each takes half the geometry, which
    is the correct split when both are actually commanded (the sim's dispatcher calls
    `resolve` for both). Set 1.0 for single-ship behaviour.
    """
    name = "bluesky-mvp"
    cooperative = True   # the sim commands BOTH aircraft of a pair

    def __init__(self, coop: float = 0.5, protection_m: float = None,
                 resofach: float = 1.05, vertical: bool = False):
        super().__init__(gain=1.0, buffer_m=0.0, protection_m=protection_m)
        self.coop = coop
        self.resofach = resofach      # BlueSky's resolution factor on the PZ radius
        # VERTICAL IS OFF BY DEFAULT. It is implemented (BlueSky's dv3) and correct,
        # but measured on NYC 90/h over 6 seeds it does not pay here: intrusions
        # 10.50 -> 10.17 (inside the +-3.0 / +-1.8 spread) while manoeuvre energy
        # rises 235 -> 548 Wh and service slips 93.0% -> 92.2%. With only 3 flight
        # levels at 137 m spacing there is little vertical room to escape into.
        # Turn it on if the usable band is widened -- that is the condition under
        # which it should start to earn its energy.
        self.vertical = vertical

    def dv_for(self, own, intruder, t_cpa: float):
        """The repulsion VELOCITY CHANGE this one intruder contributes, (dvx,dvy,dvz).

        Separated from `command_v` so the simulator can SUM the contributions of
        every intruder before applying anything -- which is what BlueSky does
        (`dv[idx1] = dv[idx1] - dv_mvp` inside its conflict-pair loop). Resolving
        pairwise instead lets the last pair processed overwrite the others, so an
        aircraft squeezed between two intruders answers only one of them."""
        R_pz = self.protection_radius * self.resofach
        drx, dry = intruder.x - own.x, intruder.y - own.y
        dist = math.hypot(drx, dry)
        if dist < 1e-6:
            return None
        ovx, ovy = own.v * math.cos(own.psi), own.v * math.sin(own.psi)
        ivx, ivy = intruder.v * math.cos(intruder.psi), intruder.v * math.sin(intruder.psi)
        vrx, vry = ivx - ovx, ivy - ovy
        dcx, dcy = drx + vrx * t_cpa, dry + vry * t_cpa
        dabsH = math.hypot(dcx, dcy)
        if dabsH <= 10.0:                 # near head-on: rotate to avoid /0 (BlueSky)
            dabsH = 10.0
            dcx, dcy = dry / dist * dabsH, -drx / dist * dabsH
        tc = max(abs(t_cpa), 1.0)
        if R_pz < dist and dabsH < dist:
            erratum = math.cos(math.asin(min(R_pz / dist, 1.0))
                               - math.asin(min(dabsH / dist, 1.0)))
            erratum = erratum if abs(erratum) > 1e-6 else 1e-6
            mag = (R_pz / erratum - dabsH) / (tc * dabsH)
        else:
            mag = (R_pz - dabsH) / (tc * dabsH)
        # push AWAY from the CPA miss vector, taking this aircraft's cooperative share
        dvx, dvy = -mag * dcx * self.coop, -mag * dcy * self.coop
        # ---- vertical (BlueSky dv3), off unless `vertical` is set ----
        dvz = 0.0
        if self.vertical:
            hpz = getattr(self.sim.sp, "sep_vertical_m", 0.0)
            dz = intruder.z - own.z
            vz_rel = getattr(intruder, "vs", 0.0) - getattr(own, "vs", 0.0)
            tsolV = abs(dz / vz_rel) if abs(vz_rel) > 1e-6 else max(abs(t_cpa), 1.0)
            tsolV = min(max(tsolV, 1.0), self.sim.sp.lookahead_s)
            iV = hpz if abs(vz_rel) > 1e-6 else max(hpz - abs(dz), 0.0)
            dvz = (-1.0 if dz > 0 else 1.0) * (iV / tsolV) * self.coop
        return dvx, dvy, dvz

    def apply_dv(self, own, dv):
        """Turn an ACCUMULATED dv into the absolute (track, ground speed, vertical
        speed) to fly: BlueSky's `newv = v + dv`, read back in polar form."""
        dvx, dvy, dvz = dv
        ovx, ovy = own.v * math.cos(own.psi), own.v * math.sin(own.psi)
        nvx, nvy = ovx + dvx, ovy + dvy
        newgs = math.hypot(nvx, nvy)
        if newgs < 1e-3:
            return None
        return math.atan2(nvy, nvx), newgs, dvz

    def command_v(self, own, intruder, t_cpa: float, d_cpa: float):
        """Single-intruder convenience wrapper: dv_for() then apply_dv()."""
        dv = self.dv_for(own, intruder, t_cpa)
        return None if dv is None else self.apply_dv(own, dv)


class RightOfWayMVP(BlueSkyMVP):
    """MVP geometry, but only ONE aircraft manoeuvres -- the one that must give way.

    THE TWO TRADITIONS. Coordinated avoidance (TCAS II, and BlueSky's MVP) has both
    aircraft manoeuvre, each taking half the geometry. Ownship-centric detect-and-
    avoid (RTCA DO-365, NASA's DAIDALUS) has one aircraft manoeuvre while the other
    holds course, and settles which by right of way. This class is the second.

    It follows the scheme of Humphrey et al. (DASC 2026), who build their tactical
    layer on DAIDALUS and pick the manoeuvring aircraft with rules "inspired by
    14 CFR 91.113", after classifying the encounter in the manner of ICAO Doc 4444:

        vertical     (separated by more than `vertical_sep_m`): the LOWER aircraft
                     has right of way
        head-on      : the SLOWER aircraft has right of way
        crossing     : the aircraft to the RIGHT has right of way
        same-track   : the LEADING aircraft has right of way

    The aircraft WITH right of way holds its course for `grace_s`; if the conflict
    survives that, it gives way too, which stops a pair deadlocking when the
    nominal giver cannot resolve alone.

    ONE DEPARTURE FROM THE PAPER, stated because it matters. It places head-on at
    135-225 degrees and crossing at "less than 45 or more than 315" of angular
    distance between tracks. Read literally that makes two aircraft on IDENTICAL
    tracks (0 degrees) a crossing encounter, which cannot be right -- that is the
    in-trail case. We use the conventional reading, which is also how 14 CFR 91.113
    separates its cases: same-track below 45 degrees of track difference, head-on
    above 135, crossing in between.

    Geometry, magnitudes and the energy gate are inherited unchanged from
    BlueSkyMVP, so a comparison against it isolates WHO manoeuvres, nothing else.
    """
    name = "row-mvp"
    cooperative = False          # single-ship: the giver manoeuvres, the other holds

    vertical_sep_m = 91.44       # 300 ft, the paper's vertical-encounter threshold
    head_on_deg = 135.0
    same_track_deg = 45.0

    def __init__(self, coop: float = 1.0, grace_s: float = 3.0, **kw):
        # coop defaults to 1.0: one aircraft takes the WHOLE geometry, because the
        # other is not manoeuvring. Leaving it at BlueSkyMVP's 0.5 would under-
        # resolve by half -- the double-counting bug in reverse.
        super().__init__(coop=coop, **kw)
        self.grace_s = grace_s
        self._first_seen: dict = {}

    def classify(self, a, b) -> str:
        if abs(a.z - b.z) > self.vertical_sep_m:
            return "vertical"
        d = abs(math.degrees(math.atan2(math.sin(b.psi - a.psi),
                                        math.cos(b.psi - a.psi))))
        if d >= self.head_on_deg:
            return "head-on"
        if d < self.same_track_deg:
            return "same-track"
        return "crossing"

    @staticmethod
    def _is_on_right(a, b) -> bool:
        """True if b lies to a's right (starboard)."""
        rel = math.atan2(b.y - a.y, b.x - a.x) - a.psi
        return math.sin(rel) < 0.0

    def give_way(self, fi, fj, t: float):
        """Returns (giver, other_joins). `giver` has no right of way and manoeuvres
        at once. `other_joins` is True once the conflict has outlived `grace_s`, at
        which point the right-of-way aircraft stops holding course and manoeuvres
        too -- the paper's rule: "if there is still a conflict after this time has
        elapsed, it behaves as if the aircraft no longer has right of way"."""
        kind = self.classify(fi, fj)
        if kind == "vertical":
            giver = fi if fi.z > fj.z else fj              # lower has right of way
        elif kind == "head-on":
            giver = fi if fi.v > fj.v else fj              # slower has right of way
        elif kind == "crossing":
            giver = fi if self._is_on_right(fi, fj) else fj   # right has right of way
        else:                                              # same-track: leading wins
            ahead_i = ((fj.x - fi.x) * math.cos(fi.psi)
                       + (fj.y - fi.y) * math.sin(fi.psi)) > 0.0
            giver = fi if ahead_i else fj                  # the one behind gives way

        key = frozenset((fi.fid, fj.fid))
        t0 = self._first_seen.setdefault(key, t)
        return giver, (t - t0 >= self.grace_s)
