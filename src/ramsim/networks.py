"""
networks.py
===========
THE NETWORK AS DATA, NOT AS CODE.

Until now the vertiport set lived as a dict inside `evtol_dynamics_v2.py` and every
vertiport shared ONE global `OpsParams`, so "the network" and "how big each vertiport
is" were both hard-coded. That made two things impossible: running the same study on
a different region (NYC vs Tennessee), and giving individual vertiports the capacity
they really have (Wall Street has 1 pad and 13 parking stands; Hillside has 10 pads).

This module makes both explicit:

    net = load_network("tn")        # or "nyc", or a path to your own YAML
    net.ops_for("DTM")              # OpsParams for that vertiport specifically

A network file is a small YAML document:

    name: New York metropolitan
    defaults: {n_fato: 1, n_gates: 4, n_chargers: 3}   # applied to every vertiport
    vertiports:
      DTM:
        name: Downtown Manhattan / Wall St.
        lat: 40.70121111
        lon: -74.00902778
        n_fato: 1            # per-vertiport overrides of `defaults`
        n_gates: 13
        siso: true           # one movement at a time for the WHOLE vertiport
        staging: false       # true = repositioning/clearing flights only, no demand

PER-VERTIPORT FLAGS (from Humphrey et al., DASC 2025, Table II and Sec. III):
  siso           single-in/single-out -- the vertiport serves one takeoff OR landing
                 at a time, regardless of how many pads it has (unfavourable pad
                 geometry). Modelled by forcing effective pad count to 1.
  dedicated_pads pads are split into takeoff-only and landing-only, so a departure
                 and an arrival can proceed simultaneously but two arrivals cannot.
  staging        non-revenue only: repositioning and clearing flights, never demand.

Units: degrees for lat/lon, counts for capacities, seconds for times.
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from ramsim.vertiport import OpsParams

NETWORK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "data", "networks")


@dataclass
class Vertiport:
    """One vertiport: where it is, how big it is, and how it may be operated."""
    code: str
    lat: float
    lon: float
    name: str = ""
    city: str = ""
    kind: str = "airport"            # airport | heliport | vertiport
    n_fato: Optional[int] = None     # None -> take the network default
    n_gates: Optional[int] = None
    n_chargers: Optional[int] = None
    siso: bool = False
    dedicated_pads: bool = False
    staging: bool = False            # non-revenue only (no demand originates/ends)

    def ops(self, base: OpsParams) -> OpsParams:
        """This vertiport's OpsParams: the network default with its overrides."""
        kw = {}
        if self.n_fato is not None:
            kw["n_fato"] = self.n_fato
        if self.n_gates is not None:
            kw["n_gates"] = self.n_gates
        if self.n_chargers is not None:
            kw["n_chargers"] = self.n_chargers
        # SISO is a whole-vertiport interlock: however many pads exist, only one
        # movement proceeds at a time. Collapsing to a single pad is the faithful
        # capacity model (Humphrey et al. Sec. III).
        if self.siso:
            kw["n_fato"] = 1
        return replace(base, **kw)


# A chained path may not ask for a course change beyond this at a route
# junction. Matches the fly-by limit in network_sim: beyond it a turn is a
# reversal, not a transition, and no flyable radius contains it.
MAX_JUNCTION_TURN = math.radians(120.0)


@dataclass
class Fix:
    """A named point a route passes through. Not a vertiport."""
    code: str
    lat: float
    lon: float
    note: str = ""


@dataclass
class Route:
    """A published routing between vertiports, through zero or more fixes.

    `bidirectional` means the route is flown in both directions on SEPARATE
    uni-directional tracks, offset either side of the centreline by half the
    track separation — which is how the reference structure works: Prince et al.
    (NASA/TM-20250009519) describe "uni-directional tracks ... laterally separated
    by 2000 feet and flown at a nominal cruise altitude of 900 feet MSL".
    """
    name: str
    waypoints: List[str]            # vertiport codes and/or fix codes, in order
    bidirectional: bool = True
    cruise_speed_kt: Optional[float] = None
    """Cruise airspeed on this route [kt]. REQUIRED on a published route.

    An operating choice per connection, not a vehicle constant. A long leg
    should fly nearer the airframe's best-range speed, because the energy
    margin is what decides whether it closes at all; a short leg can afford
    block time. Stated per route so a study can sweep it the way it sweeps
    altitude, and so the speed a leg is flown at is readable on the leg.

    One speed per LEG, unlike `cruise_alt_m`, which steps per segment. The
    reason to step altitude is separation -- a flight in a corridor has to be
    at the altitude that corridor's traffic uses. There is no equivalent
    requirement for speed, and accelerating and decelerating between segments
    costs energy to no purpose, so a leg takes the speed of the route carrying
    most of its distance.
    """

    cruise_alt_m: Optional[float] = None
    """Cruise altitude of this route [m AGL]. REQUIRED on a published route.

    Every route in every network file states its own altitude, even where a
    network has only one: New York repeats 274 m on all thirteen routes rather
    than inheriting it from `airspace.fl_base_m`, so that the altitude a route
    is flown at is readable on the route instead of deduced from a block
    further up the file. `check_structure` faults a route that omits it.

    `airspace.fl_base_m` remains the default for a leg with no published route
    at all -- a direct network, or a diversion to an alternate.
    """
    # RF turn radius [m] at each intermediate fix, by fix code. Absent or None
    # means derive it; see NetworkSim._build_path.
    turn_radius_m: Dict[str, float] = field(default_factory=dict)
    note: str = ""


@dataclass
class TurnSpec:
    """An RF (Radius to Fix) leg: a constant-radius arc about a defined centre.

    ARINC 424 path terminators are the standard way route geometry is coded, and
    RF is "the primary curved path route segment for RNAV RNP procedures" --
    required for RNP AR approaches. The waypoints bounding the arc are fly-by and
    the preceding straight (TF) segment is tangent to it, so the path is fully
    determined by the route rather than by whatever a controller happens to fly.
    Its en-route analogue is the Fixed Radius Transition.

    `radius_m` None means derive one: the smallest radius the vehicle can fly at
    cruise, widened if needed to keep the arc inside the corridor.
    """
    radius_m: Optional[float] = None
    note: str = ""


@dataclass
class Corridor:
    """The lateral geometry a route is flown within.

    Defaults are the reference values: Prince et al. state that "each cooperative
    area extends half a nautical mile from the prescribed route centerline"
    (926 m), with opposing uni-directional tracks 2000 ft (610 m) apart.
    """
    half_width_m: float = 926.0          # 0.5 NM from centreline
    track_separation_m: float = 609.6    # 2000 ft between opposing tracks
    basis: str = ""


@dataclass
class Airspace:
    """The vertical structure a REGION operates in.

    Airspace is a property of the place, not a global default. New York's
    Special Flight Rules Area bounds low-level rotorcraft to roughly 300-1300 ft;
    Tennessee is regional, has no SFRA, and has room for a layered structure. The
    simulator used one set of flight levels for both, which put the NYC cruise band
    above the helicopter band and inside Class B without anyone deciding to.

    `basis` records WHERE the numbers come from, because these are the assumptions
    other teams will inherit.
    """
    alt_band_m: tuple = (91.0, 396.0)   # usable band, AGL
    fl_base_m: float = 450.0            # lowest cruise level
    fl_step_m: float = 137.0            # = the vertical minimum
    n_fl: int = 3
    hold_alt_agl_m: float = 300.0       # holding stack base
    hold_layer_m: float = 137.0
    tma_capacity: int = 1               # holding levels actually used
    lateral_separation: bool = False    # True when corridors, not levels, separate
    # Coordinated terminal procedure default for this region (None = simulator
    # default, i.e. on). Dense networks whose vertiports are too close for the
    # procedure's fixed geometry set it false.
    terminal_procedure: Optional[bool] = None
    # TWO-LANE CORRIDOR. Every leg is flown this far to the RIGHT of the direct
    # centreline, so an outbound and its return end up 2 x this apart with no
    # reliance on the tactical layer. The ICNS reference separates its ingress
    # and egress lanes by ~200 ft at ~60 kt down a river; we fly 112 kt over open
    # country, so the default is wider.
    corridor_offset_m: float = 500.0
    basis: str = ""

    def fits(self, tier_bases=()) -> str:
        """Human-readable check that the structure fits inside the band.

        `tier_bases` are the published route cruise altitudes, which stack their
        own flight levels on top of themselves -- so the ceiling that has to fit
        is the top of the HIGHEST tier, not of the network default base. Without
        this, Tennessee validated cleanly at 724 m while the trunk tier it
        actually publishes tops out at 1774 m.
        """
        lo, hi = self.alt_band_m
        bases = [self.fl_base_m] + [b for b in tier_bases if b]
        top = max(bases) + (self.n_fl - 1) * self.fl_step_m
        hold_top = self.hold_alt_agl_m + (self.tma_capacity - 1) * self.hold_layer_m
        msgs = []
        if top > hi + 1e-6:
            msgs.append(f"cruise top {top:.0f} m exceeds the band ceiling "
                        f"{hi:.0f} m (highest tier {max(bases):.0f} m + "
                        f"{self.n_fl - 1} x {self.fl_step_m:.0f} m)")
        if self.hold_alt_agl_m < lo - 1e-6:
            msgs.append(f"holding base {self.hold_alt_agl_m:.0f} m is below the "
                        f"band floor {lo:.0f} m")
        if hold_top + self.fl_step_m > self.fl_base_m + 1e-6:
            msgs.append(f"holding top {hold_top:.0f} m is within one vertical "
                        f"minimum of the cruise base {self.fl_base_m:.0f} m")
        return "; ".join(msgs)


@dataclass
class Network:
    """A set of vertiports plus the default operating assumptions for the region."""
    name: str
    vertiports: Dict[str, Vertiport]
    defaults: OpsParams = field(default_factory=OpsParams)
    airspace: Airspace = field(default_factory=Airspace)
    fixes: Dict[str, Fix] = field(default_factory=dict)
    routes: List[Route] = field(default_factory=list)
    corridor: Corridor = field(default_factory=Corridor)
    key: str = ""        # file stem ("tn_vhatt"): the stable id for per-network data

    # -- routing ------------------------------------------------------------
    def point(self, code: str):
        """(lat, lon) of a vertiport OR a fix, by code."""
        if code in self.vertiports:
            v = self.vertiports[code]
            return v.lat, v.lon
        if code in self.fixes:
            f = self.fixes[code]
            return f.lat, f.lon
        raise KeyError(f"{code} is neither a vertiport nor a fix in {self.name}")

    def route_for(self, origin: str, dest: str):
        """The route serving this O-D pair, or None if the pair is not routed.

        A bidirectional route serves both orderings. Returns the waypoint list
        already oriented origin -> dest."""
        for r in self.routes:
            w = r.waypoints
            if not w:
                continue
            if w[0] == origin and w[-1] == dest:
                return r, list(w)
            if r.bidirectional and w[0] == dest and w[-1] == origin:
                return r, list(reversed(w))
        return None

    def path_for(self, origin: str, dest: str):
        """Waypoint path from origin to dest, chaining routes where no single
        route serves the pair. Returns (waypoints, route_names) or None.

        A published route network does not carry a direct route for every O-D
        pair -- traffic joins, follows and leaves. Dijkstra over the route graph
        weighted by FLOWN DISTANCE. Breadth-first (fewest routes) was tried first
        and is wrong: it sent JFK->REP east to Long Island MacArthur and back,
        2.74x the direct distance, while the reverse pair found a 1.74x path
        through LaGuardia. A route network should at least be symmetric.
        """
        direct = self.route_for(origin, dest)
        if direct is not None:
            return direct[1], [direct[0].name]
        # adjacency over route ENDPOINTS
        adj = {}
        for r in self.routes:
            if len(r.waypoints) < 2:
                continue
            a, b = r.waypoints[0], r.waypoints[-1]
            adj.setdefault(a, []).append((b, r, list(r.waypoints)))
            if r.bidirectional:
                adj.setdefault(b, []).append((a, r, list(reversed(r.waypoints))))
        import heapq
        # A path is only offered if every JUNCTION TURN is flyable. Chaining two
        # routes that meet nose-to-nose asks for a point reversal: the Hudson and
        # the East River run opposite sides of Manhattan and meet at Wall Street,
        # so Teterboro to LaGuardia via that junction turns 168 degrees, which is
        # 55 degrees of bank at cruise. Distance alone picked that path because it
        # is the shortest; it is also unflyable. Reject the transition instead.
        best = {origin: 0.0}
        pq = [(0.0, origin, [origin], [])]
        while pq:
            cost, node, path, names = heapq.heappop(pq)
            if node == dest:
                return path, names
            if cost > best.get(node, float("inf")) + 1e-9:
                continue
            for nxt, r, wps in adj.get(node, []):
                if len(path) >= 2 and len(wps) >= 2:
                    if self._junction_turn(path[-2], path[-1], wps[1]) > MAX_JUNCTION_TURN:
                        continue
                nc = cost + self.route_length_km(wps)
                if nc < best.get(nxt, float("inf")) - 1e-9:
                    best[nxt] = nc
                    heapq.heappush(pq, (nc, nxt, path + wps[1:], names + [r.name]))
        return None

    def _junction_turn(self, a: str, b: str, c: str) -> float:
        """Course change [rad] at b, coming from a and going to c."""
        (la1, lo1), (la2, lo2), (la3, lo3) = self.point(a), self.point(b), self.point(c)
        k = math.cos(math.radians(la2))
        p1 = math.atan2(la2 - la1, (lo2 - lo1) * k)
        p2 = math.atan2(la3 - la2, (lo3 - lo2) * k)
        return abs(math.atan2(math.sin(p2 - p1), math.cos(p2 - p1)))

    def route_length_km(self, waypoints) -> float:
        """Great-circle length along a waypoint path [km]."""
        tot = 0.0
        for a, b in zip(waypoints, waypoints[1:]):
            (la1, lo1), (la2, lo2) = self.point(a), self.point(b)
            p1, p2 = math.radians(la1), math.radians(la2)
            dp, dl = p2 - p1, math.radians(lo2 - lo1)
            h = (math.sin(dp / 2) ** 2
                 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
            tot += 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))
        return tot

    def structure_report(self) -> dict:
        """Check the published route structure for the faults that make a
        network silently unflyable.  Every one of these was a real bug in
        tn.yaml, and three of them were the same mistake wearing a hat:

        ``orphan_junction`` -- a fix is an endpoint of one route and INTERNAL
            to another.  Path-finding chains routes end to end, so the two
            never join and whatever hangs off that fix is stranded.  Publishing
            the TN trunk as one piece, MQY-BNA-HCH-VXV, cost 44 of 90 pairs.

        ``reversal`` -- three consecutive waypoints of a single route turn by
            more than ``MAX_JUNCTION_TURN``, i.e. the route doubles back on
            itself.  ``path_for`` bounds the turn at junctions BETWEEN routes
            but cannot see inside one, so this slips through: GQO sits south of
            Chattanooga and CHA-GQO-HCH reversed 141 deg in mid-leg.

        ``blocked_junction`` -- a shared endpoint whose through-turn exceeds the
            limit.  Often benign (two spurs off a common anchor), so these are
            reported for inspection rather than treated as errors.

        ``unrouted`` -- O-D pairs with no flyable path at all.

        Returns a dict of findings plus detour statistics.
        """
        lim = MAX_JUNCTION_TURN
        ends, internal = {}, {}
        for r in self.routes:
            if len(r.waypoints) < 2:
                continue
            for e in (r.waypoints[0], r.waypoints[-1]):
                ends.setdefault(e, []).append(r.name)
            for w in r.waypoints[1:-1]:
                internal.setdefault(w, []).append(r.name)

        orphans = [
            {"fix": f, "endpoint_of": sorted(ends[f]), "internal_to": sorted(rs)}
            for f, rs in sorted(internal.items()) if f in ends
        ]

        # A fix no route mentions is dead weight: it draws on the maps, reads as
        # part of the structure, and means nothing.  Not an error -- a network may
        # legitimately carry a navaid it has not built on yet -- so it is reported
        # as a note.
        used = set(ends) | set(internal)
        unused = sorted(f for f in self.fixes if f not in used)

        reversals = []
        for r in self.routes:
            for a, b, c in zip(r.waypoints, r.waypoints[1:], r.waypoints[2:]):
                t = self._junction_turn(a, b, c)
                if t > lim:
                    reversals.append({"route": r.name, "at": b, "leg": (a, b, c),
                                      "turn_deg": math.degrees(t)})

        blocked = []
        for j, rs in sorted(ends.items()):
            if len(rs) < 2:
                continue
            nb = {}
            for r in self.routes:
                if len(r.waypoints) < 2:
                    continue
                if r.waypoints[0] == j:
                    nb[r.name] = r.waypoints[1]
                if r.waypoints[-1] == j:
                    nb[r.name] = r.waypoints[-2]
            items = sorted(nb.items())
            for i, (ra, a) in enumerate(items):
                for rb, b in items[i + 1:]:
                    if a == b:
                        continue
                    t = self._junction_turn(a, j, b)
                    if t > lim:
                        blocked.append({"at": j, "routes": (ra, rb), "via": (a, b),
                                        "turn_deg": math.degrees(t)})

        unrouted, detours, sharpest = [], [], None
        route_use = {r.name: 0 for r in self.routes}
        for i in self.codes:
            for j in self.codes:
                if i == j:
                    continue
                got = self.path_for(i, j)
                if got is None:
                    unrouted.append((i, j))
                    continue
                pts = got[0]
                for nm in got[1]:
                    if nm in route_use:
                        route_use[nm] += 1
                direct = self.distance_km(i, j)
                if direct > 0:
                    detours.append(self.route_length_km(pts) / direct)
                for a, b, c in zip(pts, pts[1:], pts[2:]):
                    t = math.degrees(self._junction_turn(a, b, c))
                    if sharpest is None or t > sharpest[0]:
                        sharpest = (t, b, i, j)

        d = sorted(detours)
        stats = {}
        if d:
            stats = {"mean": sum(d) / len(d), "median": d[len(d) // 2],
                     "p90": d[int(0.9 * len(d))], "max": d[-1]}
        # A route no O-D pair uses is a stub: it extends the structure to a
        # point and stops. Tennessee published three of them -- routes out to
        # the Nashville, Chattanooga and Tri-Cities VORTACs, each of which sits
        # BESIDE a vertiport cluster rather than between two, so nothing ever
        # had reason to fly them. They are visible on a map as lines going
        # nowhere, which is how they were caught, and that should not have
        # needed a human looking at a picture.
        unused_routes = sorted(n for n, c in route_use.items() if c == 0)
        # A route with no cruise_alt_m is flyable -- it falls back to the
        # network default -- which is exactly why it is worth failing on. The
        # altitude then lives somewhere other than the route, and reading the
        # file does not tell you what the route is flown at.
        no_alt = sorted(r.name for r in self.routes if r.cruise_alt_m is None)
        no_spd = sorted(r.name for r in self.routes if r.cruise_speed_kt is None)
        return {"orphan_junction": orphans, "reversal": reversals,
                "unused_fix": unused, "unused_route": unused_routes,
                "route_no_alt": no_alt, "route_no_speed": no_spd,
                "route_use": route_use,
                "blocked_junction": blocked, "unrouted": unrouted,
                "detour": stats, "sharpest": sharpest,
                "n_routes": len(self.routes), "n_fixes": len(self.fixes)}

    def check_structure(self) -> list:
        """The subset of :meth:`structure_report` that is unambiguously wrong,
        as a list of human-readable strings.  Empty means the structure is
        sound.  ``blocked_junction`` is excluded: two spurs hanging off a
        common anchor legitimately cannot be flown through."""
        rep = self.structure_report()
        msgs = []
        for o in rep["orphan_junction"]:
            msgs.append(
                f"{o['fix']} is an endpoint of {'/'.join(o['endpoint_of'])} but "
                f"internal to {'/'.join(o['internal_to'])}: the routes will not "
                f"join there -- split {o['internal_to'][0]} at {o['fix']}")
        for r in rep["reversal"]:
            msgs.append(
                f"route {r['route']} reverses {r['turn_deg']:.0f} deg at "
                f"{r['at']} ({'-'.join(r['leg'])}): waypoints are not in "
                f"along-track order, or {r['at']} is not on the way")
        # A network with no published routes is a direct-flight baseline, not a
        # broken routed network -- nyc_direct.yaml exists precisely to measure
        # what the route structure costs, so every pair being "unrouted" there
        # is the point.
        if rep["route_no_alt"]:
            msgs.append(
                f"{len(rep['route_no_alt'])} route(s) do not state cruise_alt_m: "
                f"{', '.join(rep['route_no_alt'][:6])}"
                + (" ..." if len(rep['route_no_alt']) > 6 else "")
                + " -- every published route carries its own altitude, so that "
                  "what a route is flown at is readable on the route")
        if rep["route_no_speed"]:
            msgs.append(
                f"{len(rep['route_no_speed'])} route(s) do not state "
                f"cruise_speed_kt: {', '.join(rep['route_no_speed'][:6])}"
                + (" ..." if len(rep['route_no_speed']) > 6 else ""))
        if rep["unrouted"] and self.routes:
            u = rep["unrouted"]
            shown = ", ".join(f"{a}-{b}" for a, b in u[:8])
            msgs.append(f"{len(u)} O-D pairs have no flyable path: {shown}"
                        + (" ..." if len(u) > 8 else ""))
        return msgs

    def routed_pairs(self):
        """Every O-D pair the route set covers, as a set of (origin, dest)."""
        out = set()
        for r in self.routes:
            if len(r.waypoints) < 2:
                continue
            a, b = r.waypoints[0], r.waypoints[-1]
            out.add((a, b))
            if r.bidirectional:
                out.add((b, a))
        return out

    # -- lookups ------------------------------------------------------------
    def __len__(self):
        return len(self.vertiports)

    def __iter__(self):
        return iter(self.vertiports.values())

    @property
    def codes(self) -> List[str]:
        return list(self.vertiports)

    @property
    def demand_codes(self) -> List[str]:
        """Vertiports that may be an origin or destination of real demand
        (staging vertiports exist only for repositioning)."""
        return [c for c, v in self.vertiports.items() if not v.staging]

    def ops_for(self, code: str) -> OpsParams:
        return self.vertiports[code].ops(self.defaults)

    def latlon(self) -> Dict[str, Tuple[float, float]]:
        return {c: (v.lat, v.lon) for c, v in self.vertiports.items()}

    def centroid(self) -> Tuple[float, float]:
        vs = list(self.vertiports.values())
        return (sum(v.lat for v in vs) / len(vs), sum(v.lon for v in vs) / len(vs))

    def distance_km(self, a: str, b: str) -> float:
        R = 6371.0088
        va, vb = self.vertiports[a], self.vertiports[b]
        p1, p2 = math.radians(va.lat), math.radians(vb.lat)
        dp, dl = p2 - p1, math.radians(vb.lon - va.lon)
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * R * math.asin(math.sqrt(h))

    def summary(self) -> str:
        n_siso = sum(1 for v in self if v.siso)
        n_stage = sum(1 for v in self if v.staging)
        pads = sum(self.ops_for(c).n_fato for c in self.codes)
        gates = sum(self.ops_for(c).n_gates for c in self.codes)
        d = [self.distance_km(a, b) for a in self.codes for b in self.codes if a < b]
        return (f"{self.name}: {len(self)} vertiports ({n_stage} staging, {n_siso} SISO), "
                f"{pads} pads, {gates} gates; "
                f"pair distance {min(d):.0f}-{max(d):.0f} km")


# Pre-review vertiport field names. "pad" conflated the FATO (airside, which is
# what sets the acceptance rate) with the TLOF (surface stand). Configs written
# against the old names still load; they are translated here rather than being
# rejected, because other teams hold copies of these YAMLs.
_LEGACY_OPS_KEYS = {
    "n_pads": "n_fato",
    "pad_arrival_s": "fato_arrival_s",
    "pad_departure_s": "fato_departure_s",
    "pad_separation_s": "fato_separation_s",
}


def _modernise_ops(d: dict) -> dict:
    """Translate legacy vertiport capacity keys, warning once per key."""
    if not d:
        return {}
    out = {}
    for k, v in d.items():
        if k in _LEGACY_OPS_KEYS:
            new = _LEGACY_OPS_KEYS[k]
            warnings.warn(
                f"vertiport field {k!r} is the pre-review name; use {new!r}. "
                "FATO is the airside resource that sets the acceptance rate; "
                "TLOF is the surface stand.", DeprecationWarning, stacklevel=3)
            out[new] = v
        else:
            out[k] = v
    return out

# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_network(name_or_path: str = "tn") -> Network:
    """Load a network by short name ("tn", "nyc") or by path to a YAML file."""
    import yaml
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(NETWORK_DIR, f"{name_or_path}.yaml")
    if not os.path.exists(path):
        have = sorted(f[:-5] for f in os.listdir(NETWORK_DIR)
                      if f.endswith(".yaml")) if os.path.isdir(NETWORK_DIR) else []
        raise FileNotFoundError(f"no network {name_or_path!r}; available: {have}")
    with open(path) as f:
        doc = yaml.safe_load(f)
    base = OpsParams(**_modernise_ops(doc.get("defaults") or {}))
    vps = {}
    for code, d in doc["vertiports"].items():
        vps[code] = Vertiport(code=code, **d)
    air = doc.get("airspace") or {}
    if "alt_band_m" in air:
        air["alt_band_m"] = tuple(air["alt_band_m"])
    fixes = {k: Fix(code=k, **v) for k, v in (doc.get("fixes") or {}).items()}
    routes = [Route(**r) for r in (doc.get("routes") or [])]
    corr = Corridor(**(doc.get("corridor") or {}))
    return Network(name=doc.get("name", os.path.basename(path)),
                   vertiports=vps, defaults=base, airspace=Airspace(**air),
                   fixes=fixes, routes=routes, corridor=corr,
                   key=os.path.splitext(os.path.basename(path))[0])


def available() -> List[str]:
    if not os.path.isdir(NETWORK_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(NETWORK_DIR) if f.endswith(".yaml"))


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        names = [a for a in sys.argv[1:] if not a.startswith("-")] or available()
        bad = 0
        for n in names:
            net = load_network(n)
            rep = net.structure_report()
            msgs = net.check_structure()
            print(f"[{n}] {rep['n_routes']} routes, {rep['n_fixes']} fixes")
            if rep["detour"]:
                dd = rep["detour"]
                print(f"    detour mean {dd['mean']:.2f}x median {dd['median']:.2f}x "
                      f"p90 {dd['p90']:.2f}x max {dd['max']:.2f}x")
            if rep["sharpest"]:
                t, at, i, j = rep["sharpest"]
                print(f"    sharpest in-path turn {t:.0f} deg at {at} ({i}-{j})")
            spds = sorted({r.cruise_speed_kt for r in net.routes if r.cruise_speed_kt})
            if spds:
                print("    cruise speeds: " + ", ".join(
                    f"{v:.0f} kt ({sum(1 for r in net.routes if r.cruise_speed_kt == v)} routes)"
                    for v in spds))
            alts = sorted({r.cruise_alt_m for r in net.routes if r.cruise_alt_m})
            if alts:
                print("    cruise altitudes: "
                      + ", ".join(
                          f"{a:.0f} m ({sum(1 for r in net.routes if r.cruise_alt_m == a)} routes,"
                          f" levels {'/'.join(str(round(a + k * net.airspace.fl_step_m)) for k in range(net.airspace.n_fl))} m)"
                          for a in alts))
            if rep["unused_route"]:
                print(f"    note: routes no O-D pair uses: "
                      f"{', '.join(rep['unused_route'])}")
            if rep["unused_fix"]:
                print(f"    note: fixes on no route: {', '.join(rep['unused_fix'])}")
            for b in rep["blocked_junction"]:
                print(f"    note: {b['at']} cannot be flown through between "
                      f"{b['routes'][0]} and {b['routes'][1]} "
                      f"({b['via'][0]}->{b['via'][1]}, {b['turn_deg']:.0f} deg)")
            for m in msgs:
                print(f"    FAULT: {m}")
            bad += len(msgs)
        raise SystemExit(1 if bad else 0)

    for n in available():
        net = load_network(n)
        print(f"[{n}] {net.summary()}")
        for v in net:
            o = net.ops_for(v.code)
            flags = ",".join(k for k, ok in (("SISO", v.siso), ("staging", v.staging),
                                             ("dedicated", v.dedicated_pads)) if ok)
            print(f"    {v.code:5s} {v.lat:9.4f} {v.lon:11.4f}  "
                  f"pads {o.n_fato} gates {o.n_gates} chargers {o.n_chargers}"
                  f"{'  [' + flags + ']' if flags else ''}   {v.name}")
