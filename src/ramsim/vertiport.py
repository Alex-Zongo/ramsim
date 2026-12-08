"""
vertiport.py
============
Vertiport operations: resource state machine + discrete-event simulation.

STRUCTURAL PREMISE — THE PAD IS A DUAL SERVER
--------------------------------------------
Most UAM studies solve airspace capacity and ground scheduling in sequence.
That misses the binding constraint: the FATO/pad is ONE physical resource
serving BOTH sides. An airborne sequencing decision is simultaneously a ground
resource commitment, and a ground delay propagates immediately into airborne
holding. This module models the pad as a single server with an air-side arrival
stream and a ground-side release, so the coupling is explicit.

Consequence enforced here: an arrival is not cleared onto the pad unless a GATE
will be available to vacate into. Otherwise the aircraft lands and blocks the
pad -- the classic vertiport deadlock.

IMPORTANT CORRECTION TO EARLIER HOLDING ANALYSIS
------------------------------------------------
Earlier holding-budget numbers in this project priced airborne holding at HOVER
power. That is wrong for a tilt-rotor with a wing. A tilt-rotor holding in a
terminal area flies a wing-borne racetrack at its MINIMUM-POWER speed, which for
the NASA 6TR-E is ~3.8x cheaper than hovering. Hover-holding applies only in the
last seconds over the pad.

This module therefore distinguishes:
    LOITER  -- wing-borne racetrack at min-power speed   (TMA holding)
    HOVER   -- thrust-borne, over/near the pad           (short final only)

and prices each correctly. Holding is still a depletable resource, but roughly
four times less punishing than previously reported.

RESOURCES MODELLED
------------------
    TMA        airborne holding stack (capacity = max simultaneous holders)
    PAD/FATO   exclusive; wake/downwash separation enforced between movements
    TAXIWAY    pad <-> gate transit, finite capacity
    GATE       parking / boarding / deboarding
    CHARGER    may be fewer than gates; charge time from SoC deficit

Units: SI. Times in seconds. SoC dimensionless [0,1].
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict

import numpy as np
import pandas as pd


# ============================================================================
# States
# ============================================================================
class OpState(str, Enum):
    ENROUTE        = "enroute"
    TMA_LOITER     = "tma_loiter"        # wing-borne racetrack (cheap)
    FINAL_APPROACH = "final_approach"
    HOVER_PAD      = "hover_pad"         # thrust-borne over pad (expensive)
    PAD_ARRIVAL    = "pad_arrival"       # occupying FATO, landing
    TAXI_IN        = "taxi_in"
    GATE_DEBOARD   = "gate_deboard"
    GATE_CHARGE    = "gate_charge"
    GATE_BOARD     = "gate_board"
    TAXI_OUT       = "taxi_out"
    PAD_DEPARTURE  = "pad_departure"     # occupying FATO, departing
    DEPARTED       = "departed"
    DIVERTED       = "diverted"          # ran out of holding budget




@dataclass
class OpsParams:
    """Timing and capacity, SOURCED where standards or studies exist.

    SOURCES
    -------
    [EB105A] FAA Engineering Brief 105A, "Vertiport Design", 27 Dec 2024
             (supplemental to AC 150/5390-2D Heliport Design).
             TLOF sits centred within the FATO; parking stands must be no
             smaller than the FATO and dynamic load-bearing.
    [AC5390] FAA AC 150/5390-2C Heliport Design: SIMULTANEOUS operations on two
             pads require >= 200 ft (61 m) between FATO centres.
    [PREIS]  Preis & Hornung, "Vertiport Operations Modeling, Agent-Based
             Simulation and Parameter Value Specification", Electronics 11(7),
             2022; and Preis, "Estimating vertiport passenger throughput
             capacity for prominent eVTOL designs", CEAS Aero. J., 2023.
             Parameter values from literature review + expert interviews (n=17).
             Baseline turnaround 30 min; gate-to-pad ratio 4-5 (satellite
             topology), 2-9 (linear).
    [CHG]    Solanki, Sanders, Miller, Paudyal, Rathod, Abraham, Young,
             Avelino, Padullaparti, Cary, Hallock, Moriarty, Ellwood, Wang,
             Flores-Espino, Rane, Markel & Sanghvi, "Federal Aviation
             Administration Vertiport Electrical Infrastructure Study",
             NREL/TP-5R00-86245, National Renewable Energy Laboratory, revised
             December 2023.  FAA-commissioned.  States that vertiports are
             projected to need charging stations rated at 300 kW or more, and
             models a constrained case of THREE chargers per site at a 900 kW
             site maximum -- i.e. 300 kW per charger.
             Interoperability: GAMA, "Interoperability of Electric Charging
             Infrastructure", August 2023 (CCS1 in North America, CCS2 in
             Europe); SAE AIR7357 covers above 500 kW.

             SUPERSEDED: this block previously cited a "250-600 kW per pad"
             band with no attribution. That range circulates in trade press but
             could not be traced to a primary source; the peer-reviewed
             scheduling literature uses 150 kW and 350 kW. Replaced with the
             FAA-commissioned figure.

    ANYTHING NOT SOURCED IS MARKED [ASSUMED].
    """
    # ---- capacities ----
    #
    # TERMINOLOGY follows Chen, Wei, Krois et al., "Integrated Arrival and
    # Departure Management for Urban Air Mobility Vertiport Operations in the
    # New York City Airspace", ICNS 2024, and FAA EB-105.
    #
    #   FATO  final approach and take-off area. The AIRSIDE resource. It is what
    #         sets the ACCEPTANCE RATE: n_fato / (occupancy + separation). In the
    #         ICNS formulation arrivals are assigned FATO time slots of length
    #         delta, so acceptance rate = |FATO| / delta.
    #   TLOF  touchdown and lift-off area -- the marked square the wheels touch,
    #         beside the FATO. Occupied for seconds, then the aircraft taxis off.
    #   GATE  parking stand: recharge, board, deboard, maintenance. n_chargers of
    #         the n_gates stands are charger-equipped -- chargers are NESTED in
    #         gates, not disjoint from them, so n_chargers <= n_gates.
    #
    # The distinction matters and was previously blurred by calling the FATO a
    # "pad". The FATO fixes how fast arrivals can be ACCEPTED; the TLOF chain
    # (charge, board) fixes how fast they can be SUSTAINED, because in steady
    # state every arrival must also depart. Those are different ceilings and
    # only the first is an "acceptance rate".
    #
    # [PREIS] optimal stand-to-FATO ratio is 4-5 (satellite) or 2-9 (linear).
    # Default follows the satellite mid-point: 1 FATO : 4 stands.
    n_fato:      int = 1
    n_tlof:      int = 2      # touchdown/lift-off spots beside the FATO
    n_gates:     int = 4      # parking stands
    n_chargers:  int = 3      # how many of those stands have a charger (nested)
    n_taxiway:   int = 1
    # Holding levels that fit below the cruise band at the vertical minimum
    # (see network_sim.hold_stack_capacity). Was 4, which overflowed into the
    # cruise levels; 2 is what the current 150 m base / 450 m cruise base allows.
    tma_capacity:       int = 2
    # [AC5390] simultaneous pad operations require >=61 m between FATO centres.
    # If pads are closer, they must be serialised regardless of n_fato.
    fato_separation_m: float = 61.0
    pads_independent: bool = True     # False -> pads share one movement stream
    # Fleet/parking cap: max aircraft resident at the vertiport at once.
    # Distinct from gates: an aircraft can be parked in remote stands without
    # occupying a boarding gate. None = unconstrained.
    max_resident_aircraft: Optional[int] = None

    # airside timing [s] -- all of these are FATO occupancy, not stand occupancy
    final_approach_s: float = 60.0
    fato_arrival_s:   float = 45.0     # touchdown + clear the FATO
    fato_departure_s: float = 45.0     # line-up + lift-off
    departure_climb_s: float = 60.0
    fato_separation_s: float = 60.0    # wake/downwash between FATO movements

    # ---- ground timing [s] ----
    taxi_s:        float = 25.0
    # [PREIS] total boarding time = per-passenger time x number of seats.
    n_seats:            int   = 4
    board_s_per_pax:    float = 45.0    # [PREIS-derived]
    deboard_s_per_pax:  float = 30.0    # [PREIS-derived]
    board_sigma_frac:   float = 0.30    # [ASSUMED] CV of passenger process

    # ---- charging ----
    # [CHG] charger power, not C-rate, is the physical spec. C-rate is derived
    # from pack size at run time so it scales correctly across vehicles.
    # [CHG] 300 kW is the FAA/NREL figure. NOTE this makes the binding-resource
    # result CONDITIONAL: at a 55% representative arrival SoC the FATO still
    # binds (24.0 vs a 26.7/h gate ceiling, 11% margin), but below about 45%
    # arrival SoC the parking gate binds instead. At the previous 400 kW the
    # margin was 41% and the conclusion held down to a 30% arrival SoC.
    charger_power_kw:   float = 300.0
    charge_taper_soc:   float = 0.80   # CC below, CV taper above [ASSUMED]
    charge_target_soc:  float = 0.90   # [ASSUMED]

    # ---- pre-flight ----
    # [AURORA] Ground idle / pre-flight check, 90 s, from the battery-modelling
    # team's baseline mission profile. Systems powered, rotors not turning, so it
    # draws hotel load only -- small in energy (~0.1 kWh) but it extends the
    # turnaround and, for cell modelling, it is a low-rate draw immediately before
    # the highest-rate pulse of the flight.
    ground_idle_s:      float = 90.0
    charge_min_soc:     float = 0.35   # below this charging is mandatory [ASSUMED]
    # [PREIS] KEY STRUCTURAL POINT: vehicle turnaround (charging) and passenger
    # boarding occur SIMULTANEOUSLY at the gate; the LONGER of the two sets the
    # total. An earlier revision of this model ran them sequentially
    # (deboard -> charge -> board), overstating gate occupancy by ~25%.
    parallel_charge_and_board: bool = True

    # holding policy
    max_tma_loiter_s:  float = 900.0   # hard cap before diversion
    hover_final_s:     float = 20.0    # hover time on short final

    # ---- derived and legacy ----------------------------------------------
    # FATO time slot [s]. ICNS 2024 uses 150 s, sized so one aircraft's approach
    # or departure uncertainty does not cascade into the next slot. Our earlier
    # 105 s (45 occupancy + 60 separation) was our own optimistic choice.
    fato_slot_s: float = 150.0
    tlof_occupancy_s: float = 45.0

    def __post_init__(self):
        if self.n_chargers > self.n_gates:
            raise ValueError(
                f"n_chargers ({self.n_chargers}) > n_gates ({self.n_gates}): "
                "chargers are NESTED in parking gates, not additional to them")

    @property
    def acceptance_rate_per_h(self) -> float:
        """ARRIVALS the FATO can accept per hour -- the AIRSIDE ceiling.

        This is the quantity the vertiport literature calls acceptance rate:
        n_fato divided by the FATO time slot. It is NOT affected by charging.
        """
        return 3600.0 * self.n_fato / max(self.fato_slot_s, 1e-9)

    # Pre-review names. "pad" conflated the FATO (airside, sets acceptance rate)
    # with the TLOF (surface stand). Kept so saved configs keep loading.
    @property
    def n_pads(self) -> int:
        return self.n_fato

    @property
    def pad_arrival_s(self) -> float:
        return self.fato_arrival_s

    @property
    def pad_departure_s(self) -> float:
        return self.fato_departure_s

    @property
    def pad_separation_s(self) -> float:
        return self.fato_separation_s


# ============================================================================
# Resource pool
# ============================================================================
class Pool:
    """Counting semaphore with FIFO queue and utilisation accounting."""

    def __init__(self, name: str, capacity: int):
        self.name = name
        self.capacity = capacity
        self.in_use = 0
        self.queue: List = []
        self._busy_time = 0.0
        self._last_t = 0.0
        self.max_queue = 0

    def _accrue(self, t: float):
        self._busy_time += self.in_use * (t - self._last_t)
        self._last_t = t

    def try_acquire(self, t: float) -> bool:
        self._accrue(t)
        if self.in_use < self.capacity:
            self.in_use += 1
            return True
        return False

    def release(self, t: float):
        self._accrue(t)
        self.in_use = max(0, self.in_use - 1)

    def utilisation(self, t: float) -> float:
        self._accrue(t)
        return self._busy_time / max(self.capacity * t, 1e-9)


# ============================================================================
# Aircraft agent
# ============================================================================


@dataclass
class Agent:
    aid: int
    soc: float
    arrive_t: float
    state: OpState = OpState.ENROUTE
    loiter_start: Optional[float] = None
    loiter_total: float = 0.0
    energy_held_j: float = 0.0
    land_t: Optional[float] = None
    depart_t: Optional[float] = None
    charge_time_s: float = 0.0
    diverted_reason: str = ""
    max_loiter_budget_s: float = math.inf
    _charging: bool = False


# ============================================================================
# Charging
# ============================================================================
def charge_time_s(soc0: float, soc1: float, capacity_kwh: float,
                  charger_power_kw: float, taper_soc: float) -> float:
    """CC-CV charge time. Constant current to `taper_soc`, then linearly
    decreasing current (approximating CV) to the target.

    C-rate is DERIVED from charger power and pack size, so it scales correctly
    across vehicles: C = P_charger / E_pack, with E_pack the usable energy the
    caller passes. For the calibrated pack (168 kWh usable) on the default
    300 kW charger this is 1.78 C; for the 450 Wh/kg scenario (263 kWh usable)
    1.14 C. 300 kW lies inside the 250-600 kW band reported for eVTOL
    vertiport chargers [CHG].

    Constant-current phase:  dSoC/dt = C/3600
    Taper phase:             current falls toward the end of charge, so the
                             phase takes ~2x the CC-equivalent time.
    """
    if soc1 <= soc0:
        return 0.0
    c_rate = charger_power_kw / max(capacity_kwh, 1e-9)
    t = 0.0
    cc_end = min(soc1, taper_soc)
    if cc_end > soc0:
        t += (cc_end - soc0) / (c_rate / 3600.0)
    if soc1 > taper_soc:
        span = soc1 - max(soc0, taper_soc)
        t += span / (c_rate / 3600.0) * 2.0
    return t


# ============================================================================
# Discrete-event simulation
# ============================================================================
class VertiportSim:
    """Event-driven vertiport with the pad as a dual air/ground server.

    `loiter_power_w` and `hover_power_w` come from the vehicle model, so the
    energy cost of holding is priced with the same physics as the mission.
    """

    def __init__(self, params: OpsParams, capacity_kwh: float,
                 usable_j: float, loiter_power_w: float, hover_power_w: float,
                 reserve_soc: float, seed: int = 0):
        self.p = params
        self.capacity_kwh = capacity_kwh
        self.usable_j = usable_j
        self.p_loiter = loiter_power_w
        self.p_hover = hover_power_w
        self.reserve = reserve_soc
        self.rng = random.Random(seed)

        self.fato = Pool("fato", params.n_fato)
        self.gate = Pool("gate", params.n_gates)
        self.charger = Pool("charger", params.n_chargers)
        self.taxi = Pool("taxi", params.n_taxiway)
        self.tma = Pool("tma", params.tma_capacity)

        self.t = 0.0
        self.events: List = []
        self._seq = 0
        # ONE ENTRY PER FATO. This was a single scalar, which serialised every
        # movement at the vertiport no matter how many FATOs were declared -- the
        # Pool below had the right capacity but this gate defeated it, so n_fato
        # was silently ignored and the simulator warned about it rather than
        # honouring it. Each FATO now carries its own next-free time.
        self.fato_free_at = [0.0] * max(params.n_fato, 1)
        self.agents: Dict[int, Agent] = {}
        self.log: List[dict] = []
        self.waiting_arrivals: List[Agent] = []
        self.waiting_departures: List[Agent] = []
        self.resident = 0          # aircraft currently on the ground here

    # -- event plumbing ----------------------------------------------------
    def _push(self, t: float, kind: str, aid: int):
        self._seq += 1
        heapq.heappush(self.events, (t, self._seq, kind, aid))

    def _rec(self, a: Agent, ev: str):
        self.log.append(dict(t=self.t, aid=a.aid, state=a.state.value, event=ev,
                             soc=a.soc, pad=self.fato.in_use, gate=self.gate.in_use,
                             charger=self.charger.in_use, tma=self.tma.in_use,
                             q_arr=len(self.waiting_arrivals),
                             q_dep=len(self.waiting_departures)))

    # -- holding budget ----------------------------------------------------
    def loiter_budget_s(self, soc: float) -> float:
        """How long this aircraft can loiter before hitting reserve.
        Priced at LOITER power (wing-borne), not hover -- see module docstring."""
        avail_j = max(soc - self.reserve, 0.0) * self.usable_j
        # reserve the hover cost of the final approach
        avail_j -= self.p_hover * self.p.hover_final_s
        return max(avail_j / max(self.p_loiter, 1.0), 0.0)

    # -- arrival pipeline --------------------------------------------------
    def arrive(self, a: Agent):
        self.agents[a.aid] = a
        a.max_loiter_budget_s = self.loiter_budget_s(a.soc)
        self._try_land(a)

    def _gate_will_be_free(self) -> bool:
        """Do NOT clear an arrival onto the pad without a gate to vacate into,
        otherwise the aircraft blocks the FATO. This is the dual-server rule.

        Also enforces the optional fleet/parking cap: a vertiport may limit how
        many aircraft can be resident at once (apron/parking budget), which is
        a stricter constraint than gate count when remote stands are absent.
        """
        if self.gate.in_use >= self.gate.capacity:
            return False
        cap = self.p.max_resident_aircraft
        return cap is None or self.resident < cap

    def _try_land(self, a: Agent):
        # BUG FIX: an earlier version wrote this as a single short-circuited
        # condition, so the pad could be ACQUIRED and then never released when
        # the downstream gate check failed. The pad leaked one unit per blocked
        # arrival and the vertiport deadlocked, inflating both utilisation and
        # the divert rate. Preconditions are now checked BEFORE acquiring, and
        # the pad is released on any subsequent failure.
        can_try = (min(self.fato_free_at) <= self.t) and self._gate_will_be_free()
        acquired = self.fato.try_acquire(self.t) if can_try else False
        if not acquired:
            # enter / continue TMA loiter
            if a.state != OpState.TMA_LOITER:
                if not self.tma.try_acquire(self.t):
                    a.state = OpState.DIVERTED
                    a.diverted_reason = "TMA saturated"
                    self._rec(a, "divert_tma_full")
                    return
                a.state = OpState.TMA_LOITER
                a.loiter_start = self.t
                self._rec(a, "enter_loiter")
                if a not in self.waiting_arrivals:
                    self.waiting_arrivals.append(a)
            return
        # cleared: pad acquired
        if a.state == OpState.TMA_LOITER:
            held = self.t - a.loiter_start
            a.loiter_total += held
            a.energy_held_j += self.p_loiter * held
            a.soc -= self.p_loiter * held / self.usable_j
            self.tma.release(self.t)
            if a in self.waiting_arrivals:
                self.waiting_arrivals.remove(a)
        a.state = OpState.FINAL_APPROACH
        self._rec(a, "final_approach")
        self._push(self.t + self.p.final_approach_s + self.p.pad_arrival_s,
                   "landed", a.aid)
        # hover + approach energy
        a.soc -= (self.p_hover * self.p.hover_final_s
                  + self.p_loiter * self.p.final_approach_s) / self.usable_j
        # occupy the FATO that came free earliest, for one ICNS slot
        i = min(range(len(self.fato_free_at)), key=lambda k: self.fato_free_at[k])
        self.fato_free_at[i] = self.t + self.p.final_approach_s + self.p.fato_slot_s

    def _on_landed(self, a: Agent):
        self.resident += 1
        a.land_t = self.t
        a.state = OpState.TAXI_IN
        self.fato.release(self.t)
        self._rec(a, "landed")
        self.taxi.try_acquire(self.t)
        self._push(self.t + self.p.taxi_s, "at_gate", a.aid)
        self._pump()

    def _on_at_gate(self, a: Agent):
        self.taxi.release(self.t)
        if not self.gate.try_acquire(self.t):
            self._push(self.t + 10.0, "at_gate", a.aid)   # rare; hold on taxiway
            return
        a.state = OpState.GATE_DEBOARD
        self._rec(a, "gate_in")
        self._push(self.t + self.p.deboard_s_per_pax * self.p.n_seats,
                   "deboarded", a.aid)

    def _on_deboarded(self, a: Agent):
        """[PREIS] Charging and boarding run in PARALLEL; the longer sets the
        gate occupancy. The previous sequential chain (deboard -> charge ->
        board) overstated gate time by ~25% and therefore overstated the
        downstream airborne holding and diversion rates."""
        board_s = max(30.0, self.rng.gauss(
            self.p.board_s_per_pax * self.p.n_seats,
            self.p.board_sigma_frac * self.p.board_s_per_pax * self.p.n_seats))

        need_charge = a.soc < self.p.charge_target_soc
        charge_s = 0.0
        if need_charge and self.charger.try_acquire(self.t):
            charge_s = charge_time_s(a.soc, self.p.charge_target_soc,
                                     self.capacity_kwh, self.p.charger_power_kw,
                                     self.p.charge_taper_soc)
            a.charge_time_s = charge_s
            a.state = OpState.GATE_CHARGE
            a._charging = True
            self._rec(a, "charge_start")
        elif need_charge and a.soc < self.p.charge_min_soc:
            # below the mandatory-charge floor: must wait for a charger
            self._push(self.t + 15.0, "deboarded", a.aid)
            return
        else:
            a.state = OpState.GATE_BOARD
            a._charging = False

        gate_occupancy = max(board_s, charge_s) if self.p.parallel_charge_and_board \
            else board_s + charge_s
        self._push(self.t + gate_occupancy, "boarded", a.aid)

    def _on_charged(self, a: Agent, skipped: bool = False):
        pass   # retained for backwards compatibility; superseded by parallelism

    def _on_boarded(self, a: Agent):
        if getattr(a, "_charging", False):
            a.soc = self.p.charge_target_soc
            self.charger.release(self.t)
            a._charging = False
            self._rec(a, "charge_done")
        a.state = OpState.TAXI_OUT
        self.waiting_departures.append(a)
        self._pump()

    def _try_depart(self, a: Agent) -> bool:
        # A departure lifts off from a TLOF and never overflies the FATO, but it
        # must confirm a FATO is clear first (ICNS 2024), which is what this is.
        if min(self.fato_free_at) > self.t or not self.fato.try_acquire(self.t):
            return False
        if not self.taxi.try_acquire(self.t):
            self.fato.release(self.t)
            return False
        self.gate.release(self.t)          # gate freed at taxi-out
        a.state = OpState.PAD_DEPARTURE
        self._rec(a, "taxi_out")
        self._push(self.t + self.p.taxi_s + self.p.pad_departure_s, "departed", a.aid)
        i = min(range(len(self.fato_free_at)), key=lambda k: self.fato_free_at[k])
        self.fato_free_at[i] = self.t + self.p.taxi_s + self.p.fato_slot_s
        return True

    def _on_departed(self, a: Agent):
        self.resident = max(0, self.resident - 1)
        a.depart_t = self.t
        a.state = OpState.DEPARTED
        self.fato.release(self.t)
        self.taxi.release(self.t)
        self._rec(a, "departed")
        self._pump()

    # -- scheduler ---------------------------------------------------------
    def _pump(self):
        """Re-attempt queued movements. Departures first (they free gates,
        which is what unblocks arrivals) then arrivals."""
        for a in list(self.waiting_departures):
            if self._try_depart(a):
                self.waiting_departures.remove(a)
        for a in list(self.waiting_arrivals):
            self._try_land(a)

    def _check_diversions(self):
        for a in list(self.waiting_arrivals):
            held = self.t - a.loiter_start
            if held > min(a.max_loiter_budget_s, self.p.max_tma_loiter_s):
                a.state = OpState.DIVERTED
                a.diverted_reason = ("energy" if a.max_loiter_budget_s
                                     < self.p.max_tma_loiter_s else "policy cap")
                a.loiter_total += held
                self.tma.release(self.t)
                self.waiting_arrivals.remove(a)
                self._rec(a, f"divert_{a.diverted_reason}")

    def run(self, arrivals: List[tuple], t_end: float, tick: float = 10.0):
        """arrivals: list of (time, soc). Runs to t_end."""
        for i, (ta, soc) in enumerate(arrivals):
            self._push(ta, "arrive", i)
            self.agents[i] = Agent(aid=i, soc=soc, arrive_t=ta)
        next_tick = 0.0
        while self.events:
            t, _, kind, aid = heapq.heappop(self.events)
            if t > t_end:
                break
            while next_tick < t:
                self.t = next_tick
                self._check_diversions(); self._pump()
                next_tick += tick
            self.t = t
            a = self.agents[aid]
            if a.state == OpState.DIVERTED:
                continue
            if kind == "arrive":
                self.arrive(a)
            elif kind == "landed":
                self._on_landed(a)
            elif kind == "at_gate":
                self._on_at_gate(a)
            elif kind == "deboarded":
                self._on_deboarded(a)
            elif kind == "charged":
                self._on_charged(a)
            elif kind == "boarded":
                self._on_boarded(a)
            elif kind == "departed":
                self._on_departed(a)
            self._check_diversions()
        self.t = max(self.t, t_end)
        return self.summary()

    # -- reporting ---------------------------------------------------------
    def summary(self) -> dict:
        ag = list(self.agents.values())
        done = [a for a in ag if a.state == OpState.DEPARTED]
        div = [a for a in ag if a.state == OpState.DIVERTED]
        loit = [a.loiter_total for a in ag if a.loiter_total > 0]
        return dict(
            n_arrivals=len(ag), n_completed=len(done), n_diverted=len(div),
            divert_rate=len(div) / max(len(ag), 1),
            divert_energy=sum(1 for a in div if a.diverted_reason == "energy"),
            mean_loiter_s=float(np.mean(loit)) if loit else 0.0,
            p95_loiter_s=float(np.percentile(loit, 95)) if loit else 0.0,
            max_loiter_s=float(np.max(loit)) if loit else 0.0,
            frac_held=len(loit) / max(len(ag), 1),
            mean_turnaround_s=float(np.mean([a.depart_t - a.land_t for a in done]))
            if done else 0.0,
            mean_charge_s=float(np.mean([a.charge_time_s for a in done if a.charge_time_s > 0]))
            if any(a.charge_time_s > 0 for a in done) else 0.0,
            util_pad=self.fato.utilisation(self.t),
            util_gate=self.gate.utilisation(self.t),
            util_charger=self.charger.utilisation(self.t),
            util_tma=self.tma.utilisation(self.t),
        )

    def log_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.log)


# ============================================================================
# Demand generation
# ============================================================================
def poisson_arrivals(rate_per_hr: float, hours: float, soc_mean=0.55,
                     soc_sd=0.10, seed=0) -> List[tuple]:
    rng = random.Random(seed)
    out, t = [], 0.0
    while t < hours * 3600.0:
        t += rng.expovariate(rate_per_hr / 3600.0)
        if t >= hours * 3600.0:
            break
        out.append((t, min(0.95, max(0.25, rng.gauss(soc_mean, soc_sd)))))
    return out