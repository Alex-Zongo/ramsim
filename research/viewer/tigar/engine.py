"""
engine.py -- the simulation, running free of the display.

The display never advances the simulation. This owns a thread, runs at whatever
wall-clock rate the speed control asks, and publishes snapshots. Each snapshot
carries VELOCITY as well as position so the browser can dead-reckon between
packets; the sim tick rate and the frame rate are then independent.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "research", "viewer"))

from ramsim.networks import available, load_network                       # noqa: E402
from web_dashboard.scenario import (ScenarioConfig, build_vehicle,         # noqa: E402
                                    generated_schedule, prepare_live_run)

R_EARTH = 6371000.0
AIRBORNE = {"climb", "cruise", "descent", "tma_hold", "approach"}
TICK = 1.0 / 20.0


def _hhmmss(t: float) -> str:
    t = int(round(t))
    return "%02d:%02d:%02d" % (t // 3600, (t % 3600) // 60, t % 60)


def to_ll(x, y, lat0, lon0):
    lat = lat0 + math.degrees(y / R_EARTH)
    lon = lon0 + math.degrees(x / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


@dataclass
class Engine:
    config: ScenarioConfig = field(default_factory=ScenarioConfig)
    speed: float = 8.0          # SIM-MINUTES PER WALL-SECOND (8 = 480x real time)
    _budget: float = 0.0        # carried fraction of a step, so slow speeds are exact
    playing: bool = False
    _live: Any = None
    _net: Any = None
    _sched: Optional[List] = None      # an imported schedule overrides generation
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _thread: Optional[threading.Thread] = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _err: str = ""

    # ---------------------------------------------------------------- build
    def build(self, schedule=None, **overrides) -> None:
        self.playing = False
        try:
            cfg = ScenarioConfig(**{**asdict(self.config), **overrides})
            # The planner's leg-energy tables must match what is flown: the
            # procedure tables when the procedure is on, the scenario-battery
            # tables when the pack differs from the calibrated 198 kWh.
            if cfg.terminal_procedure:
                os.environ["RAMSIM_TERMINAL_PROC"] = "1"
            else:
                os.environ["RAMSIM_TERMINAL_PROC"] = "0"
            # not rounded to 2 decimals: 309.375 kWh is scale 1.5625 (the
            # *_b156 tables), and 1.56 would fly a slightly different pack
            scale = round(cfg.battery_kwh / 198.0, 4) if cfg.vehicle == "joby" else 1.0
            if abs(scale - 1.0) > 1e-9:
                os.environ["RAMSIM_BATTERY_SCALE"] = f"{scale:.6g}"
            else:
                os.environ.pop("RAMSIM_BATTERY_SCALE", None)
            net = load_network(cfg.network)
            model = build_vehicle(cfg)
            if schedule is not None:
                self._sched = schedule
            sched = self._sched if self._sched else generated_schedule(cfg, net, model)
            with self._lock:
                self.config, self._net = cfg, net
                self._live = prepare_live_run(cfg, net, model, sched)
                self._err = ""
        except Exception as e:                      # surface it, never die silently
            with self._lock:
                self._err = f"{type(e).__name__}: {e}"

    def import_schedule(self, rows: List[dict]) -> int:
        """Accept a filed schedule: [{departure_s, origin, destination, initial_soc}]."""
        sched = []
        for r in rows:
            sched.append((float(r.get("departure_s", r.get("t", 0.0))),
                          str(r.get("origin", r.get("o"))).upper(),
                          str(r.get("destination", r.get("dest", r.get("d")))).upper(),
                          float(r.get("initial_soc", r.get("soc", 0.9)))))
        sched.sort(key=lambda s: s[0])
        self._sched = sched
        self.build()
        return len(sched)

    def clear_schedule(self):
        self._sched = None
        self.build()

    # -------------------------------------------------------------- lifecycle
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self.playing:
                with self._lock:
                    live = self._live
                    if live is not None and not live.complete:
                        # FRACTIONAL STEP BUDGET. This was max(1, round(...)),
                        # which forced at least one dt per tick and so pinned the
                        # display at 20/dt x real time -- 80x at dt = 4 s -- no
                        # matter how slow a speed was asked for, and rounded 0.75
                        # up to 1 so "60x" ran at 80x. Carrying the remainder
                        # makes every speed exact and lets the display run at or
                        # below real time, which is what a presentation needs.
                        self._budget += self.speed * 60.0 * TICK / live.sim.sp.dt
                        n = int(self._budget)
                        self._budget -= n
                        try:
                            if n:
                                live.advance(n)
                        except Exception as e:
                            self._err = f"{type(e).__name__}: {e}"
                            self.playing = False
                    elif live is not None:
                        self.playing = False
            time.sleep(max(0.0, TICK - (time.perf_counter() - t0)))

    def seek(self, t: float) -> None:
        """Advance the run to simulation time t (no-op if already past it)."""
        with self._lock:
            live = self._live
            if live is None:
                return
            n = int(max(0.0, t - live.sim.t) / live.sim.sp.dt)
            if n:
                live.advance(n)

    def shutdown(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    # ------------------------------------------------------------- geometry
    def geometry(self) -> Dict[str, Any]:
        with self._lock:
            live = self._live
            if live is None:
                return dict(kind="geometry", error=self._err, ports=[], legs=[],
                            networks=list(available()), config=asdict(self.config))
            sim = live.sim
            lat0, lon0 = sim.lat0, sim.lon0
            ports = []
            for code, n in sim.nodes.items():
                la, lo = to_ll(n.x, n.y, lat0, lon0)
                o = n.ops
                ports.append(dict(code=code, lat=la, lon=lo,
                                  fato=getattr(o, "n_fato", 1), tlof=getattr(o, "n_tlof", 0),
                                  gates=getattr(o, "n_gates", 0),
                                  chargers=getattr(o, "n_chargers", 0),
                                  slot_s=getattr(o, "fato_slot_s", 150.0)))
            fixes = []
            for name, fx in (getattr(self._net, "fixes", None) or {}).items():
                la, lo = getattr(fx, "lat", None), getattr(fx, "lon", None)
                if la is None:
                    continue
                # convention: a five-letter pronounceable name is an RNAV
                # waypoint; three letters is a ground navaid (VOR/VORTAC).
                fixes.append(dict(name=name, lat=la, lon=lo,
                                  kind="rnav" if len(name) >= 5 else "navaid"))
            legs, seen = [], set()
            for f in sim.flights:
                k = tuple(sorted((f.origin, f.dest)))
                if k in seen:
                    continue
                seen.add(k)
                a, b = sim.nodes[f.origin], sim.nodes[f.dest]
                la1, lo1 = to_ll(a.x, a.y, lat0, lon0)
                la2, lo2 = to_ll(b.x, b.y, lat0, lon0)
                legs.append(dict(a=[la1, lo1], b=[la2, lo2]))
            proc = self._procedure_geometry(sim) if sim.sp.terminal_procedure else []
            return dict(kind="geometry", network=self.config.network, error=self._err,
                        lat0=lat0, lon0=lon0, ports=ports, legs=legs, fixes=fixes, proc=proc,
                        networks=list(available()), config=asdict(self.config),
                        imported=bool(self._sched),
                        sep=dict(lateral=sim.sp.sep_lateral_m,
                                 vertical=getattr(sim.sp, "sep_vertical_m", 137.0)),
                        wind=self._wind_info(sim))

    # ------------------------------------------------------- terminal procedure
    def _procedure_geometry(self, sim) -> List[Dict[str, Any]]:
        """Per vertiport: final approach course, IAF, slotted pattern, exit
        window, gates and join legs, departure course -- in lat/lon, sent once."""
        lat0, lon0 = sim.lat0, sim.lon0
        ll = lambda x, y: [round(v, 6) for v in to_ll(x, y, lat0, lon0)]
        out = []
        for code, n in sim.nodes.items():
            c = sim._carousel(n)
            pat = [ll(*sim._cpose(n, i * c["Pl"] / 72)[:2]) for i in range(73)]
            win = [ll(*sim._cpose(n, i * c["sX"] / 8)[:2]) for i in range(9)]
            gates = []
            for g in ("A", "O"):
                gg = c["gates"][g]
                gates.append(dict(name=g, gate=ll(*sim._xy(n, *gg["gate"])),
                                  pre=ll(*sim._xy(n, *gg["pre"]))))
            psi = sim._dep_course(n)
            dep = [ll(n.x, n.y), ll(n.x + 2000 * math.cos(psi), n.y + 2000 * math.sin(psi))]
            out.append(dict(code=code, final=[ll(n.x, n.y), ll(n.iaf_x, n.iaf_y)],
                            iaf=ll(n.iaf_x, n.iaf_y), pattern=pat, exit=win,
                            gates=gates, dep=dep))
        return out

    def _procedure_state(self, sim) -> Dict[str, Any]:
        """Live slot positions and occupancy, per vertiport (level 0 and 1)."""
        lat0, lon0 = sim.lat0, sim.lon0
        slots = {}
        for code, n in sim.nodes.items():
            if not getattr(n, "slots", None):
                continue
            c = sim._carousel(n)
            row = []
            for k in range(c["N"]):
                x, y = sim._cpose(n, sim._slot_s(n, k, sim.t))[:2]
                la, lo = to_ll(x, y, lat0, lon0)
                occ = [int(lv[k] is not None) if k < len(lv) else 0 for lv in n.slots]
                row.append([round(la, 6), round(lo, 6)] + occ)
            slots[code] = row
        return slots

    @staticmethod
    def _stage(sim, f) -> str:
        """Procedure stage of an airborne flight, for display colour."""
        ph = f.phase.value
        if ph == "tma_hold":
            return "hold1" if (f.slot is not None and f.slot[1] > 0) else "hold0"
        if ph == "approach":
            return "final" if getattr(f, "appr_leg", 0) == 1 else "exit"
        if getattr(f, "term_wps", None):
            return "term"
        if ph in ("climb", "cruise") and not (f.dep_clear and f.dep_capfree):
            return "dep"
        return ""

    # ------------------------------------------------------------- conflicts
    def _live_pairs(self, sim) -> List[tuple]:
        """Pairs projected to lose separation -- computed here, READ ONLY.

        It must not call sim.detect(). That method records intrusions into
        `_intrusions`, emits intrusion events and updates `_min_sep`, so polling
        it at the display rate would detect near-misses the simulation's own
        coarser step would never have sampled, and inflate the violation count
        with artefacts of someone watching. The CPA arithmetic below is the same
        as the detector's, including using _ground_speed rather than Flight.gs,
        which is stale for anything holding or on approach.
        """
        air = [f for f in sim.flights if f.phase.value in AIRBORNE]
        n = len(air)
        if n < 2:
            return []
        sp = sim.sp
        gs = [sim._ground_speed(f) for f in air]
        V = [(gs[k] * math.cos(f.psi), gs[k] * math.sin(f.psi)) for k, f in enumerate(air)]
        out = []
        for i in range(n):
            for j in range(i + 1, n):
                a, b = air[i], air[j]
                if abs(a.z - b.z) >= getattr(sp, "sep_vertical_m", 137.0):
                    continue
                dx, dy = b.x - a.x, b.y - a.y
                vx, vy = V[j][0] - V[i][0], V[j][1] - V[i][1]
                vv = vx * vx + vy * vy
                tc = -(dx * vx + dy * vy) / vv if vv > 1e-9 else 0.0
                tc = min(max(tc, 0.0), sp.lookahead_s)
                cx, cy = dx + vx * tc, dy + vy * tc
                dc = math.hypot(cx, cy)
                if dc < sp.sep_lateral_m:
                    out.append((a, b, tc, dc))
        return out

    def explain(self, fid_a: int, fid_b: int, freeze: bool = True) -> Dict[str, Any]:
        """The full tactical picture for one pair, computed WITHOUT applying it.

        This is the probe: what MVP would command, who gives way and why, the
        bank the turn needs, and whether the energy gate would pass it. Every
        call here is pure -- dv_for, classify and give_way read state, and
        apply_dv is arithmetic -- so probing never perturbs the run.
        """
        # A probe must FREEZE the picture. At speed 20 the simulation advances
        # 1200 sim-seconds per wall-clock second, so a pair selected from one
        # snapshot has long since resolved or passed by the time the request
        # arrives -- which showed up as the pair list and the probe disagreeing
        # about the same encounter. Pausing makes the two consistent, and it is
        # how a probe is used anyway: stop, look, step on.
        if freeze:
            self.playing = False
        with self._lock:
            live = self._live
            if live is None:
                return {"error": "no scenario"}
            sim = live.sim
            byid = {f.fid: f for f in sim.flights}
            a, b = byid.get(fid_a), byid.get(fid_b)
            if a is None or b is None:
                return {"error": "aircraft not airborne"}
            lat0, lon0 = sim.lat0, sim.lon0
            tac = sim.tactical
            sp = sim.sp

            # geometry at closest point of approach, same extrapolation detect() uses
            drx, dry = b.x - a.x, b.y - a.y
            # _ground_speed, not Flight.gs: the latter is refreshed only by the
            # en-route propagation and is stale for holding and approach traffic,
            # which is exactly where this network's conflicts happen.
            ga, gb = sim._ground_speed(a), sim._ground_speed(b)
            avx, avy = ga * math.cos(a.psi), ga * math.sin(a.psi)
            bvx, bvy = gb * math.cos(b.psi), gb * math.sin(b.psi)
            vrx, vry = bvx - avx, bvy - avy
            vv = vrx * vrx + vry * vry
            t_cpa = -(drx * vrx + dry * vry) / vv if vv > 1e-9 else 0.0
            t_cpa = min(max(t_cpa, 0.0), sp.lookahead_s)
            dcx, dcy = drx + vrx * t_cpa, dry + vry * t_cpa
            d_cpa = math.hypot(dcx, dcy)

            R = getattr(tac, "protection_radius", sp.sep_lateral_m)
            resofach = getattr(tac, "resofach", 1.0)

            out: Dict[str, Any] = dict(
                a=self._ac_brief(a, lat0, lon0), b=self._ac_brief(b, lat0, lon0),
                t_cpa=round(t_cpa, 1), d_cpa=round(d_cpa, 1),
                sep_required=round(sp.sep_lateral_m, 1),
                R=round(R, 1), resofach=round(resofach, 3),
                R_eff=round(R * resofach, 1),
                dz=round(abs(a.z - b.z), 1),
                vert_sep=round(getattr(sp, "sep_vertical_m", 137.0), 1),
                horizon=round(sp.tactical_horizon_s, 1),
                lookahead=round(sp.lookahead_s, 1),
                resolver=getattr(tac, "name", "?"),
                # MVP's magnitude divides by time-to-CPA. Below a second or two
                # that is a singularity, not a command, and the simulator would
                # never call the resolver there -- it only resolves inside the
                # tactical horizon with time still to run.
                in_regime=bool(1.0 < t_cpa <= sp.tactical_horizon_s),
            )
            # CPA positions of each aircraft, for drawing
            out["a_cpa"] = list(to_ll(a.x + avx * t_cpa, a.y + avy * t_cpa, lat0, lon0))
            out["b_cpa"] = list(to_ll(b.x + bvx * t_cpa, b.y + bvy * t_cpa, lat0, lon0))

            # right of way: who gives way, and on what rule
            if hasattr(tac, "classify"):
                kind = tac.classify(a, b)
                out["geometry"] = kind
                out["rule"] = {"vertical": "the LOWER aircraft has right of way",
                               "head-on": "the SLOWER aircraft has right of way",
                               "crossing": "the aircraft on the RIGHT has right of way",
                               "same-track": "the LEADING aircraft has right of way"}.get(kind, "")
            if hasattr(tac, "give_way"):
                try:
                    giver, joins = tac.give_way(a, b, sim.t)
                    out["giver"] = giver.fid
                    out["other_joins"] = bool(joins)
                    out["grace_s"] = getattr(tac, "grace_s", None)
                except Exception:
                    pass

            # what MVP would command for the giver
            giver = byid.get(out.get("giver", fid_a), a)
            intruder = b if giver is a else a
            if hasattr(tac, "dv_for") and out["in_regime"]:
                try:
                    dv = tac.dv_for(giver, intruder, max(t_cpa, 1.0))
                    if dv:
                        out["dv"] = dict(x=round(dv[0], 2), y=round(dv[1], 2),
                                         z=round(dv[2], 2),
                                         mag=round(math.hypot(dv[0], dv[1]), 2))
                        trk, gs, vs = tac.apply_dv(giver, dv)
                        new_hdg = (90.0 - math.degrees(trk)) % 360.0
                        cur_hdg = (90.0 - math.degrees(giver.psi)) % 360.0
                        dpsi = ((new_hdg - cur_hdg + 180.0) % 360.0) - 180.0
                        out["command"] = dict(
                            hdg_now=round(cur_hdg, 1), hdg_new=round(new_hdg, 1),
                            turn_deg=round(dpsi, 1),
                            gs_now=round(giver.gs * 1.94384, 1),
                            gs_new=round(gs * 1.94384, 1),
                            dv_kt=round((gs - giver.gs) * 1.94384, 1), vs=round(vs, 2))
                        # kinematic gate: bank needed to make that turn in t_avail
                        t_av = max(t_cpa, 10.0)
                        omega = abs(math.radians(dpsi)) / t_av
                        bank = math.degrees(math.atan(gs * omega / 9.80665))
                        lim = math.degrees(sim.m.ac.bank_max)
                        out["kinematic"] = dict(
                            bank_needed=round(bank, 1), bank_limit=round(lim, 1),
                            clipped=bool(bank > lim),
                            note=("clipped at the bank limit and flown partially"
                                  if bank > lim else "flyable as commanded"))
                except Exception as e:
                    out["dv_error"] = f"{type(e).__name__}: {e}"
            return out

    @staticmethod
    def _ac_brief(f, lat0, lon0) -> Dict[str, Any]:
        la, lo = to_ll(f.x, f.y, lat0, lon0)
        return dict(id=f.fid, cs=f"RAM{f.fid + 1:03d}", lat=round(la, 6), lon=round(lo, 6),
                    hdg=round((90.0 - math.degrees(f.psi)) % 360.0, 1),
                    gs=round(f.gs * 1.94384, 1), alt=round(f.z, 1),
                    soc=round(f.soc * 100.0, 1), ph=f.phase.value,
                    o=f.origin, d=f.dest)

    # ------------------------------------------------------------- vertiport
    def vertiport(self, code: str, freeze: bool = False) -> Dict[str, Any]:
        """Everything happening at one vertiport: resource occupancy, the
        holding stack ordered the way the stack itself is ordered, the inbound
        and outbound queues with their requested and controlled times, and the
        FATO slot ribbon."""
        if freeze:
            self.playing = False
        with self._lock:
            live = self._live
            if live is None:
                return {"error": "no scenario"}
            sim, t = live.sim, live.sim.t
            node = sim.nodes.get(code)
            if node is None:
                return {"error": f"unknown vertiport {code!r}"}
            o = node.ops
            slot = getattr(o, "fato_slot_s", 150.0)
            n_fato = max(getattr(o, "n_fato", 1), 1)
            free = list(getattr(node, "fato_free_at", []) or [0.0] * n_fato)

            holding, inbound, outbound = [], [], []
            for f in sim.flights:
                ph = f.phase.value
                if f.dest == code and ph in AIRBORNE:
                    dist = math.hypot(sim.nodes[code].x - f.x, sim.nodes[code].y - f.y)
                    eta = t + dist / max(sim._ground_speed(f), 1.0)
                    row = dict(cs=f"RAM{f.fid + 1:03d}", id=f.fid, o=f.origin,
                               soc=round(f.soc * 100, 1), alt=round(f.z, 1),
                               phase=ph, dist_km=round(dist / 1000.0, 1),
                               eta=round(eta, 1), eta_in=round(eta - t, 1),
                               sta=round(f.sta, 1) if f.sta is not None else None,
                               # conformance: how far the projection is from the
                               # slot the strategic layer required
                               vs_rta=(round(eta - f.sta, 1) if f.sta is not None else None),
                               hold_min=round(f.hold_time / 60.0, 1))
                    if ph == "tma_hold":
                        row["level"] = int(getattr(f, "arr_level", 0) or 0)
                        # What the wind is doing to this orbit right now. The
                        # pattern is ground-referenced, so ground speed swings
                        # round it and the bank follows; kW is what that costs.
                        row["gs_kt"] = round(f.gs / 0.514444, 1)
                        row["bank_deg"] = round(abs(math.degrees(f.bank)), 1)
                        row["kw"] = round(f.p_now / 1000.0, 1)
                        # The number that decides whether this aircraft can wait
                        # its turn: holding left before the reserve, against the
                        # holding it could afford when it joined.
                        row["hold_left_min"] = round(sim.hold_left_s(f) / 60.0, 1)
                        row["hold_afford_min"] = (
                            round(f.hold_affordable_s / 60.0, 1)
                            if f.hold_affordable_s is not None else None)
                        holding.append(row)
                    else:
                        inbound.append(row)
                elif f.origin == code and f.t_dep_actual is None and not f.is_reposition:
                    if f.dep_time > t + 3600.0:
                        continue                      # beyond the useful horizon
                    outbound.append(dict(
                        cs=f"RAM{f.fid + 1:03d}", id=f.fid, d=f.dest,
                        requested=round(f.dep_time, 1),
                        ctd=round(f.ctd, 1) if f.ctd is not None else None,
                        delay_min=round(max(0.0, (f.ctd or f.dep_time) - f.dep_time) / 60.0, 1),
                        strat_min=round(f.strategic_delay_s / 60.0, 1),
                        ground_min=round(f.ground_delay / 60.0, 1),
                        state=f.ground_state or "waiting",
                        soc=round(f.soc * 100, 1)))
            # the stack is worked least-endurance first, so show it that way
            # Order by holding LEFT, not by SoC. They are not the same ordering:
            # burn rate varies with level and wind, so the lowest-charge aircraft
            # is not always the one that must come down first.
            holding.sort(key=lambda r: r.get("hold_left_min", 1e9))
            inbound.sort(key=lambda r: r["eta_in"])
            outbound.sort(key=lambda r: (r["ctd"] if r["ctd"] is not None else r["requested"]))

            # FATO slot ribbon: the next 16 slots per FATO, marked by what has
            # claimed them. An arrival claims the slot its STA falls in; a
            # departure the slot its CTD falls in.
            # Window the ribbon AROUND now, not forward from it: a controlled
            # departure time already past is the interesting case -- it means the
            # flight is held by something other than the strategic layer.
            n_slots, n_back = 18, 5
            t0 = math.floor(t / slot) * slot - n_back * slot
            ribbon = []
            for i in range(n_fato):
                cells = []
                for k in range(n_slots):
                    s0 = t0 + k * slot
                    past = s0 + slot <= t
                    busy = (i < len(free) and s0 <= free[i] < s0 + slot)
                    cells.append(dict(t=round(s0, 1),
                                      kind="busy" if busy else ("past" if past else "free")))
                ribbon.append(cells)
            for r in holding + inbound:
                if r.get("sta") is None:
                    continue
                k = int((r["sta"] - t0) // slot)
                if 0 <= k < n_slots:
                    ribbon[0][k] = dict(t=ribbon[0][k]["t"], kind="arr", cs=r["cs"])
            for r in outbound:
                if r.get("ctd") is None:
                    continue
                k = int((r["ctd"] - t0) // slot)
                if 0 <= k < n_slots:
                    lane = ribbon[min(1, n_fato - 1)]
                    if lane[k]["kind"] == "free":
                        lane[k] = dict(t=lane[k]["t"], kind="dep", cs=r["cs"])

            usable_kwh = sim.usable_j / 3.6e6
            return dict(code=code, t=round(t, 1),
                        caps=dict(fato=n_fato, tlof=getattr(o, "n_tlof", 0),
                                  gates=o.n_gates, chargers=o.n_chargers,
                                  slot_s=slot,
                                  accept_per_h=round(3600.0 * n_fato / slot, 1),
                                  arr_per_h=round(3600.0 * n_fato / slot / 2.0, 1)),
                        used=dict(gates=node.gates_used, chargers=node.chargers_used,
                                  resident=node.resident,
                                  fato_free_in=[round(max(0.0, x - t), 1) for x in free]),
                        holding=holding, inbound=inbound[:14], outbound=outbound[:14],
                        n_inbound=len(inbound), n_outbound=len(outbound),
                        ribbon=ribbon, slot_s=slot, usable_kwh=round(usable_kwh, 1),
                        now_slot=n_back)

    SAFETY_KINDS = ("intrusion", "reserve_breach", "hold_exhausted",
                    "los_energy", "los_kinematic", "los_no_tactical",
                    "divert_enroute", "divert_alternate")

    def safety(self, kinds=None) -> Dict[str, Any]:
        """Every safety event so far, in full: when, where, which aircraft.

        The counters say how many; this says which. An intrusion count of 34 is
        not actionable -- 34 intrusions, 29 of them inside 2 km of one vertiport
        between 06:40 and 07:10, is. Returned for the whole run to date rather
        than the last two minutes the scope shows, so it can be read during the
        run and exported after it.
        """
        with self._lock:
            live = self._live
            if live is None:
                return dict(kind="safety", rows=[], t=0.0, error=self._err)
            sim = live.sim
            lat0, lon0 = sim.lat0, sim.lon0
            want = set(kinds) if kinds else set(self.SAFETY_KINDS)
            rows = []
            for e in sim.events:
                k = e.get("kind")
                if k not in want:
                    continue
                x, y = e.get("x"), e.get("y")
                la, lo = (to_ll(x, y, lat0, lon0) if x is not None and y is not None
                          else (None, None))
                fid = e.get("fid")
                oth = e.get("other")
                rows.append(dict(
                    kind=k, t=round(e["t"], 1),
                    clock=_hhmmss(e["t"]),
                    cs=(f"RAM{int(fid) + 1:03d}" if fid is not None else None),
                    other_cs=(f"RAM{int(oth) + 1:03d}" if oth is not None else None),
                    fid=fid, other=oth,
                    lat=(round(la, 6) if la is not None else None),
                    lon=(round(lo, 6) if lo is not None else None),
                    alt_m=(round(e["z"], 1) if e.get("z") is not None else None),
                    phase=e.get("phase"),
                    sep_m=e.get("sep_m"), sep_z_m=e.get("sep_z_m"),
                    geometry=e.get("geometry"),
                    soc=e.get("soc"), reason=e.get("divert_reason"),
                    near=self._nearest_port(sim, x, y),
                ))
            return dict(kind="safety", t=round(sim.t, 1), rows=rows,
                        n=len(rows), error=self._err)

    @staticmethod
    def _nearest_port(sim, x, y):
        """Which vertiport this happened at, and how far out -- the single most
        useful column, because terminal and en-route events need different fixes."""
        if x is None or y is None or not sim.nodes:
            return None
        code, d = min(((c, math.hypot(n.x - x, n.y - y))
                       for c, n in sim.nodes.items()), key=lambda r: r[1])
        return dict(code=code, km=round(d / 1000.0, 2))

    @staticmethod
    def _wind_info(sim) -> Dict[str, Any]:
        """What was actually DRAWN, not what was asked for. mean_speed_ms is a
        Weibull scale, so a realisation can sit well either side of it; showing
        the request would misreport the conditions being flown."""
        w = getattr(sim.sp, "wind", None)
        margin = getattr(sim.sp, "headwind_margin_ms", 0.0)
        if w is None:
            return dict(on=False, margin_kt=round(margin / 0.514444, 1))
        s = w.summary()
        # the gust process moves, so report the instantaneous vector too
        wx, wy = w.vector(getattr(sim.sp, "fl_base_m", 450.0))
        return dict(on=True, seed=s["seed"],
                    drawn_kt=round(s["speed_ref_kt"], 1),
                    dir_deg=round(s["direction_deg"], 1),
                    gust_sigma_ms=round(s["turbulence_sigma_ms"], 2),
                    now_kt=round(math.hypot(wx, wy) / 0.514444, 1),
                    now_dir_deg=round((90.0 - math.degrees(math.atan2(wy, wx))) % 360.0, 1),
                    margin_kt=round(margin / 0.514444, 1))

    # ---------------------------------------------------------------- state
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            live = self._live
            if live is None:
                return dict(kind="state", error=self._err, ac=[], events=[],
                            t=0, playing=False, stats={})
            sim = live.sim
            lat0, lon0 = sim.lat0, sim.lon0
            ac = []
            for f in sim.flights:
                ph = f.phase.value
                if ph not in AIRBORNE:
                    continue
                la, lo = to_ll(f.x, f.y, lat0, lon0)
                ac.append(dict(
                    id=f.fid, cs=f"RAM{f.fid + 1:03d}", lat=round(la, 6), lon=round(lo, 6),
                    vx=round(f.gs * math.cos(f.psi), 2), vy=round(f.gs * math.sin(f.psi), 2),
                    hdg=round((90.0 - math.degrees(f.psi)) % 360.0, 1), alt=round(f.z, 1),
                    gs=round(f.gs * 1.94384, 1), soc=round(f.soc * 100.0, 1), ph=ph,
                    o=f.origin, d=f.dest, res=f.n_resolutions,
                    hold=round(f.hold_time / 60.0, 1), kw=round(f.p_now / 1000.0, 1),
                    bank=round(math.degrees(f.bank), 1),
                    st=self._stage(sim, f) if sim.sp.terminal_procedure else ""))
            ev = []
            for e in sim.events[-200:]:
                if e.get("kind") in ("intrusion", "resolved", "resolution_saturated") \
                        and sim.t - e["t"] < 120.0:
                    la, lo = to_ll(e["x"], e["y"], lat0, lon0)
                    ev.append(dict(kind=e["kind"], lat=round(la, 6), lon=round(lo, 6),
                                   age=round(sim.t - e["t"], 1), fid=e.get("fid"),
                                   other=e.get("other"), sep=e.get("sep_m"),
                                   geom=e.get("geometry")))
            # per-vertiport live load
            ports = {}
            for f in sim.flights:
                if f.phase.value in AIRBORNE:
                    ports.setdefault(f.dest, {"inbound": 0, "holding": 0})
                    ports[f.dest]["inbound"] += 1
                    if f.phase.value == "tma_hold":
                        ports[f.dest]["holding"] += 1
            pairs = []
            for (fa, fb, tc, dc) in self._live_pairs(sim)[:12]:
                if tc <= sim.sp.tactical_horizon_s * 2.0:
                    pairs.append(dict(a=fa.fid, b=fb.fid,
                                      acs=f"RAM{fa.fid + 1:03d}", bcs=f"RAM{fb.fid + 1:03d}",
                                      t_cpa=round(tc, 1), d_cpa=round(dc, 1)))
            pairs.sort(key=lambda p: p["t_cpa"])
            s = sim.summary()
            return dict(kind="state", t=round(sim.t, 1), playing=self.playing, pairs=pairs,
                        wind=self._wind_info(sim),
                        speed=self.speed, complete=bool(live.complete), error=self._err,
                        ac=ac, events=ev, ports=ports,
                        slots=self._procedure_state(sim) if sim.sp.terminal_procedure else {},
                        stats=dict(airborne=len(ac), filed=s.get("n_flights", 0),
                                   done=s.get("n_done", 0),
                                   intrusions=s.get("n_intrusions", 0),
                                   resolutions=s.get("n_resolutions", 0),
                                   hold_min=round(s.get("mean_hold_s", 0) / 60.0, 2),
                                   # conditional on having held -- mean_hold_s is
                                   # diluted by the majority that never hold
                                   held=s.get("n_held", 0),
                                   hold_mean_min=s.get("hold_mean_min", 0.0),
                                   hold_max_min=s.get("hold_max_min", 0.0),
                                   hold_kwh=s.get("hold_kwh_mean", 0.0),
                                   hold_pack_pct=round(
                                       100.0 * s.get("hold_pack_frac", 0.0), 1),
                                   hold_endurance_min=s.get("hold_endurance_full_min", 0.0),
                                   exhausted=s.get("n_hold_exhausted", 0),
                                   gdelay_min=round(s.get("mean_ground_delay_s", 0) / 60.0, 2)))
