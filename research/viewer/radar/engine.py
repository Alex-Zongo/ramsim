"""
engine.py -- the simulation, running free of the display.

WHY THIS EXISTS. The Streamlit viewer advanced the simulation inside the page
render: every tick called `live.advance()` and then rebuilt a Plotly figure from
scratch, and Streamlit re-ran the whole script to show it. That is not an
animation, it is a slideshow -- which is exactly what "showing images every
time step" looks like.

Here the simulation owns its own thread and runs at whatever wall-clock rate the
speed control asks for. It publishes a compact state snapshot; the browser
interpolates between snapshots and draws at its own refresh rate. Sim tick and
frame rate are decoupled, so 4-second simulation steps still render as motion.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# research/viewer/radar/engine.py -> up FOUR levels to the repo root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "research", "viewer"))

from ramsim.networks import available, load_network                   # noqa: E402
from web_dashboard.scenario import (ScenarioConfig, build_vehicle,     # noqa: E402
                                    generated_schedule, prepare_live_run)

R_EARTH = 6371000.0
AIRBORNE = {"climb", "cruise", "descent", "tma_hold", "approach"}


def enu_to_ll(x: float, y: float, lat0: float, lon0: float):
    """Inverse of network_sim.to_enu, so the display can place a metre-frame
    position on a web-mercator tile map."""
    lat = lat0 + math.degrees(y / R_EARTH)
    lon = lon0 + math.degrees(x / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


@dataclass
class Engine:
    """Owns one live run and the thread that advances it."""
    config: ScenarioConfig = field(default_factory=ScenarioConfig)
    speed: float = 1.0           # simulation seconds per wall-clock second, x60
    playing: bool = False
    _live: Any = None
    _net: Any = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _thread: Optional[threading.Thread] = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _seq: int = 0

    # ---------------------------------------------------------------- lifecycle
    def build(self, **overrides) -> None:
        """(Re)build the scenario. Safe to call while running."""
        self.pause()
        cfg = ScenarioConfig(**{**asdict(self.config), **overrides})
        net = load_network(cfg.network)
        model = build_vehicle(cfg)
        sched = generated_schedule(cfg, net, model)
        with self._lock:
            self.config = cfg
            self._net = net
            self._live = prepare_live_run(cfg, net, model, sched)
            self._seq = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        TICK = 1.0 / 20.0                     # advance the sim 20x a second
        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self.playing:
                with self._lock:
                    live = self._live
                    if live is not None and not live.complete:
                        # how much SIM time this wall-clock tick is worth
                        sim_seconds = self.speed * 60.0 * TICK
                        n = max(1, int(round(sim_seconds / live.sim.sp.dt)))
                        live.advance(n)
                        self._seq += 1
                    elif live is not None and live.complete:
                        self.playing = False
            time.sleep(max(0.0, TICK - (time.perf_counter() - t0)))

    def play(self):  self.playing = True
    def pause(self): self.playing = False

    def shutdown(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    # ------------------------------------------------------------------- state
    def geometry(self) -> Dict[str, Any]:
        """Everything that does not change tick to tick: vertiports, routes,
        the airspace band. Sent once per scenario, not per frame."""
        with self._lock:
            live, net = self._live, self._net
            if live is None:
                return {}
            sim = live.sim
            lat0, lon0 = sim.lat0, sim.lon0
            ports = []
            for code, n in sim.nodes.items():
                la, lo = enu_to_ll(n.x, n.y, lat0, lon0)
                o = n.ops
                ports.append(dict(code=code, lat=la, lon=lo, x=n.x, y=n.y,
                                  fato=getattr(o, "n_fato", 1),
                                  tlof=getattr(o, "n_tlof", 0),
                                  gates=getattr(o, "n_gates", 0),
                                  chargers=getattr(o, "n_chargers", 0)))
            legs = []
            seen = set()
            for f in sim.flights:
                k = (f.origin, f.dest)
                if k in seen:
                    continue
                seen.add(k)
                a, b = sim.nodes[f.origin], sim.nodes[f.dest]
                legs.append(dict(o=f.origin, d=f.dest,
                                 **dict(zip(("alat", "alon"), enu_to_ll(a.x, a.y, lat0, lon0))),
                                 **dict(zip(("blat", "blon"), enu_to_ll(b.x, b.y, lat0, lon0)))))
            return dict(kind="geometry", network=self.config.network,
                        lat0=lat0, lon0=lon0, ports=ports, legs=legs,
                        networks=list(available()),
                        config=asdict(self.config))

    def snapshot(self) -> Dict[str, Any]:
        """One frame of live state. Carries VELOCITY as well as position so the
        browser can dead-reckon between frames instead of teleporting."""
        with self._lock:
            live = self._live
            if live is None:
                return {}
            sim = live.sim
            lat0, lon0 = sim.lat0, sim.lon0
            ac = []
            for f in sim.flights:
                ph = f.phase.value
                if ph not in AIRBORNE:
                    continue
                la, lo = enu_to_ll(f.x, f.y, lat0, lon0)
                ac.append(dict(
                    id=f.fid, cs=f"RAM{f.fid + 1:03d}",
                    lat=round(la, 6), lon=round(lo, 6),
                    # ground velocity components [m/s], for dead reckoning
                    vx=round(f.gs * math.cos(f.psi), 2),
                    vy=round(f.gs * math.sin(f.psi), 2),
                    hdg=round(math.degrees(f.psi) % 360.0, 1),
                    alt=round(f.z, 1), gs=round(f.gs * 1.94384, 1),
                    soc=round(f.soc * 100.0, 1), ph=ph,
                    o=f.origin, d=f.dest,
                    res=f.n_resolutions, hold=round(f.hold_time / 60.0, 1),
                    kw=round(f.p_now / 1000.0, 1),
                ))
            # live conflicts, for the probe
            conf = []
            for ev in sim.events[-120:]:
                if ev.get("kind") in ("intrusion", "resolved") and sim.t - ev["t"] < 90.0:
                    la, lo = enu_to_ll(ev["x"], ev["y"], lat0, lon0)
                    conf.append(dict(kind=ev["kind"], lat=round(la, 6), lon=round(lo, 6),
                                     age=round(sim.t - ev["t"], 1), fid=ev.get("fid")))
            s = sim.summary()
            return dict(kind="state", seq=self._seq, t=round(sim.t, 1),
                        playing=self.playing, speed=self.speed,
                        complete=bool(live.complete), dt=sim.sp.dt,
                        ac=ac, conflicts=conf,
                        stats=dict(airborne=len(ac),
                                   filed=s.get("n_flights", 0),
                                   done=s.get("n_done", 0),
                                   intrusions=s.get("n_intrusions", 0),
                                   resolutions=s.get("n_resolutions", 0),
                                   hold_min=round(s.get("mean_hold_s", 0) / 60.0, 2),
                                   gdelay_min=round(s.get("mean_ground_delay_s", 0) / 60.0, 2)))
