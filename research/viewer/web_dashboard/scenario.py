"""Scenario definitions and adapters around the production simulator.

This module deliberately contains no Streamlit code.  The same scenario runner can
therefore be exercised by tests, notebooks, or a future API without importing a UI.
"""
from __future__ import annotations

import copy
import io
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ramsim.build_models import build_joby, build_nasa, build_paper_ref
from ramsim.deconfliction import (
    BlueSkyMVP,
    MeteringFixCapacityAwareStrategic,
    MVPResolver,
    NullStrategic,
    NullTactical,
    RationBySchedule,
    RightOfWayMVP,
    VertiportCapacityAwareStrategic,
)
from ramsim.network_sim import NetworkSim, SimParams, build_schedule, load_agent_schedule
from ramsim.networks import load_network


@dataclass(frozen=True)
class ScenarioConfig:
    network: str = "tn"
    vehicle: str = "joby"
    strategic: str = "rbs"
    tactical: str = "right-of-way"
    duration_h: float = 2.0
    demand_per_h: float = 30.0
    initial_soc: float = 0.90
    battery_kwh: float = 198.0
    reserve_min: float = 20.0
    cruise_speed_kt: float = 112.0
    dt_s: float = 4.0
    track_every_s: float = 8.0
    lateral_sep_m: float = 600.0
    vertical_sep_m: float = 137.0
    lookahead_s: float = 180.0
    tactical_horizon_s: float = 60.0
    max_ground_delay_min: float = 30.0
    seed: int = 0
    # --- wind. Two independent mechanisms, deliberately not merged ---
    # A REALISATION is a physical field: Weibull speed, von Mises direction,
    # 1/7-power shear, Ornstein-Uhlenbeck gusts, resolved against each leg's
    # course through the wind triangle, so a leg and its return are affected
    # oppositely. A MARGIN is a flat scalar penalty regardless of heading --
    # the sizing convention of AIAA 2023-0548, right for sizing and wrong for
    # operations. Zero mean speed means still air.
    wind_mean_kt: float = 0.0
    wind_dir_deg: float = -1.0          # <0 = no prevailing direction
    wind_kappa: float = 2.0             # von Mises concentration
    wind_turbulence: float = 0.12       # gust sigma as a fraction of mean
    wind_gust_s: float = 60.0
    wind_shear: bool = True
    wind_seed: int = 0
    headwind_margin_kt: float = 0.0
    # --- terminal procedure (IAF, one final approach course, slotted holding
    # pattern, gates by direction of arrival, exit window; docs/TERMINAL_PROCEDURE.md).
    # The SciTech paper's default; the TIGAR display turns it on at start-up.
    terminal_procedure: bool = True
    iaf_dist_m: float = 4000.0


@dataclass
class SimulationResult:
    config: ScenarioConfig
    network: Any
    model: Any
    schedule: list[tuple]
    summary: dict
    tracks: pd.DataFrame
    events: pd.DataFrame
    executed: pd.DataFrame
    timeline: pd.DataFrame
    nodes: pd.DataFrame


@dataclass
class LiveRun:
    """A browser-owned incremental execution of the production simulator."""
    config: ScenarioConfig
    network: Any
    model: Any
    schedule: list[tuple]
    sim: NetworkSim
    t_end: float

    @property
    def complete(self) -> bool:
        return self.sim.t >= self.t_end

    def advance(self, n_steps: int) -> None:
        remaining = max(math.ceil((self.t_end - self.sim.t) / self.sim.sp.dt), 0)
        self.sim.advance(min(n_steps, remaining))

    def active(self) -> pd.DataFrame:
        phases = {"climb", "cruise", "descent", "tma_hold", "approach"}
        rows = []
        for f in self.sim.flights:
            if f.phase.value not in phases:
                continue
            rows.append({
                "fid": f.fid, "callsign": f"RAM{f.fid + 1:03d}",
                "origin": f.origin, "destination": f.dest,
                "x": f.x, "y": f.y, "z": f.z, "phase": f.phase.value,
                "soc": f.soc, "speed_ms": f.v, "heading_rad": f.psi,
                "bank_deg": math.degrees(f.bank), "power_kw": f.p_now / 1000.0,
                "resolutions": f.n_resolutions, "hold_min": f.hold_time / 60.0,
            })
        return pd.DataFrame(rows)

    def result(self) -> SimulationResult:
        nodes = self.sim.node_xy().merge(
            network_table(self.network)[["code", "name", "lat", "lon"]],
            on="code", how="left",
        )
        return SimulationResult(
            config=self.config, network=self.network, model=self.model,
            schedule=self.schedule, summary=self.sim.summary(),
            tracks=self.sim.tracks_df(), events=self.sim.events_df(),
            executed=self.sim.executed_schedule(), timeline=self.sim.log_df(), nodes=nodes,
        )


def build_vehicle(config: ScenarioConfig):
    if config.vehicle == "joby":
        # battery_kwh is the pack actually flown; build_joby multiplies by the
        # RAMSIM_BATTERY_SCALE scenario factor (used to pick the matching
        # leg-energy tables), so divide it out here.
        from ramsim.vehicle.build import battery_scale
        model = build_joby(
            battery_kwh=config.battery_kwh / battery_scale(),
            reserve_min_cruise=config.reserve_min,
        )
    elif config.vehicle == "nasa":
        model = build_nasa()
        model.bat.capacity_kwh = config.battery_kwh
        model.bat.reserve_min_cruise = config.reserve_min
    elif config.vehicle == "paper":
        model = build_paper_ref()
        model.bat.capacity_kwh = config.battery_kwh
        model.bat.reserve_min_cruise = config.reserve_min
    else:
        raise ValueError(f"unknown vehicle {config.vehicle!r}")
    model.ac.v_cruise = config.cruise_speed_kt * 0.514444
    return model


def strategic_policy(name: str):
    return {
        "none": NullStrategic,
        "state-based": VertiportCapacityAwareStrategic,
        "rbs": RationBySchedule,
        "intersection": MeteringFixCapacityAwareStrategic,
    }[name]()


def tactical_policy(name: str):
    return {
        "none": NullTactical,
        "right-of-way": RightOfWayMVP,
        "cooperative-mvp": BlueSkyMVP,
        "lateral-offset": MVPResolver,
    }[name]()


def network_table(net) -> pd.DataFrame:
    rows = []
    for code, vp in net.vertiports.items():
        ops = net.ops_for(code)
        rows.append(
            dict(
                code=code,
                name=vp.name or code,
                lat=vp.lat,
                lon=vp.lon,
                n_fato=ops.n_fato,
                n_gates=ops.n_gates,
                n_chargers=ops.n_chargers,
                siso=vp.siso,
                staging=vp.staging,
            )
        )
    return pd.DataFrame(rows)


def apply_network_table(net, table: pd.DataFrame):
    """Return a scenario-local copy with the designer's resource edits applied."""
    edited = copy.deepcopy(net)
    for row in table.to_dict("records"):
        code = str(row["code"])
        if code not in edited.vertiports:
            continue
        vp = edited.vertiports[code]
        vp.n_fato = max(1, int(row["n_fato"]))
        vp.n_gates = max(1, int(row["n_gates"]))
        vp.n_chargers = max(0, min(int(row["n_chargers"]), vp.n_gates))
        vp.siso = bool(row["siso"])
        vp.staging = bool(row["staging"])
    return edited


def generated_schedule(config: ScenarioConfig, net, model) -> list[tuple]:
    return build_schedule(
        rate_per_hr=config.demand_per_h,
        hours=config.duration_h,
        max_leg_km=model.max_range_km(soc0=config.initial_soc),
        soc_mean=config.initial_soc,
        soc_sd=0.0,
        seed=config.seed,
        net=net,
        model=model,
        routed=bool(net.routes),
    )


def uploaded_schedule(
    content: bytes,
    filename: str,
    net,
    model,
    csv_time_unit: str = "minutes",
) -> list[tuple]:
    """Accept the study's agent JSON or a simple one-row-per-flight CSV."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".json":
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp.write(content)
            path = tmp.name
        try:
            schedule, _, _ = load_agent_schedule(path, net=net, model=model)
            return schedule
        finally:
            os.unlink(path)
    if suffix != ".csv":
        raise ValueError("schedule must be a .json or .csv file")

    frame = pd.read_csv(io.BytesIO(content))
    aliases = {
        "origin": ("origin", "orig"),
        "destination": ("destination", "dest", "requested_dest"),
        "departure": ("departure_time", "dep_time", "requested_dep_s"),
        "soc": ("soc", "initial_soc", "soc_dep"),
    }
    found = {}
    for key, choices in aliases.items():
        found[key] = next((c for c in choices if c in frame.columns), None)
    missing = [k for k in ("origin", "destination", "departure") if not found[k]]
    if missing:
        raise ValueError(f"CSV is missing columns for: {', '.join(missing)}")
    scale = 60.0 if csv_time_unit == "minutes" else 1.0
    out = []
    for row in frame.to_dict("records"):
        origin, dest = str(row[found["origin"]]), str(row[found["destination"]])
        if origin not in net.codes or dest not in net.codes:
            raise ValueError(f"unknown O-D code {origin}-{dest} for {net.name}")
        soc = float(row[found["soc"]]) if found["soc"] else 0.90
        out.append((float(row[found["departure"]]) * scale, origin, dest, soc))
    return sorted(out)


def uploaded_network(content: bytes):
    """Validate and load a complete user-edited network YAML as scenario data."""
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as tmp:
        tmp.write(content)
        path = tmp.name
    try:
        net = load_network(path)
        errors = net.check_structure()
        if errors:
            raise ValueError("Network structure is invalid: " + "; ".join(errors))
        return net
    finally:
        os.unlink(path)


def run_scenario(config: ScenarioConfig, net, model, schedule: list[tuple]) -> SimulationResult:
    live = prepare_live_run(config, net, model, schedule)
    live.advance(math.ceil(live.t_end / config.dt_s) + 1)
    return live.result()


def _wind_field(config: ScenarioConfig):
    """A wind realisation for this scenario, or None for still air."""
    if config.wind_mean_kt <= 0.0:
        return None
    from ramsim.wind import WindField, WindParams
    return WindField(
        params=WindParams(
            mean_speed_ms=config.wind_mean_kt * 0.514444,
            prevailing_deg=(None if config.wind_dir_deg < 0 else config.wind_dir_deg),
            direction_concentration=config.wind_kappa,
            turbulence_intensity=config.wind_turbulence,
            gust_timescale_s=config.wind_gust_s,
            shear=bool(config.wind_shear)),
        seed=config.wind_seed, dt=config.dt_s)


def prepare_live_run(config: ScenarioConfig, net, model, schedule: list[tuple]) -> LiveRun:
    """Construct and start a model that a UI can advance without blocking."""
    sp = SimParams(
        dt=config.dt_s,
        sep_lateral_m=config.lateral_sep_m,
        sep_vertical_m=config.vertical_sep_m,
        lookahead_s=config.lookahead_s,
        tactical_horizon_s=config.tactical_horizon_s,
        max_ground_delay_s=config.max_ground_delay_min * 60.0,
        record_tracks=True,
        track_every_s=config.track_every_s,
        wind=_wind_field(config),
        headwind_margin_ms=config.headwind_margin_kt * 0.514444,
        terminal_procedure=bool(config.terminal_procedure),
        iaf_dist_m=config.iaf_dist_m,
    )
    sim = NetworkSim(
        model,
        sp=sp,
        seed=config.seed,
        strategic=strategic_policy(config.strategic),
        tactical=tactical_policy(config.tactical),
        net=net,
    )
    last_dep = max((row[0] for row in schedule), default=0.0)
    t_end = max(config.duration_h * 3600.0, last_dep) + 90.0 * 60.0
    sim.start(schedule, log_every=60.0)
    return LiveRun(config, net, model, schedule, sim, t_end)


def scenario_yaml(config: ScenarioConfig, net) -> str:
    """Portable manifest of every UI-controlled assumption and resource edit."""
    doc = {
        "scenario": asdict(config),
        "vertiports": network_table(net).to_dict("records"),
        "note": "Load the named canonical network, then apply these per-vertiport overrides.",
    }
    return yaml.safe_dump(doc, sort_keys=False)


def power_sweep(model, altitude_m: float, v_lo_kt: float = 45, v_hi_kt: float = 170):
    rows = []
    for speed_kt in [v_lo_kt + i * (v_hi_kt - v_lo_kt) / 50 for i in range(51)]:
        v = speed_kt * 0.514444
        try:
            result = model.evaluate(max(altitude_m, 1.0), v, 0, 0, 0, 0.6)
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        rows.append(
            {
                "speed_kt": speed_kt,
                "pack_power_kw": result["p_drawn"] / 1000.0,
                "shaft_power_kw": result["p_shaft_used"] / 1000.0,
            }
        )
    return pd.DataFrame(rows)
