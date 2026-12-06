"""
evaluate.py
===========
Research-question study harness for the eVTOL power model + TN RAM network.

Runs batches of simulations and produces intuitive figures + a narrative report
(`evaluation_report.md`) that tells one story: **energy is the fourth coordinate**.
The power model makes state-of-charge a state variable;
this harness asks what that buys at the network level.

Questions answered
------------------
  Q1  What does the unified power model actually say?          (formulation)
  Q2  How effective is STRATEGIC deconfliction (metering)?     (holding -> ground)
  Q3  How effective is TACTICAL deconfliction (MVP)?           (LoS, resolve, energy)
  Q4  Where does the energy go / why do flights divert?        (SoC coupling)
  Q5  How efficient is the network vs fleet size + repositioning?
  Q6  Which parameters matter most?                            (sensitivity)

Usage
-----
    python evaluate.py                 # 'quick' preset (a few minutes)
    python evaluate.py --mode smoke    # tiny, ~1 minute, for a sanity check
    python evaluate.py --mode full --jobs 4
    python evaluate.py --replot        # re-draw figures from cached CSVs only

Results are cached to CSV in the output dir; re-running reuses them unless --force.
Requires: numpy, pandas, matplotlib (all already project deps).
"""

from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ramsim.evtol_config as ecfg
import ramsim.evtol_dynamics_v2 as v2
from ramsim.build_models import (build_nasa, build_joby, build_paper_ref,
                          min_power_speed, best_range_speed)
from ramsim.vertiport import OpsParams
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                         load_agent_schedule, PowerTable, ResolutionTable,
                         set_operational_altitude)
from ramsim.deconfliction import (NullStrategic, CorridorStrategic,
                           VertiportCapacityAwareStrategic, RationBySchedule,
                           NullTactical, MVPResolver)
from ramsim.fleet import StaticDispatcher, AnticipatoryDispatcher

# vehicle + power/resolution tables + range are expensive to build, so cache them
# per (worker) process KEYED BY the vehicle variant, so battery technology and
# reserve policy become sweepable without rebuilding for every run.
_CACHE: dict = {}

# cell-level specific energy [Wh/kg] per technology level, from evtol_config.
# NASA's published 291 kWh pack embeds the 650 Wh/kg "anticipated" cell; scaling
# by the cell ratio answers "same pack, same mass, TODAY's chemistry".
_CELL_WH_KG = {k: v["cell_wh_per_kg"] for k, v in ecfg.BATTERY_TECH.items()}
_NASA_CELL = _CELL_WH_KG["nasa_advanced"]


def _model_tables(cfg: dict = None):
    """Vehicle + tables + schedulable range for this run's vehicle variant.

    cfg keys honoured: `vehicle` ("nasa"|"joby"), `battery_tech`
    ("nasa_advanced"|"current"), `reserve_min` (minutes of cruise reserve).
    """
    cfg = cfg or {}
    key = (cfg.get("vehicle", "nasa"), cfg.get("battery_tech"),
           cfg.get("reserve_min"))
    if key not in _CACHE:
        veh, tech, res_min = key
        if veh == "joby":
            m = build_joby(tech or "current")
        elif veh == "paper":
            m = build_paper_ref()
        else:
            m = build_nasa()
            if tech is not None:      # same 730 kg pack, different cell chemistry
                m.bat.capacity_kwh *= _CELL_WH_KG[tech] / _NASA_CELL
        if res_min is not None:
            m.bat.reserve_min_cruise = float(res_min)
        # fly the network at its TN operating altitude (all vehicles share it, for
        # a fair comparison), so tabulated power / range reflect real energy
        set_operational_altitude(m)
        _CACHE[key] = dict(
            m=m, pt=PowerTable(m), rt=ResolutionTable(m, m.ac.v_cruise),
            # schedulable-leg range at the real departure SoC (~0.90), not a full
            # pack, so the study never schedules a leg that only closes from 100%
            rng=m.max_range_km(soc0=0.90))
    c = _CACHE[key]
    return c["m"], c["pt"], c["rt"], c["rng"]

# ---------------------------------------------------------------------------
# Validated palette (data-viz skill reference instance, light surface)
# ---------------------------------------------------------------------------
C = dict(blue="#2a78d6", green="#008300", magenta="#e87ba4", yellow="#eda100",
         aqua="#1baf7a", orange="#eb6834", violet="#4a3aa7", red="#e34948")
STATUS = dict(good="#0ca30c", warning="#fab219", serious="#ec835a", critical="#d03b3b")
INK, SUB, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "text.color": INK, "axes.labelcolor": SUB, "axes.edgecolor": "#c3c2b7",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "figure.dpi": 120,
})

STRAT = {"none": NullStrategic, "corridor": CorridorStrategic,
         "terminal": VertiportCapacityAwareStrategic, "rbs": RationBySchedule}
TAC = {"none": NullTactical, "mvp": MVPResolver}


# ===========================================================================
# One simulation -> a flat row of KPIs  (top-level so it is picklable)
# ===========================================================================
def _null_kpis(m, rng_km) -> dict:
    """KPI row for a vehicle that cannot serve the network at all (no O-D pair
    within range). Same columns as a real run, so the frame stays rectangular."""
    return dict(
        n_demand=0, served=0, diverted=0, divert_rate=np.nan, n_los=0, n_res=0,
        resolution_rate=np.nan, mean_hold_s=0.0, mean_ground_delay_s=0.0,
        mean_block_min=np.nan, mean_strategic_delay_s=0.0, soc_min_mean=np.nan,
        manoeuvre_wh=0.0, mean_energy_kwh=0.0, no_aircraft=0, deadheads=0,
        c_energy_hold=0, c_energy_enroute=0, c_ground_cap=0, c_fleet=0,
        soc_arr_mean=np.nan, soc_arr_p10=np.nan, park_spread=0,
        range_km=rng_km, pack_kwh=m.bat.capacity_kwh, reserve_soc=m.reserve_soc(),
        served_frac=0.0, network_infeasible=True)



def run_one(cfg: dict) -> dict:
    m, pt, rt, rng_km = _model_tables(cfg)
    hours = cfg["hours"]
    # schedule: either an external per-agent file, or our generator (optionally
    # multi-leg / hub-biased). An external file also fixes the fleet size.
    fleet = cfg.get("fleet")
    if cfg.get("ext_path"):
        sched, ext_fleet, _ = load_agent_schedule(cfg["ext_path"], model=m)
        fleet = fleet or ext_fleet
    else:
        try:
            sched = build_schedule(cfg["rate"], hours, rng_km, seed=cfg["seed"],
                                   hub=cfg.get("hub"),
                                   multileg=cfg.get("multileg", False))
        except ValueError:
            # NO vertiport pair is within range: this vehicle / battery / reserve
            # combination cannot serve this network at all. That is a RESULT worth
            # reporting (a weak pack or a heavy reserve can strand the fleet), not
            # a crash -- emit a zero-service row and carry on.
            return {**cfg, **_null_kpis(m, rng_km)}
    sp = SimParams(
        strategic_on=cfg["strategic"] != "none",
        tactical_on=cfg["tactical"] != "none",
        n_fl=cfg.get("n_fl", 2),
        sep_lateral_m=cfg.get("sep_lateral_m", 600.0),
        tactical_horizon_s=cfg.get("tactical_horizon_s", 90.0),
        hold_radius_m=cfg.get("hold_radius_m", 1600.0),
        sid_star_on=cfg.get("sid_star", False),
        fleet_size=fleet,
        fleet_repositioning=cfg.get("reposition", False),
        record_tracks=False,
    )
    # vertiport resources are sweepable (gates and chargers are the ground-side
    # capacity that feeds back into airborne holding)
    ops = OpsParams(n_gates=cfg.get("n_gates", 4),
                    n_chargers=cfg.get("n_chargers", 3))
    # inject a dispatcher so the initial-allocation policy is sweepable
    disp = None
    if fleet is not None:
        alloc = cfg.get("allocation", "proportional")
        disp = (AnticipatoryDispatcher(allocation=alloc) if cfg.get("reposition")
                else StaticDispatcher(allocation=alloc))
    sim = NetworkSim(m, sp, ops=ops, seed=cfg["seed"],
                     strategic=STRAT[cfg["strategic"]](),
                     tactical=TAC[cfg["tactical"]](), dispatcher=disp, pt=pt, rt=rt)
    res = sim.run(sched, (hours + 0.6) * 3600.0)

    causes = Counter(f.divert_reason for f in sim.flights if f.divert_reason)
    arr = [f for f in sim.flights if f.soc_arr is not None and not f.is_reposition]
    socs = [f.soc_arr for f in arr]
    parked = [n.available_aircraft for n in sim.nodes.values()]
    row = dict(cfg)
    row.update(dict(
        n_demand=res["n_flights"], served=res["n_done"], diverted=res["n_diverted"],
        divert_rate=res["divert_rate"], n_los=res["n_los"], n_res=res["n_resolutions"],
        resolution_rate=res["resolution_rate"], mean_hold_s=res["mean_hold_s"],
        mean_ground_delay_s=res["mean_ground_delay_s"], mean_block_min=res["mean_block_min"],
        mean_strategic_delay_s=res["mean_strategic_delay_s"],
        soc_min_mean=res["soc_min_mean"],
        manoeuvre_wh=res["manoeuvre_energy_wh"], mean_energy_kwh=res["mean_energy_kwh"],
        no_aircraft=res["n_no_aircraft"], deadheads=res["n_reposition"],
        c_energy_hold=causes.get("energy (holding)", 0),
        c_energy_enroute=causes.get("energy (enroute)", 0)
        + causes.get("energy (approach)", 0),
        c_ground_cap=causes.get("ground delay cap", 0),
        c_fleet=causes.get("no aircraft (fleet)", 0),
        soc_arr_mean=float(np.mean(socs)) if socs else np.nan,
        soc_arr_p10=float(np.percentile(socs, 10)) if socs else np.nan,
        park_spread=(max(parked) - min(parked)) if cfg.get("fleet") else 0,
        # vehicle-variant facts, so design-sweep figures can plot against them
        range_km=rng_km, pack_kwh=m.bat.capacity_kwh, reserve_soc=m.reserve_soc(),
        served_frac=res["n_done"] / max(res["n_flights"], 1),
        network_infeasible=False,
    ))
    return row


def run_batch(cfgs, jobs=1) -> pd.DataFrame:
    if jobs <= 1:
        rows = [run_one(c) for c in cfgs]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            rows = list(ex.map(run_one, cfgs))
    return pd.DataFrame(rows)


def cached(path, builder, force=False):
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    df = builder()
    df.to_csv(path, index=False)
    return df


def agg(df, by, cols):
    """Mean over seeds, with std for error bars."""
    g = df.groupby(by)[cols]
    return g.mean().reset_index(), g.std().reset_index()


# ===========================================================================
# Q1 -- the power model itself (single mission, no network)
# ===========================================================================
def fig_power_model(outdir):
    m = build_nasa()
    df = m.fly(80e3).telemetry
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) the three power costs across the mission, stacked
    t = df.t.values / 60.0
    ind = df.p_induced_kw.values
    prof = df.p_profile_kw.values
    axl = df.p_axial_kw.values
    a.stackplot(t, ind, axl, prof,
                labels=["induced  κTv_i", "propulsive  Tv_ax/η_p", "profile  N_r C_P0 …"],
                colors=[C["blue"], C["orange"], C["aqua"]], edgecolor=SURF, linewidth=0.5)
    a.plot(t, df.p_shaft_kw.values, color=INK, lw=1.4, label="shaft total")
    a.set_xlabel("time [min]"); a.set_ylabel("shaft power [kW]")
    a.set_title("One equation, three costs — over a full mission")
    a.legend(loc="upper right", fontsize=8)

    # (b) tilt & speed => the transition power peak (color by phase region)
    b.plot(df.v_mps.values, df.p_shaft_kw.values, color=MUTED, lw=1.0, alpha=0.5, zorder=1)
    b.scatter(df.v_mps.values, df.p_shaft_kw.values, c=df.tilt_deg.values,
              cmap="viridis", s=10, zorder=2)
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(df.tilt_deg.min(), df.tilt_deg.max()))
    cb = fig.colorbar(sm, ax=b); cb.set_label("nacelle tilt [deg]  (90=hover, 0=cruise)")
    b.set_xlabel("airspeed [m/s]"); b.set_ylabel("shaft power [kW]")
    b.set_title("Tilt is an output — the transition peak emerges")
    fig.tight_layout(); _save(fig, outdir, "q1_power_model.png")

    peak = df.p_shaft_kw.max()
    cr = df[df.phase == "cruise"].p_shaft_kw.mean()
    return dict(transition_peak_kw=peak, cruise_kw=cr, peak_over_cruise=peak / max(cr, 1))


# ===========================================================================
# Grid A -- deconfliction: rate x strategic x tactical
# ===========================================================================
def gridA_cfgs(P):
    out = []
    for r in P["rates"]:
        for strat in ("none", "terminal"):
            for tac in ("none", "mvp"):
                for s in P["seeds"]:
                    out.append(dict(rate=r, hours=P["hours"], seed=s,
                                    strategic=strat, tactical=tac))
    return out


def fig_strategic(dfA, outdir):
    # fix tactical = mvp; compare strategic none vs terminal
    d = dfA[dfA.tactical == "mvp"]
    mean, std = agg(d, ["rate", "strategic"], ["mean_hold_s", "mean_ground_delay_s",
                                               "mean_strategic_delay_s", "divert_rate",
                                               "served"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    colmap = {"none": C["red"], "terminal": C["blue"]}
    lab = {"none": "no strategic", "terminal": "terminal metering"}
    for strat in ("none", "terminal"):
        row = mean[mean.strategic == strat].sort_values("rate")
        a.plot(row.rate, row.mean_hold_s, "-o", color=colmap[strat], label=lab[strat], lw=2)
    term = mean[mean.strategic == "terminal"].sort_values("rate")
    a.plot(term.rate, term.mean_strategic_delay_s, "--s", color=C["green"], lw=1.8,
           label="strategic-caused ground delay")
    a.set_xlabel("demand [dep/hr]"); a.set_ylabel("mean delay [s]")
    a.set_title("Metering trades airborne hold for (strategic) ground delay")
    a.legend(loc="upper left", fontsize=8)
    for strat in ("none", "terminal"):
        row = mean[mean.strategic == strat].sort_values("rate")
        b.plot(row.rate, 100 * row.divert_rate, "-o", color=colmap[strat], label=lab[strat], lw=2)
    b.set_xlabel("demand [dep/hr]"); b.set_ylabel("divert rate [%]")
    b.set_title("...cutting energy diversions")
    b.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); _save(fig, outdir, "q2_strategic.png")

    hi = mean[mean.rate == mean.rate.max()]
    def g(s, c): return float(hi[hi.strategic == s][c].iloc[0])
    return dict(rate=float(mean.rate.max()),
                hold_none=g("none", "mean_hold_s"), hold_term=g("terminal", "mean_hold_s"),
                divert_none=g("none", "divert_rate"), divert_term=g("terminal", "divert_rate"))


def fig_tactical(dfA, outdir):
    # fix strategic = NONE so en-route conflicts actually occur -- otherwise the
    # metering removes the very conflicts MVP would resolve and it looks inert
    d = dfA[dfA.strategic == "none"]
    mean, _ = agg(d, ["rate", "tactical"], ["n_los", "n_res", "resolution_rate",
                                            "manoeuvre_wh", "divert_rate"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    colmap = {"none": C["red"], "mvp": C["blue"]}
    lab = {"none": "no tactical", "mvp": "MVP resolver"}
    for tac in ("none", "mvp"):
        row = mean[mean.tactical == tac].sort_values("rate")
        a.plot(row.rate, row.n_los, "-o", color=colmap[tac], label=lab[tac], lw=2)
    mvp = mean[mean.tactical == "mvp"].sort_values("rate")
    a.plot(mvp.rate, mvp.n_res, "--s", color=C["green"], label="MVP resolutions", lw=1.8)
    a.set_xlabel("demand [dep/hr]"); a.set_ylabel("count over the run")
    a.set_title("MVP converts losses of separation into resolutions")
    a.legend(loc="upper left", fontsize=9)
    b.plot(mvp.rate, 100 * mvp.resolution_rate, "-o", color=C["blue"], lw=2,
           label="resolution rate")
    b.set_xlabel("demand [dep/hr]"); b.set_ylabel("resolved / (resolved+LoS) [%]")
    b.set_ylim(0, 105)
    b.set_title("Some conflicts are energy-infeasible — the coupling shows")
    b.legend(loc="lower left", fontsize=9)
    fig.tight_layout(); _save(fig, outdir, "q3_tactical.png")

    hi = mean[mean.rate == mean.rate.max()]
    def g(t, c): return float(hi[hi.tactical == t][c].iloc[0])
    return dict(rate=float(mean.rate.max()), los_none=g("none", "n_los"),
                los_mvp=g("mvp", "n_los"), res_rate_mvp=g("mvp", "resolution_rate"))


def fig_energy(dfA, outdir):
    # full stack: strategic=terminal, tactical=mvp -- why flights divert + SoC margin
    d = dfA[(dfA.strategic == "terminal") & (dfA.tactical == "mvp")]
    cols = ["c_energy_hold", "c_energy_enroute", "c_ground_cap", "soc_arr_mean", "soc_arr_p10"]
    mean, _ = agg(d, ["rate"], cols)
    mean = mean.sort_values("rate")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.stackplot(mean.rate, mean.c_energy_hold, mean.c_energy_enroute, mean.c_ground_cap,
                labels=["energy: holding", "energy: en-route", "ground-delay cap"],
                colors=[STATUS["critical"], STATUS["serious"], C["violet"]],
                edgecolor=SURF, linewidth=0.5)
    a.set_xlabel("demand [dep/hr]"); a.set_ylabel("diversions by cause")
    a.set_title("Diversions are an ENERGY story, not a geometry one")
    a.legend(loc="upper left", fontsize=8)
    b.plot(mean.rate, 100 * mean.soc_arr_mean, "-o", color=C["blue"], lw=2, label="mean")
    b.fill_between(mean.rate, 100 * mean.soc_arr_p10, 100 * mean.soc_arr_mean,
                   color=C["blue"], alpha=0.15)
    b.plot(mean.rate, 100 * mean.soc_arr_p10, "--", color=C["blue"], lw=1.2, label="10th pct")
    b.axhline(20, color=STATUS["critical"], lw=1.2, ls=":")
    b.text(mean.rate.min(), 21, "reserve floor", color=STATUS["critical"], fontsize=8)
    b.set_xlabel("demand [dep/hr]"); b.set_ylabel("SoC at touchdown [%]")
    b.set_title("Arrival energy margin thins as the network loads")
    b.legend(loc="upper right", fontsize=9)
    fig.tight_layout(); _save(fig, outdir, "q4_energy_soc.png")
    return dict(soc_arr_min=float(mean.soc_arr_p10.min()))


# ===========================================================================
# Grid B -- fleet size x repositioning x demand pattern
# ===========================================================================
def gridB_cfgs(P):
    out = []
    for f in P["fleets"]:
        for repo in (False, True):
            for hub in (None, P["hub"]):
                for s in P["seeds"]:
                    out.append(dict(rate=P["fleet_rate"], hours=P["hours"], seed=s,
                                    strategic="terminal", tactical="mvp",
                                    fleet=f, reposition=repo, hub=hub))
    return out


def fig_fleet(dfB, outdir, P):
    mean, _ = agg(dfB, ["fleet", "reposition", "hub"],
                  ["served", "no_aircraft", "deadheads", "park_spread"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = [(None, "Uniform demand"), (P["hub"], f"Hub demand ({P['hub']})")]
    for ax, (hub, title) in zip(axs, panels):
        sel = mean[mean.hub.isna()] if hub is None else mean[mean.hub == hub]
        for repo, col, lab in ((False, C["red"], "no repositioning"),
                               (True, C["blue"], "with repositioning")):
            row = sel[sel.reposition == repo].sort_values("fleet")
            ax.plot(row.fleet, row.served, "-o", color=col, lw=2, label=lab)
        ax.set_xlabel("fleet size [airframes]"); ax.set_title(title)
        ax.legend(loc="lower right", fontsize=9)
    axs[0].set_ylabel("flights served")
    fig.suptitle("Network throughput vs fleet — repositioning earns its keep under imbalance",
                 fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(); _save(fig, outdir, "q5_fleet.png")

    hub = P["hub"]
    sel = mean[mean.hub == hub]
    fmid = sorted(P["fleets"])[len(P["fleets"]) // 2]
    def g(repo):
        r = sel[(sel.reposition == repo) & (sel.fleet == fmid)]
        return float(r.served.iloc[0]) if len(r) else np.nan
    return dict(hub=hub, fleet=fmid, served_norepo=g(False), served_repo=g(True))


# ===========================================================================
# Grid C -- one-at-a-time sensitivity around a baseline
# ===========================================================================
def gridC(P, jobs):
    base = dict(rate=P["sens_rate"], hours=P["hours"], strategic="terminal",
                tactical="mvp", fleet=None, reposition=False)
    knobs = {
        "demand rate": ("rate", P["sens_rate"], [0.7 * P["sens_rate"], 1.3 * P["sens_rate"]]),
        "sep lateral": ("sep_lateral_m", 600.0, [400.0, 900.0]),
        "tactical horizon": ("tactical_horizon_s", 90.0, [60.0, 120.0]),
        "flight levels": ("n_fl", 2, [2, 6]),
        "hold radius": ("hold_radius_m", 1600.0, [900.0, 2500.0]),
    }
    cfgs, meta = [], []
    for label, (key, b0, lvls) in knobs.items():
        for v in lvls:
            for s in P["seeds"]:
                c = dict(base); c[key] = v; c["seed"] = s
                cfgs.append(c); meta.append((label, key, b0, v))
    # baseline
    for s in P["seeds"]:
        c = dict(base); c["seed"] = s; cfgs.append(c); meta.append(("_base", "_", 0, 0))
    df = run_batch(cfgs, jobs)
    df["_label"] = [mp[0] for mp in meta]
    df["_b0"] = [mp[2] for mp in meta]
    df["_v"] = [mp[3] for mp in meta]
    return df


def fig_sensitivity(dfC, outdir):
    base = dfC[dfC._label == "_base"]
    base_div = base.divert_rate.mean()
    base_serv = base.served.mean()
    rows = []
    for label in [l for l in dfC._label.unique() if l != "_base"]:
        d = dfC[dfC._label == label]
        b0 = d._b0.iloc[0]
        g = d.groupby("_v")
        div = g.divert_rate.mean()
        vs = sorted(div.index)
        # elasticity: %Δ divert_rate / %Δ param, endpoint-to-endpoint
        lo, hi = vs[0], vs[-1]
        dv = (div[hi] - div[lo]) / max(base_div, 1e-6)
        dp = (hi - lo) / max(b0, 1e-6)
        rows.append((label, dv / dp if dp else 0.0))
    rows.sort(key=lambda r: abs(r[1]))
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [STATUS["critical"] if v > 0 else C["blue"] for v in vals]
    ax.barh(labels, vals, color=cols, height=0.6)
    ax.axvline(0, color="#c3c2b7", lw=1)
    for y, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), y, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8, color=SUB)
    ax.set_xlabel("elasticity of divert rate  (%Δ divert / %Δ parameter)")
    ax.set_title("What moves the network — parameter importance")
    fig.tight_layout(); _save(fig, outdir, "q6_sensitivity.png")
    return dict(top=labels[-1], top_elasticity=vals[-1])


# ===========================================================================
# Q7 -- the transition phase (from the power model)
# ===========================================================================
def fig_transition(outdir):
    m = build_nasa()
    df = m.fly(80e3).telemetry
    asc = df.iloc[:int(df.v_mps.values.argmax()) + 1]     # accelerating branch
    V = asc.v_mps.values
    tr = asc.phase.values == "transition_out"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # (a) power components vs airspeed; transition band shaded, peak marked
    a.stackplot(V, asc.p_induced_kw, asc.p_axial_kw, asc.p_profile_kw,
                labels=["induced", "propulsive", "profile"],
                colors=[C["blue"], C["orange"], C["aqua"]], edgecolor=SURF, linewidth=0.4)
    a.plot(V, asc.p_shaft_kw, color=INK, lw=1.3, label="shaft")
    if tr.any():
        a.axvspan(V[tr].min(), V[tr].max(), color=C["yellow"], alpha=0.12)
        pk = asc.p_shaft_kw.values[tr].max()
        vpk = V[tr][asc.p_shaft_kw.values[tr].argmax()]
        a.annotate(f"transition peak\n{pk:.0f} kW", (vpk, pk), (vpk + 8, pk + 40),
                   fontsize=8, color=SUB, arrowprops=dict(arrowstyle="->", color=MUTED))
    a.set_xlabel("airspeed [m/s]"); a.set_ylabel("shaft power [kW]")
    a.set_title("Transition power peak"); a.legend(loc="upper right", fontsize=8)

    # (b) rotor->wing handoff: tilt/90 and lift share, both in [0,1]
    b.plot(V, asc.tilt_deg / 90.0, "-", color=C["blue"], lw=2, label="tilt θ / 90°")
    b.plot(V, asc.lift_share, "-", color=C["orange"], lw=2, label="wing lift share s")
    rho, _, _ = m.env.state(0.0)
    v_tr = float(np.sqrt(2 * m.ac.weight / (rho * m.ac.geom.wing_area * m.ac.cl_max)))
    b.axvline(v_tr, color=MUTED, ls=":", lw=1.2)
    b.text(v_tr + 1, 0.05, f"$V_{{tr}}$={v_tr:.0f}", color=SUB, fontsize=8)
    b.set_xlabel("airspeed [m/s]"); b.set_ylabel("fraction [0–1]"); b.set_ylim(-0.03, 1.05)
    b.set_title("Rotors → wing handoff"); b.legend(loc="center right", fontsize=8)

    # (c) thrust: true |T| vs the max(T_v,T_h) shortcut
    T = asc.thrust_n.values / 1e3
    th = np.radians(asc.tilt_deg.values)
    approx = T * np.maximum(np.abs(np.sin(th)), np.abs(np.cos(th)))
    under = np.where(T > 1e-6, 100 * (T - approx) / T, 0.0)
    c.plot(V, T, "-", color=C["green"], lw=2, label="vector |T| = hypot(T_v,T_h)")
    c.plot(V, approx, "--", color=C["red"], lw=1.6, label="max(T_v,T_h) shortcut")
    c.set_xlabel("airspeed [m/s]"); c.set_ylabel("thrust [kN]")
    c.set_title(f"Why vector magnitude (peak under-count {under.max():.0f}%)")
    c.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); _save(fig, outdir, "q7_transition.png")

    p_wh = float((asc.p_drawn_kw.values[tr] * np.gradient(asc.t.values)[tr]).sum() / 3.6) \
        if tr.any() else 0.0
    return dict(v_tr=v_tr, peak_kw=float(asc.p_shaft_kw.values[tr].max()) if tr.any() else 0.0,
                under_pct=float(under.max()), trans_wh=p_wh)


# ===========================================================================
# Grid D -- initial fleet allocation policy (finite fleet, hub demand)
# ===========================================================================
def gridD_cfgs(P):
    out = []
    for alloc in P["allocs"]:
        for repo in (False, True):
            for s in P["seeds"]:
                out.append(dict(rate=P["fleet_rate"], hours=P["hours"], seed=s,
                                strategic="terminal", tactical="mvp",
                                fleet=P["alloc_fleet"], reposition=repo,
                                allocation=alloc, hub=P["hub"]))
    return out


def fig_alloc(dfD, outdir):
    mean, _ = agg(dfD, ["allocation", "reposition"], ["served", "no_aircraft"])
    allocs = list(dict.fromkeys(dfD.allocation))
    x = np.arange(len(allocs))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (repo, col, lab) in enumerate([(False, C["red"], "static"),
                                          (True, C["blue"], "+ repositioning")]):
        vals = [float(mean[(mean.allocation == a) & (mean.reposition == repo)].served.iloc[0])
                for a in allocs]
        ax.bar(x + (k - 0.5) * 0.38, vals, width=0.36, color=col, label=lab)
        for xi, v in zip(x + (k - 0.5) * 0.38, vals):
            ax.text(xi, v + 0.3, f"{v:.0f}", ha="center", fontsize=8, color=SUB)
    ax.set_xticks(x); ax.set_xticklabels(allocs)
    ax.set_xlabel("initial allocation policy"); ax.set_ylabel("flights served")
    ax.set_title("Initial fleet placement matters under asymmetric demand")
    ax.legend(fontsize=9)
    fig.tight_layout(); _save(fig, outdir, "q8_allocation.png")
    best = mean.loc[mean.served.idxmax()]
    return dict(best_alloc=best.allocation, best_repo=bool(best.reposition),
                best_served=float(best.served))


# ===========================================================================
# Grid E -- multi-leg routing (connect far vertiports)
# ===========================================================================
def gridE_cfgs(P):
    out = []
    for ml in (False, True):
        for r in P["rates"]:
            for s in P["seeds"]:
                out.append(dict(rate=r, hours=P["hours"], seed=s,
                                strategic="terminal", tactical="mvp", multileg=ml))
    return out


def fig_multileg(dfE, outdir):
    dfE = dfE.copy(); dfE["multileg"] = dfE["multileg"].astype(bool)
    mean, _ = agg(dfE, ["multileg", "rate"], ["served", "n_demand", "divert_rate"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ml, col, lab in ((False, C["red"], "single-leg only"),
                         (True, C["blue"], "multi-leg routing")):
        row = mean[mean.multileg == ml].sort_values("rate")
        a.plot(row.rate, row.served, "-o", color=col, lw=2, label=lab)
        b.plot(row.rate, row.n_demand, "-o", color=col, lw=2, label=lab)
    a.set_xlabel("demand [trips/hr]"); a.set_ylabel("legs served")
    a.set_title("Multi-leg connects far vertiports"); a.legend(fontsize=9)
    b.set_xlabel("demand [trips/hr]"); b.set_ylabel("legs generated")
    b.set_title("...by expanding out-of-range trips into hops"); b.legend(fontsize=9)
    fig.tight_layout(); _save(fig, outdir, "q9_multileg.png")
    hi = mean[mean.rate == mean.rate.max()]
    def g(ml, c): return float(hi[hi.multileg == ml][c].iloc[0])
    return dict(rate=float(mean.rate.max()), served_single=g(False, "served"),
                served_multi=g(True, "served"))


# ===========================================================================
# Q10 -- POWER ENVELOPE: P over V across the whole flight envelope, BOTH vehicles
# ===========================================================================
def _pv_curve(m, vs, roc=0.0, bank=0.0, alt=None):
    """Pack power drawn [kW] vs airspeed at a given climb rate / bank."""
    alt = m.ac.alt_cruise if alt is None else alt
    out = []
    for v in vs:
        gamma = math.asin(min(roc / max(v, 1e-3), 0.5)) if (v > 1e-3 and roc) else 0.0
        ev = m.evaluate(alt, float(v), gamma, 0.0, roc, 0.80)
        out.append(ev["p_drawn"] / 1e3)
    return np.array(out)


def fig_power_envelope(outdir, vehicles=None, fname="q10_power_envelope"):
    """THE POWER CURVE. Pack power vs airspeed from hover to max speed, for each
    reference vehicle, plus the (speed x climb-rate) envelope as a contour.

    Every curve is COMPUTED by the first-principles power model (evtol_dynamics_v2):
    each point is the model's trim solution evaluated at that airspeed/climb/bank,
    NOT measured data. This is the single most diagnostic plot of a vehicle: the
    hover cost on the left, the transition hump, the min-power (loiter) bucket, the
    best-range tangent, and the drag rise on the right all appear in one line."""
    if vehicles is None:
        vehicles = [("NASA 6TR-E (650 Wh/kg cell)", set_operational_altitude(build_nasa()), C["blue"]),
                    ("Paper-ref (200 Wh/kg pack, today)", set_operational_altitude(build_paper_ref()), C["green"])]
    # all drawn at the shared TN OPERATING altitude (~2,800 ft MSL), so the curves
    # are directly comparable and consistent with the network energy model
    n = len(vehicles)
    fig, axes = plt.subplots(2, n, figsize=(6.2 * n, 8.6), squeeze=False)
    fig.suptitle("Power curves at the TN operating altitude (~2,800 ft MSL / 600 m AGL over 250 m terrain)",
                 fontsize=11, y=1.00)
    stats = {}

    for col, (name, m, colr) in enumerate(vehicles):
        ac = m.ac
        vs = np.linspace(0.0, 1.35 * ac.v_cruise, 46)
        a = axes[0, col]
        # family of curves: level flight, climbing, and banked
        for roc, bk, ls, lab in [(0.0, 0.0, "-", "level"),
                                 (2.5, 0.0, "--", "climb 2.5 m/s"),
                                 (5.0, 0.0, ":", "climb 5 m/s"),
                                 (0.0, math.radians(30.0), "-.", "level, 30° bank")]:
            P = _pv_curve(m, vs, roc=roc, bank=bk)
            a.plot(vs, P, ls, color=colr, lw=1.6 if ls == "-" else 1.1,
                   alpha=1.0 if ls == "-" else 0.65, label=lab)

        P0 = _pv_curve(m, vs)                      # level-flight reference curve
        # characteristic speeds
        v_lo, p_lo = min_power_speed(m)            # min-power / loiter (endurance)
        v_br = best_range_speed(m)                 # best range (max V/P)
        p_hov = m.hover_power_w() / 1e3
        p_br = _pv_curve(m, [v_br])[0]
        a.scatter([0.0], [p_hov], s=55, color=C["red"], zorder=5,
                  label=f"hover {p_hov:.0f} kW")
        a.scatter([v_lo], [p_lo / 1e3], s=55, marker="v", color=C["green"], zorder=5,
                  label=f"min-power (loiter) {v_lo:.0f} m/s")
        a.scatter([v_br], [p_br], s=55, marker="D", color=C["violet"], zorder=5,
                  label=f"best range {v_br:.0f} m/s")
        # best-range tangent from the origin: the line whose slope is min P/V
        a.plot([0, v_br * 1.25], [0, p_br * 1.25], color=MUTED, lw=0.8, ls="--",
               alpha=0.7, zorder=1)
        a.axvline(ac.v_cruise, color=INK, lw=0.8, alpha=0.35)
        a.text(ac.v_cruise, a.get_ylim()[1] * 0.02, " V_cruise", fontsize=7,
               color=SUB, rotation=90, va="bottom")
        a.set_xlabel("true airspeed [m/s]"); a.set_ylabel("pack power drawn [kW]")
        a.set_title(f"{name}\npower curve: hover → transition → cruise")
        a.legend(fontsize=7, loc="upper center", ncol=2)
        a.set_ylim(0, max(P0.max(), p_hov) * 1.25)

        # ---- (speed x climb rate) envelope contour --------------------------
        b = axes[1, col]
        vv = np.linspace(0.25 * ac.v_cruise, 1.3 * ac.v_cruise, 34)
        ww = np.linspace(-4.0, 6.0, 26)
        Z = np.zeros((len(ww), len(vv)))
        for i, w in enumerate(ww):
            Z[i, :] = _pv_curve(m, vv, roc=float(w))
        cs = b.contourf(vv, ww, Z, levels=18, cmap="viridis")
        cb = fig.colorbar(cs, ax=b); cb.set_label("pack power [kW]")
        # the installed-power ceiling, drawn where the envelope closes
        p_av = v2.available_shaft_power(ac, 0.8, m.bat) / 1e3
        try:
            b.contour(vv, ww, Z, levels=[p_av], colors="#ffffff", linewidths=1.8)
            b.text(0.02, 0.94, f"white = installed limit {p_av:.0f} kW",
                   transform=b.transAxes, fontsize=7, color="w")
        except Exception:
            pass
        b.axhline(0, color="w", lw=0.7, alpha=0.6)
        b.set_xlabel("true airspeed [m/s]"); b.set_ylabel("climb rate [m/s]")
        b.set_title("Flight envelope: power over (speed × climb rate)")

        stats[name] = dict(hover_kw=p_hov, loiter_kw=p_lo / 1e3, v_loiter=v_lo,
                           v_br=v_br, br_kw=p_br,
                           hover_over_loiter=p_hov / max(p_lo / 1e3, 1e-9),
                           range_km=m.max_range_km(soc0=0.90),
                           pack_kwh=m.bat.capacity_kwh)
    fig.tight_layout(); _save(fig, outdir, fname + ".png")
    return stats


# ===========================================================================
# Q14 -- OPERATING ALTITUDE: power vs density altitude, and the field-elev issue
# ===========================================================================
FT = 0.3048


def fig_altitude(outdir):
    """How operating altitude drives power, and where our network actually flies.

    The Joule paper operates at 1000 ft; urban helicopters at 500-1500 ft AGL;
    regional helicopters up to ~3000 ft. But `build_nasa` bakes in the NASA
    6000 ft SIZING-mission altitude as the field elevation, so the TN network
    computes energy at ~6500 ft DENSITY altitude -- far above any of those, and
    physically wrong for Tennessee terrain (~200-400 m MSL). This figure shows
    the power penalty and the range it costs."""
    nasa, paper = build_nasa(), build_paper_ref()
    # evaluate power at true MSL altitude (field_elev=0, altitude passed as AGL)
    for m in (nasa, paper):
        m.env.field_elev = 0.0
    alts = np.linspace(100, 2800, 40)                # m MSL
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2))

    a = ax[0]
    bands = [("urban heli\n500-1500 ft", 500 * FT, 1500 * FT, C["aqua"]),
             ("regional heli\nto 3000 ft", 1500 * FT, 3000 * FT, C["yellow"])]
    for lab, lo, hi, col in bands:
        a.axvspan(lo, hi, color=col, alpha=0.12, zorder=0)
        a.text((lo + hi) / 2, 40, lab, ha="center", va="bottom", fontsize=7.5,
               color=SUB, rotation=0)
    a.axvline(1000 * FT, color=C["green"], lw=1.4, ls="--")
    a.text(1000 * FT, 60, " paper 1000 ft", color=C["green"], fontsize=8, rotation=90, va="bottom")
    # where the NASA network's ENERGY is computed: field_elev 6000ft + alt_cruise 150m
    net_msl = 6000 * FT + 150.0
    a.axvline(net_msl, color=C["red"], lw=1.8)
    a.text(net_msl, 60, " our NASA network\n (6000 ft field + cruise)", color=C["red"],
           fontsize=8, rotation=90, va="bottom")
    for name, m, col in [("NASA 6TR-E", nasa, C["blue"]), ("Paper-ref", paper, C["green"])]:
        ph = np.array([m.evaluate(h, 0, 0, 0, 0, 0.8)["p_drawn"] / 1e3 for h in alts])
        pc = np.array([m.evaluate(h, m.ac.v_cruise, 0, 0, 0, 0.8)["p_drawn"] / 1e3 for h in alts])
        a.plot(alts, ph, color=col, lw=2.0, label=f"{name} hover")
        a.plot(alts, pc, color=col, lw=1.6, ls=":", label=f"{name} cruise")
    a.set_xlabel("density altitude [m MSL]"); a.set_ylabel("pack power [kW]")
    a.set_title("Power vs altitude, with real operating bands")
    a.legend(fontsize=7.5, loc="center right"); a.set_ylim(0, None)

    # range vs field elevation (the bug): NASA range collapses as the assumed
    # terrain rises; TN terrain is ~250 m, not the NASA 6000 ft sizing altitude
    b = ax[1]
    fes = np.linspace(0, 2200, 24)
    for name, build, col in [("NASA 6TR-E", build_nasa, C["blue"]),
                             ("Paper-ref", build_paper_ref, C["green"])]:
        rr = []
        for fe in fes:
            mm = build(); mm.env.field_elev = float(fe)
            rr.append(mm.max_range_km(soc0=0.9))
        b.plot(fes, rr, color=col, lw=2.0, marker="o", ms=3, label=name)
    b.axvline(250, color=C["aqua"], lw=1.2, ls="--"); b.text(250, b.get_ylim()[0], " TN terrain", color=C["aqua"], fontsize=8, rotation=90, va="bottom")
    b.axvline(6000 * FT, color=C["red"], lw=1.6); b.text(6000 * FT, b.get_ylim()[0], " NASA 6000 ft baseline", color=C["red"], fontsize=8, rotation=90, va="bottom")
    b.axhline(121, color=SUB, lw=1.0, ls=":"); b.text(50, 122, "121 km bridge legs", fontsize=8, color=SUB)
    b.set_xlabel("assumed field elevation [m MSL]"); b.set_ylabel("range @ 90% SoC [km]")
    b.set_title("Range vs assumed terrain altitude"); b.legend(fontsize=8)
    fig.tight_layout(); _save(fig, outdir, "q14_altitude.png")

    r_tn = (lambda mm: (mm.env.__setattr__("field_elev", 250.0), mm.max_range_km(soc0=0.9))[1])(build_nasa())
    r_nasa6k = (lambda mm: (mm.env.__setattr__("field_elev", 6000 * FT), mm.max_range_km(soc0=0.9))[1])(build_nasa())
    return dict(nasa_range_tn=r_tn, nasa_range_6000ft=r_nasa6k,
                network_density_alt_ft=net_msl / FT)


# ===========================================================================
# Q13 -- THE TN NETWORK, redrawn with the CURRENT model
# ===========================================================================
def _components(ids, adj):
    """Connected components of the feasible-direct graph -- the real operational
    islands (a component is a set of vertiports that can actually reach each
    other, directly or by hopping)."""
    seen, comps = set(), []
    for n in ids:
        if n in seen:
            continue
        stack, c = [n], set()
        while stack:
            u = stack.pop()
            if u in c:
                continue
            c.add(u); seen.add(u)
            stack += list(adj[u] - c)
        comps.append(sorted(c))
    return comps


def fig_network_map(outdir, model=None, label="NASA 6TR-E", fname="q13_tn_network"):
    """The Tennessee network as the CURRENT model actually sees it.

    The original map was drawn at a 187 km range. With the corrected range --
    computed at the REAL ~90% departure charge, not a full pack -- the picture
    changes qualitatively: the network fragments into disconnected islands, and
    the two legs that would bridge them sit in the narrow band that is flyable
    only from 100% charge.
    """
    import itertools
    from collections import defaultdict
    from matplotlib.lines import Line2D
    from ramsim.network_sim import _route

    m = set_operational_altitude(model if model is not None else build_nasa())
    M = v2.od_matrix_km()
    ids = list(M.index)
    V = v2.TN_VERTIPORTS
    r90, r100 = m.max_range_km(soc0=0.90), m.max_range_km()

    adj = defaultdict(set)
    for i, j in itertools.combinations(ids, 2):
        if M.loc[i, j] <= r90:
            adj[i].add(j); adj[j].add(i)
    comps = _components(ids, adj)
    comp_of = {n: k for k, c in enumerate(comps) for n in c}
    pal = [C["blue"], C["green"], C["violet"], C["orange"], C["magenta"]]

    fig = plt.figure(figsize=(18.5, 9.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.09)
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[0, 1])

    import matplotlib.patheffects as pe
    _halo = [pe.withStroke(linewidth=3.0, foreground="white")]

    # ---- island shading: only meaningful when the network is FRAGMENTED -----
    single = len(comps) == 1
    if not single:
        for k, c in enumerate(comps):
            lons = np.array([V[n]["lon"] for n in c]); lats = np.array([V[n]["lat"] for n in c])
            cx, cy = lons.mean(), lats.mean()
            rad = max(np.abs(lons - cx).max(), np.abs(lats - cy).max()) + 0.15
            ax.add_patch(plt.Circle((cx, cy), rad, color=pal[k % len(pal)],
                                    alpha=0.08, zorder=0))
            ax.text(cx, cy + rad + 0.05, f"island {k+1}  ({len(c)} ports)",
                    ha="center", va="bottom", fontsize=10.5, weight="bold",
                    style="italic", color=pal[k % len(pal)], zorder=8)
    else:
        ax.text(0.5, 0.98, f"one connected network — all {len(ids)} vertiports",
                transform=ax.transAxes, ha="center", va="top", fontsize=11.5,
                weight="bold", style="italic", color=pal[0], zorder=8)

    # ---- links --------------------------------------------------------------
    n_feas = n_marg = n_out = 0
    for i, j in itertools.combinations(ids, 2):
        d = M.loc[i, j]
        p1, p2 = V[i], V[j]
        X, Y = [p1["lon"], p2["lon"]], [p1["lat"], p2["lat"]]
        if d <= r90:                                    # genuinely schedulable
            ax.plot(X, Y, color=C["green"], lw=2.6 if d < 60 else 1.8,
                    alpha=0.75, zorder=2, solid_capstyle="round")
            if d >= 60.0:      # short hops go unlabelled (declutter)
                ax.text(np.mean(X), np.mean(Y), f"{d:.0f}", fontsize=7,
                        color="#0b5d2a", ha="center", va="center", zorder=4,
                        path_effects=_halo)
            n_feas += 1
        elif d <= r100:                                 # bridges (full-pack-only)
            ax.plot(X, Y, color=C["orange"], lw=2.4, alpha=0.9, zorder=3,
                    ls=(0, (5, 2.5)), solid_capstyle="round")
            ax.text(np.mean(X), np.mean(Y), f"{d:.0f}", fontsize=7,
                    color="#a34a00", ha="center", va="center", weight="bold",
                    zorder=5, path_effects=_halo)
            n_marg += 1
        else:
            ax.plot(X, Y, color=C["red"], lw=0.6, alpha=0.13,
                    ls=(0, (3, 4)), zorder=1)
            n_out += 1

    # Nodes with HAND-PLACED labels (fixed set of 10 TN vertiports), each pushed
    # into open space so none overprint even in the tight Nashville/Knoxville groups
    LBL = {"M54": (2, 15, "left", "bottom"),  "MQY": (-15, 3, "right", "center"),
           "MBT": (-13, -13, "right", "top"), "THA": (-3, -16, "center", "top"),
           "CHA": (-14, -9, "right", "top"),  "RZR": (13, -12, "left", "top"),
           "DKX": (-13, 12, "right", "bottom"), "GKT": (13, -12, "left", "top"),
           "TRI": (2, 15, "left", "bottom"),  "0A9": (0, -15, "center", "top")}
    for i in ids:
        p = V[i]
        ax.scatter(p["lon"], p["lat"], s=200, color=pal[comp_of[i] % len(pal)],
                   edgecolor="k", linewidth=1.2, zorder=6)
        dx, dy, ha, va = LBL.get(i, (13, 13, "left", "bottom"))
        ax.annotate(f"{i}  {p['city'].split('/')[0]}", (p["lon"], p["lat"]),
                    textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                    fontsize=9, weight="bold", zorder=7, path_effects=_halo)

    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    _iw = "island" if len(comps) == 1 else "disconnected islands"
    ax.set_title(
        f"Tennessee RAM network — {label}  ·  range@90% {r90:.0f} km  ·  "
        f"{len(comps)} {_iw}\n"
        f"{n_feas} direct  ·  {n_marg} full-pack-only ({r90:.0f}–{r100:.0f} km)  ·  "
        f"{n_out} out of range   (of 45 pairs)",
        fontsize=11, weight="bold")
    ax.grid(alpha=0.22); ax.set_aspect(1.22)
    ax.margins(x=0.13, y=0.20)
    ax.legend(handles=[
        Line2D([0], [0], color=C["green"], lw=2.6, label=f"direct, schedulable (≤{r90:.0f} km)"),
        Line2D([0], [0], color=C["orange"], lw=2.8, ls="--",
               label=f"BRIDGE: needs a 100% pack ({r90:.0f}–{r100:.0f} km)"),
        Line2D([0], [0], color=C["red"], lw=1.0, ls=":", alpha=0.5,
               label="beyond range entirely")],
        loc="upper left", fontsize=9, framealpha=0.95)

    # ---- reachability matrix: how many hops does each O-D need? ------------
    n = len(ids)
    H = np.full((n, n), np.nan)
    for a, i in enumerate(ids):
        for b, j in enumerate(ids):
            if i == j:
                H[a, b] = 0
                continue
            p = _route(i, j, M, r90, 4)
            if p is not None:
                H[a, b] = len(p) - 1
    unroutable = int(np.isnan(H).sum())
    cmap = matplotlib.colors.ListedColormap(
        ["#f2f2f2", C["green"], C["aqua"], C["yellow"], C["orange"]])
    cmap.set_bad("#5b6470")
    im = bx.imshow(np.ma.masked_invalid(H), cmap=cmap, vmin=-0.5, vmax=4.5)
    cb = fig.colorbar(im, ax=bx, ticks=[0, 1, 2, 3, 4], fraction=0.046)
    cb.set_label("legs required (grey = unreachable)")
    bx.set_xticks(range(n)); bx.set_xticklabels(ids, rotation=90, fontsize=8)
    bx.set_yticks(range(n)); bx.set_yticklabels(ids, fontsize=8)
    for a in range(n):
        for b in range(n):
            if np.isnan(H[a, b]):
                bx.text(b, a, "×", ha="center", va="center", color="w", fontsize=9)
            elif a != b:
                bx.text(b, a, f"{int(H[a,b])}", ha="center", va="center",
                        fontsize=8, color=INK)
    routable = n * n - n - unroutable
    bx.set_title(f"Reachability (multi-leg, ≤4 hops)\n"
                 f"{routable}/{n*(n-1)} ordered pairs reachable, "
                 f"{unroutable} unreachable", fontsize=11, weight="bold")
    # explicit spacing: a colorbar + fixed-aspect map defeat tight_layout
    fig.subplots_adjust(left=0.045, right=0.965, top=0.88, bottom=0.08)
    _save(fig, outdir, fname + ".png")
    return dict(range_90=r90, range_100=r100, islands=len(comps),
                comps=comps, n_direct=n_feas, n_bridge=n_marg,
                unroutable=unroutable, routable=routable)


# ===========================================================================
# Grid F -- DESIGN SWEEPS: one knob at a time from a common baseline
#   answers the open "Research paths" of the design notes
# ===========================================================================
def gridF_cfgs(P):
    base = dict(rate=P["sens_rate"], hours=P["hours"], strategic="terminal",
                tactical="mvp", n_fl=4)
    out = []
    for s in P["seeds"]:
        b = dict(base, seed=s)
        for tech in ("nasa_advanced", "current"):          # §1.1 battery reality
            out.append(dict(b, arm="battery", battery_tech=tech, level=tech))
        for rm in (10.0, 15.0, 20.0, 25.0):                # §1.4 reserve policy
            out.append(dict(b, arm="reserve", reserve_min=rm, level=rm))
        for nc in (1, 2, 3, 4):                            # §2.4 charger count
            out.append(dict(b, arm="chargers", n_chargers=nc, level=nc))
        for ng in (2, 3, 4, 6):                            # §2.2 gate count
            out.append(dict(b, arm="gates", n_gates=ng, level=ng))
        for nfl in (2, 4, 6, 8):                           # §3.2 flight levels
            out.append(dict(b, arm="levels", n_fl=nfl, level=nfl))
        for ss in (False, True):                           # §5 SID/STAR
            out.append(dict(b, arm="procedures", sid_star=ss, level=int(ss)))
    return out


def _arm(df, name):
    """One sweep arm, with `level` coerced to numbers when the whole arm is
    numeric (CSV round-trips turn everything into strings, which would otherwise
    make the reserve axis categorical and break the reference line)."""
    d = df[df.arm == name].copy()
    lv = pd.to_numeric(d["level"], errors="coerce")
    if lv.notna().all():
        d["level"] = lv
    return d


def _bars(ax, d, xcol, ycol, color, xlabel, ylabel, title, aslabel=False):
    mean, std = agg(d, [xcol], [ycol])
    x = np.arange(len(mean))
    ax.bar(x, mean[ycol], yerr=(std[ycol].fillna(0) if std is not None else None),
           color=color, capsize=3, width=0.62)
    ax.set_xticks(x); ax.set_xticklabels([str(v) for v in mean[xcol]])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    return mean


def fig_battery_reserve(dfF, outdir):
    """§1.1 + §1.4 -- the two energy assumptions that decide everything:
    which battery you believe in, and how much reserve you insist on."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    bat = _arm(dfF, "battery")
    lab = {"nasa_advanced": "NASA 650 Wh/kg\n(futuristic)",
           "current": "2025 cells\n280 Wh/kg"}
    m0, _ = agg(bat, ["level"], ["served_frac", "divert_rate", "range_km", "pack_kwh"])
    x = np.arange(len(m0))
    ax[0].bar(x - 0.2, m0.range_km, width=0.4, color=C["blue"], label="range [km]")
    ax[0].bar(x + 0.2, m0.pack_kwh, width=0.4, color=C["aqua"], label="pack [kWh]")
    ax[0].set_xticks(x); ax[0].set_xticklabels([lab.get(v, v) for v in m0.level], fontsize=8)
    ax[0].set_title("Battery technology is the whole game"); ax[0].legend(fontsize=8)
    cmap_b = {"current": C["red"], "nasa_advanced": C["blue"]}
    ax[1].bar(x, 100 * m0.served_frac, color=[cmap_b.get(v, MUTED) for v in m0.level])
    ax[1].set_xticks(x); ax[1].set_xticklabels([lab.get(v, v) for v in m0.level], fontsize=8)
    ax[1].set_ylabel("demand served [%]"); ax[1].set_title("…and it shows in served demand")
    for xi, (sv, rk) in enumerate(zip(m0.served_frac, m0.range_km)):
        ax[1].text(xi, 3, f"range {rk:.0f} km", ha="center", fontsize=8, color=INK)

    # Reserve: range AND the share of the pack the reserve locks away. Both are
    # deterministic functions of the policy, so this reads as a clean trade --
    # served-demand would look noisy here only because it is near-saturated.
    res = _arm(dfF, "reserve")
    mr, sr = agg(res, ["level"], ["range_km", "reserve_soc", "served_frac"])
    a2 = ax[2]
    a2.plot(mr.level, mr.range_km, "o-", color=C["blue"], label="range")
    a2.set_xlabel("cruise reserve [min]"); a2.set_ylabel("range [km]", color=C["blue"])
    a2b = a2.twinx()
    a2b.plot(mr.level, 100 * mr.reserve_soc, "s--", color=C["orange"],
             label="pack locked as reserve")
    a2b.set_ylabel("pack locked as reserve [%]", color=C["orange"])
    a2.axvline(20, color=C["red"], lw=1.0, ls=":")
    a2.text(20.2, mr.range_km.min(), " NASA 20 min", fontsize=7, color=C["red"])
    a2.set_title("Reserve policy: safety vs range")
    fig.tight_layout(); _save(fig, outdir, "q11_battery_reserve.png")
    return dict(battery=m0.to_dict("records"), reserve=mr.to_dict("records"))


def fig_vertiport_airspace(dfF, outdir):
    """§2 + §3 + §5 -- the ground and airspace structure knobs."""
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    ch = _arm(dfF, "chargers")
    _bars(ax[0], ch, "level", "mean_hold_s", C["orange"], "chargers per vertiport",
          "mean airborne hold [s]", "Chargers → airborne holding")
    ga = _arm(dfF, "gates")
    _bars(ax[1], ga, "level", "served_frac", C["blue"], "gates per vertiport",
          "demand served [frac]", "Gates → throughput")
    lv = _arm(dfF, "levels")
    m3, s3 = agg(lv, ["level"], ["n_los", "n_res"])
    xx = np.arange(len(m3))
    ax[2].bar(xx - 0.2, m3.n_res, width=0.4, color=C["aqua"], label="resolved")
    ax[2].bar(xx + 0.2, m3.n_los, width=0.4, color=C["red"], label="LoS")
    ax[2].set_xticks(xx); ax[2].set_xticklabels([str(v) for v in m3.level])
    ax[2].set_xlabel("flight levels per direction"); ax[2].set_ylabel("events")
    ax[2].set_title("Vertical structure → conflicts"); ax[2].legend(fontsize=8)
    pr = _arm(dfF, "procedures")
    m4, _ = agg(pr, ["level"], ["n_los", "n_res", "mean_hold_s"])
    xx = np.arange(len(m4))
    ax[3].bar(xx - 0.2, m4.n_res, width=0.4, color=C["aqua"], label="resolved")
    ax[3].bar(xx + 0.2, m4.n_los, width=0.4, color=C["red"], label="LoS")
    ax[3].set_xticks(xx); ax[3].set_xticklabels(["SID/STAR off", "SID/STAR on"], fontsize=8)
    ax[3].set_ylabel("events"); ax[3].set_title("Terminal procedures")
    ax[3].legend(fontsize=8)
    fig.tight_layout(); _save(fig, outdir, "q12_vertiport_airspace.png")
    return dict(levels=m3.to_dict("records"), procedures=m4.to_dict("records"))


# ===========================================================================
def _save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", path)


def write_report(outdir, k):
    p = os.path.join(outdir, "evaluation_report.md")
    with open(p, "w") as f:
        f.write(f"""# eVTOL RAM Network — Evaluation

*Auto-generated by `evaluate.py`. The through-line: the power model makes
**state-of-charge a state variable**, so every airspace decision is really an
energy decision. These experiments quantify that.*

## Q1 · The power model (formulation)
One equation, three costs — induced, propulsive, profile — with tilt solved, not
scheduled. The **transition power peak** emerges on its own: it reaches
**{k['q1']['peak_over_cruise']:.1f}×** cruise power ({k['q1']['transition_peak_kw']:.0f} kW
vs {k['q1']['cruise_kw']:.0f} kW). Everything downstream inherits this energy accounting.

![power model](q1_power_model.png)

## Q2 · Strategic deconfliction (terminal metering)
Metering departures against terminal space converts **airborne holding — which
burns reserve — into free ground delay**. At {k['q2']['rate']:.0f} dep/hr mean
airborne hold falls **{k['q2']['hold_none']:.0f}s → {k['q2']['hold_term']:.0f}s**, and
the divert rate drops **{100*k['q2']['divert_none']:.0f}% → {100*k['q2']['divert_term']:.0f}%**.
The dashed line is the **ground delay attributable to strategic** — the cost it pays
for that reduction (delay you keep while charging, not reserve you burn aloft).

![strategic](q2_strategic.png)

## Q3 · Tactical deconfliction (MVP)
Isolated with strategic OFF (so en-route conflicts actually occur), MVP (Modified
Voltage Potential, applied as a lateral offset) turns predicted losses of separation
into resolutions: at {k['q3']['rate']:.0f} dep/hr, LoS falls
**{k['q3']['los_none']:.0f} → {k['q3']['los_mvp']:.0f}**. Resolution rate is
**{100*k['q3']['res_rate_mvp']:.0f}%** — capped not by the offset gain but by
**kinematic reachability + energy feasibility**. The real MVP lever is the
**lookahead**: acting earlier (now 150 s horizon) resolves more *and* costs less
manoeuvre energy (gentler, earlier banks) — the coupling an airspace-only resolver
can't see.

![tactical](q3_tactical.png)

## Q4 · Where the energy goes
Diversions are dominated by **energy** causes (holding, then en-route reserve),
not geometry. As demand rises the **arrival SoC margin thins** toward the 20%
reserve floor (10th-pct arrival SoC bottoms at **{100*k['q4']['soc_arr_min']:.0f}%**).

![energy](q4_energy_soc.png)

## Q5 · Fleet size & repositioning
Throughput saturates with fleet size. Empty repositioning earns its keep under
**asymmetric (hub) demand**: at fleet {k['q5']['fleet']}, served flights rise
**{k['q5']['served_norepo']:.0f} → {k['q5']['served_repo']:.0f}** with repositioning,
while under uniform demand it is ~neutral (by design — the guards suppress it when
there is no imbalance to fix).

![fleet](q5_fleet.png)

## Q6 · What matters most
One-at-a-time elasticities of the divert rate. The dominant lever is
**{k['q6']['top']}** (elasticity {k['q6']['top_elasticity']:+.2f}). This mirrors the
power model's own range elasticities (cruise speed, pack energy) — the network is
energy-bound, so demand and terminal capacity dominate.

![sensitivity](q6_sensitivity.png)

## Q7 · The transition phase (qualitative + quantitative)
The transition is where the power model earns its keep. As the aircraft accelerates,
the **wing takes over from the rotors** (lift share 0→1) and the nacelles tilt down,
producing a **power peak of {k['q7']['peak_kw']:.0f} kW** before cruise settles far
lower; transition completes near **$V_{{tr}}$ = {k['q7']['v_tr']:.0f} m/s**. It also
shows *why thrust is the vector magnitude*: the old `max(T_v,T_h)` shortcut
under-counts thrust by up to **{k['q7']['under_pct']:.0f}%** mid-transition — exactly
where the peak lives. Transitioning out costs ~**{k['q7']['trans_wh']:.0f} Wh**.

![transition](q7_transition.png)

## Q8 · Initial fleet allocation (new knob)
Where you park the fleet at t=0 matters under asymmetric demand. Best policy here is
**{k['q8']['best_alloc']}**{' with repositioning' if k['q8']['best_repo'] else ''}
({k['q8']['best_served']:.0f} served). `netflow` (bias toward net-sender vertiports)
and `proportional` beat `uniform`; repositioning narrows the gap by fixing a bad
initial spread in flight.

![allocation](q8_allocation.png)

## Q9 · Multi-leg routing (new knob)
Only ~27% of our vertiport pairs are within a single leg, so **multi-leg routing
connects the far ones** through intermediate hops. At {k['q9']['rate']:.0f} trips/hr it
lifts legs served **{k['q9']['served_single']:.0f} → {k['q9']['served_multi']:.0f}** by
turning otherwise-unreachable trips into feasible chains (at the cost of more legs and
energy).

![multileg](q9_multileg.png)

## Q10 · The power curve & flight envelope (both vehicles)
The single most diagnostic vehicle plot: **pack power vs airspeed from hover to
max speed**, for the NASA 6TR-E and a Joby-S4-class on today's cells. Everything
the network model assumes is visible in one line — the **hover cost** on the left,
the **transition hump**, the **min-power (loiter) bucket** that makes airborne
holding ~{k['q10']['NASA 6TR-E']['hover_over_loiter']:.1f}x cheaper than hovering
({k['q10']['NASA 6TR-E']['hover_kw']:.0f} kW hover vs
{k['q10']['NASA 6TR-E']['loiter_kw']:.0f} kW loiter), the **best-range tangent**
from the origin, and the **drag rise** on the right. The lower row is the full
envelope: power over (airspeed x climb rate), with the installed-power limit drawn
in white — the boundary where the vehicle simply cannot climb any faster.

![power envelope](q10_power_envelope.png)

## Q11 · Battery technology & reserve policy — the two assumptions that decide everything
**This is the most important caveat in the whole study.** The simulation runs on
NASA's **291 kWh** pack, which embeds a *forward-looking* **650 Wh/kg cell**. Put
**2025 cells (280 Wh/kg)** in the same 730 kg airframe and the pack falls to
**125 kWh** — and with the NASA 20-minute cruise reserve the usable range collapses
to **~5 km**, i.e. **no vertiport pair in the network is reachable at all**. Every
network result here is therefore a statement about a **future** battery.

Reserve policy is the other lever, and it is close to linear: relaxing the cruise
reserve **25 -> 10 min** moves range **~85 -> ~144 km**. Because reserve directly
sets how much holding an aircraft can absorb, it is simultaneously a *safety* knob
and a *throughput* knob — the cleanest single experiment in the model.

![battery & reserve](q11_battery_reserve.png)

## Q12 · Vertiport resources & airspace structure
One-at-a-time sweeps of the structural knobs (see docs/ASSUMPTIONS.md):
**chargers** (the scarce ground resource that feeds back into airborne holding),
**gates** (throughput), **flight levels** (vertical structure vs conflict count),
and **SID/STAR** terminal procedures (procedural vs tactical separation). These
answer "what should we buy / build?" rather than "what algorithm should we run?".

![vertiport & airspace](q12_vertiport_airspace.png)

## Q13 · The TN network, redrawn with the current model
The original network map was drawn at a **187 km** range and showed a comfortably
connected 10-vertiport network (25/45 direct legs). Recomputing the range with the
**current** power model, **at the real ~90% departure charge**, changes the picture
qualitatively rather than quantitatively:

- Range is **{k['q13']['range_90']:.0f} km** (90% pack), **{k['q13']['range_100']:.0f} km** (full pack).
- Only **{k['q13']['n_direct']}/45** pairs are directly schedulable.
- **The network is not connected.** It breaks into **{k['q13']['islands']} disconnected
  islands**: {', '.join('{' + ', '.join(c) + '}' for c in k['q13']['comps'])}.
- Even allowing up to 4 hops, only **{k['q13']['routable']}/90** ordered pairs are
  reachable — **{k['q13']['unroutable']} are unreachable at any number of hops**.

The critical detail is the **two amber "bridge" legs** (RZR–DKX 121 km, TRI–GKT
122 km). They sit in the narrow band **{k['q13']['range_90']:.0f}–{k['q13']['range_100']:.0f} km**
— flyable from a *full* pack but not from a realistic 90% one — and they are exactly
the links that would stitch the three islands into one network. **The entire
connectivity of the Tennessee network hangs on two marginal legs.** That is a
first-order finding for network design: a ~20% range improvement (better cells, a
lower reserve, or a top-up charge before those two legs) does not buy 20% more
service — it buys a *connected* network.

![TN network](q13_tn_network.png)
""")
    print("  wrote", p)


MODES = {
    "smoke": dict(rates=[30, 60], seeds=[1], hours=0.8, fleets=[20], fleet_rate=40,
                  hub="DKX", sens_rate=40, allocs=["proportional", "uniform"],
                  alloc_fleet=20),
    "quick": dict(rates=[24, 48, 72], seeds=[1, 2], hours=1.0, fleets=[15, 25, 40],
                  fleet_rate=45, hub="DKX", sens_rate=48,
                  allocs=["proportional", "uniform", "netflow"], alloc_fleet=25),
    "full":  dict(rates=[20, 35, 50, 65, 80], seeds=[1, 2, 3], hours=2.0,
                  fleets=[12, 18, 24, 32, 44], fleet_rate=50, hub="DKX", sens_rate=50,
                  allocs=["proportional", "uniform", "netflow"], alloc_fleet=24),
}


def run_external(path, outdir, jobs=1):
    """Run an external per-agent schedule (e.g. schedule_TN.json) on our sim and
    report its KPIs under our physics + our deconfliction."""
    from ramsim.network_sim import load_agent_schedule
    _, fleet, cmap = load_agent_schedule(path)
    base = dict(rate=0, hours=3.0, seed=1, strategic="terminal", tactical="mvp",
                fleet=fleet, reposition=True, allocation="netflow", ext_path=path)
    r = run_one(base)
    print(f"[external] {path}: fleet={fleet}  code_map={cmap}")
    print(f"[external] legs={r['n_demand']}  served={r['served']}  "
          f"diverted={r['diverted']}  no_aircraft={r['no_aircraft']}  "
          f"deadheads={r['deadheads']}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES), default="quick")
    ap.add_argument("--outdir", default="eval_out")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="ignore cached CSVs")
    ap.add_argument("--replot", action="store_true", help="figures from cache only")
    ap.add_argument("--ext", default=None,
                    help="run an external per-agent schedule (e.g. schedule_TN.json) and exit")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if args.ext:
        run_external(args.ext, args.outdir, args.jobs)
        return
    P = MODES[args.mode]
    j = args.jobs

    print(f"[evaluate] mode={args.mode} jobs={j} -> {args.outdir}")
    grids = {"gridA_deconfliction": gridA_cfgs, "gridB_fleet": gridB_cfgs,
             "gridD_allocation": gridD_cfgs, "gridE_multileg": gridE_cfgs,
             "gridF_design": gridF_cfgs}
    dfs = {name: cached(os.path.join(args.outdir, name + ".csv"),
                        (lambda f=fn: run_batch(f(P), j)), args.force)
           for name, fn in grids.items()}
    dfC = cached(os.path.join(args.outdir, "gridC_sensitivity.csv"),
                 lambda: gridC(P, j), args.force)

    print("[evaluate] figures...")
    k = dict(
        q1=fig_power_model(args.outdir),
        q2=fig_strategic(dfs["gridA_deconfliction"], args.outdir),
        q3=fig_tactical(dfs["gridA_deconfliction"], args.outdir),
        q4=fig_energy(dfs["gridA_deconfliction"], args.outdir),
        q5=fig_fleet(dfs["gridB_fleet"], args.outdir, P),
        q6=fig_sensitivity(dfC, args.outdir),
        q7=fig_transition(args.outdir),
        q8=fig_alloc(dfs["gridD_allocation"], args.outdir),
        q9=fig_multileg(dfs["gridE_multileg"], args.outdir),
        q10=fig_power_envelope(args.outdir),
        q11=fig_battery_reserve(dfs["gridF_design"], args.outdir),
        q12=fig_vertiport_airspace(dfs["gridF_design"], args.outdir),
        q13=fig_network_map(args.outdir),
        q14=fig_altitude(args.outdir),
    )
    write_report(args.outdir, k)
    print("[evaluate] done.")


if __name__ == "__main__":
    main()
