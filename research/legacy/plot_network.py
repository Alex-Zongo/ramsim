"""
plot_network.py
===============
Visualisation suite for the TN RAM network simulation.

Called automatically by `run_network.py --plot`, or directly:
    python3 plot_network.py

Figures
  v2_fig8_network_map.png     trajectories over the network, conflicts marked
  v2_fig8_network_time.png    airborne / holding / conflicts vs time
  v2_fig8_network_diag.png    conflict geometry, SoC evolution, energy budget
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import ramsim.evtol_dynamics_v2 as v2
from ramsim.network_sim import NetworkSim, SimParams, build_schedule
from ramsim.build_models import build_nasa

PHASE_C = {"climb": "#55A868", "cruise": "#4C72B0",
           "descent": "#8172B3", "tma_hold": "#C44E52"}


# ---------------------------------------------------------------- map
def fig_map(sim: NetworkSim, res: dict, tag=""):
    tr = sim.tracks_df()
    nodes = sim.node_xy()
    ev = sim.events_df()
    fig, ax = plt.subplots(1, 2, figsize=(17, 8))

    # --- left: trajectories coloured by phase ---
    a = ax[0]
    if len(tr):
        for fid, g in tr.groupby("fid"):
            a.plot(g.x / 1000, g.y / 1000, lw=0.7, alpha=0.45, color="#4C72B0", zorder=1)
        hold = tr[tr.phase == "tma_hold"]
        if len(hold):
            a.scatter(hold.x / 1000, hold.y / 1000, s=6, color="#C44E52",
                      alpha=0.6, zorder=3, label="airborne holding")
    a.scatter(nodes.x / 1000, nodes.y / 1000, s=260, marker="o",
              color="#f5f5f5", edgecolor="k", linewidth=1.6, zorder=5)
    for _, n in nodes.iterrows():
        a.annotate(n.code, (n.x / 1000, n.y / 1000), ha="center", va="center",
                   fontsize=8, weight="bold", zorder=6)
    a.set_xlabel("East [km]"); a.set_ylabel("North [km]")
    a.set_title("Flown trajectories\n(blue = tracks, red = airborne holding)",
                weight="bold", fontsize=12)
    a.set_aspect("equal"); a.grid(alpha=0.25)
    if len(tr) and len(tr[tr.phase == "tma_hold"]):
        a.legend(fontsize=9, loc="upper left")

    # --- right: where do conflicts happen? ---
    b = ax[1]
    if len(tr):
        b.plot(tr.x / 1000, tr.y / 1000, ".", ms=0.5, color="#cccccc", zorder=0)
    if len(ev) and "x" in ev.columns:
        e = ev.dropna(subset=["x"])
        rs = e[e.kind == "resolved"]
        lk = e[e.kind == "los_kinematic"]
        le = e[e.kind == "los_energy"]
        if len(rs):
            b.scatter(rs.x / 1000, rs.y / 1000, s=70, marker="o", color="#2b8a3e",
                      edgecolor="k", lw=0.6, label=f"resolved ({len(rs)})", zorder=4)
        if len(lk):
            b.scatter(lk.x / 1000, lk.y / 1000, s=95, marker="X", color="#c92a2a",
                      edgecolor="k", lw=0.6, label=f"LOS kinematic ({len(lk)})", zorder=5)
        if len(le):
            b.scatter(le.x / 1000, le.y / 1000, s=95, marker="P", color="#f0a500",
                      edgecolor="k", lw=0.6, label=f"LOS energy ({len(le)})", zorder=5)
    b.scatter(nodes.x / 1000, nodes.y / 1000, s=260, marker="o",
              color="#f5f5f5", edgecolor="k", linewidth=1.6, zorder=6)
    for _, n in nodes.iterrows():
        b.annotate(n.code, (n.x / 1000, n.y / 1000), ha="center", va="center",
                   fontsize=8, weight="bold", zorder=7)
    b.set_xlabel("East [km]"); b.set_ylabel("North [km]")
    b.set_title("Conflict locations and outcomes", weight="bold", fontsize=12)
    b.set_aspect("equal"); b.grid(alpha=0.25); b.legend(fontsize=9, loc="upper left")

    fig.suptitle(f"TN RAM network — {res['n_flights']} scheduled, {res['n_done']} completed, "
                 f"{100*res['divert_rate']:.0f}% diverted", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(f"v2_fig8_network_map{tag}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- time series
def fig_time(sim: NetworkSim, res: dict, tag=""):
    lg = sim.log_df()
    ev = sim.events_df()
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)

    ax[0].plot(lg.t / 3600, lg.airborne, lw=2, color="#4C72B0", label="airborne")
    ax[0].plot(lg.t / 3600, lg.holding, lw=2, color="#C44E52", label="holding")
    ax[0].fill_between(lg.t / 3600, 0, lg.holding, color="#C44E52", alpha=0.2)
    ax[0].set_ylabel("Aircraft"); ax[0].legend(fontsize=9)
    ax[0].set_title("Traffic state", weight="bold", fontsize=11)

    ax[1].plot(lg.t / 3600, lg.done, lw=2.4, color="#2b8a3e", label="completed")
    ax[1].plot(lg.t / 3600, lg.diverted, lw=2.4, color="#c92a2a", label="diverted")
    ax[1].set_ylabel("Cumulative"); ax[1].legend(fontsize=9)
    ax[1].set_title("Outcomes — completions plateau while diversions grow",
                    weight="bold", fontsize=11)

    if len(ev):
        for kind, c in (("resolved", "#2b8a3e"), ("los_kinematic", "#c92a2a"),
                        ("los_energy", "#f0a500"), ("divert_energy", "#8172B3")):
            e = ev[ev.kind == kind]
            if len(e):
                ax[2].scatter(e.t / 3600, [kind] * len(e), s=26, color=c, alpha=0.8)
    ax[2].set_xlabel("Time [h]"); ax[2].set_title("Event timeline", weight="bold", fontsize=11)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"v2_fig8_network_time{tag}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- diagnostics
def fig_diag(sim: NetworkSim, res: dict, tag=""):
    tr = sim.tracks_df()
    ev = sim.events_df()
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # SoC trajectories
    if len(tr):
        for fid, g in tr.groupby("fid"):
            ax[0].plot(g.t / 3600, 100 * g.soc, lw=0.7, alpha=0.35, color="#4C72B0")
    ax[0].axhline(100 * sim.reserve, ls="--", color="crimson", lw=1.8)
    ax[0].annotate(f"reserve {100*sim.reserve:.0f}%",
                   (ax[0].get_xlim()[0], 100 * sim.reserve + 1.5),
                   fontsize=9, color="crimson")
    ax[0].set_xlabel("Time [h]"); ax[0].set_ylabel("SoC [%]")
    ax[0].set_title("State of charge — the 4th coordinate\nof the resolution problem",
                    weight="bold", fontsize=11)
    ax[0].grid(alpha=0.25)

    # why resolutions fail
    if len(ev):
        los = ev[ev.kind.str.startswith("los_")] if "kind" in ev else pd.DataFrame()
        rs = ev[ev.kind == "resolved"]
        cats, vals, cols = [], [], []
        if len(rs):
            cats.append("resolved"); vals.append(len(rs)); cols.append("#2b8a3e")
        for k, c in (("los_kinematic", "#c92a2a"), ("los_energy", "#f0a500")):
            n = len(ev[ev.kind == k])
            if n:
                cats.append(k.replace("los_", "LOS\n")); vals.append(n); cols.append(c)
        if cats:
            ax[1].bar(cats, vals, color=cols, width=0.55)
            for i, v in enumerate(vals):
                ax[1].text(i, v + 0.3, str(v), ha="center", fontsize=11, weight="bold")
    ax[1].set_ylabel("Events")
    ax[1].set_title("Conflict outcomes\n(why tactical resolution fails)",
                    weight="bold", fontsize=11)
    ax[1].grid(alpha=0.25, axis="y")

    # time available at failure vs success
    if len(ev) and "t_avail" in ev.columns:
        lk = ev[(ev.kind == "los_kinematic") & ev.t_avail.notna()]
        le = ev[(ev.kind == "los_energy") & ev.t_avail.notna()]
        data, labels, cols = [], [], []
        if len(lk):
            data.append(lk.t_avail.values); labels.append("LOS\nkinematic"); cols.append("#c92a2a")
        if len(le):
            data.append(le.t_avail.values); labels.append("LOS\nenergy"); cols.append("#f0a500")
        if data:
            bp = ax[2].boxplot(data, labels=labels, patch_artist=True, widths=0.5)
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c); patch.set_alpha(0.6)
    ax[2].set_ylabel("Time available at detection [s]")
    ax[2].set_title("Late detection drives kinematic failure",
                    weight="bold", fontsize=11)
    ax[2].grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(f"v2_fig8_network_diag{tag}.png", dpi=150)
    plt.close(fig)


def make_all(sim: NetworkSim, res: dict, tag=""):
    fig_map(sim, res, tag)
    fig_time(sim, res, tag)
    fig_diag(sim, res, tag)


if __name__ == "__main__":
    m = build_nasa()
    sp = SimParams(strategic_on=False, tactical_on=True, n_fl=2, record_tracks=True)
    sim = NetworkSim(m, sp, seed=1)
    res = sim.run(build_schedule(50, 3.0, m.max_range_km(), seed=1), 3.6 * 3600)
    make_all(sim, res)
    print("figures written")