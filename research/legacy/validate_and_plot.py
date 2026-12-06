"""
Validation harness for evtol dynamics

Produces:
1. fig mission profile --- phase-shade altitude/speed/power/SoC trace
2. fig transition details --- tilt angle, wing lift share, power hump
3. fig energy envelope -- energy vs range and teh holding budget
4. fig tN network --- the 10 vertiport TN network, clusters, and which legs are energy-feasible



"""

import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from evtol_dynamics import (EVTOLModel, Aircraft, Battery, Environment, 
                            TN_VERTIPORTS, od_matrix_km, haversine_km, wing_borne_power)



PHASE_COLORS = {
    "vertical_climb":   "#4C72B0",
    "hover_hold":       "#937860",
    "transition_out":   "#DD8452",
    "climb":            "#55A868",
    "cruise":           "#C7CBD1",
    "descent":          "#8172B3",
    "transition_in":    "#DA8BC3",
    "vertical_descent": "#64B5CD",
}


def shade_phases(ax, df):
    """Shade the time axis by flight phase."""
    ph = df.phase.values
    t = df.t.values
    start = 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[start]:
            ax.axvspan(t[start], t[i - 1], color=PHASE_COLORS.get(ph[start], "#eee"),
                       alpha=0.30, lw=0)
            start = i
 



# ---------------------------------------------------------------------------
# 1 + 2. Mission profile and transition detail
# ---------------------------------------------------------------------------
def fig_mission_profile(m, distance_km=180.0):
    r = m.fly(distance_km * 1e3)
    df = r.telemetry
 
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
 
    axes[0].plot(df.t, df.alt_m, color="#1f3b57", lw=2)
    axes[0].set_ylabel("Altitude AGL [m]")
    axes[0].set_title(
        f"Phase-resolved mission profile — {distance_km:.0f} km leg  "
        f"({r.summary['block_time_min']:.1f} min, {r.summary['energy_kwh']:.0f} kWh, "
        f"final SoC {100*r.summary['soc_final']:.0f}%)", fontsize=13, weight="bold")
 
    axes[1].plot(df.t, df.v_mps, color="#8c2d04", lw=2)
    axes[1].axhline(m.ac.v_stall, ls=":", c="r", lw=1)
    axes[1].text(df.t.iloc[-1]*0.99, m.ac.v_stall+1.5, "stall", ha="right",
                 color="r", fontsize=8)
    axes[1].set_ylabel("Airspeed [m/s]")
 
    axes[2].plot(df.t, df.p_drawn_kw, color="#0b6e4f", lw=2)
    axes[2].axhline(m.cruise_power_kw(), ls="--", c="gray", lw=1)
    axes[2].text(df.t.iloc[-1]*0.99, m.cruise_power_kw()+12,
                 f"cruise {m.cruise_power_kw():.0f} kW", ha="right",
                 color="gray", fontsize=8)
    axes[2].set_ylabel("Pack power [kW]")
 
    axes[3].plot(df.t, 100*df.soc, color="#5b2c8d", lw=2)
    axes[3].axhline(100*m.bat.soc_reserve, ls="--", c="crimson", lw=1.4)
    axes[3].text(df.t.iloc[-1]*0.99, 100*m.bat.soc_reserve+2.0,
                 f"reserve floor {100*m.bat.soc_reserve:.0f}%",
                 ha="right", color="crimson", fontsize=8)
    axes[3].set_ylabel("SoC [% usable]")
    axes[3].set_xlabel("Time [s]")
 
    for ax in axes:
        shade_phases(ax, df)
        ax.grid(alpha=0.25)
        ax.margins(x=0.005)
 
    handles = [Patch(facecolor=c, alpha=0.45, label=p.replace("_", " "))
               for p, c in PHASE_COLORS.items() if p in set(df.phase)]
    axes[0].legend(handles=handles, ncol=4, fontsize=8.5, loc="lower right",
                   framealpha=0.95)
    fig.tight_layout()
    fig.savefig("fig_mission_profile.png", dpi=150)
    plt.close(fig)
    return r
 
 
def fig_transition_detail(m):
    r = m.fly(60e3)
    df = r.telemetry
    d = df[df.phase.isin(["vertical_climb", "transition_out", "climb"])]
    d = d[d.t <= d[d.phase == "climb"].t.min() + 20]
 
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
 
    ax[0].plot(d.t, d.p_drawn_kw, color="#0b6e4f", lw=2.2)
    ax[0].set_ylabel("Pack power [kW]")
    ax[0].set_title("Transition detail — the power hump emerges from force balance, "
                    "not tuning", fontsize=12, weight="bold")
    hump = d[d.phase == "transition_out"]
    if len(hump):
        i = hump.p_drawn_kw.idxmin()
        ax[0].annotate(f"min {hump.p_drawn_kw.min():.0f} kW\n(wing takes over)",
                       xy=(df.loc[i, "t"], hump.p_drawn_kw.min()),
                       xytext=(df.loc[i, "t"] + 6, hump.p_drawn_kw.min() + 120),
                       arrowprops=dict(arrowstyle="->", color="k"), fontsize=9)
 
    ax[1].plot(d.t, d.tilt_deg, color="#8c2d04", lw=2.2)
    ax[1].set_ylabel("Thrust tilt [deg]\n(90=up, 0=fwd)")
 
    ax[2].plot(d.t, 100*d.lift_share, color="#4C72B0", lw=2.2)
    ax[2].set_ylabel("Wing lift share [%]")
    ax[2].set_xlabel("Time [s]")
 
    for a in ax:
        shade_phases(a, d)
        a.grid(alpha=0.25); a.margins(x=0.005)
    fig.tight_layout()
    fig.savefig("fig_transition_detail.png", dpi=150)
    plt.close(fig)
 
 
# ---------------------------------------------------------------------------
# 3. Energy envelope + holding budget
# ---------------------------------------------------------------------------
def fig_energy_envelope(m):
    ranges = np.arange(20, 241, 10.0)
    rows = []
    for d in ranges:
        r = m.fly(d * 1e3)
        rows.append(dict(km=d, kwh=r.summary["energy_kwh"],
                         whkm=r.summary["wh_per_km"],
                         soc=r.summary["soc_final"]))
    E = pd.DataFrame(rows)
 
    # holding budget: max affordable hover time vs leg length
    hold_rows = []
    for d in np.arange(20, 221, 20.0):
        lo, hi = 0.0, 900.0
        for _ in range(18):
            mid = 0.5*(lo+hi)
            rr = m.fly(d*1e3, hold_s=mid)
            if rr.summary["soc_final"] >= m.bat.soc_reserve:
                lo = mid
            else:
                hi = mid
        hold_rows.append(dict(km=d, hold_s=lo))
    H = pd.DataFrame(hold_rows)
 
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
 
    ax[0].plot(E.km, E.kwh, lw=2.4, color="#0b6e4f")
    ax[0].axhline(m.bat.usable_joules/3.6e6*(1-m.bat.soc_reserve), ls="--", c="crimson")
    ax[0].text(24, m.bat.usable_joules/3.6e6*(1-m.bat.soc_reserve)+2,
               "energy available to reserve floor", color="crimson", fontsize=8.5)
    ax[0].set_xlabel("Leg distance [km]"); ax[0].set_ylabel("Energy [kWh]")
    ax[0].set_title("Energy vs range", weight="bold", fontsize=11)
 
    ax[1].plot(E.km, E.whkm, lw=2.4, color="#8c2d04")
    ax[1].set_xlabel("Leg distance [km]"); ax[1].set_ylabel("Wh / km")
    ax[1].set_title("Specific energy — short legs pay\nthe hover/transition overhead",
                    weight="bold", fontsize=11)
 
    ax[2].plot(H.km, H.hold_s, lw=2.4, color="#5b2c8d", marker="o", ms=4)
    ax[2].fill_between(H.km, 0, H.hold_s, color="#5b2c8d", alpha=0.15)
    ax[2].set_xlabel("Leg distance [km]")
    ax[2].set_ylabel("Max affordable hover hold [s]")
    ax[2].set_title("HOLDING BUDGET\nthe deconfliction constraint", weight="bold",
                    fontsize=11, color="#5b2c8d")
    ax[2].axhline(60, ls=":", c="k", lw=1)
    ax[2].text(25, 66, "60 s", fontsize=8.5)
 
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("fig_energy_envelope.png", dpi=150)
    plt.close(fig)
    return E, H
 


# ---------------------------------------------------------------------------
# 4. Tennessee network diagram
# ---------------------------------------------------------------------------
def fig_tn_network(m, rng_km):
    M = od_matrix_km()
    ids = list(TN_VERTIPORTS)
 
    clusters = {
        "Nashville":  ["MQY", "MBT", "M54", "THA"],
        "Knoxville":  ["DKX", "GKT"],
        "Chattanooga":["CHA", "RZR"],
        "Tri-Cities": ["TRI", "0A9"],
    }
    ccol = {"Nashville": "#C44E52", "Knoxville": "#4C72B0",
            "Chattanooga": "#55A868", "Tri-Cities": "#8172B3"}
    of_cluster = {v: k for k, vs in clusters.items() for v in vs}
 
    fig, ax = plt.subplots(figsize=(14, 9))
 
    # links
    n_feas = n_infeas = 0
    for a_i, i in enumerate(ids):
        for j in ids[a_i+1:]:
            d = M.loc[i, j]
            p1 = TN_VERTIPORTS[i]; p2 = TN_VERTIPORTS[j]
            if d <= rng_km:
                lw = 2.6 if d < 60 else 1.5
                ax.plot([p1["lon"], p2["lon"]], [p1["lat"], p2["lat"]],
                        color="#2b8a3e", lw=lw, alpha=0.65, zorder=1)
                mx, my = (p1["lon"]+p2["lon"])/2, (p1["lat"]+p2["lat"])/2
                if d > 100:
                    ax.text(mx, my, f"{d:.0f}", fontsize=7, color="#1d6329",
                            ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                      ec="none", alpha=0.8), zorder=3)
                n_feas += 1
            else:
                ax.plot([p1["lon"], p2["lon"]], [p1["lat"], p2["lat"]],
                        color="#c92a2a", lw=0.8, alpha=0.30, ls=(0, (4, 4)),
                        zorder=0)
                n_infeas += 1
 
    # nodes
    for i in ids:
        p = TN_VERTIPORTS[i]
        c = ccol[of_cluster[i]]
        ax.scatter(p["lon"], p["lat"], s=230, color=c, edgecolor="k",
                   zorder=5, linewidth=1.3)
        ax.annotate(f"{i}\n{p['city'].split('/')[0]}",
                    (p["lon"], p["lat"]), textcoords="offset points",
                    xytext=(0, 15), ha="center", fontsize=9, weight="bold",
                    zorder=6)
 
    # cluster hulls (simple circles around centroids)
    for cname, members in clusters.items():
        lons = [TN_VERTIPORTS[k]["lon"] for k in members]
        lats = [TN_VERTIPORTS[k]["lat"] for k in members]
        cx, cy = np.mean(lons), np.mean(lats)
        rad = max(max(abs(np.array(lons)-cx)), max(abs(np.array(lats)-cy))) + 0.22
        circ = plt.Circle((cx, cy), rad, color=ccol[cname], alpha=0.10, zorder=0)
        ax.add_patch(circ)
        ax.text(cx, cy - rad - 0.09, cname, ha="center", fontsize=10,
                color=ccol[cname], weight="bold", style="italic")
 
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(
        "Tennessee RAM network — 10 vertiports, 4 natural clusters\n"
        f"green = energy-feasible direct leg ({n_feas}/45)   |   "
        f"red dashed = beyond {rng_km:.0f} km range ({n_infeas}/45)",
        fontsize=13, weight="bold")
    ax.grid(alpha=0.25)
    ax.set_aspect(1.22)
 
    leg = [Line2D([0], [0], color="#2b8a3e", lw=2.4, label=f"feasible direct (≤{rng_km:.0f} km)"),
           Line2D([0], [0], color="#c92a2a", lw=1.2, ls="--", alpha=0.6,
                  label="infeasible — needs enroute charge stop")]
    ax.legend(handles=leg, loc="lower left", fontsize=9.5, framealpha=0.95)
 
    fig.tight_layout()
    fig.savefig("fig_tn_network.png", dpi=150)
    plt.close(fig)
    return n_feas, n_infeas
 
 
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    m = EVTOLModel()
    rng = m.max_range_km()
 
    print(f"design range to reserve : {rng:.0f} km")
    print(f"hover power             : {m.hover_power_kw():.0f} kW")
    print(f"cruise power            : {m.cruise_power_kw():.0f} kW")
    print(f"hover burn              : {100*m.hover_soc_burn_per_min():.2f} %usable/min")
 
    r = fig_mission_profile(m, 180.0)
    print("\nPhase breakdown (180 km leg):")
    print(r.phase_summary.round(2).to_string(index=False))
 
    fig_transition_detail(m)
    E, H = fig_energy_envelope(m)
    print("\nHolding budget vs leg length:")
    print(H.round(1).to_string(index=False))
 
    nf, ni = fig_tn_network(m, rng)
    print(f"\nNetwork: {nf} feasible / {ni} infeasible direct legs")
    print("figures written.")
 