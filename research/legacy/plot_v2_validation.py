"""
plot_v2_validation.py
=====================
Validation figure set for the v2 dynamics + power model, for BOTH reference
configurations (NASA 6TR-E and Joby-S4-class).

NOTE: this supersedes the v1 figures entirely. Those were produced before the
sin/cos inflow fix [C1], the tilt-reversal fix [C22], the linear-SoC power-limit
fix [C23], the tilt-wing drag error [C21] and the propeller-efficiency
reformulation [C24]. Do not reuse them.

Figures
  v2_fig1_power_curve.png     P(V) for both, V_br marked, NASA published anchor
  v2_fig2_power_breakdown.png induced / profile / propulsive split vs speed
  v2_fig3_drag_buildup.png    component drag vs NASA published D/q
  v2_fig4_mission_<cfg>.png   phase-resolved mission profile
  v2_fig5_transition.png      tilt, lift share, power through transition
  v2_fig6_maneuver.png        reachability, turn cost, resolution envelope

Run:  python3 plot_v2_validation.py [figure_number]
"""
import math
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import ramsim.evtol_config as cfg
import ramsim.evtol_dynamics_v2 as v2
import ramsim.evtol_maneuver as mv
from ramsim.build_models import build_nasa, build_joby, best_range_speed, KT

N = cfg.NASA_6TR_E
PHASE_COLORS = {
    "vertical_climb": "#4C72B0", "hover_hold": "#937860",
    "transition_out": "#DD8452", "climb": "#55A868", "cruise": "#C7CBD1",
    "descent": "#8172B3", "transition_in": "#DA8BC3", "vertical_descent": "#64B5CD",
}


def shade(ax, df):
    ph, t = df.phase.values, df.t.values
    s = 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[s]:
            ax.axvspan(t[s], t[i - 1], color=PHASE_COLORS.get(ph[s], "#eee"),
                       alpha=0.30, lw=0)
            s = i


def sweep(m, lo=0.35, hi=1.6, n=90):
    rows = []
    for v in np.linspace(lo * m.ac.v_cruise, hi * m.ac.v_cruise, n):
        ev = m.evaluate(m.ac.alt_cruise, v, 0, 0, 0, 0.85)
        rows.append(dict(v=v, kt=v / KT, p=ev["p_drawn"] / 1e3,
                         p_av=ev["p_avail"] / 1e3,
                         ind=ev["p_induced"] / 1e3, prof=ev["p_profile"] / 1e3,
                         ax=ev["p_axial"] / 1e3, ld=ev["ld"], eta=ev["eta_prop_model"],
                         rpm=ev["rpm"], J=ev["advance_ratio"], vp=v / max(ev["p_drawn"], 1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- fig 1
def fig1():
    mN, mJ = build_nasa(), build_joby("current")
    sN, sJ = sweep(mN), sweep(mJ)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))

    for a, s, m, lab in ((ax[0], sN, mN, "NASA 6TR-E"), (ax[1], sJ, mJ, "Joby-S4-class")):
        a.plot(s.kt, s.p, lw=2.6, color="#0b6e4f", label="power required")
        a.plot(s.kt, s.p_av, lw=1.4, ls="--", color="crimson", label="power available")
        vbr = best_range_speed(m) / KT
        pbr = np.interp(vbr, s.kt, s.p)
        a.plot(vbr, pbr, "o", ms=10, color="#1f3b57", zorder=5)
        a.annotate(f"model $V_{{br}}$\n{vbr:.0f} kt, {pbr:.0f} kW",
                   (vbr, pbr), xytext=(12, -38), textcoords="offset points", fontsize=9,
                   arrowprops=dict(arrowstyle="->"))
        a.set_xlabel("True airspeed [kt]"); a.set_ylabel("Pack power [kW]")
        a.set_title(f"{lab} — power required", weight="bold", fontsize=12)
        a.grid(alpha=0.25)
        a.set_ylim(0, min(s.p_av.max() * 1.15, s.p.max() * 1.6))

    # NASA published anchor
    ax[0].axvline(N["v_br_kt"], color="#b8860b", ls=":", lw=1.8)
    ax[0].annotate(f"NASA published\n$V_{{br}}$ = {N['v_br_kt']:.1f} kt",
                   (N["v_br_kt"], ax[0].get_ylim()[1] * 0.80), xytext=(-108, 0),
                   textcoords="offset points", fontsize=9, color="#8b6508",
                   arrowprops=dict(arrowstyle="->", color="#8b6508"))
    ax[0].axvline(N["v_max_kt"], color="gray", ls=":", lw=1.2)
    ax[0].annotate("NASA $V_{max}$", (N["v_max_kt"], ax[0].get_ylim()[1] * 0.10),
                   xytext=(4, 0), textcoords="offset points", fontsize=8, color="gray")
    ax[0].legend(fontsize=9, loc="upper left")
    ax[1].legend(fontsize=9, loc="upper left")
    fig.suptitle("v2 validation — power-required curves (model vs published anchor)",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig("v2_fig1_power_curve.png", dpi=150); plt.close(fig)
    print("fig1 done")


# ---------------------------------------------------------------- fig 2
def fig2():
    mN = build_nasa(); s = sweep(mN)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].stackplot(s.kt, s.ind, s.prof, s.ax,
                    labels=["induced (rotor)", "profile (blade)", "propulsive $T v_{ax}$"],
                    colors=["#4C72B0", "#DD8452", "#55A868"], alpha=0.85)
    ax[0].set_xlabel("TAS [kt]"); ax[0].set_ylabel("Shaft power [kW]")
    ax[0].set_title("Power decomposition", weight="bold", fontsize=11)
    ax[0].legend(fontsize=8.5, loc="upper left"); ax[0].grid(alpha=0.2)

    ax[1].plot(s.kt, s.ld, lw=2.4, color="#8c2d04")
    ax[1].set_xlabel("TAS [kt]"); ax[1].set_ylabel("L/D")
    ax[1].set_title("Aerodynamic efficiency", weight="bold", fontsize=11)
    ax[1].grid(alpha=0.2)

    ax2 = ax[2]; ax2.plot(s.kt, s.eta, lw=2.4, color="#5b2c8d", label=r"$\eta_p(J)$")
    ax2.set_xlabel("TAS [kt]"); ax2.set_ylabel(r"propulsive efficiency $\eta_p$",
                                               color="#5b2c8d")
    ax3 = ax2.twinx(); ax3.plot(s.kt, s.J, lw=1.8, ls="--", color="#b8860b")
    ax3.axhline(mN.ac.advance_ratio_max, color="crimson", ls=":", lw=1.2)
    ax3.set_ylabel("advance ratio J", color="#b8860b")
    ax3.annotate("$J_{max}$ floor", (s.kt.iloc[5], mN.ac.advance_ratio_max),
                 xytext=(0, 5), textcoords="offset points", fontsize=8, color="crimson")
    ax2.set_title("Propeller efficiency bucket [C24]", weight="bold", fontsize=11)
    ax2.grid(alpha=0.2)
    fig.suptitle("NASA 6TR-E — power breakdown and efficiency structure",
                 fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig("v2_fig2_power_breakdown.png", dpi=150); plt.close(fig)
    print("fig2 done")


# ---------------------------------------------------------------- fig 3
def fig3():
    mN = build_nasa(); ac = mN.ac
    rho, _, a = mN.env.state(ac.alt_cruise)
    V = N["v_br_kt"] * KT
    d = v2.cd_cruise_build(ac, rho, V, a, 0.0, math.radians(4.0))
    S = ac.geom.wing_area; k = ac.cal.cd_scale
    names = list(d); vals = [d[n_] * S * k / 0.09290 for n_ in names]   # ft^2
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].barh(names, vals, color="#4C72B0")
    for i, v_ in enumerate(vals):
        ax[0].text(v_ + 0.02, i, f"{v_:.2f}", va="center", fontsize=9)
    ax[0].set_xlabel("equivalent flat-plate area D/q [ft$^2$]")
    ax[0].set_title("Component parasite drag buildup", weight="bold", fontsize=12)
    ax[0].grid(alpha=0.2, axis="x")

    tot = sum(vals); pub = N["drag_d_over_q_m2"] / 0.09290
    ax[1].bar(["model\n(buildup)", "NASA\npublished"], [tot, pub],
              color=["#0b6e4f", "#b8860b"], width=0.55)
    for i, v_ in enumerate([tot, pub]):
        ax[1].text(i, v_ + 0.06, f"{v_:.3f} ft²", ha="center", fontsize=11, weight="bold")
    ax[1].set_ylabel("total D/q [ft$^2$]")
    ax[1].set_title(f"Validation: {100*(tot-pub)/pub:+.1f}% vs published",
                    weight="bold", fontsize=12)
    ax[1].set_ylim(0, max(tot, pub) * 1.25); ax[1].grid(alpha=0.2, axis="y")
    fig.suptitle("Parasite drag — independent buildup vs NASA NDARC value",
                 fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig("v2_fig3_drag_buildup.png", dpi=150); plt.close(fig)
    print("fig3 done")


# ---------------------------------------------------------------- fig 4
def fig4(which="nasa"):
    if which == "nasa":
        m = build_nasa(); dist = N["mission_trip_nm"] * 1852; lab = "NASA 6TR-E, 37.5 nm sizing trip"
    else:
        m = build_joby("current"); dist = 40e3; lab = "Joby-class (current cells), 40 km leg"
    r = m.fly(dist); df = r.telemetry; s = r.summary
    fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
    axes[0].plot(df.t, df.alt_m, color="#1f3b57", lw=2); axes[0].set_ylabel("Alt AGL [m]")
    axes[0].set_title(f"{lab} — {s['block_time_min']:.1f} min, {s['energy_kwh']:.1f} kWh, "
                      f"final SoC {100*s['soc_final']:.0f}% (reserve {100*s['reserve_soc']:.0f}%)",
                      fontsize=12.5, weight="bold")
    axes[1].plot(df.t, df.v_mps, color="#8c2d04", lw=2); axes[1].set_ylabel("TAS [m/s]")
    axes[2].plot(df.t, df.p_drawn_kw, color="#0b6e4f", lw=2); axes[2].set_ylabel("Pack power [kW]")
    axes[3].plot(df.t, df.tilt_deg, color="#DD8452", lw=2, label="tilt")
    axes[3].plot(df.t, df.alpha_deg, color="#5b2c8d", lw=1.5, ls="--", label="alpha")
    axes[3].set_ylabel("Angle [deg]"); axes[3].legend(fontsize=8.5, loc="upper right")
    axes[4].plot(df.t, 100 * df.soc, color="#5b2c8d", lw=2)
    axes[4].axhline(100 * s["reserve_soc"], ls="--", c="crimson", lw=1.4)
    axes[4].annotate(f"reserve {100*s['reserve_soc']:.0f}%",
                     (df.t.iloc[-1] * 0.99, 100 * s["reserve_soc"] + 1.5),
                     ha="right", color="crimson", fontsize=8.5)
    axes[4].set_ylabel("SoC [%]"); axes[4].set_xlabel("Time [s]")
    for a in axes:
        shade(a, df); a.grid(alpha=0.25); a.margins(x=0.005)
    hs = [Patch(facecolor=c, alpha=0.45, label=p.replace("_", " "))
          for p, c in PHASE_COLORS.items() if p in set(df.phase)]
    axes[0].legend(handles=hs, ncol=4, fontsize=8, loc="lower right", framealpha=0.95)
    fig.tight_layout(); fig.savefig(f"v2_fig4_mission_{which}.png", dpi=150); plt.close(fig)
    print(f"fig4 ({which}) done")


# ---------------------------------------------------------------- fig 5
def fig5():
    m = build_nasa(); r = m.fly(30e3); df = r.telemetry
    d = df[df.phase.isin(["vertical_climb", "transition_out", "climb"])]
    tmax = d[d.phase == "climb"].t.min() + 12 if (d.phase == "climb").any() else d.t.max()
    d = d[d.t <= tmax]
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    ax[0].plot(d.t, d.p_drawn_kw, color="#0b6e4f", lw=2.3); ax[0].set_ylabel("Pack power [kW]")
    ax[0].set_title("Transition detail — tilt and power emerge from the force balance,\n"
                    "not from a prescribed schedule [C9][C10]", fontsize=12, weight="bold")
    ax[1].plot(d.t, d.tilt_deg, color="#8c2d04", lw=2.3)
    ax[1].set_ylabel("Thrust tilt [deg]\n(90=up, 0=fwd)")
    ax[2].plot(d.t, 100 * d.lift_share, color="#4C72B0", lw=2.3)
    ax[2].set_ylabel("Wing lift share [%]")
    ax[3].plot(d.t, d.rpm, color="#b8860b", lw=2.3); ax[3].set_ylabel("Rotor RPM")
    ax[3].set_xlabel("Time [s]")
    for a in ax:
        shade(a, d); a.grid(alpha=0.25); a.margins(x=0.005)
    fig.tight_layout(); fig.savefig("v2_fig5_transition.png", dpi=150); plt.close(fig)
    print("fig5 done")


# ---------------------------------------------------------------- fig 6
def fig6():
    m = build_nasa(); ac = m.ac; V = ac.v_cruise
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5))

    ts = np.arange(2, 61, 2.0)
    for b, c in ((15, "#4C72B0"), (25, "#DD8452"), (35, "#C44E52")):
        y = [mv.reachable_offset(ac, V, t, math.radians(b), dt=0.2) for t in ts]
        ax[0].plot(ts, y, lw=2.3, color=c, label=f"bank {b}°")
    ax[0].set_xlabel("Time available [s]"); ax[0].set_ylabel("Reachable offset [m]")
    ax[0].set_title("Kinematic reachability\n(rate- and lag-limited)", weight="bold", fontsize=11)
    ax[0].legend(fontsize=9); ax[0].grid(alpha=0.25)

    banks = np.arange(0, math.degrees(ac.bank_max) + 0.1, 2.5)
    pr = [mv.manoeuvre_cost(m, ac.alt_cruise, V, 0.7, math.radians(b), 60.0)["power_ratio"]
          for b in banks]
    nf = [1 / math.cos(math.radians(b)) for b in banks]
    ax[1].plot(banks, pr, lw=2.4, color="#0b6e4f", label="power ratio")
    ax[1].plot(banks, nf, lw=1.6, ls="--", color="gray", label="load factor n")
    ax[1].set_xlabel("Bank angle [deg]"); ax[1].set_ylabel("ratio vs straight flight")
    ax[1].set_title("Energy price of turning\n($C_{Di}\\propto n^2$) [C25]", weight="bold", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].grid(alpha=0.25)

    offs = [100, 250, 500, 1000, 1500]; times = [10, 20, 30, 45, 60]
    Z = np.zeros((len(offs), len(times)))
    for i, o in enumerate(offs):
        for j, t in enumerate(times):
            f = mv.resolution_feasible(m, ac.alt_cruise, V, 0.55, o, t, 40e3)
            Z[i, j] = 0 if (not f.get("feasible", True)) else (2 if f["admissible"] else 1)
    im = ax[2].imshow(Z, cmap=matplotlib.colors.ListedColormap(
        ["#c92a2a", "#f0a500", "#2b8a3e"]), aspect="auto", vmin=0, vmax=2, origin="lower")
    ax[2].set_xticks(range(len(times))); ax[2].set_xticklabels(times)
    ax[2].set_yticks(range(len(offs))); ax[2].set_yticklabels(offs)
    ax[2].set_xlabel("Time available [s]"); ax[2].set_ylabel("Required offset [m]")
    ax[2].set_title("Resolution envelope\n(SoC 55%, 40 km remaining)", weight="bold", fontsize=11)
    cb = fig.colorbar(im, ax=ax[2], ticks=[0.33, 1.0, 1.67])
    cb.ax.set_yticklabels(["kinematic\ninfeasible", "energy\ninfeasible", "admissible"], fontsize=8)
    fig.suptitle("Tactical manoeuvre layer — NASA 6TR-E at best-range speed",
                 fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig("v2_fig6_maneuver.png", dpi=150); plt.close(fig)
    print("fig6 done")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = dict(f1=fig1, f2=fig2, f3=fig3, f4n=lambda: fig4("nasa"),
               f4j=lambda: fig4("joby"), f5=fig5, f6=fig6)
    if which == "all":
        for f in fns.values():
            f()
    else:
        fns[which]()