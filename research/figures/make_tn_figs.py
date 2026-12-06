"""
make_tn_figs.py
===============
Figures from `research/sweeps/tn_demand_sweep.py`, for the Tennessee results.

Reads the tidy CSV that sweep writes, so a figure can be redrawn without
re-running 69 simulations. Four figures, one per question:

  tn_demand.png      throughput and conflict rate vs offered demand, routed
                     against the direct counterfactual
  tn_strategic.png   terminal / rbs / scm2 at saturation
  tn_tactical.png    cooperative MVP against right-of-way
  tn_wind.png        wind realisations

USAGE
    python research/figures/make_tn_figs.py            # reads research/sweeps/out
    python research/figures/make_tn_figs.py --csv <path> --out <dir>
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = {"tn": "#13315c", "tn_direct": "#e4572e",
     "rbs": "#13315c", "scm2": "#2a9d8f", "terminal": "#f3b61f",
     "bluesky": "#8e6c8a", "rightofway": "#2a9d8f"}
LBL = {"tn": "routed (VORTAC structure)", "tn_direct": "direct point-to-point"}


def _band(ax, g, x, y, color, label):
    """Mean with a min-max band across seeds."""
    m = g[y].mean()
    ax.plot(m.index, m.values, "o-", color=color, label=label, lw=2, ms=5)
    lo, hi = g[y].min(), g[y].max()
    ax.fill_between(m.index, lo.values, hi.values, color=color, alpha=.15, lw=0)


def demand(d, out):
    dd = d[d.experiment == "demand"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    for net in ("tn_direct", "tn"):
        g = dd[dd.network == net].groupby("rate_per_hr")
        _band(ax[0], g, "rate_per_hr", "served_per_hr", C[net], LBL[net])
        _band(ax[1], g, "rate_per_hr", "n_intrusions", C[net], LBL[net])
        _band(ax[2], g, "rate_per_hr", "dep_delay_min", C[net], LBL[net])

    lim = dd.rate_per_hr.max()
    ax[0].plot([0, lim], [0, lim], ":", color="#999", lw=1.4, label="demand served in full")
    ax[0].set_ylabel("flights completed per hour")
    ax[0].set_title("Throughput saturates, then collapses", fontsize=11)
    # name the peak: the interesting number is where it turns over, not the slope
    for net, dy in (("tn_direct", 26), ("tn", -34)):
        m = dd[dd.network == net].groupby("rate_per_hr").served_per_hr.mean()
        pk = m.idxmax()
        ax[0].annotate(f"peak {m.max():.0f}/h at {pk:.0f}/h offered",
                       (pk, m.max()), textcoords="offset points", xytext=(-10, dy),
                       fontsize=8.5, color=C[net], ha="right", weight="bold",
                       arrowprops=dict(arrowstyle="-", color=C[net], lw=.8))
    ax[1].set_ylabel("measured separation violations")
    ax[1].set_title("Conflicts are flat until the knee", fontsize=11)
    ax[2].set_ylabel("mean departure delay [min]")
    ax[2].set_title("Delay is where the congestion shows first", fontsize=11)
    for a in ax:
        a.set_xlabel("offered demand [flights/hour]")
        a.grid(alpha=.3); a.legend(fontsize=8.5)
    fig.suptitle("Tennessee on internally generated demand — 6 h, calibrated Joby, "
                 "RBS + right-of-way, 3 seeds (band = min–max)", fontsize=11.5)
    fig.tight_layout()
    p = os.path.join(out, "tn_demand.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _layers(d, kind, order, out, fname, title, note):
    g = d[d.experiment == kind]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.1))
    metrics = [("served_pct", "flights completed [%]"),
               ("n_intrusions", "separation violations"),
               ("n_resolutions", "resolution manoeuvres"),
               ("dep_delay_min", "mean departure delay [min]")]
    for a, (col, lab) in zip(ax, metrics):
        mean = [g[g[kind] == k][col].mean() for k in order]
        err = [g[g[kind] == k][col].std() for k in order]
        a.bar(range(len(order)), mean, yerr=err, capsize=4,
              color=[C[k] for k in order])
        a.set_xticks(range(len(order))); a.set_xticklabels(order, fontsize=9)
        a.set_ylabel(lab); a.grid(axis="y", alpha=.3)
        for i, (v, e) in enumerate(zip(mean, err)):
            a.text(i, v + (e if np.isfinite(e) else 0) + 0.04 * max(mean),
                   f"{v:.3g}", ha="center", va="bottom", fontsize=9, weight="bold")
        a.set_ylim(0, 1.22 * max(m + (e if np.isfinite(e) else 0)
                                 for m, e in zip(mean, err)))
    fig.suptitle(title, fontsize=11.5)
    fig.text(0.5, -0.02, note, ha="center", fontsize=9, style="italic", color="#444")
    fig.tight_layout()
    p = os.path.join(out, fname)
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def wind(d, out):
    w = d[d.experiment == "wind"].sort_values("wind_kt")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
    for a, (col, lab) in zip(ax, [("served_pct", "flights completed [%]"),
                                  ("n_resolutions", "resolution manoeuvres"),
                                  ("energy_kwh", "mean energy per flight [kWh]")]):
        a.plot(w.wind_kt, w[col], "o-", color="#13315c", lw=2, ms=6)
        a.set_xlabel("wind speed [kt]"); a.set_ylabel(lab); a.grid(alpha=.3)
    ax[0].set_title("Service is untouched", fontsize=11)
    ax[1].set_title("Manoeuvring is not", fontsize=11)
    ax[2].set_title("Energy barely moves", fontsize=11)
    fig.suptitle("Tennessee, wind realisations at 90 flights/hour — one air mass, "
                 "Weibull speed, von Mises direction, 1/7-power shear, OU gusts",
                 fontsize=11.5)
    fig.text(0.5, -0.03,
             "Outbound and return legs cancel on a balanced network, so wind costs "
             "manoeuvring rather than energy.",
             ha="center", fontsize=9, style="italic", color="#444")
    fig.tight_layout()
    p = os.path.join(out, "tn_wind.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="research/sweeps/out/tn_sweep.csv")
    ap.add_argument("--out", default="research/sweeps/out")
    args = ap.parse_args()
    csv = args.csv if os.path.isabs(args.csv) else os.path.join(ROOT, args.csv)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    if not os.path.exists(csv):
        sys.exit(f"{csv} not found.\n\nRun it first:\n\n"
                 f"    python research/sweeps/tn_demand_sweep.py --out "
                 f"{os.path.dirname(args.csv)}\n")
    os.makedirs(out, exist_ok=True)
    d = pd.read_csv(csv)

    paths = [demand(d, out)]
    paths.append(_layers(
        d, "strategic", ["terminal", "rbs", "scm2"], out, "tn_strategic.png",
        "Tennessee strategic layers at saturation (90 flights/hour, 3 seeds)",
        "At saturation the trade inverts: RBS lets traffic fly and resolves it in "
        "the air; terminal metering and SCM2 hold it on the ground and buy near-zero "
        "conflicts at 31 points of service."))
    paths.append(_layers(
        d, "tactical", ["bluesky", "rightofway"], out, "tn_tactical.png",
        "Tennessee tactical layers at saturation (90 flights/hour, 3 seeds)",
        "One aircraft giving way beats two each flying half a resolution: fewer "
        "violations and a third fewer manoeuvres, for the same service."))
    paths.append(wind(d, out))
    for p in paths:
        print("  wrote", p)


if __name__ == "__main__":
    main()
