"""
make_tikz_reserve.py
====================
How close the fleet flies to its reserve, routed against direct.

The SFRA 20-minute VFR reserve costs this airframe 26% of its usable energy,
so "did the leg close" is the wrong question to stop at: what matters
operationally is how much margin was left above the floor, and how many legs
were living on the edge of it.

Where a flight MAY spend reserve is specific, and worth stating because it is
what this figure measures:

  en route    no. Reaching the reserve triggers a diversion to the nearest
              reachable vertiport.
  holding     no. Same check: a holder that reaches the reserve diverts.
  on final    YES. Once committed to the approach the aircraft lands rather
              than going around on an empty battery, so it may spend into the
              reserve, and is only given up at the hard floor.

So reserve borrowing happens at exactly one place -- congested arrivals that
hold down to the reserve and then commit -- and it is visible as a NEGATIVE
margin at arrival.

  margin at arrival   soc_arr - reserve_floor, in PERCENTAGE POINTS of usable
                      energy, for legs that completed. A
                      small positive margin is a leg that only just made it;
                      a negative one is a leg that landed on borrowed reserve.
  diverted on energy  legs that reached the reserve en route or while holding
                      and peeled off to an alternate.

  fig_reserve_tn.tex   margin distribution, margin against leg length, and the
                       outcome split, for the routed network and the direct one

USAGE
    python research/figures/make_tikz_reserve.py --rate 24 --hours 6
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_reserve")


def w(name, header, cols, comments=None):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols]) \
        if cols and len(cols[0]) else np.empty((0, len(cols)))
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        for i, r in enumerate(rows):
            line = " ".join(f"{v:.6g}" for v in r)
            if comments is not None:
                line += f"  % {comments[i]}"
            f.write(line + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


def one(network, rate, hours):
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    routed = bool(net.routes)
    sched = build_schedule(rate_per_hr=rate, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=5, routed=routed)
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net,
                     strategic=RationBySchedule(), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), hours * 3600.0 + 3600.0)
    res = res if isinstance(res, dict) else vars(res)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]

    done = dem[dem.status == "served"]
    margin = (done.soc_arr - sim.reserve).dropna() * 100.0       # percentage points
    # leg length flown, for the margin-vs-distance panel
    dist = []
    for _, row in done.iterrows():
        o, d = row.origin, row.landed_at or row.requested_dest
        try:
            got = net.path_for(o, d) if net.routes else None
            dist.append(net.route_length_km(got[0]) if got
                        else net.distance_km(o, d))
        except Exception:
            dist.append(np.nan)
    return sim, res, dem, done, np.asarray(margin), np.asarray(dist, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=90.0,
                    help="matches the rest of the Tennessee figure set; "
                         "the margin is a per-leg property so this "
                         "changes little, but a mixed-rate figure set "
                         "is not comparable")
    ap.add_argument("--hours", type=float, default=6.0)
    args = ap.parse_args()
    os.makedirs(TIKZ, exist_ok=True)

    summary = {}
    print("data:")
    for net in ("tn", "tn_direct"):
        sim, res, dem, done, margin, dist = one(net, args.rate, args.hours)
        reserve_pct = 100.0 * sim.reserve

        # margin histogram
        if len(margin):
            edges = np.linspace(0, max(60.0, float(np.percentile(margin, 99))), 25)
            cnt, _ = np.histogram(margin, bins=edges)
            w(f"margin_hist_{net}.dat", "bin_centre_pp  count",
              [0.5 * (edges[:-1] + edges[1:]), cnt])
        # margin against leg length
        ok = np.isfinite(dist) & np.isfinite(margin)
        w(f"margin_vs_dist_{net}.dat", "dist_km  margin_pp",
          [dist[ok], margin[ok]])
        # outcome split
        borrowed = int((margin < 0.0).sum())
        thin = int(((margin >= 0.0) & (margin < 10.0)).sum())
        counts = [int((dem.status == "served").sum()) - thin - borrowed, thin,
                  borrowed, int(res["n_divert_energy"]),
                  int((dem.status == "not_departed").sum())]
        w(f"outcome_{net}.dat", "idx  count",
          [range(len(counts)), counts],
          comments=["served, >10 pp margin", "served, <10 pp margin",
                    "served ON BORROWED RESERVE", "diverted on energy",
                    "never departed"])
        summary[net] = dict(reserve_pct=reserve_pct, n=len(dem),
                            served=int((dem.status == "served").sum()),
                            thin=thin, borrowed=borrowed,
                            div=int(res["n_divert_energy"]),
                            med=float(np.median(margin)) if len(margin) else float("nan"),
                            p10=float(np.percentile(margin, 10)) if len(margin) else float("nan"))

    rp = summary["tn"]["reserve_pct"]
    tex = r"""% How close the Tennessee fleet flies to its reserve floor.
% Standalone: pdflatex fig_reserve_tn.tex   (reads data_reserve/*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc, patterns}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.75cm},
  width=5.9cm, height=5.2cm, ymin=0,
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.97,0.97)}, anchor=north east},
]
% ---- 1. margin distribution -------------------------------------------------
\nextgroupplot[title={Margin left above the reserve},
               xlabel={arrival SoC above the floor [pp]}, ylabel={flights}]
  \addplot[ybar interval, fill=blue!28, draw=blue!55!black]
    table[x index=0, y index=1] {data_reserve/margin_hist_tn.dat};
  \addlegendentry{routed}
  \addplot[ybar interval, fill=none, draw=gray!60!black, postaction={pattern=north east lines}]
    table[x index=0, y index=1] {data_reserve/margin_hist_tn_direct.dat};
  \addlegendentry{direct}
% ---- 2. margin against leg length -------------------------------------------
\nextgroupplot[title={Thin margins are the long legs},
               xlabel={leg flown [km]}, ylabel={margin [pp]},
               legend style={font=\scriptsize, draw=none, at={(0.97,0.97)},
                             anchor=north east}]
  \addplot[only marks, mark=*, mark size=1.1pt, blue!55!black, opacity=.65]
    table[x index=0, y index=1] {data_reserve/margin_vs_dist_tn.dat};
  \addlegendentry{routed}
  \addplot[only marks, mark=square, mark size=1.1pt, gray!55!black, opacity=.65]
    table[x index=0, y index=1] {data_reserve/margin_vs_dist_tn_direct.dat};
  \addlegendentry{direct}
  \draw[red!70!black, thick, dashed] (axis cs:0,10) -- (axis cs:200,10);
  \node[font=\tiny, text=red!70!black, anchor=north west, align=left]
    at (axis cs:2,9) {10 pp: one hold or a\\headwind from the floor};
% ---- 3. outcome --------------------------------------------------------------
\nextgroupplot[title={Outcome}, ylabel={flights}, ybar, bar width=6pt,
               xtick={0,1,2,3,4},
               xticklabels={$>$10\,pp margin, $<$10\,pp margin, {\bfseries borrowed reserve}, diverted on energy, never departed},
               x tick label style={font=\scriptsize, rotate=32, anchor=north east},
               legend style={font=\scriptsize, draw=none, at={(0.97,0.97)},
                             anchor=north east}]
  \addplot[fill=blue!40!white, draw=blue!55!black]
    table[x index=0, y index=1] {data_reserve/outcome_tn.dat};
  \addlegendentry{routed}
  \addplot[fill=gray!28, draw=gray!60!black, postaction={pattern=north east lines}]
    table[x index=0, y index=1] {data_reserve/outcome_tn_direct.dat};
  \addlegendentry{direct}
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=17.5cm, align=center]
  at ([yshift=-1.75cm]$(group c2r1.south)$)
  {Internally generated demand, @RATE@ flights/hour for @HRS@\,h, not a filed schedule. Margins are in PERCENTAGE POINTS (pp) of usable energy: the arrival state of charge minus the reserve floor, both as a fraction of the same 168.3\,kWh of USABLE energy --- which is 85\% of the 198\,kWh nameplate pack, not the nameplate itself, because the simulator's state of charge counts against usable energy. An arrival at 40\% against a 26\% floor is a margin of 14\,pp --- not 14\%, which would be a different and smaller number. The reserve floor is @RES@\% of usable energy --- the FAA powered-lift SFAR's
   20-minute VFR requirement, priced on shaft energy at this aircraft's cruise.
   A flight reaching it en route or in the hold diverts; a flight already on
   final does NOT --- it lands rather than going around on an empty battery.
   So a negative margin is a real arrival on borrowed reserve, and at this
   density it is where congestion ends up: holders burn down to the floor and
   then commit.};
\end{tikzpicture}
\end{document}
""".replace("@RES@", f"{rp:.0f}").replace("@RATE@", f"{args.rate:.0f}").replace("@HRS@", f"{args.hours:.0f}")
    p = os.path.join(TIKZ, "fig_reserve_tn.tex")
    open(p, "w").write(tex)
    print("sources:\n  wrote", os.path.relpath(p, ROOT))

    print(f"\nreserve floor {rp:.1f}% of usable")
    print("%-11s %6s %7s %9s %9s %9s %9s %8s" %
          ("network", "legs", "served", "thin<10pp", "BORROWED", "diverted",
           "med margin", "p10"))
    for n, v in summary.items():
        print("%-11s %6d %7d %9d %9d %9d %9.1f %8.1f" %
              (n, v["n"], v["served"], v["thin"], v["borrowed"], v["div"],
               v["med"], v["p10"]))


if __name__ == "__main__":
    main()
