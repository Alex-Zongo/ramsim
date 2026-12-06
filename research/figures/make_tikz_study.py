"""
make_tikz_study.py
==================
Deconfliction and vertiport figures for one schedule, as pgfplots sources.

Runs a schedule once, then writes `docs/tikz/data_study_@NET@/*.dat` and the
`fig_study_*.tex` that read them. Everything is editable in LaTeX afterwards;
re-run this only to change the numbers.

  fig_study_<net>_conflicts.tex   conflicts and resolutions over the day, and
                                  the separation actually achieved
  fig_study_<net>_geometry.tex    encounter geometry and resolution mechanism
  fig_study_<net>_vertiport.tex   per vertiport: movements, and delay split
                                  into the layer that caused it

Run it once per configuration. ROUTED and DIRECT are different networks and
get different figures -- the route structure is an input, and the whole point
of carrying a direct counterfactual is to see what it costs:

    for n in nyc nyc_direct tn tn_direct; do
        python research/figures/make_tikz_study.py --network $n
    done

SEPARATION is reported two ways on purpose. `closest approach` is the minimum
distance reached by EVERY pair that came near each other, which is the
distribution the standard has to sit inside; `intrusions` are the subset that
breached it. Reporting only the breaches hides how close the rest came.

USAGE
    python research/figures/make_tikz_study.py --network nyc --rate 60
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _demand                                                       # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")


def data_dir(network):
    """One directory per network configuration.

    These used to share a single `data_study_@NET@/`, so running the script for a
    second network silently replaced the first one's numbers while leaving its
    PDFs in place -- a figure captioned New York showing Tennessee. Each
    configuration now owns its directory and its own .tex.
    """
    return os.path.join(TIKZ, f"data_study_{network}")


def w(DATA, name, header, cols, comments=None):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        for i, r in enumerate(rows):
            line = " ".join(f"{v:.6g}" for v in r)
            if comments is not None:
                line += f"  % {comments[i]}"
            f.write(line + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


def run(network, rate, hours):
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
    return sim, (res if isinstance(res, dict) else vars(res))


def emit(sim, res, sp_lat, network):
    DATA = data_dir(network)
    ev = sim.events_df()
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]

    # ---- 1. over the day, in 15-minute bins -------------------------------
    BIN = 900.0
    kinds = ("resolved", "intrusion")
    tmax = max(float(ev.t.max()) if len(ev) else 0.0,
               float(dem.actual_dep_s.max() or 0.0)) + BIN
    edges = np.arange(0, tmax + BIN, BIN)
    cols = [edges[:-1] / 60.0]
    for k in kinds:
        sub = ev[ev.kind == k]
        cols.append(np.histogram(sub.t.values, bins=edges)[0] if len(sub)
                    else np.zeros(len(edges) - 1))
    dep = dem.actual_dep_s.dropna().values
    cols.append(np.histogram(dep, bins=edges)[0])
    w(DATA, "timeline.dat", "t_min  resolutions  intrusions  departures", cols)

    # ---- 2. separation achieved -------------------------------------------
    # every pair that came near each other, not only the breaches
    mins = np.array([v[0] for v in sim._min_sep.values()], dtype=float)
    mins = mins[np.isfinite(mins)]
    if len(mins):
        hi = max(float(np.percentile(mins, 99)), sp_lat * 2.5)
        edges = np.linspace(0, hi, 31)
        cnt, _ = np.histogram(mins, bins=edges)
        w(DATA, "sep_hist.dat", "bin_centre_m  count  cumulative_frac",
          [0.5 * (edges[:-1] + edges[1:]), cnt, np.cumsum(cnt) / max(cnt.sum(), 1)])
    it = ev[ev.kind == "intrusion"]
    if len(it):
        w(DATA, "sep_intrusions.dat", "sep_m  sep_z_m  t_min",
          [it.sep_m.values, it.sep_z_m.fillna(0).values, it.t.values / 60.0])

    # ---- 3. geometry and mechanism ----------------------------------------
    geo = (it.geometry.value_counts() if len(it) and "geometry" in it
           else pd.Series(dtype=int))
    order_g = ["head-on", "crossing", "same-track", "vertical"]
    w(DATA, "geometry.dat", "idx  count",
      [range(len(order_g)), [int(geo.get(g, 0)) for g in order_g]],
      comments=order_g)
    rs = ev[ev.kind == "resolved"]
    rc = rs.rtype.value_counts() if len(rs) and "rtype" in rs else pd.Series(dtype=int)
    # This study always instantiates RightOfWayMVP, so every resolution uses the
    # velocity-vector mechanism. Split that mechanism by EXECUTION OUTCOME rather
    # than retaining a zero-valued lateral-offset comparator category.
    # SATURATED and NO-COMMAND are different things. A saturated resolution IS
    # one of the commanded ones -- MVP
    # divides its magnitude by time-to-CPA, so a late conflict asks for an
    # unflyable turn, and the command is clipped to the bank limit rather than
    # refused. It is a SUBSET of the bar above it. los_no_tactical is the real
    # failure: no command could be produced at all.
    sat = int((ev.kind == "resolution_saturated").sum())
    nocmd = int((ev.kind == "los_no_tactical").sum())
    n_vector = int(rc.get("velocity-vector", 0))
    n_offset = int(rc.get("lateral-offset", 0))
    if n_offset:
        raise RuntimeError("RightOfWayMVP study unexpectedly emitted lateral-offset resolutions")
    w(DATA, "mechanism.dat", "idx  count",
      [[0, 1], [max(n_vector - sat, 0), sat]],
      comments=["velocity-vector command flown as issued",
                "velocity-vector command clipped at the bank limit"])
    w(DATA, "failures.dat", "idx  count",
      [[0, 1], [sat, nocmd]],
      comments=["commanded but CLIPPED at the bank limit",
                "no command possible at all (los_no_tactical)"])

    # ---- 4. per vertiport ---------------------------------------------------
    codes = sorted({c for c in dem.origin} | {c for c in dem.requested_dest})
    dd = dem[dem.actual_dep_s.notna()]
    rows, lab = [], []
    for i, c in enumerate(codes):
        out_ = dd[dd.origin == c]
        inn = dem[dem.requested_dest == c]
        strat = float(out_.strategic_delay_s.mean() / 60) if len(out_) else 0.0
        grnd = float(((out_.dep_delay_s - out_.strategic_delay_s)
                      .clip(lower=0)).mean() / 60) if len(out_) else 0.0
        hold = float(inn.hold_min.mean()) if len(inn) else 0.0
        rows.append((i, len(out_), len(inn), strat, grnd, hold))
        lab.append(c)
    w(DATA, "vertiport.dat",
      "idx  departures  arrivals  strategic_min  ground_min  hold_min",
      list(zip(*rows)) if rows else [[], [], [], [], [], []], comments=lab)
    return codes, len(dem), res


TEX_CONFLICTS = r"""% Conflicts, resolutions and the separation actually achieved.
% Standalone: pdflatex fig_study_conflicts.tex   (reads data_study_@NET@/*.dat)
% timeline.dat: 0 t_min | 1 resolutions | 2 intrusions | 3 departures
% sep_hist.dat: 0 bin centre [m] | 1 count | 2 cumulative fraction
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.3cm},
  width=7.8cm, height=5.8cm, ymin=0,
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!16}, enlarge y limits={upper, value=0.22},
  legend style={font=\scriptsize, draw=none, at={(0.97,0.97)}, anchor=north east},
]
% ---- over the day -----------------------------------------------------------
\nextgroupplot[title={@NETLABEL@: conflict activity},
               xlabel={time [min]}, ylabel={separation violations per 15 min},
               axis y line*=left, ymin=0,
               legend style={font=\scriptsize, draw=none, at={(0.02,0.97)},
                             anchor=north west}]
  \addplot[red!70!black, very thick, mark=*, mark size=1.3pt]
    table[x index=0, y index=2] {data_study_@NET@/timeline.dat};
  \addlegendentry{separation violations (left)}
  \addplot[gray!55!black, thick, dash dot, forget plot] coordinates {(0,0) (0,0)};
% ---- separation achieved -----------------------------------------------------
\nextgroupplot[title={Separation achieved},
               xlabel={closest approach [m]}, ylabel={pairs},
               legend style={font=\scriptsize, draw=none, at={(0.97,0.72)},
                             anchor=north east}]
  \addplot[ybar interval, fill=teal!30, draw=teal!60!black]
    table[x index=0, y index=1] {data_study_@NET@/sep_hist.dat};
  \addlegendentry{closest approach}
  \draw[red!70!black, very thick, dashed]
    (axis cs:@SEP@,0) -- (axis cs:@SEP@,\pgfkeysvalueof{/pgfplots/ymax});
  \node[font=\scriptsize, text=red!70!black, anchor=south west, rotate=90]
    at (axis cs:@SEP@,1) {\ lateral minimum @SEP@\,m};
\end{groupplot}
% departures and resolutions on their own scale, over the left panel
\begin{axis}[
  at={(group c1r1.south west)}, anchor=south west,
  width=7.8cm, height=5.8cm, axis y line*=right, axis x line=none,
  ymin=0, ylabel={departures / manoeuvres per 15 min},
  ylabel style={font=\footnotesize}, tick label style={font=\footnotesize},
  legend style={font=\scriptsize, draw=none, at={(0.98,0.97)}, anchor=north east},
]
  \addplot[ybar interval, fill=gray!20, draw=none]
    table[x index=0, y index=3] {data_study_@NET@/timeline.dat};
  \addlegendentry{departures (right)}
  \addplot[blue!55!black, very thick] table[x index=0, y index=1]
    {data_study_@NET@/timeline.dat};
  \addlegendentry{resolutions (right)}
\end{axis}
\node[anchor=north, font=\scriptsize\itshape, text width=17cm, align=center]
  at ([yshift=-1.25cm]$(group c1r1.south)!0.5!(group c2r1.south)$)
  {@BASIS@ Violations are on the LEFT axis and departures and manoeuvres on
   the right, because they differ by an order of magnitude and a shared axis
   flattens the violations into the baseline. The right panel is every pair that came within detection range, not only the
   breaches. Reporting only violations hides how close the rest of the traffic
   came, which is the distribution a separation standard actually has to sit
   inside. The pairs near zero are real but are not an airspace phenomenon:
   the detector includes aircraft on APPROACH, and two converging on the same
   pad are genuinely co-located. See \texttt{fig\_where\_@NETTEX@} for the
   terminal/en-route split.};
\end{tikzpicture}
\end{document}
"""

TEX_GEOMETRY = r"""% What the conflicts were, and what was done about them.
% Standalone: pdflatex fig_study_geometry.tex   (reads data_study_@NET@/*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc, patterns}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.2cm},
  width=6.6cm, height=5.4cm, ymin=0,
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  enlarge y limits={upper, value=0.20},
  nodes near coords={\pgfmathprintnumber[precision=0,fixed]{\pgfplotspointmeta}},
  every node near coord/.append style={font=\scriptsize},
  x tick label style={font=\scriptsize, rotate=22, anchor=north east},
]
\nextgroupplot[title={@NETLABEL@: encounter geometry}, ylabel={count},
               ybar, bar width=16pt, xtick={0,1,2,3},
               xticklabels={head-on, crossing, same-track, vertical}]
  \addplot[fill=red!32!white, draw=red!70!black]
    table[x index=0, y index=1] {data_study_@NET@/geometry.dat};
\nextgroupplot[title={MVP command execution}, ylabel={count},
               ybar, bar width=16pt, xtick={0,1},
               xticklabels={flown as commanded, clipped at bank limit}]
  \addplot[fill=blue!35!white, draw=blue!55!black]
    table[x index=0, y index=1] {data_study_@NET@/mechanism.dat};
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=15cm, align=center]
  at ([yshift=-1.5cm]$(group c1r1.south)!0.5!(group c2r1.south)$)
  {@BASIS@ Encounters are classified as head-on for heading differences of at
   least @HEADON@$^\circ$, same-track below @SAME@$^\circ$, and crossing otherwise;
   the vertical category takes precedence when the current altitude difference
   exceeds 300\,ft. All @TOT@ tactical
   resolutions use velocity-vector MVP. Of these, @SAT@ were clipped, not
   failed: MVP divides its magnitude by
   time-to-CPA, so a late conflict asks for an unflyable turn and the command
   is capped at the bank limit rather than refused --- the aircraft flies the
   largest turn it has. Occasions where no command was possible at all are
   counted separately as \texttt{los\_no\_tactical}, and there were @NOCMD@.};
\end{tikzpicture}
\end{document}
"""

TEX_VERTIPORT = r"""% Per vertiport: movements, and the delay split by the layer that caused it.
% Standalone: pdflatex fig_study_vertiport.tex   (reads data_study_@NET@/vertiport.dat)
% Columns: 0 idx | 1 departures | 2 arrivals | 3 strategic_min | 4 ground_min | 5 hold_min
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.0cm},
  width=8.0cm, height=5.6cm, ymin=0,
  xtick=@XTICK@, xticklabels={@XLAB@},
  x tick label style={font=\scriptsize, rotate=40, anchor=north east},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.5,-0.42)}, anchor=north,
                legend columns=3, column sep=5pt},
]
\nextgroupplot[title={@NETLABEL@: movements}, ylabel={flights}, ybar, bar width=6pt]
  \addplot[fill=teal!45!white, draw=teal!65!black]
    table[x index=0, y index=1] {data_study_@NET@/vertiport.dat};
  \addplot[fill=orange!45!white, draw=orange!75!black]
    table[x index=0, y index=2] {data_study_@NET@/vertiport.dat};
  \legend{departures, arrivals}
\nextgroupplot[title={Mean delay per flight, by cause},
               ylabel={[min]}, ybar stacked, bar width=9pt,
               legend style={font=\scriptsize, draw=none, at={(0.5,-0.42)},
                             anchor=north, legend columns=3, column sep=5pt}]
  \addplot[fill=blue!55!black, draw=none]
    table[x index=0, y index=3] {data_study_@NET@/vertiport.dat};
  \addplot[fill=orange!75!black, draw=none]
    table[x index=0, y index=4] {data_study_@NET@/vertiport.dat};
  \addplot[fill=yellow!70!orange, draw=none]
    table[x index=0, y index=5] {data_study_@NET@/vertiport.dat};
  \legend{strategic metering, ground / capacity, airborne holding}
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=17cm, align=center]
  at ([yshift=-2.1cm]$(group c1r1.south)!0.5!(group c2r1.south)$)
  {@BASIS@ Departure delay is split into the part the strategic layer imposed and the
   part left over, which is capacity. Holding is attributed to the ARRIVAL
   vertiport, since that is where the constraint is -- a flight cancelled for
   want of a slot shows up at its origin while the cause sits at the other
   end.};
\end{tikzpicture}
\end{document}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="nyc",
                    choices=["nyc", "nyc_direct", "tn", "tn_direct"])
    ap.add_argument("--rate", type=float, default=60.0)
    ap.add_argument("--hours", type=float, default=3.0)
    args = ap.parse_args()

    os.makedirs(TIKZ, exist_ok=True)
    print(f"running {args.network} at {args.rate:.0f}/hr for {args.hours:.0f} h ...")
    sim, res = run(args.network, args.rate, args.hours)
    sp_lat = sim.sp.sep_lateral_m
    print("data:")
    codes, n_dem, res = emit(sim, res, sp_lat, args.network)

    tac = sim.tactical
    xtick = "{" + ",".join(str(i) for i in range(len(codes))) + "}"
    xlab = ",".join(codes)
    print("sources:")
    for name, body in (
        (f"fig_study_{args.network}_conflicts.tex", TEX_CONFLICTS.replace("@SEP@", f"{sp_lat:.0f}")),
        (f"fig_study_{args.network}_geometry.tex",
         TEX_GEOMETRY.replace("@HEADON@", f"{getattr(tac,'head_on_deg',135):.0f}")
                     .replace("@SAME@", f"{getattr(tac,'same_track_deg',45):.0f}")),
        (f"fig_study_{args.network}_vertiport.tex",
         TEX_VERTIPORT.replace("@XTICK@", xtick).replace("@XLAB@", xlab)),
    ):
        p = os.path.join(TIKZ, name)
        nocmd = int((sim.events_df().kind == "los_no_tactical").sum())
        lbl = {"nyc": "New York, routed", "nyc_direct": "New York, direct",
               "tn": "Tennessee, routed", "tn_direct": "Tennessee, direct"}.get(
                   args.network, args.network)
        bas = _demand.basis(args.network, args.rate, args.hours)
        # a raw underscore inside \texttt{} is a subscript in LaTeX
        nettex = args.network.replace("_", r"\_")
        open(p, "w").write(body.replace("@BASIS@", bas)
                               .replace("@NETTEX@", nettex)
                               .replace("@NOCMD@", str(nocmd))
                               .replace("@SAT@", str(int((sim.events_df().kind == "resolution_saturated").sum())))
                               .replace("@TOT@", str(int((sim.events_df().kind == "resolved").sum())))
                               .replace("@NET@", args.network)
                               .replace("@NETLABEL@", lbl))
        print("  wrote", os.path.relpath(p, ROOT))

    print(f"\n{n_dem} demand flights | {res['n_intrusions']} violations, "
          f"{res['n_resolutions']} manoeuvres, {res['n_los']} resolver failures")
    print(f"compile:  cd docs/tikz && pdflatex -interaction=nonstopmode "
          f"fig_study_{args.network}_conflicts.tex")


if __name__ == "__main__":
    main()
