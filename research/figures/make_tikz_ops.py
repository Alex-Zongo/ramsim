"""
make_tikz_ops.py
================
Which operational lever actually moves the outcome. Reads ops_levers.csv.

  fig_ops_levers.tex   service against each lever, all four configurations,
                       plus a ranking of how much each lever moves service

WHAT IT PROVES, and what it cannot
Charger power dominates everything else by roughly an order of magnitude:
it moves service by ~60 points across 200-600 kW, where ground timing moves
it by under 3. That is consistent with the charger being the binding ceiling
in fig_tput, and it is the actionable result -- an operator buys throughput
with charger power, not with pads or faster boarding.

Two levers are NOT clean comparisons and the figure says so: reserve and
cruise speed both change the vehicle's range, which changes the range filter,
which changes which O-D pairs get filed. Their curves therefore mix a
capability effect with a demand-composition effect.

USAGE
    python research/figures/make_tikz_ops.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_ops")
NETS = ["nyc", "nyc_direct", "tn", "tn_direct"]
STY = {"nyc": "blue!55!black, very thick, mark=*",
       "nyc_direct": "blue!40, very thick, dashed, mark=square",
       "tn": "orange!80!black, very thick, mark=triangle*",
       "tn_direct": "orange!45, very thick, dashed, mark=diamond"}
LBL = {"nyc": "NYC routed", "nyc_direct": "NYC direct",
       "tn": "TN routed", "tn_direct": "TN direct"}
LEVERS = [("charger_kw", "charger power [kW]", "clean"),
          ("reserve_min", "cruise reserve [min]", "confounded"),
          ("ground_scale", "ground timing (x nominal)", "clean"),
          ("cruise_kt", "cruise speed [kt]", "confounded")]


def w(name, header, cols):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        for r in rows:
            f.write(" ".join(f"{v:.6g}" for v in r) + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


def main():
    csv = os.path.join(ROOT, "research", "sweeps", "out", "ops_levers.csv")
    if not os.path.exists(csv):
        sys.exit(f"{csv} not found.\n\n    python research/sweeps/ops_levers_sweep.py\n")
    d = pd.read_csv(csv)
    os.makedirs(TIKZ, exist_ok=True)
    print("data:")
    spread = {}
    for lev, _, _ in LEVERS:
        for net in NETS:
            g = d[(d.lever == lev) & (d.network == net)].groupby(lev)
            if g.ngroups == 0:
                continue
            w(f"{lev}_{net}.dat", f"{lev}  served  delay  energy  range",
              [g.served_pct.mean().index.values, g.served_pct.mean().values,
               g.dep_delay_min.mean().values, g.energy_kwh.mean().values,
               g.range_km.mean().values])
            spread.setdefault(lev, {})[net] = (g.served_pct.mean().max()
                                               - g.served_pct.mean().min())
    # the ranking panel: how much each lever moves service, per configuration
    w("spread.dat", "idx  " + "  ".join(NETS),
      [range(len(LEVERS))] + [[spread[l[0]].get(n, 0.0) for l in LEVERS]
                              for n in NETS])

    def series(lev, yi):
        return "".join(
            f"  \\addplot[{STY[n]}, mark size=1.4pt] table[x index=0, y index={yi}] "
            f"{{data_ops/{lev}_{n}.dat}};\n" for n in NETS)

    panels = ""
    for k, (lev, xlab, kind) in enumerate(LEVERS):
        tag = "" if kind == "clean" else r", title={\color{red!60!black}$\ast$}"
        panels += (f"\\nextgroupplot[xlabel={{{xlab}}}, ylabel={{completed [\\%]}}, "
                   f"ymin=0, ymax=105{tag}]\n" + series(lev, 1))
        if k == 0:
            panels += "  \\legend{" + ", ".join(LBL[n] for n in NETS) + "}\n"

    tex = r"""% Which operational lever moves the outcome.
% Standalone: pdflatex fig_ops_levers.tex   (reads data_ops/*.dat)
% Each lever file: 0 value | 1 served % | 2 delay min | 3 energy kWh | 4 range km
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{xcolor}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=5 by 1, horizontal sep=1.25cm},
  width=4.5cm, height=5.0cm,
  tick label style={font=\scriptsize}, xlabel style={font=\scriptsize},
  ylabel style={font=\scriptsize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!16},
  legend style={font=\tiny, draw=none, at={(0.5,-0.40)}, anchor=north,
                legend columns=4, column sep=4pt},
]
@PANELS@\nextgroupplot[title={How much each moves service},
               ylabel={service spread [pp]}, ymin=0, ybar, bar width=4pt,
               xtick={0,1,2,3},
               xticklabels={charger, reserve$^\ast$, ground, cruise$^\ast$},
               x tick label style={font=\scriptsize, rotate=35, anchor=north east}]
  \addplot[fill=blue!55!black, draw=none] table[x index=0, y index=1] {data_ops/spread.dat};
  \addplot[fill=blue!30, draw=none]       table[x index=0, y index=2] {data_ops/spread.dat};
  \addplot[fill=orange!80!black, draw=none] table[x index=0, y index=3] {data_ops/spread.dat};
  \addplot[fill=orange!40, draw=none]     table[x index=0, y index=4] {data_ops/spread.dat};
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=19cm, align=center]
  at ([yshift=-1.55cm]$(group c3r1.south)$)
  {Internally generated demand, 60 flights/hour for 3\,h on New York and 90 for
   6\,h on Tennessee, three seeds. ``Service spread'' is in PERCENTAGE POINTS
   (pp): the highest completion percentage the lever reaches minus the lowest,
   so a lever taking completion from 40\% to 100\% has a spread of 60\,pp.
   \textbf{Charger power dominates by an order
   of magnitude} --- it moves service @CHG@ points where ground timing moves it
   under 3 --- which is what the binding charger ceiling in
   \texttt{fig\_tput} predicts. {\color{red!60!black}$\ast$}\,Reserve and cruise
   speed also change the vehicle's RANGE, hence which O-D pairs are in range and
   get filed, so those two curves mix a capability effect with a change in the
   demand itself and are not clean single-variable comparisons.};
\end{tikzpicture}
\end{document}
"""
    chg = max(spread["charger_kw"].values())
    p = os.path.join(TIKZ, "fig_ops_levers.tex")
    open(p, "w").write(tex.replace("@PANELS@", panels).replace("@CHG@", f"{chg:.0f}"))
    print("sources:\n  wrote", os.path.relpath(p, ROOT))
    print("\nservice spread (percentage points) by lever:")
    print("  %-14s %s" % ("lever", "  ".join(f"{n:>11}" for n in NETS)))
    for lev, _, kind in LEVERS:
        print("  %-14s %s   %s" % (lev,
              "  ".join(f"{spread[lev].get(n, 0):11.1f}" for n in NETS),
              "" if kind == "clean" else "<- also changes range/demand"))


if __name__ == "__main__":
    main()
