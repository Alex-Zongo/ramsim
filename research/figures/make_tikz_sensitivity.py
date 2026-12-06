"""
make_tikz_sensitivity.py
========================
What the separation minimum costs, as pgfplots sources.

Reads the CSV from `research/sweeps/separation_sweep.py` and writes
`docs/tikz/data_sens/*.dat` plus `fig_sens_<net>.tex`.

The point of the figure: there is no UAM separation standard, the minimum is
a modelling choice, and across its defensible range the conflict count moves
by about an order of magnitude while service does not move at all. A conflict
rate quoted without the minimum behind it is not a result -- which is why
`config_used.yaml` ships with every run.

Both network configurations are plotted, because the route structure
concentrates traffic and could change the shape of the curve.

USAGE
    python research/figures/make_tikz_sensitivity.py --network nyc
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_sens")


def w(name, header, cols):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        for r in rows:
            f.write(" ".join(f"{v:.6g}" for v in r) + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


TEX = r"""% What the separation minimum costs -- @NETLABEL@.
% Standalone: pdflatex fig_sens_@NET@.tex   (reads data_sens/*.dat)
% Columns: 0 minimum [m] | 1-3 intrusions mean/lo/hi | 4-6 resolutions | 7-9 served %
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots, fillbetween}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.75cm},
  width=5.9cm, height=5.2cm, ymin=0,
  xlabel={lateral separation minimum [m]},
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.03,0.97)}, anchor=north west},
]
\nextgroupplot[title={Conflicts move @RATIO@$\times$},
               ylabel={separation violations}]
  \addplot[blue!55!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0, y index=1] {data_sens/lateral_@NET@.dat};
  \addlegendentry{routed}
  \addplot[gray!55!black, very thick, dashed, mark=square, mark size=1.5pt]
    table[x index=0, y index=1] {data_sens/lateral_@NET@_direct.dat};
  \addlegendentry{direct}
  \draw[red!70!black, thick, dotted] (axis cs:600,0)
    -- (axis cs:600,\pgfkeysvalueof{/pgfplots/ymax});
  \node[font=\tiny, text=red!70!black, rotate=90, anchor=north east]
    at (axis cs:585,\pgfkeysvalueof{/pgfplots/ymax}) {default 600\,m\ \ };
\nextgroupplot[title={So does the manoeuvring}, ylabel={resolution manoeuvres}]
  \addplot[blue!55!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0, y index=4] {data_sens/lateral_@NET@.dat};
  \addplot[gray!55!black, very thick, dashed, mark=square, mark size=1.5pt]
    table[x index=0, y index=4] {data_sens/lateral_@NET@_direct.dat};
  \draw[red!70!black, thick, dotted] (axis cs:600,0)
    -- (axis cs:600,\pgfkeysvalueof{/pgfplots/ymax});
\nextgroupplot[title={Service does not}, ylabel={flights completed [\%]},
               ymin=0, ymax=105]
  \addplot[blue!55!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0, y index=7] {data_sens/lateral_@NET@.dat};
  \addplot[gray!55!black, very thick, dashed, mark=square, mark size=1.5pt]
    table[x index=0, y index=7] {data_sens/lateral_@NET@_direct.dat};
  \draw[red!70!black, thick, dotted] (axis cs:600,0) -- (axis cs:600,105);
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=17.5cm, align=center]
  at ([yshift=-1.3cm]$(group c2r1.south)$)
  {@CAPTION@};
\end{tikzpicture}
\end{document}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="nyc", choices=["nyc", "tn"])
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    csv = args.csv or os.path.join(ROOT, "research", "sweeps", "out",
                                   f"separation_sweep_{args.network}.csv")
    if not os.path.exists(csv):
        sys.exit(f"{csv} not found.\n\nRun it first:\n\n"
                 f"    python research/sweeps/separation_sweep.py "
                 f"--network {args.network}\n")
    d = pd.read_csv(csv)
    os.makedirs(TIKZ, exist_ok=True)

    print("data:")
    stats = {}
    for net in (args.network, f"{args.network}_direct"):
        g = d[(d.experiment == "lateral") & (d.network == net)].groupby("sep_lateral_m")
        cols = [g.n_intrusions.mean().index.values]
        for col in ("n_intrusions", "n_resolutions", "served_pct"):
            cols += [g[col].mean().values, g[col].min().values, g[col].max().values]
        w(f"lateral_{net}.dat",
          "sep_m  intr_mean intr_lo intr_hi  resol_mean resol_lo resol_hi  "
          "served_mean served_lo served_hi", cols)
        im = g.n_intrusions.mean()
        sv = g.served_pct.mean()
        stats[net] = dict(lo=float(im.iloc[0]), hi=float(im.iloc[-1]),
                          ratio=(float(im.iloc[-1]) / max(float(im.iloc[0]), 1.0)),
                          serv_lo=float(sv.min()), serv_hi=float(sv.max()))

    r = stats[args.network]
    lbl = {"nyc": "New York", "tn": "Tennessee"}[args.network]
    cap = (f"Demand generated internally: Poisson departures at "
           f"{int(d.n_filed.mean()/ (3.0 if args.network==chr(39)+'nyc'+chr(39) else 6.0))} "
           f"flights/hour, three seeds, not a filed schedule. "
           f"No UAM separation standard exists, so the minimum is a modelling "
           f"choice. Across {int(d.sep_lateral_m.min())}--"
           f"{int(d.sep_lateral_m.max())}\\,m the routed network's violations go "
           f"{r['lo']:.0f} to {r['hi']:.0f} while completion stays between "
           f"{r['serv_lo']:.1f}\\% and {r['serv_hi']:.1f}\\%. A conflict rate "
           f"quoted without the minimum it was measured against is not a "
           f"result, which is why \\texttt{{config\\_used.yaml}} ships with "
           f"every run. Three seeds.")
    p = os.path.join(TIKZ, f"fig_sens_{args.network}.tex")
    open(p, "w").write(TEX.replace("@NET@", args.network)
                          .replace("@NETLABEL@", lbl)
                          .replace("@RATIO@", f"{r['ratio']:.0f}")
                          .replace("@CAPTION@", cap))
    print("sources:\n  wrote", os.path.relpath(p, ROOT))
    for n, v in stats.items():
        print(f"  {n:<12} violations {v['lo']:.0f} -> {v['hi']:.0f} "
              f"({v['ratio']:.0f}x)   service {v['serv_lo']:.1f}-{v['serv_hi']:.1f}%")


if __name__ == "__main__":
    main()
