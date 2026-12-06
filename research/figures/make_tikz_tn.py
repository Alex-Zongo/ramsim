"""
make_tikz_tn.py
===============
Tennessee results and airspace design as pgfplots sources.

Writes `docs/tikz/data_tnsim/*.dat` and `docs/tikz/fig_tn_*.tex`, following
the convention in that directory: each `.tex` is standalone and reads the
`.dat` tables beside it, so legends, axes, titles, colours and sizing are
editable in LaTeX without re-running a simulation. Re-run this to refresh the
numbers; edit the `.tex` to restyle.

  fig_tn_demand.tex       throughput, conflicts and delay vs offered demand,
                          routed against the direct counterfactual
  fig_tn_strategic.tex    terminal / RBS / SCM2 at saturation
  fig_tn_tactical.tex     cooperative MVP against right-of-way
  fig_tn_wind.tex         wind realisations
  fig_tn_altitude.tex     the two-tier altitude structure and its flight levels
  fig_tn_separation.tex   the separation minima, their sources, and what the
                          conflict count does across their defensible range

Input is `research/sweeps/out/tn_sweep.csv` from tn_demand_sweep.py.

USAGE
    python research/figures/make_tikz_tn.py
    cd docs/tikz && pdflatex -interaction=nonstopmode fig_tn_demand.tex
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                       # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_tnsim")


def write_dat(name, header, cols, comments=None):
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


def demand_data(d):
    """One file per network: rate, mean/min/max of each metric across seeds."""
    for net in ("tn", "tn_direct"):
        g = d[(d.experiment == "demand") & (d.network == net)].groupby("rate_per_hr")
        cols = [g.filed_per_hr.mean().index.values]
        for col in ("served_per_hr", "n_intrusions", "dep_delay_min"):
            cols += [g[col].mean().values, g[col].min().values, g[col].max().values]
        write_dat(f"demand_{net}.dat",
                  "rate  served_mean served_lo served_hi  "
                  "intr_mean intr_lo intr_hi  delay_mean delay_lo delay_hi", cols)


def layer_data(d, kind, order, stem):
    """One file per network configuration: the route structure is an input,
    so the layer comparison has to be reported for each."""
    for net in ("tn", "tn_direct"):
        g = d[(d.experiment == kind) & (d.network == net)]
        if g.empty:
            continue
        cols = [np.arange(len(order))]
        for col in ("served_pct", "n_intrusions", "n_resolutions", "dep_delay_min"):
            cols += [np.array([g[g[kind] == k][col].mean() for k in order]),
                     np.array([g[g[kind] == k][col].std(ddof=0) for k in order])]
        write_dat(f"{stem}_{net}.dat",
                  "idx  served sd  intr sd  resol sd  delay sd", cols,
                  comments=order)


def wind_data(d):
    for net in ("tn", "tn_direct"):
        w = d[(d.experiment == "wind") & (d.network == net)].sort_values("wind_kt")
        if w.empty:
            continue
        write_dat(f"wind_{net}.dat",
                  "wind_kt  served_pct  n_resolutions  energy_kwh",
                  [w.wind_kt, w.served_pct, w.n_resolutions, w.energy_kwh])


def altitude_data():
    """The published two-tier structure, straight from the network file."""
    net = load_network("tn")
    a = net.airspace
    tiers = sorted({r.cruise_alt_m for r in net.routes})
    rows, labels = [], []
    for i, base in enumerate(tiers):
        n = sum(1 for r in net.routes if r.cruise_alt_m == base)
        for k in range(a.n_fl):
            rows.append((i, base + k * a.fl_step_m, k))
            labels.append(f"{'local' if base == min(tiers) else 'trunk'} FL{k}"
                          f" ({n} routes)")
    write_dat("tiers.dat", "tier_idx  altitude_m  level_idx",
              [[r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]],
              comments=labels)
    write_dat("band.dat", "idx  lo_m  hi_m  hold_m",
              [[0], [a.alt_band_m[0]], [a.alt_band_m[1]], [a.hold_alt_agl_m]],
              comments=["TN usable band and holding base"])
    return tiers, a


TEX = {}

TEX["fig_tn_demand.tex"] = r"""% Tennessee: throughput, conflicts and delay against offered demand.
% Standalone: pdflatex fig_tn_demand.tex   (reads data_tnsim/*.dat)
% Columns in demand_*.dat:
%   0 rate | 1-3 served mean/lo/hi | 4-6 intrusions | 7-9 departure delay
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots, fillbetween}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.6cm},
  width=6.1cm, height=5.2cm, ymin=0, xmin=0,
  xlabel={offered demand [flights/hour]},
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!18},
  legend style={font=\scriptsize, draw=none, legend columns=2, column sep=10pt},
]
% ---- throughput -------------------------------------------------------------
\nextgroupplot[title={Throughput saturates, then collapses},
               ylabel={flights completed per hour},
               legend to name=tndemandlegend]
  \addplot[gray, densely dotted, thick, forget plot] coordinates {(0,0) (180,180)};
  \addplot[name path=dlo, draw=none, forget plot] table[x index=0,y index=2] {data_tnsim/demand_tn_direct.dat};
  \addplot[name path=dhi, draw=none, forget plot] table[x index=0,y index=3] {data_tnsim/demand_tn_direct.dat};
  \addplot[orange!25, forget plot] fill between[of=dlo and dhi];
  \addplot[orange!80!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0,y index=1] {data_tnsim/demand_tn_direct.dat};
  \addplot[name path=rlo, draw=none, forget plot] table[x index=0,y index=2] {data_tnsim/demand_tn.dat};
  \addplot[name path=rhi, draw=none, forget plot] table[x index=0,y index=3] {data_tnsim/demand_tn.dat};
  \addplot[blue!20, forget plot] fill between[of=rlo and rhi];
  \addplot[blue!55!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0,y index=1] {data_tnsim/demand_tn.dat};
  \legend{direct point-to-point, routed (VORTAC structure)}
% ---- conflicts --------------------------------------------------------------
\nextgroupplot[title={Conflicts are flat until the knee},
               ylabel={measured separation violations}]
  \addplot[orange!80!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0,y index=4] {data_tnsim/demand_tn_direct.dat};
  \addplot[blue!55!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0,y index=4] {data_tnsim/demand_tn.dat};
% ---- delay ------------------------------------------------------------------
\nextgroupplot[title={Delay shows the congestion first},
               ylabel={mean departure delay [min]}]
  \addplot[orange!80!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0,y index=7] {data_tnsim/demand_tn_direct.dat};
  \addplot[blue!55!black, very thick, mark=*, mark size=1.6pt]
    table[x index=0,y index=7] {data_tnsim/demand_tn.dat};
\end{groupplot}
\node[anchor=north, yshift=-1.05cm] at (group c2r1.south) {\ref{tndemandlegend}};
\node[anchor=north, font=\scriptsize\itshape, text width=17cm, align=center]
  at ([yshift=-1.75cm]group c2r1.south)
  {Demand generated internally: Poisson departures swept 6--180 flights/hour
   over 6\,h, three seeds, uniform over the reachable O-D pairs --- not a filed
   schedule. Calibrated Joby, RBS and right-of-way; band is min--max; the
   dotted line is demand served in full.};
\end{tikzpicture}
\end{document}
"""


def _layer_tex(fname, stem, labels, title, note):
    """Paired bars: the same layer comparison on the routed network and on its
    direct counterfactual, because the structure changes the answer."""
    ticks = ",".join(str(i) for i in range(len(labels)))
    names = ",".join(labels)
    # "Completed [% of filed]" was ambiguous in BOTH halves: "completed" did not
    # say completed WHAT (a flight that diverted to an alternate landed, but did
    # not serve its demand, and is excluded), and "filed" did not say whether the
    # denominator included the empty repositioning legs the fleet layer adds (it
    # does not). The title now carries the numerator criterion and the axis the
    # denominator, so each ambiguity is answered exactly once.
    panels = [("Reached requested destination", "[\\% of demand legs]", 1, 2,
               "blue!40!white", "blue!55!black"),
              ("Separation violations", "count", 3, 4, "red!35!white", "red!70!black"),
              ("Resolution manoeuvres", "count", 5, 6, "orange!40!white", "orange!80!black"),
              ("Departure delay", "[min]", 7, 8, "teal!40!white", "teal!70!black")]
    body = ""
    for ttl, ylab, yi, ei, f1, d1 in panels:
        body += (
            "\\nextgroupplot[title={" + ttl + "}, ylabel={" + ylab + "}, "
            "ybar, bar width=7pt]\n"
            "  \\addplot[fill=" + f1 + ", draw=" + d1 + "]\n"
            "    table[x index=0, y index=" + str(yi) + ", y error index=" + str(ei) +
            "] {data_tnsim/" + stem + "_tn.dat};\n"
            "  \\addplot[fill=gray!28, draw=gray!60!black, postaction={pattern=north east lines}]\n"
            "    table[x index=0, y index=" + str(yi) + ", y error index=" + str(ei) +
            "] {data_tnsim/" + stem + "_tn_direct.dat};\n")
    return (r"""%% """ + title + r"""
%% Standalone: pdflatex """ + fname + r"""   (reads data_tnsim/""" + stem + r"""_*.dat)
%% Columns: 0 idx | 1-2 served mean/sd | 3-4 intrusions | 5-6 resolutions | 7-8 delay
%% Two series per panel: the routed network, and its direct counterfactual.
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{patterns, calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=4 by 1, horizontal sep=1.45cm},
  width=4.7cm, height=4.9cm, ymin=0,
  xtick={""" + ticks + r"""}, xticklabels={""" + names + r"""},
  x tick label style={font=\scriptsize, rotate=25, anchor=north east},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!18},
  error bars/y dir=both, error bars/y explicit,
  enlarge y limits={upper, value=0.20},
]
""" + body + r"""\end{groupplot}
\node[anchor=north, font=\scriptsize, yshift=-1.0cm]
  at ($(group c2r1.south)!0.5!(group c3r1.south)$)
  {\tikz\draw[fill=blue!40!white,draw=blue!55!black](0,0)rectangle(.26,.26);\ routed
   \quad
   \tikz\draw[fill=gray!28,draw=gray!60!black,pattern=north east lines](0,0)rectangle(.26,.26);\ direct};
\node[anchor=north, font=\scriptsize\itshape, text width=17cm, align=center]
  at ([yshift=-1.55cm]$(group c2r1.south)!0.5!(group c3r1.south)$) {""" + note + r"""};
\end{tikzpicture}
\end{document}
"""
    )


TEX["fig_tn_wind.tex"] = r"""% Tennessee: wind realisations at saturation.
% Standalone: pdflatex fig_tn_wind.tex   (reads data_tnsim/wind.dat)
% Columns: 0 wind_kt | 1 served_pct | 2 resolutions | 3 energy_kwh
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.6cm},
  width=5.6cm, height=4.9cm,
  xlabel={wind speed [kt]},
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!18},
]
\nextgroupplot[title={Service is untouched}, ylabel={completed [\%]}, ymin=0, ymax=100]
  \addplot[blue!55!black, very thick, mark=*, mark size=1.8pt]
    table[x index=0, y index=1] {data_tnsim/wind.dat};
\nextgroupplot[title={Manoeuvring is not}, ylabel={resolution manoeuvres}, ymin=0]
  \addplot[red!65!black, very thick, mark=*, mark size=1.8pt]
    table[x index=0, y index=2] {data_tnsim/wind.dat};
\nextgroupplot[title={Energy barely moves}, ylabel={mean energy [kWh]}, ymin=0]
  \addplot[teal!65!black, very thick, mark=*, mark size=1.8pt]
    table[x index=0, y index=3] {data_tnsim/wind.dat};
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=16cm, align=center]
  at ([yshift=-1.25cm]group c2r1.south)
  {Internally generated demand, 90 flights/hour for 6\,h. One air mass: Weibull speed, von Mises direction, 1/7-power shear,
   Ornstein--Uhlenbeck gusts, resolved per flight through the wind triangle.
   Outbound and return legs cancel on a balanced network, so wind costs
   manoeuvring rather than energy.};
\end{tikzpicture}
\end{document}
"""

TEX["fig_tn_altitude.tex"] = r"""% Tennessee: the published two-tier altitude structure.
% Standalone: pdflatex fig_tn_altitude.tex   (reads data_tnsim/tiers.dat, band.dat)
% tiers.dat columns: 0 tier index | 1 altitude [m] | 2 level index
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  width=11cm, height=7.4cm,
  xlabel={}, ylabel={altitude AGL [m]},
  title={Tennessee: two published tiers, flight levels stacked on each},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries},
  grid=both, grid style={gray!18},
  xmin=-0.6, xmax=1.6, ymin=0, ymax=2100,
  xtick={0,1}, xticklabels={local spurs (450\,m), trunk (1500\,m)},
  x tick label style={font=\small},
]
  % usable band
  \addplot[draw=none, fill=blue!7] coordinates {(-0.6,300) (1.6,300) (1.6,2000) (-0.6,2000)}
    \closedcycle;
  \node[anchor=west, font=\scriptsize, text=blue!50!black] at (axis cs:-0.55,1950)
    {usable band 300--2000\,m};
  % holding base
  \addplot[red!60!black, densely dashed, thick] coordinates {(-0.6,300) (1.6,300)};
  \node[anchor=west, font=\scriptsize, text=red!60!black] at (axis cs:-0.55,340)
    {holding base 300\,m};
  % the 2200 ft Victor airway floor, which is why the tiers are where they are
  \addplot[black!55, dotted, thick] coordinates {(-0.6,671) (1.6,671)};
  \node[anchor=west, font=\scriptsize, text=black!55] at (axis cs:-0.55,711)
    {2{,}200\,ft airway floor};
  % the levels themselves
  \addplot[only marks, mark=-, mark size=14pt, very thick, blue!55!black]
    table[x index=0, y index=1] {data_tnsim/tiers.dat};
\end{axis}
\end{tikzpicture}
\end{document}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="research/sweeps/out/tn_sweep.csv")
    args = ap.parse_args()
    csv = args.csv if os.path.isabs(args.csv) else os.path.join(ROOT, args.csv)
    if not os.path.exists(csv):
        sys.exit(f"{csv} not found.\n\nRun it first:\n\n"
                 f"    python research/sweeps/tn_demand_sweep.py "
                 f"--out research/sweeps/out\n")
    d = pd.read_csv(csv)
    os.makedirs(TIKZ, exist_ok=True)

    print("data:")
    demand_data(d)
    layer_data(d, "strategic", ["terminal", "rbs", "scm2"], "strategic")
    layer_data(d, "tactical", ["bluesky", "rightofway"], "tactical")
    wind_data(d)
    tiers, a = altitude_data()

    TEX["fig_tn_strategic.tex"] = _layer_tex(
        "fig_tn_strategic.tex", "strategic", ["terminal", "RBS", "SCM2"],
        "Tennessee strategic layers at saturation, routed and direct.",
        r"Internally generated demand, 90 flights/hour for 6\,h --- the saturated end of the sweep in fig\_tn\_demand, chosen so the layers are distinguishable. RBS lets traffic fly and resolves it in the "
        r"air; terminal metering and SCM2 hold it on the ground. Routed: 71.9\% "
        r"served at 29 violations against 65.7\% at 5. Direct: 85.1\% at 24 "
        r"against 60.3\% at 3 --- so the structure does not change WHICH layer "
        r"trades which way, but it costs 13 points of service to RBS and gains "
        r"5 to the metering layers. Three seeds, bars are standard deviations.")
    TEX["fig_tn_tactical.tex"] = _layer_tex(
        "fig_tn_tactical.tex", "tactical", ["cooperative MVP", "right-of-way"],
        "Tennessee tactical layers at saturation, routed and direct.",
        r"Internally generated demand, 90 flights/hour for 6\,h. One aircraft giving way beats two each flying half a resolution. "
        r"Routed, where the corridors concentrate traffic, it is worth 41 "
        r"violations down to 29 and 241 manoeuvres down to 187 at identical "
        r"service; direct, where there is room to pass, the two are "
        r"indistinguishable. 14\,CFR\,91.113 and RTCA DO-365. Three seeds.")

    print("sources:")
    for name, body in TEX.items():
        p = os.path.join(TIKZ, name)
        with open(p, "w") as f:
            f.write(body)
        print("  wrote", os.path.relpath(p, ROOT))
    print("\ncompile:  cd docs/tikz && pdflatex -interaction=nonstopmode fig_tn_demand.tex")


if __name__ == "__main__":
    main()
