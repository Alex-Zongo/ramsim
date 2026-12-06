"""
make_tikz_mvp.py
================
Tactical-layer tuning, as pgfplots sources. Reads research/sweeps/out/mvp_tuning.csv.

  fig_mvp_tuning.tex   detection horizon, over-restoration factor and the
                       right-of-way grace period, on all four configurations

USAGE
    python research/figures/make_tikz_mvp.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_mvptune")
NETS = ["nyc", "nyc_direct", "tn", "tn_direct"]
STY = {"nyc": "blue!55!black, very thick, mark=*",
       "nyc_direct": "blue!40, very thick, dashed, mark=square",
       "tn": "orange!80!black, very thick, mark=triangle*",
       "tn_direct": "orange!45, very thick, dashed, mark=diamond"}
LBL = {"nyc": "NYC routed", "nyc_direct": "NYC direct",
       "tn": "TN routed", "tn_direct": "TN direct"}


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
    csv = os.path.join(ROOT, "research", "sweeps", "out", "mvp_tuning.csv")
    if not os.path.exists(csv):
        sys.exit(f"{csv} not found.\n\n    python research/sweeps/mvp_tuning.py\n")
    d = pd.read_csv(csv)
    os.makedirs(TIKZ, exist_ok=True)
    print("data:")
    for exp, key in (("horizon", "horizon_s"), ("resofach", "resofach"),
                     ("grace", "grace_s")):
        for net in NETS:
            g = d[(d.experiment == exp) & (d.network == net)].groupby(key)
            if g.ngroups == 0:
                continue
            w(f"{exp}_{net}.dat", f"{key}  intr  resol  served",
              [g.n_intrusions.mean().index.values, g.n_intrusions.mean().values,
               g.n_resolutions.mean().values, g.served_pct.mean().values])

    def block(exp, yi):
        return "".join(
            f"  \\addplot[{STY[n]}, mark size=1.4pt] table[x index=0, y index={yi}] "
            f"{{data_mvptune/{exp}_{n}.dat}};\n" for n in NETS)

    def legend():
        return "  \\legend{" + ", ".join(LBL[n] for n in NETS) + "}\n"

    tex = r"""% Tactical-layer tuning, all four network configurations.
% Standalone: pdflatex fig_mvp_tuning.tex   (reads data_mvptune/*.dat)
% Each .dat: 0 parameter | 1 intrusions | 2 resolutions | 3 served %
% Defaults in the simulator: horizon 60 s, resofach 1.05, grace 3 s.
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 2, horizontal sep=1.7cm, vertical sep=1.5cm},
  width=5.9cm, height=4.6cm, ymin=0,
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!16},
  legend style={font=\tiny, draw=none, at={(0.5,-0.42)}, anchor=north,
                legend columns=4, column sep=4pt},
]
\nextgroupplot[title={Detection horizon}, xlabel={$t_{\mathrm{CPA}}$ horizon [s]},
               ylabel={separation violations}]
@H_I@\nextgroupplot[title={Over-restoration factor}, xlabel={resofach},
               ylabel={separation violations}]
@R_I@\nextgroupplot[title={Right-of-way grace}, xlabel={grace [s]},
               ylabel={separation violations}]
@G_I@\nextgroupplot[xlabel={$t_{\mathrm{CPA}}$ horizon [s]},
               ylabel={resolution manoeuvres}]
@H_R@@LEG@\nextgroupplot[xlabel={resofach}, ylabel={resolution manoeuvres}]
@R_R@\nextgroupplot[xlabel={grace [s]}, ylabel={resolution manoeuvres}]
@G_R@\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=17.5cm, align=center]
  at ([yshift=-1.9cm]$(group c2r2.south)$)
  {Internally generated demand, 60 flights/hour for 3\,h on New York and 90 for
   6\,h on Tennessee, three seeds. Top row is the safety objective, bottom row
   what it costs in manoeuvring. Simulator defaults are horizon 60\,s,
   resofach 1.05, grace 3\,s.};
\end{tikzpicture}
\end{document}
"""
    tex = (tex.replace("@H_I@", block("horizon", 1))
              .replace("@R_I@", block("resofach", 1))
              .replace("@G_I@", block("grace", 1))
              .replace("@H_R@", block("horizon", 2))
              .replace("@R_R@", block("resofach", 2))
              .replace("@G_R@", block("grace", 2))
              .replace("@LEG@", legend()))
    p = os.path.join(TIKZ, "fig_mvp_tuning.tex")
    open(p, "w").write(tex)
    print("sources:\n  wrote", os.path.relpath(p, ROOT))

    print("\nbest setting per configuration (fewest violations):")
    for exp, key in (("horizon", "horizon_s"), ("resofach", "resofach"),
                     ("grace", "grace_s")):
        for net in NETS:
            g = d[(d.experiment == exp) & (d.network == net)].groupby(key).n_intrusions.mean()
            if len(g):
                print(f"  {exp:<9} {net:<11} best {key}={g.idxmin():<6g} "
                      f"({g.min():.1f} violations, default gives {g.iloc[1]:.1f})")


if __name__ == "__main__":
    main()
