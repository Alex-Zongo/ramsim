"""
make_tikz_4a_vertiport.py
=========================
The Task 4A filed schedule, per vertiport, on the V-HATT vertiport model.

Separate from the generated-demand figures on purpose: it answers a different
question. Those ask "what does this network do under demand we control". This
asks "what does the schedule Task 4A actually filed do to it", and the answer is
dominated by the fact that the file was produced without a capacity constraint.

  fig_4a_vertiport.tex
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import subprocess                                                     # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_4a_vhatt")
SCHED = os.path.join(ROOT, "examples", "schedule_sample_tn_1.json")


def main():
    os.makedirs(DATA, exist_ok=True)
    import pandas as pd
    rows = {}
    for net, tag in (("tn_vhatt", "direct"), ("tn_vhatt_routed", "routed")):
        out = os.path.join(DATA, f"run_{tag}")
        # via the CLI: export_schedule.run() has no `out`, the CLI owns the writing
        subprocess.run([os.path.join(ROOT, ".venv", "bin", "ramsim"), "run",
                        "--schedule", SCHED, "--network", net, "--vehicle", "joby",
                        "--strategic", "rbs", "--out", out],
                       check=True, capture_output=True)
        ex = pd.read_csv(os.path.join(out, "executed_schedule.csv"))
        dem = ex[~ex.is_reposition.astype(str).str.lower().eq("true")]
        codes = sorted(set(dem.origin.dropna()) | set(dem.requested_dest.dropna()))
        served = dem[dem.status == "served"]
        r = []
        for c in codes:
            req = dem[dem.requested_dest == c]
            got = served[served.landed_at == c]
            dep = dem[dem.origin == c]
            flown = dep[dep.status == "served"]
            r.append((len(req), len(got), len(dep), len(flown)))
        rows[tag] = (codes, r)
        print(f"  {tag}: filed {len(dem)}, served {len(served)} "
              f"({100*len(served)/max(len(dem),1):.1f}%)")

    codes = rows["direct"][0]
    cols = [range(len(codes))]
    for tag in ("direct", "routed"):
        cs, r = rows[tag]
        idx = {c: i for i, c in enumerate(cs)}
        cols.append([r[idx[c]][0] if c in idx else 0 for c in codes])   # requested arrivals
        cols.append([r[idx[c]][1] if c in idx else 0 for c in codes])   # served arrivals
    p = os.path.join(DATA, "port.dat")
    arr = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(p, "w") as f:
        f.write("# idx  d_requested d_served  r_requested r_served\n")
        for x in arr:
            f.write(" ".join(f"{v:.6g}" for v in x) + "\n")
    print("  wrote", os.path.relpath(p, ROOT))

    xt = ",".join(str(i) for i in range(len(codes)))
    xl = ",".join(codes)
    tex = r"""% Task 4A filed schedule on the V-HATT vertiport model, per vertiport.
% Standalone: pdflatex fig_4a_vertiport.tex   (reads data_4a_vhatt/port.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.9cm},
  width=8.0cm, height=5.6cm, ymin=0, ybar, /pgf/bar width=7pt,
  xtick={@XT@}, xticklabels={@XL@},
  x tick label style={font=\scriptsize, rotate=40, anchor=north east},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.97,0.97)}, anchor=north east},
]
\nextgroupplot[title={direct}, ylabel={arrivals over the window}]
  \addplot[fill=gray!30, draw=gray!60!black] table[x index=0, y index=1] {data_4a_vhatt/port.dat};
  \addlegendentry{requested}
  \addplot[fill=teal!50, draw=teal!70!black] table[x index=0, y index=2] {data_4a_vhatt/port.dat};
  \addlegendentry{served}
\nextgroupplot[title={routed}, ylabel={arrivals over the window}]
  \addplot[fill=gray!30, draw=gray!60!black] table[x index=0, y index=3] {data_4a_vhatt/port.dat};
  \addplot[fill=blue!40, draw=blue!60!black] table[x index=0, y index=4] {data_4a_vhatt/port.dat};
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=17cm, align=center,
      yshift=-1.4cm] at (group c1r1.south east)
 {The Task 4A Tennessee file, flown on the V-HATT vertiport model (2 FATOs at a
  150\,s slot, 8 parking gates each with a charger). This is a FILED schedule,
  not generated demand, and it was produced WITHOUT a capacity constraint --- the
  gap between requested and served is the point, and it is a statement about the
  schedule rather than about the network. \textbf{Do not read the served
  fraction as a service rate}: \texttt{--max-ground-delay-min} decides whether
  the excess is reported as cancellation or as delay.};
\end{tikzpicture}
\end{document}
"""
    open(os.path.join(TIKZ, "fig_4a_vertiport.tex"), "w").write(
        tex.replace("@XT@", xt).replace("@XL@", xl))
    print("  wrote docs/tikz/fig_4a_vertiport.tex")


if __name__ == "__main__":
    main()
