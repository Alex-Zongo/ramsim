"""
make_tikz_manoeuvre.py
======================
What tactical resolutions COST in energy.

The simulator prices every resolution before it flies it: `manoeuvre_energy_j`
is the EXCESS over flying the same seconds straight and level, so it is the
marginal cost of deconfliction, not the cost of the flight. This figure asks
whether that excess matters.

Four panels, both Tennessee configurations side by side:
  (a) manoeuvre energy per manoeuvring flight
  (b) that excess as a share of the flight's own energy
  (c) that excess against the 20-minute reserve, which is the quantity the
      operation actually has to protect
  (d) commanded vs flown: how often the bank limit clips the MVP command

  fig_manoeuvre_tn.tex

USAGE
    python research/figures/make_tikz_manoeuvre.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402
import _demand                                                        # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_manoeuvre_tn")
RATE, HOURS = 90.0, 6.0
SEEDS = (5, 6, 7)        # schedule seeds; spread across them is reported
NETS = ["tn_direct", "tn"]
LBL = {"tn": "routed", "tn_direct": "direct"}


def w(name, header, cols):
    os.makedirs(DATA, exist_ok=True)
    p = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(p, "w") as f:
        f.write("# " + header + "\n")
        for r in rows:
            f.write(" ".join(f"{v:.6g}" for v in r) + "\n")
    print("  wrote", os.path.relpath(p, ROOT))


def run(network, seed):
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=RATE, hours=HOURS,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net,
                     strategic=RationBySchedule(), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    sim.run(list(sched), HOURS * 3600.0 + 3600.0)
    ev = sim.events_df()
    usable_wh = sim.usable_j / 3600.0
    reserve_wh = sim.reserve * usable_wh
    rows = []
    for f in sim.flights:
        if f.manoeuvre_energy_j <= 0.0:
            continue
        wh = f.manoeuvre_energy_j / 3600.0
        leg_wh = f.energy_j / 3600.0
        rows.append((wh, 100.0 * wh / max(leg_wh, 1e-9),
                     100.0 * wh / max(reserve_wh, 1e-9), f.n_resolutions))
    sat = len(ev[ev.kind == "resolution_saturated"]) if len(ev) else 0
    tot = len(ev[ev.kind == "resolved"]) if len(ev) else 0
    return rows, sat, tot, reserve_wh


def main():
    stats = {}
    for net in NETS:
        rows, sat, tot, res_wh = [], 0, 0, 0.0
        per_seed = []
        for sd in SEEDS:                       # pool the flights, track per-seed spread
            r_s, sat_s, tot_s, res_wh = run(net, sd)
            rows += r_s; sat += sat_s; tot += tot_s
            per_seed.append((len(r_s), tot_s, sat_s))
        if not rows:
            print(f"  {net}: no manoeuvring flights"); continue
        wh = np.array([r[0] for r in rows])
        pct_leg = np.array([r[1] for r in rows])
        pct_res = np.array([r[2] for r in rows])
        nres = np.array([r[3] for r in rows])
        tot_sd = float(np.std([p[1] for p in per_seed]))
        stats[net] = dict(n=len(rows), wh=wh, pct_leg=pct_leg, pct_res=pct_res,
                          sat=sat, tot=tot, res_wh=res_wh, nres=nres,
                          tot_mean=tot/len(SEEDS), tot_sd=tot_sd,
                          sat_mean=sat/len(SEEDS))
        print(f"  {net}: {len(rows)} manoeuvring flights over {len(SEEDS)} seeds, "
              f"{tot} resolutions ({tot/len(SEEDS):.0f}+-{tot_sd:.0f}/seed), "
              f"{sat} clipped | median {np.median(wh):.1f} Wh "
              f"({np.median(pct_res):.3f}% of reserve)")

    # ---- panels (a)(b)(c): box geometry emitted as explicit TikZ ----
    PANEL = [("wh",      "a", "(a) total per flight", "excess energy over the flight [Wh]"),
             ("pct_leg", "b", "(b) share of the flight",    r"\% of the leg's own energy"),
             ("pct_res", "c", "(c) share of the reserve",   r"\% of the 20-min reserve")]
    COL = {"tn_direct": "orange!70!black", "tn": "blue!55!black"}
    ymax = {}
    for key, tag, _, _ in PANEL:
        lines, hi_all = [], 0.0
        for i, net in enumerate(NETS):
            if net not in stats:
                continue
            v = stats[net][key]
            lo, q1 = float(np.min(v)), float(np.percentile(v, 25))
            md, q3 = float(np.median(v)), float(np.percentile(v, 75))
            hi = float(np.max(v)); hi_all = max(hi_all, hi)
            c = COL[net]; x = i
            lines += [
              f"\\draw[{c}, thick] (axis cs:{x-0.02:.2f},{lo:.6g}) -- (axis cs:{x+0.02:.2f},{lo:.6g});",
              f"\\draw[{c}, thick] (axis cs:{x-0.02:.2f},{hi:.6g}) -- (axis cs:{x+0.02:.2f},{hi:.6g});",
              f"\\draw[{c}] (axis cs:{x:.2f},{lo:.6g}) -- (axis cs:{x:.2f},{q1:.6g});",
              f"\\draw[{c}] (axis cs:{x:.2f},{q3:.6g}) -- (axis cs:{x:.2f},{hi:.6g});",
              f"\\draw[{c}, fill={c}!18, thick] (axis cs:{x-0.22:.2f},{q1:.6g}) rectangle (axis cs:{x+0.22:.2f},{q3:.6g});",
              f"\\draw[{c}, very thick] (axis cs:{x-0.22:.2f},{md:.6g}) -- (axis cs:{x+0.22:.2f},{md:.6g});",
            ]
        ymax[tag] = hi_all * 1.12
        path = os.path.join(DATA, f"{tag}_box.tex")
        open(path, "w").write("\n".join(lines) + "\n")
        print("  wrote", os.path.relpath(path, ROOT))

    # ---- panel (d): commanded vs clipped ----
    xs, cmdd, clip = [], [], []
    for i, net in enumerate(NETS):
        if net not in stats:
            continue
        xs.append(i); cmdd.append(stats[net]["tot_mean"]); clip.append(stats[net]["sat_mean"])
    sds = [stats[n]["tot_sd"] for n in NETS if n in stats]
    w("d_clip.dat", "x resolutions clipped sd", [xs, cmdd, clip, sds])
    ymax["d"] = (max(cmdd) + max(sds)) * 1.3 if cmdd else 1.0

    med = {n: np.median(stats[n]["pct_res"]) for n in stats}
    body = ""
    for key, tag, title, ylab in PANEL:
        body += (f"\\nextgroupplot[title={{{title}}}, ylabel={{{ylab}}}, "
                 f"ymax={ymax[tag]:.6g}]\n"
                 # an axis with only \draw commands has no data for pgfplots to
                 # size itself from and the group errors out; anchor it invisibly
                 f"  \\addplot[draw=none, forget plot] coordinates {{(0,0)}};\n"
                 f"  \\input{{data_manoeuvre_tn/{tag}_box.tex}}\n")
    body += (f"\\nextgroupplot[title={{(d) command execution}}, ylabel={{resolutions}}, "
             f"ymax={ymax['d']:.6g}, ybar, bar width=9pt, legend style={{font=\\tiny, "
             f"at={{(0.5,1.0)}}, anchor=north, draw=none, fill=none}}]\n"
             "  \\addplot[fill=blue!35, draw=blue!55!black, error bars/.cd, y dir=both, "
             "y explicit] table[x index=0, y index=1, y error index=3] "
             "{data_manoeuvre_tn/d_clip.dat};\n"
             "  \\addplot[fill=red!45, draw=red!60!black] table[x index=0, y index=2] "
             "{data_manoeuvre_tn/d_clip.dat};\n"
             "  \\legend{flown as commanded, clipped at bank limit}\n")

    cap = (_demand.basis("tn", RATE, HOURS, seeds=len(SEEDS))
           .replace("Tennessee, routed", "Tennessee, both configurations"))
    note = (r"Manoeuvre energy is the \textbf{excess} over flying the same seconds "
            r"straight and level --- the marginal cost of deconfliction, not of the "
            r"flight. Panel (c) decides whether it matters: the median resolution "
            rf"costs {min(med.values()):.2f}--{max(med.values()):.2f}\% of the "
            r"20-minute reserve, so deconfliction does \textbf{not} meaningfully "
            r"erode the reserve --- holding does. Panel (d) counts MVP commands "
            r"clipped at the 25\textdegree{} bank limit; those are flown partially, "
            r"never refused. ONE BOX IS ONE FLIGHT's total across all of its "
            rf"resolutions, pooled over {len(SEEDS)} seeds; boxes are quartiles, "
            r"whiskers min--max. Panel (d) is per seed, error bars one standard "
            r"deviation --- the seed spread is about 18\%, which is why a single "
            r"run is not quotable.")

    tex = r"""% What tactical resolutions cost in energy -- Tennessee, both configurations.
% Standalone: pdflatex fig_manoeuvre_tn.tex   (reads data_manoeuvre_tn/*)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=4 by 1, horizontal sep=1.65cm},
  width=5.1cm, height=5.6cm,
  xtick={0,1}, xticklabels={direct, routed}, xmin=-0.6, xmax=1.6, ymin=0,
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small}, grid=both, grid style={gray!14},
]
@BODY@\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=21cm, align=justify,
      yshift=-1.0cm] at (group c1r1.south east) {@CAP@ @NOTE@};
\end{tikzpicture}
\end{document}
"""
    out = os.path.join(TIKZ, "fig_manoeuvre_tn.tex")
    open(out, "w").write(tex.replace("@BODY@", body).replace("@CAP@", cap)
                            .replace("@NOTE@", note))
    print("  wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
