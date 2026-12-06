"""
make_tikz_power.py
==================
Power-model figures as pgfplots sources, for the Joby calibration story.

Writes `docs/tikz/data_powermodel/*.dat` and `docs/tikz/fig_power_*.tex`,
following the convention already in that directory: each `.tex` is a
standalone document that reads the `.dat` tables next to it, so the design --
legends, axes, titles, colours, sizing -- is editable in LaTeX without
re-running anything. Regenerate the numbers by re-running this; restyle by
editing the `.tex`.

  fig_power_builds_speed.tex       shaft power vs airspeed, the three builds
  fig_power_builds_altitude.tex    cruise power vs altitude, per build
  fig_power_builds_calibration.tex what the calibration changed
  fig_power_mission.tex            a flown mission: shaft power and altitude
                                   against time, with the phases marked
  fig_power_breakdown.tex          where the energy goes, by phase
  fig_power_range.tex              range against departure SoC and against
                                   payload, with the reserve floor marked

Named `builds` rather than `envelope` because docs/tikz already holds
fig_power_envelope_joby and _aurora, which are single-vehicle envelopes.

USAGE
    python research/figures/make_tikz_power.py
    cd docs/tikz && pdflatex -interaction=nonstopmode fig_power_builds_speed.tex
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import ramsim.evtol_dynamics_v2 as v2                                  # noqa: E402
from ramsim.build_models import (build_joby, build_joby_uncalibrated,   # noqa: E402
                                 build_aurora_baseline)

TIKZ = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_powermodel")

BUILDS = [
    ("joby_cal", "Joby, calibrated", build_joby),
    ("joby_raw", "Joby, before calibration", build_joby_uncalibrated),
    ("aurora", "Aurora baseline", build_aurora_baseline),
]


def _shaft_kw(m, v, alt, soc=0.9):
    ev = m.evaluate(alt, max(v, 2.0), 0.0, 0.0, 0.0, soc)
    p = ev["p_shaft"] if isinstance(ev, dict) else ev.p_shaft
    return p / 1000.0


def write_dat(name, header, cols, comments=None):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    rows = np.column_stack(cols)
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        for i, r in enumerate(rows):
            line = " ".join(f"{v:.6g}" for v in r)
            if comments is not None:
                line += f"  % {comments[i]}"
            f.write(line + "\n")
    print("  wrote", os.path.relpath(path, ROOT))
    return path


def envelope():
    """Shaft power against airspeed, each build at its own cruise altitude."""
    v = np.linspace(5.0, 95.0, 46)
    cols, names = [v], []
    for key, _lbl, b in BUILDS:
        m = b()
        cols.append(np.array([_shaft_kw(m, x, m.ac.alt_cruise) for x in v]))
        names.append(key)
    write_dat("power_vs_speed.dat", "v_ms  " + "  ".join(names), cols)

    # the cruise points, so the .tex can mark them
    rows = []
    for key, lbl, b in BUILDS:
        m = b()
        rows.append((m.ac.v_cruise, _shaft_kw(m, m.ac.v_cruise, m.ac.alt_cruise), lbl))
    write_dat("cruise_points.dat", "v_ms  p_kw",
              [np.array([r[0] for r in rows]), np.array([r[1] for r in rows])],
              comments=[r[2] for r in rows])


def altitude():
    """Cruise power against altitude: thinner air, less drag, more induced loss."""
    alt = np.linspace(0.0, 2500.0, 26)
    cols, names = [alt], []
    for key, _lbl, b in BUILDS:
        m = b()
        cols.append(np.array([_shaft_kw(m, m.ac.v_cruise, a) for a in alt]))
        names.append(key)
    write_dat("power_vs_altitude.dat", "alt_m  " + "  ".join(names), cols)


def mission(dist_km=120.0):
    """One flown mission, for the profile figure.

    120 km is a realistic Tennessee trunk leg and inside the 137 km the
    recalibrated aircraft can schedule, so the figure shows a mission that
    closes rather than one that diverts.
    """
    m = build_joby()
    r = m.fly(dist_km * 1000.0)
    t = r.telemetry
    # thin to keep the .dat readable; the shape is what matters, not 8000 rows
    step = max(1, len(t) // 900)
    tt = t.iloc[::step]
    write_dat("mission_profile.dat",
              "t_s  p_shaft_kw  alt_m  v_mps  soc",
              [tt.t.values, tt.p_shaft_kw.values, tt.alt_m.values,
               tt.v_mps.values, tt.soc.values])

    ps = r.phase_summary
    # phase boundaries, so the .tex can band them
    bound, acc = [], 0.0
    for _, row in ps.iterrows():
        bound.append((acc, acc + row.duration_s, row.phase))
        acc += row.duration_s
    write_dat("mission_phases.dat", "t_start  t_end  energy_kwh  mean_p_kw",
              [[b[0] for b in bound], [b[1] for b in bound],
               ps.energy_kwh.values, ps.mean_p_kw.values],
              comments=[b[2] for b in bound])
    write_dat("phase_energy.dat", "idx  energy_kwh  energy_pct  mean_p_kw  peak_p_kw",
              [list(range(len(ps))), ps.energy_kwh.values, ps.energy_pct.values,
               ps.mean_p_kw.values, ps.peak_p_kw.values],
              comments=list(ps.phase.values))
    return r, ps


def range_curves():
    """Range against departure SoC and against payload.

    Both are drawn against the SFRA 20-minute reserve, because range without
    the reserve it is quoted at is not a number: on this airframe the reserve
    is 26% of usable energy, so a to-empty figure overstates the useful range
    by about a third.
    """
    m = build_joby()
    socs = np.linspace(0.30, 1.00, 15)
    rng = [m.max_range_km(soc0=float(s)) for s in socs]
    write_dat("range_vs_soc.dat", "soc  range_km", [socs * 100.0, rng])

    # payload: hold the empty mass, vary what is carried
    base_payload = m.ac.mass_payload
    pays, rp = [], []
    for pay in np.linspace(0.0, base_payload, 10):
        mm = build_joby()
        mm.ac.mass_payload = float(pay)
        mm.ac.__post_init__()
        mm = v2.EVTOLModel(ac=mm.ac, bat=mm.bat, env=mm.env, dt=0.25)
        pays.append(pay)
        rp.append(mm.max_range_km(soc0=1.0))
    write_dat("range_vs_payload.dat", "payload_kg  range_km", [pays, rp])

    # the published operational figure, for the marker
    write_dat("range_marks.dat", "x  y",
              [[90.0], [161.0]], comments=["published 161 km operational"])
    return m


def calibration():
    """The calibration, as the numbers it moved."""
    rows = []
    for key, lbl, b in BUILDS:
        m = b()
        ac = m.ac
        rows.append(dict(
            key=key, label=lbl,
            pack_kwh=m.bat.capacity_kwh,
            mass_kg=ac.mass,
            v_cruise=ac.v_cruise,
            p_cruise_kw=_shaft_kw(m, ac.v_cruise, ac.alt_cruise),
            range_km=m.max_range_km(soc0=0.90),
            wh_per_km=1000.0 * _shaft_kw(m, ac.v_cruise, ac.alt_cruise)
                      / max(ac.v_cruise * 3.6, 1e-6),
        ))
    keys = ["pack_kwh", "mass_kg", "v_cruise", "p_cruise_kw", "range_km", "wh_per_km"]
    write_dat("builds.dat", "idx  " + "  ".join(keys),
              [np.arange(len(rows))] + [np.array([r[k] for r in rows]) for k in keys],
              comments=[r["label"] for r in rows])
    return rows


TEX_ENVELOPE = r"""% Shaft power against airspeed for the three vehicle builds.
% Standalone: pdflatex fig_power_builds_speed.tex  (reads data_powermodel/*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  width=13cm, height=8cm,
  xlabel={true airspeed [m/s]}, ylabel={shaft power [kW]},
  title={Momentum-theory power envelope, each build at its own cruise altitude},
  tick label style={font=\large},
  every axis plot/.append style={line width=1.6pt},
  axis line style={line width=0.9pt}, major tick length=5pt,
  xlabel style={font=\large}, ylabel style={font=\large},
  title style={font=\Large\bfseries},
  grid=both, grid style={gray!18}, ymin=0,
  legend style={font=\large, draw=none, at={(0.5,-0.18)}, anchor=north,
                legend columns=2, column sep=6pt},
]
  % Aurora is deliberately NOT plotted here: this figure is about what the
  % calibration did to OUR vehicle, and a third curve at twice the power
  % compresses the two that are being compared. The cross-vehicle comparison
  % lives in fig_power_builds_altitude and fig_power_builds_calibration.
  \addplot[blue!55!black, ultra thick]  table[x index=0, y index=1] {data_powermodel/power_vs_speed.dat};
  \addplot[orange!80!black, ultra thick, dashed] table[x index=0, y index=2] {data_powermodel/power_vs_speed.dat};
  \legend{Joby (calibrated), Joby (before calibration)}
  % cruise points
  \addplot[only marks, mark=*, mark size=2.4pt, black]
    table[x index=0, y index=1] {data_powermodel/cruise_points.dat};
\end{axis}
\end{tikzpicture}
\end{document}
"""

TEX_ALTITUDE = r"""% Cruise power against altitude for the three builds.
% Standalone: pdflatex fig_power_builds_altitude.tex  (reads data_powermodel/*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  width=13cm, height=7.4cm,
  xlabel={altitude AGL [m]}, ylabel={cruise shaft power [kW]},
  title={Cruise power against altitude, each build at its own cruise speed},
  tick label style={font=\large},
  every axis plot/.append style={line width=1.6pt},
  axis line style={line width=0.9pt}, major tick length=5pt,
  xlabel style={font=\large}, ylabel style={font=\large},
  title style={font=\Large\bfseries},
  grid=both, grid style={gray!18},
  legend style={font=\large, draw=none, at={(0.5,-0.20)}, anchor=north,
                legend columns=3, column sep=6pt},
]
  \addplot[blue!55!black, ultra thick]  table[x index=0, y index=1] {data_powermodel/power_vs_altitude.dat};
  \addplot[orange!80!black, ultra thick, dashed] table[x index=0, y index=2] {data_powermodel/power_vs_altitude.dat};
  \addplot[teal!70!black, ultra thick, dash dot] table[x index=0, y index=3] {data_powermodel/power_vs_altitude.dat};
  \legend{Joby (calibrated), Joby (before calibration), Aurora baseline}
\end{axis}
\end{tikzpicture}
\end{document}
"""

TEX_CALIB = r"""% What the Joby calibration changed, and what it bought.
% Standalone: pdflatex fig_power_builds_calibration.tex  (reads data_powermodel/builds.dat)
% Row order in builds.dat: 0 Joby calibrated, 1 Joby before calibration, 2 Aurora.
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.7cm},
  width=5.4cm, height=5.2cm, ymin=0,
  xtick={0,1,2},
  xticklabels={Joby cal., Joby raw, Aurora},
  x tick label style={font=\small, rotate=25, anchor=north east},
  tick label style={font=\large},
  every axis plot/.append style={line width=1.6pt},
  axis line style={line width=0.9pt}, major tick length=5pt, ylabel style={font=\normalsize},
  title style={font=\Large\bfseries}, grid=both, grid style={gray!18},
  enlarge y limits={upper, value=0.16},
  nodes near coords={\pgfmathprintnumber[precision=0, fixed]{\pgfplotspointmeta}},
  every node near coord/.append style={font=\scriptsize, yshift=1pt},
]
\nextgroupplot[title={Pack energy}, ylabel={[kWh]}, ybar, bar width=14pt]
  \addplot[fill=blue!40!white, draw=blue!55!black]
    table[x index=0, y index=1] {data_powermodel/builds.dat};
\nextgroupplot[title={Cruise power}, ylabel={[kW]}, ybar, bar width=14pt]
  \addplot[fill=orange!40!white, draw=orange!80!black]
    table[x index=0, y index=4] {data_powermodel/builds.dat};
\nextgroupplot[title={Range at 90\% SoC}, ylabel={[km]}, ybar, bar width=14pt]
  \addplot[fill=teal!40!white, draw=teal!70!black]
    table[x index=0, y index=5] {data_powermodel/builds.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=15cm, align=center]
  at ([yshift=-1.25cm]group c2r1.south)
  {Identical physics, different inputs. Sizing the pack from another aircraft's
   battery mass fraction, then charging it an absolute cruise reserve, gives a
   122\,kWh pack that flies 29\,km. Setting pack, mass, power and cruise to
   Joby's published figures and tuning one drag knob reproduces the aircraft
   that exists.};
\fi
\end{tikzpicture}
\end{document}
"""


TEX_MISSION = r"""% A flown mission: shaft power and altitude against time.
% Standalone: pdflatex fig_power_mission.tex  (reads data_powermodel/mission_*.dat)
% mission_profile.dat: 0 t_s | 1 p_shaft_kw | 2 alt_m | 3 v_mps | 4 soc
%
% Two panels on purpose. The vertical and transition segments last 6-86 s
% against 1873 s of cruise, so on a single time axis every label for them
% lands in the same 4% of the width. The right panel is the same mission,
% first 220 s, where all the power dynamics actually are.
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.9cm},
  height=6.4cm, ymin=0, ymax=760, xmin=0,
  xlabel={time [s]}, ylabel={shaft power [kW]},
  tick label style={font=\large},
  every axis plot/.append style={line width=1.6pt},
  axis line style={line width=0.9pt}, major tick length=5pt, xlabel style={font=\footnotesize},
  ylabel style={font=\large}, title style={font=\large\bfseries},
  grid=both, grid style={gray!18},
]
% ---- whole mission ----------------------------------------------------------
\nextgroupplot[title={The whole 120\,km leg}, width=8.2cm, xmax=2150]
  \addplot[blue!55!black, ultra thick] table[x index=0, y index=1]
    {data_powermodel/mission_profile.dat};
  \node[font=\scriptsize, anchor=south, text=blue!55!black]
    at (axis cs:1000,150) {cruise, 81\% of the energy};
  \draw[gray!55, dashed] (axis cs:220,0) -- (axis cs:220,760);
  \node[font=\tiny, anchor=west, text=gray!60, rotate=90] at (axis cs:228,330)
    {$\leftarrow$ panel at right};
% ---- the departure, where the power is -------------------------------------
\nextgroupplot[title={First 220\,s: vertical climb, transition, wing-borne climb},
               width=8.2cm, xmax=220]
  \addplot[blue!55!black, ultra thick] table[x index=0, y index=1]
    {data_powermodel/mission_profile.dat};
  \node[font=\tiny, anchor=west, text=black!65] at (axis cs:8,660)  {vertical climb, 612\,kW};
  \node[font=\tiny, anchor=west, text=black!65] at (axis cs:40,430) {transition};
  \node[font=\tiny, anchor=west, text=black!65] at (axis cs:95,320) {wing-borne climb};
  \node[font=\tiny, anchor=west, text=black!65] at (axis cs:150,165) {cruise, 131\,kW};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=16cm, align=center]
  at ([yshift=-1.3cm]$(group c1r1.south)!0.5!(group c2r1.south)$)
  {The battery is sized by the peaks and drained by the cruise: hover demands
   612\,kW for six seconds, cruise 131\,kW for half an hour. That split is the
   reason an energy-coupled model is worth the trouble.};
\fi
\end{tikzpicture}
\end{document}
"""

TEX_BREAKDOWN = r"""% Where the energy goes, by flight phase.
% Standalone: pdflatex fig_power_breakdown.tex  (reads data_powermodel/phase_energy.dat)
% Columns: 0 idx | 1 energy_kwh | 2 energy_pct | 3 mean_p_kw | 4 peak_p_kw
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.4cm},
  width=7.4cm, height=5.6cm, ymin=0,
  xtick={0,1,2,3,4,5,6},
  xticklabels={vert.\ climb, trans.\ out, climb, cruise, descent, trans.\ in, vert.\ desc.},
  x tick label style={font=\small, rotate=35, anchor=north east},
  tick label style={font=\large},
  every axis plot/.append style={line width=1.6pt},
  axis line style={line width=0.9pt}, major tick length=5pt, ylabel style={font=\normalsize},
  title style={font=\Large\bfseries}, grid=both, grid style={gray!18},
  enlarge y limits={upper, value=0.18},
  nodes near coords={\pgfmathprintnumber[precision=1, fixed]{\pgfplotspointmeta}},
  every node near coord/.append style={font=\tiny},
]
\nextgroupplot[title={Share of mission energy}, ylabel={[\% of total]},
               ybar, bar width=11pt]
  \addplot[fill=blue!40!white, draw=blue!55!black]
    table[x index=0, y index=2] {data_powermodel/phase_energy.dat};
\nextgroupplot[title={Peak shaft power}, ylabel={[kW]}, ybar, bar width=11pt,
               nodes near coords={\pgfmathprintnumber[precision=0, fixed]{\pgfplotspointmeta}}]
  \addplot[fill=red!35!white, draw=red!70!black]
    table[x index=0, y index=4] {data_powermodel/phase_energy.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=15cm, align=center]
  at ([yshift=-1.5cm]group c1r1.south east)
  {Cruise dominates the energy on a 120\,km leg while the vertical segments
   dominate the power. That split is why an energy-coupled model matters: the
   battery is sized by the peaks and drained by the cruise.};
\fi
\end{tikzpicture}
\end{document}
"""


TEX_RANGE = r"""% Range against departure SoC and against payload.
% Standalone: pdflatex fig_power_range.tex  (reads data_powermodel/range_*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.9cm},
  width=7.6cm, height=5.6cm, ymin=0,
  tick label style={font=\large},
  every axis plot/.append style={line width=1.6pt},
  axis line style={line width=0.9pt}, major tick length=5pt, xlabel style={font=\footnotesize},
  ylabel style={font=\large}, title style={font=\large\bfseries},
  grid=both, grid style={gray!16},
]
\nextgroupplot[title={Range against departure state of charge},
               xlabel={departure SoC [\%]}, ylabel={range [km]}]
  \addplot[blue!55!black, very thick, mark=*, mark size=1.4pt]
    table[x index=0, y index=1] {data_powermodel/range_vs_soc.dat};
  \addplot[only marks, mark=star, mark size=3.4pt, red!70!black]
    table[x index=0, y index=1] {data_powermodel/range_marks.dat};
  \node[font=\tiny, text=red!70!black, anchor=south east] at (axis cs:98,163)
    {published 161\,km};
  \draw[gray!60, dashed] (axis cs:90,0) -- (axis cs:90,180);
  \node[font=\tiny, text=gray!55!black, rotate=90, anchor=south east]
    at (axis cs:88,178) {operational charge target\ };
\nextgroupplot[title={Range against payload, from a full pack},
               xlabel={payload [kg]}, ylabel={range [km]}]
  \addplot[teal!65!black, very thick, mark=*, mark size=1.4pt]
    table[x index=0, y index=1] {data_powermodel/range_vs_payload.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=16.5cm, align=center]
  at ([yshift=-1.3cm]$(group c1r1.south)!0.5!(group c2r1.south)$)
  {Both curves are drawn to the FAA powered-lift SFAR's 20-minute VFR reserve,
   which on this airframe is 26\% of usable energy. A range quoted to empty
   overstates the useful figure by about a third, so the reserve is part of
   the number rather than a footnote to it.};
\fi
\end{tikzpicture}
\end{document}
"""


def main():
    os.makedirs(TIKZ, exist_ok=True)
    print("data:")
    envelope()
    altitude()
    r, ps = mission()
    range_curves()
    rows = calibration()
    print("sources:")
    for name, body in (("fig_power_builds_speed.tex", TEX_ENVELOPE),
                       ("fig_power_builds_altitude.tex", TEX_ALTITUDE),
                       ("fig_power_builds_calibration.tex", TEX_CALIB),
                       ("fig_power_mission.tex", TEX_MISSION),
                       ("fig_power_breakdown.tex", TEX_BREAKDOWN),
                       ("fig_power_range.tex", TEX_RANGE)):
        p = os.path.join(TIKZ, name)
        with open(p, "w") as f:
            f.write(body)
        print("  wrote", os.path.relpath(p, ROOT))
    print("\nbuilds:")
    for r in rows:
        print(f"  {r['label']:<26} {r['pack_kwh']:5.0f} kWh  {r['mass_kg']:5.0f} kg  "
              f"{r['p_cruise_kw']:5.0f} kW  {r['range_km']:6.1f} km  "
              f"{r['wh_per_km']:5.0f} Wh/km")
    print("\ncompile:  cd docs/tikz && pdflatex -interaction=nonstopmode "
          "fig_power_builds_speed.tex")


if __name__ == "__main__":
    main()
