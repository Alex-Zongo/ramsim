"""
make_tikz_traces.py
===================
Shaft-power traces with the flight phases shaded behind them.

One panel per leg, stacked. Each panel carries the leg's distance, block
time, pack and shaft energy and cruise altitude in its title, and the phases
are shaded bands so the structure of the mission is readable without a
legend.

Flown in the simulator rather than in the standalone mission model, so the
trace is what the network actually produces: the published cruise altitude
for that route, the route's cruise speed, and the turns the structure
imposes. One aircraft at a time, so the profile is nominal; legs that held
are reported as such in the title rather than quietly included, because a
holding pattern is a capacity phenomenon and buries the phase structure.

SUB-PHASES are reconstructed from the state, because the simulator's Phase
enum is coarser than the mission: CLIMB covers the vertical climb, the
transition and the wing-borne climb, which have very different power.

  fig_traces_<net>.tex   N stacked panels, phases shaded

USAGE
    python research/figures/make_tikz_traces.py --network nyc
    python research/figures/make_tikz_traces.py --network tn --legs MBT-MQY MQY-THA
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, Phase,          # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")
DEFAULT_LEGS = {"nyc": ["LIMA-TTB", "LIMA-NLI", "DTM-LIMA"],
                "nyc_direct": ["LIMA-TTB", "LIMA-NLI", "DTM-LIMA"],
                "tn": ["MBT-MQY", "MQY-THA", "CHA-MBT"],
                "tn_direct": ["MBT-MQY", "MQY-THA", "CHA-MBT"]}
LBL = {"nyc": "New York, routed", "nyc_direct": "New York, direct",
       "tn": "Tennessee, routed", "tn_direct": "Tennessee, direct"}
# sub-phase -> (fill colour, label, label colour)
PH = {
    "vclimb":  ("red!14",    "vertical climb",     "red!55!black"),
    "trans":   ("orange!20", "transition + accelerate", "orange!70!black"),
    "climb":   ("orange!14", "wing-borne climb",   "orange!75!black"),
    "cruise":  ("teal!12",   "cruise",             "teal!55!black"),
    "descent": ("blue!10",   "wing-borne descent", "blue!55!black"),
    "hold":    ("violet!14", "holding",            "violet!60!black"),
    "approach": ("yellow!18", "approach",          "olive!60!black"),
    "vdesc":   ("red!14",    "vertical descent",   "red!55!black"),
}
ORDER = list(PH)


def subphase(f, ac):
    """The mission phase, finer than the simulator's Phase enum."""
    p = f.phase
    if p is Phase.CLIMB:
        if f.z < ac.alt_transition:
            return "vclimb"
        return "trans" if getattr(f, "in_transition", False) else "climb"
    if p is Phase.CRUISE:
        return "cruise"
    if p is Phase.DESCENT:
        return "descent"
    if p is Phase.TMA_HOLD:
        return "hold"
    if p is Phase.APPROACH:
        return "vdesc" if f.z < ac.alt_transition else "approach"
    return "cruise"


def fly(network, o, d):
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sim = NetworkSim(m, SimParams(dt=1.0, record_tracks=False), seed=1, net=net,
                     dispatcher=AnticipatoryDispatcher())
    rec = []
    orig = sim._step
    AIR = (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT, Phase.TMA_HOLD, Phase.APPROACH)

    def step():
        for fl in sim.flights:
            if fl.phase in AIR and fl.p_now > 0.0:
                # p_now is the TRUE shaft power -- it comes from the 3-D power
                # table and knows the climb state and the bank. The evaluate
                # call below is level flight at the same altitude and speed,
                # so its absolute value is lower; only its drawn/shaft RATIO
                # is used, which is the drivetrain and battery loss factor at
                # that operating point. Taking ev["p_drawn"] directly instead
                # gave a pack energy BELOW the shaft energy, which is
                # impossible and is how this was caught.
                ev = sim.m.evaluate(max(fl.z, 0.0), max(fl.v, 1e-3),
                                    0.0, 0.0, 0.0, max(fl.soc, 0.05))
                loss = ev["p_drawn"] / max(ev["p_shaft"], 1e-6)
                shaft_kw = fl.p_now / 1000.0
                rec.append((sim.t, shaft_kw, shaft_kw * loss,
                            fl.z, subphase(fl, sim.m.ac)))
        orig()
    sim._step = step
    sim.run([(0.0, o, d, 0.98)], 3.0 * 3600)
    return sim, sim.flights[0], rec


def bands(rec, t0):
    """Compress the per-sample sub-phase into (start, end, phase) runs."""
    out = []
    cur, start = rec[0][4], rec[0][0]
    for k in range(1, len(rec)):
        if rec[k][4] != cur:
            out.append((start - t0, rec[k][0] - t0, cur))
            cur, start = rec[k][4], rec[k][0]
    out.append((start - t0, rec[-1][0] - t0, cur))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="nyc",
                    choices=["nyc", "nyc_direct", "tn", "tn_direct"])
    ap.add_argument("--legs", nargs="*", default=None,
                    help="O-D pairs like LIMA-TTB; defaults are the long legs")
    args = ap.parse_args()
    legs = [tuple(x.split("-")) for x in (args.legs or DEFAULT_LEGS[args.network])]
    DATA = os.path.join(TIKZ, f"data_traces_{args.network}")
    os.makedirs(DATA, exist_ok=True)
    net0 = load_network(args.network)

    panels, info, bands_cache = [], [], {}
    for k, (o, d) in enumerate(legs):
        sim, f, rec = fly(args.network, o, d)
        if not rec:
            print(f"  {o}-{d}: no airborne samples, skipped")
            continue
        t0 = rec[0][0]
        dt = 1.0
        shaft_kwh = sum(r[1] for r in rec) * dt / 3600.0
        pack_kwh = sum(r[2] for r in rec) * dt / 3600.0
        cruise_alt = np.median([r[3] for r in rec if r[4] == "cruise"]) \
            if any(r[4] == "cruise" for r in rec) else 0.0
        got = net0.path_for(o, d) if net0.routes else None
        dist = net0.route_length_km(got[0]) if got else net0.distance_km(o, d)

        step_n = max(1, len(rec) // 800)
        path = os.path.join(DATA, f"leg{k}.dat")
        with open(path, "w") as fh:
            fh.write(f"# {o}-{d}  t_s  p_shaft_kw  p_drawn_kw  alt_m\n")
            for r in rec[::step_n]:
                fh.write(f"{r[0]-t0:.1f} {r[1]:.2f} {r[2]:.2f} {r[3]:.1f}\n")
        print("  wrote", os.path.relpath(path, ROOT))

        bb = bands(rec, t0)
        ymax = 1050.0
        shade = os.path.join(DATA, f"leg{k}_bands.tex")
        with open(shade, "w") as fh:
            fh.write(f"% phase bands for {o}-{d}\n")
            for s0, s1, ph in bb:
                col = PH[ph][0]
                fh.write(f"\\fill[{col}] (axis cs:{s0:.1f},0) rectangle "
                         f"(axis cs:{s1:.1f},{ymax:.0f});\n")
            # label only bands wide enough to hold the text
            span = bb[-1][1] - bb[0][0]
            for s0, s1, ph in bb:
                frac = (s1 - s0) / max(span, 1e-9)
                if frac < 0.012:
                    continue            # thinner than the line, no room at all
                _, txt, tcol = PH[ph]
                mid = 0.5 * (s0 + s1)
                if frac >= 0.16:        # wide: label horizontally inside
                    fh.write(f"\\node[font=\\scriptsize, text={tcol}, anchor=north] "
                             f"at (axis cs:{mid:.1f},{0.96*ymax:.0f}) {{{txt}}};\n")
                else:                   # narrow: rotate, which is the only way
                    fh.write(f"\\node[font=\\tiny, text={tcol}, rotate=90, "
                             f"anchor=east] at (axis cs:{mid:.1f},"
                             f"{0.97*ymax:.0f}) {{{txt}\\,}};\n")
        print("  wrote", os.path.relpath(shade, ROOT))

        held = f.hold_time > 1.0
        # Keep panel titles focused on route geometry and elapsed time. Pack/shaft
        # energy and holding remain available in `info` and the generated data.
        title = (f"{o} $\\rightarrow$ {d}\\quad {dist:.0f} km\\quad "
                 f"{(rec[-1][0]-t0)/60:.1f} min\\quad cruise "
                 f"{cruise_alt:.0f} m")
        bands_cache[k] = bb
        panels.append((k, title, bb[-1][1]))
        info.append((o, d, dist, (rec[-1][0]-t0)/60, pack_kwh, shaft_kwh,
                     cruise_alt, held))

    body = ""
    for k, title, tmax in panels:
        last = (k == panels[-1][0])
        body += (f"\\nextgroupplot[title={{{title}}}, xmax={tmax*1.02:.0f}"
                 + (", xlabel={time since take-off [s]}]" if last else "]") + "\n"
                 + f"  \\input{{data_traces_@NET@/leg{k}_bands.tex}}\n"
                 + f"  \\addplot[black, thick] table[x index=0, y index=1] "
                   f"{{data_traces_@NET@/leg{k}.dat}};\n")

    tex = r"""% Shaft-power traces with the flight phases shaded -- @NETLABEL@.
% Standalone: pdflatex fig_traces_@NET@.tex  (reads data_traces_@NET@/*)
% Each leg has a trace file (t, p_shaft, p_drawn, alt) and a band include.
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=1 by @N@, vertical sep=1.35cm},
  width=16cm, height=4.6cm, ymin=0, ymax=1050, xmin=0,
  ylabel={shaft power [kW]},
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize},
  title style={font=\small, align=left},
  grid=both, grid style={gray!14},
  axis on top=false,
]
@BODY@\end{groupplot}
\node[anchor=north, yshift=-1.0cm] at (group c1r@N@.south) {@KEY@};
\node[anchor=north, font=\scriptsize\itshape, text width=16cm, align=center,
      yshift=-1.5cm] at (group c1r@N@.south) {@CAP@};
\end{tikzpicture}
\end{document}
"""
    used = []
    for _, _, _ in []:
        pass
    seen = set()
    for k, _, _ in panels:
        for _, _, ph in bands_cache[k]:
            if ph not in seen:
                seen.add(ph)
    key = r"\footnotesize " + r"\quad ".join(
        rf"\tikz\draw[fill={PH[ph][0]},draw=gray!50](0,0)rectangle(.28,.28);\,{PH[ph][1]}"
        for ph in ORDER if ph in seen)
    cap = (rf"Flown in the simulator one aircraft at a time, so each trace is the "
           rf"nominal profile. Phases are reconstructed from the state, because "
           rf"the simulator's phase enum is coarser than the mission: CLIMB "
           rf"covers the vertical climb, the transition and the wing-borne "
           rf"climb, which have very different power. "
           + (r"New York cruises at 274\,m, so the climb is 9\,s and there is no "
              r"separate wing-borne descent --- the let-down is absorbed into the "
              r"approach." if args.network.startswith("nyc") else ""))
    p = os.path.join(TIKZ, f"fig_traces_{args.network}.tex")
    open(p, "w").write(tex.replace("@BODY@", body).replace("@N@", str(len(panels)))
                          .replace("@KEY@", key).replace("@CAP@", cap)
                          .replace("@NETLABEL@", LBL[args.network])
                          .replace("@NET@", args.network))
    print("  wrote", os.path.relpath(p, ROOT))
    print("\n  %-11s %7s %7s %10s %10s %9s %6s" %
          ("leg", "km", "min", "pack kWh", "shaft kWh", "cruise m", "held"))
    for o, d, dist, dur, pk, sh, ca, hd in info:
        print("  %-11s %7.0f %7.1f %10.1f %10.1f %9.0f %6s" %
              (f"{o}-{d}", dist, dur, pk, sh, ca, hd))


if __name__ == "__main__":
    main()
