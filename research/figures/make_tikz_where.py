"""
make_tikz_where.py
==================
WHERE conflicts, resolutions and reserve use actually happen.

Three questions the aggregate figures cannot answer:
  - is the conflict load in cruise, or in the terminal area?
  - which vertiports generate it?
  - which vertiports burn the reserve, and how much?

  fig_where_<net>.tex    conflicts and resolutions by flight phase, by
                         distance from the nearest vertiport, and per vertiport
  fig_reserve_port_<net>.tex  reserve margin and borrowing, per vertiport

A note on the near-zero separations that show in the separation histogram:
the conflict detector includes aircraft on APPROACH, and two aircraft
converging on the same pad are genuinely co-located. Those pairs are real
but they are a vertiport-capacity phenomenon, not an airspace one, so this
figure separates terminal from en route rather than mixing them.

USAGE
    for n in tn tn_direct; do python research/figures/make_tikz_where.py --network $n; done
"""
from __future__ import annotations

import argparse
import collections
import math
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
CFG = {"nyc": dict(rate=60.0, hours=3.0), "tn": dict(rate=90.0, hours=6.0)}
# the phases, grouped the way an operator thinks about them
TERMINAL = {"vertical_climb", "transition_out", "transition_in",
            "vertical_descent", "approach", "tma_hold"}
PHASES = ["climb", "cruise", "descent", "tma_hold", "approach", "other"]
LBL = {"nyc": "New York, routed", "nyc_direct": "New York, direct",
       "tn": "Tennessee, routed", "tn_direct": "Tennessee, direct"}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="tn",
                    choices=["nyc", "nyc_direct", "tn", "tn_direct"])
    args = ap.parse_args()
    c = CFG[args.network.replace("_direct", "")]
    rate, hours = c["rate"], c["hours"]
    DATA = os.path.join(TIKZ, f"data_where_{args.network}")

    m = set_operational_altitude(build_joby())
    net = load_network(args.network)
    routed = bool(net.routes)
    sched = build_schedule(rate_per_hr=rate, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=5, routed=routed)
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(args.network)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net,
                     strategic=RationBySchedule(), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    res = sim.run(list(sched), hours * 3600.0 + 3600.0)
    res = res if isinstance(res, dict) else vars(res)
    ev = sim.events_df()
    it = ev[ev.kind == "intrusion"]
    rs = ev[ev.kind == "resolved"]
    codes = sorted(net.codes)

    def nearest(x, y):
        best, bd = None, 1e18
        for code in codes:
            n = sim.nodes[code]
            d = math.hypot(x - n.x, y - n.y)
            if d < bd:
                best, bd = code, d
        return best, bd

    # ---- 1. by phase ---------------------------------------------------------
    def bucket(p):
        p = str(p)
        return p if p in PHASES else ("other" if p not in TERMINAL else "approach")
    cnt_i = collections.Counter()
    for a, b in zip(it.phase_a, it.phase_b):
        cnt_i[bucket(a)] += 1
        cnt_i[bucket(b)] += 1
    # `resolved` events carry the manoeuvring flight's own phase under `phase`
    # (`phase_a`/`phase_b` belong to the pairwise `intrusion` event). Reading
    # phase_a here gave a NaN column that bucketed every resolution to "other".
    cnt_r = collections.Counter(bucket(p) for p in rs["phase"]) if "phase" in rs \
        else collections.Counter()
    w(DATA, "by_phase.dat", "idx  intrusion_endpoints  resolutions",
      [range(len(PHASES)), [cnt_i.get(p, 0) for p in PHASES],
       [cnt_r.get(p, 0) for p in PHASES]], comments=PHASES)

    # ---- 2. by distance from the nearest vertiport ---------------------------
    edges = np.array([0, 5, 10, 20, 40, 80, 200]) * 1000.0
    di = np.array([nearest(x, y)[1] for x, y in zip(it.x, it.y)]) if len(it) else np.array([])
    dr = np.array([nearest(x, y)[1] for x, y in zip(rs.x, rs.y)]) if len(rs) else np.array([])
    hi = np.histogram(di, bins=edges)[0] if len(di) else np.zeros(len(edges) - 1)
    hr = np.histogram(dr, bins=edges)[0] if len(dr) else np.zeros(len(edges) - 1)
    w(DATA, "by_distance.dat", "idx  intrusions  resolutions  bin_hi_km",
      [range(len(hi)), hi, hr, edges[1:] / 1000.0],
      comments=[f"{edges[k]/1000:.0f}-{edges[k+1]/1000:.0f} km"
                for k in range(len(hi))])

    # ---- 3. per vertiport: conflicts, and reserve use ------------------------
    near_i = collections.Counter(nearest(x, y)[0] for x, y in zip(it.x, it.y))
    near_r = collections.Counter(nearest(x, y)[0] for x, y in zip(rs.x, rs.y))
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    done = dem[dem.status == "served"]
    rows, lab = [], []
    for i, code in enumerate(codes):
        arr = done[done.landed_at == code]
        marg = (arr.soc_arr - sim.reserve) * 100.0
        rows.append((i, near_i.get(code, 0), near_r.get(code, 0), len(arr),
                     float(marg.median()) if len(marg) else 0.0,
                     int((marg < 0).sum()),
                     100.0 * float((marg < 0).mean()) if len(marg) else 0.0))
        lab.append(code)
    w(DATA, "per_port.dat",
      "idx  intrusions  resolutions  arrivals  median_margin_pp  n_borrowed  pct_borrowed",
      list(zip(*rows)), comments=lab)
    return args, sim, res, codes, lab, rows, hi, hr, cnt_i, rate, hours, DATA


if __name__ == "__main__":
    out = main()
    args, sim, res, codes, lab, rows, hi, hr, cnt_i, rate, hours, DATA = out
    term = sum(hi[:2]); tot = max(sum(hi), 1)
    xtick = ",".join(str(i) for i in range(len(codes)))
    xlab = ",".join(lab)
    basis = _demand.basis(args.network, rate, hours)

    tex = r"""% Where conflicts and resolutions happen -- @NETLABEL@.
% Standalone: pdflatex fig_where_@NET@.tex   (reads data_where_@NET@/*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.9cm},
  width=6.1cm, height=5.2cm, ymin=0,
  tick label style={font=\footnotesize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries},
  grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.97,0.97)}, anchor=north east},
]
\nextgroupplot[title={By flight phase}, ylabel={count},
               ybar, bar width=9pt, xtick={0,1,2,3,4,5},
               xticklabels={climb, cruise, descent, hold, approach, other},
               x tick label style={font=\scriptsize, rotate=32, anchor=north east}]
  \addplot[fill=red!35!white, draw=red!70!black]
    table[x index=0, y index=1] {data_where_@NET@/by_phase.dat};
  \addlegendentry{intrusion endpoints}
  \addplot[fill=blue!30!white, draw=blue!55!black]
    table[x index=0, y index=2] {data_where_@NET@/by_phase.dat};
  \addlegendentry{resolutions}
\nextgroupplot[title={By distance from the nearest vertiport},
               xlabel={distance band}, ylabel={count},
               ybar, bar width=6pt, xtick={0,1,2,3,4,5},
               xticklabels={0--5, 5--10, 10--20, 20--40, 40--80, 80--200},
               x tick label style={font=\scriptsize, rotate=32, anchor=north east}]
  \addplot[fill=red!35!white, draw=red!70!black]
    table[x index=0, y index=1] {data_where_@NET@/by_distance.dat};
  \addlegendentry{intrusions}
  \addplot[fill=blue!30!white, draw=blue!55!black]
    table[x index=0, y index=2] {data_where_@NET@/by_distance.dat};
  \addlegendentry{resolutions}
\nextgroupplot[title={Per vertiport}, ylabel={count}, ybar, bar width=4pt,
               xtick={@XTICK@}, xticklabels={@XLAB@},
               x tick label style={font=\scriptsize, rotate=40, anchor=north east}]
  \addplot[fill=red!35!white, draw=red!70!black]
    table[x index=0, y index=1] {data_where_@NET@/per_port.dat};
  \addlegendentry{intrusions}
  \addplot[fill=blue!30!white, draw=blue!55!black]
    table[x index=0, y index=2] {data_where_@NET@/per_port.dat};
  \addlegendentry{resolutions}
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=18cm, align=center]
  at ([yshift=-1.5cm]$(group c2r1.south)$)
  {@BASIS@ The conflict load is TERMINAL, not en route: @TERMPCT@\% of
   intrusions happen within 10\,km of a vertiport, where arrivals, departures
   and holders share the same airspace. A conflict is counted once per
   aircraft in the left panel, so a pair contributes two endpoints and the
   phases it was between are both visible.};
\end{tikzpicture}
\end{document}
"""
    p = os.path.join(TIKZ, f"fig_where_{args.network}.tex")
    open(p, "w").write(tex.replace("@NET@", args.network)
                          .replace("@NETLABEL@", LBL[args.network])
                          .replace("@XTICK@", xtick).replace("@XLAB@", xlab)
                          .replace("@BASIS@", basis)
                          .replace("@TERMPCT@", f"{100*term/tot:.0f}"))
    print("  wrote", os.path.relpath(p, ROOT))

    tex2 = r"""% Reserve use per vertiport -- @NETLABEL@.
% Standalone: pdflatex fig_reserve_port_@NET@.tex
% per_port.dat: 0 idx | 1 intr | 2 resol | 3 arrivals | 4 median margin pp
%               5 n borrowed | 6 pct borrowed
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.8cm},
  width=6.1cm, height=5.0cm,
  xtick={@XTICK@}, xticklabels={@XLAB@},
  x tick label style={font=\scriptsize, rotate=40, anchor=north east},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
]
\nextgroupplot[title={Arrivals handled}, ylabel={flights}, ymin=0,
               ybar, bar width=5pt]
  \addplot[fill=teal!45!white, draw=teal!70!black]
    table[x index=0, y index=3] {data_where_@NET@/per_port.dat};
\nextgroupplot[title={Median margin above the reserve}, ylabel={[pp]},
               ybar, bar width=5pt]
  \addplot[fill=blue!40!white, draw=blue!55!black]
    table[x index=0, y index=4] {data_where_@NET@/per_port.dat};
  \draw[red!70!black, thick, dashed] (axis cs:-1,0) -- (axis cs:@NMAX@,0);
\nextgroupplot[title={Arrivals on borrowed reserve}, ylabel={[\% of arrivals]},
               ymin=0, ybar, bar width=5pt]
  \addplot[fill=orange!55!white, draw=orange!80!black]
    table[x index=0, y index=6] {data_where_@NET@/per_port.dat};
\end{groupplot}
\node[anchor=north, font=\scriptsize\itshape, text width=18cm, align=center]
  at ([yshift=-1.5cm]$(group c2r1.south)$)
  {@BASIS@ Margins are in PERCENTAGE POINTS (pp) of usable energy: the arrival state of charge minus the reserve floor, both as a fraction of the same 168.3\,kWh of USABLE energy --- which is 85\% of the 198\,kWh nameplate pack, not the nameplate itself, because the simulator's state of charge counts against usable energy. An arrival at 40\% against a 26\% floor is a margin of 14\,pp --- not 14\%, which would be a different and smaller number. A negative median margin means the typical arrival
   at that vertiport lands having spent part of its reserve. A flight reaching the
   reserve en route or in the hold diverts; one already on final does not, so
   borrowing concentrates wherever holding does.};
\end{tikzpicture}
\end{document}
"""
    p2 = os.path.join(TIKZ, f"fig_reserve_port_{args.network}.tex")
    open(p2, "w").write(tex2.replace("@NET@", args.network)
                            .replace("@NETLABEL@", LBL[args.network])
                            .replace("@XTICK@", xtick).replace("@XLAB@", xlab)
                            .replace("@NMAX@", str(len(codes)))
                            .replace("@BASIS@", basis))
    print("  wrote", os.path.relpath(p2, ROOT))
    print(f"\n  {100*term/tot:.0f}% of intrusions within 10 km of a vertiport")
    print("  %-6s %6s %6s %9s %9s %9s" % ("port", "intr", "resol", "arrivals",
                                          "med marg", "borrowed"))
    for r, c2 in zip(rows, lab):
        print("  %-6s %6d %6d %9d %9.1f %8.0f%%" % (c2, r[1], r[2], r[3], r[4], r[6]))
