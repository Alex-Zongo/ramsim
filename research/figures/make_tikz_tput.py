"""
make_tikz_tput.py
=================
Achieved throughput against the capacity ceiling, per vertiport.

Runs one schedule per configuration and reports, for each vertiport, the
movements it actually handled against the three ceilings that could have
stopped it -- the FATO, the gates, the chargers. The point is which resource
binds the SUSTAINED throughput, and it is almost never the FATO.

  fig_tput_<net>.tex   per-vertiport achieved throughput vs the ceilings

USAGE
    for n in nyc nyc_direct tn tn_direct; do
        python research/figures/make_tikz_tput.py --network $n
    done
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
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,  # noqa: E402
                                set_operational_altitude)
from ramsim.build_models import build_joby                            # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                       # noqa: E402
from ramsim.deconfliction import RationBySchedule, RightOfWayMVP      # noqa: E402
from ramsim.vertiport import charge_time_s                            # noqa: E402
import _demand                                                        # noqa: E402

TIKZ = os.path.join(ROOT, "docs", "tikz")
CFG = {"nyc": dict(rate=60.0, hours=3.0), "tn": dict(rate=90.0, hours=6.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="nyc",
                    choices=["nyc", "nyc_direct", "tn", "tn_direct"])
    args = ap.parse_args()
    c = CFG[args.network.replace("_direct", "")]
    rate, hours = c["rate"], c["hours"]
    DATA = os.path.join(TIKZ, f"data_tput_{args.network}")
    os.makedirs(DATA, exist_ok=True)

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
    sim.run(list(sched), hours * 3600.0 + 3600.0)
    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]

    codes = sorted(net.codes)
    rows, lab = [], []
    for i, code in enumerate(codes):
        o = net.ops_for(code)
        usable = m.bat.capacity_kwh * m.bat.usable_frac
        crep = charge_time_s(0.55, o.charge_target_soc, usable,
                             o.charger_power_kw, o.charge_taper_soc)
        gate = (2 * o.taxi_s + o.deboard_s_per_pax * o.n_seats
                + max(o.board_s_per_pax * o.n_seats, crep))
        fato_h = 3600.0 * max(o.n_fato, 1) / (o.fato_arrival_s + o.fato_separation_s)
        gate_h = 3600.0 * max(o.n_gates, 1) / gate
        chg_h = 3600.0 * max(o.n_chargers, 1) / max(crep, 1.0)
        # ARRIVALS, not movements. The three ceilings are LANDING accept
        # rates -- a pad cycle, a gate turnaround, a recharge -- so plotting
        # departures+arrivals against them compares two different quantities
        # and makes the achieved bar look like it beats the ceiling.
        arrivals = int((dem.landed_at == code).sum())
        # DEMANDED arrivals as well as achieved. The demand is one
        # network-wide Poisson process whose O-D pairs are drawn uniformly
        # from the REACHABLE set, so it lands very unevenly: a vertiport that
        # appears in many reachable pairs is asked for far more than one that
        # appears in few. Plotting only what was achieved hides which
        # vertiport was oversubscribed, which is what sets the service rate.
        demanded = int((dem.requested_dest == code).sum())
        rows.append((i, arrivals / hours, demanded / hours, fato_h, gate_h, chg_h))
        lab.append(code)

    path = os.path.join(DATA, "tput.dat")
    with open(path, "w") as f:
        f.write("# idx  achieved_per_h  demanded_per_h  fato_acceptance  "
                "gate_ceiling  charger_ceiling\n")
        for r, c2 in zip(rows, lab):
            f.write(" ".join(f"{v:.6g}" for v in r) + f"  % {c2}\n")
    print("  wrote", os.path.relpath(path, ROOT))

    over = [lab[k] for k, r in enumerate(rows) if r[2] > r[5]]
    tex = r"""% Achieved throughput against the capacity ceilings, per vertiport.
% Standalone: pdflatex fig_tput_@NET@.tex  (reads data_tput_@NET@/tput.dat)
% Columns: 0 idx | 1 achieved /h | 2 demanded /h | 3 FATO acceptance | 4 gate | 5 charger
\documentclass[tikz,border=8pt]{standalone}
\usepackage{lmodern}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  width=13cm, height=6.4cm, ymin=0,
  ylabel={arrivals per hour}, ylabel style={font=\footnotesize},
  title={@NETLABEL@: achieved arrivals against the FATO acceptance rate and the two turn-cycle ceilings},
  title style={font=\small\bfseries}, tick label style={font=\footnotesize},
  grid=both, grid style={gray!16},
  xtick={@XTICK@}, xticklabels={@XLAB@},
  x tick label style={font=\scriptsize, rotate=35, anchor=north east},
  ybar, bar width=9pt,
  legend style={font=\scriptsize, draw=none, at={(0.5,-0.30)}, anchor=north,
                legend columns=3, column sep=5pt},
]
  \addplot[fill=gray!25, draw=gray!55!black]
    table[x index=0, y index=2] {data_tput_@NET@/tput.dat};
  \addlegendentry{demanded}
  \addplot[fill=teal!50!white, draw=teal!70!black]
    table[x index=0, y index=1] {data_tput_@NET@/tput.dat};
  \addlegendentry{achieved}
  \addplot[only marks, mark=-, mark size=6pt, very thick, red!70!black]
    table[x index=0, y index=5] {data_tput_@NET@/tput.dat};
  \addlegendentry{charger-limited sustained throughput (binds)}
  \addplot[only marks, mark=-, mark size=6pt, very thick, violet!75!black]
    table[x index=0, y index=4] {data_tput_@NET@/tput.dat};
  \addlegendentry{gate-limited sustained throughput}
  \addplot[only marks, mark=-, mark size=6pt, very thick, black!55]
    table[x index=0, y index=3] {data_tput_@NET@/tput.dat};
  \addlegendentry{FATO acceptance rate}
\end{axis}
\node[anchor=north, font=\scriptsize\itshape, text width=14.5cm, align=center]
  at (current bounding box.south)
  {@BASIS@ The rate is NETWORK-WIDE, not per vertiport: one Poisson process
   whose O-D pairs are drawn uniformly from the reachable set. It therefore
   lands unevenly --- a vertiport in many reachable pairs is asked for far
   more than one in few --- and @OVER@. The black line is the ACCEPTANCE RATE
   --- airside only, the FATO count over the FATO slot, which charging does not affect.
   The other two are SUSTAINED throughput ceilings: in steady state every
   arrival must also depart, and it cannot depart until it has charged. Bars
   are arrivals rather
   than total movements; the binding one is the charger at @CHG@ per hour,
   not the FATO acceptance rate at @PAD@.};
\end{tikzpicture}
\end{document}
"""
    tex = (tex.replace("@NET@", args.network)
              .replace("@NETLABEL@", {"nyc": "New York, routed",
                                      "nyc_direct": "New York, direct",
                                      "tn": "Tennessee, routed",
                                      "tn_direct": "Tennessee, direct"}[args.network])
              .replace("@XTICK@", ",".join(str(i) for i in range(len(codes))))
              .replace("@XLAB@", ",".join(lab))
              .replace("@BASIS@", _demand.basis(args.network, rate, hours))
              .replace("@CHG@", f"{rows[0][5]:.1f}")
              .replace("@PAD@", f"{rows[0][3]:.1f}")
              .replace("@OVER@",
                       ("it oversubscribes " + ", ".join(over)
                        + (" past the binding ceiling while most of the network "
                           "runs at a third of it")) if over else
                       "no vertiport is asked for more than the binding ceiling"))
    p = os.path.join(TIKZ, f"fig_tput_{args.network}.tex")
    open(p, "w").write(tex)
    print("  wrote", os.path.relpath(p, ROOT))
    print(f"  binding ceiling {rows[0][5]:.1f} arrivals/h; demanded max "
          f"{max(r[2] for r in rows):.1f}/h, achieved max "
          f"{max(r[1] for r in rows):.1f}/h; oversubscribed: "
          f"{', '.join(over) if over else 'none'}")


if __name__ == "__main__":
    main()
