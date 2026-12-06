"""
make_tikz_paired.py
===================
Direct and routed, side by side, pooled over seeds.

Every single-run figure in this set answered "where do conflicts happen in a
representative run". That was never quotable: three seeds on the manoeuvre
figure showed about 18% spread, so a one-run bar height is inside the noise.
These are the same questions asked properly -- both configurations on one axis,
several seeds pooled, and a standard deviation where a count is shown.

  fig_where_vhatt.tex          conflicts by phase / distance / vertiport
  fig_reserve_port_vhatt.tex   reserve margin and borrowing, per vertiport

USAGE
    python research/figures/make_tikz_paired.py [--seeds 5 6 ... 14] [--rate 90] [--hours 6]
        [--strategic rbs|terminal|scm2]   # non-rbs: data only, for the robustness check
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
from ramsim.deconfliction import (RationBySchedule, RightOfWayMVP,     # noqa: E402
                                  VertiportCapacityAwareStrategic,
                                  MeteringFixCapacityAwareStrategic)

# RAMSIM_TIKZ redirects the data and .tex (e.g. the 10-seed study); unset = docs/tikz.
TIKZ = os.environ.get("RAMSIM_TIKZ") or os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_paired")
NETS = [("tn_vhatt", "direct"), (os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed"), "routed")]   # RAMSIM_NET_STR: structured variant
PHASES = ["climb", "cruise", "descent", "tma_hold", "approach", "other"]
PHLAB = ["climb", "cruise", "descent", "hold", "approach", "other"]
TERMINAL = {"vertical_climb", "transition_out", "transition_in",
            "vertical_descent", "approach", "tma_hold"}
STRATEGIC = {"rbs": RationBySchedule, "terminal": VertiportCapacityAwareStrategic,
             "scm2": MeteringFixCapacityAwareStrategic}
# RAMSIM_TERMINAL_PROC: first band = the 4 km to the IAF (terminal area)
from ramsim.network_sim import terminal_procedure_default  # noqa: E402
EDGES = np.array([0, 4, 10, 20, 40, 80, 200] if terminal_procedure_default() else [0, 5, 10, 20, 40, 80, 200]) * 1000.0


def w(name, header, cols):
    os.makedirs(DATA, exist_ok=True)
    p = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(p, "w") as f:
        f.write("# " + header + "\n")
        for r in rows:
            f.write(" ".join(f"{v:.6g}" for v in r) + "\n")
    print("  wrote", os.path.relpath(p, ROOT))


def bucket(p):
    p = str(p)
    return p if p in PHASES else ("other" if p not in TERMINAL else "approach")


def one_run(network, seed, rate, hours, strategic="rbs"):
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=rate, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net,
                     strategic=STRATEGIC[strategic](), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    sim.run(list(sched), hours * 3600.0 + 3600.0)
    return sim


def harvest(sim):
    """Everything the two figures need, from one run."""
    ev = sim.events_df()
    it = ev[ev.kind == "intrusion"] if len(ev) else ev
    rs = ev[ev.kind == "resolved"] if len(ev) else ev
    codes = sorted(sim.net.codes)

    def nearest(x, y):
        best, bd = None, 1e18
        for c in codes:
            n = sim.nodes[c]
            d = math.hypot(x - n.x, y - n.y)
            if d < bd:
                best, bd = c, d
        return best, bd

    ph = collections.Counter()
    # a run can have no LoS at all (procedure + scenario battery): no phase columns
    for a, b in (zip(it.phase_a, it.phase_b) if len(it) and "phase_a" in it else ()):
        ph[bucket(a)] += 1
        ph[bucket(b)] += 1
    di = np.array([nearest(x, y)[1] for x, y in zip(it.x, it.y)]) if len(it) else np.array([])
    dist = np.histogram(di, bins=EDGES)[0] if len(di) else np.zeros(len(EDGES) - 1)
    near = collections.Counter(nearest(x, y)[0] for x, y in zip(it.x, it.y)) if len(it) else collections.Counter()

    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    done = dem[dem.status == "served"]
    port = {}
    for c in codes:
        arr = done[done.landed_at == c]
        marg = (arr.soc_arr - sim.reserve) * 100.0
        port[c] = (len(arr),
                   float(marg.median()) if len(marg) else float("nan"),
                   100.0 * float((marg < 0).mean()) if len(marg) else 0.0)
    return ph, dist, near, port, codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(5, 15)))
    ap.add_argument("--rate", type=float, default=90.0)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--strategic", choices=sorted(STRATEGIC), default="rbs",
                    help="rbs (the paper figures) or terminal/scm2 (data only, "
                         "written to data_paired_<strategic>/, no .tex)")
    ap.add_argument("--tex-only", action="store_true",
                    help="rewrite the two .tex files from the existing data, no runs")
    args = ap.parse_args()
    global DATA
    if args.strategic != "rbs":
        DATA = os.path.join(TIKZ, f"data_paired_{args.strategic}")

    if args.tex_only:
        write_tex(sorted(load_network("tn_vhatt").codes), args)
        return

    agg = {}
    codes = None
    for net, tag in NETS:
        ph_s, dist_s, near_s, port_s = [], [], [], []
        for sd in args.seeds:
            sim = one_run(net, sd, args.rate, args.hours, args.strategic)
            ph, dist, near, port, codes = harvest(sim)
            ph_s.append(ph); dist_s.append(dist); near_s.append(near); port_s.append(port)
            print(f"  {tag:<7} seed {sd}: {sum(ph.values())//2} intrusions")
        agg[tag] = dict(ph=ph_s, dist=dist_s, near=near_s, port=port_s)

    def ms(vals):
        a = np.asarray(vals, dtype=float)
        return float(np.mean(a)), float(np.std(a))

    # ---- by phase ----
    cols = [range(len(PHASES))]
    for tag in ("direct", "routed"):
        mu, sd = [], []
        for p in PHASES:
            m_, s_ = ms([c.get(p, 0) for c in agg[tag]["ph"]])
            mu.append(m_); sd.append(s_)
        cols += [mu, sd]
    w("phase.dat", "idx  direct_mean direct_sd  routed_mean routed_sd", cols)

    # ---- by distance ----
    cols = [range(len(EDGES) - 1)]
    for tag in ("direct", "routed"):
        A = np.vstack(agg[tag]["dist"])
        cols += [A.mean(axis=0), A.std(axis=0)]
    w("distance.dat", "idx  direct_mean direct_sd  routed_mean routed_sd", cols)

    # ---- per vertiport: intrusions ----
    cols = [range(len(codes))]
    for tag in ("direct", "routed"):
        mu, sd = [], []
        for c in codes:
            m_, s_ = ms([n.get(c, 0) for n in agg[tag]["near"]])
            mu.append(m_); sd.append(s_)
        cols += [mu, sd]
    w("port_intr.dat", "idx  direct_mean direct_sd  routed_mean routed_sd", cols)

    # ---- per vertiport: reserve ----
    # The spread matters more here than anywhere else in the set: a vertiport's
    # borrowing rate is computed over a handful of arrivals, so a single run's
    # bar height is not a number. Mean AND standard deviation across seeds.
    cols = [range(len(codes))]
    for tag in ("direct", "routed"):
        mm, ms, bm, bs = [], [], [], []
        for c in codes:
            mg = [p[c][1] for p in agg[tag]["port"] if not math.isnan(p[c][1])]
            bw = [p[c][2] for p in agg[tag]["port"]]
            mm.append(float(np.mean(mg)) if mg else 0.0)
            ms.append(float(np.std(mg)) if mg else 0.0)
            bm.append(float(np.mean(bw)))
            bs.append(float(np.std(bw)))
        cols += [mm, ms, bm, bs]
    w("port_reserve.dat",
      "idx  d_margin d_margin_sd d_borrow d_borrow_sd  r_margin r_margin_sd r_borrow r_borrow_sd",
      cols)

    with open(os.path.join(DATA, "codes.txt"), "w") as f:
        f.write(" ".join(codes) + "\n")
    if args.strategic != "rbs":
        return
    write_tex(codes, args)


def write_tex(codes, args):
    """Both figures. The reserve figure also reads the SDR and IER data, so run
    --strategic terminal and --strategic scm2 at the same rate first."""
    for st in ("terminal", "scm2"):
        if not os.path.exists(os.path.join(TIKZ, f"data_paired_{st}", "port_reserve.dat")):
            sys.exit(f"missing data_paired_{st}/: run --strategic {st} --rate {args.rate:.0f} first")
    xtick = ",".join(str(i) for i in range(len(codes)))
    xlab = ",".join(codes)
    nseed = len(args.seeds)
    basis = (rf"Tennessee network, vertiport model (2 FATOs at 150\,s, 6 TLOFs, 8 "
             rf"parking gates each with a charger). Internally generated demand, "
             rf"Poisson at {args.rate:.0f} flights/hour over {args.hours:.0f}\,h, "
             rf"ration-by-schedule with right-of-way MVP. Bars show means across "
             rf"{nseed} seeds.")
    basis3 = basis.replace("ration-by-schedule with right-of-way MVP",
                           "each strategic layer (rows) with right-of-way MVP")

    # ================= fig_where_vhatt =================
    tex = r"""% Where conflicts happen -- direct vs routed, seeds pooled.
% Standalone: pdflatex fig_where_vhatt.tex   (reads data_paired/*.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.9cm},
  width=6.4cm, height=6.0cm, ymin=0, ybar, /pgf/bar width=6pt,
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  error bars/y dir=both, error bars/y explicit,
  legend style={font=\scriptsize, draw=none, at={(0.97,0.97)}, anchor=north east},
  x tick label style={font=\scriptsize, rotate=32, anchor=north east},
]
\nextgroupplot[title={(a) Aircraft phase at LoS}, ylabel={aircraft involved [count per 6 h run]},
               xtick={0,...,5}, xticklabels={@PHLAB@}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=1, y error index=2] {data_paired/phase.dat};
  \addlegendentry{Point-to-point}
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=3, y error index=4] {data_paired/phase.dat};
  \addlegendentry{Structured routes}
\nextgroupplot[title={(b) Proximity to a vertiport}, ylabel={LoS [count per 6 h run]},
               xlabel={distance band [km]}, xtick={0,...,5},
               xticklabels={@DLAB@}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=1, y error index=2] {data_paired/distance.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=3, y error index=4] {data_paired/distance.dat};
\nextgroupplot[title={(c) Nearest vertiport}, ylabel={LoS [count per 6 h run]}, /pgf/bar width=4pt,
               xtick={@XTICK@}, xticklabels={@XLAB@}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=1, y error index=2] {data_paired/port_intr.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=3, y error index=4] {data_paired/port_intr.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=20cm, align=center,
      yshift=-1.3cm] at (group c2r1.south) {@BASIS@ Error bars show $\pm 1$ standard deviation. Panel (a) classifies both aircraft in each loss of separation, whereas panels (b)--(c) count each one once. Most losses of separation occur within 5\,km of a vertiport; climb is the most frequent phase in both airspace designs, followed by approach and holding.};
\fi
\end{tikzpicture}
\end{document}
"""
    open(os.path.join(TIKZ, "fig_where_vhatt.tex"), "w").write(
        tex.replace("@PHLAB@", ",".join(PHLAB)).replace("@XTICK@", xtick)
           .replace("@XLAB@", xlab).replace("@BASIS@", basis)
           .replace("@DLAB@", ",".join(f"{int(a/1000)}--{int(b/1000)}" for a, b in zip(EDGES[:-1], EDGES[1:]))))
    print("  wrote docs/tikz/fig_where_vhatt.tex")

    # ================= fig_reserve_port_vhatt =================
    # One row per strategic layer, in the order of Table T3 (SDR, CD-RBS, IER).
    # Same y-scale down each column so the rows compare by eye.
    rows = [("terminal", "SDR", "data_paired_terminal"),
            ("rbs", "CD-RBS", "data_paired"),
            ("scm2", "IER", "data_paired_scm2")]
    body = []
    for k, (_, name, d) in enumerate(rows):
        last = k == len(rows) - 1
        lab = "" if last else ", xticklabels={}"
        ta, tb = (r"(a) Arrival reserve margin", r"(b) Arrivals below the reserve floor") if k == 0 else ("", "")
        leg = k == 0
        body.append(rf"""\nextgroupplot[title={{{ta}}}, ylabel={{median margin [pp]}}, ymin=-10, ymax=62{lab},
  extra y ticks={{0}}, extra y tick labels={{}}, extra y tick style={{grid=major, grid style={{red!70!black, dashed, thick}}}}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=1, y error index=2] {{{d}/port_reserve.dat}};
  {r"\addlegendentry{Point-to-point}" if leg else ""}
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=5, y error index=6] {{{d}/port_reserve.dat}};
  {r"\addlegendentry{Structured routes}" if leg else ""}
\nextgroupplot[title={{{tb}}}, ylabel={{below reserve [\%]}}, ymin=0, ymax=80{lab}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=3, y error index=4] {{{d}/port_reserve.dat}};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=7, y error index=8] {{{d}/port_reserve.dat}};""")
    tex2 = r"""% Reserve margin and borrowing per vertiport -- direct vs routed, seeds pooled,
% one row per strategic layer (SDR, CD-RBS, IER).
% Standalone: pdflatex fig_reserve_port_vhatt.tex
%   (reads data_paired/, data_paired_terminal/, data_paired_scm2/ port_reserve.dat)
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 3, horizontal sep=2.0cm, vertical sep=0.45cm},
  width=8.2cm, height=4.4cm, ybar, /pgf/bar width=5pt,
  error bars/y dir=both, error bars/y explicit,
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  xtick={@XTICK@}, xticklabels={@XLAB@}, enlarge x limits=0.06,
  x tick label style={font=\scriptsize, rotate=40, anchor=north east},
  legend style={font=\footnotesize, draw=none, at={(1.13,1.28)}, anchor=south, legend columns=2,
                /tikz/every even column/.append style={column sep=0.6cm}},
]
@BODY@
\end{groupplot}
\foreach \r/\n in {1/SDR, 2/CD-RBS, 3/IER}
  \node[anchor=south, rotate=90, font=\small\bfseries] at ([xshift=-1.25cm]group c1r\r.west) {\n};
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=18cm, align=center,
      yshift=-1.3cm] at (group c1r3.south east)
 {@BASIS@ Reserve margin is arrival state of charge minus the 26\% reserve floor, in percentage points of usable-pack state of charge; a negative margin is an arrival below the required reserve. Below-reserve arrivals concentrate at THA under CD-RBS (@THA_D@\% point-to-point, @THA_R@\% structured routes), where holding before landing is longest; at every other vertiport, and at THA under SDR and IER, at most @REST@\% of arrivals land below the floor.};
\fi
\end{tikzpicture}
\end{document}
"""
    # caption numbers, from the same port_reserve.dat files the figure plots
    # (columns: idx, d_margin, sd, d_borrow, sd, r_margin, sd, r_borrow, sd)
    tha = codes.index("THA")
    pr = {st: np.loadtxt(os.path.join(TIKZ, sub, "port_reserve.dat"))
          for st, sub in (("terminal", "data_paired_terminal"), ("rbs", "data_paired"),
                          ("scm2", "data_paired_scm2"))}
    rest = max(float(pr[st][i, c]) for st in pr for i in range(len(codes)) for c in (3, 7)
               if not (st == "rbs" and i == tha))
    tex2 = (tex2.replace("@THA_D@", f"{pr['rbs'][tha, 3]:.0f}")
                .replace("@THA_R@", f"{pr['rbs'][tha, 7]:.0f}")
                .replace("@REST@", f"{rest:.1f}"))
    open(os.path.join(TIKZ, "fig_reserve_port_vhatt.tex"), "w").write(
        tex2.replace("@XTICK@", xtick).replace("@XLAB@", xlab)
            .replace("@BASIS@", basis3).replace("@BODY@", "\n".join(body)))
    print("  wrote docs/tikz/fig_reserve_port_vhatt.tex")


if __name__ == "__main__":
    main()
