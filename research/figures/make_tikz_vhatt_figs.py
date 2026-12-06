"""
make_tikz_vhatt_figs.py
=======================
Every remaining Tennessee figure, from one sweep, both configurations, seeds pooled.

Reads research/sweeps/out/vhatt_sweep.csv and vhatt_detail.json, which
research/sweeps/vhatt_sweep.py produces. Nothing here runs a simulation, so the
figures can be restyled without re-running 55 sims.

  fig_vhatt_demand.tex      throughput / violations / delay vs offered demand
  fig_vhatt_strategic.tex   the three strategic layers compared
  fig_vhatt_geometry.tex    encounter geometry + MVP command execution
  fig_vhatt_vertiport.tex   movements and delay by cause, per vertiport
  fig_vhatt_tput.tex        demand vs achieved against the capacity ceilings
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                              # noqa: E402
from ramsim.vertiport import charge_time_s                            # noqa: E402

TIKZ = os.environ.get("RAMSIM_TIKZ") or os.path.join(ROOT, "docs", "tikz")   # RAMSIM_TIKZ: e.g. docs/proc/tikz
DATA = os.path.join(TIKZ, "data_vhatt")
_IN = os.environ.get("RAMSIM_OUT") or os.path.join(ROOT, "research", "sweeps", "out")
SWEEP = os.path.join(_IN, "vhatt_sweep.csv")
DETAIL = os.path.join(_IN, "vhatt_detail.json")
# Names follow the revised flowchart: what each layer DOES, not where it acts.
# Abbreviations as in the text and Tables T3-T4 (Section III.E defines them)
STRAT_LABEL = {"terminal": "SDR", "rbs": "CD-RBS", "scm2": "IER"}
STRAT_ORDER = ["terminal", "rbs", "scm2"]
PHASES = ["climb", "cruise", "descent", "tma_hold", "approach", "other"]
GEOM = ["head-on", "crossing", "same-track", "vertical"]
# Derived, never hard-coded: the study rate is whichever rate the sweep ran ALL
# the strategic layers at. This was a literal 90.0 while the sweep moved to 130,
# so the strategic figure read a rate with only one layer present and wrote NaN
# for the other two -- which plots as nothing, not as an error.
RATE_REF = None


def w(name, header, cols):
    os.makedirs(DATA, exist_ok=True)
    p = os.path.join(DATA, name)
    rows = np.column_stack([np.asarray(c, dtype=float) for c in cols])
    with open(p, "w") as f:
        f.write("# " + header + "\n")
        for r in rows:
            f.write(" ".join(f"{v:.6g}" for v in r) + "\n")
    print("  wrote", os.path.relpath(p, ROOT))


def tex(name, body):
    p = os.path.join(TIKZ, name)
    open(p, "w").write(body)
    print("  wrote", os.path.relpath(p, ROOT))


BASIS = (r"Tennessee network, vertiport model: 2 FATOs at a 150\,s slot, 6 TLOFs, "
         r"8 parking gates each with its own charger, two-lane corridors 1000\,m "
         r"apart. Internally generated demand --- not a filed schedule. "
         r"Ten seeds; uncertainty marks show one standard deviation.")


def main():
    if not os.path.exists(SWEEP):
        sys.exit(f"missing {SWEEP}\n  run: python research/sweeps/vhatt_sweep.py")
    df = pd.read_csv(SWEEP)
    det = json.load(open(DETAIL))
    full = sorted(r for r, n in df.groupby("rate").strategic.nunique().items() if n == 3)
    if not full:
        sys.exit("no rate in the sweep has all three strategic layers")
    ref = full[-1]
    print(f"  study rate {ref:.0f}/h (all three strategic layers present)")
    codes = det[list(det)[0]][0]["codes"]
    print(f"  {len(df)} runs, {len(codes)} vertiports")

    # ---------- 1. demand curve (rbs only) ----------
    d = df[df.strategic == "rbs"]
    cols, rates = None, sorted(d.rate.unique())
    out = [rates]
    for cfg in ("direct", "routed"):
        g = d[d.config == cfg].groupby("rate")
        for k in ("served_per_hr", "n_intrusions", "ground_delay_min"):
            out += [g[k].mean().reindex(rates).values, g[k].std(ddof=0).reindex(rates).fillna(0).values]
    w("demand.dat", "rate  d_srv d_srv_sd d_int d_int_sd d_del d_del_sd "
                    "r_srv r_srv_sd r_int r_int_sd r_del r_del_sd", out)

    # ---------- 2. strategic comparison at the reference rate ----------
    s = df[df.rate == ref]
    out = [range(len(STRAT_ORDER))]
    for cfg in ("direct", "routed"):
        g = s[s.config == cfg].set_index("strategic")
        for k in ("served_pct", "n_intrusions", "n_resolutions", "ground_delay_min"):
            mu = [s[(s.config == cfg) & (s.strategic == st)][k].mean() for st in STRAT_ORDER]
            sd = [s[(s.config == cfg) & (s.strategic == st)][k].std(ddof=0) for st in STRAT_ORDER]
            out += [mu, np.nan_to_num(sd)]
    w("strategic.dat", "idx  then per config: served/sd intr/sd res/sd delay/sd", out)

    # ---------- 3. geometry + command execution ----------
    out = [range(len(GEOM))]
    for cfg in ("direct", "routed"):
        runs = det[f"{cfg}|rbs"]
        mu = [np.mean([r["geometry"].get(g_, 0) for r in runs]) for g_ in GEOM]
        sd = [np.std([r["geometry"].get(g_, 0) for r in runs]) for g_ in GEOM]
        out += [mu, sd]
    w("geometry.dat", "idx  d_mean d_sd  r_mean r_sd", out)
    out = [[0, 1]]
    for cfg in ("direct", "routed"):
        runs = det[f"{cfg}|rbs"]
        flown = np.mean([r["n_resolved"] - r["n_clipped"] for r in runs])
        clip = np.mean([r["n_clipped"] for r in runs])
        sdf = np.std([r["n_resolved"] - r["n_clipped"] for r in runs])
        sdc = np.std([r["n_clipped"] for r in runs])
        out += [[flown, clip], [sdf, sdc]]
    w("execution.dat", "idx  d_mean d_sd  r_mean r_sd", out)

    # ---------- 4. per-vertiport movements and delay by cause ----------
    for cfg in ("direct", "routed"):
        runs = det[f"{cfg}|rbs"]
        cols = [range(len(codes))]
        # mean AND sd for every series: a per-vertiport count is taken over a
        # handful of flights, so one run's bar height is inside the noise.
        for k in ("departures", "arrivals", "strat_min", "ground_min", "hold_min"):
            cols.append([np.mean([r["port"][c][k] for r in runs]) for c in codes])
            cols.append([np.std([r["port"][c][k] for r in runs]) for c in codes])
        w(f"port_{cfg}.dat",
          "idx  dep dep_sd arr arr_sd strat strat_sd ground ground_sd hold hold_sd", cols)

    # ---------- 5. throughput against the ceilings ----------
    net = load_network("tn_vhatt")
    o = net.ops_for(codes[0])
    usable = 168.3
    cr = charge_time_s(0.55, o.charge_target_soc, usable, o.charger_power_kw, o.charge_taper_soc)
    gt = 2 * o.taxi_s + o.deboard_s_per_pax * o.n_seats + max(o.board_s_per_pax * o.n_seats, cr)
    fato_mv = 3600.0 * o.n_fato / o.fato_slot_s
    ceil = dict(fato_arr=fato_mv / 2.0, gate=3600.0 * o.n_gates / gt,
                tlof=3600.0 * o.n_tlof / o.tlof_occupancy_s)
    hours = 6.0
    cols = [range(len(codes))]
    for cfg in ("direct", "routed"):
        runs = det[f"{cfg}|rbs"]
        cols.append([np.mean([r["port"][c]["arrivals"] for r in runs]) / hours for c in codes])
        cols.append([np.std([r["port"][c]["arrivals"] for r in runs]) / hours for c in codes])
    cols += [[ceil["fato_arr"]] * len(codes), [ceil["gate"]] * len(codes)]
    w("tput.dat",
      "idx  direct_arr_h direct_sd routed_arr_h routed_sd fato_ceiling gate_ceiling", cols)
    print(f"  ceilings: FATO {ceil['fato_arr']:.1f} arr/h | gate {ceil['gate']:.1f} | TLOF {ceil['tlof']:.0f}")

    xt = ",".join(str(i) for i in range(len(codes)))
    xl = ",".join(codes)
    globals()["_XT"], globals()["_XL"] = xt, xl
    emit(codes, xt, xl, ref)


def emit(codes, xt, xl, ref):
    head = (r"""\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{fillbetween,groupplots}
\begin{document}
\begin{tikzpicture}
""")
    foot = "\\end{tikzpicture}\n\\end{document}\n"
    D, R = "orange!70!black", "blue!60!black"
    DF, RF = "orange!40", "blue!35"

    # ---- demand ----
    tex("fig_vhatt_demand.tex", (head + r"""
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.8cm},
  width=6.2cm, height=5.6cm, xmin=0, xmax=190, ymin=0,
  xlabel={offered demand [flights h$^{-1}$]},
  tick label style={font=\footnotesize}, label style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.03,0.97)}, anchor=north west},
]
\nextgroupplot[title={(a) Demand served},
  ylabel={achieved throughput [flights h$^{-1}$]}, ymax=190]
  \addplot[draw=none, forget plot, name path=dSrvLow]
    table[x index=0, y expr=\thisrowno{1}-\thisrowno{2}] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=dSrvHigh]
    table[x index=0, y expr=\thisrowno{1}+\thisrowno{2}] {data_vhatt/demand.dat};
  \addplot[""" + DF + r""", fill opacity=0.32, draw=none, forget plot]
    fill between[of=dSrvLow and dSrvHigh];
  \addplot[""" + D + r""", thick, mark=*, mark size=1.6pt]
    table[x index=0, y index=1] {data_vhatt/demand.dat};
  \addlegendentry{Point-to-point}
  \addplot[draw=none, forget plot, name path=rSrvLow]
    table[x index=0, y expr=\thisrowno{7}-\thisrowno{8}] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=rSrvHigh]
    table[x index=0, y expr=\thisrowno{7}+\thisrowno{8}] {data_vhatt/demand.dat};
  \addplot[""" + RF + r""", fill opacity=0.32, draw=none, forget plot]
    fill between[of=rSrvLow and rSrvHigh];
  \addplot[""" + R + r""", thick, mark=square*, mark size=1.5pt]
    table[x index=0, y index=7] {data_vhatt/demand.dat};
  \addlegendentry{Structured routes}
  \addplot[black!60, densely dashed, line width=0.9pt, domain=0:180, samples=2,
           forget plot] {x}
    node[pos=0.76, sloped, above, font=\scriptsize, text=black!65]
      {all demand served ($y=x$)};
\nextgroupplot[title={(b) Losses of separation},
  ylabel={losses of separation [count per 6 h run]}]
  \addplot[draw=none, forget plot, name path=dIntLow]
    table[x index=0, y expr=\thisrowno{3}-\thisrowno{4}] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=dIntHigh]
    table[x index=0, y expr=\thisrowno{3}+\thisrowno{4}] {data_vhatt/demand.dat};
  \addplot[""" + DF + r""", fill opacity=0.32, draw=none, forget plot]
    fill between[of=dIntLow and dIntHigh];
  \addplot[""" + D + r""", thick, mark=*, mark size=1.6pt]
    table[x index=0, y index=3] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=rIntLow]
    table[x index=0, y expr=\thisrowno{9}-\thisrowno{10}] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=rIntHigh]
    table[x index=0, y expr=\thisrowno{9}+\thisrowno{10}] {data_vhatt/demand.dat};
  \addplot[""" + RF + r""", fill opacity=0.32, draw=none, forget plot]
    fill between[of=rIntLow and rIntHigh];
  \addplot[""" + R + r""", thick, mark=square*, mark size=1.5pt]
    table[x index=0, y index=9] {data_vhatt/demand.dat};
\nextgroupplot[title={(c) Ground-delay response},
  ylabel={mean ground delay [min per demand flight]}]
  \addplot[draw=none, forget plot, name path=dDelLow]
    table[x index=0, y expr=\thisrowno{5}-\thisrowno{6}] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=dDelHigh]
    table[x index=0, y expr=\thisrowno{5}+\thisrowno{6}] {data_vhatt/demand.dat};
  \addplot[""" + DF + r""", fill opacity=0.32, draw=none, forget plot]
    fill between[of=dDelLow and dDelHigh];
  \addplot[""" + D + r""", thick, mark=*, mark size=1.6pt]
    table[x index=0, y index=5] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=rDelLow]
    table[x index=0, y expr=\thisrowno{11}-\thisrowno{12}] {data_vhatt/demand.dat};
  \addplot[draw=none, forget plot, name path=rDelHigh]
    table[x index=0, y expr=\thisrowno{11}+\thisrowno{12}] {data_vhatt/demand.dat};
  \addplot[""" + RF + r""", fill opacity=0.32, draw=none, forget plot]
    fill between[of=rDelLow and rDelHigh];
  \addplot[""" + R + r""", thick, mark=square*, mark size=1.5pt]
    table[x index=0, y index=11] {data_vhatt/demand.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=19cm, align=center,
      yshift=-1.1cm] at (group c2r1.south) {Tennessee network, vertiport model: 2 FATOs at a 150\,s slot, 6 TLOFs, 8 parking gates each with its own charger, two-lane corridors 1000\,m apart. Internally generated demand --- not a filed schedule. Lines show ten-seed means; shaded bands show $\pm 1$ standard deviation. \textbf{At high demand, achieved throughput falls below the $y=x$ service line while losses of separation and mean ground delay increase.} Up to 90 flights/h the structured-route design, which concentrates traffic on shared fixes, has more losses of separation and more ground delay; beyond that it saturates first, so its throughput and its LoS count both fall while its ground delay keeps rising.};
\fi
""" + foot).replace("@REF@", f"{ref:.0f}"))

    # ---- strategic ----
    lab = ",".join("{" + STRAT_LABEL[s].replace("\\\\", "\\\\") + "}" for s in STRAT_ORDER)
    tex("fig_vhatt_strategic.tex", (head + r"""
\begin{groupplot}[
  group style={group size=4 by 1, horizontal sep=1.7cm},
  width=5.0cm, height=5.8cm, ymin=0, ybar, /pgf/bar width=7pt,
  xtick={0,1,2}, xticklabels={""" + lab + r"""},
  x tick label style={font=\footnotesize},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  error bars/y dir=both, error bars/y explicit,
  legend style={font=\footnotesize, draw=none, fill=none, at={(0.5,-0.16)}, anchor=north, legend columns=2, column sep=8pt},
]
\nextgroupplot[title={(a) Demand served}, ylabel={served demand [\% of offered flights]}, ymax=100]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=1, y error index=2] {data_vhatt/strategic.dat};
  \addlegendentry{Point-to-point}
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=9, y error index=10] {data_vhatt/strategic.dat};
  \addlegendentry{Structured routes}
\nextgroupplot[title={(b) Losses of separation}, ylabel={LoS [count per 6 h run]}]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=3, y error index=4] {data_vhatt/strategic.dat};
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=11, y error index=12] {data_vhatt/strategic.dat};
\nextgroupplot[title={(c) Tactical workload}, ylabel={resolution commands [count per 6 h run]}]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=5, y error index=6] {data_vhatt/strategic.dat};
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=13, y error index=14] {data_vhatt/strategic.dat};
\nextgroupplot[title={(d) Ground-delay cost}, ylabel={mean ground delay [min per demand flight]}]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=7, y error index=8] {data_vhatt/strategic.dat};
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=15, y error index=16] {data_vhatt/strategic.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=21cm, align=center,
      yshift=-2.4cm] at (group c2r1.south east) {Tennessee network at @REF@ offered flights/hour over 6\,h, the sweep rate at which throughput with structured routes peaks. Bars are ten-seed means, error bars $\pm1$ standard deviation. \textbf{SDR and IER sit within the seed spread of each other on every panel; CD-RBS serves the most demand and grounds the least, and pays for it in losses of separation and tactical resolutions.}};
\fi
""" + foot).replace("@REF@", f"{ref:.0f}"))

    # ---- geometry ----
    tex("fig_vhatt_geometry.tex", (head + r"""
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=2.0cm},
  width=7.0cm, height=5.8cm, ymin=0, ybar, /pgf/bar width=8pt,
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  error bars/y dir=both, error bars/y explicit,
  x tick label style={font=\scriptsize, rotate=25, anchor=north east},
  legend style={font=\tiny, draw=none, fill=none, at={(0.5,-0.42)}, anchor=north, legend columns=2, column sep=6pt},
]
\nextgroupplot[title={(a) Violation encounter geometry}, ylabel={violations [count per 6 h run]}, xtick={0,1,2,3},
               xticklabels={head-on, crossing, same-track, vertical}]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=1, y error index=2] {data_vhatt/geometry.dat};
  \addlegendentry{Point-to-point}
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=3, y error index=4] {data_vhatt/geometry.dat};
  \addlegendentry{Structured routes}
\nextgroupplot[title={(b) MVP command execution}, ylabel={resolution commands [count per 6 h run]}, xtick={0,1},
               xticklabels={flown as commanded, clipped at bank limit}]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=1, y error index=2] {data_vhatt/execution.dat};
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=3, y error index=4] {data_vhatt/execution.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=17cm, align=center,
      yshift=-1.4cm] at (group c1r1.south east) {Tennessee network at @REF@ offered flights/hour over 6\,h with ration-by-schedule and right-of-way MVP. Bars show ten-seed means; error bars show $\pm 1$ standard deviation. Vertical encounters are the most frequent geometry, particularly in the structured-route design. Panel (b) partitions MVP resolution commands into commands flown as issued and commands partially flown at the aircraft bank-angle limit.};
\fi
""" + foot).replace("@REF@", f"{ref:.0f}"))

    # ---- vertiport ----
    tex("fig_vhatt_vertiport.tex", (head + r"""
\begin{groupplot}[
  group style={group size=2 by 2, horizontal sep=1.9cm, vertical sep=1.5cm},
  width=8.0cm, height=5.0cm, ymin=0, /pgf/bar width=7pt,
  error bars/y dir=both, error bars/y explicit,
  xtick={""" + xt + r"""}, xticklabels={""" + xl + r"""},
  x tick label style={font=\scriptsize, rotate=40, anchor=north east},
  tick label style={font=\footnotesize}, ylabel style={font=\footnotesize},
  title style={font=\small\bfseries}, grid=both, grid style={gray!16},
  legend style={font=\scriptsize, draw=none, at={(0.03,0.97)}, anchor=north west,
                legend columns=1},
]
\nextgroupplot[title={(a) Point-to-point: movements}, ylabel={flights [count per 6 h run]}, ybar]
  \addplot[fill=teal!45, draw=teal!65!black] table[x index=0, y index=1, y error index=2] {data_vhatt/port_direct.dat};
  \addlegendentry{departures}
  \addplot[fill=orange!45, draw=orange!70!black] table[x index=0, y index=3, y error index=4] {data_vhatt/port_direct.dat};
  \addlegendentry{arrivals}
\nextgroupplot[title={(b) Point-to-point: delay}, ylabel={mean delay [min per flight]}, ybar stacked]
  \addplot[fill=blue!60!black] table[x index=0, y index=5] {data_vhatt/port_direct.dat};
  \addlegendentry{strategic metering}
  \addplot[fill=orange!60!black] table[x index=0, y index=7] {data_vhatt/port_direct.dat};
  \addlegendentry{ground-capacity queue}
  \addplot[fill=yellow!70] table[x index=0, y index=9] {data_vhatt/port_direct.dat};
  \addlegendentry{airborne holding}
\nextgroupplot[title={(c) Structured routes: movements}, ylabel={flights [count per 6 h run]}, ybar]
  \addplot[fill=teal!45, draw=teal!65!black] table[x index=0, y index=1, y error index=2] {data_vhatt/port_routed.dat};
  \addplot[fill=orange!45, draw=orange!70!black] table[x index=0, y index=3, y error index=4] {data_vhatt/port_routed.dat};
\nextgroupplot[title={(d) Structured routes: delay}, ylabel={mean delay [min per flight]}, ybar stacked]
  \addplot[fill=blue!60!black] table[x index=0, y index=5] {data_vhatt/port_routed.dat};
  \addplot[fill=orange!60!black] table[x index=0, y index=7] {data_vhatt/port_routed.dat};
  \addplot[fill=yellow!70] table[x index=0, y index=9] {data_vhatt/port_routed.dat};
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=18cm, align=center,
      yshift=-1.3cm] at (group c1r2.south east) {Tennessee network at @REF@ offered flights/hour over 6\,h with ration-by-schedule and right-of-way MVP; bars show ten-seed means. THA has the largest achieved movement count and the largest ground-capacity delay in both airspace designs. The structured-route network also produces substantial airborne holding at M54, MBT, and MQY. Airborne holding is attributed to the arrival vertiport, where the queue is encountered.};
\fi
""" + foot).replace("@REF@", f"{ref:.0f}"))

    # ---- tput ----
    tex("fig_vhatt_tput.tex", (head + r"""
\begin{axis}[
  width=15cm, height=7.0cm, ymin=0, ybar, /pgf/bar width=8pt,
  error bars/y dir=both, error bars/y explicit,
  xlabel={vertiport}, xlabel style={font=\footnotesize},
  ylabel={arrival throughput [flights h$^{-1}$]}, ylabel style={font=\footnotesize},
  title={Per-vertiport arrival throughput and capacity limits},
  title style={font=\small\bfseries}, tick label style={font=\footnotesize},
  grid=both, grid style={gray!16},
  xtick={""" + xt + r"""}, xticklabels={""" + xl + r"""},
  x tick label style={font=\scriptsize, rotate=35, anchor=north east},
  legend style={font=\scriptsize, draw=none, at={(0.5,-0.26)}, anchor=north,
                legend columns=4, column sep=5pt},
]
  \addplot[fill=""" + DF + r""", draw=""" + D + r"""] table[x index=0, y index=1, y error index=2] {data_vhatt/tput.dat};
  \addlegendentry{Point-to-point}
  \addplot[fill=""" + RF + r""", draw=""" + R + r"""] table[x index=0, y index=3, y error index=4] {data_vhatt/tput.dat};
  \addlegendentry{Structured routes}
  \addplot[only marks, mark=-, mark size=7pt, very thick, red!70!black] table[x index=0, y index=5] {data_vhatt/tput.dat};
  \addlegendentry{FATO arrival ceiling}
  \addplot[only marks, mark=-, mark size=7pt, very thick, violet!75!black] table[x index=0, y index=6] {data_vhatt/tput.dat};
  \addlegendentry{Gate-turnaround ceiling}
\end{axis}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=16cm, align=center,
      yshift=-1.5cm] at (current bounding box.south) {Tennessee network at @REF@ offered flights/hour over 6\,h; bars show mean achieved arrivals across ten seeds. The FATO provides the lower capacity ceiling (24 arrivals/hour), but no vertiport reaches it. THA carries the highest arrival throughput in both airspace designs. Charging is included in the gate-turnaround ceiling because each parking gate has a dedicated charger.};
\fi
""" + foot).replace("@REF@", f"{ref:.0f}"))


if __name__ == "__main__":
    main()
