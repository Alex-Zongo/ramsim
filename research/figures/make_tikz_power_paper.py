"""
make_tikz_power_paper.py
========================
fig:power for the SciTech paper (2026-12-04): the power model the traffic
simulation uses, shown the way a reader needs it.

  (a) Shaft-power components against airspeed -- induced, profile and
      propulsive (thrust x axial inflow), their sum the total shaft power --
      and the battery power drawn, as distinct curves. Level, unaccelerated
      flight at the reference cruise altitude and gross mass, at the tables'
      reference SoC (PowerTable.SOC_REF). Evaluated directly from
      vehicle/dynamics.py (EVTOLModel.evaluate), the model PowerTable tabulates.
  (b) One leg flown by NetworkSim alone on tn_vhatt_routed: battery power
      as the simulation applied it (Flight.p_now, integrated into SoC) and
      shaft power re-evaluated at each sample's state, with the flight phase
      shaded. (c) and (d) zoom on departure and arrival.

Writes docs/proc_fix/tikz/fig_power_paper.tex (or $RAMSIM_TIKZ): a standalone document with every
coordinate inline (no .dat reads), so it opens and edits in a TikZ editor.

    uv run python research/figures/make_tikz_power_paper.py [ORIG DEST]
    cd docs/proc_fix/tikz && pdflatex fig_power_paper.tex
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from ramsim.build_models import build_joby                          # noqa: E402
from ramsim.network_sim import (NetworkSim, Phase, PowerTable,      # noqa: E402
                                SimParams, set_operational_altitude)
from ramsim.networks import load_network                            # noqa: E402
from make_power_traces import power_at, segment_of                  # noqa: E402

# docs/tikz holds the submitted figures; corrected-model output goes to docs/proc_fix
OUT = os.path.join(os.environ.get("RAMSIM_TIKZ") or os.path.join(ROOT, "docs", "proc_fix", "tikz"),
                   "fig_power_paper.tex")
KT = 1.0 / 0.514444
DT = 1.0                      # trace resolution; experiments use 4 s (energy compared below)

# segment -> (phase band label, band shade). Adjacent phases alternate shades.
PHASE = {
    "vtol_climb": "vertical climb",
    "accel": "transition",
    "climb": "climb",
    "cruise": "cruise",
    "descent": "descent",
    "tma_hold": "holding",
    "approach": "approach",
    "decel": "transition",
    "vtol_descent": "vertical descent",
}


def components(m):
    ac = m.ac
    rows = []
    for v in np.linspace(0.0, 1.25 * ac.v_cruise, 64):
        r = m.evaluate(ac.alt_cruise, float(v), 0.0, 0.0, 0.0, PowerTable.SOC_REF)
        rows.append((v * KT, r["p_induced"] / ac.eta_mech / 1e3,
                     r["p_profile"] / ac.eta_mech / 1e3,
                     r["p_axial"] / ac.eta_mech / 1e3,
                     r["p_shaft"] / 1e3, r["p_drawn"] / 1e3))
        tot = (r["p_induced"] + r["p_profile"] + r["p_axial"]) / ac.eta_mech
        # below 5 m/s a figure-of-merit floor can lift the total above the sum
        assert abs(tot - r["p_shaft"]) < (0.02 * r["p_shaft"] if v < 5.0 else 1.0), v
    return np.array(rows)


def fly(orig, dest, dt):
    m = set_operational_altitude(build_joby())
    ac = m.ac
    net = load_network("tn_vhatt_routed")
    sp = SimParams(dt=dt, record_tracks=False)
    sim = NetworkSim(m, sp, seed=1, net=net)
    tr = []
    orig_step = sim._step

    def step():
        for f in sim.flights:
            if f.phase in (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT,
                           Phase.TMA_HOLD, Phase.APPROACH):
                seg = segment_of(sim, f)
                rt = None
                if seg == "accel":
                    rt = sim.pt.transition_out(f.v, f.z)[1]
                elif seg == "climb":
                    rt = sim.pt.climb_at(f.v, f.z)[1]
                ps, _ = power_at(m, seg, f.z, f.v, abs(f.bank), ac.roc_vertical,
                                 ac.rod_vertical, sp.alt_transition_m, rt)
                tr.append((sim.t, seg, f.z, f.v, f.soc, ps / 1e3, f.p_now / 1e3))
        orig_step()

    sim._step = step
    sim.run([(0.0, orig, dest, 0.90)], 3 * 3600.0)
    f = sim.flights[0]
    assert f.t_arr is not None, "the traced flight did not arrive"
    return m, sim, f, tr


def bands(tr):
    """Contiguous phase intervals [(t0, t1, label)], merging equal labels."""
    out = []
    for t, seg, *_ in tr:
        lab = PHASE.get(seg, seg)
        if out and out[-1][2] == lab:
            out[-1][1] = t
        else:
            if out:
                out[-1][1] = t
            out.append([t, t, lab])
    return [tuple(b) for b in out]


def coords(xs, ys, fmt="{:.4g}"):
    return " ".join(f"({fmt.format(x)},{fmt.format(y)})" for x, y in zip(xs, ys))


def main():
    orig, dest = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("THA", "MBT")
    m = set_operational_altitude(build_joby())
    ac = m.ac
    C = components(m)

    m2, sim, f, tr = fly(orig, dest, DT)
    t0 = tr[0][0]
    T = np.array([r[0] - t0 for r in tr])
    PS = np.array([r[5] for r in tr])
    PD = np.array([r[6] for r in tr])
    Z = np.array([r[2] for r in tr])
    B = [(a - t0, b - t0, lab) for a, b, lab in bands(tr)]

    # reconciliation and the dt=4 s energy the experiments would charge
    e_trace = float(np.sum(PD) * DT) / 3600.0                 # kWh
    e_sim = f.energy_j / 3.6e6
    _, _, f4, _ = fly(orig, dest, 4.0)
    e_sim4 = f4.energy_j / 3.6e6
    dist_km = f.dist_total / 1e3
    print(f"{orig}->{dest}: {dist_km:.1f} km, {T[-1]:.0f} s, battery energy "
          f"{e_sim:.2f} kWh (dt=1 s), {e_sim4:.2f} kWh (dt=4 s, "
          f"{100 * (e_sim4 / e_sim - 1):+.2f}%), trace integral {e_trace:.2f} kWh")
    print("phases:", [(round(a), round(b), l) for a, b, l in B])
    seg_e = {}
    for (t, seg, *_), pd in zip(tr, PD):
        seg_e[PHASE.get(seg, seg)] = seg_e.get(PHASE.get(seg, seg), 0) + pd * DT / 3600
    print("energy by phase kWh:", {k: round(v, 2) for k, v in seg_e.items()})

    # windows for the zooms: departure up to 60 s into cruise, arrival from 60 s
    # before top of descent
    t_cr = next(a for a, b, l in B if l == "cruise")
    t_de = next(a for a, b, l in B if l == "descent")
    dep = (0.0, t_cr + 60.0)
    arr = (t_de - 60.0, T[-1])
    i_ldg = int(np.argmax(PD[T > arr[0]])) + int(np.sum(T <= arr[0]))

    # decimate the whole-leg trace in cruise (it is flat) to keep the file small
    keep = np.ones(len(T), bool)
    cr = np.array([PHASE.get(r[1]) == "cruise" for r in tr])
    keep[cr] = False
    keep[np.where(cr)[0][::30]] = True
    keep[np.where(cr)[0][-1:]] = True

    v_cr = ac.v_cruise * KT
    v_lo = sim.pt.v_loiter * KT
    shades = ["black!7", "black!0"]

    def band_tex(lo, hi, ymax, label_y, labels=True, rot=False, narrow=True):
        s = []
        k = 0
        for a, b, lab in B:
            if b <= lo or a >= hi:
                continue
            a2, b2 = max(a, lo), min(b, hi)
            s.append(rf"\fill[{shades[k % 2]}] (axis cs:{a2:.1f},0) rectangle "
                     rf"(axis cs:{b2:.1f},{ymax});")
            k += 1
            if labels and (b2 - a2) > 0.02 * (hi - lo):
                s.append(rf"\node[phaselab{', rotate=90, anchor=east' if rot else ''}] "
                         rf"at (axis cs:{(a2 + b2) / 2:.1f},{label_y}) {{{lab}}};")
            elif labels and rot and narrow:
                s.append(rf"\node[phaselab, rotate=90, anchor=east] "
                         rf"at (axis cs:{(a2 + b2) / 2:.1f},{label_y}) {{{lab}}};")
        return "\n    ".join(s)

    def trace_axis(name, lo, hi, ymax, at, title, every=1, rot=True,
                   xlabel="time since lift-off [s]", legend=False, narrow=True):
        msk = (T >= lo - 1e-9) & (T <= hi + 1e-9)
        if every > 1:
            msk &= keep
        return rf"""
\begin{{axis}}[name={name}, {at}, width=WIDTH, height=6.2cm,
    title={{{title}}}, xmin={lo:.1f}, xmax={hi:.1f}, ymin=0, ymax={ymax},
    xlabel={{{xlabel}}}, ylabel={{power [kW]}}, axis on top, grid=none,
    legend style={{at={{(0.5,0.62)}}, anchor=center, fill=white, fill opacity=1, draw=none}}, legend cell align=left,
    clip=true]
    {band_tex(lo, hi, ymax, ymax * 0.97, rot=rot, narrow=narrow)}
    \addplot[bat] coordinates {{{coords(T[msk], PD[msk])}}};
    {"\\addlegendentry{battery, as integrated into SoC}" if legend else ""}
    \addplot[shaft] coordinates {{{coords(T[msk], PS[msk])}}};
    {"\\addlegendentry{shaft}" if legend else ""}
\end{{axis}}"""

    ymax_tr = int(math.ceil(PD.max() / 100.0) * 100 + 300)
    tex = rf"""% fig:power -- generated by research/figures/make_tikz_power_paper.py ({__import__('datetime').date.today()})
% Every coordinate is inline: edit freely, or regenerate (this file is overwritten).
% (a) EVTOLModel.evaluate, level unaccelerated flight, {ac.alt_cruise:.0f} m, {ac.mass:.0f} kg, SoC {PowerTable.SOC_REF}.
% (b)-(d) NetworkSim, single flight {orig}->{dest} on tn_vhatt_routed, departure SoC 0.90, dt = {DT:g} s, no wind.
%   leg {dist_km:.1f} km, {T[-1]:.0f} s; battery energy {e_sim:.2f} kWh (dt = 4 s as in the experiments: {e_sim4:.2f} kWh).
\documentclass[border=4pt]{{standalone}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepgfplotslibrary{{groupplots}}
\definecolor{{cInd}}{{HTML}}{{0072B2}}
\definecolor{{cPro}}{{HTML}}{{009E73}}
\definecolor{{cAx}}{{HTML}}{{E69F00}}
\definecolor{{cBat}}{{HTML}}{{D55E00}}
\def\WIDTH{{}}
\tikzset{{
  shaft/.style={{black, line width=1.1pt}},
  bat/.style={{cBat, line width=1.1pt, densely dashed}},
  comp/.style={{line width=0.9pt}},
  phaselab/.style={{font=\scriptsize, text=black!65, anchor=north}},
}}
\pgfplotsset{{every axis/.append style={{font=\footnotesize, tick label style={{font=\scriptsize}},
  title style={{font=\small\bfseries}}, legend style={{font=\scriptsize, draw=none, fill=white, fill opacity=0.85, text opacity=1}}}}}}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[name=A, width=8.6cm, height=6.2cm,
    title={{(a) Power vs airspeed}},
    xmin=0, xmax={1.25 * ac.v_cruise * KT:.0f}, ymin=0, ymax={int(math.ceil(C[:, 5].max() / 100) * 100)},
    xlabel={{true airspeed [kt]}}, ylabel={{power [kW]}},
    legend pos=north east, legend cell align=left, grid=major, grid style={{black!8}}]
    \addplot[bat] coordinates {{{coords(C[:, 0], C[:, 5])}}};
    \addlegendentry{{battery (electrical)}}
    \addplot[shaft] coordinates {{{coords(C[:, 0], C[:, 4])}}};
    \addlegendentry{{shaft, total}}
    \addplot[comp, cInd] coordinates {{{coords(C[:, 0], C[:, 1])}}};
    \addlegendentry{{induced}}
    \addplot[comp, cAx] coordinates {{{coords(C[:, 0], C[:, 3])}}};
    \addlegendentry{{propulsive (thrust $\times$ inflow)}}
    \addplot[comp, cPro] coordinates {{{coords(C[:, 0], C[:, 2])}}};
    \addlegendentry{{profile}}
    \draw[black!45, densely dotted] (axis cs:{v_lo:.1f},0) -- (axis cs:{v_lo:.1f},{int(C[:, 5].max() * 0.36)})
      node[above left, font=\scriptsize, text=black!65, align=right, inner sep=1pt] {{holding\\{v_lo:.0f} kt}};
    \draw[black!45, densely dotted] (axis cs:{v_cr:.1f},0) -- (axis cs:{v_cr:.1f},{int(C[:, 5].max() * 0.36)})
      node[above right, font=\scriptsize, text=black!65, align=left, inner sep=1pt] {{cruise\\{v_cr:.0f} kt}};
\end{{axis}}
% Conditions and notes are in the LaTeX caption (docs/PAPER_SCITECH_FRAMEWORK.md, fig:power).
{trace_axis("B", 0.0, float(T[-1]), ymax_tr, "at={(A.north east)}, anchor=north west, xshift=1.6cm", f"(b) One leg, {orig}--{dest} ({dist_km:.0f} km)", every=30, rot=True, legend=True, narrow=False).replace("WIDTH", "8.6cm")}
{trace_axis("C", dep[0], dep[1], ymax_tr, "at={(A.south west)}, anchor=north west, yshift=-1.9cm", "(c) Departure").replace("WIDTH", "8.6cm")}
{trace_axis("D", arr[0], arr[1], ymax_tr, "at={(C.north east)}, anchor=north west, xshift=1.6cm", "(d) Arrival").replace("WIDTH", "8.6cm")}

\end{{tikzpicture}}
\end{{document}}
"""
    with open(OUT, "w") as fh:
        fh.write(tex)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
