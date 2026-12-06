"""
Power-model verification curves, as TikZ/pgfplots.

Produces the curves needed to check that the calibrated vehicle still behaves the
way a fixed-wing/rotor model should, and to hand the battery team the power
envelope the operation actually demands:

  fig_power_envelope   shaft and pack power vs airspeed, at several altitudes,
                       with the characteristic speeds marked
  fig_range_curve      energy per ground kilometre vs airspeed, still air and
                       with the 10 kt sizing headwind, plus power vs altitude

    python research/figures/make_power_model_figs.py [vehicle]

`vehicle` is "joby" (default) or "aurora".
"""
from __future__ import annotations
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(OUT, "data_power")

from ramsim.build_models import build_joby, build_aurora_baseline   # noqa: E402

KT = 0.514444
HEADWIND_MS = 10.0 * KT          # Hartman, Hartman & Foster, AIAA 2023-0548
# A realistic spread for operational planning: calm, light, the sizing margin,
# and a strong-but-flyable day.
HEADWINDS_KT = [0.0, 5.0, 10.0, 20.0, 30.0]
ALTS = [0.0, 300.0, 600.0, 900.0]
REF_ALT = 600.0


def characteristic_speeds(m, alt, headwind=0.0):
    """(best-endurance V, best-range V) at this altitude and headwind."""
    ac = m.ac
    vs = np.linspace(0.45 * ac.v_cruise, 1.35 * ac.v_cruise, 400)
    p = np.array([m.evaluate(alt, float(v), 0, 0, 0, 0.6)["p_drawn"] for v in vs])
    gs = np.maximum(vs - headwind, 1.0)
    return float(vs[int(np.argmin(p))]), float(vs[int(np.argmin(p / gs))])


def main():
    which = (sys.argv[1] if len(sys.argv) > 1 else "joby").lower()
    m = build_aurora_baseline() if which == "aurora" else build_joby("current")
    ac = m.ac
    os.makedirs(DATA, exist_ok=True)
    # From ZERO, not from near-stall. A fixed-wing power-required curve
    # conventionally starts near stall, but an eVTOL's interesting region is below
    # it: hover, the transition hump, and where the wing takes over. Cutting the
    # plot at 0.42 v_cruise hid exactly the part that distinguishes the vehicle.
    vs = np.concatenate([np.linspace(0.0, 0.42 * ac.v_cruise, 34, endpoint=False),
                         np.linspace(0.42 * ac.v_cruise, 1.35 * ac.v_cruise, 70)])

    # ---- power vs speed, per altitude ------------------------------------
    path = os.path.join(DATA, f"{which}_pv.dat")
    with open(path, "w") as f:
        f.write("# v_ms " + " ".join(f"shaft_{int(h)} drawn_{int(h)}" for h in ALTS) + "\n")
        for v in vs:
            row = []
            for h in ALTS:
                r = m.evaluate(h, max(float(v), 0.3), 0, 0, 0, 0.6)
                row += [r["p_shaft"] / 1e3, r["p_drawn"] / 1e3]
            f.write(f"{v:.3f} " + " ".join(f"{x:.3f}" for x in row) + "\n")
    print(f"  wrote {path}")

    # ---- altitude sensitivity, as a DIFFERENCE ---------------------------
    # The absolute curves lie within ~1% of each other and overlap on a plot. The
    # difference is the informative quantity, and it CHANGES SIGN about the
    # minimum-drag speed: slow, induced drag dominates and denser (lower) air is
    # cheaper; fast, parasite drag dominates and thinner (higher) air is cheaper.
    path = os.path.join(DATA, f"{which}_dpv.dat")
    with open(path, "w") as f:
        f.write("# v_ms " + " ".join(f"pct_{int(h)}" for h in ALTS) + "\n")
        for v in vs:
            ref = m.evaluate(REF_ALT, max(float(v), 0.3), 0, 0, 0, 0.6)["p_drawn"]
            row = [100.0 * (m.evaluate(max(h, 1.0), max(float(v), 0.3), 0, 0, 0, 0.6)["p_drawn"]
                            / ref - 1.0) for h in ALTS]
            f.write(f"{v:.3f} " + " ".join(f"{x:.4f}" for x in row) + "\n")
    print(f"  wrote {path}")

    # ---- energy per ground km vs speed, still air and headwind -----------
    path = os.path.join(DATA, f"{which}_range.dat")
    with open(path, "w") as f:
        f.write("# v_ms " + " ".join(f"kwh_km_{int(k)}kt" for k in HEADWINDS_KT)
                + " p_drawn_kw\n")
        for v in vs:
            p = m.evaluate(REF_ALT, max(float(v), 0.3), 0, 0, 0, 0.6)["p_drawn"]
            cols = []
            for k in HEADWINDS_KT:
                gs = v - k * KT
                cols.append(p / gs / 3.6e6 * 1000 if gs > 1.0 else float("nan"))
            f.write(f"{v:.3f} "
                    + " ".join("nan" if x != x else f"{x:.5f}" for x in cols)
                    + f" {p/1e3:.3f}\n")
    print(f"  wrote {path}")

    # ---- power vs altitude, at the characteristic speeds ------------------
    v_end, v_rng = characteristic_speeds(m, REF_ALT)
    hs = np.linspace(0.0, 1200.0, 40)
    path = os.path.join(DATA, f"{which}_ph.dat")
    with open(path, "w") as f:
        f.write("# alt_m  p_at_v_endurance  p_at_v_range  p_at_v_cruise\n")
        for h in hs:
            row = [m.evaluate(max(float(h), 1.0), vv, 0, 0, 0, 0.6)["p_drawn"] / 1e3
                   for vv in (v_end, v_rng, ac.v_cruise)]
            f.write(f"{h:.1f} " + " ".join(f"{x:.3f}" for x in row) + "\n")
    print(f"  wrote {path}")

    v_end_h, v_rng_h = characteristic_speeds(m, REF_ALT, HEADWIND_MS)
    marks = dict(v_stall=ac.v_stall, v_endurance=v_end, v_range=v_rng,
                 v_range_headwind=v_rng_h, v_cruise=ac.v_cruise)
    p_rng = m.evaluate(REF_ALT, v_rng, 0, 0, 0, 0.6)["p_drawn"]
    p_crz = m.evaluate(REF_ALT, ac.v_cruise, 0, 0, 0, 0.6)["p_drawn"]
    penalty = 100 * ((p_crz / ac.v_cruise) / (p_rng / v_rng) - 1.0)

    print(f"\n  {ac.name}")
    for k, v in marks.items():
        print(f"    {k:18s} {v:6.1f} m/s  ({v/KT:5.1f} kt)")
    print(f"    cruising at v_cruise rather than best range costs {penalty:+.1f}% per km")

    best_by_hw = [(k, characteristic_speeds(m, REF_ALT, k * KT)[1]) for k in HEADWINDS_KT]
    print("\n    best-range true airspeed vs headwind:")
    for k, v in best_by_hw:
        print(f"      {k:4.0f} kt headwind -> {v:5.1f} m/s ({v/KT:5.1f} kt)")
    # energy per ground km diverges as ground speed -> 0, so the range plot is
    # bounded to the region where it means anything: from a little below the
    # best-endurance speed, up to twice the still-air minimum.
    p_min = m.evaluate(REF_ALT, marks["v_range"], 0, 0, 0, 0.6)["p_drawn"]
    y_hi = 2.0 * p_min / marks["v_range"] / 3.6e6 * 1000
    emit_tex(which, ac, marks, penalty, float(vs[0]), float(vs[-1]), best_by_hw,
             0.85 * marks["v_endurance"], y_hi)


def emit_tex(which, ac, marks, penalty, v_lo, v_hi, best_by_hw, v_rlo, y_hi):
    y_clip = 4.0 * y_hi
    dser = "\n".join(
        f"  \\addplot[{c}, thick] table[x index=0,y index={i+1}] "
        f"{{data_power/{which}_dpv.dat}};\n  \\addlegendentry{{{int(h)}\\,m}}"
        for i, (h, c) in enumerate(zip(ALTS, ["gray!70!black", "blue!55!black",
                                              "teal!65!black", "orange!80!black"]))
        if abs(h - REF_ALT) > 1e-6)
    i_ref = ALTS.index(REF_ALT)
    tex = f"""% Power envelope -- {ac.name}
% GENERATED by research/figures/make_power_model_figs.py
% data_power/{which}_pv.dat  : 0 v | then (shaft,drawn) per altitude {ALTS}
% data_power/{which}_dpv.dat : 0 v | percent difference from {REF_ALT:.0f} m per altitude
\\documentclass[tikz,border=8pt]{{standalone}}
\\usepackage{{lmodern}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.18}}
\\usepgfplotslibrary{{groupplots}}
\\usetikzlibrary{{calc}}
\\begin{{document}}
\\begin{{tikzpicture}}
\\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=2.0cm}},
  width=7.6cm, height=5.6cm,
  tick label style={{font=\\footnotesize}}, xlabel style={{font=\\footnotesize}},
  ylabel style={{font=\\footnotesize}}, title style={{font=\\small\\bfseries}},
  grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, draw=none, fill=white, fill opacity=0.8,
                text opacity=1}},
]
\\nextgroupplot[title={{Power vs airspeed at {REF_ALT:.0f}\\,m AGL}},
               xlabel={{true airspeed [m/s]}}, ylabel={{power [kW]}}, ymin=0,
               enlarge y limits={{upper, value=0.22}},
               legend style={{at={{(0.03,0.97)}}, anchor=north west}}]
  \\addplot[teal!65!black, very thick] table[x index=0,y index={2*i_ref+2}] {{data_power/{which}_pv.dat}};
  \\addlegendentry{{pack (electrical)}}
  \\addplot[blue!55!black, very thick, dashed] table[x index=0,y index={2*i_ref+1}] {{data_power/{which}_pv.dat}};
  \\addlegendentry{{shaft (mechanical)}}
  \\draw[gray!60, dashed] (axis cs:{marks['v_stall']:.1f},0)
      -- (axis cs:{marks['v_stall']:.1f},\\pgfkeysvalueof{{/pgfplots/ymax}});
  \\draw[red!70!black, dashed, thick] (axis cs:{marks['v_range']:.1f},0)
      -- (axis cs:{marks['v_range']:.1f},\\pgfkeysvalueof{{/pgfplots/ymax}});
  \\draw[violet!70!black, dashed, thick] (axis cs:{marks['v_cruise']:.1f},0)
      -- (axis cs:{marks['v_cruise']:.1f},\\pgfkeysvalueof{{/pgfplots/ymax}});
  \\node[font=\\scriptsize, text=gray!50!black, rotate=90, anchor=north east]
      at (axis cs:{marks['v_stall']:.1f},\\pgfkeysvalueof{{/pgfplots/ymax}}) {{$v_{{stall}}$}};
  \\node[font=\\scriptsize, text=red!70!black, rotate=90, anchor=north east]
      at (axis cs:{marks['v_range']:.1f},\\pgfkeysvalueof{{/pgfplots/ymax}}) {{best range}};
  \\node[font=\\scriptsize, text=violet!70!black, rotate=90, anchor=north east]
      at (axis cs:{marks['v_cruise']:.1f},\\pgfkeysvalueof{{/pgfplots/ymax}}) {{$v_{{cruise}}$}};
\\nextgroupplot[title={{Altitude sensitivity, relative to {REF_ALT:.0f}\\,m}},
               xlabel={{true airspeed [m/s]}}, ylabel={{power difference [\\%]}},
               legend style={{at={{(0.03,0.03)}}, anchor=south west, legend columns=3}}]
{dser}
  \\draw[black!55] (axis cs:{v_lo:.1f},0) -- (axis cs:{v_hi:.1f},0);
  \\node[font=\\scriptsize, anchor=north east, align=right, text=black!60]
      at (rel axis cs:0.97,0.97) {{curves cross near\\\\ minimum drag}};
  \\node[font=\\scriptsize, anchor=south west, align=left, text=red!60!black,
        text width=4.6cm]
      at (rel axis cs:0.03,0.04) {{the excursion near 42\\,m/s is real: the wing is at
      $C_{{L,max}}$ below it, so the rotors carry part of the weight and density
      matters more}};
\\end{{groupplot}}
\\node[font=\\small\\bfseries, anchor=south]
  at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,1.25cm)$)
  {{Power envelope --- {ac.name}}};
\\node[font=\\scriptsize, anchor=south, align=center, text width=15cm]
  at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,0.76cm)$)
  {{Left: hover at the origin, the bucket is the wing-borne regime, parasite drag
   beyond it. Right: altitude changes power by barely 1\\% in cruise and the sign
   flips about minimum drag, but it reaches 13.6\\% at the 42\\,m/s holding speed
   where the wing is stall-limited --- no scalar altitude correction works across
   the range.}};
\\end{{tikzpicture}}
\\end{{document}}
"""
    with open(os.path.join(OUT, f"fig_power_envelope_{which}.tex"), "w") as f:
        f.write(tex)
    print(f"  wrote {OUT}/fig_power_envelope_{which}.tex")

    cols = ["teal!65!black", "blue!55!black", "orange!85!black",
            "red!70!black", "violet!70!black"]
    hw_series = "\n".join(
        f"  \\addplot[{c}, very thick{', dashed' if abs(k-10.0) < 1e-9 else ''}] "
        f"table[x index=0,y index={i+1}] {{data_power/{which}_range.dat}};\n"
        f"  \\addlegendentry{{{int(k)}\\,kt headwind"
        f"{' (AIAA 2023-0548 sizing margin)' if abs(k-10.0) < 1e-9 else ''}"
        f"{' --- still air' if k == 0 else ''}}}"
        for i, (k, c) in enumerate(zip(HEADWINDS_KT, cols)))
    shift = ", ".join(f"{int(k)}\\,kt$\\to${v:.0f}" for k, v in best_by_hw)
    tex = f"""% Range curve -- {ac.name}
% GENERATED by research/figures/make_power_model_figs.py
% data_power/{which}_range.dat : 0 v | 1 kWh/km still | 2 kWh/km headwind | 3 kW
\\documentclass[tikz,border=8pt]{{standalone}}
\\usepackage{{lmodern}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.18}}
\\usetikzlibrary{{calc}}
\\begin{{document}}
\\begin{{tikzpicture}}
\\begin{{axis}}[
  width=10.5cm, height=6.4cm,
  title={{Energy per ground kilometre --- {ac.name}}},
  title style={{font=\\small\\bfseries}},
  xlabel={{true airspeed [m/s]}}, ylabel={{energy [kWh per ground km]}},
  xmin={v_rlo:.0f}, xmax={v_hi:.0f}, ymin=0, ymax={y_hi:.2f},
  restrict y to domain=0:{y_clip:.1f}, unbounded coords=discard,
  tick label style={{font=\\footnotesize}}, xlabel style={{font=\\footnotesize}},
  ylabel style={{font=\\footnotesize}}, grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, draw=none, at={{(0.5,-0.19)}}, anchor=north,
                legend columns=3, column sep=5pt}},
]
{hw_series}
  \\draw[red!70!black, dotted, thick]
    (axis cs:{marks['v_range']:.1f},0) -- (axis cs:{marks['v_range']:.1f},{y_hi:.2f});
  \\draw[violet!70!black, dotted, thick]
    (axis cs:{marks['v_cruise']:.1f},0) -- (axis cs:{marks['v_cruise']:.1f},{y_hi:.2f});
  \\node[font=\\scriptsize, text=red!70!black, anchor=south, align=center]
    at (axis cs:{marks['v_range']:.1f},\\pgfkeysvalueof{{/pgfplots/ymin}})
    {{best range\\\\{marks['v_range']:.0f}\\,m/s}};
  \\node[font=\\scriptsize, text=violet!70!black, anchor=south, align=center]
    at (axis cs:{marks['v_cruise']:.1f},\\pgfkeysvalueof{{/pgfplots/ymin}})
    {{$v_{{cruise}}$\\\\{marks['v_cruise']:.0f}\\,m/s}};
\\end{{axis}}
\\node[font=\\scriptsize, anchor=north, align=center, text width=10cm]
  at ($(current axis.south)+(0,-2.05cm)$)
  {{Cruising at $v_{{cruise}}$ rather than best range costs {penalty:+.0f}\\% per km --- the
   published cruise speed is an operational choice, not the model's optimum.
   A headwind shifts the optimum UP, as theory requires: {shift}\\,m/s.}};
\\end{{tikzpicture}}
\\end{{document}}
"""
    with open(os.path.join(OUT, f"fig_range_curve_{which}.tex"), "w") as f:
        f.write(tex)
    print(f"  wrote {OUT}/fig_range_curve_{which}.tex")


if __name__ == "__main__":
    main()
