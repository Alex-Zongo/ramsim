"""
Energy-optimal cruise altitude for EVERY O-D pair, per vehicle.

Not one altitude for the network -- one per connection. A short hop and a long
leg want different cruise altitudes, and how different depends on the airframe:
the climb to a higher level costs a fixed amount, while the thinner air returns
something proportional to the cruise distance, so the crossover sits wherever
those two balance for that vehicle.

Emits a matrix per vehicle, plus a TikZ figure of optimal altitude against leg
length showing both vehicles and what the discrete flight levels can actually
offer.

    python research/figures/make_altitude_matrix.py [network]
"""
from __future__ import annotations
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(OUT, "data_alt")

from ramsim.networks import load_network                                 # noqa: E402
from ramsim.build_models import build_joby, build_aurora_baseline        # noqa: E402
from ramsim.network_sim import (PowerTable, SimParams, od_matrix_km,     # noqa: E402
                                set_operational_altitude)

# Operational altitude band per network, which is a CONSTRAINT, not a preference.
#
# NYC. The Special Flight Rules Area puts sightseeing helicopters below 1,000 ft,
# transiting traffic between 1,000 and 1,300 ft, and anything higher under ATC in
# the overlying Class B. Low-level rotorcraft therefore operate roughly 300-1,300
# ft (91-396 m), and that is the band used here. NOTE our default cruise levels
# (450/587/724 m = 1,476/1,926/2,375 ft) all sit ABOVE it.
#
# Tennessee is regional, not urban: legs run to 250 km, there is no SFRA, and a
# layered structure has room to exist. The band is correspondingly wider.
ALT_BANDS = {
    "nyc": (91.0, 396.0),
    "tn": (300.0, 2000.0),
}
DEFAULT_BAND = (150.0, 1500.0)

# A leg should be mostly CRUISE. Cruise is the efficient, predictable phase, and a
# profile that is all climb and descent is not an operation anyone would fly. With
# the rates free, the unconstrained energy optimum runs away to exactly that --
# climb and glide beat level cruise in this model, because the descent recovers
# potential energy AND flies nearer the best-range speed than cruise does. Rather
# than chase that artefact, require the cruise segment to be at least this share
# of the leg.
MIN_CRUISE_FRAC = 0.45

N_ALT = 136


def leg_energy(pt, ac, sp, dist_m, h):
    """Climb + cruise + descent energy [J] at cruise altitude h."""
    t_cl = max(h - sp.alt_transition_m, 0.0) / max(ac.roc_wing, 1e-3)
    t_de = max(h - ac.alt_decel, 0.0) / max(ac.rod_wing, 1e-3)
    d_cr = max(dist_m - ac.v_climb * t_cl - ac.v_descent * t_de, 0.0)
    return (pt.climb(0.5 * (h + sp.alt_transition_m)) * t_cl
            + pt.descent(0.5 * (h + ac.alt_decel)) * t_de
            + pt.cruise(ac.v_cruise, 0.0, h) * d_cr / max(ac.v_cruise, 1e-3))


def leg_energy_rates(pt, ac, sp, dist_m, h, roc, rod):
    """Climb + cruise + descent energy [J] at altitude h with given rates."""
    t_cl = max(h - sp.alt_transition_m, 0.0) / max(roc, 1e-3)
    t_de = max(h - ac.alt_decel, 0.0) / max(rod, 1e-3)
    d_cl, d_de = ac.v_climb * t_cl, ac.v_descent * t_de
    d_cr = dist_m - d_cl - d_de
    if d_cr < MIN_CRUISE_FRAC * dist_m:
        return None, 0.0                     # violates the cruise-share floor
    return ((pt.climb(0.5 * (h + sp.alt_transition_m)) * t_cl
             + pt.descent(0.5 * (h + ac.alt_decel)) * t_de
             + pt.cruise(ac.v_cruise, 0.0, h) * d_cr / max(ac.v_cruise, 1e-3)),
            d_cr / dist_m)


def optimal_profile(pt, ac, sp, dist_m, band):
    """Jointly optimal (cruise altitude, climb rate, descent rate) for this leg.

    Optimising altitude ALONE with the rates fixed is what produced profiles that
    were 95% climb and descent: a higher cruise level is always slightly cheaper
    per km, and with a fixed climb rate the only way to reach it is to spend the
    leg climbing. Freeing the rates lets a leg climb FASTER to a useful altitude
    and still cruise, which is what an operator would actually do, and the
    cruise-share floor keeps the result an operation rather than a ballistic arc.
    """
    lo, hi = band
    alts = np.linspace(lo, min(hi, 2500.0), N_ALT)
    rocs = np.linspace(0.4 * ac.roc_wing, ac.roc_wing, 9)
    rods = np.linspace(0.4 * ac.rod_wing, ac.rod_wing, 9)
    best = (float("inf"), lo, ac.roc_wing, ac.rod_wing, 1.0)
    for h in alts:
        for roc in rocs:
            for rod in rods:
                e, frac = leg_energy_rates(pt, ac, sp, dist_m, float(h),
                                           float(roc), float(rod))
                if e is not None and e < best[0]:
                    best = (e, float(h), float(roc), float(rod), frac)
    return best[1], best[2], best[3], best[0], best[4]


def optimal_alt(pt, ac, sp, dist_m, band=DEFAULT_BAND):
    h, _, _, e, _ = optimal_profile(pt, ac, sp, dist_m, band)
    return h, e


def main():
    netname = sys.argv[1] if len(sys.argv) > 1 else "nyc"
    net = load_network(netname)
    sp = SimParams()
    band = ALT_BANDS.get(netname, DEFAULT_BAND)
    os.makedirs(DATA, exist_ok=True)
    M = od_matrix_km(net)
    codes = list(M.index)

    vehicles = [("joby", set_operational_altitude(build_joby("current"))),
                ("aurora", build_aurora_baseline())]
    curves = {}
    for tag, m in vehicles:
        ac = m.ac
        pt = PowerTable(m, alt_max_m=band[1] * 1.25)
        print(f"\n{'='*78}\n{ac.name} -- optimal cruise altitude [m] / climb rate [m/s]\n  band {band[0]:.0f}-{band[1]:.0f} m, cruise share >= {MIN_CRUISE_FRAC:.0%}\n")
        print("        " + "".join(f"{c:>10s}" for c in codes))
        rows = []
        for i in codes:
            cells = []
            for j in codes:
                if i == j:
                    cells.append("         -")
                    continue
                h, roc, rod, _, frac = optimal_profile(
                    pt, ac, sp, M.loc[i, j] * 1000.0, band)
                cells.append(f"{h:6.0f}/{roc:.1f}")
            rows.append((i, cells))
            print(f"  {i:5s} " + "".join(cells))

        path = os.path.join(DATA, f"{netname}_{tag}_matrix.dat")
        with open(path, "w") as f:
            f.write("# origin dest dist_km opt_alt_m kwh_at_opt kwh_at_fl0 penalty_pct\n")
            for i in codes:
                for j in codes:
                    if i == j:
                        continue
                    d = M.loc[i, j] * 1000.0
                    h, e = optimal_alt(pt, ac, sp, d, band)
                    e0 = leg_energy(pt, ac, sp, d, sp.fl_base_m)
                    f.write(f"{i} {j} {d/1000:.2f} {h:.0f} {e/3.6e6:.3f} "
                            f"{e0/3.6e6:.3f} {100*(e0/e-1):.3f}\n")
        print(f"  -> {path}")

        # optimal altitude vs leg length, as a continuous curve
        ds = np.linspace(5_000.0, 150_000.0, 70)
        curves[tag] = [(float(d) / 1000.0, optimal_alt(pt, ac, sp, float(d), band)[0])
                       for d in ds]

    path = os.path.join(DATA, f"{netname}_curve.dat")
    with open(path, "w") as f:
        f.write("# dist_km opt_alt_joby opt_alt_aurora\n")
        for (d, hj), (_, ha) in zip(curves["joby"], curves["aurora"]):
            f.write(f"{d:.2f} {hj:.1f} {ha:.1f}\n")
    print(f"\n  -> {path}")

    # Reusable mapping: the thing the traces and the simulation consume.
    import json
    jpath = os.path.join(ROOT, "results_power_trace",
                         f"cruise_altitudes_{netname}.json")
    os.makedirs(os.path.dirname(jpath), exist_ok=True)
    doc = {"network": netname, "altitude_band_m": list(band),
           "min_cruise_share": MIN_CRUISE_FRAC,
           "note": "energy-optimal cruise altitude [m AGL] per O-D pair and "
                   "vehicle; load into SimParams.cruise_alt_by_od",
           "vehicles": {}}
    for tag, m in vehicles:
        ac = m.ac
        pt = PowerTable(m, alt_max_m=band[1] * 1.25)
        doc["vehicles"][tag] = {
            "name": ac.name,
            "mass_kg": ac.mass_empty + ac.mass_payload,
            "altitudes_m": {}, "profiles": {}}
        for i in codes:
            for j in codes:
                if i == j:
                    continue
                h, roc, rod, e, frac = optimal_profile(pt, ac, sp,
                                                       M.loc[i, j] * 1000.0, band)
                doc["vehicles"][tag]["altitudes_m"][f"{i}-{j}"] = round(h, 1)
                doc["vehicles"][tag]["profiles"][f"{i}-{j}"] = dict(
                    cruise_alt_m=round(h, 1), roc_ms=round(roc, 2),
                    rod_ms=round(rod, 2), kwh=round(e / 3.6e6, 3),
                    cruise_share=round(frac, 3))
    with open(jpath, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"  -> {jpath}")

    legs = sorted({M.loc[i, j] for i in codes for j in codes if i != j})
    fl = [sp.fl_base_m + k * sp.fl_step_m for k in range(sp.n_fl)]
    emit_tex(netname, legs, fl)


def emit_tex(netname, legs, fl):
    lvl = "\n".join(
        f"  \\draw[gray!55, dashed] (axis cs:0,{h:.0f}) -- (axis cs:155,{h:.0f});\n"
        f"  \\node[font=\\scriptsize, text=gray!50!black, anchor=west] "
        f"at (axis cs:142,{h:.0f}) {{FL{k}}};"
        for k, h in enumerate(fl))
    marks = " ".join(f"({d:.1f},150)" for d in legs)
    tex = f"""% Optimal cruise altitude per leg length -- {netname}
% GENERATED by research/figures/make_altitude_matrix.py
% data_alt/{netname}_curve.dat : 0 dist_km | 1 optimal alt Joby | 2 optimal alt Aurora
\\documentclass[tikz,border=8pt]{{standalone}}
\\usepackage{{lmodern}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.18}}
\\usetikzlibrary{{calc}}
\\begin{{document}}
\\begin{{tikzpicture}}
\\begin{{axis}}[
  width=11.5cm, height=6.6cm,
  title={{Energy-optimal cruise altitude per leg --- {netname.upper()}}},
  title style={{font=\\small\\bfseries}},
  xlabel={{leg length [km]}}, ylabel={{optimal cruise altitude [m AGL]}},
  xmin=0, xmax=155, ymin=100, ymax=1550,
  tick label style={{font=\\footnotesize}}, xlabel style={{font=\\footnotesize}},
  ylabel style={{font=\\footnotesize}}, grid=both, grid style={{gray!18}},
  legend style={{font=\\scriptsize, draw=none, at={{(0.98,0.04)}}, anchor=south east}},
]
{lvl}
  \\addplot[teal!65!black, very thick] table[x index=0,y index=1] {{data_alt/{netname}_curve.dat}};
  \\addlegendentry{{Joby build (2403\\,kg, L/D 16.9)}}
  \\addplot[orange!85!black, very thick, dashed] table[x index=0,y index=2] {{data_alt/{netname}_curve.dat}};
  \\addlegendentry{{Aurora baseline (3175\\,kg, L/D 9.5)}}
  \\addplot[only marks, mark=|, mark size=3pt, red!70!black] coordinates {{{marks}}};
  \\addlegendentry{{actual {netname.upper()} O--D legs}}
\\end{{axis}}
\\node[font=\\scriptsize, anchor=north, align=center, text width=11cm]
  at ($(current axis.south)+(0,-0.95cm)$)
  {{The optimum is a property of the PAIR, not the network. It rises with leg
   length because the climb is a fixed cost and the thinner air pays back in
   proportion to cruise distance --- and it rises sooner for the draggier,
   heavier vehicle, which has more to gain per kilometre of cruise.}};
\\end{{tikzpicture}}
\\end{{document}}
"""
    with open(os.path.join(OUT, f"fig_alt_matrix_{netname}.tex"), "w") as f:
        f.write(tex)
    print(f"  -> {OUT}/fig_alt_matrix_{netname}.tex")


if __name__ == "__main__":
    main()
