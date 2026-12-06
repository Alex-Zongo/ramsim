"""Fig. 5 for the revised paper: the two airspace designs as flown in the
scenario (terminal procedure on; RAMSIM_BATTERY_SCALE, e.g. 1.30 for the
next-generation battery). Only pairs that receive demand are drawn.

(a) point-to-point: feasible two-way links solid, one-way pairs dashed.
(b) structured routes: route segments that carry at least one feasible pair
    bold (trunk thicker), segments that carry none faint.
Feasibility is the paper's rule: measured leg energy + reserve <= 90% SoC.

    RAMSIM_TERMINAL_PROC=1 RAMSIM_BATTERY_SCALE=1.30 \
      uv run python research/figures/make_tikz_network_scenario.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
TIKZ = os.environ.get("RAMSIM_TIKZ") or os.path.join(ROOT, "docs", "proc", "tikz")
DATA = os.path.join(TIKZ, "data_netsc")
LABEL_POS = {"MBT": "anchor=north east, xshift=-2pt, yshift=-1pt",
             "MQY": "anchor=south east, xshift=3pt, yshift=2pt",
             "THA": "anchor=north, yshift=-3pt", "SYI": "anchor=east, xshift=-3pt",
             "VXV": "anchor=north, yshift=-3pt", "SOT": "anchor=north west, xshift=1pt, yshift=-2pt",
             "RZR": "anchor=west, xshift=3pt", "CHA": "anchor=east, xshift=-3pt",
             "HCH": "anchor=south, yshift=2pt", "STNES": "anchor=north west, xshift=1pt"}


def feasible(net):
    from ramsim.network_sim import load_leg_energy
    t = load_leg_energy(net)
    r, e = t["reserve_soc"], t["soc"]
    return {k for k, v in e.items() if v + r <= 0.90}, r


def main(net_p2p="tn_vhatt", net_str=None):
    from ramsim.networks import load_network
    net_str = net_str or os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed")
    os.makedirs(DATA, exist_ok=True)
    P = load_network(net_p2p)
    S = load_network(net_str)
    okP, res = feasible(P)
    okS, _ = feasible(S)
    norm = lambda k: tuple(k) if isinstance(k, tuple) else tuple(k.split("-"))
    okP = {norm(k) for k in okP}
    okS = {norm(k) for k in okS}
    two = {frozenset(p) for p in okP if (p[1], p[0]) in okP}
    one = [p for p in okP if (p[1], p[0]) not in okP]

    def pt(net, c):
        la, lo = net.point(c)
        return lo, la

    with open(os.path.join(DATA, "p2p_two.dat"), "w") as f:
        for s in sorted(two, key=sorted):
            a, b = sorted(s)
            f.write("%.6f %.6f\n%.6f %.6f\n\n" % (*pt(P, a), *pt(P, b)))
    with open(os.path.join(DATA, "p2p_one.dat"), "w") as f:
        for a, b in sorted(one):
            f.write("%.6f %.6f\n%.6f %.6f\n\n" % (*pt(P, a), *pt(P, b)))
    # structured: which segments carry a feasible pair
    used = set()
    for a, b in okS:
        r = S.path_for(a, b)
        if r is None:
            continue
        wps = r[0]
        for u, v in zip(wps[:-1], wps[1:]):
            used.add(frozenset((u, v)))
    hi = max((r.cruise_alt_m or 0) for r in S.routes)
    segs = {"used_trunk": [], "used_local": [], "unused": []}
    for r in S.routes:
        for u, v in zip(r.waypoints[:-1], r.waypoints[1:]):
            k = ("unused" if frozenset((u, v)) not in used else
                 "used_trunk" if (r.cruise_alt_m or 0) >= hi else "used_local")
            segs[k].append((u, v))
    for k, lst in segs.items():
        with open(os.path.join(DATA, f"str_{k}.dat"), "w") as f:
            for u, v in lst:
                f.write("%.6f %.6f\n%.6f %.6f\n\n" % (*pt(S, u), *pt(S, v)))
    with open(os.path.join(DATA, "vertiports.dat"), "w") as f:
        for c in P.codes:
            f.write("%.6f %.6f\n" % pt(P, c))
    with open(os.path.join(DATA, "fixes.dat"), "w") as f:
        for k, fx in S.fixes.items():
            if any(k in r.waypoints for r in S.routes):
                f.write("%.6f %.6f\n" % (fx.lon, fx.lat))
    lab = []
    for c in P.codes:
        lo, la = pt(P, c)
        lab.append(r"\node[font=\tiny\bfseries, %s] at (axis cs:%.5f,%.5f) {%s};"
                   % (LABEL_POS.get(c, "anchor=south, yshift=2pt"), lo, la, c))
    open(os.path.join(DATA, "vlabels.tex"), "w").write("\n".join(lab) + "\n")
    flab = []
    for k, fx in S.fixes.items():
        if any(k in r.waypoints for r in S.routes):
            flab.append(r"\node[font=\tiny, text=blue!45!black, %s] at (axis cs:%.5f,%.5f) {%s};"
                        % (LABEL_POS.get(k, "anchor=north, yshift=-2pt"), fx.lon, fx.lat, k))
    open(os.path.join(DATA, "flabels.tex"), "w").write("\n".join(flab) + "\n")

    nP, nS = len(okP), len(okS)
    twoS = {frozenset(p) for p in okS if (p[1], p[0]) in okS}
    tex = (TEX.replace("@NP@", str(nP)).replace("@LP@", str(len(two)))
              .replace("@OP@", str(len(one))).replace("@NS@", str(nS))
              .replace("@LS@", str(len(twoS)))
              .replace("@OS@", str(sum(1 for p in okS if (p[1], p[0]) not in okS))))
    sfx = "" if net_str == "tn_vhatt_routed" else "_" + net_str.replace("tn_vhatt_routed_", "")
    tex = tex.replace("data_netsc/", f"data_netsc{sfx}/")
    if sfx:
        import shutil
        shutil.rmtree(DATA + sfx, ignore_errors=True)
        shutil.copytree(DATA, DATA + sfx)
    open(os.path.join(TIKZ, f"fig_net_scenario{sfx}.tex"), "w").write(tex)
    print(f"P2P: {nP} ordered pairs, {len(two)} two-way links, one-way {sorted(one)}")
    print(f"structured ({net_str}): {nS} ordered pairs, {len(twoS)} two-way links; "
          f"{len(segs['unused'])} unused segments; reserve {100*res:.1f}%")


TEX = r"""% Airspace designs as flown in the scenario -- generated by research/figures/make_tikz_network_scenario.py
\documentclass[border=3pt]{standalone}
\usepackage{pgfplots}
\usepackage{times}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.3cm},
  width=7.6cm, height=5.4cm, xmin=-87.0, xmax=-81.8, ymin=34.85, ymax=36.75,
  xlabel={longitude [$^\circ$]}, ylabel={latitude [$^\circ$]},
  tick label style={font=\footnotesize}, label style={font=\footnotesize},
  title style={font=\small\bfseries, align=center}, grid=major, grid style={gray!15}]
\nextgroupplot[title={(a) Point-to-point\\{\mdseries\footnotesize @LP@ two-way links, @OP@ one-way (@NP@ ordered pairs)}}]
  \addplot[black!65, semithick] table[x index=0, y index=1] {data_netsc/p2p_two.dat};
  \addplot[black!65, semithick, dashed] table[x index=0, y index=1] {data_netsc/p2p_one.dat};
  \addplot[only marks, mark=*, mark size=1.9pt, teal!60!black] table[x index=0, y index=1] {data_netsc/vertiports.dat};
  \input{data_netsc/vlabels.tex}
\nextgroupplot[title={(b) Structured routes\\{\mdseries\footnotesize @LS@ two-way links, @OS@ one-way (@NS@ ordered pairs)}}]
  \addplot[black!25, thin, densely dashed] table[x index=0, y index=1] {data_netsc/str_unused.dat};
  \addplot[blue!45!black, thick] table[x index=0, y index=1] {data_netsc/str_used_local.dat};
  \addplot[blue!45!black, ultra thick] table[x index=0, y index=1] {data_netsc/str_used_trunk.dat};
  \addplot[only marks, mark=triangle*, mark size=2.2pt, white, draw=blue!45!black] table[x index=0, y index=1] {data_netsc/fixes.dat};
  \addplot[only marks, mark=*, mark size=1.9pt, teal!60!black] table[x index=0, y index=1] {data_netsc/vertiports.dat};
  \input{data_netsc/vlabels.tex}
  \input{data_netsc/flabels.tex}
\end{groupplot}
\end{tikzpicture}
\end{document}
"""

if __name__ == "__main__":
    main()
