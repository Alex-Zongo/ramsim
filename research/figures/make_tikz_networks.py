"""
make_tikz_networks.py
=====================
Network and operational-structure figures as pgfplots sources.

Writes `docs/tikz/data_net/*.dat` and `docs/tikz/fig_net_*.tex`. Each `.tex`
is standalone and reads the tables beside it, so layout, labels and colours
are editable in LaTeX without re-running anything.

  fig_net_tn.tex / fig_net_nyc.tex        plan view of each network, routed
                                          against its direct counterfactual
  fig_net_tn_ops.tex / fig_net_nyc_ops.tex  the operational structure of each:
                                          vertical band, flight levels per
                                          tier, holding stack, corridor
                                          cross-section, separation minima

The two networks get separate operational figures because their structures
are not comparable: New York is one cruise level inside a Special Flight
Rules Area and separates laterally; Tennessee has two tiers inside a Victor
airway band and separates vertically as well.

USAGE
    python research/figures/make_tikz_networks.py
    cd docs/tikz && pdflatex -interaction=nonstopmode fig_net_tn.tex
"""
from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ramsim.networks import load_network                     # noqa: E402

TIKZ = os.environ.get("RAMSIM_TIKZ") or os.path.join(ROOT, "docs", "tikz")
PROC = os.environ.get("RAMSIM_TERMINAL_PROC", "1").strip().lower() not in ("0", "false", "off", "no")  # procedure on unless =0
DATA = os.path.join(TIKZ, "data_net")


def w(name, header, rows, comments=None):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    with open(path, "w") as f:
        f.write("# " + header + "\n")
        for i, r in enumerate(rows):
            line = " ".join(f"{v:.6g}" if isinstance(v, (int, float)) else str(v)
                            for v in r)
            if comments is not None:
                line += f"  % {comments[i]}"
            f.write(line + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


def plan(netname):
    """Vertiports, fixes and route polylines in lon/lat."""
    net = load_network(netname)
    w(f"{netname}_vertiports.dat", "lon  lat",
      [(net.point(c)[1], net.point(c)[0]) for c in net.codes],
      comments=list(net.codes))
    if net.fixes:
        w(f"{netname}_fixes.dat", "lon  lat",
          [(f.lon, f.lat) for f in net.fixes.values()],
          comments=list(net.fixes))
    # one block per route, blank-line separated so pgfplots breaks the line
    path = os.path.join(DATA, f"{netname}_routes.dat")
    with open(path, "w") as fh:
        fh.write("# lon lat, blank line between routes\n")
        for r in net.routes:
            fh.write(f"% {r.name}  {r.cruise_alt_m:.0f} m  "
                     f"{r.cruise_speed_kt:.0f} kt\n")
            for wp in r.waypoints:
                la, lo = net.point(wp)
                fh.write(f"{lo:.6f} {la:.6f}\n")
            fh.write("\n")
    print("  wrote", os.path.relpath(path, ROOT))
    # trunk vs local, so the .tex can weight them
    path = os.path.join(DATA, f"{netname}_routes_trunk.dat")
    hi = max((r.cruise_alt_m or 0) for r in net.routes) if net.routes else 0
    with open(path, "w") as fh:
        fh.write("# lon lat, routes on the HIGH tier only\n")
        for r in net.routes:
            if (r.cruise_alt_m or 0) < hi or hi == 0:
                continue
            for wp in r.waypoints:
                la, lo = net.point(wp)
                fh.write(f"{lo:.6f} {la:.6f}\n")
            fh.write("\n")
    print("  wrote", os.path.relpath(path, ROOT))
    # labels as an includable snippet, so the .tex can place them without the
    # generator guessing at font or offset
    # Labels as an includable snippet, so the .tex can restyle them without
    # the generator guessing. Fix labels alternate above/below and left/right:
    # the Manhattan fixes sit within about 2 km of one another, and a single
    # anchor stacks six labels on top of each other.
    ANCH = ["anchor=north, yshift=-2pt", "anchor=south, yshift=2pt",
            "anchor=east, xshift=-2pt", "anchor=west, xshift=2pt"]
    # Hand placements for the paper network, checked on the rendered figure
    # (2026-12-01): the default anchors put MBT under the MQY marker and VXV,
    # SOT and SYI on route lines.
    LABEL_POS = {"MBT": "anchor=north east, xshift=-2pt, yshift=-1pt",
                 "MQY": "anchor=south east, xshift=3pt, yshift=2pt",
                 "THA": "anchor=north, yshift=-3pt",
                 "SYI": "anchor=east, xshift=-3pt",
                 "VXV": "anchor=north, yshift=-3pt",
                 "SOT": "anchor=north west, xshift=1pt, yshift=-2pt",
                 "RZR": "anchor=west, xshift=3pt",
                 "CHA": "anchor=east, xshift=-3pt"
                 } if netname.startswith("tn_vhatt") else {}
    for what, items, base in (
            ("vertiports", [(c, net.point(c)[1], net.point(c)[0]) for c in net.codes],
             r"font=\tiny\bfseries"),
            ("fixes", [(k, f.lon, f.lat) for k, f in net.fixes.items()],
             r"font=\tiny, text=blue!45!black")):
        if not items:
            continue
        path = os.path.join(DATA, f"{netname}_{what}_labels.tex")
        with open(path, "w") as fh:
            fh.write(f"% {what} labels for {netname}; \\input from the figure\n")
            for i, (nm, lo, la) in enumerate(sorted(items, key=lambda t: (t[2], t[1]))):
                anch = (ANCH[i % len(ANCH)] if what == "fixes"
                        else "anchor=south, yshift=2pt")
                anch = LABEL_POS.get(nm, anch)
                fh.write(f"\\node[{base}, {anch}] at (axis cs:{lo:.5f},{la:.5f}) "
                         f"{{{nm}}};\n")
        print("  wrote", os.path.relpath(path, ROOT))

    # the direct counterfactual: O-D pairs as straight lines. For the paper
    # network only the pairs schedulable point-to-point (the ones that receive
    # demand, Section IV.A) are drawn; drawing all 45 suggested every pair is
    # flown (fixed 2026-12-01).
    path = os.path.join(DATA, f"{netname}_direct.dat")
    keep = None
    if netname == "tn_vhatt_routed":
        from ramsim.network_sim import od_link_status
        ok_pairs = od_link_status(1e9, net=load_network("tn_vhatt"), routed=False)[0]
        keep = {frozenset((a, b)) for a, b, _ in ok_pairs}
    with open(path, "w") as fh:
        fh.write("# lon lat, straight O-D lines (the direct network"
                 + (", schedulable pairs only" if keep else "") + ")\n")
        codes = net.codes
        for i, a in enumerate(codes):
            for b in codes[i + 1:]:
                if keep is not None and frozenset((a, b)) not in keep:
                    continue
                la1, lo1 = net.point(a)
                la2, lo2 = net.point(b)
                fh.write(f"{lo1:.6f} {la1:.6f}\n{lo2:.6f} {la2:.6f}\n\n")
    print("  wrote", os.path.relpath(path, ROOT))
    return net


def ops(netname):
    """The vertical structure, as levels and bands."""
    net = load_network(netname)
    a = net.airspace
    tiers = sorted({r.cruise_alt_m for r in net.routes if r.cruise_alt_m})
    rows, lab = [], []
    for ti, base in enumerate(tiers):
        n = sum(1 for r in net.routes if r.cruise_alt_m == base)
        for k in range(a.n_fl):
            rows.append((ti, base + k * a.fl_step_m, k))
            lab.append(f"tier {base:.0f} m, level {k} ({n} routes)")
    if rows:
        w(f"{netname}_levels.dat", "tier_idx  altitude_m  level_idx", rows, lab)
    holds = [(0, a.hold_alt_agl_m + k * a.hold_layer_m)
             for k in range(max(a.tma_capacity, 1))]
    w(f"{netname}_hold.dat", "idx  altitude_m", holds,
      [f"holding level {k}" for k in range(len(holds))])
    c = net.corridor
    w(f"{netname}_band.dat",
      "band_lo  band_hi  fl_step  half_width_m  track_sep_m  sep_lateral_ft",
      [(a.alt_band_m[0], a.alt_band_m[1], a.fl_step_m,
        c.half_width_m if c else 0.0, c.track_separation_m if c else 0.0,
        (c.track_separation_m / 0.3048) if c else 0.0)],
      ["usable band, level spacing, corridor"])
    return net, a, tiers



def inline_data(body: str) -> str:
    """Write every data_net/*.dat table and *_labels.tex \\input straight into
    the figure, so the .tex is self-contained and editable in a TikZ editor.
    Each polyline segment (blank-line separated in the .dat) becomes its own
    \\addplot ... coordinates {...}; comments in the .dat are kept."""
    import re

    def segs(path):
        out, cur = [], []
        for ln in open(path):
            txt, _, com = ln.partition("%")
            txt = txt.strip()
            if ln.lstrip().startswith("#"):
                continue
            if not txt:
                if cur:
                    out.append(cur); cur = []
                continue
            x, y = txt.split()[:2]
            cur.append((float(x), float(y), com.strip()))
        if cur:
            out.append(cur)
        return out

    def plot(m):
        style, name = m.group(1), m.group(2)
        lines = []
        for seg in segs(os.path.join(TIKZ, "data_net", name)):
            pts = " ".join(f"({x:.7g},{y:.7g})" for x, y, _ in seg)
            com = ", ".join(c for *_, c in seg if c)
            lines.append(f"\\addplot[{style}, forget plot] coordinates {{{pts}}};"
                         + (f"  % {com}" if com else ""))
        return "\n  ".join(lines)

    body = re.sub(r"\\addplot\[(.*?)\]\s*table\[x index=0, y index=1\]\s*"
                  r"\{data_net/([^}]+\.dat)\};", plot, body, flags=re.S)

    def inp(m):
        txt = open(os.path.join(TIKZ, "data_net", m.group(1))).read()
        return "\n  ".join(l for l in txt.splitlines() if l.strip() and not l.startswith("%"))

    body = re.sub(r"\\input\{data_net/([^}]+\.tex)\}", inp, body)
    body = body.replace("(reads data_net/*.dat)", "(self-contained: data written inline)")
    return body

TEX_PLAN = r"""%% @TITLE@
%% Standalone: pdflatex @FNAME@   (reads data_net/*.dat)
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
  group style={group size=2 by 1, horizontal sep=1.7cm},
  width=@W@cm, height=@H@cm,
  xlabel={longitude [$^\circ$]}, ylabel={latitude [$^\circ$]},
  tick label style={font=\scriptsize}, xlabel style={font=\footnotesize},
  ylabel style={font=\footnotesize}, title style={font=\small\bfseries, align=center},
  grid=both, grid style={gray!15},
  enlarge x limits=0.10, enlarge y limits=0.12,
]
% ---- direct ----------------------------------------------------------------
\nextgroupplot[title={@LT@}]
  \addplot[black!60, semithick] table[x index=0, y index=1] {data_net/@N@_direct.dat};
  \addplot[only marks, mark=*, mark size=1.9pt, teal!60!black]
    table[x index=0, y index=1] {data_net/@N@_vertiports.dat};
  \input{data_net/@N@_vertiports_labels.tex}
% ---- routed ----------------------------------------------------------------
\nextgroupplot[title={@RT@}]
  \addplot[blue!45!black, thick] table[x index=0, y index=1] {data_net/@N@_routes.dat};
  @TRUNK@
  \addplot[only marks, mark=triangle*, mark size=2.2pt, white, draw=blue!45!black]
    table[x index=0, y index=1] {data_net/@N@_fixes.dat};
  \addplot[only marks, mark=*, mark size=1.9pt, teal!60!black]
    table[x index=0, y index=1] {data_net/@N@_vertiports.dat};
  \input{data_net/@N@_vertiports_labels.tex}
  \input{data_net/@N@_fixes_labels.tex}
\end{groupplot}
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=@CW@cm, align=center]
  at ([yshift=-1.25cm]$(group c1r1.south)!0.5!(group c2r1.south)$) {@CAP@};
\fi
\end{tikzpicture}
\end{document}
"""


TEX_OPS = r"""%% @TITLE@
%% Standalone: pdflatex @FNAME@   (reads data_net/@N@_levels.dat, _hold.dat, _band.dat)
%% levels.dat: 0 tier index | 1 altitude [m] | 2 level index
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
  width=11.5cm, height=@H@cm,
  ylabel={altitude AGL [m]}, ylabel style={font=\footnotesize},
  title={@TITLE@}, title style={font=\small\bfseries},
  tick label style={font=\footnotesize},
  grid=both, grid style={gray!16},
  xmin=-0.75, xmax=@XMAX@, ymin=0, ymax=@YMAX@,
  xtick=@XTICK@, xticklabels={@XLAB@},
  x tick label style={font=\small},
]
  % usable band
  \addplot[draw=none, fill=blue!7] coordinates
    {(-0.75,@BLO@) (@XMAX@,@BLO@) (@XMAX@,@BHI@) (-0.75,@BHI@)} \closedcycle;
  \node[anchor=west, font=\scriptsize, text=blue!50!black]
    at (axis cs:-0.7,@BTXT@) {usable band @BLO@--@BHI@\,m};
  @EXTRA@
  % holding stack
  \addplot[only marks, mark=-, mark size=11pt, very thick, red!60!black]
    table[x index=0, y index=1] {data_net/@N@_hold.dat};
  \node[anchor=west, font=\scriptsize, text=red!60!black]
    at (axis cs:-0.7,@HTXT@) {holding stack};
  % cruise levels
  \addplot[only marks, mark=-, mark size=16pt, very thick, blue!55!black]
    table[x index=0, y index=1] {data_net/@N@_levels.dat};
\end{axis}
\end{tikzpicture}
\end{document}
"""


def main():
    os.makedirs(TIKZ, exist_ok=True)
    import io
    print("data:")
    for n in ("tn", "nyc", "tn_vhatt_routed"):
        plan(n)
        ops(n)

    print("sources:")
    cfg = {
        "tn": dict(W=7.6, H=5.4, CW=16,
                   TITLE="Tennessee: direct against the published VORTAC structure.",
                   CAP=r"Ten vertiports over 390\,km. The structure is built on four "
                       r"VORTACs that sit between clusters (HCH, VXV, SOT, SYI) plus one "
                       r"design RNAV fix; trunk segments cruise at 1500\,m inside the "
                       r"Victor airway band, local spurs at 450\,m. It adds 19\% to the "
                       r"mean flown distance and costs about 28\% of peak throughput."),
        "nyc": dict(W=7.2, H=5.8, CW=15,
                    TITLE="New York: direct against the published helicopter-route structure.",
                    CAP=r"Seven vertiports, 13--91\,km apart, inside the Special Flight "
                        r"Rules Area. One cruise level at 274\,m leaves no room for "
                        r"vertical separation, so opposing traffic is separated laterally "
                        r"by the uni-directional track pair. The structure adds 26\% to "
                        r"the mean flown distance."),
        # the SciTech paper's network: same routes as tn, ICNS-derived vertiports,
        # two-lane corridors. Numbers from research/sweeps/out/vhatt_sweep.csv
        # (RBS, 3 seeds) and the feasibility count in README.
        "tn_vhatt_routed": dict(
            W=7.6, H=5.4, CW=16, INLINE=True,
            TITLE="Tennessee: point-to-point against the VORTAC-based route structure.",
            LT=(r"(a) Point-to-point network\\{\mdseries\footnotesize Straight paths between the 10 schedulable links}" if PROC else r"(a) Point-to-point network\\{\mdseries\footnotesize Straight paths between the 12 schedulable pairs}"),
            RT=r"(b) Structured route network\\{\mdseries\footnotesize Shared VORTAC and RNAV fixes}",
            CAP=r"Ten vertiports over 390\,km. The structure is built on four "
                r"VORTACs between clusters (HCH, VXV, SOT, SYI) plus one design RNAV "
                r"fix; trunk segments cruise at 1500\,m, local spurs at 450\,m, each "
                r"flown as a two-lane corridor. Structure cuts the feasible ordered "
                + (r"pairs from 21 to 19 of 90." if PROC else r"pairs from 24 to 20 of 90.")),
    }
    for n, c in cfg.items():
        net = load_network(n)
        has_hi = len({r.cruise_alt_m for r in net.routes}) > 1
        trunk = (r"\addplot[blue!45!black, ultra thick] table[x index=0, y index=1] "
                 f"{{data_net/{n}_routes_trunk.dat}};") if has_hi else ""
        body = (TEX_PLAN
                .replace("@TITLE@", c["TITLE"]).replace("@FNAME@", f"fig_net_{n}.tex")
                .replace("@W@", str(c["W"])).replace("@H@", str(c["H"]))
                .replace("@CW@", str(c["CW"])).replace("@CAP@", c["CAP"])
                .replace("@TRUNK@", trunk).replace("@N@", n)
                .replace("@LT@", c.get("LT", "Direct: every pair a straight line"))
                .replace("@RT@", c.get("RT", "Routed: the published structure")))
        if c.get("INLINE"):
            body = inline_data(body)
        p = os.path.join(TIKZ, f"fig_net_{n}.tex")
        open(p, "w").write(body)
        print("  wrote", os.path.relpath(p, ROOT))
    # ---- operational structure, one per network -----------------------------
    opscfg = {
        "tn": dict(H=7.4, XMAX=1.75, XTICK="{0,1}", YMAX=2100,
                   XLAB=r"{local spurs (450\,m): 8 routes},{trunk (1500\,m): 9 routes}",
                   TITLE="Tennessee operational structure: two tiers inside the Victor band",
                   EXTRA=r"""\addplot[black!55, dotted, thick] coordinates {(-0.75,671) (1.75,671)};
  \node[anchor=west, font=\scriptsize, text=black!55] at (axis cs:-0.7,715)
    {2{,}200\,ft Victor airway floor};"""),
        "nyc": dict(H=6.4, XMAX=0.9, XTICK="{0}", YMAX=460,
                    XLAB=r"all 13 routes (274\,m)",
                    TITLE="New York operational structure: one level inside the SFRA",
                    EXTRA=r"""\node[anchor=west, font=\scriptsize, text=black!60, align=left]
    at (axis cs:0.08,370)
    {one cruise level, so no vertical separation:\\opposing traffic is separated
     LATERALLY by the\\uni-directional track pair (609.6\,m apart)};"""),
        "tn_vhatt_routed": dict(
            H=7.4, XMAX=1.75, XTICK="{0,1}", YMAX=2100, INLINE=True,
            XLAB=r"{local spurs (450\,m): 8 routes},{trunk (1500\,m): 9 routes}",
            TITLE="Tennessee: three cruise levels per tier, two-lane corridors",
            EXTRA=r"""\addplot[black!55, dotted, thick] coordinates {(-0.75,671) (1.75,671)};
  \node[anchor=west, font=\scriptsize, text=black!55] at (axis cs:0.25,620)
    {2{,}200\,ft Victor airway floor};
  \node[anchor=west, font=\scriptsize, text=blue!55!black, align=left]
    at (axis cs:0.25,1100) {hemispheric rule: eastbound on\\levels 0 and 2, westbound on 1};"""),
    }
    for n, c in opscfg.items():
        net = load_network(n); a = net.airspace
        body = (TEX_OPS.replace("@TITLE@", c["TITLE"])
                .replace("@FNAME@", f"fig_net_{n}_ops.tex")
                .replace("@N@", n).replace("@H@", str(c["H"]))
                .replace("@XMAX@", str(c["XMAX"])).replace("@YMAX@", str(c["YMAX"]))
                .replace("@XTICK@", c["XTICK"]).replace("@XLAB@", c["XLAB"])
                .replace("@BLO@", f"{a.alt_band_m[0]:.0f}")
                .replace("@BHI@", f"{a.alt_band_m[1]:.0f}")
                .replace("@BTXT@", f"{a.alt_band_m[1]-0.05*c['YMAX']:.0f}")
                .replace("@HTXT@", f"{a.hold_alt_agl_m+0.03*c['YMAX']:.0f}")
                .replace("@EXTRA@", c["EXTRA"]))
        if c.get("INLINE"):
            body = inline_data(body).replace(
                f"(reads data_net/{n}_levels.dat, _hold.dat, _band.dat)",
                "(self-contained: data written inline)").replace(
                "%% levels.dat: 0 tier index | 1 altitude [m] | 2 level index\n", "")
        p2 = os.path.join(TIKZ, f"fig_net_{n}_ops.tex")
        open(p2, "w").write(body)
        print("  wrote", os.path.relpath(p2, ROOT))

    print("\ncompile:  cd docs/tikz && pdflatex -interaction=nonstopmode fig_net_tn.tex")


if __name__ == "__main__":
    main()
