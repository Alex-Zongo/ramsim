"""
make_tikz_ablation.py
=====================
The energy-aware ablation (research/sweeps/energy_ablation.py) as a pgfplots
figure: what each energy-aware decision changes, paired by seed.

Writes `docs/tikz/data_ablation/{seq,tac}.dat` and
`docs/tikz/fig_energy_ablation.tex`, a standalone document that reads them.

  row 1  first-come arrival sequencing instead of by endurance  (blind_seq - aware)
  row 2  tactical resolutions flown without the energy gate      (blind_tac - aware)

Each bar is the mean over seeds of the per-seed difference (every arm flies the
same schedule for a given seed); error bars are +-1 standard deviation of that
difference. Both rows share their y-scales, so a flat second row reads as what
it is: the gate changes nothing measurable.

USAGE
    python research/sweeps/energy_ablation.py --jobs 4     # the data
    python research/figures/make_tikz_ablation.py
    cd docs/tikz && pdflatex -interaction=nonstopmode fig_energy_ablation.tex
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(os.environ.get("RAMSIM_OUT") or os.path.join(ROOT, "research", "sweeps", "out"), "energy_ablation.csv")
TIKZ = os.environ.get("RAMSIM_TIKZ") or os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(TIKZ, "data_ablation")

METRICS = [("n_hold_exhausted", "hold"), ("pct_arr_below_reserve", "below"),
           ("served_pct", "served")]
KEY = ["config", "rate", "seed"]


def diffs(d, arm):
    a = d[d.arm == "aware"].set_index(KEY)
    b = d[d.arm == arm].set_index(KEY)
    out = {}
    for col, _ in METRICS:
        g = (b[col] - a[col]).groupby(level=[0, 1])
        out[col] = g.mean(), g.std(ddof=0)
    return out


def write(name, dd, rates):
    os.makedirs(DATA, exist_ok=True)
    head = ["idx", "rate"]
    for _, short in METRICS:
        for cfg in ("d", "r"):
            head += [f"{cfg}_{short}", f"{cfg}_{short}_sd"]
    path = os.path.join(DATA, name)
    with open(path, "w") as f:
        f.write("# " + "  ".join(head) + "\n")
        f.write("# d = point-to-point (direct), r = structured routes; "
                "per-seed difference from the energy-aware arm, mean and sd\n")
        for i, rate in enumerate(rates):
            row = [i, rate]
            for col, _ in METRICS:
                m, s = dd[col]
                for cfg in ("direct", "routed"):
                    row += [m[(cfg, rate)], s[(cfg, rate)]]
            f.write(" ".join(f"{v:.4g}" for v in row) + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


TEX = r"""%% Energy-aware ablation: what each energy-aware decision changes, paired by seed.
%% Standalone: pdflatex fig_energy_ablation.tex   (reads data_ablation/*.dat)
%% columns: 0 idx | 1 rate | then per metric (hold, below, served):
%%          direct mean, direct sd, routed mean, routed sd
\documentclass[tikz,border=8pt]{standalone}
\usepackage{newtxtext,newtxmath}  % Times, to match the AIAA template
\newif\ifincaption\incaptionfalse  % \incaptiontrue draws the preview caption; the paper uses \caption
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 2, horizontal sep=1.6cm, vertical sep=1.5cm},
  width=5.6cm, height=4.6cm,
  ybar, /pgf/bar width=6pt,
  xtick={0,1,2}, xticklabels={@XTL@},
  enlarge x limits=0.25,
  tick label style={font=\scriptsize}, label style={font=\footnotesize},
  title style={font=\small\bfseries},
  ymajorgrids, grid style={gray!18},
  error bars/y dir=both, error bars/y explicit,
  error bars/error bar style={black!70},
  legend style={font=\scriptsize, draw=none, fill=white, fill opacity=0.85,
                text opacity=1, at={(0.03,0.97)}, anchor=north west},
]
% ---- row 1: first-come sequencing --------------------------------------------
\nextgroupplot[title={(a) Holds run to reserve}, ylabel={FCFL $-$ endurance [per run]},
  ymin=@HMIN@, ymax=@HMAX@]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=2, y error index=3] {data_ablation/seq.dat};
  \addlegendentry{Point-to-point}
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=4, y error index=5] {data_ablation/seq.dat};
  \addlegendentry{Structured routes}
\nextgroupplot[title={(b) Arrivals below reserve}, ylabel={difference [pp]}, ymin=@BMIN@, ymax=@BMAX@]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=6, y error index=7] {data_ablation/seq.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=8, y error index=9] {data_ablation/seq.dat};
\nextgroupplot[title={(c) Demand served}, ylabel={difference [pp]}, ymin=@SMIN@, ymax=@SMAX@]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=10, y error index=11] {data_ablation/seq.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=12, y error index=13] {data_ablation/seq.dat};
% ---- row 2: no tactical energy gate ------------------------------------------
\nextgroupplot[title={(d) Holds run to reserve}, ylabel={no check $-$ check [per run]},
  ymin=@HMIN@, ymax=@HMAX@, xlabel={offered demand [flights h$^{-1}$]}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=2, y error index=3] {data_ablation/tac.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=4, y error index=5] {data_ablation/tac.dat};
\nextgroupplot[title={(e) Arrivals below reserve}, ylabel={difference [pp]}, ymin=@BMIN@, ymax=@BMAX@,
  xlabel={offered demand [flights h$^{-1}$]}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=6, y error index=7] {data_ablation/tac.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=8, y error index=9] {data_ablation/tac.dat};
\nextgroupplot[title={(f) Demand served}, ylabel={difference [pp]}, ymin=@SMIN@, ymax=@SMAX@,
  xlabel={offered demand [flights h$^{-1}$]}]
  \addplot[fill=orange!40, draw=orange!70!black] table[x index=0, y index=10, y error index=11] {data_ablation/tac.dat};
  \addplot[fill=blue!35, draw=blue!60!black] table[x index=0, y index=12, y error index=13] {data_ablation/tac.dat};
\end{groupplot}
\node[anchor=south, rotate=90, font=\small\bfseries] at ([xshift=-1.25cm]group c1r1.west)
  {FCFL sequencing};
\node[anchor=south, rotate=90, font=\small\bfseries] at ([xshift=-1.25cm]group c1r2.west)
  {no maneuver reserve check};
\ifincaption
\node[anchor=north, font=\scriptsize\itshape, text width=16.5cm, align=justify]
  at ([yshift=-1.2cm]group c2r2.south) {Tennessee network, RBS slot scheduling with
  right-of-way MVP, 6\,h, @NSEED@ seeds. Each arm flies the same schedule for a given seed;
  bars are the mean per-seed difference from the energy-aware default, error bars
  $\pm1$ standard deviation of that difference. \textbf{Under FCFL sequencing, @SEQMAX@
  more holds run down to the reserve at @SEQWHERE@ than under endurance ordering, and at
  most @SEQREST@ elsewhere; endurance ordering serves up to @SEQSRV@ less demand. Removing the
  maneuver reserve check changes @CHECKRUNS@,} because maneuvering adds only @MANOEUVRE@ to a
  flight's energy.};
\fi
\end{tikzpicture}
\end{document}
"""


def main():
    d = pd.read_csv(CSV)
    rates = sorted(d.rate.unique())
    seq, tac = diffs(d, "blind_seq"), diffs(d, "blind_tac")
    print("data:")
    write("seq.dat", seq, rates)
    write("tac.dat", tac, rates)

    def lim(col, pad, floor=None):
        lo = min((m - s).min() for m, s in (seq[col], tac[col]))
        hi = max((m + s).max() for m, s in (seq[col], tac[col]))
        lo = min(lo, 0.0) - pad
        return (lo if floor is None else min(lo, floor)), hi + 2.2 * pad

    hmin, hmax = lim("n_hold_exhausted", 5.0)
    bmin, bmax = lim("pct_arr_below_reserve", 0.6)
    smin, smax = lim("served_pct", 0.4)

    # caption numbers, from the same data
    aw = d[d.arm == "aware"].groupby(["config", "rate"]).n_hold_exhausted.mean()
    bs = d[d.arm == "blind_seq"].groupby(["config", "rate"]).n_hold_exhausted.mean()
    rel = (bs / aw - 1.0) * 100.0
    srv = seq["served_pct"][0]
    man = (d.manoeuvre_wh / (d.mean_energy_kwh * 1000.0)).mean() * 100.0
    seq_rel = f"{rel.min():.0f}--{rel.max():.0f}\\%"
    dh = (bs - aw)
    top = dh.idxmax()
    seq_max = f"{dh.max():.1f} per run"
    seq_where = (f"{top[1]:g} flights/h "
                 + ("point-to-point" if top[0] == "direct" else "on structured routes"))
    seq_rest = f"{dh.drop(top).abs().max():.1f}"
    seq_srv = f"{max(float(srv.max()), 0.0):.1f} percentage points"   # srv: mean over (design, rate)
    nseed = d.seed.nunique()
    nseed_word = {3: "three", 10: "ten"}.get(nseed, str(nseed))
    # runs in which removing the check changes an outcome (served, holds run to
    # reserve, below-reserve arrivals), paired by seed
    k = ["config", "rate", "seed"]
    oc = ["n_done", "n_hold_exhausted", "pct_arr_below_reserve"]
    A = d[d.arm == "aware"].set_index(k)[oc]
    T = d[d.arm == "blind_tac"].set_index(k)[oc]
    nch = int(((T - A).abs() > 1e-9).any(axis=1).sum())
    check_runs = ("no outcome" if nch == 0 else
                  f"an outcome in only {nch} of {len(A)} paired runs")

    tex = TEX
    for k, v in {"@XTL@": ",".join(f"{r:g}" for r in rates),
                 "@HMIN@": f"{hmin:.0f}", "@HMAX@": f"{hmax:.0f}",
                 "@BMIN@": f"{bmin:.1f}", "@BMAX@": f"{bmax:.1f}",
                 "@SMIN@": f"{smin:.1f}", "@SMAX@": f"{smax:.1f}",
                 "@SEQREL@": seq_rel, "@SEQSRV@": seq_srv, "@SEQMAX@": seq_max,
                 "@SEQWHERE@": seq_where, "@SEQREST@": seq_rest,
                 "@MANOEUVRE@": f"{man:.2f}\\%", "@NSEED@": nseed_word,
                 "@CHECKRUNS@": check_runs}.items():
        tex = tex.replace(k, v)
    p = os.path.join(TIKZ, "fig_energy_ablation.tex")
    with open(p, "w") as f:
        f.write(tex)
    print("source:\n  wrote", os.path.relpath(p, ROOT))
    print(f"\n  extra holds run to reserve under first-come: {seq_rel}; served cost {seq_srv}; "
          f"manoeuvre share {man:.3f}%")
    print("\ncompile:  cd docs/tikz && pdflatex -interaction=nonstopmode fig_energy_ablation.tex")


def table_t2(d, path=None):
    """Table T2: the ablation in numbers, per configuration and rate.

    Sequencing columns: holds run to reserve under each ordering and the
    paired differences FCFL - endurance. Check columns: what removing the
    maneuver reserve check does to holds run to reserve and to below-reserve
    arrivals (paired differences). The count of resolutions the check refuses
    is NOT reported: in these runs every refusal fell in the lift-off segment,
    where the check prices the rest of the leg at near-zero airspeed (see
    docs/PAPER_SCITECH_RESULTS.md, open points), so the count is an artifact."""
    path = path or os.path.join(os.environ.get("RAMSIM_TABLES") or os.path.join(ROOT, "docs", "tables"), "tab_t2_ablation.tex")
    k = ["config", "rate", "seed"]
    A = d[d.arm == "aware"].set_index(k)
    S = d[d.arm == "blind_seq"].set_index(k)
    T = d[d.arm == "blind_tac"].set_index(k)
    rows = []
    for cfg, lab in (("direct", "Point-to-point"), ("routed", "Structured routes")):
        for i, rate in enumerate(sorted(d.rate.unique())):
            ix = (cfg, rate)
            g = lambda x: x.xs(ix, level=[0, 1])
            rows.append(
                f"{lab if i == 0 else ''} & {rate:g} & "
                f"{g(A.n_hold_exhausted).mean():.0f} & {g(S.n_hold_exhausted).mean():.0f} & "
                f"{g(S.n_hold_exhausted - A.n_hold_exhausted).mean():+.1f} & "
                f"{g(S.pct_arr_below_reserve - A.pct_arr_below_reserve).mean():+.1f} & "
                f"{g(S.served_pct - A.served_pct).mean():+.1f} & "
                f"{g(T.n_hold_exhausted - A.n_hold_exhausted).mean():+.1f} & "
                f"{g(T.pct_arr_below_reserve - A.pct_arr_below_reserve).mean():+.1f} \\\\")
        rows = [r.replace("& -0.0 ", "& 0.0 ").replace("& +0.0 ", "& 0.0 ")
                .replace("& -", "& $-$") for r in rows]
        if cfg == "direct":
            rows.append(r"\addlinespace")
    L = [r"% Table T2 -- generated by research/figures/make_tikz_ablation.py; do not edit by hand.",
         f"% Means of {d.seed.nunique()} seeds; differences are paired by seed (same schedule in every arm).",
         r"\begin{tabular}{l r rrr rr rr}", r"\toprule",
         r" & & \multicolumn{5}{c}{Arrival sequencing} & \multicolumn{2}{c}{Maneuver reserve check} \\",
         r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}",
         r" & & \multicolumn{2}{c}{Holds run to reserve} & \multicolumn{3}{c}{FCFL $-$ endurance} "
         r"& \multicolumn{2}{c}{No check $-$ check} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
         r"Airspace design & Rate [h$^{-1}$] & Endur. & FCFL & Holds & Below res. [pp] & Served [pp] "
         r"& Holds & Below res. [pp] \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    print("  wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
    table_t2(pd.read_csv(CSV))
