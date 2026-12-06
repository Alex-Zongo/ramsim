"""
Where do the bottlenecks actually sit? Per-vertiport attribution of lost time
and of airspace events.

Answers "is it holding, pad capacity and ground operations, or the delay added
every time we check for an empty destination pad?" by instrumenting a run and
charging every blocked simulated second to a cause, at the vertiport where it
was lost. The causes mirror the sim's own gate precedence in _step():

  DEPARTURE  pad          origin pad still inside its movement + wake cycle
             no-aircraft  finite fleet: no charged airframe parked here
             strategic    destination had no gate slot (the pad check itself)
  TURNAROUND wait-charger all chargers busy
             charge       charging
             board        deboarding + boarding
  ARRIVAL    hold-pad     stacked because the destination pad was busy
             hold-gate    stacked because the destination gates were full

and locating every conflict, resolution and measured intrusion by its nearest
vertiport, so airspace pressure can be read against ground pressure at the same
site. Intrusions are additionally split by the phase the aircraft were in, which
is what separates "holding is dangerous" from "climb-out is dangerous".

    python research/figures/make_bottleneck_figs.py [network] [schedule] [results]
"""
from __future__ import annotations
import collections
import json
import math
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "tikz")
DATA = os.path.join(OUT, "data_bneck")

from ramsim.networks import load_network                       # noqa: E402
from ramsim.build_models import build_joby                     # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, Phase,  # noqa: E402
                                load_agent_schedule, set_operational_altitude)
from ramsim.deconfliction import VertiportCapacityAwareStrategic        # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                # noqa: E402

TITLES = {
    "nyc_tput": "Where the bottleneck is --- NYC, throughput-capped schedule",
    "nyc": "Where the bottleneck is --- NYC, filed schedule",
    "tn": "Where the bottleneck is --- Tennessee, Task 4A filed schedule",
}

GROUND = ["pad", "no-aircraft", "strategic", "wait-charger", "charge", "board"]
AIR = ["hold-pad", "hold-gate"]
CAUSES = GROUND + AIR


def instrumented_run(schedule: str, network: str):
    net = load_network(network)
    m = set_operational_altitude(build_joby("current"))
    with open(schedule) as f:
        codes = {s[k] for a in json.load(f) for s in a["segments"]
                 for k in ("origin", "destination")}
    sched, fleet, _ = load_agent_schedule(
        schedule, code_map={c: c.strip().upper() for c in codes}, model=m, net=net)
    hours = max(t for t, *_ in sched) / 3600.0 + 0.6
    sp = SimParams(dt=4.0, record_tracks=False, fleet_size=fleet)
    sim = NetworkSim(m, sp, seed=1, net=net,
                     strategic=VertiportCapacityAwareStrategic(1.5),
                     dispatcher=AnticipatoryDispatcher())

    tally = collections.defaultdict(collections.Counter)
    orig_step = sim._step

    def step():
        dt = sim.sp.dt
        for f in sim.flights:
            if f.phase is Phase.SCHEDULED and sim.t >= f.dep_time:
                node = sim.nodes.get(f.origin)
                if node is None:
                    continue
                # same precedence the sim applies, so the shares are exclusive
                if not sim.can_depart(node):
                    tally[f.origin]["pad"] += dt
                elif sp.fleet_size is not None and node.available_aircraft <= 0:
                    tally[f.origin]["no-aircraft"] += dt
                elif not sim.strategic.clear(f, sim.t):
                    tally[f.origin]["strategic"] += dt
            elif f.phase is Phase.GROUND:
                st = f.ground_state
                if st == "wait_charger":
                    tally[f.dest]["wait-charger"] += dt
                elif st == "charge":
                    tally[f.dest]["charge"] += dt
                elif st in ("board", "deboard"):
                    tally[f.dest]["board"] += dt
            elif f.phase is Phase.TMA_HOLD:
                node = sim.nodes.get(f.dest)
                if node is None:
                    continue
                key = ("hold-pad" if sim.t < node.pad_free_at else "hold-gate")
                tally[f.dest][key] += dt
        orig_step()

    sim._step = step
    res = sim.run(sched, hours * 3600.0)
    return sim, res, tally


def locate(sim, ev, kinds):
    """Count events of the given kinds against the nearest vertiport."""
    near = collections.Counter()
    if ev.empty:
        return near
    sel = ev[ev.kind.isin(kinds)]
    nodes = [(c, n.x, n.y) for c, n in sim.nodes.items()]
    for _, e in sel.iterrows():
        best = min(nodes, key=lambda n: math.hypot(e.x - n[1], e.y - n[2]))
        near[best[0]] += 1
    return near



# colour family encodes WHO owns the constraint: blue = pad/airframe supply,
# orange = the strategic destination check, green = turnaround, violet = the stack
STYLE = [("pad", "blue!62!black", "pad busy (dep)"),
         ("no-aircraft", "blue!35!white", "no airframe"),
         ("strategic", "orange!85!black", "strategic dest.\\,check"),
         ("wait-charger", "green!30!black", "wait charger"),
         ("charge", "green!55!white", "charging"),
         ("board", "olive!60!white", "board/deboard"),
         ("hold-pad", "violet!70!black", "hold: pad busy"),
         ("hold-gate", "violet!35!white", "hold: gates full")]


def emit_tex(tag, codes, tot, grand, title, note, sep_std):
    """Three panels: per-vertiport attribution, airspace events at the same
    sites, and the network-level ranking that answers the question directly."""
    # the share panel gets its own file so the bars carry their cause labels
    share = os.path.join(DATA, f"{tag}_share.dat")
    order = sorted(STYLE, key=lambda st: tot[st[0]])       # biggest at the top
    with open(share, "w") as f:
        f.write("# idx pct  (label)\n")
        for i, (k, _, lab) in enumerate(order):
            f.write(f"{i} {100 * tot[k] / grand:.2f}  % {k}\n")

    ticks = ",".join(str(i) for i in range(len(codes)))
    names = ",".join(codes)
    stack = "\n".join(
        f"  \\addplot[fill={c}, draw=none] table[x index=0,y index={CAUSES.index(k)+1}] "
        f"{{data_bneck/{tag}.dat}};" for k, c, _ in STYLE)
    legend = ", ".join(lab for _, _, lab in STYLE)
    sbars = "\n".join(
        f"  \\addplot[fill={c}, draw=none, forget plot] "
        f"coordinates {{({100*tot[k]/grand:.2f},{i})}};"
        for i, (k, c, _) in enumerate(order))
    slabels = ",".join(lab for _, _, lab in order)
    sticks = ",".join(str(i) for i in range(len(order)))
    n_i, n_r = len(CAUSES) + 1, len(CAUSES) + 2
    n_lo, n_med, n_cl = len(CAUSES) + 3, len(CAUSES) + 4, len(CAUSES) + 5
    xt = (f"xtick={{{ticks}}}, xticklabels={{{names}}}, "
          f"x tick label style={{font=\\scriptsize, rotate=45, anchor=north east}}")

    tex = f"""% Bottleneck attribution -- {title}
% GENERATED by research/figures/make_bottleneck_figs.py
% Columns of data_bneck/{tag}.dat:
%   0 idx | 1 pad | 2 no_aircraft | 3 strategic | 4 wait_charger | 5 charge
%   | 6 board | 7 hold_pad | 8 hold_gate | 9 intrusions | 10 resolutions
%   | 11 min_sep_m | 12 p05_sep_m | 13 n_close
\\documentclass[tikz,border=8pt]{{standalone}}
\\usepackage{{lmodern}}
\\usepackage{{pgfplots}}
\\pgfplotsset{{compat=1.18}}
\\usepgfplotslibrary{{groupplots}}
\\usetikzlibrary{{calc}}
\\begin{{document}}
\\begin{{tikzpicture}}
\\begin{{groupplot}}[
  group style={{group size=2 by 2, horizontal sep=2.6cm, vertical sep=2.9cm}},
  width=7.2cm, height=4.9cm,
  tick label style={{font=\\footnotesize}}, xlabel style={{font=\\footnotesize}},
  ylabel style={{font=\\footnotesize}}, title style={{font=\\small\\bfseries}},
  grid=both, grid style={{gray!18}},
]
% ---- (1,1) the ground: where time is lost, and to what ----------------------
\\nextgroupplot[title={{Time lost at each vertiport}}, ylabel={{minutes}}, ymin=0,
               ybar stacked, bar width=10pt, {xt},
               legend style={{font=\\scriptsize, draw=none, anchor=north west,
                             at={{(-0.14,-0.30)}}, legend columns=4, column sep=4pt}}]
{stack}
  \\legend{{{legend}}}
% ---- (1,2) the same totals, ranked -- the direct answer ---------------------
\\nextgroupplot[title={{The ranking}}, xlabel={{\\% of {grand:.0f} min lost}},
               xbar, bar width=8pt, xmin=0,
               xmax={min(100, 1.30 * 100 * max(tot.values()) / grand):.0f},
               ytick={{{sticks}}}, yticklabels={{{slabels}}},
               y tick label style={{font=\\scriptsize}},
               ymin=-0.7, ymax={len(order) - 0.3},
               nodes near coords, every node near coord/.append style={{
                 font=\\tiny, anchor=west, /pgf/number format/fixed,
                 /pgf/number format/precision=1}}]
{sbars}
% ---- (2,1) the airspace: how often the tactical layer had to act ------------
\\nextgroupplot[title={{Airspace events at the same sites}}, ylabel={{events}}, ymin=0,
               ybar, bar width=7pt, {xt},
               legend style={{font=\\scriptsize, draw=none, anchor=north west,
                             at={{(-0.14,-0.28)}}, legend columns=2, column sep=4pt}}]
  \\addplot[fill=gray!58!black, draw=none] table[x index=0,y index={n_r}] {{data_bneck/{tag}.dat}};
  \\addplot[fill=red!72!black, draw=none] table[x index=0,y index={n_i}] {{data_bneck/{tag}.dat}};
  \\legend{{tactical resolutions, measured intrusions}}
% ---- (2,2) the separation actually achieved, against the standard -----------
\\nextgroupplot[title={{Closest co-altitude approach}}, ylabel={{lateral separation [m]}},
               ymin=0, ybar, bar width=7pt, {xt},
               legend style={{font=\\scriptsize, draw=none, anchor=north west,
                             at={{(-0.14,-0.28)}}, legend columns=2, column sep=4pt}}]
  \\addplot[fill=teal!62!black, draw=none] table[x index=0,y index={n_lo}] {{data_bneck/{tag}.dat}};
  \\addplot[fill=teal!28!white, draw=none] table[x index=0,y index={n_med}] {{data_bneck/{tag}.dat}};
  \\legend{{closest pair, median close pair}}
  \\draw[red!75!black, thick, dashed]
    (axis cs:-0.6,{sep_std:.0f}) -- (axis cs:{len(codes) - 0.4},{sep_std:.0f});
  \\node[font=\\scriptsize\\bfseries, text=red!75!black, anchor=south east]
    at (axis cs:{len(codes) - 0.5},{sep_std * 1.04:.0f}) {{separation standard {sep_std:.0f} m}};
\\end{{groupplot}}
\\node[font=\\small\\bfseries, anchor=south]
  at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,1.25cm)$) {{{title}}};
\\node[font=\\scriptsize, anchor=south, align=center]
  at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,0.80cm)$) {{{note}}};
\\end{{tikzpicture}}
\\end{{document}}
"""
    path = os.path.join(OUT, f"fig_bottleneck_{tag}.tex")
    with open(path, "w") as f:
        f.write(tex)
    print(f"wrote {path}")


def main():
    network = sys.argv[1] if len(sys.argv) > 1 else "nyc"
    schedule = (sys.argv[2] if len(sys.argv) > 2 else
                "examples/schedule_NY_1_vertiport-throughput_converted.json")
    tag = sys.argv[3] if len(sys.argv) > 3 else "nyc_tput"

    sim, res, tally = instrumented_run(os.path.join(ROOT, schedule), network)
    os.makedirs(DATA, exist_ok=True)
    ev = sim.events_df()
    intr = locate(sim, ev, ["intrusion"])
    resd = locate(sim, ev, ["resolved"])

    # closest co-altitude approach per pair, bucketed by nearest vertiport
    nodes = [(c, n.x, n.y) for c, n in sim.nodes.items()]
    sep = collections.defaultdict(list)
    for (d, x, y) in sim._min_sep.values():
        sep[min(nodes, key=lambda n: math.hypot(x - n[1], y - n[2]))[0]].append(d)

    # order vertiports by total time lost -- the ranking the question asks for
    codes = sorted(sim.nodes, key=lambda c: -sum(tally[c].values()))
    path = os.path.join(DATA, f"{tag}.dat")
    with open(path, "w") as f:
        f.write("# idx " + " ".join(c.replace("-", "_") for c in CAUSES)
                + " intrusions resolutions min_sep_m med_sep_m n_close  (label)\n")
        for i, c in enumerate(codes):
            vals = " ".join(f"{tally[c][k] / 60.0:.2f}" for k in CAUSES)
            v = sorted(sep.get(c, []))
            lo = v[0] if v else float("nan")
            med = v[len(v) // 2] if v else float("nan")
            f.write(f"{i} {vals} {intr.get(c, 0)} {resd.get(c, 0)} "
                    f"{lo:.0f} {med:.0f} {len(v)}  % {c}\n")
    print(f"wrote {path}")

    # ---- what phase were aircraft in when separation was actually lost? -----
    byphase = collections.Counter()
    if not ev.empty and "phase_a" in ev.columns:
        for _, e in ev[ev.kind == "intrusion"].iterrows():
            byphase[tuple(sorted((e.phase_a, e.phase_b)))] += 1
    pp = os.path.join(DATA, f"{tag}_phase.dat")
    with open(pp, "w") as f:
        f.write("# idx count  (label)\n")
        for i, (k, v) in enumerate(byphase.most_common()):
            f.write(f"{i} {v}  % {k[0]}+{k[1]}\n")
    print(f"wrote {pp}")

    allsep = sorted(d for v in sep.values() for d in v)
    tot = {k: sum(tally[c][k] for c in codes) / 60.0 for k in CAUSES}
    grand = sum(tot.values()) or 1.0
    print(f"\n  {network} / {os.path.basename(schedule)} "
          f"-- served {100*res['n_done']/max(res['n_flights'],1):.1f}%, "
          f"intrusions {res['n_intrusions']}, resolutions {res['n_resolutions']}")
    print(f"\n  time lost by cause [min of {grand:.0f} total]:")
    for k in CAUSES:
        bar = "#" * int(round(40 * tot[k] / grand))
        print(f"    {k:13s} {tot[k]:8.1f}  {100*tot[k]/grand:5.1f}%  {bar}")
    print(f"\n  per vertiport [min]:")
    print("    " + f"{'vp':6s}" + "".join(f"{k[:9]:>11s}" for k in CAUSES)
          + f"{'intr':>7s}{'resol':>7s}")
    for c in codes:
        row = "".join(f"{tally[c][k]/60.0:11.1f}" for k in CAUSES)
        print(f"    {c:6s}{row}{intr.get(c,0):7d}{resd.get(c,0):7d}")
    if byphase:
        print(f"\n  intrusions by phase pair:")
        for k, v in byphase.most_common():
            print(f"    {k[0]:9s} + {k[1]:9s} {v:5d}")

    title = TITLES.get(tag, tag)
    note = (f"the destination-pad check costs {100*tot['strategic']/grand:.1f}\\% of all "
            f"lost time; pad and airframe supply cost "
            f"{100*(tot['pad']+tot['no-aircraft'])/grand:.0f}\\%, turnaround "
            f"{100*(tot['charge']+tot['board']+tot['wait-charger'])/grand:.0f}\\%, "
            f"holding {100*(tot['hold-pad']+tot['hold-gate'])/grand:.0f}\\%")
    if allsep:
        print(f"\n  closest co-altitude approach over {len(allsep)} pairs: "
              f"min {allsep[0]:.0f} m, p05 {allsep[max(int(0.05*len(allsep))-1,0)]:.0f} m, "
              f"median {allsep[len(allsep)//2]:.0f} m "
              f"(standard {sim.sp.sep_lateral_m:.0f} m)")
    emit_tex(tag, codes, tot, grand, title, note, sim.sp.sep_lateral_m)
    return codes


if __name__ == "__main__":
    main()
