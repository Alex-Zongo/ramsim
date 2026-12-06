"""
scheduler_risk.py
=================
Where each strategic scheduler puts the excess demand (paper table T3), and
three checks on the results narrative, from one set of runs.

    T3       per scheduler and configuration at the reference rate: served,
             strategic and ground delay, holding, violations, arrivals below
             the reserve floor, holds run to reserve, holding endurance left
             at touchdown (review comment 5).
    check 1  how many violations fall inside 600 m and 1 km of a vertiport,
             not only inside 5 km (NASA SCM does not count encounters inside
             the vertiport separation radius).
    check 2  per destination: mean great-circle leg length, departure and
             arrival state of charge, share below reserve -- do the
             vertiports with low margins receive the longest legs?
    check 3  ordered pairs flown direct but not routed, and whether they are
             the long legs into the vertiports whose margin rises on routes.

Same set-up as vhatt_sweep.py (TN V-HATT, right-of-way MVP, dt 4 s, seeds
5/6/7, 6 h), so the RBS rows reproduce its 130/h numbers.

    python research/sweeps/scheduler_risk.py --jobs 4
      -> research/sweeps/out/scheduler_risk.csv     (one row per run)
         docs/tables/tab_t3_scheduler_risk.tex       (table T3; --table-only rebuilds it)
         research/sweeps/out/scheduler_risk_ports.csv (per run x destination)
         research/sweeps/out/scheduler_risk_pairs.csv (per run x O-D pair)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
# RAMSIM_OUT redirects outputs (e.g. the 10-seed study); unset = the default folder.
OUT = os.environ.get("RAMSIM_OUT") or os.path.join(ROOT, "research", "sweeps", "out")

NETS = [("tn_vhatt", "direct"), (os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed"), "routed")]   # RAMSIM_NET_STR: structured variant
STRATS = ("terminal", "rbs", "scm2")
# Ten schedule seeds, 5-14 (2026-12-02; was 5-7). RAMSIM_SEEDS="5 6 7" overrides.
SEEDS = tuple(int(s) for s in os.environ.get("RAMSIM_SEEDS", " ".join(map(str, range(5, 15)))).split())
HOURS = 6.0
RATE = 130.0
NEAR_M = (600.0, 1000.0, 2000.0, 4000.0, 5000.0)   # 4000 = IAF distance


def gc_km(net, a, b):
    la1, lo1 = map(math.radians, net.point(a))
    la2, lo2 = map(math.radians, net.point(b))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def one(args):
    network, tag, strat, seed, rate = args
    from ramsim.networks import load_network
    from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                                    set_operational_altitude)
    from ramsim.build_models import build_joby
    from ramsim.fleet import AnticipatoryDispatcher
    from ramsim.deconfliction import (RationBySchedule, RightOfWayMVP,
                                      VertiportCapacityAwareStrategic,
                                      MeteringFixCapacityAwareStrategic)
    S = {"terminal": VertiportCapacityAwareStrategic, "rbs": RationBySchedule,
         "scm2": MeteringFixCapacityAwareStrategic}
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=rate, hours=HOURS,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    # Terminal procedure: the simulator default (on); RAMSIM_TERMINAL_PROC=0
    # runs the simplified reference.
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False),
                     seed=1, net=net,
                     strategic=S[strat](), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    r = sim.run(list(sched), HOURS * 3600.0 + 3600.0)
    r = r if isinstance(r, dict) else vars(r)

    # ---- violations by distance to the nearest vertiport --------------------
    ev = sim.events_df()
    it = ev[ev.kind == "intrusion"] if len(ev) else ev
    codes = sorted(sim.net.codes)
    nx = np.array([sim.nodes[c].x for c in codes])
    ny = np.array([sim.nodes[c].y for c in codes])
    if len(it):
        d = np.hypot(it.x.values[:, None] - nx[None], it.y.values[:, None] - ny[None]).min(1)
    else:
        d = np.array([])

    ex = sim.executed_schedule()
    dem = ex[~ex.is_reposition]
    done = dem[dem.status == "served"].copy()
    marg = (done.soc_arr - sim.reserve) * 100.0
    row = dict(network=network, config=tag, strategic=strat, rate=rate, seed=seed,
               n_filed=r["n_flights"], n_done=r["n_done"],
               served_pct=100.0 * r["n_done"] / max(r["n_flights"], 1),
               strategic_delay_min=r["mean_strategic_delay_s"] / 60.0,
               ground_delay_min=r["mean_ground_delay_s"] / 60.0,
               hold_min=r["mean_hold_s"] / 60.0,
               n_intrusions=r.get("n_intrusions", 0),
               n_resolutions=r.get("n_resolutions", 0),
               pct_arr_below_reserve=float(100.0 * (marg < 0).mean()) if len(marg) else 0.0,
               median_margin_pp=float(marg.median()) if len(marg) else np.nan,
               n_hold_exhausted=r.get("n_hold_exhausted", 0),
               hold_left_worst_min=r.get("hold_left_worst_min"),
               hold_left_p10_min=r.get("hold_left_p10_min"),
               n_hold_left_under_5min=r.get("n_hold_left_under_5min"),
               n_diverted=r.get("n_diverted", 0),
               n_divert_alternate=r.get("n_divert_alternate", 0),
               n_served_reserve_enroute=r.get("n_served_reserve_enroute", 0),
               n_fato_priority_overlap=r.get("n_fato_priority_overlap", 0),
               n_fato_priority_overlap_demand=r.get("n_fato_priority_overlap_demand", 0),
               fato_priority_overlap_s=r.get("fato_priority_overlap_s", 0.0),
               n_fato_ordinary_overlap=r.get("n_fato_ordinary_overlap", 0),
               n_gate_overflow=r.get("n_gate_overflow", 0),
               n_divert_energy=r.get("n_divert_energy", 0),
               n_divert_ground_cap=r.get("n_divert_ground_cap", 0),
               n_divert_lost=r.get("n_divert_lost", 0),
               n_no_aircraft=r.get("n_no_aircraft", 0),
               status_counts=";".join(f"{k}={v}" for k, v in dem.status.value_counts().items()),
               divert_reasons=";".join(f"{k}={v}" for k, v in
                                       dem.divert_reason.dropna().astype(str).value_counts().items()))
    for lim in NEAR_M:
        row[f"intr_within_{int(lim)}m"] = int((d <= lim).sum())

    # ---- per destination and per pair, for checks 2 and 3 -------------------
    done["dest"] = done.landed_at
    done["leg_km"] = [gc_km(sim.net, o, t) for o, t in zip(done.origin, done.dest)]
    done["margin_pp"] = (done.soc_arr - sim.reserve) * 100.0
    base = dict(config=tag, strategic=strat, seed=seed)
    ports = [dict(base, dest=c, arrivals=len(g), leg_km=g.leg_km.mean(),
                  soc_arr=100 * g.soc_arr.mean(),
                  energy_kwh=g.energy_kwh.mean(), hold_min=g.hold_min.fillna(0).mean(),
                  median_margin_pp=g.margin_pp.median(),
                  pct_below=100.0 * (g.margin_pp < 0).mean())
             for c, g in done.groupby("dest")]
    pairs = [dict(base, origin=o, dest=t, flights=len(g), leg_km=g.leg_km.iloc[0],
                  median_margin_pp=g.margin_pp.median())
             for (o, t), g in done.groupby(["origin", "dest"])]
    return row, ports, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--rate", type=float, default=RATE)
    ap.add_argument("--table-only", action="store_true",
                    help="rebuild table T3 from the stored csv without re-running")
    a = ap.parse_args()
    if a.table_only:
        table()
        return
    jobs = [(n, t, s, seed, a.rate) for n, t in NETS for s in STRATS for seed in SEEDS]
    rows, ports, pairs = [], [], []
    with ProcessPoolExecutor(a.jobs) as ex:
        for row, p, q in ex.map(one, jobs):
            rows.append(row); ports += p; pairs += q
            print(f"  {row['config']:6s} {row['strategic']:8s} seed {row['seed']} -> "
                  f"served {row['served_pct']:5.1f}%  intr {row['n_intrusions']:4d}  "
                  f"<600 m {row['intr_within_600m']:4d}  below-res "
                  f"{row['pct_arr_below_reserve']:5.1f}%", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "scheduler_risk.csv"), index=False)
    pd.DataFrame(ports).to_csv(os.path.join(OUT, "scheduler_risk_ports.csv"), index=False)
    pd.DataFrame(pairs).to_csv(os.path.join(OUT, "scheduler_risk_pairs.csv"), index=False)
    print("  wrote research/sweeps/out/scheduler_risk{,_ports,_pairs}.csv")
    table()



# ---------------------------------------------------------------------------
# Table T3: where each scheduler puts the excess demand
# ---------------------------------------------------------------------------
T3_COLS = [
    # (label, function of the per-run frame, format)
    ("Served [\\%]", lambda d: d.served_pct, "{:.0f}"),
    ("Cancelled on ground [\\%]", lambda d: 100 * d.n_divert_ground_cap / d.n_filed, "{:.0f}"),
    ("Strategic delay [min]", lambda d: d.strategic_delay_min, "{:.1f}"),
    ("Holding [min/demand flight]", lambda d: d.hold_min, "{:.1f}"),
    ("Losses of separation", lambda d: d.n_intrusions, "{:.0f}"),
    ("LoS beyond 600\\,m of a vertiport", lambda d: d.n_intrusions - d.intr_within_600m, "{:.0f}"),
    # terminal-procedure study: the terminal area is the 4 km to the IAF
    ("LoS beyond 4\\,km of a vertiport", lambda d: d.n_intrusions - d.intr_within_4000m, "{:.0f}"),
    ("Arrivals below reserve [\\%]", lambda d: d.pct_arr_below_reserve, "{:.1f}"),
    ("Holds run to reserve", lambda d: d.n_hold_exhausted, "{:.0f}"),
    ("Landed with $<$5\\,min holding left", lambda d: d.n_hold_left_under_5min, "{:.0f}"),
]
NAMES = {"terminal": "SDR", "rbs": "CD-RBS", "scm2": "IER"}
CFG = {"direct": "Point-to-point", "routed": "Structured routes"}


def pm(m: str, sd: str) -> str:
    """Table cell: mean, then the seed SD in small type (omitted when it rounds to 0)."""
    return m if float(sd) == 0 else m + r"\,{\scriptsize$\pm$" + sd + "}"


def table(csv=None, tex=None, md=None):
    d = pd.read_csv(csv or os.path.join(OUT, "scheduler_risk.csv"))
    # the terminal-procedure sensitivity never overwrites the paper's T3
    tex = tex or (os.path.join(OUT, "tab_t3_scheduler_risk_proc.tex")
                  if __import__("ramsim.network_sim", fromlist=["x"]).terminal_procedure_default()
                  else os.path.join(ROOT, "docs", "tables", "tab_t3_scheduler_risk.tex"))
    tex = os.environ.get("RAMSIM_T3_TEX") or tex
    md = md or os.path.join(OUT, "scheduler_risk_t3.md")
    # one terminal-area row: 4 km (the IAF) when the run recorded it, else 600 m
    has4 = "intr_within_4000m" in d
    cols = [c for c in T3_COLS
            if not (c[0].startswith("LoS beyond 4") and not has4)
            and not (c[0].startswith("LoS beyond 600") and has4)]
    order = [(c, s) for c in ("direct", "routed") for s in ("terminal", "rbs", "scm2")]
    cells = {}
    for c, s in order:
        g = d[(d.config == c) & (d.strategic == s)]
        cells[(c, s)] = []
        for _, f, fmt in cols:
            v = f(g)
            m, sd = v.mean(), v.std(ddof=0)
            cells[(c, s)].append((fmt.format(m), fmt.format(sd)))
    # LaTeX: metrics as rows, schedulers as columns, grouped by configuration
    L = [r"% Table T3 -- generated by research/sweeps/scheduler_risk.py; do not edit by hand.",
         f"% Means of {d.seed.nunique()} seeds ({d.seed.min()}-{d.seed.max()}) at {d.rate.iloc[0]:g} offered flights/h over 6 h;",
         "% small type: standard deviation across seeds (divisor n), omitted when it rounds to 0.",
         r"\begin{tabular}{l rrr rrr}", r"\toprule",
         r" & \multicolumn{3}{c}{%s} & \multicolumn{3}{c}{%s} \\" % (CFG["direct"], CFG["routed"]),
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         " & " + " & ".join(NAMES[s] for _, s in order) + r" \\", r"\midrule"]
    for i, (lab, _, _) in enumerate(cols):
        L.append(lab + " & " + " & ".join(pm(*cells[k][i]) for k in order) + r" \\")
        if lab.startswith("Holding") or lab.startswith("LoS beyond"):
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(tex), exist_ok=True)
    with open(tex, "w") as f:
        f.write("\n".join(L) + "\n")
    # Markdown, with the seed spread, for the plan document
    M = ["| | " + " | ".join(f"{CFG[c][:5]}. {NAMES[s]}" for c, s in order) + " |",
         "|---" * (len(order) + 1) + "|"]
    for i, (lab, _, _) in enumerate(cols):
        lab_md = (lab.replace("\\%", "%").replace("\\,", " ").replace("$<$", "<"))
        M.append(f"| {lab_md} | " + " | ".join(f"{cells[k][i][0]} ± {cells[k][i][1]}"
                                                for k in order) + " |")
    with open(md, "w") as f:
        f.write("\n".join(M) + "\n")
    print("  wrote", os.path.relpath(tex, ROOT), "and", os.path.relpath(md, ROOT))
    print("\n".join(M))


if __name__ == "__main__":
    main()
