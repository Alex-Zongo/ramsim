"""
export_schedule.py
==================
Run an external flight schedule through the network simulation and export the
INPUT and OUTPUT as tables -- the "filed schedule in, deconflicted schedule out"
deliverable.

    uv run python export_schedule.py schedule_sample_tn_1.json --out out_sched

Writes, in the output directory:
    executed_schedule.csv   one row per flight: requested vs actual dep, revised
                            trajectory cost (resolutions, manoeuvre energy), SoC,
                            and status (served / recovered_alt / lost / ...)
    executed_schedule.json  same, records orientation
    trajectories.csv        one row per flight per timestep (for replay)
    run_summary.json        headline KPIs

The external file carries per-agent itineraries with OUR TN vertiport codes, so
each agent is one airframe in a finite fleet.
"""
from __future__ import annotations

import argparse
import json
import os

import collections

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import ramsim.evtol_dynamics_v2 as v2
from ramsim.build_models import build_nasa, build_paper_ref, build_joby
from ramsim.network_sim import (NetworkSim, SimParams, load_agent_schedule)
from ramsim.deconfliction import (FATOSlotScheduler, VertiportCapacityAwareStrategic, RationBySchedule,
                           NullStrategic, MVPResolver,
                           MeteringFixCapacityAwareStrategic)
from ramsim.fleet import AnticipatoryDispatcher

_BUILDERS = {"nasa": build_nasa, "paper": build_paper_ref,
             "joby": lambda: build_joby("current")}
# The strategic layers, by the name the CLI takes. `scm2` is the one that reads
# the published route structure and meters its merges; it was measured and
# documented but not reachable from the command line, which made the default
# the only thing anyone could actually run.
_STRATEGIC = {"terminal": VertiportCapacityAwareStrategic, "rbs": RationBySchedule,
              "scm2": MeteringFixCapacityAwareStrategic, "fato": FATOSlotScheduler,
              "none": NullStrategic}


def run(path: str, vehicle: str = "nasa", dt: float = 4.0, levels: int = 4,
        reposition: bool = True, strategic: str = "rbs",
        max_ground_delay_min: float = 30.0, tactical=None, net=None,
        wind=None, headwind_margin_ms: float = 0.0):
    m = _BUILDERS[vehicle]()
    # Vertiport codes are case-insensitive (docs/CONTRACT.md sec 2): the TN
    # reference file uses "GKT", the NYC one "lgr". The network YAML is upper
    # case, so map file code -> upper. This used to be an identity map, which
    # worked only because the first schedule we ever loaded happened to be upper
    # case already.
    codes = sorted({s[k] for a in json.load(open(path)) for s in a["segments"]
                    for k in ("origin", "destination")})
    sched, fleet, cmap = load_agent_schedule(path,
                                             code_map={c: c.strip().upper() for c in codes},
                                             model=m, net=net)   # range filter + region
    # HORIZON. A flat 0.6 h tail after the last requested departure is enough
    # for an uncongested network and badly wrong for a congested one: a flight
    # held on the ground then still has to fly. On the Tennessee reference
    # schedule it left 1127 of 1490 legs airborne when the clock stopped, which
    # the report then counted as not served -- a truncation artefact reported as
    # a capacity result.
    #
    # The tail is therefore sized from the run itself: the ground-delay cap
    # (the most a departure can slip before it is cancelled instead) plus a
    # block time for the longest leg in the network, plus a margin. Flights
    # still airborne at the end are reported separately as `airborne_at_end`
    # so truncation can never be mistaken for a refusal.
    longest_km = max((net.distance_km(a, b) for a in net.codes for b in net.codes
                      if a != b), default=100.0) if net is not None else 100.0
    block_h = 1.6 * longest_km / max(m.ac.v_cruise * 3.6, 1.0)   # 1.6x for climb,
    tail_h = max_ground_delay_min / 60.0 + block_h + 0.3         # routing, holding
    hours = max(t for t, *_ in sched) / 3600.0 + tail_h
    print(f"[input] {path}: {len(sched)} legs, fleet {fleet} airframes, "
          f"span {hours:.1f} h (tail {tail_h:.1f} h), strategic={strategic}, "
          f"cap={max_ground_delay_min:.0f} min")
    if wind is not None:
        w = wind.summary()
        print(f"[wind]  realisation {w['seed']}: {w['speed_ref_kt']:.1f} kt at 10 m "
              f"toward {w['direction_deg']:.0f} deg, gust sigma "
              f"{w['turbulence_sigma_ms']:.2f} m/s")
    elif headwind_margin_ms > 0:
        print(f"[wind]  SIZING MARGIN {headwind_margin_ms/0.514444:.1f} kt on every "
              f"leg (not a wind field)")

    sp = SimParams(strategic_on=strategic != "none", tactical_on=True, n_fl=levels,
                   dt=dt, record_tracks=True, track_every_s=dt, fleet_size=fleet,
                   fleet_repositioning=reposition,
                   wind=wind, headwind_margin_ms=headwind_margin_ms,
                   max_ground_delay_s=max_ground_delay_min * 60.0)
    sim = NetworkSim(m, sp, seed=1, net=net,
                     strategic=_STRATEGIC[strategic](),
                     # None -> NetworkSim's default (cooperative BlueSkyMVP). This
                     # used to hardcode MVPResolver, which silently pinned the
                     # pipeline to the reduced resolver while every other entry
                     # point had moved on -- and config_used.yaml faithfully
                     # reported the mismatch.
                     tactical=tactical,
                     dispatcher=AnticipatoryDispatcher() if reposition else None)
    res = sim.run(sched, hours * 3600.0)
    return sim, res


def export(sim, res, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    ex = sim.executed_schedule()
    ex.to_csv(os.path.join(outdir, "executed_schedule.csv"), index=False)
    ex.to_json(os.path.join(outdir, "executed_schedule.json"), orient="records",
               indent=2)
    sim.tracks_df().to_csv(os.path.join(outdir, "trajectories.csv"), index=False)
    with open(os.path.join(outdir, "run_summary.json"), "w") as fh:
        json.dump({k: (None if pd.isna(v) else v) for k, v in res.items()
                   if not isinstance(v, (list, dict))}, fh, indent=2, default=float)

    demand = ex[~ex.is_reposition]
    print(f"\n[output] wrote {outdir}/ (executed_schedule.csv/.json, "
          f"trajectories.csv, run_summary.json)")
    print("\nSTATUS BREAKDOWN (demand flights):")
    for k, v in demand.status.value_counts().items():
        print(f"    {k:16s} {v}")
    dep = demand[demand.actual_dep_s.notna()]
    print(f"\nSCHEDULE REVISION (departed demand flights: {len(dep)}):")
    print(f"    mean departure delay      {dep.dep_delay_s.mean()/60:6.1f} min "
          f"(strategic {dep.strategic_delay_s.mean()/60:.1f} min)")
    print(f"    max  departure delay      {dep.dep_delay_s.max()/60:6.1f} min")
    print(f"    mean block time           {dep.block_min.mean():6.1f} min")
    print(f"    mean airborne hold        {dep.hold_min.mean():6.1f} min")
    print("\nTRAJECTORY AMENDMENT (tactical):")
    print(f"    total resolutions         {int(demand.n_resolutions.sum())}")
    print(f"    total losses of sep       {int(demand.los_events.sum())}")
    print(f"    mean manoeuvre energy     {demand.manoeuvre_wh.mean():6.1f} Wh/flight")
    print(f"    mean arrival SoC          {100*demand.soc_arr.mean():6.1f} %")
    plot_executed_schedule(ex, outdir)
    plot_deconfliction(ex, res, outdir)
    vertiport_report(ex, outdir)
    holding_report(ex, sim, outdir)
    throughput_report(ex, sim, outdir)
    return ex


def plot_deconfliction(ex: pd.DataFrame, res: dict, outdir: str):
    """What the two deconfliction layers did, on one page.

    The CSVs carry all of this, but a reviewer asking "did the deconfliction
    work and what did it cost" should not have to pivot a spreadsheet to find
    out. Four panels: where the delay came from, how it is distributed, who
    manoeuvred, and the safety counts.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = ex[(~ex.is_reposition) & ex.actual_dep_s.notna()].copy()
    if d.empty:
        return None
    d["ground_s"] = (d.dep_delay_s - d.strategic_delay_s).clip(lower=0)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    # 1. delay split by cause -- the number the scheduling team acts on
    a = ax[0, 0]
    parts = {"strategic metering": d.strategic_delay_s.mean() / 60,
             "ground / capacity": d.ground_s.mean() / 60,
             "airborne holding": d.hold_min.mean()}
    a.bar(list(parts), list(parts.values()),
          color=["#13315c", "#e4572e", "#f3b61f"])
    a.set_ylabel("mean per flight [min]")
    a.set_title("Where the delay comes from", fontsize=11)
    for i, v in enumerate(parts.values()):
        a.text(i, v, f" {v:.1f}", ha="center", va="bottom", fontsize=9)
    a.grid(axis="y", alpha=.3)

    # 2. the distribution, because a mean hides the tail that actually hurts
    a = ax[0, 1]
    a.hist(d.dep_delay_s / 60, bins=30, color="#13315c", alpha=.85)
    a.axvline(d.dep_delay_s.mean() / 60, color="#e4572e", lw=2,
              label=f"mean {d.dep_delay_s.mean()/60:.1f} min")
    a.axvline(d.dep_delay_s.quantile(.9) / 60, color="#e4572e", lw=1.4, ls="--",
              label=f"p90 {d.dep_delay_s.quantile(.9)/60:.1f} min")
    a.set_xlabel("departure delay [min]"); a.set_ylabel("flights")
    a.set_title("Departure delay distribution", fontsize=11)
    a.legend(fontsize=9); a.grid(alpha=.3)

    # 3. tactical load: most flights are untouched, a few carry the work
    a = ax[1, 0]
    counts = d.n_resolutions.value_counts().sort_index()
    a.bar(counts.index.astype(int), counts.values, color="#2a9d8f")
    a.set_xlabel("resolution manoeuvres on the flight")
    a.set_ylabel("flights")
    a.set_title(f"Tactical load  (total {int(d.n_resolutions.sum())} manoeuvres, "
                f"{100*(d.n_resolutions > 0).mean():.0f}% of flights touched)",
                fontsize=11)
    a.grid(axis="y", alpha=.3)

    # 4. the safety counts, kept apart on purpose
    a = ax[1, 1]
    a.axis("off")
    rows = [
        ("flights flown", f"{len(d)}"),
        ("served", f"{int((d.status == 'served').sum())}"),
        ("diverted to alternate", f"{int((d.status == 'recovered_alt').sum())}"),
        ("lost", f"{int((d.status == 'lost').sum())}"),
        ("", ""),
        ("n_intrusions (MEASURED violations)", f"{int(res.get('n_intrusions', 0))}"),
        ("n_los (resolver failures)", f"{int(res.get('n_los', 0))}"),
        ("", ""),
        ("mean manoeuvre energy", f"{d.manoeuvre_wh.mean():.1f} Wh/flight"),
        ("mean arrival SoC", f"{100*d.soc_arr.mean():.1f} %"),
    ]
    for i, (k, v) in enumerate(rows):
        a.text(0.02, 0.95 - i * 0.095, k, fontsize=10, va="top")
        a.text(0.98, 0.95 - i * 0.095, v, fontsize=10, va="top", ha="right",
               weight="bold" if v else "normal")
    a.set_title("Outcome and safety", fontsize=11, loc="left")
    a.text(0.02, -0.04,
           "n_intrusions and n_los are different things: a manoeuvre can be\n"
           "commanded and still be insufficient. Quote n_intrusions for safety.",
           fontsize=8, style="italic", va="top", color="#555")

    fig.tight_layout()
    path = os.path.join(outdir, "deconfliction_report.png")
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)
    return path


def vertiport_report(ex: pd.DataFrame, outdir: str, bin_min: float = 15.0):
    """Per-vertiport and per-time-bin congestion, written for whoever produces the schedule.

    The network-level KPIs say *how much* service was lost; they do not say WHERE
    or WHEN, which is the only actionable form for someone reshaping a schedule.
    This splits the same executed schedule by vertiport and by departure bin so a
    scheduler can see which port is the bottleneck and at which hour, and move
    demand rather than guess.

    Two tables are written:
      opensky-style summary  -> vertiport_summary.csv  (one row per vertiport)
      congestion heat table  -> vertiport_by_time.csv  (vertiport x time bin)
    """
    dem = ex[~ex.is_reposition].copy()
    dep = dem[dem.actual_dep_s.notna()]
    rows = []
    for vp in sorted(set(dem.origin) | set(dem.requested_dest.dropna())):
        out_all = dem[dem.origin == vp]
        out_dep = dep[dep.origin == vp]
        in_req = dem[dem.requested_dest == vp]
        in_land = dem[dem.landed_at == vp]
        d = out_dep.dep_delay_s / 60.0
        rows.append(dict(
            vertiport=vp,
            dep_requested=len(out_all), dep_flown=len(out_dep),
            cancelled=int((out_all.status == "not_departed").sum()),
            dep_delay_mean_min=round(float(d.mean()), 2) if len(d) else 0.0,
            dep_delay_p90_min=round(float(np.percentile(d, 90)), 2) if len(d) else 0.0,
            dep_delay_max_min=round(float(d.max()), 2) if len(d) else 0.0,
            arr_requested=len(in_req), arr_landed=len(in_land),
            # ATTRIBUTION: our strategic layer meters on DESTINATION capacity, so a
            # flight cancelled at its origin is usually evidence about where it was
            # trying to GO. Blaming the origin misdirects the fix -- this column is
            # the one a scheduler should act on.
            inbound_refused=int((in_req.status == "not_departed").sum()),
            # diverted AWAY from this vertiport: wanted it, landed elsewhere
            arr_diverted=int((in_req.landed_at.notna()
                              & (in_req.landed_at != vp)).sum()),
            hold_mean_min=round(float(in_land.hold_min.mean()), 2) if len(in_land) else 0.0,
            hold_max_min=round(float(in_land.hold_min.max()), 2) if len(in_land) else 0.0,
            soc_arr_mean_pct=round(100 * float(in_land.soc_arr.mean()), 1)
            if in_land.soc_arr.notna().any() else float("nan")))
    summ = pd.DataFrame(rows)
    # movements = the pad's real load (a pad serves both directions)
    summ["movements"] = summ.dep_flown + summ.arr_landed
    summ["cancel_rate_pct"] = (100 * summ.cancelled /
                               summ.dep_requested.clip(lower=1)).round(1)
    summ["inbound_refusal_pct"] = (100 * summ.inbound_refused /
                                   summ.arr_requested.clip(lower=1)).round(1)
    summ = summ.sort_values("inbound_refusal_pct", ascending=False)
    summ.to_csv(os.path.join(outdir, "vertiport_summary.csv"), index=False)

    # WHEN: departures per vertiport per bin, with the delay they incurred
    if len(dep):
        b = (dep.requested_dep_s // (bin_min * 60)).astype(int)
        heat = (dep.assign(bin=b)
                .groupby(["origin", "bin"])
                .agg(flights=("fid", "size"),
                     delay_mean_min=("dep_delay_s", lambda s: s.mean() / 60.0))
                .reset_index())
        heat["bin_start_min"] = heat["bin"] * bin_min
        heat.round(2).to_csv(os.path.join(outdir, "vertiport_by_time.csv"),
                             index=False)

    worst = summ.iloc[0] if len(summ) else None
    print("\n  --- per-vertiport (for the scheduling team) ---")
    print(summ[["vertiport", "arr_requested", "inbound_refused",
                "inbound_refusal_pct", "dep_requested", "cancelled",
                "dep_delay_p90_min", "hold_mean_min", "movements"]]
          .to_string(index=False))
    if worst is not None and worst.inbound_refusal_pct > 0:
        print(f"  bottleneck: {worst.vertiport} turns away "
              f"{worst.inbound_refusal_pct:.0f}% of the demand that wants to LAND "
              f"there ({worst.inbound_refused:.0f} of {worst.arr_requested:.0f}).")
        print("  Fix the destination, not the origin: departures are metered "
              "against arrival capacity, so cancellations show up at the origin.")
    print(f"  -> {outdir}/vertiport_summary.csv, {outdir}/vertiport_by_time.csv")
    plot_vertiport_report(summ, outdir)
    return summ


def throughput_report(ex, sim, outdir: str, bin_min: float = 15.0):
    """ACHIEVED throughput per vertiport, against the pad's physical ceiling.

    A vertiport's pad is a dual server: arrivals and departures share it, and each
    movement occupies it for `pad_*_s` plus `fato_separation_s` of wake settling. So
    the ceiling is bin_min / that cycle, per pad -- and the useful comparison for a
    scheduler is FILED movements vs ACHIEVED movements vs that ceiling.

    A throughput-targeted schedule built to 5 movements per 15 min per
    vertiport; this says whether the network actually delivered them.
    """
    import pandas as pd
    o = sim.ops
    cycle = max(o.fato_departure_s, o.fato_arrival_s) + o.fato_separation_s
    ceiling = (bin_min * 60.0) / cycle * max(o.n_fato, 1)
    dem = ex[~ex.is_reposition]
    rows = []
    for vp in sorted(sim.nodes):
        dep = dem[(dem.origin == vp) & dem.actual_dep_s.notna()]
        arr = dem[(dem.landed_at == vp) & dem.arr_time_s.notna()]
        bins = collections.Counter()
        for t in dep.actual_dep_s:
            bins[int(t // (bin_min * 60))] += 1
        for t in arr.arr_time_s:
            bins[int(t // (bin_min * 60))] += 1
        peak = max(bins.values()) if bins else 0
        mean = (sum(bins.values()) / len(bins)) if bins else 0.0
        rows.append(dict(vertiport=vp, movements=int(sum(bins.values())),
                         peak_per_bin=peak, mean_per_bin=round(mean, 2),
                         bins_used=len(bins),
                         pct_of_ceiling=round(100 * peak / ceiling, 1),
                         ceiling_per_bin=round(ceiling, 1)))
    df = pd.DataFrame(rows).sort_values("peak_per_bin", ascending=False)
    df.to_csv(os.path.join(outdir, "vertiport_throughput.csv"), index=False)
    print(f"\n  --- achieved throughput per vertiport "
          f"({bin_min:.0f}-min bins, pad ceiling {ceiling:.1f}) ---")
    print(df.to_string(index=False))
    print(f"  -> {outdir}/vertiport_throughput.csv")
    return df


def holding_report(ex, sim, outdir: str):
    """Per-vertiport HOLDING pressure -- written because the stack geometry is a
    design choice with a per-site cost, not a global constant.

    The vertical band fixes how many holding levels fit below the cruise base at
    the separation minimum (see network_sim.hold_stack_capacity). That is a hard
    cap on how many arrivals a vertiport can absorb in the air, and it binds very
    unevenly: a hub absorbing most of the inbound demand saturates its stack while
    a spoke never uses one level. This table says which sites actually need the
    depth, so the band/capacity trade can be argued per site rather than network-wide.
    """
    import pandas as pd
    dem = ex[~ex.is_reposition]
    cap = sim.ops.tma_capacity
    rows = []
    for vp in sorted(sim.nodes):
        land = dem[dem.landed_at == vp]
        held = land[land.hold_min > 0.01]
        rows.append(dict(
            vertiport=vp,
            arrivals=len(land),
            held=len(held),
            held_pct=round(100 * len(held) / max(len(land), 1), 1),
            hold_mean_min=round(float(held.hold_min.mean()), 2) if len(held) else 0.0,
            hold_p90_min=round(float(held.hold_min.quantile(0.9)), 2) if len(held) else 0.0,
            hold_max_min=round(float(held.hold_min.max()), 2) if len(held) else 0.0,
            # airborne-hold energy: the cost the stack depth is buying
            soc_arr_mean_pct=round(100 * float(land.soc_arr.mean()), 1)
            if land.soc_arr.notna().any() else float("nan"),
            stack_levels=cap))
    df = pd.DataFrame(rows).sort_values("hold_p90_min", ascending=False)
    df.to_csv(os.path.join(outdir, "vertiport_holding.csv"), index=False)
    print(f"\n  --- per-vertiport holding (stack depth {cap} levels) ---")
    print(df[["vertiport", "arrivals", "held", "held_pct",
              "hold_mean_min", "hold_p90_min", "hold_max_min"]].to_string(index=False))
    busy = df[df.held > 0]
    if len(busy):
        print(f"  {len(busy)} of {len(df)} vertiports used the stack at all; "
              f"deepest demand at {busy.iloc[0].vertiport} "
              f"(p90 {busy.iloc[0].hold_p90_min:.1f} min)")
    print(f"  -> {outdir}/vertiport_holding.csv")
    return df


def plot_vertiport_report(summ: pd.DataFrame, outdir: str):
    """Three panels a scheduler can read at a glance: where demand was refused,
    where it was delayed, and whether pad load explains either."""
    if not len(summ):
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    s = summ.sort_values("movements", ascending=False)
    x = np.arange(len(s))

    ax = axes[0]
    served_in = (s.arr_requested - s.inbound_refused).clip(lower=0)
    ax.bar(x, served_in, color="#1e8449", label="accepted")
    ax.bar(x, s.inbound_refused, bottom=served_in, color="#e67e22", label="refused")
    ax.set_xticks(x); ax.set_xticklabels(s.vertiport, rotation=45)
    ax.set_ylabel("inbound demand [flights]")
    ax.set_title("Which destination turned demand away")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    ax.bar(x - 0.2, s.dep_delay_p90_min, 0.4, color="#2c3e50", label="dep delay p90")
    ax.bar(x + 0.2, s.hold_mean_min, 0.4, color="#8e44ad", label="airborne hold (mean)")
    ax.set_xticks(x); ax.set_xticklabels(s.vertiport, rotation=45)
    ax.set_ylabel("minutes"); ax.set_title("Where it cost time")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[2]
    ax.scatter(s.arr_requested, s.inbound_refusal_pct, s=70, color="#c0392b", zorder=3)
    for _, r in s.iterrows():
        ax.annotate(r.vertiport, (r.arr_requested, r.inbound_refusal_pct),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("inbound demand [flights requested]")
    ax.set_ylabel("inbound demand refused [%]")
    ax.set_title("Refusal vs inbound demand")
    ax.grid(alpha=0.25, zorder=0)

    fig.suptitle("Per-vertiport congestion — executed vs filed schedule",
                 fontweight="bold")
    fig.tight_layout()
    p = os.path.join(outdir, "vertiport_report.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    print(f"  -> {p}")


_STATUS_COL = {
    "served": "#1e8449", "recovered_alt": "#17a2b8", "lost": "#c0392b",
    "not_departed": "#e67e22", "airborne_at_end": "#f1c40f", "deadhead": "#b0b7c0",
}
_CAP_MIN = 30.0     # max_ground_delay_s default, minutes


def plot_executed_schedule(ex: pd.DataFrame, outdir: str):
    """Visualise the executed schedule in three panels: how much ground delay
    departed flights absorbed, which O-D pairs actually got served, and the energy
    margin on arrival."""
    dem = ex[~ex.is_reposition].copy().sort_values("requested_dep_s").reset_index(drop=True)

    fig = plt.figure(figsize=(15, 4.4))
    gs = fig.add_gridspec(1, 3, wspace=0.30)

    # ---- B: departure-delay ECDF (departed demand flights) ----------------
    axb = fig.add_subplot(gs[0, 0])
    dep = dem[dem.actual_dep_s.notna()]
    d = np.sort(dep.dep_delay_s.to_numpy(float)) / 60.0
    if len(d):
        axb.step(d, 100 * np.arange(1, len(d) + 1) / len(d), color="#2a78d6", lw=2)
    axb.axvline(_CAP_MIN, color="#c0392b", lw=1.2, ls=":")
    axb.text(_CAP_MIN, 5, " 30-min cap\n (cancel beyond)", color="#c0392b", fontsize=7.5, va="bottom")
    axb.set_xlabel("departure delay [min]"); axb.set_ylabel("% of departed flights ≤")
    axb.set_title("How much delay departed flights absorbed", fontsize=10)
    axb.set_ylim(0, 100)

    # ---- C: O-D served heatmap --------------------------------------------
    axc = fig.add_subplot(gs[0, 1])
    ids = list(v2.TN_VERTIPORTS.keys())
    n = len(ids); idx = {c: i for i, c in enumerate(ids)}
    served = dem[dem.status == "served"]
    Mreq = np.zeros((n, n)); Mser = np.zeros((n, n))
    for _, r in dem.iterrows():
        if r.origin in idx and r.requested_dest in idx:
            Mreq[idx[r.origin], idx[r.requested_dest]] += 1
    for _, r in served.iterrows():
        if r.origin in idx and r.requested_dest in idx:
            Mser[idx[r.origin], idx[r.requested_dest]] += 1
    frac = np.divide(Mser, Mreq, out=np.full_like(Mser, np.nan), where=Mreq > 0)
    im = axc.imshow(frac, cmap="RdYlGn", vmin=0, vmax=1)
    fig.colorbar(im, ax=axc, fraction=0.046, label="fraction served")
    axc.set_xticks(range(n)); axc.set_xticklabels(ids, rotation=90, fontsize=7)
    axc.set_yticks(range(n)); axc.set_yticklabels(ids, fontsize=7)
    for i in range(n):
        for j in range(n):
            if Mreq[i, j] > 0:
                axc.text(j, i, f"{int(Mser[i,j])}/{int(Mreq[i,j])}", ha="center",
                         va="center", fontsize=5.5, color="#111")
    axc.set_xlabel("destination"); axc.set_ylabel("origin")
    axc.set_title("O-D served / requested", fontsize=10)

    # ---- D: arrival-SoC distribution --------------------------------------
    axd = fig.add_subplot(gs[0, 2])
    arr = ex[ex.soc_arr.notna()]
    if len(arr):
        axd.hist(100 * arr.soc_arr.to_numpy(float), bins=20, color="#1baf7a",
                 edgecolor="white")
    axd.axvline(35, color="#c0392b", lw=1.2, ls=":")
    axd.text(35, axd.get_ylim()[1] * 0.9, " ~reserve\n floor", color="#c0392b", fontsize=7.5)
    axd.set_xlabel("arrival SoC [%]"); axd.set_ylabel("flights")
    axd.set_title("Energy margin on arrival", fontsize=10)

    n_serv = int((dem.status == "served").sum())
    n_nd = int((dem.status == "not_departed").sum())
    fig.suptitle(f"Executed-schedule dashboard  ·  {len(dem)} demand flights: "
                 f"{n_serv} served, {n_nd} cancelled  ·  "
                 f"mean dep-delay {dep.dep_delay_s.mean()/60:.1f} min",
                 fontsize=12.5, weight="bold", y=1.06)
    path = os.path.join(outdir, "schedule_dashboard.png")
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"[plot]   wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule", help="external per-agent schedule JSON")
    ap.add_argument("--out", default="out_sched")
    ap.add_argument("--vehicle", default="nasa", choices=list(_BUILDERS))
    ap.add_argument("--dt", type=float, default=4.0)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--no-reposition", action="store_true")
    ap.add_argument("--strategic", default="rbs", choices=list(_STRATEGIC),
                    help="strategic layer: terminal (reactive meter), rbs "
                         "(ration-by-schedule GDP), or none")
    ap.add_argument("--max-ground-delay-min", type=float, default=30.0,
                    help="ground-delay cap before a held flight is cancelled")
    args = ap.parse_args()
    sim, res = run(args.schedule, vehicle=args.vehicle, dt=args.dt,
                   levels=args.levels, reposition=not args.no_reposition,
                   strategic=args.strategic,
                   max_ground_delay_min=args.max_ground_delay_min)
    export(sim, res, args.out)


if __name__ == "__main__":
    main()
