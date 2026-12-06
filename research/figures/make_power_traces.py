"""
Mechanical power vs time for representative NYC flights, annotated by phase.

Produced so other ULI tasks can run against the SAME vehicle configuration and
mission assumptions this simulator uses. Emits, per flight, a per-timestep trace
of shaft (mechanical) and pack (electrical) power together with the state that
produced it, plus the configuration block those numbers depend on.

TWO POWER COLUMNS, and why they differ.

  p_drawn_sim_kw  the pack power the SIMULATION actually applied this timestep
                  (Flight.p_now). Integrating it reproduces the sim's energy
                  exactly. This is the authoritative column for cross-task work.
  p_shaft_kw      MECHANICAL (shaft) power, re-evaluated from the vehicle model at
                  each sample's TRUE altitude and airspeed.
  p_drawn_model_kw the electrical power of that same re-evaluation, given so the
                  gap between model and simulation is visible rather than hidden.

The sim's PowerTable is pre-tabulated once at `ac.alt_cruise` (600 m AGL) and uses
single scalars for climb, descent and hover, so it does not track altitude within a
phase; the re-evaluation does. Over these flights the two agree to 0.2-0.6%, which
is the altitude decoupling (bounded at 1.3%) plus timestep discretisation. A run
prints the reconciliation -- if it ever exceeds ~1.5%, suspect segment_of() having
drifted from _advance()/_propagate_approach() rather than a modelling difference.

    python research/figures/make_power_traces.py [network] [schedule] [n_flights]

Outputs to results_power_trace/:
    power_trace_<FID>_<O>-<D>.csv   one row per timestep
    power_traces.png                all flights, phase-shaded
    config_used.json                vehicle + mission configuration
"""
from __future__ import annotations
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "results_power_trace")

from ramsim.networks import load_network                       # noqa: E402
from ramsim.build_models import build_joby, build_aurora_baseline  # noqa: E402
from ramsim.network_sim import (NetworkSim, SimParams, Phase,  # noqa: E402
                                load_agent_schedule, set_operational_altitude)
from ramsim.deconfliction import VertiportCapacityAwareStrategic        # noqa: E402
from ramsim.fleet import AnticipatoryDispatcher                # noqa: E402

# phase label -> how the vehicle is actually being flown, for the annotation
SEGMENT = {
    "vtol_climb":   "vertical take-off (rotor-borne)",
    "accel":        "transition + accelerate",
    "climb":        "wing-borne climb",
    "cruise":       "cruise",
    "descent":      "wing-borne descent",
    "decel":        "decelerate to hover",
    "tma_hold":     "holding (loiter)",
    "approach":     "approach",
    "vtol_descent": "vertical landing (rotor-borne)",
}


def segment_of(sim, f) -> str:
    """Which power regime this timestep is in -- mirrors _advance()'s own branches."""
    if f.phase is Phase.CLIMB:
        if f.dist_done <= 0.0 and f.z < sim.sp.alt_transition_m:
            return "vtol_climb"
        return "accel" if f.in_transition else "climb"
    if f.phase is Phase.APPROACH:
        # _propagate_approach has three segments: a (decelerating) wing-borne
        # descent above the transition altitude, a LEVEL wing-borne deceleration to
        # hover at it, then the rotor-borne vertical descent.
        if f.z > sim.sp.alt_transition_m:
            return "approach"
        return "decel" if f.v > 0.5 else "vtol_descent"
    return f.phase.value


def power_at(m, seg, z_agl, v, bank, roc, rod, alt_trans=None, roc_trans=None):
    """(p_shaft, p_drawn) [W] evaluated at the TRUE altitude of this sample."""
    ac = m.ac
    if seg in ("vtol_climb", "vtol_descent"):
        vs = roc if seg == "vtol_climb" else -rod
        r = m.evaluate(max(z_agl, 1.0), 0.0, 0.0, 0, vs, 0.6, bank=0.0)
    elif seg == "accel":                    # accelerating, climbing power-limited
        roc = roc_trans if roc_trans is not None else 0.0
        g = math.asin(min(roc / max(v, 1e-3), 0.99)) if v > 1e-3 else 0.0
        r = m.evaluate(max(z_agl, 1.0), max(v, 0.3), g, ac.accel_transition,
                       roc, 0.6, bank=bank)
    elif seg == "climb":
        # the sim now flies a VARIABLE-SPEED climb with a power-limited rate, so
        # price it at this sample's actual speed and achievable rate
        roc = roc_trans if roc_trans is not None else ac.roc_wing
        vv = max(v, 1.0)
        r = m.evaluate(max(z_agl, 1.0), vv, math.asin(min(roc / vv, 0.99)), 0, roc,
                       0.6, bank=bank)
    elif seg == "descent":
        r = m.evaluate(max(z_agl, 1.0), ac.v_descent,
                       -math.asin(min(ac.rod_wing / ac.v_descent, 0.5)), 0, -ac.rod_wing,
                       0.6, bank=bank)
    elif seg == "approach":                 # descending at rod_wing, at speed v
        g = -math.asin(min(ac.rod_wing / max(v, 1e-3), 0.5)) if v > ac.rod_wing else 0.0
        r = m.evaluate(max(z_agl, 1.0), max(v, 0.5), g, 0, -ac.rod_wing, 0.6, bank=bank)
    elif seg == "decel":                    # level, bleeding speed off to a hover
        r = m.evaluate(max(z_agl, 1.0), max(v, 0.0), 0.0, 0, 0, 0.6, bank=bank)
    else:                                   # cruise, hold: level, at speed
        r = m.evaluate(max(z_agl, 1.0), max(v, 0.3 * ac.v_cruise), 0.0, 0, 0, 0.6, bank=bank)

    return r["p_shaft"], r["p_drawn"]


def main():
    network = sys.argv[1] if len(sys.argv) > 1 else "nyc"
    vehicle = os.environ.get("TRACE_VEHICLE", "joby").lower()
    schedule = (sys.argv[2] if len(sys.argv) > 2 else
                "examples/schedule_NY_1_vertiport-throughput_converted.json")
    want = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    sched_path = os.path.join(ROOT, schedule)
    net = load_network(network)
    m = (build_aurora_baseline() if vehicle == "aurora"
         else set_operational_altitude(build_joby("current")))
    if vehicle == "aurora":
        set_operational_altitude(m, 0.0, m.ac.alt_cruise)
    ac = m.ac
    with open(sched_path) as f:
        codes = {s[k] for a in json.load(f) for s in a["segments"]
                 for k in ("origin", "destination")}
    alt_by_od, prof_by_od = {}, {}
    jpath = os.path.join(OUT, f"cruise_altitudes_{network}.json")
    if os.path.exists(jpath):
        with open(jpath) as fh:
            doc = json.load(fh)
        v = doc.get("vehicles", {}).get(vehicle, {})
        for k, pr in v.get("profiles", {}).items():
            o, d = k.split("-")
            prof_by_od[(o, d)] = (float(pr["cruise_alt_m"]), float(pr["roc_ms"]),
                                  float(pr["rod_ms"]))
            alt_by_od[(o, d)] = float(pr["cruise_alt_m"])
        band = doc.get("altitude_band_m")
        print(f"  per-O-D profiles: {len(prof_by_od)} pairs from "
              f"{os.path.basename(jpath)}"
              + (f", band {band[0]:.0f}-{band[1]:.0f} m AGL" if band else ""))

    sched, fleet, _ = load_agent_schedule(
        sched_path, code_map={c: c.strip().upper() for c in codes}, model=m, net=net)
    hours = max(t for t, *_ in sched) / 3600.0 + 0.6
    # RANGE-BASED levels, deliberately. With load-balanced assignment a short leg
    # can be pushed to the top flight level when the low ones are busy, climb to
    # it, cruise for fifteen seconds and give the altitude straight back -- a real
    # effect, but a congestion artefact rather than a property of the flight. These
    # traces are meant to represent a STANDARD flight for cross-task use, so the
    # altitude is chosen from the leg, not from who else is airborne.
    sp = SimParams(dt=2.0, record_tracks=False, fleet_size=fleet,
                   fl_assignment="range", profile_by_od=prof_by_od or None,
                   op_field_elev_m=m.env.field_elev,
                   op_cruise_alt_agl_m=ac.alt_cruise)
    sim = NetworkSim(m, sp, seed=1, net=net, strategic=VertiportCapacityAwareStrategic(1.5),
                     dispatcher=AnticipatoryDispatcher())

    traces = collections.defaultdict(list)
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
                ps, pd = power_at(m, seg, f.z, f.v, abs(f.bank), ac.roc_vertical,
                                  ac.rod_vertical, sp.alt_transition_m, rt)
                traces[f.fid].append(dict(
                    t_s=sim.t, segment=seg, phase=f.phase.value, z_agl_m=f.z,
                    v_ms=f.v, bank_deg=math.degrees(f.bank), soc=f.soc,
                    dist_done_km=f.dist_done / 1000.0,
                    p_shaft_kw=ps / 1e3, p_drawn_model_kw=pd / 1e3,
                    p_drawn_sim_kw=f.p_now / 1e3))
        orig_step()

    sim._step = step
    res = sim.run(sched, hours * 3600.0)
    globals()["_LAST"] = (net, m, sp, fleet)

    # pick representatives: spread across leg distance, served flights only, and
    # prefer one that actually held, since holding is its own power regime
    served = {f.fid: f for f in sim.flights
              if f.t_arr is not None and not f.is_reposition and f.fid in traces}
    if not served:
        print("no served flights traced"); return
    held = [f for f in served.values() if f.hold_time > 60]
    by_d = sorted(served.values(), key=lambda f: f.dist_total)
    # de-duplicate on the O-D PAIR, not the flight id: with a short-range vehicle
    # the served set collapses onto a few connections and the shortest, median and
    # longest can all be the same leg.
    picks, seen = [], set()

    def _add(f):
        if f is not None and (f.origin, f.dest) not in seen:
            picks.append(f)
            seen.add((f.origin, f.dest))

    for f in [by_d[0], by_d[len(by_d) // 2], by_d[-1]] + (held[:1] if held else []):
        _add(f)
    for f in by_d:                      # top up from distinct pairs if needed
        if len(picks) >= want:
            break
        _add(f)
    picks = picks[:want]

    os.makedirs(OUT, exist_ok=True)
    cfg = dict(
        vehicle="Joby-class tiltrotor eVTOL (build_joby('current'))",
        network=network, schedule=os.path.basename(schedule), sim_dt_s=sp.dt,
        mtow_kg=getattr(ac, "mass", None), v_cruise_ms=ac.v_cruise,
        v_climb_ms=ac.v_climb, v_descent_ms=ac.v_descent,
        roc_wing_ms=ac.roc_wing, rod_wing_ms=ac.rod_wing,
        roc_vertical_ms=ac.roc_vertical, bank_max_deg=math.degrees(ac.bank_max),
        alt_cruise_agl_m=ac.alt_cruise, field_elev_m=m.env.field_elev,
        alt_transition_m=sp.alt_transition_m, usable_energy_kwh=sim.usable_j / 3.6e6,
        reserve_soc=sim.reserve, hover_power_kw=m.hover_power_w() / 1e3,
        cruise_power_kw=m.cruise_power_w() / 1e3,
        soc_caveat="The `soc` column is an ENERGY COUNTER, not a battery state: "
                   "soc -= p_drawn*dt / usable_energy. The battery model is a fixed "
                   "capacity with a linear open-circuit-voltage line and a constant "
                   "internal resistance -- no temperature, no ageing, no "
                   "rate-dependent capacity, no cell detail. Use the kWh columns, "
                   "not soc, for anything cell-level.",
        note="p_drawn_sim_kw is the pack power the simulation applied (authoritative; "
             "integrates to its energy exactly). p_shaft_kw and p_drawn_model_kw are a "
             "re-evaluation of the vehicle model at the sample's true altitude and "
             "airspeed; they agree with the sim to 0.2-0.6%, the residual being the "
             "PowerTable's single tabulated cruise altitude plus discretisation.")
    with open(os.path.join(OUT, f"config_used_{vehicle}.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"vtol_climb": "#c1443c", "climb": "#e08a2e", "cruise": "#2f7d6d",
               "descent": "#3f6fb5", "tma_hold": "#7a4fa3", "approach": "#9a7b2f",
               "decel": "#1f8a9e", "accel": "#d4731f", "vtol_descent": "#8c3b58"}
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.7 * len(picks)), sharex=False)
    if len(picks) == 1:
        axes = [axes]

    print(f"\n  {network} / {os.path.basename(schedule)} -- representative flights\n")
    for ax, f in zip(axes, picks):
        tr = traces[f.fid]
        t0 = tr[0]["t_s"]
        name = f"{vehicle}_{f.fid}_{f.origin}-{f.dest}"
        path = os.path.join(OUT, f"power_trace_{name}.csv")
        cols = ["t_s", "t_rel_s", "segment", "phase", "z_agl_m", "v_ms", "bank_deg",
                "soc", "dist_done_km", "p_shaft_kw", "p_drawn_model_kw",
                "p_drawn_sim_kw"]
        with open(path, "w") as fh:
            fh.write(",".join(cols) + "\n")
            for r in tr:
                r = dict(r, t_rel_s=r["t_s"] - t0)
                fh.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                                  for c in cols) + "\n")

        ts = [r["t_s"] - t0 for r in tr]
        ps = [r["p_shaft_kw"] for r in tr]
        # shade each contiguous segment and label it once
        start, cur = 0, tr[0]["segment"]
        spans = []
        for i, r in enumerate(tr + [None]):
            if r is None or r["segment"] != cur:
                spans.append((ts[start], ts[min(i, len(ts) - 1)], cur))
                if r is not None:
                    start, cur = i, r["segment"]
        for li, (a, b, seg) in enumerate(spans):
            ax.axvspan(a, b, color=colours.get(seg, "#999"), alpha=0.16, lw=0)
            if b - a > 0.07 * (ts[-1] - ts[0]):
                ax.text((a + b) / 2, max(ps) * (1.03 + 0.09 * (li % 2)),
                        SEGMENT[seg].split(" (")[0], ha="center", va="bottom",
                        fontsize=7, color=colours.get(seg, "#555"))
        ax.plot(ts, ps, lw=1.6, color="#111")
        ax.set_ylabel("shaft power [kW]", fontsize=9)
        ax.set_title(f"{f.origin} → {f.dest}   {f.dist_total/1000:.0f} km   "
                     f"flight {f.fid}   {(f.t_arr - f.t_dep_actual)/60:.1f} min   "
                     f"{f.energy_j/3.6e6:.1f} kWh   SoC {f.soc_arr*100:.0f}% on arrival",
                     fontsize=9.5, loc="left")
        ax.set_ylim(0, max(ps) * 1.32)
        ax.grid(alpha=0.25)
        ax.set_xlabel("time since take-off [s]", fontsize=9)

        tot = collections.Counter()
        for r in tr:
            tot[r["segment"]] += sp.dt
        e = {s: sum(r["p_shaft_kw"] * sp.dt for r in tr if r["segment"] == s) / 3600.0
             for s in tot}
        print(f"  flight {f.fid}: {f.origin}->{f.dest}  {f.dist_total/1000:5.1f} km  "
              f"{(f.t_arr-f.t_dep_actual)/60:4.1f} min  {f.energy_j/3.6e6:5.1f} kWh")
        for s in sorted(tot, key=lambda k: -tot[k]):
            print(f"      {SEGMENT[s]:32s} {tot[s]:5.0f} s  "
                  f"{e[s]:6.2f} kWh mech  ({100*e[s]/max(sum(e.values()),1e-9):4.1f}%)")
        e_sim = sum(r["p_drawn_sim_kw"] for r in tr) * sp.dt / 3600.0
        e_mod = sum(r["p_drawn_model_kw"] for r in tr) * sp.dt / 3600.0
        print(f"      pack energy: sim {e_sim:5.1f} kWh | model re-eval {e_mod:5.1f} kWh"
              f"  ({100*(e_mod-e_sim)/max(e_sim,1e-9):+5.1f}%)")
        print(f"      -> {path}")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"power_traces_{vehicle}_operational.png"), dpi=170)
    print(f"\n  wrote {OUT}/power_traces_{vehicle}_operational.png")

    # ---- the same legs flown CLEAN: one aircraft, empty network -------------
    # The operational view shows what the schedule does to a flight -- holding for
    # a busy pad, a level chosen by congestion. The clean view shows what the
    # AIRCRAFT does on that leg. The battery team needs the second to size a cell
    # and the first to know what the duty cycle really looks like.
    clean = {}
    for f in picks:
        sim2 = NetworkSim(m, SimParams(dt=2.0, record_tracks=False,
                                       fl_assignment="range",
                                       profile_by_od=prof_by_od or None,
                                       op_field_elev_m=m.env.field_elev,
                                       op_cruise_alt_agl_m=ac.alt_cruise),
                          seed=1, net=net)
        tr2 = []
        orig2 = sim2._step

        def step2(_s=sim2, _t=tr2):
            for g in _s.flights:
                if g.phase in (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT,
                               Phase.TMA_HOLD, Phase.APPROACH):
                    sg = segment_of(_s, g)
                    rt = None
                    if sg == "accel":
                        rt = _s.pt.transition_out(g.v, g.z)[1]
                    elif sg == "climb":
                        rt = _s.pt.climb_at(g.v, g.z)[1]
                    ps2, pd2 = power_at(m, sg, g.z, g.v, abs(g.bank), ac.roc_vertical,
                                        ac.rod_vertical, _s.sp.alt_transition_m, rt)
                    _t.append(dict(t_s=_s.t, segment=sg, phase=g.phase.value,
                                   z_agl_m=g.z, v_ms=g.v,
                                   bank_deg=math.degrees(g.bank), soc=g.soc,
                                   dist_done_km=g.dist_done / 1000.0,
                                   p_shaft_kw=ps2 / 1e3, p_drawn_model_kw=pd2 / 1e3,
                                   p_drawn_sim_kw=g.p_now / 1e3))
            orig2()

        sim2._step = step2
        sim2.run([(0.0, f.origin, f.dest, 0.95)], 7200.0)
        clean[f.fid] = (tr2, sim2.flights[0])

    fig2, axes2 = plt.subplots(len(picks), 1, figsize=(11, 2.7 * len(picks)))
    if len(picks) == 1:
        axes2 = [axes2]
    print("\n  clean (single aircraft, empty network):")
    for ax, f in zip(axes2, picks):
        tr2, g = clean[f.fid]
        if not tr2:
            continue
        t0 = tr2[0]["t_s"]
        ts = [r["t_s"] - t0 for r in tr2]
        ps = [r["p_shaft_kw"] for r in tr2]
        start, cur, spans = 0, tr2[0]["segment"], []
        for i, r in enumerate(tr2 + [None]):
            if r is None or r["segment"] != cur:
                spans.append((ts[start], ts[min(i, len(ts) - 1)], cur))
                if r is not None:
                    start, cur = i, r["segment"]
        for li, (a, b, seg) in enumerate(spans):
            ax.axvspan(a, b, color=colours.get(seg, "#999"), alpha=0.16, lw=0)
            if b - a > 0.07 * (ts[-1] - ts[0]):
                ax.text((a + b) / 2, max(ps) * (1.03 + 0.09 * (li % 2)),
                        SEGMENT[seg].split(" (")[0], ha="center", va="bottom",
                        fontsize=7, color=colours.get(seg, "#555"))
        ax.plot(ts, ps, lw=1.6, color="#111")
        ax.set_ylabel("shaft power [kW]", fontsize=9)
        ax.set_xlabel("time since take-off [s]", fontsize=9)
        ax.set_ylim(0, max(ps) * 1.32)
        ax.grid(alpha=0.25)
        cr = alt_by_od.get((g.origin, g.dest))
        ax.set_title(f"{g.origin} \u2192 {g.dest}   {g.dist_total/1000:.0f} km   "
                     f"{(g.t_arr - g.t_dep_actual)/60:.1f} min   "
                     f"{g.energy_j/3.6e6:.1f} kWh pack   "
                     f"{sum(r['p_shaft_kw'] for r in tr2)*sp.dt/3600:.1f} kWh shaft"
                     + (f"   cruise {cr:.0f} m" if cr else "") + "   (no holding)",
                     fontsize=9.5, loc="left")
        hold_s = sum(sp.dt for r in traces[f.fid] if r["segment"] == "tma_hold")
        print(f"    {g.origin}->{g.dest:5s} clean {g.energy_j/3.6e6:5.1f} kWh "
              f"{(g.t_arr-g.t_dep_actual)/60:5.1f} min | operational "
              f"{f.energy_j/3.6e6:5.1f} kWh {(f.t_arr-f.t_dep_actual)/60:5.1f} min "
              f"({hold_s/60:.1f} min holding)")
        with open(os.path.join(OUT, f"power_trace_{vehicle}_clean_"
                               f"{g.fid}_{g.origin}-{g.dest}.csv"), "w") as fh:
            fh.write(",".join(cols) + "\n")
            for r in tr2:
                r = dict(r, t_rel_s=r["t_s"] - t0)
                fh.write(",".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])
                                  for c in cols) + "\n")
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUT, f"power_traces_{vehicle}_clean.png"), dpi=170)
    print(f"\n  wrote {OUT}/power_traces_{vehicle}_clean.png and config_used.json")


if __name__ == "__main__":
    main()
