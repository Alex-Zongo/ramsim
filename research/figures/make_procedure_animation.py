"""Record traffic for the terminal-procedure animation (branch terminal-procedures).

Runs one strategic-comparison day (scheduler_risk configuration: 130 flights/h,
6 h, dt 4 s) and samples every airborne aircraft over a steady-state window,
labelled with its stage in the terminal procedure, plus the procedure geometry
of every vertiport and the losses of separation in the window. Output: one JSON
per run in research/docs/terminal_procedure_anim/, read by index.html there.

    uv run python research/figures/make_procedure_animation.py            # all four runs
    uv run python research/figures/make_procedure_animation.py --t0 7200 --t1 12600
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "research", "docs", "terminal_procedure_anim")

# stage codes, shared with index.html
# (v2 procedure: HOLD2 is the overflow level, EXIT the leg from the pattern to the IAF)
DEP_CAP, ENROUTE, DESCENT, TERM, HOLD, HOLD2, EXIT, FINAL = range(8)
RUNS = [("tn_vhatt", "terminal", True), ("tn_vhatt", "rbs", True),
        ("tn_vhatt", "terminal", False), ("tn_vhatt", "rbs", False)]


def stage(sim, f, Phase):
    p = f.phase
    if p == Phase.TMA_HOLD:
        if sim.sp.terminal_procedure and f.slot is not None and f.slot[1] > 0:
            return HOLD2
        return HOLD
    if p == Phase.APPROACH:
        return FINAL if f.appr_leg == 1 else EXIT
    if f.term_wps:
        return TERM
    if (p in (Phase.CLIMB, Phase.CRUISE) and sim.sp.terminal_procedure
            and not (f.dep_clear and f.dep_capfree)):
        return DEP_CAP
    if p == Phase.DESCENT:
        return DESCENT
    return ENROUTE


def record(args):
    network, strat, proc, seed, t0, t1, every = args
    from ramsim.networks import load_network
    from ramsim.network_sim import (Flight, NetworkSim, Phase, SimParams,
                                    build_schedule, set_operational_altitude)
    from ramsim.build_models import build_joby
    from ramsim.fleet import AnticipatoryDispatcher
    from ramsim.deconfliction import (RationBySchedule, RightOfWayMVP,
                                      VertiportCapacityAwareStrategic,
                                      MeteringFixCapacityAwareStrategic)
    if proc:
        os.environ["RAMSIM_TERMINAL_PROC"] = "1"   # procedure leg-energy tables
    else:
        os.environ["RAMSIM_TERMINAL_PROC"] = "0"
    S = {"terminal": VertiportCapacityAwareStrategic, "rbs": RationBySchedule,
         "scm2": MeteringFixCapacityAwareStrategic}
    hours = 6.0
    m = set_operational_altitude(build_joby())
    net = load_network(network)
    sched = build_schedule(rate_per_hr=130.0, hours=hours,
                           max_leg_km=m.max_range_km(soc0=0.90),
                           net=net, seed=seed, routed=bool(net.routes))
    if isinstance(sched, tuple):
        sched = sched[0]
    net = load_network(network)
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False, terminal_procedure=proc),
                     seed=1, net=net, strategic=S[strat](), tactical=RightOfWayMVP(),
                     dispatcher=AnticipatoryDispatcher())
    sim.start(list(sched))
    air = (Phase.CLIMB, Phase.CRUISE, Phase.DESCENT, Phase.TMA_HOLD, Phase.APPROACH)
    frames, meta = [], {}
    next_t = t0
    while sim.t <= t1:
        sim.step()
        if sim.t < next_t:
            continue
        next_t += every
        prio = set().union(*(n.priority_wait for n in sim.nodes.values()))
        rows = []
        for f in sim.flights:
            if f.phase not in air:
                continue
            flag = (1 if (f.fid in prio or f.reserve_priority or f.diverting) else 0) \
                | (2 if f.soc < sim.reserve else 0)
            sl = f.slot if (proc and f.slot is not None) else None
            rows.append([f.fid, round(f.x / 10), round(f.y / 10), round(f.z),
                         stage(sim, f, Phase), round(100 * f.soc), flag,
                         sl[2] if sl else -1, sl[1] if sl else -1,
                         {"A": 0, "O": 1}.get(f.slot_gate, -1) if f.term_wps else -1,
                         1 if (proc and sim._join_fixed(f)) else 0])
            if f.fid not in meta:
                meta[f.fid] = [f.origin, f.dest0 or f.dest, int(f.is_reposition)]
            else:
                meta[f.fid][1] = f.dest0 or f.dest
        frames.append([round(sim.t), rows])
    # final destinations (a diversion overwrites dest)
    for f in sim.flights:
        if f.fid in meta:
            meta[f.fid].append(f.dest)
            meta[f.fid].append(round(f.t_arr) if f.t_arr is not None else None)

    ev = [e for e in sim.events if t0 <= e["t"] <= t1 + every]
    los = [[round(e["t"]), round(e["x"] / 10), round(e["y"] / 10), round(e["z"]),
            e["fid"], e.get("other"), e.get("phase_a", e["phase"]), e.get("phase_b", "")]
           for e in ev if e["kind"] == "intrusion"]
    pri = [[round(e["t"]), e["fid"], e["kind"]] for e in ev
           if e["kind"] in ("priority_wait", "hold_exhausted", "reserve_priority",
                            "gate_overflow")]

    nodes = []
    for c, n in sim.nodes.items():
        d = dict(code=c, x=round(n.x / 10), y=round(n.y / 10))
        if proc:
            cz = sim._carousel(n)
            d.update(qdr=round(math.degrees(n.appr_qdr), 3),
                     iaf=[round(n.iaf_x / 10), round(n.iaf_y / 10)],
                     eu=list(cz["eu"]), ew=list(cz["ew"]),
                     car={k: cz[k] for k in ("Ux", "Win", "R", "Lg", "Pl", "N", "dS", "J", "sX")},
                     gates={k: dict(s=v["s"], gate=list(v["gate"]), pre=list(v["pre"]))
                            for k, v in cz["gates"].items()},
                     rect=list(cz["rect"]))
        nodes.append(d)
    sp = sim.sp
    out = dict(
        network=network, strategic=strat, procedure=proc, seed=seed, t0=t0, t1=t1,
        every=every, unit_xy_m=10, reserve=round(100 * sim.reserve, 1),
        params=dict(iaf_m=sp.iaf_dist_m, term_radius_m=sp.term_radius_m,
                    hold_alt_m=sp.hold_alt_agl_m, app_alt_m=sim._app_alt(),
                    dep_cap_m=sp.hold_alt_agl_m - sp.sep_vertical_m,
                    sep_lat_m=sp.sep_lateral_m, sep_vert_m=sp.sep_vertical_m,
                    hold_R_m=sim.hold_R, hold_Lg_m=sim.hold_Lg,
                    hold_off_m=sp.hold_side_offset_lat * sp.sep_lateral_m,
                    interlock_m=sp.pad_interlock_lat * sp.sep_lateral_m,
                    dep_turn_m=2.0 * sp.sep_lateral_m,
                    alt_trans_m=sp.alt_transition_m,
                    hold_dir=sp.hold_direction, hold_v=sim.hold_v,
                    levels=sp.term_stack_levels, fixed_m=sp.term_fixed_m),
        nodes=nodes, flights={str(k): v for k, v in meta.items()},
        frames=frames, los=los, events=pri)
    name = f"{network}_{strat}_{'proc' if proc else 'base'}_s{seed}.json"
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    return name, len(frames), sum(len(r) for _, r in frames), len(los)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--t0", type=float, default=7200.0)
    ap.add_argument("--t1", type=float, default=12600.0)
    ap.add_argument("--every", type=float, default=8.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, s, p, a.seed, a.t0, a.t1, a.every) for n, s, p in RUNS]
    with ProcessPoolExecutor(len(jobs)) as ex:
        for name, nf, ns, nl in ex.map(record, jobs):
            print(f"{name}: {nf} frames, {ns} samples, {nl} LoS")


if __name__ == "__main__":
    main()
