"""Plot data for the paper's terminal-procedure figures (branch terminal-procedures).

Reads the traffic recorded for the animation artifact
(research/docs/terminal_procedure_anim/<run>.json, written by
make_procedure_animation.py) and writes pgfplots-ready .dat tables to
research/figures/data/terminal_procedure/. No simulation is run.

Frames. Geometry and traffic near one vertiport are given in its local frame,
in km: u along the final approach course, outward from the pad (IAF at u = 4),
w across it, positive on the holding-pattern side. Network-wide data are in
the network frame, in km.

    uv run python research/figures/export_procedure_figdata.py
    uv run python research/figures/export_procedure_figdata.py --run tn_vhatt_rbs_proc_s5 --port MBT

Files (prefix = port code):
  geom_<P>_pattern.dat      racetrack centreline (u w)
  geom_<P>_exitwin.dat      exit window = inbound leg (u w)
  geom_<P>_final.dat        pad -> IAF (u w)
  geom_<P>_dep.dat          departure course, first 4 km (u w)
  geom_<P>_rect.dat         protected area: pattern + 700 m (closed polygon)
  geom_<P>_gates.dat        gate A / O: gate point, pre-point (name u w)
  geom_<P>_join.dat         join legs, pre-point -> gate, blank-line separated
  slots_<P>.dat             the 11 level-0 slots at the snapshot time (k u w)
  snap_<P>.dat              aircraft within 18 km at the snapshot
                            (fid u w z stage lvl soc here; here = bound for <P>)
  trails_<P>.dat            their last 3 min (fid u w z stage), one block per aircraft
  profile_<P>.dat           altitude vs distance to the pad for three arrivals
                            (gate A, gate O, overflow level), one block each:
                            (fid r_km z_m t_s stage)
  sequence_<P>.dat          landing sequence over the window, one row per arrival:
                            fid gate maxlvl t_term t_hold t_exit t_final t_land
                            (s from the window start; nan if the stage is skipped)
  net_nodes.dat             vertiports (code x y)
  net_patterns.dat          every vertiport's pattern + final, network frame,
                            blank-line separated
  meta.json                 run, port, snapshot time, stage codes, parameters
Stage codes: 0 departure under cap, 1 en route, 2 descent, 3 terminal routing
(to the gate), 4 holding level 0, 5 holding level 1 (overflow), 6 exit
(pattern -> IAF), 7 final.
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
SRC = os.path.join(ROOT, "research", "docs", "terminal_procedure_anim")
OUT = os.path.join(HERE, "data", "terminal_procedure")
STAGES = ["dep_cap", "enroute", "descent", "term", "hold0", "hold1", "exit", "final"]


def pose(c, s):
    """(u, w) at arc length s on the pattern; mirrors NetworkSim._cpose."""
    Ux, Win, R, Lg = c["Ux"], c["Win"], c["R"], c["Lg"]
    s %= c["Pl"]
    if s < Lg:
        return Ux + Lg - s, Win
    if s < Lg + math.pi * R:
        th = (s - Lg) / R
        return Ux - R * math.sin(th), Win + R - R * math.cos(th)
    if s < 2 * Lg + math.pi * R:
        return Ux + (s - Lg - math.pi * R), Win + 2 * R
    th = (s - 2 * Lg - math.pi * R) / R
    return Ux + Lg + R * math.sin(th), Win + R + R * math.cos(th)


def write(name, rows, header, blocks=False):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(header + "\n")
        if blocks:
            for b in rows:
                for r in b:
                    fh.write(" ".join(fmt(v) for v in r) + "\n")
                fh.write("\n")
        else:
            for r in rows:
                fh.write(" ".join(fmt(v) for v in r) + "\n")


def fmt(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tn_vhatt_rbs_proc_s5")
    ap.add_argument("--port", default="MBT")
    ap.add_argument("--snap", type=float, default=None,
                    help="snapshot time [s]; default: the busiest frame at the port")
    a = ap.parse_args()
    d = json.load(open(os.path.join(SRC, a.run + ".json")))
    os.makedirs(OUT, exist_ok=True)
    P = a.port
    nodes = {n["code"]: n for n in d["nodes"]}
    n = nodes[P]
    c, eu, ew = n["car"], n["eu"], n["ew"]
    U = d["unit_xy_m"]
    km = 1e-3

    def uw(x, y):            # recorded units -> local km
        rx, ry = (x - n["x"]) * U, (y - n["y"]) * U
        return (rx * eu[0] + ry * eu[1]) * km, (rx * ew[0] + ry * ew[1]) * km

    # ---- geometry, local frame ------------------------------------------------
    pat = [tuple(v * km for v in pose(c, s)) for s in
           [i * c["Pl"] / 400 for i in range(401)]]
    write(f"geom_{P}_pattern.dat", pat, "u w")
    win = [tuple(v * km for v in pose(c, s)) for s in
           [i * c["sX"] / 20 for i in range(21)]]
    write(f"geom_{P}_exitwin.dat", win, "u w")
    write(f"geom_{P}_final.dat", [(0.0, 0.0), (d["params"]["iaf_m"] * km, 0.0)], "u w")
    q = math.radians(n["qdr"]) + math.pi - d["params"]["hold_dir"] * 0.5 * math.pi
    dx, dy = math.cos(q), math.sin(q)
    du, dw = dx * eu[0] + dy * eu[1], dx * ew[0] + dy * ew[1]
    write(f"geom_{P}_dep.dat", [(0.0, 0.0), (4 * du, 4 * dw)], "u w")
    a0, a1, b0, b1 = (v * km for v in n["rect"])
    write(f"geom_{P}_rect.dat", [(a0, b0), (a1, b0), (a1, b1), (a0, b1), (a0, b0)], "u w")
    g = n["gates"]
    write(f"geom_{P}_gates.dat",
          [(k, g[k]["gate"][0] * km, g[k]["gate"][1] * km, g[k]["pre"][0] * km,
            g[k]["pre"][1] * km) for k in ("A", "O")], "name u w upre wpre")
    write(f"geom_{P}_join.dat",
          [[(g[k]["pre"][0] * km, g[k]["pre"][1] * km),
            (g[k]["gate"][0] * km, g[k]["gate"][1] * km)] for k in ("A", "O")],
          "u w", blocks=True)

    # ---- traffic at the port ------------------------------------------------
    frames = d["frames"]
    lands = {int(k): v for k, v in d["flights"].items()}   # fid -> [o, d, repo, dest, t_arr]

    def near(row, r_km=18.0):
        u, w = uw(row[1], row[2])
        return math.hypot(u, w) <= r_km

    def at_port(row):
        return lands.get(row[0], [None] * 4)[3] == P and row[4] >= 3

    if a.snap is None:
        best = max(frames, key=lambda fr: sum(1 for r in fr[1] if at_port(r) and near(r)))
        t_snap = best[0]
    else:
        t_snap = min(frames, key=lambda fr: abs(fr[0] - a.snap))[0]
    snap = next(fr for fr in frames if fr[0] == t_snap)[1]
    sn = [r for r in snap if near(r)]
    write(f"snap_{P}.dat", [(r[0], *uw(r[1], r[2]), r[3], r[4], r[8], r[5],
                             int(lands.get(r[0], [None] * 4)[3] == P)) for r in sn],
          "fid u w z stage lvl soc here")
    ids = {r[0] for r in sn}
    tr = {}
    for t, rows in frames:
        if t_snap - 180 <= t <= t_snap:
            for r in rows:
                if r[0] in ids:
                    tr.setdefault(r[0], []).append((r[0], *uw(r[1], r[2]), r[3], r[4]))
    write(f"trails_{P}.dat", list(tr.values()), "fid u w z stage", blocks=True)
    hv = d["params"]["hold_v"]
    slots = []
    for k in range(c["N"]):
        u, w = pose(c, hv * t_snap + k * c["dS"])
        slots.append((k, u * km, w * km))
    write(f"slots_{P}.dat", slots, "k u w")

    # ---- per-arrival histories: profiles and sequence -------------------------
    t0 = d["t0"]
    hist = {}
    for t, rows in frames:
        for r in rows:
            if lands.get(r[0], [None] * 4)[3] == P:
                hist.setdefault(r[0], []).append((t, r))
    seq, cand = [], {"A": None, "O": None, "L1": None}
    for fid, h in hist.items():
        st = [r[4] for _, r in h]
        if 7 not in st or 3 not in st:
            continue                     # not seen from routing to final in the window
        first = lambda s: next((t - t0 for t, r in h if r[4] == s), float("nan"))
        gate = next((("A", "O")[r[9]] for _, r in h if r[9] in (0, 1)), "-")
        lvl = 1 if 5 in st else 0          # flew the overflow level
        t_land = lands[fid][4]
        hold_t = min((x for x in (first(4), first(5)) if not math.isnan(x)), default=float("nan"))
        seq.append((fid, gate, lvl, first(3), hold_t, first(6), first(7),
                    (t_land - t0) if t_land is not None else float("nan")))
        key = "L1" if lvl >= 1 else gate
        if key in cand and cand[key] is None:
            cand[key] = fid
    seq.sort(key=lambda r: r[7])
    write(f"sequence_{P}.dat", seq, "fid gate maxlvl t_term t_hold t_exit t_final t_land")
    prof = []
    for key in ("A", "O", "L1"):
        fid = cand[key]
        if fid is None:
            continue
        prof.append([(fid, math.hypot(*uw(r[1], r[2])), r[3], t - t0, r[4])
                     for t, r in hist[fid] if math.hypot(*uw(r[1], r[2])) <= 20.0])
    write(f"profile_{P}.dat", prof, "fid r z t stage", blocks=True)

    # ---- network-wide ---------------------------------------------------------
    write("net_nodes.dat", [(k, v["x"] * U * km, v["y"] * U * km) for k, v in nodes.items()],
          "code x y")
    blocks = []
    for k, v in nodes.items():
        cc, e1, e2 = v["car"], v["eu"], v["ew"]
        def xy(u, w):
            return ((v["x"] * U + u * e1[0] + w * e2[0]) * km,
                    (v["y"] * U + u * e1[1] + w * e2[1]) * km)
        blocks.append([xy(*pose(cc, s)) for s in [i * cc["Pl"] / 120 for i in range(121)]])
        blocks.append([xy(0, 0), xy(d["params"]["iaf_m"], 0)])
    write("net_patterns.dat", blocks, "x y", blocks=True)

    meta = dict(run=a.run, port=P, t_snap=t_snap, window=[d["t0"], d["t1"]],
                stages=STAGES, profile_fids=cand, params=d["params"],
                carousel=c, n_sequence=len(seq), n_snapshot=len(sn))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print(f"{P} snapshot t={t_snap}s: {len(sn)} aircraft; sequence {len(seq)} arrivals; "
          f"profiles {cand}")


if __name__ == "__main__":
    main()
