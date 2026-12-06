"""Where the terminal procedure's remaining losses of separation happen.

Runs one scheduler_risk configuration with the procedure on and prints every
intrusion with both aircraft's state in the frame of the nearest vertiport
(u toward the IAF, w toward the holding pattern) and their procedure flags.

    RAMSIM_TERMINAL_PROC=1 uv run python research/sweeps/procedure_los_detail.py routed terminal 5
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)
import scheduler_risk as sr                                   # noqa: E402
import ramsim.network_sim as ns                                # noqa: E402

net = {"direct": "tn_vhatt", "routed": "tn_vhatt_routed"}[sys.argv[1]]
strat, seed = sys.argv[2], int(sys.argv[3])
os.environ["RAMSIM_TERMINAL_PROC"] = "1"
rows = []
orig = ns.NetworkSim._event


def ev(self, kind, f, **extra):
    if kind == "intrusion":
        g = next(x for x in self.flights if x.fid == extra["other"])
        n = min(self.nodes.values(), key=lambda n: math.hypot(f.x - n.x, f.y - n.y))
        def st(a):
            u, w = self._uw(n, a.x, a.y)
            tag = a.phase.value
            if a.term_wps:
                tag += "/join" + ("" if a.slot is None else f"[{a.slot[1]},{a.slot_gate}]")
            if a.phase is ns.Phase.APPROACH:
                tag += f"/leg{a.appr_leg}"
            if a.phase is ns.Phase.CLIMB:
                tag += "/capped" if not a.dep_clear else "/free"
            rel = ("o" if a.origin == n.code else ("d" if a.dest == n.code else "x")) + "->" + a.dest
            return f"{tag:24s}{rel} u={u/1e3:6.1f} w={w/1e3:6.1f} z={a.z:4.0f} v={a.v:4.1f}"
        rows.append(f"{self.t:6.0f} {n.code:4s} sep={extra['sep_m']:4.0f}/{extra['sep_z_m']:3.0f}  A: {st(f)}  B: {st(g)}")
    return orig(self, kind, f, **extra)


ns.NetworkSim._event = ev
sr.one((net, sys.argv[1], strat, seed, 130.0))
print("\n".join(rows))
print(len(rows), "intrusions")
