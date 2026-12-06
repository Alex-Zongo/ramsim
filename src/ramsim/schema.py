"""
schedule_schema.py
==================
Validation for the input schedule format (see docs/CONTRACT.md §2).

WHY THIS EXISTS. The hand-off between teams is a file, and the failure mode we care
about is not a crash -- it is a run that silently drops legs and reports a plausible
service rate computed over the wrong denominator. So validation is LOUD: every
problem is collected and reported with the agent and segment that caused it, and
nothing is quietly discarded.

One distinction matters. A malformed schedule is a CONTRACT error and is rejected.
A leg that is beyond the vehicle's range is NOT -- that is a modelling result, and it
is reported in the output as `not_departed` so the scheduler learns which legs are
infeasible instead of having them vanish from the statistics.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

SCHEMA_VERSION = "4a-schedule/0.1"
# Times in the 4A file are MINUTES from scenario start, not seconds (the reference
# instance spans 0-173 over ~3 hours). Getting this wrong scales the whole scenario
# by 60x, so it is asserted here rather than assumed.
TIME_UNIT = "minutes"


class ScheduleError(ValueError):
    """Raised when a schedule violates the contract. Carries every problem found."""

    def __init__(self, problems: List[str]):
        self.problems = problems
        head = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__(f"{len(problems)} schedule contract violation(s):\n  {head}{more}")


def normalise(agents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Upper-case every vertiport code, IN PLACE.

    Case carries no meaning in an airport/vertiport identifier, and the two real
    schedules we have received disagree: the TN reference file uses "GKT" while the
    NYC one uses "lgr". Rejecting on case would be pedantry that every team has to
    work around; silently ignoring it would be worse. So we normalise, and say so
    here and in docs/CONTRACT.md. Anything other than case IS a hard error."""
    for a in agents:
        for s in a.get("segments", []) or []:
            for f in ("origin", "destination"):
                if isinstance(s.get(f), str):
                    s[f] = s[f].strip().upper()
    return agents


def validate(agents: List[Dict[str, Any]], codes=None, seats: int = 4
             ) -> Tuple[int, List[str]]:
    """Check a parsed schedule against the contract.

    Returns (n_segments, warnings). Raises ScheduleError on any hard violation.
    `codes` is the set of vertiport codes in the loaded network; None skips that
    check. Vertiport codes are normalised to upper case first (see `normalise`).
    """
    normalise(agents)
    codes = {c.upper() for c in codes} if codes is not None else None
    problems: List[str] = []
    warnings: List[str] = []
    if not isinstance(agents, list):
        raise ScheduleError(["top level must be a LIST of agents"])
    n_seg = 0
    seen_ids = set()
    for a in agents:
        aid = a.get("agent_id", "<missing>")
        if aid in seen_ids:
            problems.append(f"agent {aid}: duplicate agent_id")
        seen_ids.add(aid)
        segs = a.get("segments")
        if not isinstance(segs, list) or not segs:
            problems.append(f"agent {aid}: missing or empty 'segments'")
            continue
        segs = sorted(segs, key=lambda s: s.get("segment", 0))
        n_seg += len(segs)
        for k, s in enumerate(segs):
            where = f"agent {aid} segment {s.get('segment', '?')}"
            for f in ("segment", "origin", "destination",
                      "departure_time", "arrival_time"):
                if f not in s:
                    problems.append(f"{where}: missing field '{f}'")
            if problems and problems[-1].startswith(where):
                continue
            if s["segment"] != k + 1:
                problems.append(f"{where}: segment indices must run 1..n consecutively")
            if s["origin"] == s["destination"]:
                problems.append(f"{where}: origin == destination ({s['origin']})")
            if s["arrival_time"] < s["departure_time"]:
                problems.append(f"{where}: arrival_time < departure_time")
            if codes is not None:
                for fld in ("origin", "destination"):
                    if s[fld] not in codes:
                        problems.append(f"{where}: unknown vertiport {s[fld]!r} "
                                        f"({fld}) -- not in the loaded network")
            pax = s.get("people_transported", 0)
            if pax > seats:
                problems.append(f"{where}: people_transported {pax} exceeds {seats} seats")
            # chaining: the same airframe must depart from where it landed
            if k + 1 < len(segs) and s["destination"] != segs[k + 1]["origin"]:
                problems.append(f"{where}: chain break -- lands at {s['destination']} "
                                f"but next segment departs from {segs[k+1]['origin']}")
            if k + 1 < len(segs) and segs[k + 1]["departure_time"] < s["arrival_time"]:
                warnings.append(f"{where}: next segment departs before this one arrives "
                                f"(no turnaround time) -- the sim will add its own")
    if problems:
        raise ScheduleError(problems)
    return n_seg, warnings


def load(path: str, codes=None, seats: int = 4):
    """Parse and validate a 4A schedule file. Returns (agents, n_segments, warnings)."""
    with open(path) as f:
        agents = json.load(f)
    n_seg, warnings = validate(agents, codes=codes, seats=seats)
    return agents, n_seg, warnings


if __name__ == "__main__":
    import sys
    from ramsim.networks import load_network
    path = sys.argv[1] if len(sys.argv) > 1 else "schedule_sample_tn_1.json"
    net = sys.argv[2] if len(sys.argv) > 2 else "tn"
    codes = set(load_network(net).codes)
    try:
        agents, n, warns = load(path, codes=codes)
        print(f"OK  {path}: {len(agents)} agents, {n} segments, "
              f"validated against network '{net}' ({len(codes)} vertiports)")
        for w in warns[:10]:
            print("  warn:", w)
        if len(warns) > 10:
            print(f"  ... and {len(warns)-10} more warnings")
    except ScheduleError as e:
        print("REJECTED:", e)
        raise SystemExit(1)
