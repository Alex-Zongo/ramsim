"""
Convert a POR-C online-controller schedule into the Task 4A segment format.

Task 4A has produced a second, richer output format (an online re-planning trace:
steps, requests, accept/reject decisions, and `final_flight_paths` = what was
actually flown). Only the last of those is a schedule in our sense, so this reads
`final_flight_paths` and emits the per-agent segment format documented in
docs/CONTRACT.md.

    python research/ingest/convert_porc.py examples/schedule_NY_1_vertiport-throughput.json

It also reports the FILED throughput per vertiport, because that is the property
this particular schedule was generated to satisfy (5 operations per 15 minutes per
vertiport) and it is worth checking the file against its own claim before running
anything.

Field mapping:   o -> origin   d -> destination   T -> departure_time [min]
                 L -> arrival_time [min]          pax -> people_transported
"""
from __future__ import annotations
import collections
import json
import os
import sys


def convert(doc: dict) -> list:
    """final_flight_paths -> the per-agent segment format."""
    out = []
    for i, (agent, path) in enumerate(sorted(doc["final_flight_paths"].items())):
        segs = []
        for k, leg in enumerate(path.get("legs", []), start=1):
            segs.append({
                "segment": k,
                "origin": leg["o"].upper(),
                "destination": leg["d"].upper(),
                "departure_time": int(leg["T"]),
                "arrival_time": int(leg["L"]),
                "people_transported": int(leg.get("pax", 0)),
            })
        if segs:
            out.append({"agent_id": i, "segments": segs})
    return out


def throughput(agents: list, bin_min: int = 15) -> dict:
    """Movements (departures + arrivals) per vertiport per bin, as FILED."""
    per = collections.defaultdict(collections.Counter)
    for a in agents:
        for s in a["segments"]:
            per[s["origin"]][s["departure_time"] // bin_min] += 1
            per[s["destination"]][s["arrival_time"] // bin_min] += 1
    return per


def main(path: str) -> int:
    with open(path) as f:
        doc = json.load(f)
    if "final_flight_paths" not in doc:
        print(f"{path}: not a POR-C file (no final_flight_paths)", file=sys.stderr)
        return 1
    agents = convert(doc)
    n_seg = sum(len(a["segments"]) for a in agents)
    out = os.path.splitext(path)[0] + "_converted.json"
    with open(out, "w") as f:
        json.dump(agents, f, indent=1)

    print(f"{doc.get('instance', {}).get('name', path)}")
    s = doc.get("summary", {})
    if s:
        print(f"  4A reports: {s.get('passengers_served')}/{s.get('total_demand')} pax "
              f"({s.get('service_rate_pct')}%), {s.get('n_flights')} flights, "
              f"{s.get('accepted')} accepted / {s.get('rejected')} rejected")
    print(f"  converted:  {len(agents)} agents, {n_seg} segments -> {out}")

    per = throughput(agents)
    cap = 5                      # the schedule's stated design target per 15 min
    print(f"\n  FILED throughput per vertiport (movements per 15 min, cap {cap}):")
    worst = []
    for vp in sorted(per):
        c = per[vp]
        peak = max(c.values()); mean = sum(c.values()) / max(len(c), 1)
        over = sum(1 for v in c.values() if v > cap)
        worst.append((peak, vp))
        flag = f"  <-- {over} bin(s) over cap" if over else ""
        print(f"    {vp:5s} peak {peak:2d}  mean {mean:4.1f}  bins used {len(c):2d}{flag}")
    tot_over = sum(1 for vp in per for v in per[vp].values() if v > cap)
    print(f"\n  bins exceeding {cap} movements/15 min: {tot_over}"
          f"   (peak anywhere: {max(worst)[0]} at {max(worst)[1]})")
    return 0


if __name__ == "__main__":
    p = (sys.argv[1] if len(sys.argv) > 1
         else "examples/schedule_NY_1_vertiport-throughput.json")
    raise SystemExit(main(p))
