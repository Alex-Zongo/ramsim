"""
opensky_ingest.py
=================
Pull REAL rotorcraft (helicopter) ADS-B activity around the Tennessee vertiports
from the OpenSky Network historical database, and turn it into (a) a per-flight
schedule the simulator can fly and (b) a trajectory overlay + an activity summary.

WHY (see docs/ASSUMPTIONS.md §4): there is no UAM separation standard and
no clean helicopter O-D shuttle traffic between these ten regional airports, so the
value here is REALISM/VALIDATION — real rotorcraft traffic density and encounter
geometry to back our demand/separation assumptions, plus real trajectories to overlay
in the viewer. Expect sparse point-to-point O-D between the exact airports; most TN
rotorcraft is EMS / law-enforcement / Smokies tours, and helicopters fly low where
ADS-B receiver coverage is patchier.

REQUIREMENTS (you run this — I cannot authenticate):
  1. An OpenSky *academic* account. Since March 2026, OpenSky uses OAuth2 (basic
     username/password is retired): on the Account page, create an API client to
     get a client_id / client_secret, and request historical-DB access at
     https://opensky-network.org/my-opensky/request-data
  2. Install `pyopensky` (the OpenSky DB wrapper):
         uv pip install pyopensky
     NOTE: we deliberately do NOT use the `traffic` library. traffic <= 2.13 does
     `from pandas.core.internals.blocks import DatetimeTZBlock` at import time, and
     pandas 3.0 removed that class, so `import traffic` fails outright on a modern
     pandas. pyopensky returns plain DataFrames and works fine; this module does its
     own flight segmentation (see `_split_flights`) to replace what traffic provided.
  3. Put credentials in pyopensky's settings.conf (find the folder, then write it):
         uv run python -c "from pyopensky.config import opensky_config_dir; print(opensky_config_dir)"
         # in <that folder>/settings.conf:
         #   [default]
         #   client_id = ...
         #   client_secret = ...
     (see https://mode-s.org/pyopensky/credentials.html)

USAGE (sample SEVERAL DAYS of daylight — one day is not enough, legs are sparse):
    # pilot: validate auth + yield on two days (a Saturday and a weekday)
    uv run python opensky_ingest.py --start 2026-08-15 --days 1 --out out_pilot_sat
    uv run python opensky_ingest.py --start 2026-08-19 --days 1 --out out_pilot_wed

    # scale, only if the pilot yields: two weeks of daylight windows
    uv run python opensky_ingest.py --start 2026-08-09 --days 14 \
        --from-utc 11 --to-utc 24 --snap-km 8 --out out_opensky
"""
from __future__ import annotations
import argparse
import math
import os

import ramsim.evtol_dynamics_v2 as v2

# Common rotorcraft ICAO typecodes seen over the US (extend as needed). Used to
# filter the OpenSky aircraft database down to helicopters.
ROTORCRAFT_TYPES = {
    "EC30", "EC35", "EC45", "EC20", "AS50", "AS55", "AS65", "H125", "H130",
    "H135", "H145", "H155", "H160", "B06", "B06T", "B407", "B412", "B429",
    "B430", "B505", "R22", "R44", "R66", "S76", "S92", "A109", "A119", "A139",
    "A169", "MD52", "MD60", "H500", "EN28", "GAZL", "UH60", "H60", "S70",
}


def _vertiports():
    """{code: (lat, lon)} for the TN network."""
    return {c: (d["lat"], d["lon"]) for c, d in v2.TN_VERTIPORTS.items()}


def _bbox(vps, margin_deg=0.25):
    lats = [la for la, _ in vps.values()]; lons = [lo for _, lo in vps.values()]
    return (min(lats) - margin_deg, max(lats) + margin_deg,
            min(lons) - margin_deg, max(lons) + margin_deg)   # (S, N, W, E)


def _nearest_vertiport(lat, lon, vps, max_km):
    """Nearest vertiport code within max_km, else None."""
    best, bd = None, 1e18
    for c, (la, lo) in vps.items():
        d = v2.haversine_km((lat, lon), (la, lo))
        if d < bd:
            bd, best = d, c
    return best if bd <= max_km else None


def _to_xy(lat, lon, lat0, lon0):
    """Equirectangular lat/lon -> local x,y in km (fine over a few hundred km)."""
    import numpy as np
    R = 6371.0088
    x = np.radians(np.asarray(lon) - lon0) * R * math.cos(math.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * R
    return x, y


def _alt_col(df):
    """First available altitude column, in METRES.

    UNITS: the OpenSky database stores `geoaltitude`/`baroaltitude` in metres, so
    there is NO conversion here. (The `traffic` library converts them to feet on
    the way out, which is why the previous version of this function divided by
    0.3048 -- doing that to raw pyopensky data would inflate every vertical gap
    by 3.3x and corrupt the encounter statistics.)"""
    for c in ("geoaltitude", "baroaltitude"):
        if c in df.columns and df[c].notna().any():
            return df[c].astype(float)
    return None


def corridor_traffic(flights, vps, out, corridor_km=5.0):
    """How much rotorcraft traffic SHARES each vertiport-pair corridor.

    When true O-D legs are sparse (the expected case here), this is the useful
    signal: for each vertiport pair, count the distinct rotorcraft that came within
    `corridor_km` of the straight segment joining them. That measures conflict
    EXPOSURE per corridor without requiring an aircraft to land at either end."""
    import itertools
    import numpy as np, pandas as pd
    if not flights:
        return pd.DataFrame()
    lat0 = float(np.mean([la for la, _ in vps.values()]))
    lon0 = float(np.mean([lo for _, lo in vps.values()]))
    P = {c: _to_xy(la, lo, lat0, lon0) for c, (la, lo) in vps.items()}
    tracks = []
    for fl in flights:
        g = fl.data.dropna(subset=["latitude", "longitude"])
        if len(g) < 5:
            continue
        x, y = _to_xy(g.latitude.values, g.longitude.values, lat0, lon0)
        tracks.append(np.column_stack([x, y]))
    rows = []
    for a, b in itertools.combinations(sorted(vps), 2):
        ax, ay = float(P[a][0]), float(P[a][1])
        bx, by = float(P[b][0]), float(P[b][1])
        seg = np.array([bx - ax, by - ay]); L2 = float(seg @ seg)
        if L2 <= 0:
            continue
        n_ac = 0
        for pts in tracks:                      # perpendicular distance to segment
            w = pts - np.array([ax, ay])
            t = np.clip((w @ seg) / L2, 0.0, 1.0)
            proj = np.array([ax, ay]) + np.outer(t, seg)
            if float(np.min(np.hypot(*(pts - proj).T))) <= corridor_km:
                n_ac += 1
        rows.append(dict(pair=f"{a}-{b}",
                         length_km=round(v2.haversine_km(vps[a], vps[b]), 1),
                         rotorcraft=n_ac))
    df = pd.DataFrame(rows).sort_values("rotorcraft", ascending=False)
    df.to_csv(os.path.join(out, "opensky_corridor_traffic.csv"), index=False)
    if len(df):
        top = df.iloc[0]
        print(f"  corridor traffic -> {out}/opensky_corridor_traffic.csv "
              f"(busiest {top.pair}: {int(top.rotorcraft)} rotorcraft)")
    return df


def encounter_stats(flights, out, grid_s=10):
    """How close do REAL rotorcraft actually get to each other?

    Resamples every trajectory onto a common time grid, then for each pair of
    aircraft airborne at the same instant records the CLOSEST approach (horizontal,
    plus the vertical gap at that moment). This is the empirical benchmark for our
    separation assumption: it shows what separation rotorcraft actually keep, against
    which our 600 m / 45 m [PARAM] can be judged (cf. NMAC 152 m, DAA 1219 m)."""
    import itertools
    import numpy as np, pandas as pd
    frames = []
    for fl in flights or []:
        g = fl.data.dropna(subset=["latitude", "longitude"]).copy()
        if len(g) < 5:
            continue
        alt = _alt_col(g)
        h = g[["timestamp", "latitude", "longitude"]].copy()
        h["alt_m"] = alt.values if alt is not None else np.nan
        h["icao24"] = fl.icao24
        frames.append(h)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    lat0, lon0 = float(df.latitude.mean()), float(df.longitude.mean())
    df["x"], df["y"] = _to_xy(df.latitude.values, df.longitude.values, lat0, lon0)
    df["t"] = df.timestamp.dt.floor(f"{grid_s}s")
    df = df.groupby(["t", "icao24"], as_index=False).first()

    closest = {}
    for t, g in df.groupby("t"):
        if len(g) < 2:
            continue
        xs, ys, zs, ids = g.x.values, g.y.values, g.alt_m.values, g.icao24.values
        for i, j in itertools.combinations(range(len(g)), 2):
            hm = math.hypot(xs[i] - xs[j], ys[i] - ys[j]) * 1000.0       # metres
            vm = (abs(zs[i] - zs[j]) if np.isfinite(zs[i]) and np.isfinite(zs[j])
                  else float("nan"))
            key = tuple(sorted((ids[i], ids[j])))
            if key not in closest or hm < closest[key][0]:
                closest[key] = (hm, vm, t)
    if not closest:
        print("  encounters: no two rotorcraft airborne simultaneously")
        return pd.DataFrame()
    enc = pd.DataFrame([dict(ac_a=a, ac_b=b, min_horiz_m=h, vert_at_cpa_m=v, t=t)
                        for (a, b), (h, v, t) in closest.items()]
                       ).sort_values("min_horiz_m")
    enc.to_csv(os.path.join(out, "opensky_encounters.csv"), index=False)
    n = len(enc)
    km = enc.min_horiz_m / 1000.0
    # Report the TAIL, not the median. Most pairs here are aircraft at opposite ends
    # of a ~200x440 km box that never interacted, so a median closest approach is a
    # statement about the box size, not about how closely rotorcraft actually operate.
    pct = {p: float(np.percentile(km, p)) for p in (0, 1, 5, 10)}
    print(f"  {n} pairs airborne together; closest approach [km] "
          f"min {pct[0]:.1f} · p1 {pct[1]:.1f} · p5 {pct[5]:.1f} · p10 {pct[10]:.1f}")
    # A real separation violation needs BOTH planes breached at once. Counting only
    # horizontal proximity overstates conflicts: aircraft routinely pass close
    # laterally while comfortably stacked in altitude.
    for label, h_thr, v_thr in (("NMAC 152 m / 30 m", 152, 30.0),
                                ("our 600 m / 45 m", 600, 45.0),
                                ("DAA 1219 m / 137 m", 1219, 137.0)):
        horiz = enc.min_horiz_m < h_thr
        both = horiz & (enc.vert_at_cpa_m < v_thr)
        print(f"    inside {label:20s}: {int(horiz.sum()):3d} horizontally, "
              f"{int(both.sum()):3d} horizontally AND vertically")
    print(f"  encounters -> {out}/opensky_encounters.csv")
    return enc


# A gap in the signal longer than this separates two distinct flights by the same
# aircraft. `traffic` used to do this segmentation for us; we now do it explicitly,
# and it matters: without it, one icao24 seen all day looks like a single "flight"
# whose first and last points are unrelated, which destroys the O-D extraction.
FLIGHT_GAP_MIN = 10.0

# OpenSky's public aircraft metadata (no auth). State vectors carry no aircraft type,
# so the rotorcraft filter needs this join.
AIRCRAFT_DB_URL = "https://opensky-network.org/datasets/metadata/aircraftDatabase.csv"


class _Traj:
    """Minimal stand-in for `traffic.Flight` -- the only attributes the rest of this
    module uses are `.data` (a DataFrame) and `.icao24`. We build these ourselves so
    the pipeline does not depend on `traffic`, which as of v2.13 imports
    `pandas.core.internals.blocks.DatetimeTZBlock` and therefore cannot be imported
    at all under pandas >= 3.0 (see module docstring)."""
    __slots__ = ("data", "icao24")

    def __init__(self, data, icao24):
        self.data, self.icao24 = data, icao24


def aircraft_types(cache_dir="."):
    """{icao24: typecode} from OpenSky's public aircraft database, cached on disk.

    ~100 MB on first call, then read from `cache_dir/aircraftDatabase.csv`."""
    import pandas as pd
    path = os.path.join(cache_dir, "aircraftDatabase.csv")
    if not os.path.exists(path):
        print(f"  downloading aircraft database (one-off, ~100 MB) -> {path}")
        import urllib.request
        urllib.request.urlretrieve(AIRCRAFT_DB_URL, path)
    db = pd.read_csv(path, usecols=["icao24", "typecode"],
                     dtype=str, on_bad_lines="skip", low_memory=False)
    db = db.dropna(subset=["icao24", "typecode"])
    return dict(zip(db.icao24.str.lower(), db.typecode.str.upper()))


def _normalize(df):
    """Map pyopensky's raw DB schema onto the column names this module uses.

    pyopensky returns the OpenSky table as-is (`lat`, `lon`, `time`); `traffic` used
    to rename these to `latitude`/`longitude`/`timestamp` for us. Also drops on-ground
    state vectors: parked and taxiing aircraft sit metres apart for hours and would
    otherwise dominate the closest-approach statistics, which is precisely the number
    we are trying to measure honestly."""
    import numpy as np, pandas as pd
    df = df.rename(columns={"lat": "latitude", "lon": "longitude",
                            "time": "timestamp"})
    missing = {"latitude", "longitude", "timestamp", "icao24"} - set(df.columns)
    if missing:
        raise SystemExit(f"unexpected OpenSky schema, missing {sorted(missing)}; "
                         f"got columns {sorted(df.columns)}")
    # DTYPES: pyopensky returns pyarrow-backed columns (bool[pyarrow],
    # double[pyarrow], ...). Convert the columns we use to plain numpy dtypes here,
    # at the boundary, rather than patching call sites: Arrow dtypes silently lack
    # operations this module relies on -- cumsum on bool, np.isfinite/math.hypot on
    # `.values`, arithmetic on nullable floats.
    if "onground" in df.columns:
        df = df.loc[~df["onground"].to_numpy(dtype=bool, na_value=False)]
    for c in ("latitude", "longitude", "geoaltitude", "baroaltitude", "velocity"):
        if c in df.columns:
            df[c] = pd.to_numeric(np.asarray(df[c], dtype="object"),
                                  errors="coerce").astype("float64")
    df["icao24"] = df["icao24"].astype(str)
    ts = df["timestamp"]
    unit = None if pd.api.types.is_datetime64_any_dtype(ts) else "s"
    df["timestamp"] = pd.to_datetime(np.asarray(ts, dtype="object"),
                                     unit=unit, utc=True)
    return df


def _split_flights(df, gap_min=FLIGHT_GAP_MIN):
    """Group state vectors into per-aircraft, gap-separated trajectories."""
    import numpy as np
    out = []
    for icao, g in df.groupby("icao24"):
        g = g.dropna(subset=["latitude", "longitude"]).sort_values("timestamp")
        if len(g) < 5:
            continue
        # numpy, not pandas: a pyarrow-backed boolean Series has no .cumsum()
        dt_s = np.diff(g.timestamp.to_numpy("datetime64[s]").astype("int64"),
                       prepend=0)
        seg_id = np.cumsum(np.asarray(dt_s > gap_min * 60, dtype="int64"))
        for _, seg in g.groupby(seg_id):
            if len(seg) >= 5:
                out.append(_Traj(seg.reset_index(drop=True), icao))
    return out


def fetch_rotorcraft(start, stop, bbox, rotorcraft_only=True, cache_dir="."):
    """Query the OpenSky history DB for state vectors in the bbox, keep rotorcraft.

    Returns a list of `_Traj` (one per gap-separated trajectory). Uses `pyopensky`
    directly rather than `traffic` -- see `_Traj` for why."""
    try:
        from pyopensky.trino import Trino
    except ImportError as e:
        raise SystemExit(
            "`pyopensky` is required:  uv pip install pyopensky\n"
            "Credentials go in <pyopensky config dir>/settings.conf as\n"
            "  [default]\n  client_id = ...\n  client_secret = ...\n"
            f"Import failed: {e}")
    S, N, W, E = bbox
    print(f"querying OpenSky {start} .. {stop}  bbox S{S:.2f} N{N:.2f} W{W:.2f} E{E:.2f} ...")
    df = Trino().history(start, stop, bounds=(W, S, E, N))    # bounds = (W,S,E,N)
    if df is None or not len(df):
        print("  no state vectors returned for this window")
        return []
    df = _normalize(df.copy())
    df["icao24"] = df.icao24.str.lower()
    n_ac = df.icao24.nunique()
    if rotorcraft_only:
        types = aircraft_types(cache_dir)
        keep = {i for i in df.icao24.unique()
                if types.get(i, "") in ROTORCRAFT_TYPES}
        df = df[df.icao24.isin(keep)]
        print(f"  {n_ac} aircraft in window, {len(keep)} rotorcraft "
              f"({len(df)} state vectors)")
    else:
        print(f"  {n_ac} aircraft in window (no type filter, {len(df)} state vectors)")
    return _split_flights(df)


def to_schedule(helis, vps, snap_km, out):
    """Segment rotorcraft trajectories into flights, snap endpoints to the nearest
    vertiport, and write (a) a schedule CSV/JSON, (b) trajectories, (c) an activity
    summary per vertiport. Flights whose ends don't snap to a vertiport are still
    logged for the density/encounter analysis but excluded from the O-D schedule."""
    import pandas as pd
    os.makedirs(out, exist_ok=True)
    rows, traj, activity = [], [], {c: 0 for c in vps}
    t0 = None
    for fl in helis:
        g = fl.data.dropna(subset=["latitude", "longitude"]).sort_values("timestamp")
        if len(g) < 5:
            continue
        first, last = g.iloc[0], g.iloc[-1]
        o = _nearest_vertiport(first.latitude, first.longitude, vps, snap_km)
        d = _nearest_vertiport(last.latitude, last.longitude, vps, snap_km)
        for c in (o, d):
            if c:
                activity[c] += 1
        traj.append(g.assign(icao24=fl.icao24))
        if o and d and o != d:
            ts = first.timestamp
            t0 = ts if t0 is None else min(t0, ts)
            rows.append(dict(icao24=fl.icao24, origin=o, dest=d,
                             dep_ts=first.timestamp, arr_ts=last.timestamp))
    sched = pd.DataFrame(rows)
    if len(sched):
        # `dep_time_s` = seconds from the first flight of the whole pull (continuous
        # multi-day run); `day` + `dep_time_s_day` let you fly ONE representative day
        # instead, which is usually what you want for a sim scenario.
        sched["dep_time_s"] = (sched.dep_ts - t0).dt.total_seconds()
        sched["day"] = sched.dep_ts.dt.date
        sched["dep_time_s_day"] = (
            sched.dep_ts - sched.dep_ts.dt.normalize()).dt.total_seconds()
        sched = sched.sort_values("dep_time_s")
        print("  legs per day:\n" + sched.groupby("day").size().to_string())
    sched.to_csv(os.path.join(out, "opensky_schedule.csv"), index=False)
    if traj:
        pd.concat(traj).to_csv(os.path.join(out, "opensky_trajectories.csv"), index=False)
    pd.Series(activity).sort_values(ascending=False).to_csv(
        os.path.join(out, "opensky_activity_by_vertiport.csv"))
    print(f"  {len(sched)} vertiport-to-vertiport rotorcraft legs; "
          f"activity by vertiport -> {out}/opensky_activity_by_vertiport.csv")
    print("  NOTE: feed opensky_schedule.csv through a loader like load_agent_schedule "
          "(map columns to dep_time/origin/dest/soc) to fly it in the sim.")
    return sched


def _windows(start_date, days, from_utc, to_utc):
    """Yield one (start, stop) string pair per day — a daylight window per day.

    Rotorcraft O-D legs between these airports are sparse (single digits/day), so a
    single window is not enough: sample SEVERAL DAYS and pull only the daylight hours.
    TN spans two time zones (Eastern + Central), so 11:00-24:00 UTC covers daylight
    across the whole network. Chunking by day also lets one bad/slow day be retried
    without losing the rest."""
    import datetime as dt
    d0 = dt.datetime.strptime(start_date, "%Y-%m-%d")
    for i in range(days):
        d = d0 + dt.timedelta(days=i)
        stop = (f"{d:%Y-%m-%d} {to_utc:02d}:00" if to_utc < 24
                else f"{d + dt.timedelta(days=1):%Y-%m-%d} 00:00")
        yield f"{d:%Y-%m-%d} {from_utc:02d}:00", stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help='first day, e.g. "2026-08-15"')
    ap.add_argument("--days", type=int, default=1,
                    help="number of consecutive days to sample (pilot with 1-2 first)")
    ap.add_argument("--from-utc", type=int, default=11,
                    help="daylight window start hour UTC (11 covers TN dawn)")
    ap.add_argument("--to-utc", type=int, default=24,
                    help="daylight window end hour UTC")
    ap.add_argument("--out", default="out_opensky")
    ap.add_argument("--snap-km", type=float, default=8.0,
                    help="max distance to snap a flight endpoint to a vertiport "
                         "(try 15 to also catch nearby hospital/helipad bases)")
    ap.add_argument("--margin-deg", type=float, default=0.25,
                    help="bounding-box margin around the vertiports")
    ap.add_argument("--corridor-km", type=float, default=5.0,
                    help="half-width of the corridor around each vertiport pair")
    ap.add_argument("--all-aircraft", action="store_true",
                    help="skip the rotorcraft type filter and keep every aircraft. "
                         "Use when the rotorcraft yield is ~zero: the encounter "
                         "statistics are still valid (and arguably more useful) "
                         "over general traffic.")
    ap.add_argument("--cache-dir", default=".",
                    help="where to cache the OpenSky aircraft database CSV")
    args = ap.parse_args()
    vps = _vertiports()
    bbox = _bbox(vps, args.margin_deg)
    flights = []
    for start, stop in _windows(args.start, args.days, args.from_utc, args.to_utc):
        try:
            flights.extend(fetch_rotorcraft(
                start, stop, bbox,
                rotorcraft_only=not args.all_aircraft, cache_dir=args.cache_dir))
        except SystemExit:
            raise                                   # missing library / credentials
        except Exception as e:                      # one bad day must not kill the run
            print(f"  !! {start}: {type(e).__name__}: {e}  -- skipping this day")
    print(f"total rotorcraft trajectories collected: {len(flights)}")
    os.makedirs(args.out, exist_ok=True)
    to_schedule(flights, vps, args.snap_km, args.out)
    # Even when true O-D legs are ~zero, these two still pay for the pull:
    corridor_traffic(flights, vps, args.out, args.corridor_km)   # exposure per corridor
    encounter_stats(flights, args.out)                           # real separation kept


if __name__ == "__main__":
    main()
