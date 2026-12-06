"""
adsb_validate.py
================
Ask real traffic whether the published route structure is in the right place.

The Tennessee routes in `src/ramsim/data/networks/tn.yaml` are built on real
VORTACs (BNA, SYI, HCH, VXV, SOT, HMV, GQO) plus one design RNAV merge fix, on
the argument that this is where the airways already are. That is a claim about
the world, so it is checkable: pull ADS-B over the state, keep the traffic that
is plausibly operating in our band, and measure how much of it lies inside the
corridors we drew.

WHAT MAKES THE NUMBER MEAN SOMETHING
A bare "62% of track points fall in our corridors" says nothing on its own --
wide enough corridors would catch everything. So the script also computes the
share of the bounding box those corridors cover, which is the fraction uniform
traffic would land in by chance, and reports the ratio. A concentration of 1.0
means the structure is no better than drawing lines at random; well above 1.0
means real aircraft really do fly these lines.

The altitude histogram is the second check, against the two tiers: trunk
segments at 1500 m inside the 2,200 ft-FL180 Victor band, local spurs at 450 m.

CREDENTIALS: pyopensky, OAuth2 client_id/client_secret in settings.conf. See
opensky_ingest.py in this directory for the setup, which this script shares.

USAGE
    python research/ingest/adsb_validate.py --start 2026-09-15 --days 3 \
        --hours 15 18 21 --out research/ingest/adsb

    # re-report from the cache without touching the network
    python research/ingest/adsb_validate.py --offline --out research/ingest/adsb
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from ramsim.networks import load_network  # noqa: E402

KM_PER_DEG_LAT = 111.32
# Keep traffic plausibly operating in or near our band. The floor drops the
# ground clutter and pattern work that says nothing about en-route structure;
# the ceiling drops the airliners crossing the state at FL300+, which fly great
# circles between distant cities and would wash out the signal either way.
ALT_FLOOR_M = 300.0
ALT_CEIL_M = 6000.0


def _xy(lat, lon, lat0, lon0):
    """Local equirectangular projection [km], good enough over one state."""
    k = math.cos(math.radians(lat0)) * KM_PER_DEG_LAT
    return (np.asarray(lon) - lon0) * k, (np.asarray(lat) - lat0) * KM_PER_DEG_LAT


def route_segments(net):
    """Every published leg as (route_name, x0, y0, x1, y1) in local km."""
    lat0, lon0 = net.point(net.codes[0])
    segs = []
    for r in net.routes:
        for a, b in zip(r.waypoints, r.waypoints[1:]):
            (la, lo), (lb, lo2) = net.point(a), net.point(b)
            x0, y0 = _xy(la, lo, lat0, lon0)
            x1, y1 = _xy(lb, lo2, lat0, lon0)
            segs.append((r.name, float(x0), float(y0), float(x1), float(y1)))
    return segs, (lat0, lon0)


def nearest_corridor(px, py, segs):
    """For each point, (distance to the nearest centreline [km], segment index).

    Vectorised point-to-segment distance: project onto the segment, clamp the
    parameter to [0, 1] so the ends are handled, then measure.
    """
    best_d = np.full(px.shape, np.inf)
    best_i = np.full(px.shape, -1, dtype=int)
    for i, (_, x0, y0, x1, y1) in enumerate(segs):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        if L2 <= 0:
            continue
        t = np.clip(((px - x0) * dx + (py - y0) * dy) / L2, 0.0, 1.0)
        d = np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
        m = d < best_d
        best_d[m], best_i[m] = d[m], i
    return best_d, best_i


def _away_from_fields(lat, lon, net, lat0, lon0, keep_km):
    """Mask of points at least `keep_km` from every vertiport.

    Every route begins and ends at a field, so traffic in the terminal area
    lands in a corridor whatever shape the corridor is -- arrivals and
    departures converge on the runway, not on our centreline. Counting it makes
    any structure look good. Masking it out leaves only the en-route question,
    which is the one actually being asked: do aircraft CRUISE along these lines?
    """
    if keep_km <= 0:
        return np.ones(len(lat), dtype=bool)
    px, py = _xy(lat, lon, lat0, lon0)
    ok = np.ones(len(lat), dtype=bool)
    for c in net.codes:
        la, lo = net.point(c)
        vx, vy = _xy(la, lo, lat0, lon0)
        ok &= np.hypot(px - vx, py - vy) > keep_km
    return ok


def corridor_area_share(segs, bbox, half_km, lat0, lon0, n=200000, seed=0,
                        net=None, keep_km=0.0):
    """Share of the bounding box the corridors cover, by Monte Carlo.

    This is the null: the fraction of uniformly scattered traffic that would
    land inside the corridors with no structure in the world at all. Done by
    sampling rather than analytically because the corridors overlap near the
    junctions, and double-counting that overlap would understate the null and
    flatter the result.
    """
    rng = np.random.default_rng(seed)
    s, n_, w, e = bbox
    lat = rng.uniform(s, n_, n)
    lon = rng.uniform(w, e, n)
    # the null must be measured on the SAME region the data was masked to,
    # or the terminal exclusion silently biases the comparison
    if net is not None and keep_km > 0:
        m = _away_from_fields(lat, lon, net, lat0, lon0, keep_km)
        lat, lon = lat[m], lon[m]
    px, py = _xy(lat, lon, lat0, lon0)
    d, _ = nearest_corridor(px, py, segs)
    return float((d <= half_km).mean())


def fetch(start_day, days, hours, bbox, cache, force=False):
    """Pull the requested hourly windows, one parquet per window.

    Cached per window so an interrupted or extended pull resumes instead of
    re-querying: Trino bills by scan, and these windows are not cheap.
    """
    os.makedirs(cache, exist_ok=True)
    frames, pulled = [], 0
    trino = None
    s, n, w, e = bbox
    for d in range(days):
        day = start_day + dt.timedelta(days=d)
        for h in hours:
            t0 = dt.datetime(day.year, day.month, day.day, h, tzinfo=dt.timezone.utc)
            path = os.path.join(cache, f"adsb_{t0:%Y%m%d_%H}.parquet")
            if os.path.exists(path) and not force:
                frames.append(pd.read_parquet(path))
                continue
            if trino is None:
                from pyopensky.trino import Trino
                trino = Trino()
            df = trino.history(t0, t0 + dt.timedelta(hours=1), bounds=(w, s, e, n))
            if df is None or not len(df):
                print(f"  {t0:%Y-%m-%d %HZ}: no rows")
                continue
            keep = ["time", "icao24", "lat", "lon", "baroaltitude", "geoaltitude",
                    "velocity", "callsign", "onground"]
            df = df[[c for c in keep if c in df.columns]].copy()
            df.to_parquet(path, index=False)
            frames.append(df)
            pulled += 1
            print(f"  {t0:%Y-%m-%d %HZ}: {len(df):>7,} rows, "
                  f"{df.icao24.nunique():>3} aircraft")
    if not frames:
        return pd.DataFrame()
    print(f"  {pulled} window(s) pulled, {len(frames) - pulled} from cache")
    return pd.concat(frames, ignore_index=True)


def _map(net, segs, air, px, py, inside, lat0, lon0, half_km, args):
    """Real tracks under the published structure, so the fit is visible and not
    only tabulated."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(15, 7.5))
    ax.scatter(air.lon[~inside], air.lat[~inside], s=0.4, c="#c9ced6",
               alpha=0.35, lw=0, label="ADS-B, outside the corridors")
    ax.scatter(air.lon[inside], air.lat[inside], s=0.5, c="#e4572e",
               alpha=0.55, lw=0, label="ADS-B, inside a corridor")
    for r in net.routes:
        la = [net.point(w)[0] for w in r.waypoints]
        lo = [net.point(w)[1] for w in r.waypoints]
        hi = (r.cruise_alt_m or 0) >= 1000
        ax.plot(lo, la, "-", lw=2.4 if hi else 1.4,
                color="#13315c" if hi else "#4a7c59", zorder=4,
                solid_capstyle="round")
    for c in net.codes:
        la, lo = net.point(c)
        ax.plot(lo, la, "o", ms=7, mfc="#2a9d8f", mec="white", mew=1.2, zorder=6)
        ax.annotate(c, (lo, la), xytext=(4, 4), textcoords="offset points",
                    fontsize=8, weight="bold", zorder=7)
    for k, f in net.fixes.items():
        ax.plot(f.lon, f.lat, "^", ms=8, mfc="white", mec="#13315c", mew=1.4,
                zorder=6)
        ax.annotate(k, (f.lon, f.lat), xytext=(4, -10),
                    textcoords="offset points", fontsize=7, color="#13315c",
                    zorder=7)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title(f"{net.name} -- published structure against real ADS-B\n"
                 f"en-route traffic only ({args.exclude_terminal_km:.0f} km "
                 f"terminal exclusion), {ALT_FLOOR_M:.0f}-{ALT_CEIL_M:.0f} m, "
                 f"corridor +/-{half_km:.1f} km", fontsize=11)
    ax.legend(loc="lower right", framealpha=0.95, markerscale=14, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_aspect(1.0 / math.cos(math.radians(lat0)))
    p = os.path.join(args.out, f"adsb_overlay_{args.network}.png")
    fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
    print(f"  wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="tn")
    ap.add_argument("--start", default="2026-09-15")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--hours", type=int, nargs="+", default=[15, 18, 21],
                    help="UTC hours to sample (default: mid-morning to late "
                         "afternoon local, when GA actually flies)")
    ap.add_argument("--margin-deg", type=float, default=0.25)
    ap.add_argument("--out", default="research/ingest/adsb")
    ap.add_argument("--offline", action="store_true",
                    help="report from the cache, make no network call")
    ap.add_argument("--force", action="store_true", help="re-pull cached windows")
    ap.add_argument("--fix-radius-km", type=float, default=15.0,
                    help="radius for the per-fix traffic-node test")
    ap.add_argument("--map", action="store_true",
                    help="write a PNG of the real tracks under the structure")
    ap.add_argument("--exclude-terminal-km", type=float, default=15.0,
                    help="drop points within this distance of any vertiport, so "
                         "the test measures en-route structure rather than "
                         "arrival and departure flows (0 disables)")
    args = ap.parse_args()

    net = load_network(args.network)
    segs, (lat0, lon0) = route_segments(net)
    half_km = net.corridor.half_width_m / 1000.0 if net.corridor else 7.408
    lats = [net.point(c)[0] for c in net.codes]
    lons = [net.point(c)[1] for c in net.codes]
    bbox = (min(lats) - args.margin_deg, max(lats) + args.margin_deg,
            min(lons) - args.margin_deg, max(lons) + args.margin_deg)

    print(f"[{args.network}] {len(net.routes)} routes, {len(segs)} legs, "
          f"corridor +/-{half_km:.2f} km")
    print(f"  bbox S{bbox[0]:.2f} N{bbox[1]:.2f} W{bbox[2]:.2f} E{bbox[3]:.2f}")

    if args.offline:
        import glob
        files = sorted(glob.glob(os.path.join(args.out, "adsb_*.parquet")))
        if not files:
            raise SystemExit(f"no cached windows in {args.out}")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        print(f"  {len(files)} cached window(s), {len(df):,} rows")
    else:
        start = dt.datetime.strptime(args.start, "%Y-%m-%d").date()
        df = fetch(start, args.days, args.hours, bbox, args.out, args.force)
    if not len(df):
        raise SystemExit("no data")

    alt = df["geoaltitude"].fillna(df["baroaltitude"]) if "geoaltitude" in df \
        else df["baroaltitude"]
    air = df.assign(alt_m=alt)
    air = air[(~air.get("onground", False).fillna(False))
              & air.alt_m.between(ALT_FLOOR_M, ALT_CEIL_M)
              & air.lat.notna() & air.lon.notna()]
    print(f"\n  {len(df):,} raw points -> {len(air):,} in band "
          f"({ALT_FLOOR_M:.0f}-{ALT_CEIL_M:.0f} m), {air.icao24.nunique()} aircraft")
    kk = args.exclude_terminal_km
    if kk > 0:
        m = _away_from_fields(air.lat.values, air.lon.values, net, lat0, lon0, kk)
        air = air[m]
        print(f"  {kk:.0f} km terminal exclusion -> {len(air):,} en-route points, "
              f"{air.icao24.nunique()} aircraft")

    px, py = _xy(air.lat.values, air.lon.values, lat0, lon0)
    d, idx = nearest_corridor(px, py, segs)
    inside = d <= half_km
    share = float(inside.mean())
    null = corridor_area_share(segs, bbox, half_km, lat0, lon0,
                               net=net, keep_km=kk)

    print(f"\n  in corridor      {share:6.1%} of track points")
    print(f"  corridor area    {null:6.1%} of the bounding box  (the null)")
    print(f"  CONCENTRATION    {share / null:6.2f}x  "
          f"({'structure matches real traffic' if share / null > 1.5 else 'weak -- routes may be in the wrong place'})")
    ac_in = air.icao24[inside].nunique()
    print(f"  aircraft touching a corridor: {ac_in} of {air.icao24.nunique()}")

    print("\n  traffic by route (points inside, share of all corridor traffic):")
    names = [s[0] for s in segs]
    byr = pd.Series([names[i] for i in idx[inside]]).value_counts()
    tier = {r.name: (r.cruise_alt_m or net.airspace.fl_base_m) for r in net.routes}
    for nm, c in byr.items():
        sub = air.iloc[np.flatnonzero(inside)][np.array([names[i] for i in idx[inside]]) == nm]
        print(f"    {nm:<16} {c:>7,}  {c / inside.sum():5.1%}   "
              f"median alt {sub.alt_m.median():6.0f} m   our tier {tier.get(nm, 0):.0f} m")

    print("\n  altitude of corridor traffic vs our two tiers:")
    bands = [(300, 600, "local tier ~450 m"), (600, 1200, ""),
             (1200, 1900, "trunk tier 1500 m"), (1900, 3000, ""),
             (3000, 6000, "above our band")]
    a = air.alt_m[inside]
    for lo, hi, tag in bands:
        n = int(((a >= lo) & (a < hi)).sum())
        bar = "#" * int(40 * n / max(1, len(a)))
        print(f"    {lo:>5}-{hi:<5} m  {n:>7,} {n / max(1, len(a)):5.1%} {bar} {tag}")

    # ---- are the VORTACs themselves traffic nodes? -------------------------
    # The corridor test asks whether aircraft fly our LINES. This asks the
    # weaker and more answerable question of whether they pass over our FIXES,
    # which is the part of the design that claims to be grounded in the real
    # navaid network.
    rng = np.random.default_rng(1)
    nlat = rng.uniform(bbox[0], bbox[1], 400000)
    nlon = rng.uniform(bbox[2], bbox[3], 400000)
    if kk > 0:
        nm = _away_from_fields(nlat, nlon, net, lat0, lon0, kk)
        nlat, nlon = nlat[nm], nlon[nm]
    nx, ny = _xy(nlat, nlon, lat0, lon0)
    R = args.fix_radius_km
    print(f"\n  traffic over each fix, within {R:.0f} km "
          f"(concentration vs uniform):")
    near_any = np.zeros(len(air), bool)
    for code, f in net.fixes.items():
        fx, fy = _xy(f.lat, f.lon, lat0, lon0)
        hit = np.hypot(px - fx, py - fy) <= R
        near_any |= hit
        null_f = float((np.hypot(nx - fx, ny - fy) <= R).mean())
        conc = (hit.mean()) / max(null_f, 1e-9)
        print(f"    {code:<7} {(f.note or '')[:30]:<30} {int(hit.sum()):>7,} "
              f"{conc:6.2f}x")

    print(f"\n  altitude over the fixes (n={int(near_any.sum()):,}), "
          f"against our two tiers:")
    a = air.alt_m[near_any]
    for lo, hi, tag in [(300, 600, "local tier ~450 m"), (600, 1200, ""),
                        (1200, 1900, "trunk tier 1500 m"), (1900, 3000, ""),
                        (3000, 6000, "above our band")]:
        n = int(((a >= lo) & (a < hi)).sum())
        print(f"    {lo:>5}-{hi:<5} m {n:>7,} {n / max(1,len(a)):5.1%} "
              f"{'#' * int(40 * n / max(1, len(a)))} {tag}")
    if len(a):
        print(f"    median {a.median():.0f} m, p25 {a.quantile(.25):.0f}, "
              f"p75 {a.quantile(.75):.0f}")

    os.makedirs(args.out, exist_ok=True)
    if args.map:
        _map(net, segs, air, px, py, inside, lat0, lon0, half_km, args)
    out = air.assign(corridor_km=d, route=[names[i] for i in idx], inside=inside)
    p = os.path.join(args.out, f"tracks_{args.network}.parquet")
    out.to_parquet(p, index=False)
    print(f"\n  wrote {p}")


if __name__ == "__main__":
    main()
