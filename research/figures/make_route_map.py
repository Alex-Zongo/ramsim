"""
Route and corridor overlay on OpenStreetMap, for reviewing and correcting a
network's airspace design.

Writes a standalone Leaflet page per network. Nothing is served and nothing is
installed: open the .html file. Shown are vertiports, fixes, each route's
centreline, the uni-directional track pair offset either side of it, and the
corridor half-width as a band -- so a route that crosses a built-up area, cuts a
corner it should not, or overlaps another corridor is visible rather than
inferred from a distance matrix.

    python research/figures/make_route_map.py [network] [--fly O-D ...]

With --fly, each O-D pair is simulated and its FLOWN TRACK is drawn over the
corridor, which is how to see what the aircraft actually does at a turn: whether
the fly-by arc stays inside the corridor band, how far it cuts the corner, and
where it slows down. Hover a track for its speed and bank at that point.

    python research/figures/make_route_map.py nyc --fly TTB-LGR DTM-JFK LIMA-TTB

Add --png for a static version of the same picture, for slides.
"""
from __future__ import annotations
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
OUT = os.path.join(ROOT, "docs", "maps")

from ramsim.networks import load_network                       # noqa: E402

R_EARTH = 6371000.0


def offset(lat, lon, bearing, dist_m):
    """Point `dist_m` from (lat,lon) along `bearing` [rad]."""
    p1, l1 = math.radians(lat), math.radians(lon)
    d = dist_m / R_EARTH
    p2 = math.asin(math.sin(p1) * math.cos(d)
                   + math.cos(p1) * math.sin(d) * math.cos(bearing))
    l2 = l1 + math.atan2(math.sin(bearing) * math.sin(d) * math.cos(p1),
                         math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), math.degrees(l2)


def bearing(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dl = math.radians(lo2 - lo1)
    return math.atan2(math.sin(dl) * math.cos(p2),
                      math.cos(p1) * math.sin(p2)
                      - math.sin(p1) * math.cos(p2) * math.cos(dl))


def parallel(points, dist_m):
    """A polyline offset `dist_m` to the RIGHT of the given one."""
    out = []
    for i, p in enumerate(points):
        if i == 0:
            br = bearing(points[0], points[1])
        elif i == len(points) - 1:
            br = bearing(points[-2], points[-1])
        else:
            b1, b2 = bearing(points[i - 1], p), bearing(p, points[i + 1])
            br = math.atan2(0.5 * (math.sin(b1) + math.sin(b2)),
                            0.5 * (math.cos(b1) + math.cos(b2)))
        out.append(offset(p[0], p[1], br + math.pi / 2, dist_m))
    return out


def fly(netname, pairs):
    """Simulate each O-D pair alone and return its flown track in lat/lon."""
    from ramsim.build_models import build_joby
    from ramsim.network_sim import (NetworkSim, SimParams, set_operational_altitude,
                                    to_enu)
    import math as _m
    net = load_network(netname)
    m = set_operational_altitude(build_joby("current"))
    R = 6371000.0
    out = []
    for od in pairs:
        o, d = od.upper().split("-")
        sim = NetworkSim(m, SimParams(dt=2.0, record_tracks=True, track_every_s=2.0),
                         seed=1, net=net)
        sim.run([(0.0, o, d, 0.95)], 7200.0)
        tr = sim.tracks_df()
        if tr.empty:
            continue
        lat0, lon0 = sim.lat0, sim.lon0
        pts, meta = [], []
        for r in tr.itertuples():
            la = math.degrees(r.y / R) + lat0
            lo = math.degrees(r.x / (R * math.cos(math.radians(lat0)))) + lon0
            pts.append([la, lo])
            meta.append([round(r.t, 0), round(r.z, 0), round(math.degrees(r.bank), 1)])
        f = sim.flights[0]
        # A DIVERTED leg must say so. dist_total is rewritten to the distance to
        # the alternate when a flight gives up, so a 412 km trunk leg that ran
        # out of energy and turned back printed "1.1 km" -- true of the leg it
        # ended up flying, and badly misleading next to a map of the route it
        # was supposed to fly.
        div = bool(getattr(f, "diverting", False))
        flown_km = round(sum(
            math.dist(pts[k], pts[k + 1]) * 111.32 for k in range(len(pts) - 1)), 1)
        alt = [m2[1] for m2 in meta]
        out.append(dict(od=f"{o}-{d}", pts=pts, meta=meta,
                        km=flown_km,
                        plan_km=round(net.route_length_km(net.path_for(o, d)[0]), 1)
                        if net.routes and net.path_for(o, d) else None,
                        diverted=div,
                        tier="trunk" if (f.fl_base_m or 0) > 1000 else "local",
                        cruise_m=round(sorted(alt)[len(alt) // 2]) if alt else None,
                        via="+".join(f.route_names) or "direct",
                        min_=round((f.t_arr - f.t_dep_actual) / 60, 1) if f.t_arr else None))
        t = out[-1]
        print(f"  flew {o}->{d}: {t['km']} km"
              + (f" (planned {t['plan_km']} km, DIVERTED -- out of range)" if div
                 else "")
              + f" via {t['via']}, {t['tier']} tier, cruise {t['cruise_m']} m, "
                f"{len(pts)} track points")
    return out


def _static(netname, net, tracks, zoom=None):
    """A static PNG of the same picture, for slides and for a quick look without
    a browser. The HTML remains the working view; this is the one you can paste."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pal = ["#00b8d4", "#7cb342", "#fb8c00", "#8e24aa", "#d81b60", "#00897b",
           "#3949ab", "#c0ca33", "#6d4c41", "#546e7a", "#ef5350"]
    c = net.corridor
    fig, ax = plt.subplots(figsize=(12, 10))
    for i, r in enumerate(net.routes):
        pts = [net.point(w) for w in r.waypoints]
        col = pal[i % len(pal)]
        for d in (c.half_width_m, -c.half_width_m):
            e = parallel(pts, d)
            ax.plot([q[1] for q in e], [q[0] for q in e], "--", color=col,
                    lw=1.0, alpha=.8)
        for d in (c.track_separation_m / 2, -c.track_separation_m / 2):
            e = parallel(pts, d)
            ax.plot([q[1] for q in e], [q[0] for q in e], "-", color=col, lw=1.8)
        mid = pts[len(pts) // 2]
        ax.annotate(r.name, (mid[1], mid[0]), fontsize=7, color=col, weight="bold")
    for t in tracks:
        ax.plot([q[1] for q in t["pts"]], [q[0] for q in t["pts"]], "-",
                color="#111", lw=2.0, zorder=5)
        mid = t["pts"][len(t["pts"]) // 2]
        ax.annotate(t["od"], (mid[1], mid[0]), fontsize=8, weight="bold", zorder=6)
    for v in net:
        ax.plot(v.lon, v.lat, "o", ms=9, mfc="#2e9e6b", mec="#0b3d2c", mew=1.6, zorder=7)
        ax.annotate(v.code, (v.lon, v.lat), xytext=(6, 5),
                    textcoords="offset points", fontsize=9, weight="bold", zorder=8)
    for f in net.fixes.values():
        ax.plot(f.lon, f.lat, "o", ms=5, mfc="white", mec="#444", mew=1.3, zorder=7)
        ax.annotate(f.code, (f.lon, f.lat), xytext=(5, -10),
                    textcoords="offset points", fontsize=7, color="#444", zorder=8)
    lat0 = sum(v.lat for v in net) / len(net)
    ax.set_aspect(1.0 / math.cos(math.radians(lat0)))
    ax.grid(alpha=.25)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"{net.name} — routes, corridors"
                 + (", flown tracks" if tracks else "")
                 + f"\ncorridor ±{c.half_width_m:.0f} m (dashed), "
                   f"uni-directional lanes ±{c.track_separation_m/2:.0f} m (solid)",
                 fontsize=11)
    fig.tight_layout()
    out = os.path.join(OUT, f"routes_{netname}.png")
    fig.savefig(out, dpi=150)
    print(f"  wrote {out}")


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    netname = argv[0] if argv else "nyc"
    pairs = []
    if "--fly" in sys.argv:
        pairs = sys.argv[sys.argv.index("--fly") + 1:]
        pairs = [p for p in pairs if not p.startswith("--")]
    net = load_network(netname)
    os.makedirs(OUT, exist_ok=True)
    a, c = net.airspace, net.corridor

    vps = [dict(code=v.code, name=v.name, lat=v.lat, lon=v.lon) for v in net]
    fixes = [dict(code=f.code, note=f.note, lat=f.lat, lon=f.lon)
             for f in net.fixes.values()]
    routes = []
    for r in net.routes:
        pts = [net.point(w) for w in r.waypoints]
        routes.append(dict(
            name=r.name, note=r.note, waypoints=r.waypoints,
            centre=[[p[0], p[1]] for p in pts],
            right=[[p[0], p[1]] for p in parallel(pts, c.track_separation_m / 2)],
            left=[[p[0], p[1]] for p in parallel(pts, -c.track_separation_m / 2)],
            edge_r=[[p[0], p[1]] for p in parallel(pts, c.half_width_m)],
            edge_l=[[p[0], p[1]] for p in parallel(pts, -c.half_width_m)],
            km=round(net.route_length_km(r.waypoints), 1),
            alt_m=r.cruise_alt_m or a.fl_base_m,
            tier=("trunk" if r.cruise_alt_m else "local"),
            # the levels this route's traffic actually holds: flight levels
            # stack on the TIER base, not on one network-wide base
            levels=[round((r.cruise_alt_m or a.fl_base_m) + k * a.fl_step_m)
                    for k in range(a.n_fl)]))
    # Describe the tiers explicitly: "are all routes at one altitude?" should be
    # answerable from the map rather than from the YAML.
    bases = sorted({r["alt_m"] for r in routes})
    tier_lines = ""
    for b in bases:
        lv = [round(b + k * a.fl_step_m) for k in range(a.n_fl)]
        kind = "trunk" if b > a.fl_base_m else "local"
        n = sum(1 for r in routes if r["alt_m"] == b)
        tier_lines += (f"{kind} tier {b:.0f} m &mdash; {n} route(s)<br>"
                       f"&nbsp;&nbsp;levels {', '.join(str(x) for x in lv)} m<br>")
    tier_legend = ("<span style=\"letter-spacing:-2px\">━━</span> thick = trunk "
                   "tier, thin = local tier<br>" if len(bases) > 1 else "")
    tracks = fly(netname, pairs) if pairs else []
    lat0 = sum(v["lat"] for v in vps) / len(vps)
    lon0 = sum(v["lon"] for v in vps) / len(vps)

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>{net.name} — routes and corridors</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body,#map{{height:100%;margin:0}}
 .panel{{position:absolute;top:10px;right:10px;z-index:1000;background:#fff;
   padding:10px 12px;font:12px/1.45 system-ui,sans-serif;max-width:290px;
   box-shadow:0 1px 6px rgba(0,0,0,.3);border-radius:4px}}
 .panel h3{{margin:0 0 6px;font-size:13px}} .panel code{{font-size:11px}}
 .lbl{{font:11px system-ui;color:#222;text-shadow:0 0 3px #fff,0 0 3px #fff}}
</style></head><body><div id="map"></div>
<div class="panel">
<h3>{net.name}</h3>
<b>Airspace</b><br>band {a.alt_band_m[0]:.0f}–{a.alt_band_m[1]:.0f} m AGL<br>
{tier_lines}holding {a.hold_alt_agl_m:.0f} m<br><br>
<b>Corridor</b><br>half-width {c.half_width_m:.0f} m ({c.half_width_m/1852:.1f} NM)<br>
track separation {c.track_separation_m:.0f} m ({c.track_separation_m/0.3048:.0f} ft)<br><br>
<b>Legend</b><br>
each route has its own colour<br>
{tier_legend}
<span style="letter-spacing:-1px">╌╌</span> corridor edges (&plusmn;{c.half_width_m:.0f} m)<br>
<span style="letter-spacing:-2px">━━</span> the two uni-directional lanes<br>
<span style="color:#111">━</span> flown track, if any<br>
toggle layers, top right<br><br>
{len(routes)} routes, {len(fixes)} fixes, {len(vps)} vertiports
{('<br><br><b>Flown tracks</b><br><span style="color:#111">━</span> '
  + ', '.join(t['od'] for t in tracks) + '<br>dots every 15 s; click for '
  'altitude and bank') if tracks else ''}
</div>
<script>
const VPS={json.dumps(vps)}, FIXES={json.dumps(fixes)}, ROUTES={json.dumps(routes)};
const TRACKS={json.dumps(tracks)};
const map=L.map('map').setView([{lat0:.4f},{lon0:.4f}],10);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
  {{maxZoom:18,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);
// Corridor EDGES are drawn as distinct dashed boundaries, per route, in the
// manner of the ATS-TIGAR display: adjacent corridors have to be separable by
// eye, which a stack of translucent fills is not.
const PAL=['#00b8d4','#7cb342','#fb8c00','#8e24aa','#d81b60',
           '#00897b','#3949ab','#c0ca33','#6d4c41'];
const corridors=L.layerGroup().addTo(map),
      tracksL=L.layerGroup().addTo(map),
      lanes=L.layerGroup().addTo(map);
ROUTES.forEach((r,i)=>{{
  const col=PAL[i%PAL.length];
  L.polygon([...r.edge_r, ...r.edge_l.slice().reverse()],
    {{color:col,weight:0,fillOpacity:.07}}).addTo(corridors);
  [r.edge_r,r.edge_l].forEach(e=>L.polyline(e,
    {{color:col,weight:2,opacity:.9,dashArray:'7,6'}}).addTo(corridors));
  L.polyline(r.centre,{{color:col,weight:1.4,opacity:.55,dashArray:'2,6'}})
    .addTo(corridors);
  const w = (r.tier==='trunk') ? 4.2 : 2.0;
  [r.right,r.left].forEach(t=>L.polyline(t,
    {{color:col,weight:w,opacity:.95}}).addTo(lanes));
  L.polyline(r.centre,{{color:col,weight:10,opacity:0}}).addTo(corridors)
    .bindPopup('<b>'+r.name+'</b><br>'+r.waypoints.join(' → ')+
               '<br>'+r.km+' km &middot; '+r.tier+' tier, cruise '+r.alt_m+
               ' m<br>levels '+r.levels.join(', ')+' m<br><i>'+r.note+'</i>');
}});
TRACKS.forEach(t=>{{
  const pl=L.polyline(t.pts,{{color:'#111',weight:2.2,opacity:.95}}).addTo(tracksL);
  pl.bindPopup('<b>flown '+t.od+'</b>'+(t.diverted?
      ' <span style="color:#b00">(DIVERTED, out of range)</span>':'')+
      '<br>'+t.km+' km flown'+(t.plan_km?' of '+t.plan_km+' planned':'')+
      '<br>'+t.via+'<br>'+t.tier+' tier, cruise '+t.cruise_m+' m<br>'+
      t.min_+' min');
  // a dot every 15 s, carrying speed/altitude/bank
  for(let i=0;i<t.pts.length;i+=8){{
    L.circleMarker(t.pts[i],{{radius:2,color:'#111',fillOpacity:1,weight:0}})
      .addTo(tracksL).bindPopup('t='+t.meta[i][0]+' s<br>alt '+t.meta[i][1]+
                            ' m<br>bank '+t.meta[i][2]+'&deg;');
  }}
}});
FIXES.forEach(f=>L.circleMarker([f.lat,f.lon],
  {{radius:4,color:'#555',fillColor:'#fff',fillOpacity:1,weight:1.5}})
  .addTo(map).bindPopup('<b>'+f.code+'</b><br>'+f.note));
VPS.forEach(v=>{{
  L.circleMarker([v.lat,v.lon],
    {{radius:7,color:'#0b3d2c',fillColor:'#2e9e6b',fillOpacity:.95,weight:2}})
    .addTo(map).bindPopup('<b>'+v.code+'</b><br>'+v.name);
  L.marker([v.lat,v.lon],{{icon:L.divIcon({{className:'lbl',html:v.code,
    iconSize:[40,14],iconAnchor:[-8,8]}})}}).addTo(map);
}});
L.control.layers(null,{{'corridor extent':corridors,
  'uni-directional lanes':lanes,'flown tracks':tracksL}},
  {{collapsed:false}}).addTo(map);
</script></body></html>"""
    if "--png" in sys.argv:
        _static(netname, net, tracks)

    path = os.path.join(OUT, f"routes_{netname}.html")
    with open(path, "w") as f:
        f.write(html)
    print(f"wrote {path}")
    print(f"  {len(routes)} routes, {len(fixes)} fixes, {len(vps)} vertiports")
    for r in routes:
        print(f"    {r['name']:12s} {r['km']:6.1f} km  "
              f"{' → '.join(r['waypoints'])}")


if __name__ == "__main__":
    main()
