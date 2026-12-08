"""
server.py -- RAMSim situation display.

    uv run python research/viewer/tigar/server.py     ->  http://127.0.0.1:8700

Routes
    GET  /            the display
    WS   /ws          state stream, ~12 Hz
    POST /api         control: play/pause/speed/build/schedule
    POST /probe       model interrogation: power, altitude, battery, range, mission
    GET  /geometry    exported OpenVSP geometries, with provenance
    GET  /aero        one swept aero table from build/aero/
"""
from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import json
import os
import sys

import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from engine import Engine                                                 # noqa: E402
from probes import PROBES                                                 # noqa: E402

ENGINE = Engine()
HZ = 12.0

FLOATS = ("duration_h", "demand_per_h", "initial_soc", "battery_kwh", "reserve_min",
          "cruise_speed_kt", "dt_s", "lateral_sep_m", "vertical_sep_m", "lookahead_s",
          "tactical_horizon_s", "max_ground_delay_min",
          "wind_mean_kt", "wind_dir_deg", "wind_kappa", "wind_turbulence",
          "wind_gust_s", "headwind_margin_kt", "iaf_dist_m")
BOOLS = ("wind_shear", "terminal_procedure")


async def index(request):
    return FileResponse(os.path.join(HERE, "static", "index.html"))


# Repo root, for reading the swept aero tables out of build/aero/.
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MESH_DIR = os.path.join(HERE, "static", "mesh")


async def geometry(request):
    """Which exported geometries exist, with their provenance.

    Provenance travels with the mesh deliberately: these are other people's
    models, and a viewer that shows a wing without saying whose model it is
    invites a screenshot with no attribution.
    """
    import json as _json

    out = []
    if os.path.isdir(MESH_DIR):
        for key in sorted(os.listdir(MESH_DIR)):
            man = os.path.join(MESH_DIR, key, "manifest.json")
            if not os.path.exists(man):
                continue
            rec = {"key": key, "base": "/static/mesh/" + key}
            try:
                with open(man) as fh:
                    m = _json.load(fh)
                rec["n_components"] = len(m.get("components") or [])
                rec["units_in_file"] = m.get("units_in_file")
                rec["aero_table"] = m.get("aero_table")
            except (OSError, ValueError) as e:
                rec["error"] = str(e)
            try:
                sys.path.insert(0, os.path.join(ROOT, "src"))
                from ramsim.vehicle import aero as _aero
                e = _aero.manifest()["models"].get(key, {})
                rec["name"] = e.get("name")
                rec["author"] = e.get("author")
                rec["year"] = e.get("year")
                rec["source_url"] = e.get("source_url")
                rec["caveats"] = e.get("caveats")
            except Exception:                                    # noqa: BLE001
                pass
            out.append(rec)
    return JSONResponse({"models": out})


async def aero_table(request):
    """Serve one swept aero table.

    The path comes from a manifest this server wrote, but it arrives over the
    wire, so it is resolved and checked to be inside the repo before any read:
    a viewer must not become a file-disclosure hole for the sake of one JSON.
    """
    rel = request.query_params.get("file", "")
    p = os.path.abspath(os.path.join(ROOT, rel))
    if not p.startswith(ROOT + os.sep) or not p.endswith(".json"):
        return JSONResponse({"error": "refused"}, status_code=400)
    if not os.path.exists(p):
        return JSONResponse({"error": "no such table: %s" % rel},
                            status_code=404)
    return FileResponse(p, media_type="application/json")


async def api(request):
    b = await request.json()
    a = b.get("action")
    if a == "play":
        ENGINE.playing = True
    elif a == "pause":
        ENGINE.playing = False
    elif a == "seek":
        # jump the run forward to sim time t [s] (used by the recorded tour)
        ENGINE.seek(float(b.get("t", 0.0)))
    elif a == "speed":
        # Floor at 1/60 sim-min per wall-second = real time. The old 0.5 floor
        # was meaningless anyway: the tick loop could not go below 80x.
        ENGINE.speed = max(1.0 / 60.0, min(float(b.get("value", 8)), 120.0))
    elif a == "build":
        o = {k: v for k, v in b.items() if k != "action"}
        for k in FLOATS:
            if k in o and o[k] not in (None, ""):
                o[k] = float(o[k])
        for k in ("seed", "wind_seed"):
            if o.get(k) not in (None, ""):
                o[k] = int(o[k])
        for k in BOOLS:
            if k in o:
                o[k] = str(o[k]).lower() in ("1", "true", "on", "yes")
        ENGINE.build(**o)
    elif a == "schedule":
        n = ENGINE.import_schedule(b.get("rows") or [])
        return JSONResponse({**ENGINE.geometry(), "imported_rows": n})
    elif a == "clear_schedule":
        ENGINE.clear_schedule()
    return JSONResponse(ENGINE.geometry())


async def probe(request):
    b = await request.json()
    name = b.pop("probe", "power")
    fn = PROBES.get(name)
    if fn is None:
        return JSONResponse({"error": f"unknown probe {name!r}"}, status_code=400)
    kw = {}
    for k, v in b.items():
        if v in (None, ""):
            continue
        try:
            kw[k] = float(v)
        except (TypeError, ValueError):
            kw[k] = v
    try:
        return JSONResponse(await asyncio.to_thread(fn, **kw))
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)


async def explain(request):
    """The tactical probe: what MVP would command for one pair, computed
    without applying it."""
    b = await request.json()
    try:
        return JSONResponse(ENGINE.explain(int(b["a"]), int(b["b"])))
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=400)


async def vertiport(request):
    b = await request.json()
    return JSONResponse(ENGINE.vertiport(str(b.get("code", "")).upper(),
                                         freeze=bool(b.get("freeze"))))


async def safety(request):
    """Every safety event so far, in full. JSON by default, CSV with ?csv=1."""
    kinds = request.query_params.getlist("kind") or None
    data = ENGINE.safety(kinds)
    if request.query_params.get("csv"):
        cols = ["kind", "clock", "t", "cs", "other_cs", "near_code", "near_km",
                "lat", "lon", "alt_m", "phase", "sep_m", "sep_z_m", "geometry",
                "soc", "reason"]
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(cols)
        for r in data.get("rows", []):
            near = r.get("near") or {}
            row = dict(r, near_code=near.get("code"), near_km=near.get("km"))
            w.writerow(["" if row.get(c) is None else row.get(c) for c in cols])
        return PlainTextResponse(out.getvalue(), media_type="text/csv", headers={
            "content-disposition": 'attachment; filename="safety_events.csv"'})
    return JSONResponse(data)


async def ws(socket: WebSocket):
    await socket.accept()
    await socket.send_text(json.dumps(ENGINE.geometry()))
    try:
        while True:
            await socket.send_text(json.dumps(ENGINE.snapshot()))
            await asyncio.sleep(1.0 / HZ)
    except (WebSocketDisconnect, RuntimeError):
        pass


@contextlib.asynccontextmanager
async def lifespan(app):
    # The SciTech paper's configuration: terminal procedure on, battery with
    # 450 Wh/kg cells (pack energy x1.5625 at unchanged mass: 309.375 kWh),
    # CD-RBS, 130 flights/h, seed 5.
    ENGINE.build(network="tn_vhatt", duration_h=3.0, demand_per_h=130.0, seed=5,
                 terminal_procedure=True, battery_kwh=309.375)
    ENGINE.start()
    print("\n  RAMSim situation display  ->  http://127.0.0.1:8700\n")
    yield
    ENGINE.shutdown()


# ---------------------------------------------------------------- basemap tiles
# Tiles are fetched through this server so the browser sees them as same-origin.
# Drawn straight from a tile server, they "taint" the scope canvas, and a tainted
# canvas cannot be recorded (RECORD TOUR) or read back. Cached in memory.
TILE_SRC = {
    "esri_dark": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    "esri_topo": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    "esri_image": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    "osm": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}
_TILES: dict = {}


def _fetch_tile(url: str):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "ramsim-tigar/0.2 (local situation display)"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read(), r.headers.get("Content-Type", "image/png")


async def tile(request):
    p = request.path_params["p"]
    z, x, y = (int(request.path_params[k]) for k in ("z", "x", "y"))
    src = TILE_SRC.get(p)
    if src is None:
        return PlainTextResponse("unknown provider", status_code=404)
    key = (p, z, x, y)
    hit = _TILES.get(key)
    if hit is None:
        try:
            hit = await asyncio.to_thread(_fetch_tile, src.format(z=z, x=x, y=y))
        except Exception:
            return PlainTextResponse("tile unavailable", status_code=502)
        if len(_TILES) > 4000:
            _TILES.pop(next(iter(_TILES)))
        _TILES[key] = hit
    body, ctype = hit
    return Response(body, media_type=ctype, headers={"Cache-Control": "max-age=86400"})


app = Starlette(lifespan=lifespan, routes=[
    Route("/", index),
    Route("/api", api, methods=["POST"]),
    Route("/probe", probe, methods=["POST"]),
    Route("/explain", explain, methods=["POST"]),
    Route("/vertiport", vertiport, methods=["POST"]),
    Route("/safety", safety, methods=["GET"]),
    Route("/geometry", geometry, methods=["GET"]),
    Route("/tiles/{p}/{z:int}/{x:int}/{y:int}", tile, methods=["GET"]),
    Route("/aero", aero_table, methods=["GET"]),
    WebSocketRoute("/ws", ws),
    Mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static"),
])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8700, log_level="warning")
