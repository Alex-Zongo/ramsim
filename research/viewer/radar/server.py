"""
server.py -- Starlette app: static display, a WebSocket state stream, a control API.

    uv run python research/viewer/radar/server.py       (then open localhost:8600)

The browser never drives the simulation. It subscribes to a state stream and
sends control messages; the engine thread runs independently. That is what
makes the display flow instead of stepping.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys

import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from engine import Engine                                             # noqa: E402

ENGINE = Engine()
STREAM_HZ = 12.0          # state pushes per second; the client interpolates between


async def index(request):
    return FileResponse(os.path.join(HERE, "static", "index.html"))


async def api(request):
    """Control surface. Everything the panels can change goes through here."""
    body = await request.json()
    act = body.get("action")
    if act == "play":
        ENGINE.play()
    elif act == "pause":
        ENGINE.pause()
    elif act == "speed":
        ENGINE.speed = max(0.25, min(float(body.get("value", 1.0)), 64.0))
    elif act == "build":
        opts = {k: v for k, v in body.items() if k not in ("action",)}
        for k in ("duration_h", "demand_per_h", "initial_soc", "battery_kwh",
                  "reserve_min", "cruise_speed_kt", "dt_s", "lateral_sep_m",
                  "vertical_sep_m", "lookahead_s", "tactical_horizon_s",
                  "max_ground_delay_min"):
            if k in opts:
                opts[k] = float(opts[k])
        if "seed" in opts:
            opts["seed"] = int(opts["seed"])
        ENGINE.build(**opts)
    return JSONResponse(ENGINE.geometry())


async def ws(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_text(json.dumps(ENGINE.geometry()))
    last_seq = -1
    try:
        while True:
            snap = ENGINE.snapshot()
            if snap:
                await websocket.send_text(json.dumps(snap))
            await asyncio.sleep(1.0 / STREAM_HZ)
    except (WebSocketDisconnect, RuntimeError):
        pass


@contextlib.asynccontextmanager
async def lifespan(app):
    # Starlette dropped on_event; this is the supported hook.
    ENGINE.build(network="tn_vhatt", duration_h=3.0, demand_per_h=90.0)
    ENGINE.start()
    print("\n  RAMSim radar  ->  http://127.0.0.1:8600\n")
    yield
    ENGINE.shutdown()


app = Starlette(lifespan=lifespan, routes=[
    Route("/", index),
    Route("/api", api, methods=["POST"]),
    WebSocketRoute("/ws", ws),
    Mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static"),
])


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8600, log_level="warning")
