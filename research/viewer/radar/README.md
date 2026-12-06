# RAMSim situation display

A radar-style live view of the simulator, in the manner of NASA LaRC's
ATS-TIGAR: dark scope, plan view on a map, directional targets with velocity
leaders and data blocks.

    uv run python research/viewer/radar/server.py
    open http://127.0.0.1:8600

## Why it is not Streamlit

The Streamlit viewer advanced the simulation *inside the page render*: each tick
called `live.advance()`, rebuilt a Plotly figure from scratch, and Streamlit
re-ran the whole script to display it. That is a slideshow, not an animation,
which is what "showing images every time step" looks like. No amount of styling
fixes it, because the frame rate is bounded by a full server round-trip plus a
figure rebuild.

Here the three concerns are separated:

| | runs at | owned by |
|---|---|---|
| simulation | 20 ticks/s wall clock, × the speed multiplier | `engine.py`, its own thread |
| state stream | 12 Hz | `server.py`, a WebSocket |
| display | the monitor's refresh rate | `radar.js`, `requestAnimationFrame` |

The snapshot carries each aircraft's **velocity** as well as its position, so
the browser dead-reckons forward between packets. At 12 Hz and typical cruise
that is about 5 m of extrapolation per frame — invisible — so a 4-second
simulation step renders as continuous motion. Nothing on the display waits for
a packet in order to move.

## Layout

- `engine.py` — wraps `web_dashboard.scenario.LiveRun`, runs it on a thread,
  serialises geometry (once per scenario) and state (per frame). Converts the
  simulator's local ENU metres back to lat/lon for the tile map.
- `server.py` — Starlette: `/` the page, `/ws` the stream, `/api` control.
- `static/radar.js` — web-mercator projection, tile cache, dead reckoning,
  scope rendering.

## Reading the scope

Targets are chevrons on track, coloured by flight phase, with a leader line
showing where the aircraft will be in 60 seconds. The data block carries
callsign, altitude and ground speed; selecting one adds state of charge and the
origin-destination pair. A target below 30% state of charge turns red
regardless of phase, because that is the condition worth seeing from across the
room. Intrusions draw a crossed ring that fades over 90 seconds; resolutions
draw a plain one.
