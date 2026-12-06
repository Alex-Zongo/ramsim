"""Plotly figures for the web viewer; all functions are UI-framework agnostic."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PHASE_COLORS = {
    "climb": "#3B82F6",
    "cruise": "#0F766E",
    "descent": "#7C3AED",
    "tma_hold": "#D97706",
    "approach": "#DC2626",
}
INK = "#172033"
GRID = "#D8DEE8"


def callsign(fid) -> str:
    return f"RAM{int(fid) + 1:03d}"


def _layout(fig, *, height=520, title=None):
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=22, r=22, t=55 if title else 22, b=24),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, Arial, sans-serif", color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _route_coordinates(net):
    paths = []
    for route in net.routes:
        paths.append((route.name, [net.point(w) for w in route.waypoints]))
    return paths


def network_map(net, active: pd.DataFrame | None = None, selected_fid=None):
    fig = go.Figure()
    for name, coords in _route_coordinates(net):
        lat, lon = zip(*coords)
        fig.add_trace(
            go.Scattermap(
                lat=lat,
                lon=lon,
                mode="lines",
                line=dict(width=2, color="#7890A8"),
                hovertemplate=f"{name}<extra></extra>",
                showlegend=False,
            )
        )
    if net.fixes:
        fixes = list(net.fixes.values())
        fig.add_trace(
            go.Scattermap(
                lat=[f.lat for f in fixes], lon=[f.lon for f in fixes],
                text=[f.code for f in fixes], mode="markers",
                marker=dict(size=7, color="#7B8798"),
                hovertemplate="Fix %{text}<extra></extra>", name="Route fixes",
            )
        )
    ports = list(net.vertiports.values())
    fig.add_trace(
        go.Scattermap(
            lat=[v.lat for v in ports], lon=[v.lon for v in ports],
            text=[f"{v.code} · {v.name or v.code}" for v in ports],
            mode="markers", marker=dict(size=13, color="#183B56"),
            hovertemplate="%{text}<extra></extra>", name="Vertiports",
        )
    )
    if active is not None and not active.empty:
        labels = [callsign(v) for v in active.fid]
        phases = active.phase.astype(str).tolist()
        colors = [PHASE_COLORS.get(p, "#2563EB") for p in phases]
        shown = [c if selected_fid is not None and int(f) == int(selected_fid) else ""
                 for c, f in zip(labels, active.fid)]
        fig.add_trace(
            go.Scattermap(
                lat=active.lat, lon=active.lon, text=shown,
                customdata=np.column_stack([labels, phases, active.z, active.soc * 100]),
                mode="markers+text", textposition="top right",
                marker=dict(size=11, color=colors),
                hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]}<br>"
                               "%{customdata[2]:.0f} m AGL<br>SoC %{customdata[3]:.1f}%<extra></extra>"),
                name="Aircraft",
            )
        )
    lat0, lon0 = net.centroid()
    fig.update_layout(
        map=dict(style="open-street-map", center=dict(lat=lat0, lon=lon0), zoom=6.1),
        height=610, margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
    )
    return fig


def live_map(net, active: pd.DataFrame, tracks: pd.DataFrame | None = None,
             selected_fid=None):
    """Clean operational map for the incremental viewer."""
    fig = go.Figure()
    for _, coords in _route_coordinates(net):
        lat, lon = zip(*coords)
        fig.add_trace(go.Scattermap(
            lat=lat, lon=lon, mode="lines", hoverinfo="skip",
            line=dict(width=1.5, color="#9AA7B5"), showlegend=False,
        ))
    if tracks is not None and not tracks.empty:
        lat0, lon0 = net.centroid()
        geo = add_latlon(tracks, lat0, lon0)
        for fid, path in geo.groupby("fid"):
            if selected_fid is not None and int(fid) != int(selected_fid):
                continue
            fig.add_trace(go.Scattermap(
                lat=path.lat, lon=path.lon, mode="lines", hoverinfo="skip",
                line=dict(width=3 if selected_fid is not None else 1,
                          color="#27364A" if selected_fid is not None else "#C4CCD5"),
                opacity=.9 if selected_fid is not None else .45, showlegend=False,
            ))
    ports = list(net.vertiports.values())
    fig.add_trace(go.Scattermap(
        lat=[v.lat for v in ports], lon=[v.lon for v in ports],
        text=[f"<b>{v.code}</b><br>{v.name or v.code}" for v in ports],
        mode="markers", marker=dict(size=12, color="#FFFFFF"),
        hovertemplate="%{text}<extra></extra>", showlegend=False,
    ))
    if active is not None and not active.empty:
        lat0, lon0 = net.centroid()
        geo = add_latlon(active, lat0, lon0)
        pinned = [c if selected_fid is not None and int(f) == int(selected_fid) else ""
                  for c, f in zip(geo.callsign, geo.fid)]
        fig.add_trace(go.Scattermap(
            lat=geo.lat, lon=geo.lon, text=pinned, mode="markers+text",
            textposition="top right",
            marker=dict(size=14, color=[PHASE_COLORS.get(p, "#2563EB") for p in geo.phase]),
            customdata=np.column_stack([
                geo.callsign, geo.origin, geo.destination, geo.phase,
                geo.z, geo.speed_ms / .514444, geo.soc * 100, geo.power_kw,
            ]),
            hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]} → %{customdata[2]}"
                           "<br>%{customdata[3]} · %{customdata[4]:.0f} m AGL"
                           "<br>%{customdata[5]:.0f} kt · SoC %{customdata[6]:.1f}%"
                           "<br>%{customdata[7]:.0f} kW<extra></extra>"),
            showlegend=False,
        ))
    lat0, lon0 = net.centroid()
    if selected_fid is not None and active is not None and not active.empty:
        focus = active[active.fid == selected_fid]
        if not focus.empty:
            focused = add_latlon(focus, lat0, lon0).iloc[0]
            lat0, lon0 = focused.lat, focused.lon
    fig.update_layout(
        map=dict(style="carto-positron", center=dict(lat=lat0, lon=lon0),
                 zoom=8.0 if selected_fid is not None else 6.1),
        height=650, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#F8F9FB", uirevision="live-map",
    )
    return fig


def live_3d(net, active: pd.DataFrame, tracks: pd.DataFrame | None = None,
            selected_fid=None):
    fig = go.Figure()
    lat0, lon0 = net.centroid()
    radius = 6_371_008.8
    for vp in net.vertiports.values():
        x = math.radians(vp.lon - lon0) * radius * math.cos(math.radians(lat0))
        y = math.radians(vp.lat - lat0) * radius
        fig.add_trace(go.Scatter3d(
            x=[x], y=[y], z=[0], text=[vp.code], mode="markers+text",
            marker=dict(size=4, color="#FFFFFF", line=dict(width=2, color="#27364A")),
            textfont=dict(size=11, color="#5D6876"), hoverinfo="text", showlegend=False,
        ))
    if tracks is not None and not tracks.empty:
        for fid, path in tracks.groupby("fid"):
            if selected_fid is not None and int(fid) != int(selected_fid):
                continue
            fig.add_trace(go.Scatter3d(
                x=path.x, y=path.y, z=path.z, mode="lines", hoverinfo="skip",
                line=dict(width=5 if selected_fid is not None else 2,
                          color="#27364A" if selected_fid is not None else "#C7CFD8"),
                showlegend=False,
            ))
    if active is not None and not active.empty:
        labels = active.callsign if selected_fid is not None else [""] * len(active)
        fig.add_trace(go.Scatter3d(
            x=active.x, y=active.y, z=active.z, mode="markers+text", text=labels,
            marker=dict(size=6, color=[PHASE_COLORS.get(p, "#2563EB") for p in active.phase],
                        line=dict(width=1, color="white")),
            customdata=np.column_stack([active.callsign, active.phase, active.soc * 100]),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>SoC %{customdata[2]:.1f}%<extra></extra>",
            showlegend=False,
        ))
    fig.update_layout(
        height=650, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#F8F9FB",
        scene=dict(
            bgcolor="#F8F9FB", aspectmode="manual", aspectratio=dict(x=1.5, y=1.5, z=.35),
            xaxis=dict(title="East", gridcolor="#E4E8ED", showbackground=False),
            yaxis=dict(title="North", gridcolor="#E4E8ED", showbackground=False),
            zaxis=dict(title="Altitude AGL [m]", gridcolor="#E4E8ED", showbackground=False),
        ),
        uirevision="live-3d",
    )
    return fig


def add_latlon(tracks: pd.DataFrame, lat0: float, lon0: float) -> pd.DataFrame:
    out = tracks.copy()
    radius = 6_371_008.8
    out["lat"] = lat0 + np.degrees(out["y"] / radius)
    out["lon"] = lon0 + np.degrees(out["x"] / (radius * math.cos(math.radians(lat0))))
    return out


def snapshot(tracks: pd.DataFrame, t: float) -> pd.DataFrame:
    if tracks.empty:
        return tracks
    available = tracks.loc[tracks.t <= t]
    if available.empty:
        return tracks.iloc[0:0]
    latest = available.sort_values("t").groupby("fid", as_index=False).tail(1)
    # Recording stops as soon as a flight lands.  Without this freshness gate its
    # last airborne sample would remain painted over the destination forever.
    times = np.sort(tracks.t.unique())
    cadence = float(np.median(np.diff(times))) if len(times) > 1 else 8.0
    return latest[latest.t >= t - max(1.5 * cadence, 1.0)]


def airspace_3d(result, selected_fid=None, max_frames: int = 160):
    tracks = result.tracks.copy()
    fig = go.Figure()
    for _, row in result.nodes.iterrows():
        fig.add_trace(go.Scatter3d(
            x=[row.x], y=[row.y], z=[0], mode="markers+text", text=[row.code],
            marker=dict(size=5, color="#183B56"), textposition="top center",
            hovertemplate=f"{row['name']}<extra></extra>", showlegend=False,
        ))
    if tracks.empty:
        return _layout(fig, height=650, title="3-D airspace playback")
    times = np.sort(tracks.t.unique())
    times = times[np.linspace(0, len(times) - 1, min(len(times), max_frames)).astype(int)]
    first = snapshot(tracks, times[0])
    fig.add_trace(_aircraft_trace(first, selected_fid))
    frames = []
    for t in times:
        frame = snapshot(tracks, t)
        frames.append(go.Frame(data=[_aircraft_trace(frame, selected_fid)],
                               traces=[len(fig.data) - 1], name=f"{t:.0f}"))
    fig.frames = frames
    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=45, b=0),
        title="3-D airspace playback",
        scene=dict(
            xaxis_title="East [m]", yaxis_title="North [m]", zaxis_title="Altitude AGL [m]",
            bgcolor="#F6F8FB", aspectmode="manual", aspectratio=dict(x=1.6, y=1.6, z=.35),
        ),
        updatemenus=[dict(
            type="buttons", direction="left", x=0.02, y=0.02,
            buttons=[
                dict(label="Play", method="animate", args=[None, {"frame": {"duration": 90}, "fromcurrent": True}]),
                dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0}, "mode": "immediate"}]),
            ],
        )],
        sliders=[dict(
            currentvalue={"prefix": "Simulation time: ", "suffix": " s"},
            steps=[dict(method="animate", label=f"{float(t)/60:.0f}m",
                        args=[[f"{t:.0f}"], {"mode": "immediate", "frame": {"duration": 0}}])
                   for t in times],
        )],
    )
    return fig


def _aircraft_trace(frame: pd.DataFrame, selected_fid=None):
    labels = [callsign(v) for v in frame.fid]
    phases = frame.phase.astype(str).tolist()
    colors = [PHASE_COLORS.get(p, "#2563EB") for p in phases]
    text = [c if selected_fid is not None and int(f) == int(selected_fid) else ""
            for c, f in zip(labels, frame.fid)]
    return go.Scatter3d(
        x=frame.x, y=frame.y, z=frame.z, mode="markers+text", text=text,
        textposition="top center", marker=dict(size=5, color=colors, line=dict(width=.5, color="white")),
        customdata=np.column_stack([labels, phases, frame.soc * 100]) if len(frame) else None,
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>SoC %{customdata[2]:.1f}%<extra></extra>",
        name="Aircraft",
    )


def operational_timeline(result):
    data = result.timeline.melt("t", value_vars=["airborne", "holding", "done", "diverted"],
                                var_name="state", value_name="aircraft")
    data["time_min"] = data.t / 60.0
    fig = px.line(data, x="time_min", y="aircraft", color="state",
                  color_discrete_map={"airborne": "#2563EB", "holding": "#D97706",
                                      "done": "#0F766E", "diverted": "#DC2626"})
    return _layout(fig, title="Network state over time")


def delay_distribution(result):
    frame = result.executed.copy()
    if frame.empty:
        return _layout(go.Figure(), title="Departure delay")
    frame["departure delay [min]"] = frame.dep_delay_s / 60.0
    fig = px.histogram(frame, x="departure delay [min]", color="status", nbins=24,
                       color_discrete_sequence=["#0F766E", "#D97706", "#DC2626", "#64748B"])
    return _layout(fig, title="Departure delay by outcome")


def energy_scatter(result):
    frame = result.executed.dropna(subset=["soc_arr"]).copy()
    if frame.empty:
        return _layout(go.Figure(), title="Arrival energy margin")
    frame["arrival SoC [%]"] = 100 * frame.soc_arr
    frame["energy [kWh]"] = frame.energy_kwh
    fig = px.scatter(frame, x="energy [kWh]", y="arrival SoC [%]", color="status",
                     hover_data=["fid", "origin", "requested_dest", "hold_min"])
    fig.add_hline(y=100 * result.model.reserve_soc(), line_dash="dash", line_color="#DC2626",
                  annotation_text="reserve")
    return _layout(fig, title="Arrival energy margin")


def power_figure(curve: pd.DataFrame, cruise_speed_kt: float):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve.speed_kt, y=curve.shaft_power_kw, mode="lines",
                             name="Shaft power", line=dict(width=3, color="#2563EB")))
    fig.add_trace(go.Scatter(x=curve.speed_kt, y=curve.pack_power_kw, mode="lines",
                             name="Pack power", line=dict(width=3, color="#0F766E")))
    fig.add_vline(x=cruise_speed_kt, line_dash="dash", line_width=2, line_color="#D97706",
                  annotation_text=f"selected cruise · {cruise_speed_kt:.0f} kt")
    fig.update_xaxes(title="Airspeed [kt]")
    fig.update_yaxes(title="Power [kW]")
    return _layout(fig, height=560, title="Level-flight power envelope")


def conflict_probe(result, event_index: int, window_s: float = 90.0):
    events = result.events
    if events.empty:
        return _layout(go.Figure(), title="Tactical conflict probe")
    event = events.iloc[event_index]
    fids = [event.fid]
    if "other" in event and pd.notna(event.other):
        fids.append(event.other)
    window = result.tracks[
        result.tracks.fid.isin(fids)
        & result.tracks.t.between(event.t - window_s, event.t + window_s)
    ].copy()
    window["callsign"] = window.fid.map(callsign)
    fig = px.line(window, x="x", y="y", color="callsign", markers=True,
                  hover_data=["t", "z", "phase", "soc"])
    fig.add_shape(type="circle", xref="x", yref="y",
                  x0=event.x - result.config.lateral_sep_m,
                  x1=event.x + result.config.lateral_sep_m,
                  y0=event.y - result.config.lateral_sep_m,
                  y1=event.y + result.config.lateral_sep_m,
                  line=dict(color="#DC2626", dash="dot"), fillcolor="rgba(220,38,38,.06)")
    fig.add_annotation(x=event.x, y=event.y, text=str(event.kind), showarrow=True)
    # Draw short, data-coordinate arrows for the response actually flown.  The
    # event label also exposes the commanded heading/speed change when available.
    for fid in fids:
        path = window[window.fid == fid].sort_values("t")
        before = path[path.t <= event.t].tail(1)
        after = path[path.t > event.t].head(1)
        if before.empty or after.empty:
            continue
        b, a = before.iloc[0], after.iloc[0]
        detail = callsign(fid)
        if int(fid) == int(event.fid):
            if "dpsi_deg" in event and pd.notna(event.get("dpsi_deg")):
                detail += f" · Δψ {event.dpsi_deg:+.1f}°"
            if "dv_ms" in event and pd.notna(event.get("dv_ms")):
                detail += f" · ΔV {event.dv_ms:+.1f} m/s"
        fig.add_annotation(x=a.x, y=a.y, ax=b.x, ay=b.y, xref="x", yref="y",
                           axref="x", ayref="y", text=detail, showarrow=True,
                           arrowhead=3, arrowsize=1.3, arrowwidth=2)
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return _layout(fig, height=580, title="Tactical conflict probe · plan view")
