"""RAMSim Live Research Workbench.

Run from the repository root:
    uv run streamlit run research/viewer/webapp.py
"""
from __future__ import annotations

import dataclasses
import html

import pandas as pd
import streamlit as st

from ramsim.networks import available, load_network

from web_dashboard.figures import (
    callsign, conflict_probe, delay_distribution, energy_scatter, live_3d,
    live_map, network_map, operational_timeline, power_figure,
)
from web_dashboard.scenario import (
    ScenarioConfig, apply_network_table, build_vehicle, generated_schedule,
    network_table, power_sweep, prepare_live_run, scenario_yaml,
    uploaded_network, uploaded_schedule,
)


st.set_page_config(page_title="RAMSim · Live operations", page_icon="✈", layout="wide")
st.markdown("""
<style>
  :root {--ink:#273142; --muted:#717B89; --line:#DDE2E8; --panel:#F3F5F8;
         --accent:#E85B55; --blue:#3B82F6; --green:#16836B; --amber:#D88A18;}
  .stApp {background:#FFFFFF; color:var(--ink);}
  .block-container {max-width:1680px; padding-top:1.4rem; padding-bottom:3rem;}
  [data-testid="stSidebar"] {background:var(--panel); border-right:1px solid var(--line);}
  [data-testid="stSidebar"] .block-container {padding-top:1.4rem;}
  [data-testid="stMetric"] {background:#FFF; border:1px solid var(--line);
    border-radius:12px; padding:12px 15px; box-shadow:0 1px 2px rgba(20,30,45,.03);}
  [data-testid="stMetricLabel"] {color:var(--muted); font-size:.76rem; text-transform:uppercase;
    letter-spacing:.06em;}
  [data-testid="stMetricValue"] {color:var(--ink); font-size:1.45rem; font-weight:650;}
  div[data-testid="stPlotlyChart"] {border:1px solid var(--line); border-radius:14px;
    overflow:hidden; background:#F8F9FB;}
  .eyebrow {font-size:.72rem; font-weight:700; color:var(--accent); letter-spacing:.12em;
    text-transform:uppercase; margin-bottom:.3rem;}
  .page-title {font-size:2rem; line-height:1.1; font-weight:690; letter-spacing:-.035em;
    margin:0; color:var(--ink);}
  .page-subtitle {color:var(--muted); font-size:.96rem; margin:.5rem 0 1.25rem; max-width:900px;}
  .viewer-legend {display:flex; flex-wrap:wrap; align-items:center; gap:15px; padding:9px 12px;
    color:#536070; font-size:.82rem; border:1px solid var(--line); border-bottom:0;
    border-radius:12px 12px 0 0; background:#FFF;}
  .dot {display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px;}
  .flight-card,.event-card,.empty-card {border:1px solid var(--line); border-radius:13px;
    background:#FFF; padding:16px 17px; margin-bottom:10px;}
  .flight-card h3 {font-size:1.25rem; margin:0 0 2px;}
  .chip {display:inline-block; border:1px solid #D8DDE4; background:#F7F8FA; border-radius:999px;
    padding:2px 8px; margin-right:4px; color:#5C6673; font-size:.72rem;}
  .readout {display:grid; grid-template-columns:1fr 1fr; gap:13px; margin-top:16px;}
  .readout span {display:block; color:#858E99; font-size:.66rem; font-weight:700;
    letter-spacing:.07em; text-transform:uppercase;}
  .readout strong {display:block; font-size:1.05rem; margin-top:2px; font-variant-numeric:tabular-nums;}
  .event-card {padding:11px 13px; font-size:.8rem; color:#586372;}
  .event-card strong {color:var(--ink);}
  .section-label {font-size:.78rem; font-weight:700; letter-spacing:.07em;
    text-transform:uppercase; color:#7A8491; margin:12px 0 8px;}
  .status-live {display:inline-flex; align-items:center; gap:7px; font-size:.8rem; color:#52606D;}
  .pulse {width:8px;height:8px;border-radius:50%;background:#1A9B78;box-shadow:0 0 0 4px #DDF3EC;}
  .status-paused .pulse {background:#98A1AD;box-shadow:none;}
  h1,h2,h3 {color:var(--ink); letter-spacing:-.02em;}
  button[kind="primary"] {background:var(--ink); border-color:var(--ink);}
  div[data-baseweb="tab-list"] {gap:1.1rem;}
  div[data-baseweb="tab-highlight"] {background:var(--accent);}
</style>
""", unsafe_allow_html=True)


def _init():
    defaults = {
        "config": ScenarioConfig(), "network_name": "tn", "network_table": None,
        "custom_network": None, "schedule": None, "live": None, "playing": False,
        "speed": 16, "viewer_mode": "Map", "selected_fid": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state.network_table is None:
        st.session_state.network_table = network_table(load_network("tn"))


_init()


def _header(kicker: str, title: str, subtitle: str):
    st.markdown(f'<div class="eyebrow">{kicker}</div><div class="page-title">{title}</div>'
                f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def _network():
    base = st.session_state.custom_network or load_network(st.session_state.config.network)
    return apply_network_table(base, st.session_state.network_table)


def _set_network(name: str):
    if name != st.session_state.network_name:
        st.session_state.network_name = name
        st.session_state.custom_network = None
        st.session_state.network_table = network_table(load_network(name))
        st.session_state.schedule = None
        st.session_state.live = None


def _scenario_sidebar():
    c = st.session_state.config
    st.sidebar.markdown("### Scenario")
    network = st.sidebar.selectbox("Network", available(), index=available().index(c.network))
    _set_network(network)
    vehicle = st.sidebar.selectbox("Aircraft", ["joby", "nasa", "paper"],
                                   index=["joby", "nasa", "paper"].index(c.vehicle))
    strategic = st.sidebar.selectbox("Strategic", ["rbs", "state-based", "intersection", "none"],
                                     index=["rbs", "state-based", "intersection", "none"].index(c.strategic))
    tactical = st.sidebar.selectbox("Tactical", ["right-of-way", "cooperative-mvp", "lateral-offset", "none"],
                                    index=["right-of-way", "cooperative-mvp", "lateral-offset", "none"].index(c.tactical))
    with st.sidebar.expander("Demand and timing"):
        demand = st.slider("Offered departures [flights/h]", 1.0, 180.0, c.demand_per_h, 1.0)
        duration = st.slider("Demand window [h]", .25, 8.0, c.duration_h, .25)
        seed = st.number_input("Seed", 0, 10000, c.seed)
    st.session_state.config = dataclasses.replace(
        c, network=network, vehicle=vehicle, strategic=strategic, tactical=tactical,
        demand_per_h=demand, duration_h=duration, seed=int(seed),
    )


def _new_live_run():
    config = st.session_state.config
    net = _network()
    model = build_vehicle(config)
    schedule = st.session_state.schedule or generated_schedule(config, net, model)
    if not schedule:
        st.error("No runnable flights were produced. Increase the demand window or load a schedule.")
        return
    st.session_state.schedule = schedule
    st.session_state.live = prepare_live_run(config, net, model, schedule)
    st.session_state.playing = True
    st.session_state.selected_fid = None


def _clock(seconds: float) -> str:
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _flight_card(row):
    phase = str(row.phase).replace("_", " ").title()
    return f"""
    <div class="flight-card">
      <h3>{html.escape(row.callsign)}</h3>
      <span class="chip">{html.escape(row.origin)} → {html.escape(row.destination)}</span>
      <span class="chip">{phase}</span>
      <div class="readout">
        <div><span>Altitude</span><strong>{row.z:,.0f} m</strong></div>
        <div><span>Airspeed</span><strong>{row.speed_ms/.514444:,.0f} kt</strong></div>
        <div><span>State of charge</span><strong>{100*row.soc:.1f}%</strong></div>
        <div><span>Pack power</span><strong>{row.power_kw:,.0f} kW</strong></div>
        <div><span>Heading</span><strong>{(row.heading_rad*180/3.14159265)%360:03.0f}°</strong></div>
        <div><span>Bank</span><strong>{row.bank_deg:+.1f}°</strong></div>
        <div><span>Holding</span><strong>{row.hold_min:.1f} min</strong></div>
        <div><span>Resolutions</span><strong>{int(row.resolutions)}</strong></div>
      </div>
    </div>"""


def _event_feed(events: pd.DataFrame, limit=5):
    st.markdown('<div class="section-label">Latest events</div>', unsafe_allow_html=True)
    if events.empty:
        st.markdown('<div class="empty-card">No deconfliction or operational events yet.</div>',
                    unsafe_allow_html=True)
        return
    for _, event in events.tail(limit).iloc[::-1].iterrows():
        other = f" with {callsign(event.other)}" if "other" in event and pd.notna(event.other) else ""
        st.markdown(
            f'<div class="event-card"><strong>{html.escape(str(event.kind).replace("_", " ").title())}</strong>'
            f' · {callsign(event.fid)}{other}<br>T+{_clock(event.t)} · '
            f'{html.escape(str(event.phase).replace("_", " "))}</div>', unsafe_allow_html=True,
        )


@st.fragment(run_every=.45)
def _live_surface():
    live = st.session_state.live
    if live is None:
        st.markdown("""
          <div class="viewer-legend"><strong>Network structure</strong>
            <span><i class="dot" style="background:#183B56"></i>Vertiport</span>
            <span><i class="dot" style="background:#7B8798"></i>Route fix</span>
            <span style="display:inline-flex;align-items:center;gap:6px">
              <i style="display:inline-block;width:22px;border-top:2px solid #7890A8"></i>Published route
            </span>
            <span style="margin-left:auto;color:#8A929D">Hover a point or route for details</span>
          </div>""", unsafe_allow_html=True)
        st.plotly_chart(network_map(_network()), width="stretch", config={"displayModeBar": False})
        return
    controls = st.columns([1.1, .7, 2.4, 1.5, 2.0])
    play_label = "Pause" if st.session_state.playing else "Resume"
    if controls[0].button(play_label, type="primary", width="stretch"):
        st.session_state.playing = not st.session_state.playing
    if controls[1].button("↺", help="Restart this scenario", width="stretch"):
        _new_live_run()
        live = st.session_state.live
    speed = controls[2].segmented_control("Simulation speed", [1, 4, 16, 64],
                                         default=st.session_state.speed, format_func=lambda x: f"{x}×",
                                         label_visibility="collapsed")
    st.session_state.speed = speed or st.session_state.speed
    mode = controls[3].segmented_control("View", ["Map", "3-D"],
                                        default=st.session_state.viewer_mode,
                                        label_visibility="collapsed")
    st.session_state.viewer_mode = mode or st.session_state.viewer_mode
    status_class = "status-live" if st.session_state.playing else "status-live status-paused"
    controls[4].markdown(
        f'<div class="{status_class}"><span class="pulse"></span>'
        f'{"SIMULATING" if st.session_state.playing else "PAUSED"} · T+{_clock(live.sim.t)}</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.playing and not live.complete:
        steps = max(1, round(st.session_state.speed * .45 / live.sim.sp.dt))
        live.advance(steps)
    if live.complete:
        st.session_state.playing = False
    active = live.active()
    summary = live.sim.summary()
    m = st.columns(6)
    m[0].metric("Simulation time", _clock(live.sim.t))
    m[1].metric("Airborne", len(active))
    m[2].metric("Holding", int((active.phase == "tma_hold").sum()) if not active.empty else 0)
    m[3].metric("Served", f"{summary['n_done']} / {summary['n_flights']}")
    m[4].metric("Resolutions", summary["n_resolutions"])
    m[5].metric("Intrusions", summary["n_intrusions"])
    choices = [None] + (active.fid.astype(int).tolist() if not active.empty else [])
    if st.session_state.selected_fid not in choices:
        st.session_state.selected_fid = None
    selected = st.selectbox("Follow aircraft", choices,
                            format_func=lambda x: "Network overview" if x is None else callsign(x),
                            key="live_aircraft_selector")
    st.session_state.selected_fid = selected
    st.markdown("""
      <div class="viewer-legend"><strong>Flight phase</strong>
        <span><i class="dot" style="background:#3B82F6"></i>Climb</span>
        <span><i class="dot" style="background:#0F766E"></i>Cruise</span>
        <span><i class="dot" style="background:#7C3AED"></i>Descent</span>
        <span><i class="dot" style="background:#D97706"></i>Holding</span>
        <span><i class="dot" style="background:#DC2626"></i>Approach</span>
        <span style="margin-left:auto;color:#8A929D">Hover an aircraft for its flight state</span>
      </div>""", unsafe_allow_html=True)
    left, right = st.columns([3.5, 1.05], gap="medium")
    tracks = live.sim.tracks_df()
    if not tracks.empty:
        tracks = tracks.groupby("fid", as_index=False).tail(90)
    with left:
        fig = (live_3d(live.network, active, tracks, selected)
               if st.session_state.viewer_mode == "3-D"
               else live_map(live.network, active, tracks, selected))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": True})
    with right:
        if selected is not None and not active.empty:
            st.markdown(_flight_card(active[active.fid == selected].iloc[0]), unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-card"><strong>Aircraft inspector</strong><br>'
                        '<span style="color:#788391">Select an active callsign to pin its label and inspect its live state.</span></div>',
                        unsafe_allow_html=True)
        _event_feed(live.sim.events_df(), limit=4)


def operations_page():
    _scenario_sidebar()
    st.sidebar.divider()
    if st.sidebar.button("Start new live run", type="primary", width="stretch"):
        _new_live_run()
    if st.session_state.schedule:
        st.sidebar.caption(f"{len(st.session_state.schedule)} scheduled flight legs")
    _header("Live experiment", "Network operations",
            "Advance the coupled vehicle–airspace–vertiport model in real time. Pause, change speed, follow an aircraft, or inspect tactical events as they occur.")
    if st.session_state.live is None:
        st.info("Choose the scenario controls at left, then start a live run.")
    _live_surface()


def designer_page():
    _scenario_sidebar()
    c = st.session_state.config
    _header("Controlled inputs", "Scenario designer",
            "Edit assumptions without overwriting the canonical study files. Every change feeds the next live run and can be exported as a scenario manifest.")
    vehicle_tab, airspace_tab, port_tab, yaml_tab = st.tabs(
        ["Vehicle + battery", "Airspace + separation", "Vertiports", "Network YAML"])
    with vehicle_tab:
        a, b, d = st.columns(3)
        pack = a.number_input("Pack capacity [kWh]", 20., 600., c.battery_kwh, 2.)
        reserve = b.number_input("Cruise reserve [min]", 0., 60., c.reserve_min, 1.)
        cruise = d.number_input("Cruise speed [kt]", 40., 220., c.cruise_speed_kt, 1.)
        c = dataclasses.replace(c, battery_kwh=pack, reserve_min=reserve, cruise_speed_kt=cruise)
    with airspace_tab:
        a, b, d, e = st.columns(4)
        lateral = a.number_input("Lateral minimum [m]", 50., 3000., c.lateral_sep_m, 25.)
        vertical = b.number_input("Vertical minimum [m]", 15., 600., c.vertical_sep_m, 5.)
        detect = d.number_input("Detection horizon [s]", 10., 600., c.lookahead_s, 10.)
        resolve = e.number_input("Resolution horizon [s]", 5., detect, min(c.tactical_horizon_s, detect), 5.)
        c = dataclasses.replace(c, lateral_sep_m=lateral, vertical_sep_m=vertical,
                                lookahead_s=detect, tactical_horizon_s=resolve)
    with port_tab:
        edited = st.data_editor(st.session_state.network_table,
            disabled=["code", "name", "lat", "lon"], hide_index=True, width="stretch")
        st.session_state.network_table = edited
    with yaml_tab:
        st.caption("Load a complete network definition: vertiports, fixes, routes, corridors, flight levels, and holding structure.")
        file = st.file_uploader("Network YAML", type=["yaml", "yml"])
        if file and st.button("Validate and use"):
            try:
                custom = uploaded_network(file.getvalue())
                st.session_state.custom_network = custom
                st.session_state.network_table = network_table(custom)
                st.session_state.live = None
                st.success(f"Loaded {custom.name} · {len(custom.codes)} vertiports · {len(custom.routes)} routes")
            except Exception as exc:
                st.error(str(exc))
    st.session_state.config = c
    st.download_button("Download scenario manifest", scenario_yaml(c, _network()),
                       "ramsim_scenario.yaml", "text/yaml")


def schedule_page():
    _scenario_sidebar()
    _header("Demand input", "Schedule lab",
            "Generate controlled demand or load an agent schedule. Validate it here before starting the live experiment.")
    generated, upload = st.tabs(["Generate demand", "Import schedule"])
    with generated:
        st.write(f"The current scenario generates **{st.session_state.config.demand_per_h:.0f} flights/h** over "
                 f"**{st.session_state.config.duration_h:.2f} h**.")
        if st.button("Generate schedule", type="primary"):
            net, model = _network(), build_vehicle(st.session_state.config)
            st.session_state.schedule = generated_schedule(st.session_state.config, net, model)
            st.session_state.live = None
    with upload:
        file = st.file_uploader("Schedule JSON or per-flight CSV", type=["json", "csv"])
        unit = st.segmented_control("CSV departure-time unit", ["minutes", "seconds"], default="minutes")
        if file and st.button("Validate and load", type="primary"):
            try:
                net, model = _network(), build_vehicle(st.session_state.config)
                st.session_state.schedule = uploaded_schedule(file.getvalue(), file.name, net, model, unit)
                st.session_state.live = None
                st.success(f"Loaded {len(st.session_state.schedule)} flight legs")
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.schedule:
        frame = pd.DataFrame(st.session_state.schedule,
                             columns=["departure_s", "origin", "destination", "initial_soc"])
        frame.insert(0, "callsign", [callsign(i) for i in range(len(frame))])
        frame["departure [min]"] = frame.departure_s / 60
        a, b, c = st.columns(3)
        a.metric("Flight legs", len(frame)); b.metric("O-D pairs", frame.groupby(["origin", "destination"]).ngroups)
        c.metric("Latest departure", f"{frame['departure [min]'].max():.1f} min")
        st.dataframe(frame[["callsign", "departure [min]", "origin", "destination", "initial_soc"]],
                     hide_index=True, width="stretch")


def model_page():
    _scenario_sidebar()
    _header("Vehicle model", "Power and energy",
            "Interrogate the same first-principles model used by every live aircraft—not a plotting surrogate.")
    altitude = st.slider("Evaluation altitude AGL [m]", 1., 3000., 600., 25.)
    model = build_vehicle(st.session_state.config); curve = power_sweep(model, altitude)
    a, b, c, d = st.columns(4)
    a.metric("Aircraft", model.ac.name); b.metric("Usable pack", f"{model.bat.usable_j/3.6e6:.0f} kWh")
    c.metric("Reserve floor", f"{100*model.reserve_soc():.1f}%")
    d.metric("Selected cruise", f"{st.session_state.config.cruise_speed_kt:.0f} kt")
    st.plotly_chart(power_figure(curve, st.session_state.config.cruise_speed_kt), width="stretch")


def _current_result():
    return st.session_state.live.result() if st.session_state.live is not None else None


def results_page():
    _header("Measured outcomes", "Analysis",
            "These views update from the executed schedule and recorded states of the current run.")
    result = _current_result()
    if result is None:
        st.info("Start a live experiment to populate the analysis workspace."); return
    s = result.summary; m = st.columns(5)
    m[0].metric("Served", f"{s['n_done']} / {s['n_flights']}")
    m[1].metric("Mean ground delay", f"{s['mean_ground_delay_s']/60:.1f} min")
    m[2].metric("Holding", f"{s['mean_hold_s']/60:.1f} min/flight")
    m[3].metric("Resolutions", s["n_resolutions"]); m[4].metric("Intrusions", s["n_intrusions"])
    a, b = st.columns(2)
    a.plotly_chart(operational_timeline(result), width="stretch")
    b.plotly_chart(delay_distribution(result), width="stretch")
    st.plotly_chart(energy_scatter(result), width="stretch")
    st.dataframe(result.executed, hide_index=True, width="stretch")


def conflict_page():
    _header("Tactical evidence", "Conflict laboratory",
            "Select a recorded alert, command, or intrusion and inspect the encounter geometry around it.")
    result = _current_result()
    if result is None or result.events.empty:
        st.info("No deconfliction events have been recorded in the current experiment."); return
    events = result.events
    kinds = st.multiselect("Events", sorted(events.kind.unique()),
                           default=[k for k in ("resolved", "intrusion") if k in events.kind.unique()])
    filtered = events[events.kind.isin(kinds)] if kinds else events
    if filtered.empty:
        st.info("No events match this filter."); return
    labels = [f"{r.kind.replace('_',' ')} · {callsign(r.fid)} · T+{_clock(r.t)}" for _, r in filtered.iterrows()]
    label = st.selectbox("Encounter", labels); index = events.index.get_loc(filtered.index[labels.index(label)])
    event = events.iloc[index]; a, b, c, d = st.columns(4)
    a.metric("Ownship", callsign(event.fid))
    b.metric("Intruder", callsign(event.other) if "other" in event and pd.notna(event.other) else "—")
    c.metric("Phase", str(event.phase).replace("_", " ").title()); d.metric("Altitude", f"{event.z:.0f} m")
    st.plotly_chart(conflict_probe(result, index), width="stretch")


pages = [
    st.Page(operations_page, title="Live operations", icon=":material/play_circle:"),
    st.Page(designer_page, title="Scenario designer", icon=":material/tune:"),
    st.Page(schedule_page, title="Schedule", icon=":material/calendar_month:"),
    st.Page(model_page, title="Power + energy", icon=":material/battery_charging_full:"),
    st.Page(results_page, title="Analysis", icon=":material/analytics:"),
    st.Page(conflict_page, title="Conflict lab", icon=":material/hub:"),
]
st.navigation(pages, position="top").run()
