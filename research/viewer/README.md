# RAMSim Research Workbench

The browser viewer is a thin, modular layer over the production simulator. It does
not reproduce dynamics or deconfliction logic in the UI.

```bash
uv sync --all-extras
uv run streamlit run research/viewer/webapp.py
```

The OpenStreetMap background is fetched by the browser. The simulator itself does
not require network access.

## Modules

- `webapp.py` owns navigation and Streamlit session state.
- `web_dashboard/scenario.py` adapts editable scenarios, schedule uploads, policy
  selection, and the real `NetworkSim` run. It has no Streamlit dependency.
- `web_dashboard/figures.py` converts simulator outputs into map, 3-D playback,
  power, results, and conflict-probe figures. It has no simulation logic.

This separation is intentional. A new strategic policy remains a
`StrategicDeconfliction` subclass, and a new tactical policy remains a
`TacticalResolver` subclass. Add its constructor to the corresponding policy
factory in `scenario.py`; the viewer then exercises the same implementation used by
the CLI and research sweeps.

## Live interaction model

The operations page advances the production simulator incrementally through its
public `NetworkSim.start()`, `step()`, and `advance()` interface. Play, pause, restart,
and 1x/4x/16x/64x speed controls therefore act on the running coupled model—not on a
precomputed animation. The same stepping sequence is used by batch `run()`, and the
batch and incremental paths are regression-checked for identical tracks and KPIs.

The browser refresh rate controls presentation only. Numerical time still advances
on the model's fixed `dt`, so browser performance cannot change the experiment.

Scenario edits are local to the browser session. The **Download scenario manifest**
button exports the controlled inputs and per-vertiport overrides, while canonical
network YAML files remain unchanged.

The **Network YAML** designer accepts a complete edited network definition, including
vertiports, fixes, routes, corridors, flight levels, and holding structure. It is
validated and used only for the current session; the source file is never overwritten.

## Schedule formats

- JSON: the agent/segment schedule structure (docs/CONTRACT.md).
- CSV: one flight per row with `origin`, `destination`, and `departure_time`;
  optional `initial_soc`. The UI asks whether departure time is in minutes or
  seconds.

Uploaded callsigns are assigned deterministically as `RAM001`, `RAM002`, and so on.
