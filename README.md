# ramsim

A fast-time simulation of electric eVTOL traffic for urban and regional
air mobility, in which separation, vertiport capacity and flight energy are
decided together.

**[Project page](https://alexzongo.com/publication/regional-air-mobility-evtol-energy)**
· **[Interactive demo](https://alexzongo.com/demos/ram-terminal/)**: watch
simulated arrivals and departures at every vertiport, with and without the
coordinated terminal procedure, and select any vertiport to follow its traffic.

[![Live situation display at GKT: holders circle in their holding positions while arrivals join at the entry points and leave from the exit window](https://alexzongo.com/images/ram-energy/tigar_tour.gif)](https://alexzongo.com/publication/regional-air-mobility-evtol-energy#display)

*The live situation display (`research/viewer/tigar`) at GKT, one of the ten
Tennessee vertiports. Click it for the full video over the network on the
project page, or record your own with **RECORD TOUR** in the display options.*

**Why.** Battery-electric air mobility needs traffic management that keeps
aircraft apart *and* lands each one with its required energy reserve. The two
are not independent: departure management decides how much traffic is in the
air, terminal procedures decide how long arrivals wait and how far they fly,
and every holding minute and resolution maneuver is paid from the battery. A
separation result, a capacity result or an energy result read on its own can
therefore mislead. ramsim flies whole days of traffic and measures all three on
the same flights.

**What it couples.**

- a full-envelope tilt-rotor power model (vertical flight, transition,
  wing-borne flight), integrated along every simulated trajectory;
- an airspace design: point-to-point or structured routes, fixes, corridors and
  flight levels;
- vertiport operations: FATOs, TLOFs, parking gates and chargers;
- a coordinated terminal procedure at each vertiport: holding positions,
  entry points by incoming direction, an exit window and a shared final
  approach course;
- strategic departure management before takeoff and tactical conflict
  resolution in the air, with an energy reserve check on every maneuver.

Given a set of flight requests, it returns what was flown: departure times,
trajectories, delays and cancellations by cause, separation violations, and the
energy remaining at every arrival.

**What the repository contains.**

| part | where | status |
|---|---|---|
| Energy-coupled network simulation, deconfliction and vertiport operations | `src/ramsim/` | in use; produces every network result |
| Coordinated terminal procedure: IAF, shared final approach course, holding positions, entry points, exit window | `src/ramsim/network_sim.py` (`SimParams.terminal_procedure`) | in use; the SciTech paper's configuration ([docs/TERMINAL_PROCEDURE.md](docs/TERMINAL_PROCEDURE.md)) |
| Calibrated point-mass vehicle and power model | `src/ramsim/vehicle/dynamics.py` | in use; the energy source of every network result |
| Higher-fidelity vehicle: OpenVSP aerodynamics, blade-element rotors, 6DoF, flight control | `src/ramsim/vehicle/` | **experimental, under development**: built and tested on its own, not yet wired into the network simulation ([below](#the-vehicle-model-two-fidelities)) |
| Situation display (TIGAR-style live scope) | `research/viewer/tigar/` | in use; shows the terminal procedure live |

**Where it differs from an airspace-only simulator.** State of charge is a
state of every aircraft, and energy enters the decisions. A conflict resolution
is applied only if the aircraft can fly the maneuver *and* still complete the
leg above its reserve. With the coordinated terminal procedure, ordinary
approach release follows the order in which eVTOLs reach the exit window, and
an aircraft that reaches its reserve while holding receives landing priority.
Every delay and every unresolved conflict is attributed to the limit that
caused it.

## The SciTech paper: terminal coordination, demand served, and arrival energy

Zongo, Calderon Ochoa, Nguyen, Tran, Sun and Wei, *Energy-Coupled Assessment of
Strategic and Tactical Deconfliction for Electric Regional Air Mobility*,
AIAA SciTech 2027 (see [CITATION.cff](CITATION.cff)). Project page:
[alexzongo.com/publication/regional-air-mobility-evtol-energy](https://alexzongo.com/publication/regional-air-mobility-evtol-energy).

Using a ten-vertiport Tennessee network with point-to-point and structured-route
airspace designs and a prospective increased-energy battery, the paper compares
departure scheduling strategies that either assign arrival times from estimated
vertiport capacity (capacity-derived ration-by-schedule, CD-RBS) or release
flights based on current traffic and destination occupancy (state-based
departure release, SDR, and its intersection-time-constrained variant, IER).
Coordinated terminal arrival and departure procedures substantially reduce
separation violations near vertiports. With capacity-based arrival times,
however, this improvement comes with lower throughput and more arrivals below
the required energy reserve. Releasing flights based on current traffic
reduces airborne holding time and low-reserve arrivals but serves substantially
less demand. Screening tactical maneuvers against the battery energy reserve
has little effect on arrival reserves, so the energy consumed in terminal
routing and holding must be planned before takeoff.

[![Simplified reference (hatched) and coordinated terminal procedure (solid) at 130 flights/h: LoS pairs within and beyond 4 km of the nearest vertiport, demand served, and arrivals below reserve](https://alexzongo.com/images/ram-energy/fig_proc_tradeoff.png)](https://alexzongo.com/publication/regional-air-mobility-evtol-energy#results)

*Simplified reference (hatched) and coordinated terminal procedure (solid) at
130 flights/h, means over ten seeds. With the point-to-point design and CD-RBS,
LoS pairs within 4 km fall from 127.6 per run to zero, demand served falls from
74.2% to 63.3%, and arrivals below reserve rise from 0.1% to 2.7%.*

| CD-RBS, 130 flights/h, coordinated procedure | Point-to-point | Structured routes |
|---|---|---|
| Demand served | 63.3% (SDR 27.5%) | 50.0% (SDR 32.2%) |
| Holding per demand flight | 1.5 min (SDR 0.2) | 1.3 min (SDR 0.4) |
| LoS pairs per run | 3.3 (SDR 0.4) | 9.4 (SDR 2.5) |
| Arrivals below reserve | 2.7% (SDR 0.1%) | 2.9% (SDR 0.5%) |
| Peak throughput, demand sweep | 81.8 flights/h at 90–130 offered | 78.1 flights/h at 90 offered |

**[Interactive demo](https://alexzongo.com/demos/ram-terminal/)**: 90 minutes of
simulated traffic at every vertiport, with and without the terminal procedure;
select any vertiport to watch arrivals assigned holding positions, held, and
released in sequence. To regenerate it locally:
`RAMSIM_BATTERY_SCALE=1.5625 uv run python research/figures/make_procedure_animation.py`,
then serve `research/docs/terminal_procedure_anim/` (e.g. `python -m http.server`).

**Paper configuration.** Ten Tennessee vertiports; point-to-point (50 feasible
ordered pairs) and structured-route designs (RZR–VXV variant, 33 pairs);
coordinated terminal procedure on; right-of-way MVP; ten demand realizations
(seeds 5–14). The aircraft is the calibrated Joby S4-class power model with
the rotor force balance in earth axes (horizontal airspeed and vertical
velocity, as the simulation flies them). The network experiments use a
prospective battery with 450 Wh/kg cells at unchanged cell mass (usable energy
168.3 → 263.0 kWh) with vehicle mass and maximum battery power unchanged. The
energy reserve is 20 minutes of cruise, 49.7 kWh at the modeled cruise battery
power of 149.0 kW, held above the 10% floor of usable energy: a reserve
threshold of SoC 0.289.

| | |
|---|---|
| What the procedure is | [docs/TERMINAL_PROCEDURE.md](docs/TERMINAL_PROCEDURE.md); schematic generator `research/figures/make_tikz_procedure_schematic.py` |
| Every figure and table of the paper | generated into `docs/proc_fix/` by `research/figures/build_proc_paper_figs.sh` (not committed) |
| Numbers quoted in the paper | generated into `research/sweeps/out/scenario_seeds10_2026-12-07/` by `research/sweeps/run_scenario_seeds10.sh` (not committed) |
| Battery scenario and references | [docs/BATTERY_SCENARIO.md](docs/BATTERY_SCENARIO.md) |

Reproduce (about 2 h on 10 cores, then seconds for the figures):

```bash
uv sync
research/sweeps/run_scenario_seeds10.sh        # every experiment, seeds 5-14
research/figures/build_proc_paper_figs.sh       # figures and tables -> docs/proc_fix/
```

Watch it live (the paper configuration opens by default; toggle the
procedure, change demand or the strategic layer, and rebuild):

```bash
uv sync --extra web --extra display
uv run python research/viewer/tigar/server.py   # -> http://127.0.0.1:8700
```

**Defaults.** Every run uses the coordinated terminal procedure, except on
networks whose vertiports are too close for its geometry (the New York networks
declare `terminal_procedure: false`). Three environment variables select the
paper's other settings and the comparison case:

| Variable | Effect |
|---|---|
| `RAMSIM_TERMINAL_PROC=0` | simplified terminal procedure (the paper's reference); `=1` forces the coordinated procedure on every network |
| `RAMSIM_BATTERY_SCALE=1.5625` | the paper's battery scenario (450 Wh/kg cells: pack energy ×1.5625 at unchanged mass, maximum power unchanged); unset = the calibrated Joby S4 pack |
| `RAMSIM_NET_STR=tn_vhatt_routed_vxv` | structured-route design used in the paper, for the sweep scripts |

`SimParams(terminal_procedure=True/False)` overrides all of these in code.

## Install

```bash
pip install -e .            # simulator and CLI
pip install -e ".[viz]"     # adds the 3-D viewer (PyVista)
pip install -e ".[web]"     # adds the browser research workbench (Streamlit)
pip install -e ".[display]" # adds the live situation display (research/viewer/tigar)
pip install -e ".[dev]"     # adds pytest
```

The core install is small on purpose. Getting KPIs from the CLI does not require a
3-D rendering stack.

## Usage

The simulator takes **two inputs** and produces **one deliverable**.

```
  SCHEDULE                  NETWORK
  who flies, from where,    where the flights may go: vertiports,
  to where, when            routes, corridors, altitudes, airspace
  examples/*.json           src/ramsim/data/networks/*.yaml
       \                        /
        \                      /
         v                    v
   +--------------------------------------+
   |  strategic deconfliction (pre-flight) |   departure slots, merge metering
   |  tactical deconfliction (in-flight)   |   MVP / right-of-way manoeuvres
   +--------------------------------------+
                     |
                     v
   executed_schedule.csv  -- the REVISED schedule: every delay, where it
                             came from, and what it cost
   vertiport_summary.csv  -- where the capacity actually binds
```

**The command.** Three arguments and an output directory; everything else has
a default chosen on measurement.

```bash
ramsim run --schedule <your-schedule.json> \
           --network nyc --vehicle joby --out results/
```

```bash
# check a schedule against the input format without simulating
ramsim validate --schedule examples/schedule_NY_1_vertiport-throughput_converted.json \
                --network nyc

# the worked example, on the reference New York schedule
ramsim run --schedule examples/schedule_NY_1_vertiport-throughput_converted.json \
           --network nyc --vehicle joby --out results_nyc/

# the same demand on the unrouted network, to price the route structure
ramsim run --schedule examples/schedule_NY_1_vertiport-throughput_converted.json \
           --network nyc_direct --vehicle joby --out results_nyc_direct/

# merge metering instead of plain slots, and a 12 kt wind realisation
ramsim run --schedule examples/schedule_NY_1_vertiport-throughput_converted.json \
           --network nyc --vehicle joby \
           --strategic scm2 --wind-mean-kt 12 --wind-seed 3 \
           --out results_nyc_scm2/
```

It runs as fast as the machine allows — there is no real-time pacing — and
writes everything below in one pass.

**Defaults, and why these ones.** `--strategic rbs` is NASA's Resource
Scheduling from the SCM taxonomy (Guerreiro et al., NASA/TM-20220017551): the
standards-traceable choice, and the best measured across all three networks.
`--tactical rightofway` follows 14 CFR 91.113 and RTCA DO-365 — one aircraft
gives way, the other holds course — and gives equal or fewer intrusions with
always fewer manoeuvres than the cooperative alternative. `--vehicle joby` is
the calibrated airframe. Wind is off.

| flag | default | alternatives |
|---|---|---|
| `--strategic` | `rbs` | `scm2` (adds merge metering; better on a dense routed network), `terminal`, `none` |
| `--tactical` | `rightofway` | `bluesky` (cooperative), `lateral` |
| `--vehicle` | `joby` | `nasa`, `paper` |
| `--max-ground-delay-min` | `30` | how long a departure may slip before it is cancelled instead |
| wind | off | `--wind-mean-kt`, swept with `--wind-seed` |

On the reference New York schedule those defaults give 143 of 149 served, a
mean departure delay of 11.1 min, 226 resolution manoeuvres and 10 measured
separation violations. The measured comparison of every layer is in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md) §4.

**What it writes**

| file | what it is for |
|---|---|
| `executed_schedule.csv` / `.json` | **the annotated schedule** — one row per leg, every delay attributed to its cause, route and altitude flown, status |
| `deconfliction_report.png` | where delay came from, its distribution, tactical load, outcome and safety |
| `vertiport_report.png` | per-vertiport operations: movements, refusals, delays |
| `schedule_dashboard.png` | requested vs actual departures over the day |
| `vertiport_summary.csv` | per vertiport: movements, refusals, mean delays |
| `vertiport_by_time.csv` | vertiport x 15-minute bin, for finding when it binds |
| `vertiport_throughput.csv`, `vertiport_holding.csv` | throughput achieved, holding incurred |
| `trajectories.csv` | full state history, for the viewer or your own plots |
| `kpis.json` | network totals, diversions by cause, safety counts |
| `config_used.yaml` | every assumption the run used |

`config_used.yaml` ships with every run on purpose. There is no UAM
separation standard, so the minimum is a modelling choice, and across its
defensible range (150-1852 m lateral) the conflict count moves **10x on
Tennessee and 60x on New York** while completion moves by less than half a
point. A conflict rate quoted without the minimum it was measured against
is not a result.

### Input 1: the schedule

One row per leg: requested departure time, origin, destination, departure SoC.
Nothing in it is binding — it is a *request*. Everything the deconfliction does
to it comes back as a delta in `executed_schedule.csv`.

Example schedules are in `examples/`.

> **`examples/schedule_sample_tn_1.json` is superseded.** It was generated
> without a capacity constraint, so it files roughly an order of magnitude more
> demand than a ten-vertiport network can absorb and most of it is cancelled
> before departure. It is kept because it exercises the format and the
> congestion path, but it is **not a basis for a Tennessee service-rate
> claim**. Tennessee results here are driven by demand generated internally
> (`build_schedule`). The New York schedules are
> unaffected — use those for a worked example.

### Input 2: the network geometry

A YAML per region, in two flavours that are identical except for the route
structure:

| network | structure | use |
|---|---|---|
| `nyc` / `tn` | published routes, fixes, corridors | the operating case |
| `nyc_direct` / `tn_direct` | none — great-circle legs | the counterfactual |

Running one schedule against both prices the structure. Everything the airspace
does lives in that file: band, flight levels, holding, corridor width,
uni-directional track separation, and the cruise altitude of every route.

### Output: the revised schedule, and where the delay came from

`executed_schedule.csv` is the deliverable for the scheduling team. Every delay
is attributed to the layer that caused it, so a schedule can be re-planned
against the ones that are structural rather than incidental:

| column | what it tells the scheduler |
|---|---|
| `dep_delay_s` | total slip from the filed departure |
| `strategic_delay_s` | the part owed to metering — slots and merge spacing |
| `hold_min` | airborne holding, i.e. destination capacity |
| `n_resolutions`, `los_events`, `manoeuvre_wh` | tactical amendment and its energy |
| `route`, `assigned_fl`, `cruise_alt_m` | what was actually flown, and at what altitude |
| `status` | `served`, `recovered_alt`, `lost`, `not_departed`, `deadhead` |
| `divert_reason` | why, when it did not arrive |

`dep_delay_s - strategic_delay_s` is the ground delay owed to capacity rather
than to deconfliction; the two are different problems and want different fixes.

### Networks

`--network` takes a built-in name or a path to any YAML of the same shape.

| name | what it is |
|---|---|
| `tn` | Tennessee, regional, 10 vertiports, 40-392 km legs. Range-limited. **Published VORTAC route structure.** |
| `tn_direct` | the same network and airspace, routes removed |
| `nyc` | New York, urban, 7 vertiports, 13-91 km legs. Capacity-limited. **Published helicopter-route structure.** |
| `nyc_direct` | the same network and airspace, routes removed |

Each region is a **matched pair**: identical vertiports, capacities and
airspace, differing only in whether a route structure exists. Run a schedule
against both and the difference is what the routing costs. Every
network-dependent figure in this repository is produced for both.

```bash
# New York
ramsim run --schedule examples/schedule_NY_1_vertiport-throughput_converted.json \
           --network nyc        --vehicle joby --out results_nyc/
ramsim run --schedule examples/schedule_NY_1_vertiport-throughput_converted.json \
           --network nyc_direct --vehicle joby --out results_nyc_direct/

# Tennessee
ramsim run --schedule <your-tn-schedule.json> \
           --network tn         --vehicle joby --out results_tn/
ramsim run --schedule <your-tn-schedule.json> \
           --network tn_direct  --vehicle joby --out results_tn_direct/
```

A network YAML carries its vertiports, operational defaults, **airspace** (usable
altitude band, flight levels, holding stack) and, optionally, **routes, fixes and
a corridor**. See `docs/AIRSPACE_DESIGN.md` for where those numbers come from.

### Deconfliction: what each layer does, measured

Two layers, both on by default. The strategic layer revises **departure times**
before the flight; the tactical layer amends **trajectories** in the air.

Names used in presentations map to flags as follows:

| presentation name | flag | class | what it holds a departure for |
|---|---|---|---|
| State-based Departure Release (SDR) | `terminal` | `VertiportCapacityAwareStrategic` | destination gates and committed arrivals, plus corridor density, below thresholds |
| Capacity-Derived RBS Slot Scheduling (CD-RBS) | `rbs` (default) | `RationBySchedule` | a slot at the destination, spaced by the binding rate of FATO, gate turnaround and chargers |
| Intersection ETA Reservation (IER) | `scm2` | `MeteringFixCapacityAwareStrategic` | its ETA at every merge and crossing it passes, separated from those already booked |
| FATO slot scheduling | `fato` | `FATOSlotScheduler` | discrete FATO slots at both ends, after Chen et al. (ICNS 2024) |

**Strategic.** `RationBySchedule` is NASA's RS (resource scheduling): first-come
first-served slots at each vertiport. `MeteringFixCapacityAwareStrategic` is SCM2 — it
additionally meters the **merges the route structure creates**, every fix or
vertiport carried by two or more routes, plus true crossings. On NYC that is 10
resources, 3 of them en-route fixes. Same schedule, 30/hr for 4 h:

| strategic layer | completed | intrusions | resolutions | strategic delay |
|---|---|---|---|---|
| `RationBySchedule` (RS) | 100% | 9 | 288 | 33 s |
| `MeteringFixCapacityAwareStrategic` (SCM2) | 100% | 8 | **190** | 132 s |

SCM2 buys a third fewer airborne manoeuvres for 99 s of ground delay — which is
the trade it exists to make, since ground delay is cheap and airborne
manoeuvring is not. On a *sparse* network it is pure overhead: Tennessee under
RS already has zero intrusions, so there is nothing for metering to buy.

**Tactical.** `BlueSkyMVP` is the cooperative default — each aircraft of a pair
flies half the resolution. `RightOfWayMVP` follows 14 CFR 91.113 and DO-365:
one aircraft gives way, the other holds course.

| tactical layer | completed | intrusions | resolutions |
|---|---|---|---|
| `BlueSkyMVP` (cooperative) | 100% | 8 | 190 |
| `RightOfWayMVP` | 100% | **5** | **139** |

Right-of-way is both safer and cheaper here, because one decisive manoeuvre
beats two half ones that each have to be re-evaluated.

### Wind

Wind is a **realisation**, not a seed: a filed schedule is deterministic, so
repeating a run with a different `--seed` changes nothing. Sweep `--wind-seed`.

Wind enters as **one air mass**, stepped once per simulation step and sampled
by altitude: Weibull speed, von Mises direction, a 1/7-power shear profile and
Ornstein-Uhlenbeck gusts. Each flight resolves it against its own course with
the wind triangle, so **position integrates at ground speed while power is
charged at airspeed** — the physically right split, and the reason a round trip
does not come out free.

Its effect is on *conflicts*, not on energy. A 10 kt realisation over NYC:

| | intrusions | resolutions | mean energy |
|---|---|---|---|
| no wind | 8 | 190 | 40.3 kWh |
| 10.1 kt from 342° | 14 | **418** | 40.4 kWh |
| 3.5 kt from 107° | 9 | 327 | 40.9 kWh |

Energy barely moves because outbound and return legs cancel on a balanced
network. Resolutions more than double, because wind pushes aircraft off the
corridor centreline and into each other. Wind is **off by default** — pass the
flags, or a `WindField` to `SimParams.wind`.

```bash
ramsim run --schedule examples/schedule_nyc.json --network nyc --out results/ \
           --wind-mean-kt 12 --wind-seed 3 --wind-dir-deg 270
```

`--headwind-margin-kt` is a different thing: a scalar penalty on every leg
regardless of heading, which is the sizing convention (AIAA 2023-0548 uses 10 kt),
not a wind field. The drawn realisation is recorded in `config_used.yaml`.

### Visualising

```bash
# live web workbench: design a scenario, import a schedule, and step the real model
uv run --extra web streamlit run research/viewer/webapp.py

# routes and corridors on OpenStreetMap -- open the file, no server needed
python research/figures/make_route_map.py nyc     # -> docs/maps/routes_nyc.html

# ...with FLOWN TRACKS over the corridor, which is how to see the turns:
# does the fly-by arc stay inside the band, how much corner does it cut?
# Dots every 15 s; click one for altitude and bank angle.
python research/figures/make_route_map.py nyc --fly TTB-LGR DTM-JFK LIMA-TTB

# add --png for a static version of the same picture, for slides
python research/figures/make_route_map.py nyc --fly TTB-LGR --png

# 3-D viewer (needs the [viz] extra)
python research/viewer/viewer3d.py network --rate 50 --hours 2
python research/viewer/viewer3d.py network --render out.mp4 --frames 400 --fps 24

# the Tennessee structure: VORTAC trunk at 1500 m, local spurs at the 450 m default.
# Two local legs and two trunk legs, so both tiers are visible in the traces.
python research/figures/make_route_map.py tn --fly MBT-MQY DKX-GKT CHA-THA RZR-DKX --png

# 2-D network maps and the figure set (TikZ -> PDF)
python research/figures/make_network_maps.py nyc
cd docs/tikz && pdflatex -interaction=nonstopmode fig_network_nyc.tex
```

**Figures for a paper or a deck are pgfplots sources, not images.** Each
generator writes a `data_*/` directory of plain tables and a standalone
`fig_*.tex` that reads them, so axes, legends, titles, colours and sizing are
editable in LaTeX without re-running anything. Re-run the generator to refresh
the numbers; edit the `.tex` to restyle.

```bash
python research/sweeps/tn_demand_sweep.py --out research/sweeps/out  # the runs
python research/figures/make_tikz_tn.py          # TN results    -> fig_tn_*.tex
python research/figures/make_tikz_power.py       # power model   -> fig_power_builds_*.tex
cd docs/tikz && pdflatex -interaction=nonstopmode fig_tn_demand.tex
```

`make_tn_figs.py` draws the same TN results with matplotlib, for a quick look
without a LaTeX run. `docs/tikz/` is not tracked — it is rebuilt from the data.

Each region ships as a **routed** and a **direct** network — `nyc` / `nyc_direct`
and `tn` / `tn_direct` — identical in every respect but the published route
structure, so running one schedule against both isolates what routing costs. On
Tennessee, with demand generated internally at 24 departures/hour for 6 h on
the calibrated Joby (not the superseded example schedule):

| | pairs in range | flights | completed | mean energy | mean block |
|---|---|---|---|---|---|
| `tn_direct` | 14 of 45 | 124 | 91.1% | 64.4 kWh | 21.6 min |
| `tn` | 10 of 45 | 160 | 100.0% | 55.4 kWh | 17.7 min |

Read that carefully rather than quickly. The routed network looks cheaper and
faster per flight because it is flying a *different, shorter* set of pairs: the
1.19x detour drops the network from 14 reachable pairs to 10, and the long legs
that drove the direct averages are simply gone. The cost of structure here is **reach**,
not per-flight efficiency. `tn` vs `tn_direct` also moves cruise altitude along
with routing, since a tier is a property of a route and direct legs have none —
to separate the two effects, strip `cruise_alt_m` from `tn.yaml`'s routes and
compare that.

**Cruise altitude lives on the route.** Every published route in every network
YAML states its own `cruise_alt_m`, including the New York ones where all
thirteen are the same — the altitude a route is flown at is readable on the
route, not inherited. `airspace.fl_base_m` is only the fallback for a leg
flying no published route at all. A path whose routes differ in altitude climbs
or descends between them en route. `--check` prints the altitudes per network.

### Checking a route structure before you fly it

A route set can be silently unflyable in ways that are invisible in the YAML
and only show up as vertiports that quietly never connect. `--check` runs the
structural validation over every network (or the ones you name) and exits
non-zero on a fault:

```bash
python -m ramsim.networks --check          # all networks
python -m ramsim.networks --check tn nyc
```

It reports four faults and two notes. A fix that is an **endpoint** of one route
and **internal** to another never joins, because path-finding chains routes end
to end — publishing the TN trunk as one piece cost 44 of 90 pairs. A **reversal**
is a route doubling back on itself, which `path_for` cannot see because it bounds
turns only *between* routes. **Unrouted** pairs have no flyable path, skipped for
a network with no routes at all since `nyc_direct.yaml` is meant to be exactly
that. An **unused fix** is one no route mentions. The notes list junctions that
cannot be flown through, which is often legitimate — two spurs off a common
anchor — and the detour and worst-turn statistics.

One class of fault has no automatic check because it is a judgement call:
waypoints must be in **along-track order**. `MQY-BNA-HCH` doubles back 151°;
`BNA-MQY-HCH` is a 34° turn over the same three fixes.

### Validating a structure against real traffic

```bash
# pull ADS-B and score the structure against chance (needs OpenSky credentials)
python research/ingest/adsb_validate.py --start 2026-09-15 --days 3 \
    --hours 15 18 21 --map --out research/ingest/adsb

# re-report from the cached windows, no network call
python research/ingest/adsb_validate.py --offline --out research/ingest/adsb
```

Read `docs/AIRSPACE_DESIGN.md` §7 before quoting the output. The short version
is that the VOR structure beats chance by 1.25x and direct point-to-point
scores 0.91x, so the claim this supports is comparative, not absolute.

The route map draws vertiports, fixes, each route centreline, the
uni-directional track pair and the corridor band, so a route that crosses a
built-up area or overlaps another corridor is visible rather than inferred.

### Three notes on reading the output

**Refusals are attributed to the destination.** Departures are metered against
capacity at the destination, so a cancelled flight shows up at its origin while the
cause is at the other end. On the reference schedule one vertiport had 90% of its
departures cancelled on the lowest movement count in the network, while a different
one was refusing 94% of the traffic that wanted to land there. Use the inbound
columns in `vertiport_summary.csv`.

**`n_intrusions` is the safety count.** It records aircraft pairs that came closer
than the separation minima. `n_los` records occasions when the resolver could not
command a manoeuvre, which is a different thing: a manoeuvre can be commanded and
still be insufficient. The two differ by a factor of 2-4 and move independently.

**`not_departed` and `airborne_at_end` are different failures.** `not_departed`
means the flight was cancelled because its departure could not be fitted inside
`--max-ground-delay-min` — a capacity result. `airborne_at_end` means the run
stopped while it was still flying — an artefact of the horizon, not a result.
The horizon is sized from the ground-delay cap plus the longest leg's block
time, so this should be zero; if it is not, extend the run before reading
anything else. It was not always zero: a flat tail after the last requested
departure once left 1127 of 1490 Tennessee legs airborne at the clock, and the
report counted them as unserved.

## Layout

```
src/ramsim/        the installed package: simulator, deconfliction, CLI, schema
  vehicle/         the vehicle model, standing on its own (it imports nothing
                   from the traffic layers, and a test enforces that):
                     config, dynamics, maneuver   point-mass performance and
                                                  power -- what the traffic runs on
                     aero/                        OpenVSP sweep -> aero table;
                                                  post-stall extension
                     rotor, slipstream, geometry  blade-element rotors, rotor
                                                  wash on wing and tail
                     mass                         weight and balance, inertia
                     sixdof, batch, assemble      6DoF: scalar, and batched
                                                  over N aircraft
                     transition                   conversion corridor
                     control                      pilot model, INDI, allocation,
                                                  actuators, sensors
                     stability, dryden            closed-loop stability margins,
                                                  turbulence Monte Carlo
                     report                       the vehicle report behind the
                                                  documentation page
  data/networks/   networks as YAML: tn / nyc with published routes, and
                   tn_direct / nyc_direct, identical but unrouted. A new
                   region is a new file; `python -m ramsim.networks --check`
                   validates one before you fly it.
research/          tracked but not installed
  sweeps/          sensitivity studies and parameter tuning
  ingest/          OpenSky ADS-B ingest and the derived pilot results
  viewer/          3-D viewer (requires [viz])
  legacy/          superseded scripts, kept for reference
examples/          example schedules
tests/             golden-output regression suite
docs/              contract, assumptions, airspace design, configuration
```

Research code is tracked but excluded from the wheel. It records how the package's
default values were arrived at, so it belongs in the repository even though it is not
something to install.

## Documentation

- [docs/CONTRACT.md](docs/CONTRACT.md) — input format, output schemas, versioning.
  Read this first if you are integrating another tool with this one.
- [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) — every parameter, its source, and
  whether it comes from a standard or is a modelling choice.
- [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — what is default, what is
  optional, and the measured comparison of every deconfliction layer.
- [docs/AIRSPACE_DESIGN.md](docs/AIRSPACE_DESIGN.md) — where the altitudes,
  separation minima and route structures come from, and §7, what real ADS-B
  does and does not say about them.
- [docs/VEHICLE_POWER_CONFIG.md](docs/VEHICLE_POWER_CONFIG.md) — the vehicle
  parameters entering the power model.
- [docs/TERMINAL_PROCEDURE.md](docs/TERMINAL_PROCEDURE.md) — the terminal
  procedure: design, iterations, results; and
  [docs/BATTERY_SCENARIO.md](docs/BATTERY_SCENARIO.md) — the 450 Wh/kg
  battery scenario used in the SciTech paper, with references.
- [src/ramsim/vehicle/aero/ENVIRONMENT.md](src/ramsim/vehicle/aero/ENVIRONMENT.md) —
  the experimental 6DoF stack's aerodynamic record: OpenVSP setup, validation,
  convergence.

Results directories (`results_*/`) are simulator **output**, not shipped: they
are regenerable, large, and stale as soon as the simulator changes. A figure
script that needs one prints the command that rebuilds it.

## The vehicle model: two fidelities

**Point mass (what every network result uses).** Momentum-theory rotor power
(induced, propulsive and profile terms) on a point-mass trajectory through
vertical climb, transition, wing-borne climb, cruise, descent and vertical
descent. Wing lift, drag and rotor thrust are balanced in earth axes, the
horizontal airspeed and vertical velocity the simulation flies. The drag scale
of 1.091 (L/D 13.52) was calibrated to Joby's published range of about 161 km
plus reserves; with the reserve used here (20 minutes of cruise above a 10%
floor) the calibrated aircraft reaches 129 km from full charge, so the
calibration sets the drag level rather than validating the reserve. It is fast enough to cost every
flight in a day of traffic, and is altitude-aware (see `docs/VEHICLE_POWER_CONFIG.md`).

**6DoF stack (experimental, under development; not yet in the traffic loop).**
It is released for inspection, not as a supported component: its aerodynamic
tables are swept from third-party OpenVSP geometry that is not redistributed
here (credits in `src/ramsim/vehicle/aero/vsp/README.md`), so the tests that
need them skip, and the open items in
(pitch–heave damping above 126 kt, transition upsets in moderate turbulence,
the nacelle aft-stop limit) are unresolved. A Joby S4-class tiltrotor
assembled from physical models rather than fitted curves:

- **Aerodynamics** from an OpenVSP sweep, extended past stall to every angle.
- **Rotors**: six blade-element rotors with momentum inflow, tilting about their
  hinges, with their slipstream acting on the wing and tail.
- **Mass properties**: weight, balance and inertia from a component build-up.
- **6DoF dynamics**: a scalar model, and a batched one that flies N aircraft in
  one vectorised step.
- **Flight control**: a pilot model (ACAS II delays), incremental nonlinear
  dynamic inversion, weighted least-squares allocation over 15 effectors, a
  rotor-speed governor and envelope protections.
- **Evidence**:
  - The controlled aircraft is stable at every equilibrium from hover to
    170 kt. Its gain margin is about ×5, and it tolerates 120–320 ms of
    sensor delay.
  - It has been flown through MIL-F-8785C Dryden turbulence in a Monte Carlo.

On the same trajectories it costs more energy than the point mass, almost all of
it in conversion: missions of 25, 50, 100 and 150 km use 1.32, 1.21, 1.11 and
1.07 times as much. The point-mass rotor cannot stall, so it under-counts
conversion. The decision taken is to make the 6DoF the traffic energy source and
keep the point mass as a fallback backend. That needs guidance separated from
propagation in `network_sim.py`, which is the next step.

Before quoting a 6DoF number:

- [src/ramsim/vehicle/aero/ENVIRONMENT.md](src/ramsim/vehicle/aero/ENVIRONMENT.md):
  what the aerodynamic table is validated against.
- The vehicle report: `python -m ramsim.vehicle.report`, then
  `python research/docs/build_page.py`. It needs the gitignored aero table
  and mesh.

## Integration

The supported interface is the CLI over files, not the Python API. An import-level
interface ties two codebases to the same dependency versions; this project has
already hit that problem (one library could not be imported at all under the pandas
version in use here). Files avoid it. The Python API is there for notebooks and
same-team work.

The input schedule format is documented in [docs/CONTRACT.md](docs/CONTRACT.md).

## Tests

```bash
pytest tests/ -q
```

The golden-output tests pin the KPIs of a scenario that generates conflicts on both
networks. They were added before a large refactor, because the failure mode of that
kind of change is a number that quietly moves rather than an error.

The vehicle tests (`tests/test_vehicle_*.py`) cover the aero table, rotors, mass,
6DoF, transition, control and closed-loop stability. Those that need the swept
aero table and exported mesh skip when the files are absent, since both are
gitignored. The full suite takes about 40 minutes.

## License

MIT; see [LICENSE](LICENSE). Third-party geometry used to build the experimental
6DoF aerodynamic tables is not included.

## Limitations

Stated up front, because every one of these changes how a number should be read.

**Uncertainty.** Navigation error and departure-time jitter are not modelled, so
with wind off the capacity figures are hard values rather than distributions.
Wind *is* modelled, and is a realisation rather than a seed — a filed schedule
is deterministic, so repeating a run with a different `--seed` changes nothing
and `--wind-seed` is the axis to sweep. It is off by default.

**Separation minima are modelling choices, not standards.** No UAM separation
standard exists. Across their defensible range (150-1852 m lateral) the conflict count moves
10x on Tennessee and 60x on New York, while service moves by less than half a
point, so a conflict rate
is meaningless without the minimum it was measured against. This is why
`config_used.yaml` ships with every run.

**The route structures are designs, not transcriptions.** New York follows the
published helicopter routes and the SFRA band; Tennessee is built on real
VORTACs with one design RNAV fix. Neither is an operator's filed route set.
Measured against real ADS-B, the Tennessee structure concentrates traffic only
1.25x against chance — better than direct point-to-point, which scores 0.91x,
but not evidence that this is where RAM traffic would go. See
`docs/AIRSPACE_DESIGN.md` §7 before quoting it.

**One cruise altitude per path segment.** A path crossing tiers steps between
them at the junction, but within a segment the altitude is fixed — there is no
continuous cruise-climb.

**Tactical resolution is horizontal by default.** A vertical channel exists but
is off: on NYC it did not pay for its energy at the current level structure.

**The battery model is crude** — a linear OCV, constant resistance, and a
reserve of 20 minutes of cruise held above a 10% floor of usable energy;
thermal behavior and aging are not modelled. It is an energy counter, adequate for "did this leg fit" and not for state-of-charge
claims. Quote energy, not SoC.

**Vertiport capacity is partly modelled.** Gates and chargers scale with their
declared counts; pads do not. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md)
§4b, which covers what each field in the network input does.

**One vehicle type per run.** Mixed fleets are not modelled.

**Demand is synthetic in all parameter sweeps.** Flight requests are generated
by a Poisson process over the feasible origin–destination pairs; no observed
or forecast demand is used.

**Vehicle model.** The point mass that the network runs on is validated against
NASA 6TR-E at D/q +0.2%, best-range speed +1.1%, block time −2.3%, and 32/32
physics checks (these checks predate the 2026-12-07 earth-axis force balance,
which leaves level flight unchanged and lowers climb and transition energy). But it overpredicts maximum speed by 15.6%, and its mission
energy is 13% optimistic against NASA's published burn (`docs/ASSUMPTIONS.md`
§7). It also under-counts conversion energy: the 6DoF stack puts the 25 km
mission at 1.32 times its energy. Network energy results should be read as
optimistic for short legs until the 6DoF backend is wired in.

## Status and next steps

1. **Guidance/vehicle split.** Lift the existing LNAV/VNAV out of
   `network_sim._propagate` into per-flight commands, then run either vehicle
   backend behind them. This makes the 6DoF the energy source, and the golden
   KPIs will be refreshed deliberately.
2. **Arrival management.** Departure scheduling that accounts for predicted
   terminal arrival times, required approach spacing and how long each eVTOL
   can hold while keeping its reserve.
3. **Urban case (New York).** The same assessment on the New York network.
4. **Vehicle package.** Release `ramsim.vehicle` as a standalone vehicle
   dynamics and power model.
