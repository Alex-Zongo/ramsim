# RAMSim situation display

    uv run python research/viewer/tigar/server.py   ->  http://127.0.0.1:8700

Opens on the SciTech paper configuration: Tennessee point-to-point, CD-RBS,
130 flights/h, terminal procedure on, next-generation battery (257.4 kWh). With
the procedure on, each vertiport shows its final approach course (red), IAF
(triangle), slotted holding pattern with live slots (hollow free, filled
taken, purple ring overflow level), exit window (green), entry gates A and O
with their join legs (blue), and departure course (grey dashed); aircraft are
coloured by procedure stage. Toggle the layer under display options.

A radar-style live view of the simulator, after NASA LaRC's ATS-TIGAR: dark
scope, plan view on a dimmed basemap, directional targets with velocity leaders
and data blocks, with the model and operations panels beside it.

## Why the earlier attempts failed

**Streamlit.** It advanced the simulation inside the page render — `advance()`,
rebuild a Plotly figure, re-run the script to display it. That is a slideshow,
and "showing images every time step" is a literal description of it. The frame
rate is bounded by a server round-trip plus a figure rebuild, so no styling
fixes it.

**The first canvas attempt.** Right architecture, three wrong details, one
fatal: `fit()` computed the initial zoom from a canvas that had not been sized
yet, so `log2(0)` left the scope at garbage zoom. The metres-to-pixels
conversion for range rings was also wrong by orders of magnitude, and tiles were
requested with `crossOrigin` set, which silently blanks the basemap on any CORS
refusal.

All three are fixed by construction here: every geographic conversion lives in
`geo.js` and is unit-tested, `View.fit()` returns `false` rather than computing
from a zero viewport, and the canvas is sized by a `ResizeObserver` before
anything is framed.

## Architecture

| | rate | owner |
|---|---|---|
| simulation | 20 ticks/s wall × speed | `engine.py`, its own thread |
| state stream | 12 Hz | `server.py`, a WebSocket |
| display | monitor refresh | `scope.js`, `requestAnimationFrame` |

The snapshot carries each aircraft's **velocity** as well as its position, so
the browser dead-reckons between packets — measured at about 6 m per frame at
130 kt, which is invisible. A coarse simulation step therefore renders as
continuous motion, and nothing on the display waits for a packet to move.

## Files

- `engine.py` — owns the run, serialises geometry once and state per frame.
- `probes.py` — model interrogation with no simulation running: power envelope,
  power vs altitude, range vs departure SoC, charge time vs arrival SoC, and a
  full mission flown end to end with phase bands and a summary.
- `server.py` — Starlette. `/` page, `/ws` stream, `/api` control, `/probe` models.
- `static/js/geo.js` — mercator, tiles, metres↔pixels. The only place that does
  geography.
- `static/js/scope.js` — the scope.
- `static/js/charts.js` — canvas charts, no dependencies: `plot()` for the model
  curves, `Strip` for rolling live telemetry.
- `static/js/app.js` — wiring.

## What it does

**Scope.** Targets are chevrons on track coloured by flight phase, with a leader
showing 60 seconds ahead and an offset data block. Below 30% state of charge a
target turns red regardless of phase. Vertiports carry 10 and 25 km range rings
and show inbound/holding counts; a vertiport with aircraft holding turns amber.
Intrusions draw a crossed ring that fades over two minutes.

**Operations panel.** Live counters, two rolling strip charts (airborne against
holding; cumulative violations against resolutions), flight strips sorted by
remaining energy, and a selected-target block with its own state-of-charge trace.

**Models panel.** The vehicle, battery and mission models plotted from the
parameters in the left panel, computed server-side and independent of any run —
so the power envelope can be explored without flying anything.

**Schedule import.** JSON or CSV with `departure_s, origin, destination,
initial_soc`. The scenario then flies the filed schedule instead of generated
demand.

## Basemaps and chart symbols

Every basemap is **keyless**. CARTO now gates its tiles behind an API key, so
the default is **Esri Dark Gray Canvas** — a cartographic basemap built for data
overlay, which is the right background for a scope. Esri Topographic and Esri
Imagery are there too, plus OpenStreetMap and no basemap at all.

One trap worth recording: Esri serves tiles as `{z}/{y}/{x}` — row before
column — while everyone else serves `{z}/{x}/{y}`. Getting that backwards
silently yields a scrambled map rather than an error, so the tile order is part
of the provider record rather than assumed.

The published route structure's navaids and RNAV fixes are drawn in chart
convention: an open triangle for an RNAV waypoint, a hexagon with a centre dot
for a VOR/VORTAC. The rule is the name — five letters or more is an RNAV
waypoint, three is a ground navaid. The vertiports themselves are real
Tennessee airports (TRI, CHA, DKX, GKT, MQY, …), so the airport layer is the
vertiport layer.

## Wind

Off by default, as everywhere else in the project. The Scenario panel exposes
both mechanisms, which are deliberately not merged:

- **A realisation** — a physical field: Weibull speed, von Mises direction,
  1/7-power shear, Ornstein-Uhlenbeck gusts, resolved against each leg's course
  through the wind triangle, so a leg and its return are affected oppositely.
  Deterministic given its seed.
- **A headwind margin** — a flat scalar penalty regardless of heading, the
  sizing convention of AIAA 2023-0548. Right for sizing, wrong for operations.

The mean speed is a **Weibull scale**, so one realisation can sit well either
side of it: asking for 20 kt drew 6.6 kt on one seed and 21.0 kt on another.
The scope therefore reports the **drawn** value, not the request, with a barb
showing the instantaneous vector including gusts.

**Power is charged at true airspeed; wind changes only ground speed.** The
aircraft burns the same watts into a headwind and simply covers less ground for
them, so the energy penalty is entirely indirect — the leg takes longer. Two
things follow that a scalar margin cannot represent: a round trip loses far less
than its outbound leg suggests, and conflict detection must extrapolate on
ground velocity because two aircraft on reciprocal tracks have different ground
speeds under wind.

**Holding feels wind through bank, and the penalty is smaller than you would
guess.** The racetrack is flown over the ground, so ground speed swings round the orbit
and the bank needed to hold the published radius follows it, `atan(GS^2/gR)`.
Steady wind is a constant velocity offset, so lateral acceleration is the same
in the air and ground frames and that formula is exact rather than an
approximation. Holding is then charged at the bank the ground track actually
demands. One full orbit, in the simulation, airspeed pinned at 94 kt:

| wind | ground speed | bank | power | orbit-average burn |
|---|---|---|---|---|
| calm | 94 kt | 0 - 8.5 deg | 138 - 139 kW | 2.315 kWh/min |
| 15 kt | 70 - 119 kt | 0 - 13.4 deg | 138 - 142 kW | 2.315 kWh/min |
| 25 kt | 54 - 135 kt | 0 - 17.0 deg | 138 - 145 kW | 2.317 kWh/min |
| 35 kt | 37 - 151 kt | 0 - 21.1 deg | 138 - 152 kW | 2.323 kWh/min |

**The orbit-average power barely moves, and that is a real result rather than a
missing term.** At the 1600 m pattern the bank stays on the flat part of the
loiter polar, and the time weighting cancels most of what is left: the aircraft
banks hardest downwind, which is exactly where it spends the least time. 35 kt
costs 0.3% more per minute held. The penalty is radius-dependent, not universal
-- a pattern tight enough to need 25 deg of bank costs 164 kW, 19% more -- so
tightening the hold, not the wind, is what would make holding expensive.

What wind costs in the hold is *time*, and time is what spends the reserve. At
130 flights/hour the mean hold runs 10.1 min calm and 11.2 min at 25 kt (+11%,
about 2.6 kWh per holding flight), because the stack drains more slowly when
arrivals are fighting the wind. Diverts go 21 -> 43 -> 80 over calm, 15 kt and
25 kt, dominated by en-route ground speed rather than by the hold itself. An
aircraft that cannot hold the radius at its ground speed flies the bank limit
instead and emits `hold_wind_limited`, since its orbit is then wider than the
chart says; at the 25 deg limit and this pattern that needs more than 35 kt, so
it does not fire in the range above.

Measured on Tennessee at 110 flights/hour, 2 h, seed 5: calm serves 209 with 60
violations; a 21 kt realisation serves 168 with 54. Wind costs throughput here
rather than safety.

## Wall-clock rate

The simulation step is **`dt = 4 s`** (`ScenarioConfig.dt_s`, `SimParams.dt`). The
speed control is in **simulated minutes per wall-second**, and the label reports
the multiple of real time it works out to, because the two are easy to confuse:
the default 8 sim-min/s is 480x real time, not 8x.

The slider is logarithmic, from real time to one simulated hour per second
(3600x). Linear in sim-min/s put the whole presentation-useful range inside the
first pixel.

The tick loop carries a fractional step budget. It used to take
`max(1, round(speed * 60 * TICK / dt))`, which forced at least one step per tick
and so pinned the display at `20/dt` = **80x real time whatever was asked for**,
and rounded 0.75 up to 1 so a request for 60x ran at 80x. Measured after the fix:
the real-time setting gives 1.00x, and 5x gives 5.0x.

## The arrival stack is finite

Holding levels must clear the lowest cruise level by the vertical minimum and be
that far apart from each other, so a region's stack is only as deep as its band
allows. On Tennessee that is **one level at 300 m**, 150 m below the 450 m cruise
base; on New York one at 137 m under a 274 m base.

**This was declared and never enforced.** `tma_capacity` reached `VertiportSim`'s
pool and the reporting, but `NetworkSim` mapped the arrival queue position
straight onto an altitude ladder with no bound. An eleven-deep queue became a
holder at **1670 m, nearly four times the cruise base**, and a 130 flights/hour
run spent 19,673 holder-timesteps inside the cruise band -- the level structure
generating precisely the conflicts it exists to prevent. The V-HATT networks also
declared two levels, putting the stack top 13 m under the cruise base.

Three separate fixes, because they were three separate faults:

- `hold_stack_capacity` takes an explicit clearance, never honoured below the
  separation minimum, and a declaration deeper than the airspace allows is now
  **clamped** rather than warned about.
- `_hold_alt` clamps queue position to the stack that fits. Position beyond the
  top level shares that level in trail, where the tactical layer separates it
  like any other pair. Queue position stays unbounded -- it is what *orders* the
  arrivals -- but it no longer invents altitudes.
- The descent target was a second, independent copy of the ladder formula, so
  arrivals were descending *to* an illegal altitude. It now routes through
  `_hold_alt`.

Measured: highest holder 310 m, zero holder-steps in the cruise band.

### Capacity now meters the schedule

All three strategic layers gate release on arrival-stack depth (`tma_slack`,
default 2.0, counting from top of descent inward -- metering on the orbiting
count alone engages a descent too late to help). Tennessee V-HATT, 130/h, 3 h:

| `tma_slack` | served | diverted | ground delay | hold mean | exhausted | intrusions |
|---|---|---|---|---|---|---|
| off | 336 | 21 | 9.0 min | 10.69 min | 80 | 150 |
| 6 | 339 | 24 | 9.1 min | 9.50 min | 79 | 157 |
| 4 | 339 | 31 | 8.2 min | 8.95 min | 76 | 165 |
| 3 | 326 | 44 | 8.3 min | 7.75 min | 64 | 139 |
| **2** | 326 | 45 | 9.6 min | 7.66 min | 67 | 133 |
| 1 | 309 | 59 | 11.7 min | 6.76 min | 48 | 111 |

It buys what it should -- at `tma_slack=1`, 37% less holding, 40% fewer aircraft
forced down at the reserve line, 26% fewer intrusions -- for 8% fewer served and
nearly three times the diversions.

**But departure metering cannot bound stack depth,** and the table says so: the
deepest queue stays at 11-13 whatever the slack. By the time a stack is filling,
the aircraft that will fill it are already airborne, and Tennessee's legs run to
160 km. Bounding depth needs en-route authority -- speed control or linear
holding -- not a release gate. The gate reduces the *pressure*; it does not
enforce the *ceiling*.

## A published arrival procedure: built, measured, and off by default

Every airport funnels arrivals onto a STAR and an approach so that traffic from
any origin flies one track, sequentially. `terminal_procedure` implements that:
each vertiport gets an initial approach fix and one final approach course
(`_build_terminal_procedures`), the holding pattern is anchored at the IAF on that
course so rolling out of the hold *is* joining the approach, and the final
approach path is treated as a single resource -- parallel pads do not make a
parallel approach, so only one aircraft is established on final at a time.

The approach bearing may be declared per vertiport as `approach_qdr_deg`, as a
real one would be from wind, terrain and noise. Otherwise it is derived as the
circular mean of the bearings to every reachable vertiport, so arrivals -- the
energy-critical traffic, spending reserve -- turn least on average and departures
absorb the rest.

**It costs more than it buys here, so it ships off.** At 100 flights/hour, one
cruise level, one holding level:

| network | procedure | served | intrusions | mean hold |
|---|---|---|---|---|
| direct | off | 173 | **34** | 3.3 min |
| direct | STAR+APPR | 171 | 60 | 4.8 min |
| routed | off | 173 | **45** | 7.8 min |
| routed | STAR+APPR | 171 | 86 | 8.7 min |

**Why, and it is not that the idea is wrong.** Ten lanes converging on a point
were being separated *for free by bearing diversity*: arrivals spread over 360
degrees are geometrically apart without anyone arranging it. A published procedure
deliberately throws that away and replaces it with one track plus a **merge at the
IAF** -- and a merge only pays off if arrivals reach it already sequenced. At one
holding level there is no stack to sequence them into, and the hold sits at the
same 300 m the approach begins at, so the aircraft waiting for the approach is in
it.

Two fixes applied along the way, both of which helped and neither of which was
enough: the final approach path made a single resource (clearing two aircraft onto
one track at once is an in-trail conflict by construction, and `n_fato: 2` did
exactly that), and the holding pattern displaced one lateral minimum clear of the
approach course, because `_racetrack` lays one straight leg exactly on the anchor
line.

### Parallel FATOs, metered approaches, and a departure corridor

Three further pieces, each of which helped and none of which made the procedure
pay:

**Parallel FATOs buy concurrency, not independence.** `n_fato` aircraft may be
established on the approach at once, each required a full lateral minimum behind
the one ahead -- but they share ONE final approach course, because FATOs at a
vertiport are metres apart and a 600 m lateral minimum cannot be met between two
tracks that land on them. Real parallel-approach standards need roughly a
kilometre between centrelines, which is not a vertiport. So the pads run in
parallel and the approach runs in trail, which is also why single-runway capacity
is set by the approach rather than by the number of exits.

**Approach clearances are metered to the merge.** Every arrival gets `appr_rta`,
a scheduled time at the point it actually merges -- the IAF under a procedure, the
pad otherwise. Sequencing to the pad leaves the merge itself unsequenced, and the
merge is exactly where a procedure concentrates everything. Holders are sequenced
first, longest wait first, because a holder is airborne and spending reserve while
an aircraft still en route has energy to trade.

**Gating the HOLD EXIT on that clearance is a regression, and was removed.**
Making a holder wait for its scheduled slot rather than leaving when the approach
is clear cost almost everything and bought nothing:

| | served | intrusions | mean hold | exhausted |
|---|---|---|---|---|
| procedure, no RTA gate | 171 | 68 | 4.9 min | 16 |
| procedure + RTA gate | 164 | 56 | **7.2 min** | **36** |

A holder is already *at* the merge, so `can_land`'s approach-path test is the real
constraint; the extra wait is reserve spent for nothing. The comment in
`_propagate_hold` records this so it is not re-added.

**A departure corridor is the missing other half.** Concentrating arrivals onto
one track while leaving departures free to cross it makes things worse, not
better: a departure that used to cross a stream spread over 360 degrees now
crosses a dense single lane. Departures therefore climb out on the reciprocal of
the arrival course -- the far side of the vertiport from the IAF -- then turn on
course. This is safe against the arrival trigger because `route_progress` is
counted along the origin-destination axis with a `max(.., 0)` clamp, so the dogleg
adds no spurious progress; it costs real distance and time, which is what a
standard instrument departure costs.

It helps, and it is not enough. Intrusions at 100/h, one level: direct 68 -> 58,
routed 80 -> 70, against 34 and 45 with no procedure at all.

### It does not buy tactical workload back either

The usual argument for a published procedure is that a structured stream is
cheaper to control than a free-for-all. Measured at 100/h on one level:

| network | procedure | served | intrusions | resolutions | per flight | median breach |
|---|---|---|---|---|---|---|
| direct | off | 173 | 34 | 142 | 0.82 | 358 m |
| direct | on | 163 | 58 | **274** | **1.68** | 484 m |
| routed | off | 173 | 45 | 545 | 3.15 | 452 m |
| routed | on | 172 | 70 | 497 | 2.89 | 469 m |

Tactical work roughly **doubles** on the direct network and falls only 9% on the
routed one. The single thing the procedure does improve is the *severity* of what
gets through: the median breach goes from 358 m to 484 m against a 600 m minimum,
so the violations are shallower. More of them, less deep.

### A caveat that matters for how this is read

This simulation scores only separation events, throughput and energy. The real
case for a published procedure is predictability, crew and controller workload,
and certifiability -- and of those it sees a proxy for one. It also treats a
well-ordered in-trail pair at 500 m exactly as badly as a random crossing pair at
500 m, which operationally they are not.

So "does not pay in this model" is not "wrong for the real system". A published
STAR and approach is still the right thing to propose on realism grounds; what
the numbers establish is the *price*, and that the price is paid in the merge.
The mechanism -- that bearing diversity around a vertiport supplies substantial
separation for free, and that any structure which concentrates traffic has to buy
it back with sequencing precision -- is the finding worth carrying forward.

**Stack depth is the missing ingredient.** Raising the cruise base to 724 m to fit
three holding levels:

| cruise base | holding levels | procedure | intrusions |
|---|---|---|---|
| 450 m | 1 | off | 34 |
| 450 m | 1 | STAR+APPR | 60 (+26) |
| 724 m | 3 | off | **26** |
| 724 m | 3 | STAR+APPR | 34 (+8) |

The penalty falls from +26 to +8, which says the procedure is not wrong -- it is
unaffordable without vertical room to sequence the merge. Note also that three
holding levels beat one outright (26 against 34) even with no procedure at all.

So a published procedure and a one-level airspace pull in opposite directions: the
procedure concentrates traffic to make it sequenceable, and sequencing a merge
needs altitude the one-level design does not have. Adopt them together or neither.

## What separates traffic, and where it stops working

Three mechanisms are easy to conflate. They act in different places.

**The hemispheric rule** is not a corridor. It is altitude assignment by
direction -- eastbound even levels, westbound odd -- so opposing traffic is
separated *vertically*. **At `n_fl: 1` it is inoperative**: every heading is
assigned level 0, so a single-level configuration gives this up entirely and
leans wholly on the lateral lane.

**The keep-right lane** (`corridor_offset_m`, 500 m) is the actual in/out
corridor, and it *is* specialised per O-D pair: every leg flies 500 m right of
its own centreline, so A->B and B->A end up 1000 m apart against a 600 m lateral
minimum, with no reliance on the tactical layer. On a published route the offset
is half the corridor's declared track separation instead.

**It works.** On the one-level configuration at 100 flights/hour, *zero*
intrusions occurred beyond 10 km of a vertiport. The en-route structure is
holding.

**But the lanes converge.** A hub has one inbound lane per origin -- THA 5, MQY,
RZR, MBT, M54 and GKT 3 each -- and each lane's offset is measured from a
different centreline that terminates at the same point. The 1000 m lane
separation therefore decays to nothing in the last couple of kilometres. 85% of
all intrusions are inside 2 km of a vertiport, in climb and on approach.

Measured there: median lateral separation 340 m (minimum 600), median vertical
120 m (minimum 137), **median altitude 149 m** -- below the holding stack, below
the cruise base, in the climb/descent funnel over the pad. Phase pairs:
approach x climb 19, climb x climb 10.

### Two reasons it was worse than it needed to be

**Conflict detection had no vertical closure term.** `dcpa` projects the
horizontal geometry to closest approach, but the vertical test used the
separation *as it stood*. A departure climbing at 5 m/s into an arrival
descending at 5 m/s was therefore declared separated right up to the moment it
was not, and no resolution was ever commanded -- which is why 25 of 36 intrusions
were pairs the resolver had classified "vertical", 120 m apart with only 340 m of
lateral margin nobody had built. Both dimensions are now projected to the same
CPA, on each aircraft's *achieved* vertical rate rather than a per-phase nominal.
Intrusions at 100/h: direct 36 -> 34, routed 58 -> 45.

**The tactical layer is switched off in that volume, by design.** Inside
`recapture_m` of the destination the propagation sets `target_offset = corridor`,
discarding any deconfliction offset so the aircraft can establish on the lane for
final. That radius is `max(2 x d_desc, lateral_lookahead)` = **10.9 km** here,
and 85% of intrusions happen within 2 km -- deep inside it. The lateral resolver
has no authority where the conflicts are.

### So terminal separation has to be procedural

Not tactical, because the resolver is disabled there, and not corridor-based,
because the lanes converge. That leaves:

- **Timing**, which is what `dep_headway_s` and `ArrivalFlowControl` do. It works
  (48 -> 26 intrusions direct at a 40 s gate) but plateaus, because it cannot
  separate a departure from an arrival by anything except sequence.
- **A vertical split** of the climb and descent funnels. Blocked at one flight
  level: the band between the 300 m stack and the 450 m cruise base is 150 m, one
  vertical minimum, with nothing spare to split.
- **A terminal procedure with a fixed reference** -- all arrivals joining from a
  standard side of each vertiport and all departures leaving from the other, so
  the funnels are laterally separated regardless of origin or destination. This is
  what real airspace does, and it needs a reference bearing per vertiport that
  the network does not currently declare.

## Departure separation at one flight level

With a single cruise level there is no vertical escape in the terminal volume, so
the interval between successive departures from a vertiport has to carry the whole
separation burden. Measured at 100 flights/hour on the one-level configuration,
**85% of all intrusions happened within 2 km of a vertiport**, in climb and on
approach -- not en route.

**The required interval comes from the climb, not from pad occupancy.** Two
aircraft leaving one vertiport are over the same point on the ground, so for the
first seconds nothing separates them laterally and the vertical minimum does the
whole job:

    dt >= sep_vertical / roc_vertical = 137 / 5.0  = 27.4 s     (over the pad)
    dt >= sep_lateral  / v_cruise     = 600 / 57.6 = 10.4 s     (both level)

The first term binds, at **27.4 s -> 131 departures/hour per vertiport**. Note
that diverging the departure tracks does *not* help: the conflict happens before
the tracks have gone anywhere.

**This was not enforced.** `can_depart` checked only that a FATO was free, and
`_fato_free` is satisfied whenever *any* pad is free -- so with `n_fato: 2` two
aircraft could launch in the same timestep. 17 of 176 measured departure gaps
(9.7%) came in under the 27.4 s minimum, one of them simultaneous. `n_fato` buys
parallel **ground** capacity; it does not buy parallel capacity into the airspace
above, because the pads of a vertiport are metres apart.

Tennessee V-HATT at 100/h, one flight level, filed 186 (direct) / 189 (routed):

| network | departure gate | served | intrusions | climb | ground delay |
|---|---|---|---|---|---|
| direct | none (original) | 171 | 48 | 44 | 3.4 min |
| direct | **27.4 s derived** | 173 | 36 | 30 | 3.3 min |
| direct | 40 s | 172 | 26 | 22 | 3.7 min |
| direct | 60 s | 172 | 25 | 23 | 4.1 min |
| routed | none (original) | 176 | 68 | 48 | 7.9 min |
| routed | **27.4 s derived** | 174 | 58 | 33 | 8.0 min |
| routed | 40 s | 175 | 43 | 24 | 8.0 min |
| routed | 60 s | 173 | 35 | 22 | 8.7 min |

The derived minimum is **necessary but not sufficient**: it removes every
sub-minimum gap and a quarter of the intrusions at no throughput cost, but
intrusions keep falling as the interval is widened past it. That further gain is
density thinning, not geometry -- the residual conflicts are mostly *approach
against climb*, an arrival descending through the volume a departure is climbing
out of, which no departure-to-departure interval can fix. 40 s is the knee: -28%
intrusions for +0.3 min of ground delay. It is a policy choice, so the default is
the derived minimum and `dep_headway_s` sets anything else.

`volume_clear_departures` (default true) gates a departure on the last **movement**
rather than the last departure, since an arrival on final occupies the same
volume. It is the physically correct resource model, but **it currently buys
nothing measurable** (36 vs 36 intrusions direct, 58 vs 57 routed): at these
densities a vertiport sees a movement every ~180 s, so an arrival rarely falls
inside the interval. It is kept because it binds at higher density, not because
it earned its place in these numbers.

### Separation shapes the timing, not the rate

| per-vertiport ceiling | rate |
|---|---|
| departure separation (27.4 s) | 131 /h |
| FATO slot (2 @ 150 s) | 48 /h |
| **gate turn** | **26.7 arr/h** |

The separation requirement sits five times above what the ground resources can
sustain, so it never caps throughput -- it removes *bunching*. The demand ceiling
is set by the gate turn and by the ground-delay cap, which is where the lost
flights at high demand actually go.

## En-route speed metering

Between the strategic layer (meters on the ground, open-loop over the filed
schedule) and the tactical layer (resolves pairs seconds out, knows nothing of
vertiport capacity) sits the case neither covers: the aircraft is airborne, its
destination is saturated, and the only question left is whether it absorbs the
wait at cruise or in the stack. `ArrivalFlowControl` answers it by slowing the
aircraft down.

**The energy case is asymmetric, and it sets the design.** Shaft power against
airspeed at 450 m, with the holding pattern's 139 kW for comparison:

| airspeed | power | km per kWh | |
|---|---|---|---|
| 112 kt | 149 kW | 1.39 | cruise |
| 94 kt | 138 kW | 1.26 | **min power** |
| 85 kt | 161 kW | 0.98 | |
| 68 kt | — | — | stall |
| 50 kt | 232 kW | 0.40 | the old `v_min_sta_kt` |

Between cruise and the min-power speed, slowing down **strictly dominates
holding**: it is cheaper than cruise, cheaper than holding, and it keeps the
aircraft moving. Below the min-power speed it costs more than holding while
still being slower, so there is never a reason to go there. The floor is
therefore the min-power speed.

The previous `v_min_sta_kt = 50.0` was below this airframe's 68 kt stall --
not flyable -- and would have burned 232 kW against the hold's 139 kW: slower
*and* 67% more expensive than the thing it was avoiding.

**What it can absorb is bounded by that band.** 112 to 94 kt is a 19% stretch of
en-route time, so a 30-minute leg can absorb about 6 minutes and no more. Against
a mean hold of 7.7 min and a maximum of 42, speed control can take a good share
of the mean and almost none of the tail. That is a physical ceiling, not a tuning
problem.

Tennessee V-HATT, 130/h, 3 h, RBS + right-of-way:

| network | flow | served | diverted | hold mean | hold max | exhausted | intrusions | mean kWh |
|---|---|---|---|---|---|---|---|---|
| direct | off | 326 | 45 | 7.66 min | 41.9 | 67 | 133 | 77.9 |
| direct | **on** | 320 | 51 | 6.89 min | 37.2 | 65 | 120 | 76.7 |
| routed | off | 276 | 92 | 10.12 min | 38.7 | 39 | 111 | 69.4 |
| routed | **on** | 272 | 96 | 10.10 min | 39.0 | 33 | 84 | 68.5 |

The two networks benefit differently, and the reason is structural. Direct
traffic gains on **holding** (-10%) because arrivals are the only thing
competing. Routed traffic gains on **separation** (-24% intrusions, -15%
exhaustions) with holding flat, because its legs are funnelled through shared
corridors and merge fixes, so spacing the arrival stream thins the corridors --
while holding is set by vertiport capacity, which no speed command can change.
Both save about 1.5% of energy per flight and cost about 2% of served demand.

The law: per destination, arrivals are sequenced by estimated arrival and laid
into the vertiport's own FATO headway (`fato_slot_s / n_fato`), starting after
whatever is already committed to the stack, which is what makes it answer to the
live queue rather than to the filed plan. Each inbound flight gets a required
arrival time; the commanded airspeed is whatever makes it, **solved through the
wind triangle**, clamped to the band. This is speed advisory in the sense of
NASA's terminal sequencing work (TBFM / ATD-1) and the ATM literature's "linear
holding". Tactical resolution outranks it by construction -- the propagation
checks `res_speed` before `flow_v`.

The open-loop STA trim that was already there had set **airspeed from a
ground-speed requirement**, so into a 20 kt headwind it commanded the aircraft
20 kt too slow and made it late having been told to hurry. Both paths now invert
the wind triangle properly (`airspeed_for_ground_speed`, an exact inverse of
`ground_speed`).

## What holding costs the reserve

Holding is the only phase that buys nothing, and it is where the reserve gets
spent, so the sim prices it explicitly rather than leaving it inside the total.
The exchange rate is `hold_power_kw` -- the lap-average burn, time-weighted --
which converts a state of charge into **minutes of holding**, the unit the
arrival problem is actually posed in.

Three numbers, deliberately separate:

- **Capability.** `hold_endurance_full_min`: 46.5 min from a full pack to the
  reserve line, 58.2 min to the hard floor, at 2.315 kWh/min.
- **Budget.** `hold_affordable_*`: what an arrival could afford *on joining the
  stack*, recorded once at entry. Mean about 21 min, because the leg is already
  flown by then -- but p10 is 2.4 min.
- **Spend.** `hold_mean_min` and its spread, conditional on having held.

Holding stops at the reserve line: the aircraft is forced down out of turn, which
now emits `hold_exhausted` and is counted in `n_hold_exhausted`. That count is
the clearest single indicator that an arrival stack is oversubscribed.

Tennessee V-HATT, 3 h, seed 1, RationBySchedule:

| case | afford p10 | held | mean | p90 | max | kWh mean | % of pack | exhausted |
|---|---|---|---|---|---|---|---|---|
| 90/h calm | 2.3 min | 141 | 5.8 min | 15.1 | 25.1 | 13.3 | 8% | 27 |
| 110/h calm | 2.6 min | 207 | 8.8 min | 24.9 | 40.1 | 20.4 | 12% | 60 |
| 130/h calm | 2.4 min | 234 | 10.1 min | 27.4 | 40.9 | 23.5 | 14% | 92 |
| 130/h 15 kt | 3.3 min | 238 | 10.8 min | 28.1 | 39.3 | 25.3 | 15% | 80 |
| 130/h 25 kt | 3.6 min | 217 | 11.2 min | 29.5 | 37.7 | 26.1 | 16% | 75 |

**The mean is affordable and the tail is not.** At 130/h a holder spends 10.1 min
of a roughly 21 min budget, which sounds comfortable, but 92 of 234 holders --
39% -- still ran out and were forced down. The driver is the p10 of the budget,
2.4 min: the aircraft in trouble are the ones that join the stack already thin,
and a mean-based gate cannot see them. The worst single flight held 40.9 min and
burned 95.3 of its 126.5 kWh in the pattern: **75% of its energy spent going
nowhere.**

**Wind moves the pressure upstream rather than adding to it.** From calm to 25 kt
the mean hold rises (10.1 to 11.2 min) but exhaustions *fall* (92 to 75), because
fewer aircraft reach the hold at all -- diverts go 21 to 80 en route. The budget
p10 rises for the same reason: survivorship. Read the two together or wind looks
like an improvement at the stack.

## The vertiport inspector

The Vertiport tab lists every vertiport, **sorted by pressure** — holding first,
then inbound — with its FATO, gate and charger counts. Selecting one opens its
panel. Clicking it on the scope does the same thing, but the list is the
reliable route: it is a DOM element rather than a canvas hit-test, and it
doubles as an at-a-glance view of where the network is under strain.

The panel shows:

- **Resources** — FATO acceptance rate and how long until each FATO is free,
  parking gates and chargers in use against capacity, TLOF stands, and resident
  airframes. Gates turn amber past 70% and red when full.
- **FATO slot ribbon** — one lane per FATO, windowed either side of *now* rather
  than only forward, because a controlled departure time already past is the
  interesting case: it means the flight is held by something other than the
  strategic layer. Teal is an arrival slot, blue a departure, amber the FATO
  occupied, dark the past.
- **Holding stack** — ordered least-endurance first, the way the stack is
  actually worked, with each holder's level, origin, state of charge and time
  held.
- **Inbound** — with distance, ETA, state of charge, and the STA if the
  strategic layer assigned one.
- **Outbound** — requested departure against the **CTD** the strategic layer
  assigned, and how much of the hold is strategic versus everything else.

The label beside each vertiport on the scope is `inbound/holdingH` — so `7/1H`
means seven aircraft inbound, one of them holding. A vertiport with anything
holding turns amber.

## The tactical probe

The Probe tab lists the pairs the detector currently projects to lose
separation. Selecting one **freezes the run** and draws the encounter: both
extrapolated tracks to closest approach, the protected zone on the intruder, the
miss that is too small, and the commanded delta-v as a vector off the aircraft
that gives way. The panel gives the encounter class and the 14 CFR 91.113 rule
that picks the giver, the delta-v magnitude, the heading and speed change, and
the bank the turn needs against the 25 degree limit.

Three things it is careful about, each of which was a bug first:

- **It never calls the simulator's own detector.** That method records
  intrusions, emits events and updates the minimum-separation record, so polling
  it at display rate would detect near-misses the simulation step never sampled
  and inflate the violation count with artefacts of someone watching. The pair
  arithmetic is reimplemented read-only, and verified: violation counts are
  identical with and without the display attached.
- **It freezes the simulation.** At speed 20 the run advances 1200 sim-seconds
  per wall-clock second, so a pair selected from one snapshot has resolved or
  passed by the time the request lands.
- **It withholds a command outside the resolver's regime.** MVP's magnitude
  divides by time-to-CPA; below a second or two that is a singularity, not
  advice. The panel says so instead of printing a 2654 kt speed change.

## Not built

A step control -- advancing the frozen run one resolution at a time to watch a
command being flown -- would make the probe a teaching instrument as well as an
inspection one.
