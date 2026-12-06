# What is configured, what is default, and what is optional

Written for the team integrating this simulator. It says exactly what the
simulation does out of the box, which of the recent studies are wired in and
which are not, and how to turn the optional pieces on.

---

## 1. Vertical structure — what the aircraft actually flies

**Default: flight levels, assigned by the hemispheric rule plus load balancing.**

| | value | |
|---|---|---|
| `fl_base_m` | 450 m | lowest cruise level |
| `fl_step_m` | 137 m | = `sep_vertical_m`, RTCA DO-365 terminal DWC |
| `n_fl` | 3 | → levels at 450 / 587 / 724 m AGL |
| `fl_assignment` | `"balanced"` | least-occupied permitted level |

Eastbound legs take even levels, westbound odd. That is the separation mechanism:
opposing traffic is vertically separated by construction.

**Optional, and NOT default: per-O-D vertical profiles.**

`research/figures/make_altitude_matrix.py` computes the energy-optimal
`(cruise altitude, climb rate, descent rate)` for every O-D pair and writes
`results_power_trace/cruise_altitudes_<network>.json`. `SimParams.profile_by_od`
consumes it. The power traces use it; **the operational simulation does not.**

**Why it is not the default, which matters if you are tempted to switch it on.**
On Tennessee, 56 of 90 O-D pairs want the same altitude (the band ceiling). Flown
that way, most opposing traffic would be co-altitude and the hemispheric rule's
separation would be gone. Vertical separation would then rest entirely on the
conflict detector noticing and the tactical layer resolving — which is a different
and much weaker safety argument.

Use `profile_by_od` for energy studies. For operational runs either keep
`"balanced"`, or use `fl_assignment="range"`, which picks the permitted LEVEL
nearest the leg's optimum and so keeps the separation structure. Measured, `range`
does not currently pay (see `assign_fl`'s comment for the numbers).

**Operational altitude bands.** `make_altitude_matrix.py` constrains the optimum to
a band per network: NYC **91–396 m** (300–1300 ft, the Special Flight Rules Area's
low-level rotorcraft band) and Tennessee **300–2000 m** (regional, no SFRA).

**This is now set per network, in the network YAML, and per route.** Each
published route states its own `cruise_alt_m` and the flight levels stack on
that, so the altitude a flight holds is readable on the route it flies rather
than inherited from a global default:

| network | routes | cruise altitude | levels |
|---|---|---|---|
| `nyc` | all 13 | 274 m (900 ft MSL) | 274 m — one, the SFRA band fits no more |
| `tn` | 8 local spurs | 450 m | 450 / 587 / 724 m |
| `tn` | 9 trunk segments | 1500 m | 1500 / 1637 / 1774 m |

A path crossing tiers climbs or descends between them at the junction. The
earlier warning here — that the defaults put NYC above its own band, in Class B
rather than the helicopter corridor — has been fixed: NYC now cruises at 274 m,
inside the 91–396 m SFRA band, after Humphrey et al. (DASC 2026).

The structural fact behind that is still worth knowing: the NYC band is 305 m,
**2.2 × the 137 m vertical minimum**. It fits three cruise levels and **zero**
holding levels. Running one cruise level is what makes room for the holding
stack, and it means separation in New York is **lateral**, not vertical — which
is why the uni-directional track structure matters there and is checked
(measured 1852.0 m against 1852.0 m designed on the Tennessee trunk, the same
mechanism).

## 2. Cruise speed

`v_cruise` is declared **per route** in the network YAML. The default is
**112 kt** (57.6 m/s, 207 km/h), and every shipped route states it explicitly.

Be precise about where each number comes from, because they are not the same
kind of number. **112 kt is a published operating cruise** for this aircraft
class (Jha et al., ITEC+EATS 2022; Prabhakar, Salucci & Karbowski, ANL), not a
maximum — Joby separately publishes a 200 mph (174 kt) *maximum* cruise speed
(eVTOL News, S4 production prototype), which this study does not fly. The
Aurora baseline's 240 km/h *is* stated directly in that team's reference deck.

Measured against each model's own best-range speed:

| build | cruise | best-range | energy/km penalty |
|---|---|---|---|
| Joby (this study) | 112 kt | **120 kt** | **+1.2%** |
| Aurora baseline | 129.6 kt (240 km/h) | 102.1 kt | **+21.1%** |

The Joby build now operates essentially *at* best range — 112 kt is slightly
**slower** than the 120 kt optimum, which costs 1.2%. This is a change from the
pre-recalibration build, which cruised at 145 kt and paid +15%; that figure
appears in older notes and is superseded. The Aurora baseline's +21% stands and
is an operational choice — block time over range — but it means every
energy-per-km figure for that vehicle is conditional on the speed policy.

## 3. Wind

**Default: none.** Two separate mechanisms, and they are not the same thing.

| | what it is | CLI |
|---|---|---|
| **Wind field** | a realisation: Weibull speed, von Mises direction, 1/7-power shear, Ornstein–Uhlenbeck gusts. Resolved against each leg's course through the wind triangle, so a leg and its return are affected oppositely. | `--wind-mean-kt`, `--wind-seed`, `--wind-dir-deg`, `--wind-dir-concentration`, `--wind-turbulence` |
| **Headwind margin** | a scalar penalty on every leg regardless of heading — the sizing convention of AIAA 2023-0548 (10 kt). Useful for sizing, wrong for operations. | `--headwind-margin-kt` |

```bash
ramsim run --schedule examples/schedule_nyc.json --network nyc --out results \
           --wind-mean-kt 12 --wind-seed 3 --wind-dir-deg 270
```

**Sweep `--wind-seed`, not `--seed`.** A filed schedule is deterministic: five
simulation seeds gave bit-identical results. What varies an outcome is the weather,
so a wind realisation is the unit of a stochastic sweep. The drawn realisation is
recorded in `config_used.yaml` so any run is reproducible.

Conflict detection extrapolates on **ground** velocity, because aircraft close over
the ground and under wind two aircraft on reciprocal tracks have different ground
speeds.

Not modelled: terrain effects, thermals, wind veer with altitude, frontal passage,
microbursts, and any wind during the holding pattern.

## 4. Deconfliction

All four strategic layers and all three tactical ones are selectable from the
command line (`--strategic`, `--tactical`).

**Strategic.**

| `--strategic` | class | what it does | traceability |
|---|---|---|---|
| `terminal` *(default)* | `VertiportCapacityAwareStrategic` | hold a departure until the destination has predicted gate capacity | reactive metering, no standard |
| `rbs` | `RationBySchedule` | first-come first-served slots per vertiport | NASA **RS**, SCM taxonomy, Guerreiro et al. NASA/TM-20220017551 |
| `scm2` | `MeteringFixCapacityAwareStrategic` | **`terminal` plus** metering of the merges the published route structure creates. It subclasses `VertiportCapacityAwareStrategic`, **not** `RationBySchedule` — there is no slot comb and no ration-by-schedule equity here | the SCM taxonomy's resource-scheduling tier applied to route resources |
| `none` | `NullStrategic` | nothing, for isolating the tactical layer | — |

`scm2` reads the route structure: every fix or vertiport carried by two or more
routes is a merge, plus true crossings. Spacing splits by kind, because the
geometries differ — traffic through a merge never diverges so it needs in-trail
`S/v`, while a crossing clears in `S/(v·cos(θ/2))`. On NYC that is 10 resources,
3 of them en-route fixes, with 28 of 42 paths crossing at least one.

**Tactical.**

| `--tactical` | class | what it does | traceability |
|---|---|---|---|
| `bluesky` *(default)* | `BlueSkyMVP` | cooperative — each aircraft of a pair flies half the resolution | BlueSky's MVP |
| `rightofway` | `RightOfWayMVP` | one aircraft gives way, the other holds course | 14 CFR 91.113, RTCA DO-365 |
| `lateral` | `MVPResolver` | reduced lateral-only resolver | — |

**Measured, same schedule, NYC routed, 30/hr for 4 h:**

| strategic | tactical | completed | intrusions | resolutions | strategic delay |
|---|---|---|---|---|---|
| `rbs` | `bluesky` | 100% | 9 | 288 | 33 s |
| `scm2` | `bluesky` | 100% | 8 | 190 | 132 s |
| `scm2` | `rightofway` | 100% | **5** | **139** | 132 s |

`scm2` trades ground delay for a third fewer airborne manoeuvres, which is the
trade it exists to make — ground delay is cheap and airborne manoeuvring is
not. On a *sparse* network it is overhead: Tennessee under `rbs` already has
zero intrusions, so there is nothing for metering to buy. `rightofway` is both
safer and cheaper here, because one decisive manoeuvre beats two half ones that
each have to be re-evaluated.

## 4b. Vertiport capacity fields, and which of them bite

These live in the network YAML, per network and optionally per vertiport.

| field | effect |
|---|---|
| `n_gates` | scales the accept rate: `n_gates / gate_turnaround` |
| `n_chargers` | scales the accept rate: `n_chargers / recharge_time`. **Usually the binding one** — chargers are fewer than gates and a recharge dwarfs boarding |
| `n_pads` | **no effect.** Every vertiport serialises its pad movements regardless of the count, and `RationBySchedule` derives its slot comb from the same single-pad assumption |
| `siso`, `dedicated_pads` | arrival/departure interlock and pad allocation |
| `max_resident_aircraft` | parking cap, distinct from gates |

Every shipped network declares `n_pads: 1`, so nothing currently published
depends on it. The simulator warns if a run sets otherwise, rather than
silently returning an identical number.

A destination's sustained accept rate is the slowest of the three serial
resources, which is why the charger count usually decides it: pricing slots at
the pad rate over-packs the destination and pushes delay back into the air.

Separately from capacity, `--max-ground-delay-min` decides how demand beyond
capacity is *reported* — a departure that cannot be fitted inside it is
cancelled (`not_departed`) rather than delayed further. Raising it converts
cancellations into delay. It is a reporting threshold, not a capacity.

## 4c. Turnaround — what it is made of

Measured on the recalibrated Joby (198 kWh nameplate, 168 kWh usable) with the
`OpsParams` defaults. **Deboarding is serial; boarding runs in parallel with
charging, so the longer of the two governs** — and on this aircraft it is
always the charge.

**Serial, in order**

| step | time | source |
|---|---|---|
| final approach | 60 s | `final_approach_s` |
| pad arrival (touchdown + clear FATO) | 45 s | `pad_arrival_s` |
| taxi in | 25 s | `taxi_s` |
| deboard, 4 pax × 30 s | 120 s | `deboard_s_per_pax`, Preis-derived |

**Parallel — `max(board, charge)`**

| | time |
|---|---|
| board, 4 pax × 45 s | 180 s |
| charge 30% → 90% | 1060 s |
| charge 45% → 90% | 833 s |
| **charge 55% → 90%** (representative) | **682 s** |
| charge 70% → 90% | 454 s |

Charging at 400 kW, constant-current below 80% SoC and tapering above
(`charger_power_kw`, `charge_taper_soc`). **Boarding never governs**: even a
70%-arrival recharge is 2.5× the boarding time.

**Then** taxi out 25 s, pad departure 45 s, pad separation 60 s.

**Gate turnaround** — the figure `RationBySchedule` sizes its slots on:

```
2 x taxi + deboard + max(board, charge)
= 2x25 + 120 + max(180, 682) = 852 s = 14.2 min
```

**Sustained accept rate per vertiport** is the slowest of the three serial
resources:

| resource | rate |
|---|---|
| pad, 1/(45+60) | 34.3 /h |
| gates, 4/852 s | 16.9 /h |
| **chargers, 3/682 s** | **15.8 /h** — usually binds |

The charger binding is why slots are priced on it rather than on the pad
cycle: pricing at the pad rate over-books the destination by a factor of two
and pushes the delay into the air.

> **This moved with the recalibration.** The 198 kWh pack takes longer to
> charge than the 165 kWh one, so gate turnaround went from about 10 min to
> 14.2 min and the charger-limited accept rate fell with it. Any turnaround or
> duty-cycle figure measured on the 165 kWh build is superseded.

## 5. State of charge

`soc` is an **energy counter**, not a battery state: `soc -= p_drawn·dt / usable`.
The battery is a fixed capacity, a straight-line open-circuit-voltage curve and a
constant internal resistance — no temperature, ageing, rate-dependent capacity or
cell detail. Use the kWh columns for anything cell-level.

## 6. Reproducing the studies

```bash
python research/figures/make_power_model_figs.py  joby|aurora   # power envelope, range curve
python research/figures/make_altitude_matrix.py   nyc|tn        # per-O-D profiles + JSON
TRACE_VEHICLE=joby python research/figures/make_power_traces.py nyc <schedule> 4
python research/sweeps/aurora_baseline_check.py                 # cross-task reconciliation
```

Each of those writes into a `results_*/` directory. Those are **output**, not
tracked in git: regenerate them rather than looking for them in a fresh clone.
A figure script whose input is missing prints the command that produces it.
