# ramsim — interface contract (v0.1)

**Audience:** anyone integrating with this simulator, in particular a scheduling
tool whose output is the simulator's input.

**What this document is for.** It fixes the *interface*, not the algorithms. The
deconfliction logic inside is still changing; the file formats below are not. Code
against these and you will not be broken by our internal work.

---

## 1 · The integration surface is files, not Python

**Contract: a CLI over files.** A Python import is available for convenience, but it
is *not* the integration surface, and we ask teams not to build against it.

The reason is concrete rather than stylistic: an import-level contract couples
*dependency versions* across teams. This project already hit that — the `traffic`
library cannot be imported at all under pandas ≥ 3.0, which is what we run. If 4A
pins pandas 2.x and we need 3.x, an import contract blocks one of us until somebody
rewrites something. A JSON file in and CSV/JSON out, and neither side cares what the
other imports.

```
4A scheduler ──schedule.json──▶  ramsim run  ──▶  executed_schedule.csv
                                 --config c.yaml   vertiport_summary.csv
                                                   vertiport_by_time.csv
                                                   kpis.json
                                                   config_used.yaml
```

| surface | status | use it for |
|---|---|---|
| **CLI over files** | the contract | all cross-team integration |
| Python API | convenience | notebooks, same-team use |
| Container | planned | archival / reproducible runs, wraps the CLI |

---

## 2 · INPUT — flight schedule

**Format:** an existing upstream schedule format, adopted unchanged;
`schedule_sample_tn_1.json` is the reference instance *of the format*. Its contents are superseded — generated without a
capacity constraint, so it over-files the network by about an order of
magnitude — and a revised version is expected. Use it to validate a parser,
not to quote a service rate.

A JSON **list** of agents. Each agent has an `agent_id` and an ordered list of
`segments`:

```json
[
  {
    "agent_id": 0,
    "segments": [
      {"segment": 1, "origin": "GKT", "destination": "0A9",
       "departure_time": 0,  "arrival_time": 29, "people_transported": 4},
      {"segment": 2, "origin": "0A9", "destination": "M54",
       "departure_time": 68, "arrival_time": 150, "people_transported": 4}
    ]
  }
]
```

### Field reference

| field | type | units | meaning |
|---|---|---|---|
| `agent_id` | int | — | Airframe identity. Segments of one agent are flown by the **same aircraft**, so its state of charge carries across them. |
| `segment` | int | — | 1-based order within the agent's itinerary. |
| `origin`, `destination` | string | — | Vertiport codes. Must exist in the network config (§4). **Case-insensitive** — normalised to upper case on load, because the two schedules we have received disagree (`GKT` vs `lgr`). Nothing else is normalised. |
| `departure_time` | int | **MINUTES** | Requested departure, from the start of the scenario. **Not seconds** — the reference file spans 0–173, i.e. ~3 hours. |
| `arrival_time` | int | **MINUTES** | 4A's *estimated* arrival. Advisory: we recompute it from the vehicle model, and our answer is what lands in the output. |
| `people_transported` | int | pax | 0 is legal and means a repositioning (deadhead) leg. |

### Validation rules (we fail loudly, we do not silently drop)

1. `origin != destination`.
2. `arrival_time >= departure_time`.
3. Segments of an agent are **chained**: `segments[i].destination == segments[i+1].origin`.
4. Segment indices are consecutive from 1.
5. Every vertiport code exists in the loaded network.
6. `people_transported <= seats` (default 4).

A leg that is **beyond the vehicle's range** is *not* a validation error — it is a
modelling result. It is reported as `status = "not_departed"` with a reason, and
counted, so the scheduler learns which legs are infeasible rather than having them
disappear.

---

## 3 · OUTPUT

### 3.1 `executed_schedule.csv` — one row per leg
The headline deliverable: what deconfliction actually produced, alongside what was
requested.

| column | units | meaning |
|---|---|---|
| `fid`, `origin`, `requested_dest`, `landed_at` | — | Identity, and where it actually ended up (`landed_at` differs on a diversion). |
| `requested_dep_s`, `actual_dep_s`, `dep_delay_s` | seconds | **Strategic revision**: how much ground delay the flight absorbed. |
| `strategic_delay_s` | seconds | Portion of the delay attributable to the strategic layer specifically. |
| `assigned_fl` | — | Cruise flight level assigned. |
| `arr_time_s`, `block_min`, `hold_min` | s / min | Arrival, block time, and **airborne holding** (the expensive kind). |
| `hold_kwh` | kWh | Energy burned in the holding pattern specifically. Holding is charged at the bank the ground-referenced orbit actually demands, so this is not `hold_min` × a constant. |
| `soc_hold_entry`, `hold_affordable_min` | 0–1, min | State of charge on **joining** the stack, and the holding that bought before the reserve line. This is the budget the arrival had; `hold_min` is what it spent. |
| `hold_left_worst_min` | min | Low-water mark in the unit that matters: the least holding the flight ever had left. Zero means it reached the reserve line. |
| `hold_exhausted` | bool | Ran out of discretionary energy while holding and was forced down out of turn. **The clearest single indicator that an arrival stack is oversubscribed.** |
| `n_resolutions`, `los_events`, `manoeuvre_wh` | — / Wh | **Tactical amendment**: manoeuvres flown and their energy cost. |
| `soc_dep`, `soc_arr`, `soc_min`, `energy_kwh` | 0–1, kWh | Energy state. `soc_min` is the worst point in the flight. |
| `status` | enum | `served`, `not_departed`, `lost`, `recovered_alt`, `airborne_at_end`. |
| `divert_reason` | string | Why, when not served — e.g. `ground delay cap`, `no aircraft (fleet)`, `diverted to alternate`, `energy (holding)`. Note `n_divert_energy` in `kpis.json` stays zero in most configurations even under real energy pressure, because an aircraft that cannot wait is normally sent to an alternate first and booked as `diverted to alternate`. Count both. |
| `is_reposition` | bool | True for deadhead legs; **exclude these when computing service rates**. |

### 3.2 `vertiport_summary.csv` — where the schedule broke
One row per vertiport. **This is the actionable artifact for a scheduler.**

Key columns: `arr_requested`, `inbound_refused`, `inbound_refusal_pct`,
`dep_requested`, `cancelled`, `dep_delay_p90_min`, `hold_mean_min`, `movements`.

> **Read the inbound columns, not the departure columns.** Departures are metered
> against *destination* capacity, so a cancellation appears at the origin while the
> cause sits at the destination. In our reference run MBT looked worst as an origin
> (90% cancelled) on the *lowest* movement count, while the real bottlenecks were THA
> and CHA refusing 81% and 75% of demand that wanted to land there. Acting on the
> origin view would fix the wrong vertiport.

### 3.3 `vertiport_by_time.csv` — when it broke
`origin` × 15-minute bin, with `flights` and `delay_mean_min`. This is the table to
optimise against: it names the (destination, time-window) cells that are saturated.

### 3.4 `kpis.json` — network totals
Includes served counts, diversions **by cause**, delays, holding, and safety.

> **Holding: read the conditional statistics, not `mean_hold_s`.**
> `mean_hold_s` averages over every demand flight, and most never hold, so it
> dilutes toward zero. The keys below are conditional on having held, and are
> reported alongside the *capability* they should be read against.
>
> | key | meaning |
> |---|---|
> | `hold_power_kw`, `hold_kwh_per_min` | The exchange rate between charge and holding. Time-averaged round the lap, so wind is priced where the aircraft actually spends time. |
> | `hold_endurance_full_min`, `hold_endurance_floor_min` | How long the pattern **can** be flown from a full pack, to the reserve line and to the hard floor. |
> | `hold_affordable_mean_min`, `_p10_min`, `_min_min` | What holders could afford **on joining the stack**. The p10 is the number a strategic layer should gate on; the mean hides the tail. |
> | `n_held`, `frac_held` | How much of the fleet holds at all. |
> | `hold_mean_min`, `hold_sd_min`, `hold_p50_min`, `hold_p90_min`, `hold_max_min` | What they actually spent. The spread matters: a 10 min mean with a 41 min maximum is a different design problem from a 10 min mean with a 13 min maximum. |
> | `hold_kwh_mean`, `hold_kwh_max` | Energy burned in the pattern. |
> | `hold_energy_frac` | Share of a holding flight's total energy spent going nowhere. |
> | `hold_pack_frac` | That energy as a share of the usable pack. |
> | `hold_left_worst_min`, `hold_left_p10_min`, `n_hold_left_under_5min` | Tail risk: how close the stack came to forcing aircraft down. |
> | `n_hold_exhausted` | How many it actually did force down at the reserve line. |
> | `n_reserve_breach` | Flights that crossed the reserve floor **at any point**, holding or not. `n_hold_exhausted` is the subset forced out of the pattern by it; this is the full exposure. |
> | `hold_left_at_touchdown_min` | Holding still in the tank once already down — what a late go-around would come out of. Derived from `soc_arr`, so it is a residual, **not** an arrival-time budget. |

> **Safety metric — read `n_intrusions`, not `n_los`.**
> `n_los` counts occasions the *resolver failed to command a manoeuvre*.
> `n_intrusions` counts distinct aircraft pairs that were **actually closer than the
> minima**. They are not the same and differ by 2–4×: a resolver can command a
> manoeuvre (no `n_los`) that still proves insufficient (an intrusion). A change that
> makes the resolver refuse less will drive `n_los` to zero while intrusions barely
> move. **`n_intrusions` is the safety number.**
> `n_los_pairs` de-duplicates `n_los` by aircraft pair, which is needed because a
> cooperative resolver commands both aircraft and logs two events per conflict.

### 3.5 `config_used.yaml` — always shipped with results
Every assumption the run used. **No result should be quoted without it**, because the
conflict count is strongly dependent on assumptions that have no governing standard —
the separation minimum in particular scales losses 10x on Tennessee and 60x on
New York across its defensible range (150-1852 m lateral)
while service does not move at all.

---

## 4 · Network and assumptions are data

The vertiport set is a YAML file (`networks/tn.yaml`, `networks/nyc.yaml`), not code:
coordinates plus per-vertiport `n_pads`, `n_gates`, `n_chargers`, and the `siso` /
`staging` / `dedicated_pads` flags. A new region is a new file, not a code change.

Assumption values, their sources, and their measured sensitivity are documented in
[`ASSUMPTIONS.md`](ASSUMPTIONS.md). Anything tagged
`[PARAM]` there has **no governing standard** and must be reported as an assumption.

---

## 5 · Versioning

- Schemas are versioned; `kpis.json` carries the version that produced it.
- **Adding** a column or key is a minor change. **Renaming or removing** one is major.
- Column *meanings* are frozen. If we need different semantics we add a new column
  rather than redefining an existing one — that is how `n_intrusions` came to sit
  alongside `n_los` instead of replacing it.

---

## 6 · Known limitations, stated up front

- **Deterministic by default.** No navigation error or departure-time jitter;
  slot-style buffers are the only built-in concession to uncertainty, so the
  default numbers are hard values rather than probabilistic envelopes. A wind
  field is available and is a *realisation*, not a seed: pass `--wind-mean-kt`
  and sweep `--wind-seed`. Wind changes conflicts far more than energy — on NYC
  a 10 kt realisation more than doubled resolutions (190 → 418) while mean
  energy moved 40.3 → 40.4 kWh.
- **Tactical resolution is horizontal** by default. A vertical channel exists but is
  off: measured on NYC it did not pay for its energy at the current 3-level structure.
- **Demand is synthetic** in all sweeps to date; the 4A schedule is the first real input.
- **Single vehicle type per run.** Mixed fleets are not modelled.
