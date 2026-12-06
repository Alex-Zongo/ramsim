# Assumptions and parameters — the public reference

Every modelling value the package uses, what it means, and **whether it rests on a
standard or on a choice we made**. That last distinction is the point of this file.

> This is the trimmed reference that ships with the package. The research narrative
> behind these values — how they were arrived at, what was tried and rejected — is
> kept separately by the author and is not required to use the simulator.

**Tags**
| tag | meaning |
|---|---|
| ✅ | referenced — traceable to a standard or published study |
| 🔶 | derived or calibrated in this project |
| ⬜ | `[ASSUMED]` — a modelling choice; no standard exists, but little rides on it |
| ⚠️ | `[PARAM]` — **no governing standard exists and the result is sensitive to it.** Must be reported as an assumption, never as a fact |

Values below are the code defaults (`SimParams`, `OpsParams`, `deconfliction`). Where
this file and the code disagree, **the code is correct** — `config_used.yaml`, written
with every run, is the authoritative record of what a given result actually used.

---

## 1 · Separation and conflict detection ⚠️

| Parameter | Value | Meaning | Source |
|---|---|---|---|
| Lateral separation | **600 m** | Minimum horizontal miss distance | ⚠️ `[PARAM]` |
| Vertical separation | **137 m** | Minimum vertical miss distance | ✅ RTCA DO-365 terminal DWC (450 ft) |
| Look-ahead | 180 s | How far ahead closest-point-of-approach is projected | ⬜ |
| Tactical horizon | 60 s | Act on a conflict only inside this time-to-CPA | 🔶 tuned |
| Corridor offset | 500 m right of centreline | Keep-right lane; opposing flows end up ~1,000 m apart | 🔶 |

**There is no FAA-set UAM separation minimum.** The ConOps is deliberately
performance-based, and the closest real analogue — helicopter operations — has **no
fixed numeric minimum** (see-and-avoid plus published route structure). Our values are
therefore *bracketed* by adjacent standards, not derived from one:

| Reference regime | Lateral | Vertical | Source |
|---|---|---|---|
| Airline en-route (radar) | 5 NM (9.3 km) | 1,000 ft (305 m) | FAA JO 7110.65 |
| Airline terminal (radar) | 3 NM (5.6 km) | 1,000 ft | FAA JO 7110.65 |
| Helicopters | *no numeric minimum* | — | 14 CFR 91.111/91.113 |
| UAS DAA well clear (en route) | 4,000 ft (1,219 m) | 450 ft (137 m) | RTCA DO-365 |
| UAS DAA well clear (terminal) | ~1,500 ft (457 m) | 450 ft | RTCA SC-228 |
| NMAC | 500 ft (152 m) | 100 ft | FAA |
| **This model** | **600 m** ⚠️ | **137 m** | ⚠️ / ✅ |

Support for the lateral value: Humphrey et al. (DASC 2025) space their NYC UAM tracks
**~2,000 ft ≈ 610 m** apart — within 2% of our 600 m.

### Why this one matters more than the others

Swept from 300 m to 1,219 m, **served traffic does not move at all** (TN 80±5%,
NYC 90±4%) while measured separation violations rise **7× (TN)** and **5.9× (NYC)**.

Measured: across 150-1852 m lateral the conflict count moves 10x on Tennessee
and 60x on New York while completion moves under half a point
(`research/sweeps/separation_sweep.py`).

At these densities the separation minimum is a **safety-accounting choice, not a
capacity constraint**. Any conflict rate produced by this simulator is dominated by
the bubble it was measured against, so **quote the minimum alongside the rate, or
publish the curve.**

### Vertical geometry must stay consistent
Cruise levels may never sit closer than the vertical minimum, or aircraft correctly
flying adjacent assigned levels are in permanent conflict. `SimParams.fl_band_m`
derives a consistent `(n_fl, fl_step_m)` from the usable band; `NetworkSim` warns if
they are set inconsistently by hand. With a 375 m band: 137 m → 3 levels, 91 m → 5.

---

## 2 · Vertical structure and operating altitude

| Parameter | Value | Meaning | Source |
|---|---|---|---|
| Flight levels | base 450 m, step **137 m**, **3 levels** | Cruise layers; step equals the vertical minimum | 🔶 derived |
| Level assignment | hemispheric + least-loaded | Eastbound even / westbound odd, then least-busy level | ✅ analogue: 14 CFR 91.159 |
| Field elevation | 250 m MSL | Representative TN terrain (real vertiports 165–486 m) | 🔶 |
| Operating cruise | 600 m AGL (≈2,789 ft MSL) | Altitude the power model is evaluated at | ✅ FAA UAM ConOps; Uber Elevate |
| Transition altitude | 75 m AGL | Rotor-borne below, wing-borne above | ⬜ |
| Holding | **300 m base, 137 m layers (1 level fits)** | Layered holding stack; level 0 lands next. Spacing equals the vertical minimum — 90 m layers under a 137 m minimum put holders in adjacent levels permanently in conflict. | 🔶 verified |
| Holding cost basis | wing-borne loiter, not hover | Priced at minimum-power speed (92 kW) rather than hover (550 kW, 6x higher). Hover applies only in the last seconds over the pad. | 🔶 |
| Arrival ordering | **least remaining endurance first** | Which converging arrival lands next. See §5. | 🔶 |

**Sensitivity:** the usable band is a first-order driver of service. On the TN network,
a 137 m band (2 levels) serves **63±7%** while a 411 m band (4 levels) serves
**94±3%**. Vertical room is not a detail — it is an airspace-design input.

---

## 3 · Vertiport operations

Two parameter sets are in use. The **SciTech paper uses only the right-hand
column** (`tn_vhatt`, `tn_vhatt_routed`); the left-hand column is the code
default (`vertiport.OpsParams`) inherited by the legacy `tn` and `nyc`
networks. Corrected 2026-12-01: this table used to show only the left-hand
column, with a 400 kW charger that the code never used (it is 300 kW).

| Parameter | Code default (`tn`, `nyc`) | Paper networks (`tn_vhatt*`) | Meaning | Source |
|---|---|---|---|---|
| FATOs | 1 | **2** | Arrivals and departures share them (dual server) | default: Preis & Hornung 2022; paper: Chen et al. ICNS 2024 |
| FATO occupancy | 45 s + 60 s separation per movement | **150 s slot** per movement (lifecycle below) | How long a movement holds a FATO | paper: Chen et al. ICNS 2024 |
| Gates | 4 | **8** | Parking stands | paper: ours (reference has 17) |
| Chargers | 3 (fewer than gates) | **8 (one per gate)** | Charging never queues separately in the paper networks | paper: ours |
| Charger power | 300 kW | 300 kW | | ✅ |
| TLOFs | not modelled | not modelled (6 declared, read nowhere) | 480 movements/h at 45 s, never binding against 48 for the FATOs | — |
| Charge + board | parallel | parallel | Gate time is the longer of the two, not the sum | ✅ Preis & Hornung 2022 |
| Taxi; deboard; board | 25 s; 30 s/pax; 45 s/pax | same | | Preis-derived |
| Pre-flight idle | 90 s | same | | ⬜ |
| Movement spacing | derived | 27.4 s | Time for a departure to clear both separation minima | derived |

Per-vertiport overrides (FATOs, gates, chargers, SISO, staging) live in the network
YAML. Defaults are a `[PARAM]` from the literature, **not surveyed infrastructure** —
the one exception is NYC's DTM, which uses real figures from Humphrey et al. Table II.

### FATO reservation lifecycle (`NetworkSim._reserve_fato`, since 2026-11-30)

Each FATO keeps a list of reservations: owner flight, kind, start, end. The pad
is free once its latest reservation has ended. `fato_slot_s` is 150 s in the
Tennessee networks.

| Rule | Movement | Reservation |
|---|---|---|
| R1 | Departure | Released only onto a free pad. Holds it for [takeoff, takeoff + slot]; the slot is the **whole** departure occupancy. |
| R2 | Ordinary arrival | Cleared onto final only when a pad is free (`can_land`). Holds that pad from approach start with an **open end**, however long the approach takes; no approach-time estimate is used. |
| R3 | Touchdown | Closes the arrival's **own** reservation at touchdown + slot; for an arrival the slot is the occupancy **after** touchdown. Total arrival occupancy = approach time + slot. Touchdown never reads or writes another reservation. |
| R4 | Priority arrival (reserve reached en route, or holding exhausted) | Skips `can_land` and is **not delayed** for a pad. Takes the pad that frees earliest; if it is still reserved, the reservations overlap and the overlap is counted (`n_fato_priority_overlap`). |
| R5 | Aircraft removed on approach (battery floor) | Releases its reservation at removal. |

Leaving a gate at the end of a turnaround is **not** a pad movement and books
nothing.

Invariants, tested in `tests/test_fato_accounting.py`: reservations on one pad
never overlap unless one is a priority arrival (`n_fato_ordinary_overlap` = 0);
a reservation is changed only by the flight that holds it; every overlap is a
counted priority arrival.

**Priority arrivals are a model assumption.** An aircraft that reaches its
reserve, en route near its destination or in the holding stack, is cleared
straight in: no hold, no approach spacing check, no wait for a pad. It lands at
its requested destination and counts as **served**, flagged
`reserve_priority` when the reserve was reached en route. Overlaps under R4
measure how often that clearance would have needed a pad that was in use.
State this in the paper's framework and limitations.

### Leg-energy planning (since 2026-11-30)

Schedulability and departure charge use the **measured unimpeded leg energy**
when the network has a table (`src/ramsim/data/leg_energy/<network>.json`,
built by `research/sweeps/build_leg_energy.py`): one aircraft flies each
ordered pair alone through `NetworkSim`, and the SoC it spends from departure
to touchdown is recorded. A pair is schedulable when reserve + that energy
<= 90% SoC; departure SoC = max(N(0.90, 0.04) draw, reserve + energy + 0.05).
Networks without a table fall back to `leg_soc_needed` (climb to 450 m,
cruise, descent), which under-planned flown energy by 9-15 points of SoC on
Tennessee. Rebuild the tables whenever the vehicle, the network file or the
flight procedures change.

### Served (since 2026-11-30)

A demand flight is **served** when it lands at its originally requested
destination (`landed_at == requested_dest`), whatever its handling.
`recovered_alt` means it landed at a different vertiport. Before this date, a
flight that reached its reserve en route and landed at its own destination was
reported as `recovered_alt`, outside served and outside arrival-reserve
statistics.

---

## 4 · Energy and reserve

| Parameter | Value | Meaning | Source |
|---|---|---|---|
| Battery model | Rint equivalent circuit | Losses rise with the square of power demand | ✅ Plett 2015 |
| Open-circuit voltage | `800·(0.94 + 0.14·e)` V | Falls ~14% full→empty | 🔶 linear form; ⚠️ coefficients not traced |
| Usable fraction | 0.85 | Depth of discharge | ⬜ |
| Hard floor | 0.10 SoC | Below this a flight is lost | ✅ Yang et al., *Joule* 2021 |
| Reserve rule | energy for *N* minutes of cruise | Absolute, not a % of trip | ✅ Yang et al. 2021 |
| Joby reserve | **20 min** (26% of usable) | Default vehicle | ✅ FAA Powered-Lift SFAR, Final Rule 21 Nov 2024 (89 FR 92326), docket FAA-2023-1275 — 20 min VFR |
| NASA reserve | 20 min (SoC 0.359) | The published sizing assumption | ✅ NASA-6TR |

**Reserve is the most expensive single assumption in the model.** On TN, raising it
10 → 25 min drops service **80% → 44%** — and does *not* improve safety (measured
violations rise 1.8 → 3.8). **Any capacity figure must name the reserve it assumed.**
The default moved from 10 to 20 minutes with the SFAR, which is why reach fell to
14 of 45 TN pairs direct and 10 of 45 routed.

Vehicles: calibrated **Joby S4** (2,403 kg MTOW, 198 kWh pack / 168.3 kWh usable,
range 161.0 km at full pack and 137.5 km from 90% SoC, L/D 13.52 at the 112 kt
cruise), calibrated to the published 100-mile (161 km) operational range by tuning
`cd_scale` alone to 1.091 while holding the 35 ft span of Gonzalez & Huynh
(AIAA 2025-3637); **NASA 6TR-E** (291 kWh, 650 Wh/kg cell — futuristic) as the
physics-validation reference.

---

## 5 · Deconfliction

**Strategic** — `VertiportCapacityAwareStrategic`: a departure waits on the ground (free, still
charging) until its destination has room. `capacity_slack` 1.5 ⬜. This converts
expensive airborne holding into cheap ground delay.

**Arrival sequencing** — `SimParams.arrival_priority`, default `"endurance"`. When
several aircraft converge on one vertiport, the one with the least remaining holding
time is sequenced to land first. Remaining endurance is computed from the aircraft's
actual state of charge and the real loiter power:

    endurance = (soc - reserve) x usable_energy / loiter_power

This is the quantity Chen et al. (ICNS 2024) use as the latest-arrival constraint in
their arrival-management optimisation, where it is supplied as an input; here it is
derived from the energy model. Set `arrival_priority="fifo"` for the previous
behaviour, which orders by top of descent and ignores state of charge.

Measured, 6 seeds, hub-biased demand at 120 flights/h into a two-gate vertiport with
an 18-minute reserve:

| ordering | diversions to alternate | worst in-flight SoC | served |
|---|---|---|---|
| `fifo` | 24 | 28.8% | 55.0% |
| `endurance` | **7** | 29.4% | 56.4% |

Same traffic and same capacity; only the landing order differs.

The effect is scenario-dependent, and worth stating carefully rather than as a single
claim. **Energy-caused diversions were zero in every configuration tested that had
strategic metering enabled** — the meter holds departures on the ground until the
destination has room, so aircraft rarely reach a thin-margin hold. But ordering still
changes behaviour when metering is on, because the stack order sets which altitude
each arrival holds at and for how long. On the regression scenario (metering on, both
networks) switching from `fifo` to `endurance` gave:

| | mean hold | tactical resolutions | measured intrusions | served |
|---|---|---|---|---|
| NYC | 264 s → **211 s** | 120 → **58** | 4 → **3** | unchanged |
| TN | 28.9 s → 22.5 s | 14 → **0** | 0 → 0 | 58 → 57 |

So it is not inert under metering: less holding and markedly less tactical work, at
the cost of one flight on TN. Its clearest safety benefit, however, appears when the
meter is absent or wrong about capacity — the table above it. Read it as a safety net
that also happens to reduce terminal churn, and note that the size of both effects
depends on the scenario.

**Tactical** — `BlueSkyMVP`: Modified Voltage Potential as BlueSky implements it — a
repulsive velocity vector giving **both heading and speed**, cooperative (both aircraft
manoeuvre, `coop` 0.5). Saturates rather than refusing when a turn is unflyable.
Contributions from every simultaneous intruder are **summed before acting**, as
BlueSky does; at current densities this changes nothing (simultaneous conflicts are
17 of 613 aircraft-steps on NYC, zero on TN) but it removes a case where an aircraft
between two intruders answered only one of them.

**Untuned.** `coop` (0.5) and `resofach` (1.05) have never been swept. The earlier
MVP tuning searched `gain`/`buffer_m`/`tactical_horizon_s` on the *reduced* lateral
resolver; `BlueSkyMVP` hardcodes `gain=1.0, buffer_m=0.0`, so those results do not
transfer to it. `resolve_cooldown_s` (8 s) and `resume_holdoff_s` (20 s) are also
untuned.
A vertical channel exists but is **off by default**: measured, it did not pay for its
energy at the current 3-level structure.

Every resolution passes two gates: **kinematic** (is the manoeuvre reachable in the
time available?) and **energy** (can the aircraft afford it *and* still finish the leg
above its reserve?). The second is what makes this simulator different from an
airspace-only planner, and unresolved conflicts are attributed to one or the other.

---

## 6 · Reading the safety numbers

| metric | what it counts |
|---|---|
| **`n_intrusions`** | **distinct aircraft pairs that were actually closer than the minima — this is the safety metric** |
| `n_los` | occasions the resolver *failed to command a manoeuvre* — not a safety metric |
| `n_los_pairs` | `n_los` de-duplicated by pair (needed to compare cooperative vs single-ship resolvers) |
| `n_los_energy` / `n_los_kinematic` | why a conflict went unresolved: unaffordable vs unreachable |
| `n_divert_energy` | diversions attributed to energy. Note this stays **zero** in most configurations even when energy pressure is real: an aircraft that cannot wait is usually sent to an alternate first, and appears under `n_diverted` with reason `diverted to alternate`. Check both. |

`n_intrusions` and `n_los` differ by **2–4×** and move independently: a commanded
manoeuvre can still prove insufficient. A change that makes the resolver refuse less
drives `n_los` toward zero while intrusions barely move.

---

## 7 · What the model does not include

- **Navigation error and departure jitter are not modelled.** Wind now is: a
  Weibull/von Mises realisation with a 1/7-power shear profile and
  Ornstein–Uhlenbeck gusts, resolved per flight through the wind triangle
  (`src/ramsim/wind.py`). It is **off by default**, because a filed schedule is
  deterministic and the wind is a *realisation* to be swept, not a seed to be
  fixed — see `--wind-seed`. With it on, capacity figures become a
  distribution; with it off they are hard numbers.
- **Vehicle model caveats** — validated against NASA 6TR-E at D/q +0.2%, best-range
  speed +1.1%, block time −2.3%, and 32/32 physics checks. But **maximum speed is
  overpredicted by 15.6%** and **mission energy is 13% optimistic** against NASA's
  published burn. The first bounds how far the speed channel of the tactical
  resolver can be trusted; the second makes every energy margin generous.
- **No mixed fleets** — one vehicle type per run.
- **Tactical resolution is horizontal** by default.
- **No pack redundancy** — the Joby's four packs are modelled as one usable total.
- **Demand is synthetic** in all sweeps; the example schedules in `examples/` are the only external input.

---

## References

**Vehicle / energy** — Jeong et al., NASA NTRS 20240008060 (2024); Yang et al.,
*Joule* 5(7), 2021; Plett, *Battery Management Systems* (2015).

**Vertiport operations** — Preis & Hornung, *Electronics* 11(7), 2022; FAA Engineering
Brief 105A (2024); FAA AC 150/5390-2C.

**Airspace / separation** — FAA UAM ConOps v2.0 (2023); FAA Order JO 7110.65;
RTCA DO-365 / SC-228; 14 CFR 91.111, 91.113, 91.159.

**Deconfliction — tactical** — Eby (1994), MVP; Hoekstra et al., BlueSky;
Muñoz, Narkawicz, Hagen, Upchurch, Dutle, Consiglio & Chamberlain, *DAIDALUS:
Detect and Avoid Alerting Logic for Unmanned Systems*, IEEE/AIAA DASC 34, 2015
(reference implementation of RTCA DO-365; open source at github.com/nasa/daidalus);
RTCA SC-228, *MOPS for Detect and Avoid (DAA) Systems*, DO-365C, 2022;
14 CFR 91.113 and ICAO Doc 4444 (PANS-ATM, 16th ed., 2016) — right-of-way rules.

**Deconfliction — strategic** — Guerreiro, Hagen, Maddalon & Butler, *Analysis of
Strategic Conflict Management Approaches as Applied to Simulated UAM Operations*,
NASA/TM–20220017551, 2023 — **the taxonomy this simulator's strategic layer is
positioned against** (no SCM / resource scheduling RS / flow rates FR / area-based
flow rates AR / 4-D conflict detection and resolution CR); Guerreiro, Butler,
Maddalon & Hagen, *Mission Planner Algorithm for Urban Air Mobility*, AIAA Aviation
2019; Humphrey, Muñoz, Consiglio, Hagen, Chamberlain, Feliú & Jessop, *Combining
Strategic and Tactical Conflict Management in Urban Air Mobility Environments*,
IEEE/AIAA DASC, 2026 (draft) — SCM1/SCM2, described there as "a minor variation of
the resource scheduling approach" of TM–20220017551;
Chen et al., *Integrated Arrival and Departure Management*, ICNS 2024;
Vranas, Bertsimas & Odoni, *Oper. Res.* (1992) — ground holding.
