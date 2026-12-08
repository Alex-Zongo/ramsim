# Terminal procedure (branch `terminal-procedures`, 2026-12-04; paper default 2026-12-05)

**Status (2026-12-07).** The procedure is the SciTech paper's default model,
run with the 450 Wh/kg battery scenario (`RAMSIM_BATTERY_SCALE=1.5625`), the
earth-axis force balance and the reserve of 20 min of cruise above the 10%
floor, and the RZR–VXV structured variant (`RAMSIM_NET_STR=tn_vhatt_routed_vxv`):
`research/sweeps/run_scenario_seeds10.sh` → `research/sweeps/out/scenario_seeds10_2026-12-07/`,
figures `docs/proc_fix/`, paired summary `research/sweeps/out/scenario_seeds10_2026-12-07/tradeoff.md`.
The result tables further down this file record the design iterations of
2026-12-04/05 (earlier model and battery); the paper's numbers are in the
2026-12-07 study. Added that day:
departures whose course is blocked by their own vertiport's pattern turn back
behind the pad (`SimParams.dep_behind_m`) instead of flying out until clear of
the holding levels. Since 2026-12-06 the procedure is the simulator's default
(`RAMSIM_TERMINAL_PROC=0` selects the simplified reference; the New York networks
keep it off because their vertiports are too close for the pattern geometry),
and the golden tests pin it. Live view: `research/viewer/tigar/` draws the
procedure (final, IAF, pattern, live slots, gates, exit window) and opens on
the paper configuration.

The paper's runs have no terminal procedure: arrivals fly straight to the pad
from wherever they are, hold over the vertiport, and holding and approaching
aircraft are exempt from tactical resolution. This branch adds one behind
`SimParams.terminal_procedure` (default **off**; the paper baseline is
unchanged: golden KPIs pass).

Animated, from the simulation's own traffic: artifact "Terminal procedure,
animated" (`research/docs/terminal_procedure_anim/`, recorded by
`research/figures/make_procedure_animation.py`).

## Version 2: slotted holding pattern (current)

Why version 1 was replaced. Its "stack" had one level:
`hold_stack_capacity` fits (450 - 300 - 137) // 137 + 1 = 1 level under the
450 m cruise base, so every holder flew one 300 m racetrack, exempt from the
tactical layer and spaced by nothing (up to 10 at one vertiport under CD-RBS).
Arrivals joined at one fix whatever their direction, and a cleared holder left
from wherever it was, turning back mid-pattern toward the IAF.

All in `src/ramsim/network_sim.py`, active only with the flag on.

| Element | Rule |
|---|---|
| IAF and final | One IAF per vertiport, 4 km out on the circular-mean bearing to the other vertiports; one final approach course inbound (unchanged). |
| Pattern | One racetrack per vertiport beside final (inbound leg 900 m off the final course) and beyond the IAF (exit end 1.5 km past it); 1.2 km legs, 1.2 km turns (11 deg bank at 94 kt), lap 9.94 km / 3.4 min (`_carousel`, `_cpose`). |
| Slots | 11 slots per level move round the pattern at holding speed, 904 m apart (1.5 lateral minima). A holder sits in a slot and moves with it, so holders on one level are separated by construction (`_slot_s`). |
| Stack | Level 0 at 300 m; level 1 at 437 m is overflow, used only when no 300 m slot can be met. A level-1 holder steps down into the slot below once it is free, never over the exit window or in the 900 m after it. Only arrivals at or above 300 m are offered level 1. |
| Terminal arrival | 16 km out (and only once clear of its own origin's departure area) an arrival leaves its route, is given a free slot and a gate, and flies round the protected area (pattern + 700 m) to the gate's pre-point, then 2.4 km in line with the leg to the gate (`_term_route`, `_assign_slot`, `_propagate_terminal`). |
| Gates by direction | A: start of the inbound leg, for arrivals from the network side or across final (crossing final beyond the pattern). O: start of the outbound leg, for arrivals from behind the pad or abeam (crossing final between pad and IAF, at or above 300 m, over approaches at 160 m and departures under 163 m). Shortest legal route wins. |
| Metering | Speed only, 1.2 x stall to descent speed, planned inside that range (x1.1, x0.9); arrive at the pre-point at holding speed, fly the join leg in step with the slot (+-15%). Descend late (reach 300 m at the pre-point). Joiners at one gate one slot apart in time, two if they converge on the pre-point from more than 90 deg apart. A slot no longer reachable after a manoeuvre is released and re-planned. Measured miss at the gate: at most 33 m. |
| Tactical layer | Holding and approach aircraft, and joiners on their join leg or within 3 km of the pre-point, are procedure-separated: not manoeuvred against each other; other traffic gives way to them. Joiners further out are ordinary traffic. |
| Exit | A cleared holder on level 0 leaves only from the inbound leg (the exit window), which points at the pad: a 13-30 deg turn toward the IAF, descending 300 -> 160 m. Otherwise it flies on round. |
| Approach spacing | Time-based (`_approach_spacing_ok`): at most n_fato on the approach, every aircraft ahead down before this one is within 1.1 lateral minima of the pad, no departure still within 1.5 km when it gets there. |
| Departures | Perpendicular to final on the side without the pattern (`_dep_course`); after 1.2 km, on course (direct to the route's next point) once that course clears the pattern and final, or once one vertical minimum above the highest occupied holding level; under 163 m to 4 km regardless. Lift-off only if out of 1.5 km before any approaching aircraft gets that close (time-based interlock in `can_depart`). |
| Priority | Reserve reached in the pattern (level 0): next to land (closes releases and departures at that vertiport), leaves at its next pass of the exit window with a FATO free; never double-books a FATO; lost at the battery floor. |
| Planning | Leg-energy tables measured with the procedure (`<net>_proc.json`), selected automatically whenever the procedure is flown. |

### Design iterations measured on the way (seeds 5-7, `procedure_probe.py`, `procedure_los_detail.py`)

- Short legs (MQY-MBT-M54 are 20-35 km apart) entered the destination's procedure at their own origin and flew at 300 m over its departures: entry now requires clearing the origin's departure area.
- "Destination behind us" triggered arrival right after take-off: arrival now requires the 16 km radius.
- On structured routes a flight that used its planned distance outside the radius fell into the baseline's straight-in approach, flying to the IAF from 20 km out through another vertiport's final: removed under the procedure.
- In-trail pairs on final (leader in its vertical descent, follower 500 m out) and departure/arrival at the pad: distance-based spacing replaced by time-based spacing and interlock.
- Exit at a single point cost a full lap (5 min, ~5 points of SoC) whenever a clearance was missed: exit window = the whole inbound leg.
- Joiners descending to 300 m at 16 km crossed other traffic at the holding level: late descent.
- Blanket tactical exemption for joiners left joiners bound for different gates unprotected from each other: exemption limited to the last 3 km and the join leg.
- Gate-spacing conflicts pushed a slot a whole lap, so the joiner arrived a lap early (misses up to 1.7 km): conflicting slots are skipped instead; unreachable slots re-planned.
- Departures on the reciprocal of final, then perpendicular until clear of the pattern, cost 7.4 km per leg (the IAF faces the network, so most turned back): perpendicular departure from the pad, direct-to on course, over the top allowed.
- Baseline pattern size (2.4 km legs, 1.6 km turns) made arrivals from behind fly 3.4 min of pattern: procedure pattern 1.2 km x 1.2 km.
- Metering from 24 km instead of 16 km widened the speed window but put more joiners in the procedure for longer and raised energy: reverted.

### Results, seeds 5-7, 130/h (paper baseline -> v2; means)

`research/sweeps/out/terminal_proc_v2_2026-12-04/` (`procedure_probe_s567.csv` baseline rows, `procedure_probe_s567_v2.csv`).

| | P2P SDR | P2P IER | P2P CD-RBS | Str. SDR | Str. IER | Str. CD-RBS |
|---|---|---|---|---|---|---|
| Served [%] | 49.3 -> 50.8 | 50.2 -> 50.7 | 89.5 -> 71.6 | 55.7 -> 51.4 | 55.8 -> 51.3 | 73.8 -> 70.0 |
| LoS per run | 54.3 -> 4.0 | 56.3 -> 5.0 | 172.3 -> 13.7 | 97.0 -> 4.7 | 102.0 -> 6.7 | 168.3 -> 18.3 |
| LoS within 600 m | 50.7 -> 0 | 51.3 -> 0 | 129.3 -> 0 | 81.7 -> 0 | 84.7 -> 0.3 | 123.0 -> 0 |
| Holding [min/flight] | 0.1 -> 0.9 | 0.1 -> 1.0 | 1.8 -> 3.4 | 0.5 -> 1.0 | 0.5 -> 1.1 | 2.0 -> 3.4 |
| Arrivals below reserve [%] | 0.0 -> 3.2 | 0.0 -> 3.3 | 3.1 -> 11.0 | 0.0 -> 3.0 | 0.1 -> 4.1 | 2.7 -> 10.6 |
| FATO double-bookings | 0 -> 0 | 0 -> 0 | 12.3 -> 0 | 0 -> 0 | 0 -> 0 | 10.3 -> 0 |
| Landings, every gate taken | 0 -> 0 | 0 -> 0.7 | 3.7 -> 6.0 | 0 -> 0 | 0 -> 0.3 | 2.0 -> 5.3 |

No loss of separation between two aircraft flying the procedure (holding,
joining in the last 3 km, leaving, final). The remainder is en-route geometry:
arrivals crossing departures or through-traffic at cruise levels, and in-trail
pairs on one route where the scheduler's speed control slows the leader.

Energy (single aircraft, every ordered pair, against the baseline): +4.7
points of SoC per leg on average; gate A +3.7, gate O (from behind, must pass
the pad and turn) +6.4. Point-to-point loses 7 long pairs (121-134 km: 0A9-GKT,
GKT-0A9, DKX-RZR, RZR-DKX, RZR-THA, THA-RZR, TRI-GKT), 28 -> 21 schedulable;
structured loses M54-THA (20 -> 19).

## Ten-seed study with the procedure (2026-12-04)

Every Section V experiment re-run with the procedure on, seeds 5-14:
`research/sweeps/run_proc_seeds10.sh` -> `research/sweeps/out/proc_seeds10_2026-12-04/`
(nothing in `docs/` written; T3 at `tab_t3_scheduler_risk_proc.tex`, figure data in
`tikz/`). Step 0 re-ran the baseline strategic comparison into `baseline/`: it
reproduces `seeds10_checkfix_2026-12-03/scheduler_risk.csv` exactly and adds the
4 km column. LoS "near a vertiport" is now within 4 km (the IAF), not 600 m.

Strategic comparison, 130/h, baseline -> procedure (mean, 10 seeds):

| | P2P SDR | P2P IER | P2P CD-RBS | Str. SDR | Str. IER | Str. CD-RBS |
|---|---|---|---|---|---|---|
| Served [%] | 50.0 -> 51.5 | 50.5 -> 51.8 | 92.7 -> 73.0 | 55.1 -> 52.5 | 55.5 -> 52.6 | 77.9 -> 71.0 |
| LoS per run | 52.4 -> 4.2 | 55.9 -> 4.2 | 185.9 -> 14.7 | 87.8 -> 4.8 | 87.1 -> 4.9 | 157.1 -> 15.8 |
| LoS within 4 km | 51.6 -> 0.1 | 55.1 -> 0 | 170.8 -> 0.1 | 81.8 -> 0.2 | 82.7 -> 0.3 | 143.2 -> 1.1 |
| LoS beyond 4 km | 0.8 -> 4.1 | 0.8 -> 4.2 | 15.1 -> 14.6 | 6.0 -> 4.6 | 4.4 -> 4.6 | 13.9 -> 14.7 |
| Holding [min/flight] | 0.1 -> 0.9 | 0.1 -> 1.0 | 2.1 -> 3.4 | 0.4 -> 1.1 | 0.4 -> 1.2 | 2.1 -> 3.6 |
| Arrivals below reserve [%] | 0 -> 2.8 | 0 -> 3.1 | 3.8 -> 9.7 | 0 -> 4.0 | 0.1 -> 3.7 | 2.7 -> 12.0 |
| Holds run to reserve | 0 -> 6.4 | 0 -> 6.7 | 18.9 -> 42.6 | 0 -> 7.7 | 0.2 -> 8.3 | 9.7 -> 58.4 |
| Priority FATO overlaps | 0 -> 0 | 0 -> 0 | 17.5 -> 0 | 0 -> 0 | 0.2 -> 0 | 8.9 -> 0 |

Other experiments:
- Demand sweep (CD-RBS): peak throughput falls, P2P 125 -> 96 flights/h and
  structured 101 -> 92, and throughput drops past 130/h (P2P 84 at 180/h). One
  final approach course flown in trail is the binding constraint. Holding at
  12/h is ~1 min/flight: the pattern segment between gate and exit is counted
  as holding.
- Departure rules (T4): TLOF departures raise CD-RBS throughput by 5 points and
  cut holds run to reserve (43 -> 24 P2P), but double LoS (15 -> 34 P2P);
  shorter FATO slots behave the same way, more mildly.
- Ablation: under the procedure the endurance-sequencing arm is empty
  (`blind_seq` = `aware`, `blind` = `blind_tac` to the digit), because release
  follows the physical slot order and `arrival_priority` is never read. The
  energy-aware gate alone moves little. Section V.F needs reframing if the
  procedure is the default (energy-aware ordering = future arrival manager).
- Fix made for this study: `TlofNetworkSim.can_land` passes `d_from` through
  (it crashed under the procedure; baseline unaffected).

## Tactical layer with the procedure: MVP horizon sweep (2026-12-04)

`research/sweeps/mvp_horizon_sweep.py`, out: `research/sweeps/out/mvp_horizon_2026-12-04/`.
The paper's MVP (`ref`) detects 180 s ahead and acts at t_CPA <= 60 s, on the
first detection, re-solving every 8 s. The advisory variant (`H<h>_m<m>`)
detects and acts over the same horizon h, acts on a conflict confirmed twice,
inflates the lateral zone by m, and holds one advisory per encounter.

3 seeds (5-7), h in {60, 120, 180, 300} x m in {1.0, 1.1, 1.2}: margins above
1.0 raise both LoS and resolutions everywhere (bigger manoeuvres make new
encounters); horizon effects within noise. 10 seeds (5-14), procedure on,
LoS per run (resolutions, saturated resolutions):

| | P2P SDR | P2P CD-RBS | Str. SDR | Str. CD-RBS |
|---|---|---|---|---|
| Paper MVP (180/60 s) | 4.2 (132, 10) | 14.7 (325, 41) | 4.8 (184, 2) | 15.8 (573, 18) |
| Advisory 120 s | 4.5 (209, 3) | 11.7 (388, 5) | 7.8 (231, 3) | 26.8 (699, 25) |
| Advisory 180 s | 3.7 (281, 2) | 13.6 (543, 12) | 6.9 (280, 3) | 26.8 (973, 23) |

Paired against the paper's MVP, seed by seed: advisory 120 s is better on
P2P CD-RBS (-3.0 +- 1.1, 7 of 10 seeds) and worse on structured (SDR +3.0,
8 of 10; CD-RBS +11.0, 9 of 10); advisory 180 s worse on structured CD-RBS in
10 of 10 seeds. Served, energy, holding and arrivals below reserve unchanged
(manoeuvre energy 0.01-0.05% of total).

**Recommendation (pending Alex): keep the paper's MVP** (detect 180 s, act inside 60 s). The
advisory variant removes most saturated (unflyable) commands on P2P but
loses on structured routes. Untested reading: a held advisory, predicted on
constant velocity, outlives the route's turns and in-trail streams on one
airway, so it leads aircraft into the next encounter.

## Future work: strategic arrival manager (decided 2026-12-04, not built)

Kept out of the SciTech paper on purpose; stated there as future work.

- **What.** A strategic layer aimed at where conflicts are (the terminal),
  replacing IER's crossing metering (IER is reported as a variant: metering
  crossings adds nothing on these networks, P2P has no relevant crossings
  among feasible pairs, structured has ~12 merges). It assigns each arrival
  its holding slot / gate time at scheduling, so the procedure's slots are
  planned rather than found 16 km out.
- **Energy-aware landing order.** Order releases from the pattern by energy
  left (`hold_left_s`, minutes of holding to the reserve) instead of first
  come.
  - Benefit: fewer arrivals reach the reserve under CD-RBS (10-11% today);
    acts before the reactive priority rule has to; the data is already there.
  - Caveats: release is physical (exit window = inbound leg), so reordering
    costs the passed-over aircraft a lap (3.4 min) unless the rule looks one
    lap ahead; needs an age cap against starvation; shifts the reserve
    metrics the paper reports; diverges from slots planned strategically
    unless the arrival manager owns both.
  - For the paper: first come, first served, plus the priority rule at the
    reserve.

## Version 1 (superseded, kept for the record)

IAF and final as above; one racetrack outbound of the IAF offset 1.5 lateral
minima, entered at one holding fix; a cleared holder descended in the pattern
to 160 m and flew direct to the IAF from wherever it was; departures on the
reciprocal to 1.2 km, then within 90 deg of it, under 163 m to 4 km;
distance-based approach spacing and pad interlock. Ten seeds:
`research/sweeps/out/terminal_proc_2026-12-04/`. LoS per run (base -> v1):
52.4 -> 12.7, 55.9 -> 13.6, 185.9 -> 134.9 (P2P SDR/IER/CD-RBS); 87.8 -> 39.7,
87.1 -> 43.7, 157.1 -> 80.8 (structured); arrivals below reserve 1.4-11.2%.
Planning tables of v1: `terminal_proc_v2_2026-12-04/leg_energy_*_proc_v1.json`.

## Reproduce

```
RAMSIM_TERMINAL_PROC=1 uv run python research/sweeps/build_leg_energy.py --jobs 10
uv run python research/sweeps/procedure_probe.py --seeds 5 6 7 --jobs 10 --base \
  --out research/sweeps/out/terminal_proc_v2_2026-12-04/procedure_probe_s567.csv
RAMSIM_TERMINAL_PROC=1 uv run python research/sweeps/procedure_los_detail.py direct rbs 5
uv run python research/figures/make_procedure_animation.py
uv run pytest tests/test_terminal_procedure.py
```
