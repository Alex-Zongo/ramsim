# Operating altitude, holding, flight levels and separation — the evidence

Written so that altitude, holding and separation assumptions are explicit and
shared by every study that uses the simulator. It states what the reference work actually does, what
we currently do, where the two differ, and what is defensible.

---

## 1. Is helicopter-level operation defensible?

**Yes, and it is what the reference work does.** Two independent supports:

**Humphrey, Muñoz, Consiglio, Hagen, Chamberlain, Feliú & Jessop** (IEEE/AIAA DASC
2026), simulating UAM in the New York Class B — the paper our deconfliction work
is built against — states that their uni-directional tracks are

> "laterally separated by approximately 2000 feet and flown at a **nominal cruise
> altitude of 900 feet MSL**. This spacing was partly motivated by the current
> DO-365 WCV for terminal areas, which specifies a horizontal separation of 1500
> feet. The routes **incorporate existing defined helicopter routes**, augmented
> by new routing informed by observed traffic patterns…"

**FAA UAM ConOps v2.0** takes the same line for initial integration: the UAM
ecosystem is to use current infrastructure — helicopter routes, helipads, ATC
services — where practicable, with UAM operating below 5,000 ft. The ConOps also
records altitude as a difficulty: corridor altitudes came out lower than targeted,
and a single corridor may contain varying altitudes.

**How strong is this?** It is **referenced, not validated.** Humphrey et al. is a
fast-time simulation study reporting preliminary results; the 900 ft is an
engineering choice motivated by existing helicopter routes and the DO-365 well-clear
volume, not a certified or flight-validated altitude. Treat it as the best
available reference assumption and say so.

## 2. The structural difference that matters

The reference concept and ours separate traffic in **different dimensions**.

| | Humphrey et al. (DASC 2026) | This simulator (current default) |
|---|---|---|
| Cruise altitude | **one**, 900 ft MSL | **three** levels, 1476 / 1926 / 2375 ft AGL |
| Separation structure | **lateral** — uni-directional tracks ~2000 ft apart | **vertical** — hemispheric rule, 450 ft between levels |
| Route basis | existing helicopter routes | direct point-to-point |
| Intersections | four defined crossing/merge sets | none (no track system) |

This is the single biggest difference between our setup and theirs, and it
explains two of our results that otherwise look odd:

- `MeteringFixCapacityAwareStrategic` (our SCM2 analogue) measured **no benefit** — our
  networks have no persistent intersections to meter, because they have no track
  system;
- our conflicts are **~100% within 8 km of a vertiport** — we have no laterally
  separated corridors en route, so aircraft converge on the same direct lines.

## 3. Our separation standards — these do line up

| | ours | DO-365B terminal WCV | Humphrey et al. |
|---|---|---|---|
| Lateral | 600 m = **1969 ft** | 1500 ft | 2000 ft track spacing |
| Vertical | 137 m = **449 ft** | **450 ft** | 450 ft (also tested 300 ft) |

Our vertical minimum is DO-365B's terminal value essentially exactly. Our lateral
is more conservative than DO-365B and almost identical to the reference track
spacing. **Nothing here needs changing**, and this is the part to state with
confidence across teams.

Note Humphrey et al. also evaluate a deliberately less conservative **800 × 300 ft**
WCV to reduce nuisance alerts, and report that the larger volume gives more alerts
and a higher nuisance ratio but a larger minimum closest approach. That is the same
trade our separation sensitivity shows.

## 4. Where our altitudes sit, and the problem with them

| | ours | |
|---|---|---|
| Holding stack base | 300 m = **984 ft** | ≈ where the reference *cruises* |
| Cruise levels | 450–724 m = **1476–2375 ft** | above the NYC rotorcraft band |

The NYC Special Flight Rules Area puts sightseeing helicopters below 1,000 ft,
transiting traffic 1,000–1,300 ft, and anything higher under ATC in the overlying
Class B. So our cruise levels are **not** in the helicopter band; they are in
Class B.

And the band cannot be made to fit our structure: 300–1300 ft is 305 m, which is
**2.2 × the 137 m vertical minimum**. It accommodates three cruise levels and
**zero** holding levels, because the holding stack base lands inside the cruise
band. A vertically layered structure does not fit inside the existing helicopter
band at DO-365 separation.

## 5. What to do — three coherent options

**A. Match the reference (recommended for anything compared against NASA work).**
One cruise altitude ~900 ft MSL, separation achieved **laterally** by
uni-directional tracks ~2000 ft apart, holding below. Defensible, matches Humphrey
et al. and the FAA's initial-integration posture, and makes our results directly
comparable with theirs. Costs us the hemispheric-rule vertical separation, so the
lateral corridor structure has to do real work — which means building a track
system, which we do not currently have.

**B. Keep the vertical structure, and say it is a dedicated corridor.** Our
1476–2375 ft levels are a forward-looking UAM corridor above the helicopter band,
requiring Class B integration. Internally consistent and arguably where UAM goes at
scale, but it is **not** what the reference work models, so numbers are not
directly comparable.

**C. Hybrid.** Lateral uni-directional corridors as the primary structure, with a
small number of vertical levels inside each corridor for overtaking and for
separating arrival from departure flows. Closest to how the FAA ConOps describes
corridors with varying altitudes, and the most work.

**Recommendation.** Use **A** for anything intended to sit alongside the NASA
results, and state **B** explicitly if we keep the current configuration — the one
thing not to do is present our 1476–2375 ft levels as though they were the
helicopter band. The separation minima (§3) stand either way.

## 6. For the other teams, in one line each

- **Separation**: 1969 ft lateral, 449 ft vertical. DO-365B terminal. Settled.
- **Cruise altitude**: currently 1476–2375 ft AGL; the reference uses 900 ft MSL.
  Pick per §5 and tell us which, because it changes energy by only ~1% but changes
  the airspace argument completely.
- **Holding**: 984 ft base, 449 ft layers. Only one layer fits below our cruise
  base — `tma_capacity` is currently 2 and the simulator warns about it on every
  run. Unresolved.
- **Vehicle altitude sensitivity**: cruise power varies ~1% across any of these
  bands, but **13.6%** at the 42 m/s holding speed, where the wing is stall-limited.
  Holding altitude matters more to energy than cruise altitude does.

## 6b. Where cruise altitude is read from

**Every published route states its own cruise altitude, in the network YAML.**
There is no inheritance and no implicit default for a route: New York repeats
`cruise_alt_m: 274.0` on all thirteen of its routes even though they are all
the same, because the altitude a route is flown at should be readable on the
route rather than deduced from an airspace block further up the file.
`check_structure` fails a published route that omits it.

| what | where it lives | read by |
|---|---|---|
| **per-route cruise altitude** | `routes[].cruise_alt_m` | `_leg_tiers` → vertical plan |
| level spacing and count | `airspace.fl_step_m`, `n_fl` | `fl_alt`, `assign_fl` |
| holding stack | `airspace.hold_alt_agl_m`, `hold_layer_m`, `tma_capacity` | the TMA hold |
| default for a leg with *no* route | `airspace.fl_base_m` | direct networks, diversions |

`airspace.fl_base_m` is now only the fallback for a leg flying no published
route at all — a direct network such as `tn_direct`, or a flight that has
diverted to an alternate and left the structure.

Flight levels stack on the route's altitude, so a route at 450 m yields
450/587/724 m and one at 1500 m yields 1500/1637/1774 m, with the directional
and load-balancing assignment working unchanged within each. `python -m
ramsim.networks --check` prints the altitudes and their levels per network.

**A path crossing altitudes climbs and descends between them en route.** 52 of
Tennessee's 90 pairs use routes at both altitudes. Holding one altitude for the
whole leg flew 8.1% of all network distance at an altitude its own route does
not publish, 48.6% on the worst pair. `_leg_tiers` records where each change
falls as a fraction of the path and the vertical plan steps there:

```
RZR->THA   yaml: Ocoee=450m  Plateau=1500m
           flown: 587  587  587  807 1627 1637 1637 1637 1637 1637 1377  557

CHA->MBT   yaml: Plateau=1500m  Highland=450m  Duck=450m
           flown: 620 1560 1637 1637 1637 1637 1637 1497  587  587  587  507
```

Two things about it are worth knowing before quoting it:

- It is keyed on **distance flown**, not on waypoint index. The obvious
  implementation uses `wp_i`, which is silently wrong: `_sequence_waypoint`
  only runs when `_follow_path` returns nothing, so on any flight actually
  following the published RF path `wp_i` stays at 0 and the altitude never
  changes. There is also an explicit step-**down** branch in the vertical plan,
  because the arrival descent only fires inside the top-of-descent distance
  from the destination — without it a path leaving a high route for a low one
  simply stayed high, and the profile could only ever step up.
- It **costs** energy, +0.38% on the crossing pairs that complete, and is kept
  anyway. The reason is separation: a flight inside a corridor has to be at the
  altitude the traffic in that corridor is using. The energy sign is the
  opposite of the natural guess, and the reason is §4 — the penalty for flying
  a *short leg* high is the climb, not the cruise, so once the climb is paid
  for, staying up is marginally cheaper than coming down to cruise low. "Short
  legs fly low" is about whole legs, not about segments of a leg already at
  altitude.

## 7. Does real traffic actually fly the Tennessee structure?

The TN routes are built on real VORTACs on the argument that this is where the
published airways already are. The measurement below was taken when seven were
published; BNA, GQO and HMV have since been removed, because each sits *beside*
a vertiport cluster rather than between two, so the routes out to them carried
none of the 90 O-D pairs and drew on the map as lines going nowhere. The network
now rests on HCH, VXV, SOT and SYI plus the design fix STNES. The per-fix
numbers are kept as measured, since the removed three are exactly the ones that
make the point. That is a
claim about the world, so we checked it instead of asserting it.
`research/ingest/adsb_validate.py` pulls ADS-B over the state, keeps traffic
plausibly operating in our band (300–6000 m, airborne), removes everything
within 15 km of a vertiport so terminal flows cannot flatter the result, and
measures how much of the remainder lies inside our corridors — against the
share of the bounding box those corridors cover, which is what uniform traffic
would hit by chance.

Sample: 9 one-hour windows, 15/18/21Z across 15–17 September 2026,
4.22 M position reports, 1,942 aircraft, 1.65 M en-route points after masking.

**The corridors are only slightly better than chance, and direct routing is
worse than chance.**

| structure | ±1.85 km | ±3.70 km | ±7.41 km |
|---|---|---|---|
| VOR airway structure | 1.09x | 1.11x | **1.25x** |
| direct point-to-point | 0.94x | 0.89x | **0.91x** |

So the honest statement is *not* "real traffic validates our routes". It is
that a VOR-anchored structure is consistently a little better aligned with real
traffic than straight vertiport-to-vertiport lines are, and that point-to-point
routing is actively anti-correlated with where aircraft fly. That is a reason to
prefer the structure over direct routing; it is not evidence the structure is
where a RAM operator's traffic would go. It could not be: there is essentially
no traffic between these ten fields today, which is why the project exists.

**The fixes split into two populations**, and the split is the interesting part:

| fix | concentration | reading |
|---|---|---|
| BNA Nashville | 9.04x | terminal VORTAC at a Class B field |
| VXV Knoxville | 4.65x | terminal VORTAC at McGhee Tyson |
| STNES (our design fix) | 2.50x | sits in the real Nashville departure flow |
| GQO Chattanooga | 1.70x | terminal |
| SYI Shelbyville | 1.57x | terminal |
| HMV Holston Mtn | 0.97x | en-route — no better than chance |
| SOT Snowbird | 0.58x | en-route — **below** chance |
| HCH Hinch Mtn | 0.57x | en-route — **below** chance |

Every VORTAC that serves an airport is a traffic node. Every VORTAC that only
sits on an airway is *emptier than random airspace*. Note which three scored
highest — BNA, VXV, GQO — and that two of them, BNA and GQO, were the stubs we
removed: a navaid can be busy because an airliner hub is under it and still be
useless as a waypoint for *our* network. This is the expected
consequence of RNAV: since GPS, en-route Victor airways over terrain carry very
little traffic, because aircraft fly direct. The Cumberland Plateau and Smokies
segments of our trunk are, in the real world, quiet sky.

Worth noting that STNES — the one fix we invented, placed east of the Nashville
cluster purely to fix a 140° reversal — outscores four of the seven real
VORTACs. It landed in the live departure flow by construction, not by luck: it
is where traffic leaving the Nashville area eastbound actually is.

**What this changes.** Nothing about the design, and quite a lot about how we
describe it. The structure's justification is operational — predictability,
merge metering, a corridor to separate within — plus the fact that it is built
on charted, reproducible, terrain-sensible navaids that a reviewer can look up.
It is *not* "this is where airplanes already go", and the presentation should
not say so.

**The altitude evidence is the part that does validate.** Traffic over the fixes
sits at a median of 1090 m, p25 625 m, p75 2164 m. Our trunk tier at 1500 m is
inside that interquartile range. Our local tier at 450 m is below p25, which is
deliberate: short legs are more efficient low (§4), and the local spurs are
meant to stay under the 2,200 ft airway floor rather than to match GA practice.

Reproduce with:

```bash
python research/ingest/adsb_validate.py --start 2026-09-15 --days 3 \
    --hours 15 18 21 --map --out research/ingest/adsb
python research/ingest/adsb_validate.py --offline --out research/ingest/adsb
```

The second form re-reports from the cached parquet windows and makes no network
call, which matters because Trino bills by scan.

## References

FAA, *Urban Air Mobility Concept of Operations v2.0*, 2023.
Humphrey, Muñoz, Consiglio, Hagen, Chamberlain, Feliú & Jessop, *Combining
Strategic and Tactical Conflict Management in Urban Air Mobility Environments*,
IEEE/AIAA DASC, 2026 (draft).
Prince, Guerreiro, Denham, McClain, Ghatas & White, *Feasibility and Scalability of
Midterm UAM Operations in Cooperative Airspace: Class B Airspace Simulation
Evaluation*, NASA/TM-20250009519, 2025 — the source of the NYC route structure.
RTCA SC-228, *MOPS for Detect and Avoid Systems*, DO-365C, 2022.
Schäfer, Strohmeier, Lenders, Martinovic & Wilhelm, *Bringing Up OpenSky: A
Large-scale ADS-B Sensor Network for Research*, ACM/IEEE IPSN, 2014 — the
traffic source used in §7.
