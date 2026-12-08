# Next-generation battery scenario: justification and references

Decision (2026-12-07, branch `fix/thrust-reserve`): the revised paper's
default aircraft is the calibrated Joby S4 power model with a pack of
**450 Wh/kg cell-level specific energy at unchanged pack and vehicle mass**
(1.5625 times the calibrated pack energy). Code: `RAMSIM_BATTERY_SCALE=1.5625`
(`ramsim.vehicle.build.battery_scale`); leg-energy tables
`src/ramsim/data/leg_energy/*_b156.json`. It replaces the +30% scenario of
2026-12-05, which was sized under the earlier reserve definition.

## What the assumption is, in numbers

| | Calibrated S4 | Scenario |
|---|---|---|
| Nameplate / usable pack energy | 198 / 168 kWh | 309 / 263 kWh |
| Pack specific energy (same mass, ≈ 843 kg) | ≈ 235 Wh/kg (reported) | ≈ 367 Wh/kg |
| Cell specific energy (same packaging fraction, 0.816) | ≈ 288 Wh/kg (reported) | 450 Wh/kg |
| Pack power limit | 921 kW at mid charge | unchanged (same mass, same specific power) |
| Reserve line: 0.10 floor + 20 min of cruise at battery power (49.7 kWh) | SoC 0.395 | SoC 0.289 |
| Range with that reserve, full payload, from 90% / 100% charge | 105 / 129 km | 211 / 247 km |
| Feasible ordered pairs with the procedure (P2P / structured RZR–VXV) | 17 / 15 | 50 / 33 |

Aircraft mass, aerodynamics, propulsion, pack power and the 20-minute reserve
rule are unchanged; only stored energy per kilogram of cells changes.

**Why 450 Wh/kg.** It is the highest specific energy already demonstrated in
aviation-targeted cells (silicon-anode lithium-ion, third-party verified), it
stays well below the prospective 600 Wh/kg, and under the corrected reserve it
connects the same network as the published study (the only change is one
added point-to-point pair, CHA→GKT). Screened alternatives, same model:

| Cell Wh/kg | Scale | Reserve SoC | P2P / structured ordered pairs |
|---|---|---|---|
| 375 | 1.30 | 0.327 | 32 / 23 |
| 400 | 1.39 | 0.313 | 41 / 26 |
| **450** | **1.5625** | **0.289** | **50 / 33** |
| 500 | 1.74 | 0.270 | 56 / 45 |
| 600 | 2.08 | 0.242 | 70 / 54 |

**The calibrated S4 and its published range.** With the reserve held as
20 minutes of cruise above the 0.10 floor, the calibrated S4 reaches 129 km
from a full pack, not the 161 km "with reserves" it was tuned to: the drag
calibration (level cruise, L/D 13.5) is unchanged, and the published figure's
reserve definition is not stated. The paper should not use the 161 km figure
as validation of the reserve.

## Why the scenario is defensible (sources to cite)

1. **Starting point.** The Joby S4 pack is reported at about 235 Wh/kg, from
   automotive-type NMC-811/graphite pouch cells of about 288 Wh/kg \todo{cite:
   evtol.news, "Joby Aviation S4 (production prototype)"; E-Mobility
   Engineering, issue 25}. These are trade-press figures, not Joby
   publications: say "reported".
2. **Cells beyond the scenario already exist in pre-production.** Silicon-anode
   lithium-ion cells of 450–500 Wh/kg have been announced and third-party
   verified for aviation (Amprius SiCore, 2023–2025), and CATL announced a
   500 Wh/kg "condensed" cell aimed at electric aircraft in April 2023
   \todo{cite the company releases or Aviation Week coverage}. The scenario's
   450 Wh/kg cell level matches the verified silicon-anode cells and is below
   the announced 500 Wh/kg cells.
3. **Peer-reviewed requirement and outlook studies** place eVTOL needs and
   near-term potential above the scenario:
   - Yang, X.-G., Liu, T., Ge, S., Rountree, E., Wang, C.-Y., "Challenges and
     key requirements of batteries for electric vertical takeoff and landing
     aircraft," *Joule*, Vol. 5, No. 7, 2021.
   - Viswanathan, V., Epstein, A. H., Chiang, Y.-M., Takeuchi, E., Bradley, M.,
     Langford, J., Winter, M., "The challenges and opportunities of
     battery-powered flight," *Nature*, Vol. 601, 2022, pp. 519–525 (pack-level
     specific energy well above today's achievable within a decade with
     aviation-targeted investment).
   - Sripad, S., Viswanathan, V., "The promise of energy-efficient
     battery-powered urban aircraft," *PNAS*, Vol. 118, No. 45, 2021.
   - Fay, T.-A., et al., "Feasibility Study of Current and Emerging Battery
     Chemistries for Electric Vertical Take-Off and Landing Aircraft (eVTOL)
     Applications," *World Electric Vehicle Journal*, 2025.
   - Kwak, J. V., et al., "Flight Mission Modeling of eVTOL and eCTOL Commuter
     Aircraft," AIAA SciTech Forum, 2026 (effective battery specific energy of
     about 400 Wh/kg needed for feasible eVTOL commuter missions).
   Verify every bibliographic detail before submission.
4. **What it is not.** It is not a claim about the certified S4. Higher-energy
   cells are not yet certified for passenger eVTOL, and high-rate cycling at
   eVTOL power profiles remains a reliability concern (Dixit et al., *ACS
   Energy Letters*, 2024, "Lithium-ion battery power performance assessment
   for the climb step of an eVTOL application"). State it as a scenario.

## Why the paper needs it (one sentence for the reviewer)

With the calibrated pack and the terminal procedure, only 17 point-to-point
and 15 structured ordered pairs are feasible, all within regional clusters, so
the network has few crossing or merging flows; the scenario connects the
clusters (50 and 33 pairs), which is what a deconfliction study needs to
exercise its strategic and tactical layers.

## Structured network change (also new in the revision)

The structured design used in the revision joins Cleveland (RZR) directly to
the Volunteer VORTAC at Knoxville (VXV) and removes the RZR–HCH and HCH–VXV
segments (`src/ramsim/data/networks/tn_vhatt_routed_vxv.yaml`). West and east
connect through THA–CHA–RZR–VXV; RZR–DKX becomes 122 km (was 173) and RZR–GKT
155 km (was 206). With the scenario battery the STNES–HCH trunk carries no
feasible pair. Section III.A and Fig. 5 must describe this structure.
