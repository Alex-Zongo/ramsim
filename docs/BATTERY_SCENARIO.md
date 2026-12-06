# Next-generation battery scenario: justification and references

Decision (2026-12-05): the revised paper's default aircraft is the calibrated
Joby S4 power model with **+30% pack energy at unchanged mass**. Code:
`RAMSIM_BATTERY_SCALE=1.30` (`ramsim.vehicle.build.battery_scale`); leg-energy
tables `src/ramsim/data/leg_energy/*_b130.json`.

## What the assumption is, in numbers

| | Calibrated S4 (draft) | Scenario |
|---|---|---|
| Nameplate / usable pack energy | 198 / 168 kWh | 257 / 219 kWh |
| Pack specific energy (same mass) | ≈ 235 Wh/kg (Joby, reported) | ≈ 305 Wh/kg |
| Cell specific energy (same packaging) | ≈ 288 Wh/kg (reported) | ≈ 375 Wh/kg |
| 20-min cruise reserve as share of usable energy | 26% | 20% |
| Range with reserve, full payload, from 90% / 100% charge | 137 / 160 km | 200 / 231 km |
| Feasible ordered pairs with the procedure (P2P / structured RZR–VXV) | 22 / 19 | 49 / 33 |

Aircraft mass, aerodynamics, propulsion and the 20-minute reserve rule are
unchanged; only stored energy per kilogram of pack changes.

## Why +30% is defensible (sources to cite)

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
   ≈ 375 Wh/kg cell level is well below these.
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

With the calibrated pack and the terminal procedure, only 22 point-to-point
and 19 structured ordered pairs are feasible, all within regional clusters, so
the network has few crossing or merging flows; the scenario connects the
clusters (49 and 33 pairs), which is what a deconfliction study needs to
exercise its strategic and tactical layers.

## Structured network change (also new in the revision)

The structured design used in the revision joins Cleveland (RZR) directly to
the Volunteer VORTAC at Knoxville (VXV) and removes the RZR–HCH and HCH–VXV
segments (`src/ramsim/data/networks/tn_vhatt_routed_vxv.yaml`). West and east
connect through THA–CHA–RZR–VXV; RZR–DKX becomes 122 km (was 173) and RZR–GKT
155 km (was 206). With the scenario battery the STNES–HCH trunk carries no
feasible pair. Section III.A and Fig. 5 must describe this structure.
