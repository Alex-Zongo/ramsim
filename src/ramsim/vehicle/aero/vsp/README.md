# OpenVSP geometry — credits and provenance

The two `.vsp3` files in this directory are **other people's work**, used here
as an aerodynamic baseline. They are not committed to this repository (see
[.gitignore](.gitignore)); [MANIFEST.json](MANIFEST.json) records what they are
so anyone can fetch the same bytes.

## Credits

### `jobys4evtol.vsp3` — Joby S4 representative eVTOL
**Vipul Gadekar, 2021.** <https://airshow.openvsp.org/vsp/LtyRrSrYXRhQlDkYwPDX>

Built from the Joby patents, online images, and dimensional information from
evtol.news. The author announced an updated model with tilting rotors, control
surfaces and landing gear; it was never published. **Units: feet.**

### `ram6evtolconcept.vsp3` — Research Aircraft Model 6 (RAM6)
**Nathanael Jenkins, 2025.** <https://airshow.openvsp.org/vsp/jMlRIFdvQbdoRrQyp0T5>

The author's description: *"Research Aircraft Model 6: an unconventional eVTOL
aircraft with motor-driven propellors. Inspired by Joby, Archer, and Wisk.
Configured for forwards flight."* **Units: metres** (inferred from the
dimensions; the Hangar page does not state them).

Any publication or release that uses a coefficient derived from either geometry
credits its author by name, with the Hangar link and the year. Neither is a
manufacturer release and neither is CFD-validated — they are geometric
representations built from public information, and a result traceable to one is
a result about *that representation*.

## Units are load-bearing

**The two files are in different unit systems.** Every reference area, span and
chord read out of a file is in that file's units. A reference area off by
10.764 is a drag coefficient off by 10.764, with no error message anywhere.
`MANIFEST.json` records `units` per model and `VspModel.to_metres` refuses to
guess — an unrecognised value raises instead of defaulting to metres.

## What is in these files, and what is not

Run the inspector before anything else — it reports exactly this, per model:

```bash
python -m ramsim.vehicle.aero.inspect_vsp
```

| | Joby S4 rep. | RAM6 |
|---|---|---|
| wing span / area | 36.0 ft / 138.4 ft² (AR 9.29) | 14.0 m / 17.5 m² (AR 11.16) |
| rotors | 3 geoms ×2 sym, 10 ft, 5 blades | 6 geoms, 2 m, 5 blades |
| **control surfaces** | **none** (added by `prepare_vsp.py`) | **none** (added by `prepare_vsp.py`) |
| landing gear | none | modelled as `Wing` geoms + pods |
| rotor articulation | none (fixed blades) | none ("forwards flight") |

Three consequences worth stating plainly:

1. **Neither file has a single control surface.** Zero subsurfaces in either,
   so neither can give a control derivative as it stands. This is *added in
   code* by [prepare_vsp.py](../prepare_vsp.py) — no GUI session — which
   writes a new file and leaves the hash-pinned original untouched. The hinge
   lines it uses are **our assumption**; neither author published one.
2. **Rotors are solid, non-rotating blade geometry, not actuator disks.** A
   vortex-lattice solve of a static blade is wrong and expensive.
   `prepare_vsp.py` switches them to actuator disks (`PROP_DISK`); thrust and
   power still come from our own rotor model. The inspector marks them
   `EXCLUDED` because an unprepared file has nothing usable there.
3. **The fuselage and nacelles do not survive a panel solve.** The nacelles are
   `Stack` geoms of zero length, and including the bodies drives span
   efficiency to 0.26 — or to 1.97, below the theoretical minimum, which is a
   failed solve rather than a result. The lifting surfaces alone are physical
   (e = 0.74 for wing + V-tail). The sweep therefore takes lift and induced
   drag from the lattice and parasite drag from a wetted-area buildup. See
   [ENVIRONMENT.md](../ENVIRONMENT.md).

RAM6's landing gear is built from `Wing` geoms, which a naive "all wings are
lifting surfaces" rule would sweep up as lift-producing. The tools exclude
anything whose name says gear, and that exclusion is a choice to be aware of,
not a fact about the file.

## Fetching and pinning a file

```bash
# copy the .vsp3 into this directory under the manifest's `filename`, then:
python -c "from ramsim.vehicle import aero; print(aero.verify('jobys4evtol', record=True))"
```

That records the file's SHA-256 in `MANIFEST.json` — commit that. Afterwards
`aero.verify(key)` checks the file against the hash and refuses to pass if the
bytes differ, which is what ties a swept aero table to a specific revision of a
specific geometry. Both current files are already pinned.

## Why the geometry is not committed

Neither Hangar page states redistribution terms — the site renders entirely
client-side, so the terms could not even be read programmatically. Vendoring
megabytes of someone else's CAD under terms nobody has established is a
decision for a person, not a repository default.

If you check the Hangar and the terms do permit redistribution, committing them
is a one-line change: drop the `*` from [.gitignore](.gitignore). The code does
not care either way — `verify()` works the same on a fetched file and a
committed one.

## Why this is not the runtime aero model

VSPAERO is a vortex-lattice code with an empirical viscous buildup. One polar
takes seconds to minutes; a traffic simulation evaluates aero millions of times
per run. So the solver runs **offline**, once, over a grid of
(α, β, V, control deflection, tilt), and the simulation interpolates the
resulting table. OpenVSP is therefore a *developer* dependency — needed to
regenerate the table, not to run a simulation. See
[ENVIRONMENT.md](../ENVIRONMENT.md).
