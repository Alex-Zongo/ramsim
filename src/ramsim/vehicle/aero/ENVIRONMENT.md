# The OpenVSP environment

OpenVSP is a **developer dependency, in a separate environment**. The simulator
never imports it, and nothing here is needed to run a simulation.

It has to be separate for a concrete reason: the bundled `openvsp` extension
module requires **Python ≥ 3.13**, and this repo runs on 3.12.

```
ImportError: dlopen(.../openvsp/_vsp.so):
    symbol not found in flat namespace '_PyDict_GetItemStringRef'
```

`_PyDict_GetItemStringRef` is a CPython 3.13 C-API addition. On 3.12 the
import fails exactly like that, which is a confusing error to meet cold.

## Setup (verified on this machine, OpenVSP 3.56.0 / VSPAERO 7.2.2)

```bash
# 1. a 3.13 environment, kept out of the project tree
uv venv --python 3.13 ~/.venvs/vsp

# 2. the OpenVSP python packages. Install from requirements.txt INSIDE
#    OpenVSP's python/ directory -- the file lists sibling packages by
#    relative path, so installing the openvsp package alone fails with
#    "no versions of utilities".
cd ~/Downloads/OpenVSP-3.56.0-MacOS/python
uv pip install --python ~/.venvs/vsp -r requirements.txt

# 3. check
~/.venvs/vsp/bin/python -c "import openvsp; print(openvsp.GetVSPVersion())"
# -> OpenVSP 3.56.0
```

The solver binaries (`vspaero`, `vsploads`, `vspscript`) sit at the top of that
same OpenVSP directory and run from there without any `PATH` change — the
Python API finds them itself. They carry a `com.apple.quarantine` attribute
from the browser download, which does **not** block them: command-line binaries
are not gatekept the way bundled apps are. `./vspaero` prints its usage banner.

## Running the repo's tools in it

```bash
cd <repo root>
PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.inspect_vsp
```

`PYTHONPATH=src` rather than installing `ramsim` into the OpenVSP env: the
sweep only needs to *read* the manifest and *write* a table, so coupling the
two environments' dependency sets buys nothing.

## API notes for VSPAERO 7.x

These cost real time to find, so they are written down.

- **`AnalysisMethod` no longer exists.** The old
  `SetIntAnalysisInput(A, "AnalysisMethod", [VORTEX_LATTICE])` raises
  `AttributeError: module 'openvsp' has no attribute 'VORTEX_LATTICE'`.
  7.x has a single unified solver; there is no method to select.
- **`ComputeDegenGeom` is not what VSPAERO reads any more.** It wants a
  `.vspgeom`, produced by the `VSPAEROComputeGeometry` analysis. Calling
  `ComputeDegenGeom` instead gets you
  `Could not load ... OpenVSP VSPGEOM file, or CART3D Tri file`.
- **Set `ThinGeomSet` explicitly.** Leaving it at its default puts the same
  geoms in both the thick and the thin set, which meshes them twice —
  VSPAERO error 33. Lifting surfaces go in `ThinGeomSet`, closed bodies in
  `GeomSet`.
- **`VSPAEROSweep` returns a wrapper, not results.** The useful ids are in
  `GetStringResults(rid, "ResultsVec")`, one per solve point *per wake
  iteration*; the converged value is the last wake iteration of each case.
- **`VSPAEROSweep` returns many results, of three kinds.** Filter by
  `GetResultsName(id)`: `VSPAERO_History` (one per solve point, iteration
  history), `VSPAERO_Load` (spanwise and rotor loading), and exactly one
  `VSPAERO_Polar`, whose fields are **vectors over α** — that is the one to
  read a polar from. Taking index 0 of every result in `ResultsVec`
  indiscriminately reads whatever happens to be first, which is how the
  earlier bogus numbers in this file were produced.
- **Field names differ between result types.** `VSPAERO_History` has `L/D`
  (with a slash, so not an identifier); `VSPAERO_Polar` has the same quantity
  as `L_D`. Both have `CLtot`, `CDtot`, `CDi`, `CDo`, `E` (span efficiency).
  `GetAllDataNames(id)` lists them per result.
- **Reference quantities default to nonsense and must be set.** `Sref` 100,
  `bref` 1, `cref` 1 — not the geometry's. Set
  `RefFlag = vsp.COMPONENT_REF` and `WingID = <wing geom id>` and VSPAERO
  reads them off the wing (the solver log then prints
  `Setting Sref to: 138.428147`, which is worth checking). Note that
  `GetDoubleAnalysisInput(A, "Sref")` still returns 100 afterwards: that is
  the *manual* field, and it is simply unused. Do not compute an aspect ratio
  from it.
- **Subsurface parms are not in the geom's container.**
  `GetParm(geom_id, "UEnd", "SS_Control")` returns `""`, and `SetParmVal("")`
  is a silent no-op, so a control surface stays at OpenVSP's default extent
  (u 0.4–0.6, 25% chord) while the code looks like it worked. Use the
  subsurface id: `GetParm(subsurf_id, "UEnd", "SS_Control")`.
  `GetSubSurfParmIDs(sid)` lists what is really there.
- `GetErrorMgrInstance`, `GetSetNameSet` and `GetVSPFileLenUnits` are not in
  the 3.56 Python API.
- **`GetGeomBBoxMin/Max(gid, surf, ref_frame)`: pass `ref_frame=True`.** With
  `False` you get the geom's LOCAL coordinates. On the Joby model that put the
  moment reference at x = +0.29 instead of -2.19 -- 0.62 MAC too far aft --
  which flipped `Cm_alpha` positive and made a conventionally stable aircraft
  read as statically unstable. The local V-tail box also looked as if the tail
  were on top of the wing; in absolute coordinates it is at x = 6.6..12.9
  against the wing's -3.2..2.8, which is a normal tail arm.
- **Use the `MAC` parm, not `TotalChord`.** 3.998 ft against 3.95 ft on the
  Joby wing. `Cm` is normalised by `cref`, so the difference lands in every
  pitching moment.
- **`ParasiteDrag` ignores its own `Mach` input.** `Vinf` is what sets the
  condition, and `Vinf` defaults to 500 -- in a feet model, Mach 0.456 at
  5,000 ft and Re 1.1e7 on the wing instead of 4.2e6, giving a CD0 about 20%
  low because Cf falls with Re. Set `VelocityUnit = V_UNIT_MACH` and pass the
  Mach number as `Vinf`, then check `FC_Mach` in the result. The sweep raises
  if it disagrees.
- **Control-surface gains: `(+1, -1)` is the SYMMETRIC deflection.** A
  subsurface and its mirror each take a gain, and the mirrored surface already
  carries a sign flip, so equal gains give a *mixed* deflection.
  `AutoGroupVSPAEROControlSurfaces()` sets `(+1, +1)`, which on the Joby flap
  produced a rolling moment and a 0.13 pitch shift instead of a lift
  increment: `CL_delta` came out -0.0004 and `Cl_delta` +0.12, i.e. an
  "aileron" where a flap was asked for. With `(+1, -1)` the asymmetric terms
  fall to 7e-5 and the lift increment appears. `prepare_vsp.py` therefore
  builds the groups by hand.
- **`MassProp` has no densities to work with.** The geometries assign none, so
  it returns mass == volume (density 1) and a zero inertia tensor. The
  *volume* and the per-component breakdown are real geometry; mass, CG and
  inertia are not this aircraft's.
- **`BladeElement` SEGFAULTS on a `PROP_DISK` propeller** -- an actuator disk
  has no blade to export, and the API does not check. Test `PropMode` first.
  Note that `PROP_BOTH` (1) also has blades; RAM6 ships as `PROP_BOTH`, so an
  `== PROP_BLADES` test silently exports nothing.
- **`AddSubSurfToCSGroup(group_id, ss_id, reflect_index)`** addresses one
  reflection at a time, so left and right can be driven separately.
  `GetCompleteCSNameVec()` lists them as `<Geom>_Surf0_<name>` and
  `_Surf1_<name>`.
- **numpy 2 removed `ndarray.ptp()`**; use `np.ptp(a)`. The OpenVSP env ships
  numpy 2.5.
- **The viewer frame must not mirror.** OpenVSP is X-aft, Y-right, Z-up; the
  viewer wants X-span, Y-up, Z-aft. The correct map is the cyclic permutation
  `(x, y, z) -> (y, z, x)`, determinant **+1**. An earlier version used
  `(y, z, -x)`, determinant **-1**: it silently swapped left and right and put
  the nose at +Z instead of -Z. Both faults are invisible in a render of a
  near-symmetric aircraft, and the second broke every hinge line, because the
  hinge fit identifies a patch's forward edge as the one at smaller Z. The
  manifest now records the determinant, and the transform is written in
  exactly one function so it cannot be fixed in one place and not another --
  which is how the meshes once came out right while every hinge was computed
  in the old frame.
- **A mirrored geom is one geom.** `FindGeoms` returns three propellers for an
  aircraft with six, and `ExportFile` writes BOTH lobes of a mirrored nacelle
  into one OBJ whose centroid sits at y = 0 between them. Rotor stations have
  to be expanded from `Sym_Planar_Flag`, and a two-lobed body has to be split
  before either lobe can be paired with its rotor or tilted on its own. The
  split tests for a clear GAP across the centreline, so a fuselage -- which is
  continuous there -- is left alone.

## Status of the sweep: where the polar goes wrong, and why

The pipeline runs end to end, and the earlier entry here — that the whole polar
was unphysical — was **two of my own bugs stacked on one real finding**. The
record, because the real finding decides how Phase 2 is built:

**Bug 1: wrong reference quantities.** `Sref`/`bref`/`cref` default to
100/1/1. Fixed with `RefFlag = COMPONENT_REF` + `WingID`.

**Bug 2: reading the wrong result.** The old code took index 0 of every id in
`ResultsVec`, which includes `VSPAERO_Load` rows that have no `CLtot` at all.
The polar lives in the single `VSPAERO_Polar` result. Both are written up
under *API notes* above.

**The real finding: it is the thick (panel) bodies that are broken, not the
wing, the solver, the units, or the mesh.** A component buildup on the Joby
geometry, correct reference quantities, Mach 0.15, wake converged
(10 iterations changes `e` by 0.003), elliptic reference `1/(π·AR) = 0.0340`
for AR 9.36:

| case | CL @ α=0 | CL @ 8° | CDi @ 8° | L/D @ 8° | e @ 8° |
|---|---|---|---|---|---|
| wing | 0.341 | 1.041 | 0.040 | **18.3** | **0.914** |
| wing + V-tail | 0.447 | 1.253 | 0.072 | **13.4** | **0.740** |
| + fuselage | 0.348 | 1.082 | 0.139 | 6.8 | 0.286 |
| + nacelles (full) | **1.582** | 2.453 | 0.799 | 3.0 | 0.256 |
| wing + nacelles, no fuselage | 0.356 | 1.136 | 0.022 | 26.6 | **1.967** |

Read down that table. The **wing alone is textbook**: CL₀ = 0.34 from the 3–9%
camber in the file, dCL/dα = 0.0875 /deg ≈ 5.0 /rad for AR 9.4, L/D 18, span
efficiency 0.91. Adding the V-tail costs efficiency in the way an untrimmed
tail in a VLM should. Then the **fuselage** takes `e` to 0.29, and the three
**nacelles** put CL₀ at 1.58 — lift, at zero incidence, from a body. The last
row is the proof it is garbage rather than merely large: `e = 1.97` is below
the theoretical minimum induced drag, which is not a result, it is a failed
solve.

The nacelles are `Stack` geoms that the inspector reports as **`length =
0.000`** — degenerate bodies. They are not closed volumes a panel method can
solve on.

### What follows for Phase 2

**Sweep the lifting surfaces only.** `ThinGeomSet` = wing + V-tail,
`GeomSet` = empty. That gives exactly what the empirical model cannot produce
on its own — CL(α), dCL/dα, CDi, span efficiency, and the control derivatives
once `prepare_vsp.py` has added the surfaces — and it is physical and
wake-converged today. Parasite drag of the fuselage, nacelles and gear stays
with the calibrated buildup in `build_joby("current")`, which is anchored to
demonstrated performance and is *better* evidence than a panel solve on a
zero-length body.

That is a division of labour, not a workaround: a VLM is a lifting-surface
method, and asking it for fuselage drag was always asking the wrong tool.

Fixing the bodies — rebuilding the nacelles as closed volumes, checking the
fuselage panelisation — is a separate piece of work on third-party geometry,
worth doing only if a specific question needs body-on-wing interference.

Phase 2's first task is unchanged: **validate against `build_joby("current")`**
before anything is swapped in. The lifting-surface polar is a sound input to
that comparison; the full-configuration polar never was.

## What the sweep produces, and what it cannot

`sweep.py` writes one JSON per geometry into `build/aero/`. Both models run in
under a minute on 8 cores.

| block | solver | what it is |
|---|---|---|
| `polar` | vortex lattice | CL, CD, CDi, CDo, Cm, L/D, e vs alpha, plus `CL_alpha`, `Cm_alpha`, the neutral point and static margin |
| `lateral` | vortex lattice | CY, Cl, Cn vs beta, and the three beta derivatives |
| `controls` | vortex lattice | dC/d(delta) for all six coefficients, per channel, central-differenced |
| `parasite` | ParasiteDrag | CD0 and a per-component wetted-area / form-factor buildup over the WHOLE aircraft |
| `mass` | MassProp | volumes per component; mass and inertia are **not** usable (no densities) |
| `stability` | `vspaero -stab` | the **full derivative matrix** -- every coefficient wrt alpha, beta, p, q, r, Mach, u and each control group -- plus static margin and neutral point |
| `propulsion` | BladeElement | rotor stations and thrust axes, plus radial chord / twist / thickness per blade |

Current numbers, Mach 0.17, 5,000 ft, moment reference at 25% MAC:

| | Joby S4 rep. | RAM6 |
|---|---|---|
| CL_alpha | 5.80 /rad | 5.80 /rad |
| CL at alpha = 0 | 0.449 | 0.357 |
| Cm_alpha | **-3.04 /rad** | **-2.23 /rad** |
| static margin | 0.52 MAC | 0.38 MAC |
| L/D at alpha = 2 | 16.2 | 24.0 |
| span efficiency | 0.60 | 1.02 |
| CD0 | 0.0227 | 0.0185 |
| Cn_beta | +0.139 /rad | +0.043 /rad |
| Cm_q | -19.53 | -15.91 |
| Cl_p | -0.568 | -0.642 |

Both are statically stable in pitch with `Cm` falling monotonically across the
polar, which is the first thing to check and the thing that was wrong until
the reference frame was fixed.

Two cautions on that table. RAM6's span efficiency of 1.02 is slightly over
the theoretical bound: `E` is formed from the TOTAL CL, tail included, over
the total induced drag, so it is not bounded by 1 for a multi-surface
configuration -- it is a diagnostic here, not a measurement. And the static
margins are large because the reference is the wing's quarter-MAC, not a real
CG; the neutral point is the quantity that does not depend on that choice.

### What is missing, and why

- ~~Rate derivatives~~ **These are now in the table.** See the section
  below: the Python API has no stability input, but the solver binary does.
- **Anything post-stall.** A lattice has no separation. `CLMax2D` clips the
  sections; that is not a stall model.
- **Rotor-on-airframe interference.** The disks are left off. Their defaults
  are not harmless: `RotorCT` 0.4 at 2,000 RPM is about 10,500 lbf per disk on
  this geometry, six disks, on a ~5,000 lb aircraft. Switching them on means
  setting thrust per disk from our own rotor model, per flight condition,
  which multiplies the sweep by the number of thrust settings.
- **CT(J) for the rotors.** `BladeElement` gives blade GEOMETRY, not a
  performance map; a map needs one unsteady propeller run per advance ratio.

## Rate derivatives: the API lacks them, the solver does not

`VSPAEROSweep` exposes no stability mode and the `STABILITY_*` enums are
unreachable from it, which is where the earlier claim that rate derivatives
were unavailable came from. That was wrong about the capability. The **solver
binary** has it:

```
-stab    Calculate stability derivatives.
-pstab   Unsteady roll  rate stability derivative analysis.
-qstab   Unsteady pitch rate stability derivative analysis.
-rstab   Unsteady yaw   rate stability derivative analysis.
```

So `sweep.py`'s `stability` stage writes the solver's input files through the
API (`StopBeforeRun = 1`, so the case is not solved twice) and then invokes
`vspaero -stab` on the stem. One extra run, **1.6 seconds**, and the `.stab`
file carries the whole matrix: every coefficient against alpha, beta, p, q, r,
Mach, u and each control group, plus `SM` and `X_np`.

| | Joby S4 rep. | RAM6 | typical |
|---|---|---|---|
| Cm_q | **-19.53** | **-15.91** | -10 to -40 |
| Cl_p | **-0.568** | **-0.642** | -0.4 to -0.6 |
| Cn_r | **-0.035** | **-0.031** | -0.1 to -0.3 |
| CL_q | +12.82 | +9.60 | |
| Cl_r | +0.109 | +0.140 | |
| Cn_p | -0.024 | -0.054 | |

### Are they non-dimensional?

VSPAERO perturbs the rates by 0.01 rad/Tunit and reports "per rad", which
leaves it ambiguous whether the result is per *physical* rate or per the
conventional reduced rate (q&middot;cref/2V). Settled by measurement -- the
same case at three freestream speeds:

| Vinf | Cm_q | Cl_p | Cn_r |
|---|---|---|---|
| 100 | -15.700 | -0.64291 | -0.02993 |
| 200 | -15.746 | -0.64291 | -0.02984 |
| 400 | -15.837 | -0.64309 | -0.02967 |

A per-physical-rate derivative would have changed by 4x. These move 0.9% at
most. **They are already the conventional non-dimensional derivatives**, and
the residual drift is the finite-difference step interacting with the wake.

### The wake model decides whether the rates are reproducible

The relaxed (free) wake **does not converge** for `Cm_q` on this
configuration. At alpha = 0, raising the wake iterations gives:

| wake iters | 5 | 10 | 20 | 40 |
|---|---|---|---|---|
| Cm_q | -15.6 | -21.6 | -18.3 | -18.5 |

Scatter with no trend, not convergence. The cause is structural: the V-tail
sits in the wing's wake, and a relaxed wake's position keeps moving under it,
so the tail's loading never settles. `Cn_r` is worse -- at 5 iterations it
comes out **positive** at alpha = 4, which would mean a yaw-divergent
aircraft.

A **fixed** (prescribed) wake is exactly repeatable: 10 and 30 iterations
give bit-identical answers, because there is nothing to relax. It is also
smooth in alpha, which the relaxed answer is not:

| alpha | -2 | 0 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Cm_q fixed | -19.9 | -20.6 | -21.4 | -22.1 | -22.7 | -23.8 |
| Cm_q relaxed | -19.5 | -18.3 | **-26.6** | -21.3 | -22.6 | -21.7 |
| Cn_r fixed | -0.086 | -0.088 | -0.090 | -0.092 | -0.094 | -0.096 |
| Cn_r relaxed | -0.068 | -0.055 | -0.048 | -0.050 | -0.045 | -0.050 |

Monotonic against jumpy. A derivative that varies smoothly with angle of
attack is behaving like physics; one that jumps around is reporting the state
of the wake solver.

So the sweep runs **both**, ships the fixed-wake values as the primary set,
and carries the relaxed ones beside them in `stability.rate_spread`. The gap
between them is the uncertainty to take into a 6DoF model -- it is *not*
solver noise, since the fixed-wake value is exactly reproducible, but a real
disagreement between a prescribed and a rolled-up wake:

| | Cm_q | Cl_p | Cn_r | CL_q |
|---|---|---|---|---|
| max spread over alpha | 19% | 27% | 52% | 18% |

`Cn_r`'s 52% is the same story as its small magnitude: with only the V-tail
contributing side area, there is very little of it to get right.

### Sign convention: the trap that was live in this repo

The `.stab` file reports moments **twice** -- raw (`CMx`, `CMy`, `CMz`) and
stability-axis (`CMl`, `CMm`, `CMn`) -- and they differ by a sign flip on roll
and yaw: `CMl = -CMx`, `CMn = -CMz`, `CMm = +CMy`.

`VSPAERO_Polar` carries **only the raw set**, so reading `CMxtot` and `CMztot`
straight through gives roll and yaw backwards from every flight-dynamics text,
with the magnitudes perfectly right. This repo did exactly that until the
cross-check below caught it. The check that settles the direction:

| | as read raw | with the flip | stable sign |
|---|---|---|---|
| Cl_beta | +0.092 | **-0.092** | negative (dihedral effect) |
| Cn_beta | -0.104 | **+0.139** | positive (directional stability) |

Both have the unstable sign without the flip. Everything the sweep emits as
`Cl`, `Cm`, `Cn` is now stability-axis, declared in
`meta["sign_convention"]`, and the test suite asserts the stable signs.

### Two methods, cross-checked

The `controls` stage central-differences the full solve at +/-5 deg; `-stab`
perturbs by 0.1 deg inside the solver. Nothing is shared but the geometry, so
agreement is evidence. On the primary derivatives it is **2-5%**:

| | +/-5 deg | 0.1 deg | diff |
|---|---|---|---|
| aileron Cl | -0.2149 | -0.2084 | 3% |
| elevator Cm | -2.4546 | -2.3735 | 3% |
| elevator CL | +0.9152 | +0.8884 | 3% |
| rudder Cn | +0.1419 | +0.1476 | 4% |
| rudder CY | -0.4221 | -0.4434 | 5% |
| **flap CL** | +1.2579 | +1.1046 | **12%** |
| **flap Cm** | +0.3078 | +0.0763 | **75%** |

The flap is the one real disagreement, and it is a finding rather than an
error: a 30%-chord flap is genuinely nonlinear over +/-5 deg, and its wake
moves across the V-tail, so a mean slope over +/-5 deg is not the slope at
zero. Use the 0.1 deg value in a linear model and the 5 deg value for
large-deflection work. The table records both, with the comparison, and flags
anything over 25% against a per-channel noise floor of 5% of that channel's
own largest derivative -- without which an aileron's 0.009 pitching moment
"disagrees" by 97% while both methods are saying an aileron does not pitch
the aircraft.

### What the lateral set still cannot tell you

`Cn_r` of -0.03 against a typical -0.1 to -0.3 is not solver error: it is the
**missing bodies**. The lattice has the V-tail and nothing else with side
area. For drag that split is a feature (the buildup handles the bodies better
than a panel solve could); for the *lateral* derivatives it costs real
physics, because a fuselage contributes a destabilising `Cn_beta` and the
nacelles add side area. Treat `Cn_beta`, `Cn_r` and `CY_beta` as the
lifting-surface **contribution**, to be added to a body estimate -- not as the
aircraft's. This caveat is carried in
`meta["method"]["lateral_caveat"]`.

`-stab` also perturbs the rates quasi-steadily. For a true unsteady rate
sweep, pass `unsteady=("-qstab",)` (or `--unsteady -qstab` on the command
line): more faithful, much slower, and never run by default.

## Control surfaces: what the aircraft actually has

The first layout here was a guess dressed as a default: an inboard `flap`, an
outboard `aileron`, and one `elevon` a side. **The Joby wing has no flaps.**
Its published three-views show **two surfaces per wing side and three per
V-tail side**, so the layout is now:

| | surfaces per side | channel use |
|---|---|---|
| wing | 2 flaperons (eta 0.42-0.68, 0.70-0.96) | symmetric = direct lift, antisymmetric = roll |
| V-tail | 3 ruddervator segments (eta 0.15-0.40, 0.42-0.67, 0.69-0.94) | symmetric = pitch, antisymmetric = yaw |

Four channels, each driving several surfaces at once: `flaperon`, `roll`,
`pitch`, `yaw`. A V-tail has no separate elevator and rudder, so `pitch` and
`yaw` are the symmetric and antisymmetric modes of the *same* three segments.

Joby's technology page states the propulsion arrangement but **nothing about
control surfaces**, so the segment count comes from the drawings and the span
stations and chord fractions remain our estimate. RAM6 keeps a generic
layout -- its author published nothing either way -- and deliberately keeps a
different one, so that the second model still tests that the pipeline is not
hard-coded to the first.

### Position surfaces by eta, not u

`SS_Control` has an `EtaFlag`. With it **off**, `UStart`/`UEnd` are parametric
surface coordinates and `EtaStart`/`EtaEnd` are outputs that OpenVSP
recomputes -- writing them does nothing. With it **on**, eta is true fraction
of semi-span and OpenVSP back-solves u. On the Joby wing, which has two panels
of unequal span, eta 0.42-0.96 becomes u 0.499-0.733. Only the eta form can be
checked against a three-view drawing, so the flag is set first and the values
are read back.

### `vspaero -stab` gets the control columns wrong on antisymmetric channels

A deflection that is antisymmetric about the centreline cannot produce lift,
drag or pitching moment on a symmetric aircraft at zero sideslip: the two
sides cancel. That is symmetry, not a modelling assumption. On the Joby roll
channel:

| | ΔCL | ΔCm |
|---|---|---|
| finite difference, ±5° | +0.0002 | -0.0006 |
| `vspaero -stab`, 0.1° | **+0.359** | **-1.220** |

The finite difference obeys the symmetry; `-stab` does not. The likely cause
is that `-stab`'s control-group perturbation does not apply the per-surface
**gains**, so it deflects an antisymmetric group as though it were symmetric.

**Use the finite-difference values for control derivatives.** This affects
only the `ConGrp_*` columns -- the alpha, beta and RATE columns involve no
control group, and the rate derivatives remain the reason the stability stage
exists. The cross-check now classifies every disagreement as either
nonlinearity or a symmetry violation, and names which method broke it; the
test suite asserts that the finite difference never does.

On the derivatives each channel is actually for, the two agree:

| | ±5° | 0.1° | diff |
|---|---|---|---|
| roll Cl | -0.3392 | -0.2488 | 27% (nonlinear) |
| pitch Cm | -1.1611 | -1.2399 | 6% |
| yaw Cn | +0.0647 | +0.0695 | 7% |
| yaw CY | -0.1940 | -0.2023 | 4% |
| flaperon CL | +1.3549 | +1.4560 | 7% |

## Mass properties: estimated, and wrong in a knowable direction

A 6DoF model needs mass, CG and an inertia tensor, and no aero solve
provides them. The .vsp3 assigns no material densities, so MassProp on its
own returns mass == volume and a **zero** inertia tensor.

The volumes are real geometry, so the sweep uses them: every component gets
the same density, chosen so the total comes to the aircraft's known gross
mass (2404 kg for the Joby, from `config.JOBY_S4_CLASS["mtow_kg"]`, which
agrees with Joby's published 2400 kg), and MassProp runs again.

| | Joby S4 rep. |
|---|---|
| mass | 2404 kg |
| CG | (-0.18, 0.00, 0.30) m |
| Ixx / Iyy / Izz | 6789 / 5224 / 10534 kg·m² |

Izz < Ixx + Iyy, as the perpendicular-axis bound requires of a near-planar
body; the test suite checks it, along with the CG being on the centreline.

**It is a uniform-density approximation and it is wrong in a direction you
can predict.** A real airframe carries mass in the structure, the battery and
the payload, not spread evenly through the enclosed volume -- and the
fuselage is **70% of this aircraft's volume**, so it gets 70% of the mass.
Expect tens of percent of error, worst in Ixx, which depends on how much mass
sits out at the wingtips and nacelles. It is a starting point to replace
component by component, not a mass properties report, and the per-component
masses are in the table so that re-weighting is editing numbers rather than
re-deriving them.

## Tilt

Joby states two propeller positions -- 0 deg horizontal for cruise, 90 deg
vertical for take-off and landing -- and a transition band of 45-90 knots. It
does **not** state the schedule between them.

The repo does not need one invented: `ramsim.vehicle.dynamics` already makes
tilt an **output** of the force balance, `tilt = atan2(T_vert, T_horiz)`, with
the drag buildup and rotor model in the loop. The viewer's airspeed slider
reads that trim solution through a `tilt` probe rather than carrying a second
schedule that could drift from it:

| V (kt) | tilt | wing carries |
|---|---|---|
| 0 | 90.0° | 0% |
| 40 | 88.0° | 18% |
| 60 | 84.3° | 41% |
| 80 | 71.7° | 73% |
| 90 | 44.9° | 92% |
| 100 | 0.7° | 100% |

Worth noticing: our model holds 90 deg longer and completes the tilt nearer
**100 kt**, against Joby's stated 45-90 kt band. That disagreement is real and
is left visible in the viewer rather than tuned away.

### Tilting the geometry, not just the picture

`prepare_vsp.py --tilt <deg>` rotates every tilting unit -- nacelle *and*
propeller -- in the .vsp3, so a sweep can be run away from cruise.

Two things had to be measured rather than assumed.

**Sign.** `Y_Rel_Rotation = +tilt` takes the thrust axis from `(-1, 0, 0)`
through `(-0.707, 0, +0.707)` to `(0, 0, +1)` -- forward at 0 deg, straight up
at 90 -- read back from the BladeElement export's `Normal`. The viewer's
equivalent is a rotation about its own +X by +tilt, taking `(0, 0, -1)` to
`(0, +1, 0)`. Under the export transform those are the same vector, and a
test pins both. The viewer originally applied **-tilt**, which points the
thrust at the ground.

**Pivot.** OpenVSP rotates a geom about its own origin, and for these
nacelles that origin is the FORWARD end. `Origin` does not move it: setting
it to 0.0 or 0.8 gives bit-identical bounding boxes. So a bare rotation swings
the pod downward and away from the wing -- at 90 deg `engine1` ends up
spanning z = -4.78 to 3.92 on an aircraft whose wing sits at z = 1.97 to 3.74.

Each unit is therefore rotated **and** translated back by `(I - R)(h - o)`,
which holds the hinge `h` fixed while the geom turns about it. With the hinge
at 20% of the nacelle's length forward of its aft end -- where it meets the
wing -- the result is what the aircraft actually does:

| tilt | engine1 x | engine1 z | wing z |
|---|---|---|---|
| 0° | -9.18 … -0.48 | 2.62 … 4.51 | 1.97 … 3.74 |
| 45° | -7.27 … -0.99 | 2.33 … 8.61 | 1.97 … 3.74 |
| 90° | -3.17 … -1.28 | **1.83 … 10.52** | 1.97 … 3.74 |

At 90 deg the nacelle stands upright with its base at the wing and its nose
10.5 ft up: the **forward end rises**, which is the motion to look for. Six
actuator disks survive at every angle, and the written file's tilt is read
back and checked, because a tilt that did not survive is a sweep silently run
at cruise.

The mesh exporter uses the same hinge rule, so the picture and the geometry
pivot about the same point (-2.22 ft = -0.678 m for the inboard unit).

**Partially tilting units.** On the Joby S4 the INBOARD wing units are
hinged part-way along: the forward section carrying the propeller rotates,
the aft fairing stays fixed to the wing. The wingtip and V-tail units rotate
entire. The mesh exporter cuts the inboard nacelle at the hinge plane and
tilts only the forward half.

`prepare_vsp.py` cannot do the same, because OpenVSP turns a geom as one body
and there is no way to rotate half a Stack. It therefore rotates only the
**propeller** on a partial unit and leaves the nacelle alone. That is
aerodynamically faithful rather than a compromise: the nacelles are excluded
from the vortex lattice entirely, and in the ParasiteDrag buildup they
contribute wetted area, which rotating does not change. What the aero sees of
a tilt is the DISK orientation, and that is correct. Only the .vsp3's
appearance differs, and the viewer -- where the shape is the point -- shows it
properly.

**The hinge station is an estimate.** Neither the .vsp3 nor Joby's public
material gives one; 20% from the aft end is a geometric guess that lands
inside the supporting surface on all six units, and the manifest says so in
`hinge_basis`.

**The swept aero table is at tilt = 0 only.** The viewer will tilt the
nacelles to any angle; no coefficient in the panel is valid away from cruise,
and the panel says so when the tilt is non-zero.

## The geometry view

`export_mesh.py` writes per-component OBJs, in metres and in the viewer's
frame, plus a manifest, into the Tigar viewer's static tree:

```bash
PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.export_mesh \
    jobys4evtol --out research/viewer/tigar/static/mesh/jobys4evtol
```

It also lifts each control surface's faces out of the solver mesh using
VSPAERO's `.tag` files and fits a hinge line to the forward edge of each
patch, so the viewer can deflect a channel about its real hinge and show the
coefficient increment the swept derivative predicts for that angle. The
components are coloured by their ROLE in the sweep -- in the lattice, parasite
drag only, rotor, excluded -- because that split is invisible in a picture of
an aeroplane and it is the thing to know when reading a coefficient off this
geometry.

## Preparing a geometry

Neither file has a control surface and both model rotors as solid blades. Both
are fixed in code, no GUI session required, by
[prepare_vsp.py](prepare_vsp.py):

```bash
PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.prepare_vsp \
    jobys4evtol --out build/joby_prepared.vsp3
```

Verified on both models: three control surfaces created from nothing
(`flap_inbd`, `aileron_outbd`, `elevon`), auto-grouped into three VSPAERO
control groups so each can be deflected independently, and the six rotors
switched to actuator disks (`PROP_DISK`) that survive the file round trip. It
writes a new file and refuses to touch the hash-pinned original.

The script reloads the written file and reports the extent each surface
*actually* has, because asking for one and getting it are different questions
(see the subsurface-container note under *API notes*):

```
  control_surfaces   ['WingGeom/flap_inbd', 'WingGeom/aileron_outbd', 'V-tail/elevon']
  control_groups     ['WingGeom_flap_inbd', 'WingGeom_aileron_outbd', 'V-tail_elevon']
  actuator_disks     6
  subsurfaces        3
  extents            {'WingGeom/flap_inbd': {'UStart': 0.15, 'UEnd': 0.55, 'Length_C_Start': 0.3}, ...}
```

To look at the result, open the prepared file in the OpenVSP GUI — the binary
takes a file argument:

```bash
~/Downloads/OpenVSP-3.56.0-MacOS/vsp build/vsp/jobys4evtol_prepared.vsp3
```

Then **Model → Wing → Sub-Surface** to see each surface's extent, and
**Analysis → VSPAERO → Control Grouping** to see the three groups. A control
surface draws as an outline on the wing, not as a deflected flap: the
deflection is a solver input, not geometry.

## Rigging (2026-11-10)

`prepare_vsp.py` now sets the incidence of each lifting surface
(`DEFAULT_RIGGING`), because the downloaded Joby geometry was not trimmable:

| surface | as downloaded (measured off the built surface) | rigged |
|---|---|---|
| wing | 5.57° at the root, linear to 0 at η 0.42, 0 outboard | 6° root → 4° tip, linear |
| V-tail | 10.72° at the root, linear to 0 at the tip (leading edge UP) | +1.4°, untwisted |

A V-tail twisted leading-edge-up loads the tail upward and pitches the
aircraft nose-down: Cm at CL = 0 was −0.19 about 25% MAC, and every stable
CG needed −18…−31° of ruddervator to trim cruise.

**How the tail value was solved.** Two prepared files with the wing rigged
and the V-tail at 0° and −4°, polar at α = 0/2/4 (`--stages polar`,
20 wake iterations, ~8 s each):

    i_t = 0:   CL 0.6242 0.8289 1.0293   Cm −0.0008 −0.0953 −0.1931
    i_t = −4:  CL 0.5331 0.7373 0.9383   Cm +0.2215 +0.1286 +0.0289

so ∂Cm/∂i_t = −0.0556 /deg and ∂CL/∂i_t = +0.0228 /deg about 25% MAC. With
the Munk body term (+0.0187 /deg of α) and the mid-loading CG (2223 kg,
0.174 MAC aft of the reference), zero ruddervator at 112 kt / 5000 ft needs
i_t = +1.4° at α = 3.0°. **Re-solve this whenever the CG model or the wing
rigging changes**; the probe is two `prepare_vsp --rig=V-tail:<deg>` runs and
two polar sweeps.

**Traps.**
- `Twist` on a Wing XSec is ABSOLUTE (not relative to the previous
  section) on these files; XSec 0 is the root.
- The root section of a dihedralled panel is cut in the x-z plane, the
  outboard ones normal to the panel. Measured in the panel-normal plane, 4°
  of root twist reads tan⁻¹(tan 4°·cos 35°) = 3.29° at the V-tail root. The
  check in `prepare()` allows for it at the root only.
- `--rig V-tail:-4` (space) is parsed by argparse as a new flag because of
  the minus sign. Use `--rig=V-tail:-4`. Same for `--alpha=-8,12,11`.

## Control-surface curves (2026-11-10)

The controls stage now solves each channel at ±5, ±10 and ±20° plus the
undeflected base at every reference α (`--deflect 5,10,20`), and stores the
increments as `controls.groups.<ch>.curve`. The derivative fields are still
the ±5° central difference. `TableAero` fits c₁δ + c₂δ² per coefficient
through the curve and refuses deflections beyond the largest swept one.

On the rigged Joby table at α = 2°, pitch channel: ΔCD = −0.006 at −20° and
+0.026 at +20°. That asymmetry is what the old linear term got wrong.

The lattice keeps lift and moment linear in δ (no separation), so control
POWER at ±20° is optimistic; a real plain flap loses effectiveness past about
15°. Not corrected.

## Bodies (2026-11-10)

New `bodies` block (`_stage_bodies`, after `mass`): volume, bounding box and
copy count of every non-lifting, non-rotor geom, plus the wing root
quarter-chord. `TableAero` turns it into slender-body (Munk) increments,
ΔCm_α = 2(k₂−k₁)Vol/(S c) and ΔCn_β = −2(k₂−k₁)Vol/(S b) per rad, with
Lamb's k₂−k₁ from each body's fineness ratio. `bodies=False` turns it off.
Raymer's empirical fuselage yaw term is carried as a cross-check. Rotors
(propeller normal force) are still not modelled.


## Slipstream (2026-11-11)

`ramsim.vehicle.slipstream` puts the rotors' slipstream on the wing and
V-tail. Each rotor's tube leaves along the Glauert skew direction (U - v_i t)
with momentum-theory velocity v_i (1 + s/sqrt(s^2+R^2)) and contraction; swirl
is a potential vortex INSIDE the tube only (hub vortex, cancelled outside by
the tip-vortex sheet: net circulation around a slipstream is zero), sized so
its angular-momentum flux equals the shaft torque. The wing (with its
carry-through) and V-tail are a Weissinger lattice, one horseshoe per strip,
boundary condition at 3/4 chord, normals tilted by each strip's zero-lift
angle; the slipstream is a non-uniform onset flow. Strips past their section
stall blend to a flat-plate section force (hover download). Interference =
loads with the slipstream minus loads without, added to the airframe table.

**Checked against VSPAERO actuator disks** (`aero/disk_check.py`, 9 cases x 4
alpha, disks loaded vs unloaded on the same mesh):

* VSPAERO traps found on the way: the actuator-disk list is regenerated --
  with OpenVSP's defaults, CT 0.4 at 2000 rpm, ~10,500 lbf per disk -- by
  `VSPAEROComputeGeometry`, and again by the sweep whenever the analysis's
  GeomSet/ThinGeomSet differ from the VSPAEROSettings container's own. Set
  the container's sets first, mesh, THEN write RotorRPM/CT/CP. Disks must be
  in the analysed set (propeller geoms added to the thin set). Read the
  `.vspaero` file back: its PropElement blocks show what VSPAERO was given.
  The disk normal points downstream; RPM sign is the rotation sense.
* Disk thrust is not in VSPAERO's CLtot (a tilt-85 deg case would show +2.4).
* VSPAERO's actuator disk adds hover-like axial velocity whatever the
  edgewise speed: at 55 kt, tilt 85 deg it puts V/Vref 1.3-1.5 over the whole
  wing where edgewise momentum theory gives ~1.06. Use it for axial cases only.
* Results, uncalibrated model: cruise dCL 0.047 vs 0.054, dCm -0.041 vs
  -0.057; 40 m/s / 1500 N per rotor 0.32 vs 0.40; heavily loaded 20-30 m/s
  jets 45-70% of VSPAERO's; tilted disks opposite in sign (VSPAERO's model
  limit). Near-hover download dCL -1.9 vs -1.6. Least squares on the axial
  rows would want (k_axial, k_swirl) ~ (2.6, 2.1); not adopted, carried as the
  sensitivity case in the report.
