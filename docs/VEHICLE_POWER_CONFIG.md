# Vehicle configuration entering the power computation

Everything below feeds `EVTOLModel.evaluate(alt, v_air, gamma, accel, w_vert, soc, bank)`,
which is the single entry point for power in this simulator. Values are those of
`build_joby("current")` after `set_operational_altitude()`. Source of truth:
`src/ramsim/vehicle/config.py` and `src/ramsim/vehicle/build.py`.

## The computation chain

```
trim_solve        -> thrust, tilt, alpha, load factor   (aerodynamics + mass)
rotor_power       -> p_shaft = (p_induced + p_axial + p_profile) / eta_mech
battery_draw      -> p_drawn = V_oc * I,  with  P_elec = p_shaft/(eta_motor*eta_esc) + p_hotel
```

**`p_shaft` is mechanical.** It contains no voltage, no motor or ESC efficiency, no
hotel load and no I²R. Those enter only at the `battery_draw` step to produce
`p_drawn`. The one coupling is a ceiling: `p_shaft_used = min(p_shaft, p_avail)`,
where `p_avail` is battery-derived.

**That ceiling is not slack everywhere.** In cruise, climb, hover and holding, peak
demand is ~550 kW against ≥752 kW available, so `p_shaft` is bit-identical across
SoC 0.30–0.95 and can be read as independent of the electrical model. The
**transition** is the exception and the reason the departure is flown level:
accelerating at `accel_transition` *while* climbing at `roc_wing` demands 821 kW
at 12 m/s against 778 kW available, which saturates at every SoC. Flown level it
peaks at 575 kW. If you change `accel_transition`, `roc_wing` or the mass, re-check
`power_saturated` before trusting a transition number.

## Mass and aerodynamics

| parameter | value | note |
|---|---|---|
| `mass_empty` | 1746 kg | |
| `mass_payload` | 454 kg | 4 pax + bags |
| `mass_max` | 2400 kg | MTOW |
| `wing_area` | 14.5 m² | |
| `aspect_ratio` | 12.5 | |
| `oswald_e` | 0.85 | |
| `cl_max` / `alpha_stall` | 1.55 / 14.0° | |
| `cd_scale` | 1.091 | calibration multiplier on built-up drag — the **only** parameter tuned, set so the 35 ft-span airframe reproduces the published 161 km (100 mile) operational range |
| `download_frac` | 0.06 | rotor wake download on the wing in hover |

## Rotor / propulsion

| parameter | value | note |
|---|---|---|
| `n_rotors` × `rotor_radius` | 6 × 1.5 m | |
| `n_blades`, `solidity` | 5, 0.2284 | |
| `figure_of_merit` | 0.75 | floor applied near hover only |
| `cd0_blade` | 0.011 | blade profile drag |
| `k_lift_profile`, `k_mu_profile` | 6.0, 4.65 | profile-power growth with C_T/σ and advance ratio |
| `eta_mech` | 0.97 | lumps swirl, tip and blade-element losses |
| `tip_speed_hover` | 167.64 m/s | |
| `rpm_hover` / `transition` / `cruise` | 1067 / 827 / 587 | |
| `shaft_power_per_rotor` | 236 kW | limit, × 6 = 1.42 MW installed |
| `thrust_per_rotor_max` | 7000 N | |

## Electrical (enters `p_drawn` only, never `p_shaft`)

| parameter | value |
|---|---|
| `eta_motor` / `eta_esc` | 0.95 / 0.97 |
| `p_hotel` | 5.0 kW |
| battery `capacity_kwh` | 198 kWh |
| `usable_frac` | 0.85 → 168.3 kWh usable |
| `v_nominal` | 800 V |
| `r_internal` | 0.045 Ω |
| `soc_floor` | 0.10 |

## Speeds and rates

| parameter | value |
|---|---|
| `v_cruise` | 57.61 m/s (112 kt) — per-route, this is the default |
| `v_stall` | 35.0 m/s |
| `v_climb` / `v_descent` | 60.0 / 65.0 m/s (117 / 126 kt) — **both exceed the 112 kt cruise**, so the climb ramp decelerates. Known, worth 0.4% of range, not yet tied to `v_cruise`. |
| `roc_wing` / `rod_wing` | 5.0 / 5.0 m/s |
| `roc_vertical` | 5.0 m/s |
| `bank_max` | 25° — passenger comfort, not the structural limit |
| `bank_max_structural` | 35° |

## Atmosphere

ISA with `rho_sl` 1.225 kg/m³, `temp_sl` 288.15 K, lapse 0.0065 K/m. `field_elev`
is 250 m (a representative Tennessee middle); altitudes passed to `evaluate()` are
**AGL** and the environment adds field elevation.

`wind_along_track` is 0 in the *power model*, and deliberately so: the model
prices shaft power against true airspeed, which is the physically correct
input, and wind changes the ground speed rather than the power. The simulator
applies the wind outside this model — it integrates position at ground speed
while charging power at airspeed (`src/ramsim/wind.py`). Setting a wind here as
well would double-count it.

## Reference power levels

Shaft / pack power at `field_elev` 250 m, SoC 0.6, wings level:

| condition | shaft | pack |
|---|---|---|
| station hover (0 m AGL) | 476 kW | 541 kW |
| vertical climb at `roc_vertical` | 550 kW | 627 kW |
| vertical descent at `rod_vertical` | 440 kW | 503 kW |
| transition-out, level, peak | 505 kW | 575 kW |
| wing-borne climb (300 m) | 224 kW | 253 kW |
| cruise (600 m) | 141 kW | 160 kW |
| wing-borne descent (300 m) | 27 kW | 34 kW |
| loiter / holding (300 m) | ~80 kW | ~92 kW |
| level at 28.4 m/s, 100 ft (start of final decel) | 127 kW | 144 kW |
| level at 10 m/s, 100 ft (deep in transition) | 394 kW | 446 kW |

The power table is tabulated from **zero** airspeed, not from 0.45 × cruise as it
once was. The approach decelerates through the transition regime, and a table
starting at 33.6 m/s would clamp every one of those samples — pricing a 10 m/s
transition at 105 kW instead of 446 kW.

## The vertical segment

`Aircraft` is the single source of truth. `SimParams.alt_transition_m` derives its
default from `Aircraft.alt_transition`, and `NetworkSim` adopts the aircraft's value
(with a warning) if a caller sets them apart.

| parameter | value | source |
|---|---|---|
| `alt_transition` | 30.5 m (100 ft) | NASA UAM reference mission |
| `alt_decel` | 152.4 m (500 ft) | same — the deceleration gate |
| `roc_vertical` | 5.0 m/s (984 ft/min) | VRS margin, Vd/vi = 0.33 |
| `rod_vertical` | 2.5 m/s (492 ft/min) | VRS margin, Vd/vi = 0.16 |

The arrival follows the reference profile in three segments, and the deceleration
is the vehicle's own `accel_transition` (1.5 m/s²) throughout:

1. **wing-borne descent** at `v_descent` (65 m/s) down to `alt_decel` (500 ft);
2. **decelerating low-speed descent** from 500 ft to 100 ft — 24.4 s at the
   deceleration limit, which bleeds 65 → 28.4 m/s, all the band has room for;
3. **level wing-borne deceleration to hover** at 100 ft — the remaining
   28.4 → 0 m/s, ~19 s and ~270 m — then the vertical descent at `rod_vertical`.

Splitting it this way matters because the limit binds. Ramping speed linearly with
altitude across one 500→100 ft band, as an earlier cut did, works out at 2.67 m/s²
— 78% over what the aircraft can do.

**On the vertical rates.** Hartman, Hartman & Foster specify ±100 ft/min vertical
ascent and descent, but that is a *sizing* requirement — it sets motor power at a
6,000 ft density altitude — and is not an operational rate. Flown operationally it
would put each vertical segment at 60 s and 9.0 kWh, so take-off plus landing would
consume 12.9% of the usable pack. The binding operational constraint is instead the
vortex ring state; this vehicle's hover induced velocity is 15.2 m/s, so both rates
sit well clear of the ~0.5 Vd/vi onset.

## Reproducing the power profiles

`research/figures/make_power_traces.py` emits per-timestep traces for representative
flights (`results_power_trace/`), with `p_shaft_kw`, the model's `p_drawn_model_kw`
and the simulation's own applied `p_drawn_sim_kw`. The last of those integrates to
the simulation's energy exactly and is the column to match against.
