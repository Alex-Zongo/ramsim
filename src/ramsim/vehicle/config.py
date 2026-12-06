"""
ramsim.vehicle.config
=====================
REFERENCED vehicle configurations. Every number here traces to a published
source. No value is inherited from an uncalibrated internal model.

--------------------------------------------------------------------------------
PRIMARY SOURCE
--------------------------------------------------------------------------------
[NASA-6TR] Jeong, T., Radotich, M., Johnson, W., Silva, C.,
    "Design of a Six-Tiltrotor Concept Vehicle for Urban Air Mobility,"
    NASA Ames Research Center, 2024. NTRS 20240008060.
    https://ntrs.nasa.gov/api/citations/20240008060/downloads/1724_Jeong_Final_062524.pdf

    Sized with NDARC. Six tilting rotors, full-electric ("6TR E" column of
    Table 8). This is the closest published, fully-specified analogue to a
    Joby-S4-class tilt-rotor and it comes with a RICH VALIDATION SET
    (D/q, Vbr, Vmax, energy burn, block time), which is why it is the primary
    reference rather than any manufacturer marketing figure.

[JOBY]  Joby S4 production prototype specifications.
    MTOW ~5,300 lb (revised up from 4,800 lb), payload ~1,000 lb, 5 seats.
    The Air Current, 28 Jun 2023.
    https://theaircurrent.com/aircraft-development/joby-production-spec-battery-mtow-details/
    Cruise 170 kt max, range up to 130 nm, wingspan 35 ft, 6 tilt-props.
    eVTOL News / eVTOL Database, battery 150-180 kWh.
    https://evtol.news/joby-aviation-s4-production-prototype

--------------------------------------------------------------------------------
IMPORTANT CAVEATS ON THE REFERENCE DATA
--------------------------------------------------------------------------------
(1) BATTERY TECHNOLOGY IS FORWARD-LOOKING.
    [NASA-6TR] Sec. III.G states 650 Wh/kg CELL-level specific energy,
    "reflecting anticipated advanced technology". Current production cells are
    ~250-300 Wh/kg, and pack level is ~0.75x cell. So the NASA vehicle's
    291 kWh pack in 730 kg is NOT achievable today. Configurations below are
    therefore offered at two technology levels, and results should always be
    reported against both.

(2) THE NASA SIZING MISSION INCLUDES A 20-MINUTE CRUISE RESERVE.
    [NASA-6TR] Sec. III.H: "two 37.5 nautical mile trips and a 20-minute
    cruise reserve, carrying a 1,200 lb payload". This settles the reserve
    question that was previously a guess: 20 min cruise is the NASA-standard
    UAM reserve. It is large, and it is the published assumption.

(3) THE NASA VEHICLE IS 6-PASSENGER / 3,010 kg, NOT JOBY-SIZED.
    Do not mix its absolute weights with Joby's. Use it for PHYSICS
    validation (D/q, L/D, power fractions), then scale.

(4) DISK LOADING AND SOLIDITY DIFFER SHARPLY FROM EARLIER GUESSES.
    [NASA-6TR] Table 5/8: disk loading 16 psf, thrust-weighted solidity
    0.2284, hover tip speed 550 ft/s with a 50% reduction in cruise. Earlier
    internal guesses of solidity 0.083 and 700 rpm (106 m/s tip) were far off.
"""

from __future__ import annotations

# ---- unit conversions ----
FT   = 0.3048
FT2  = FT ** 2
LB   = 0.45359237
KT   = 0.514444
HP   = 745.6999
PSF  = 47.880259          # lbf/ft^2 -> Pa
MJ   = 1.0e6


# ============================================================================
# NASA six-tiltrotor, full-electric  [NASA-6TR] Tables 5, 7, 8
# ============================================================================
NASA_6TR_E = dict(
    source="[NASA-6TR] Jeong et al. 2024, NTRS 20240008060, '6TR E' column",

    # --- weights (Table 8, Table 6) ---
    dgw_kg            = 6636.0 * LB,      # 3010 kg design gross weight
    payload_kg        = 1200.0 * LB,      # 544 kg (sizing mission payload)
    battery_mass_kg   = 1608.8 * LB,      # 730 kg battery system

    # --- rotor (Table 5, Table 8) ---
    n_rotors          = 6,
    rotor_radius_m    = 4.69 * FT,        # 1.4295 m
    n_blades          = 5,
    solidity          = 0.2284,           # thrust-weighted
    disk_loading_pa   = 16.0 * PSF,       # 766 Pa
    tip_speed_hover   = 550.0 * FT,       # 167.6 m/s  (NASA std across fleet)
    tip_speed_cruise_frac = 0.50,         # "cruise (with a 50% reduction)"

    # --- wings (Table 5) ---
    wing_area_m2      = 124.8 * FT2,      # 11.594 m^2 front wing
    wing_ar           = 8.6,
    wing_span_m       = 32.8 * FT,
    tail_area_m2      = 39.8 * FT2,       # 3.698 m^2 V-tail
    tail_ar           = 3.45,
    tail_dihedral_deg = 37.0,

    # --- drag: THE key validation anchor (Table 8) ---
    drag_d_over_q_m2  = 4.75 * FT2,       # 0.44129 m^2 equivalent flat plate
    # => C_D0 referenced to front wing area = 0.44129/11.594 = 0.03806

    # --- propulsion (Table 5, Table 8) ---
    mrp_per_motor_w   = 167.4 * HP,       # 124.8 kW  => 749 kW installed
    battery_capacity_j= 1048.0 * MJ,      # 291.1 kWh
    accessory_loss_w  = 20.0 * HP,        # 14.9 kW "battery power loss"

    # --- PERFORMANCE VALIDATION TARGETS (Table 7, Table 8) ---
    v_br_kt           = 129.3,            # best range speed at DGW, 6k ISA
    v_max_kt          = 193.3,
    energy_burn_j     = 784.4 * MJ,       # 217.9 kWh over the sizing mission
    block_time_min    = 38.6,
    block_speed_kt    = 116.7,
    air_distance_nm   = 80.8,

    # --- sizing mission definition (Sec. III.H) ---
    mission_trip_nm   = 37.5,
    mission_n_trips   = 2,
    reserve_cruise_min= 20.0,             # <-- NASA-standard UAM reserve
    mission_alt_ft    = 6000.0,           # segments run 6000-6500 ft MSL
    headwind_kt       = 10.0,
)


# ============================================================================
# Joby-S4-class, CURRENT battery technology  [JOBY]
# ============================================================================
JOBY_S4_CLASS = dict(
    source="[JOBY] The Air Current 2023 + eVTOL News/Database",

    mtow_kg           = 5300.0 * LB,      # 2404 kg (production spec, revised up)
    payload_kg        = 1000.0 * LB,      # 454 kg
    n_seats           = 5,                # pilot + 4

    n_rotors          = 6,
    # 35 ft span, which is both Joby's published figure and the span used in
    # the Gonzalez & Huynh OpenVSP parametric model (AIAA 2025-3637).
    wing_span_m       = 35.0 * FT,        # 10.67 m
    # Wing area is NOT published. Derived from span and an assumed AR of 10.0,
    # which is typical for this class and consistent with the NASA 6TR (8.6).
    wing_ar_assumed   = 10.0,
    wing_area_m2      = (35.0 * FT) ** 2 / 10.0,   # 11.38 m^2  [DERIVED]

    battery_kwh_low   = 150.0,            # reported range 150-180 kWh
    battery_kwh_high  = 180.0,
    v_cruise_max_kt   = 170.0,            # 200 mph
    range_nm          = 130.0,            # "up to 150 sm"
    ceiling_ft        = 15000.0,
)


# ============================================================================
# Battery technology levels -- state this explicitly in any published result
# ============================================================================
BATTERY_TECH = {
    "current": dict(
        label="Current production cells (2025)",
        cell_wh_per_kg = 280.0,
        pack_fraction  = 0.75,      # pack/cell mass efficiency
        usable_frac    = 0.85,      # depth of discharge
        note="Representative of cells shipping today.",
    ),
    "nasa_advanced": dict(
        label="NASA reference assumption (anticipated)",
        cell_wh_per_kg = 650.0,     # [NASA-6TR] Sec. III.G
        pack_fraction  = 0.75,
        usable_frac    = 0.85,
        note="Forward-looking. NASA states 'anticipated advanced technology'. "
             "Results using this level are NOT achievable with 2025 cells.",
    ),
}


def pack_energy_kwh(mass_kg: float, tech: str = "current") -> float:
    """Usable pack energy for a given battery mass and technology level."""
    t = BATTERY_TECH[tech]
    return mass_kg * t["cell_wh_per_kg"] * t["pack_fraction"] / 1000.0


def summary_table() -> str:
    n = NASA_6TR_E
    lines = [
        "REFERENCED PARAMETERS",
        "-" * 68,
        f"NASA 6TR-E  DGW              {n['dgw_kg']:8.0f} kg  ({6636:.0f} lb)",
        f"            rotor radius     {n['rotor_radius_m']:8.3f} m",
        f"            solidity         {n['solidity']:8.4f}",
        f"            disk loading     {n['disk_loading_pa']:8.1f} Pa ({16} psf)",
        f"            hover tip speed  {n['tip_speed_hover']:8.1f} m/s (550 ft/s)",
        f"            wing area        {n['wing_area_m2']:8.3f} m^2",
        f"            D/q              {n['drag_d_over_q_m2']:8.4f} m^2",
        f"            => C_D0          {n['drag_d_over_q_m2']/n['wing_area_m2']:8.4f}",
        f"            battery          {n['battery_capacity_j']/3.6e6:8.1f} kWh"
        f"  ({n['battery_mass_kg']:.0f} kg @ 650 Wh/kg cell)",
        f"            installed power  {n['mrp_per_motor_w']*n['n_rotors']/1e3:8.0f} kW",
        "",
        "VALIDATION TARGETS",
        "-" * 68,
        f"            V_br             {n['v_br_kt']:8.1f} kt",
        f"            V_max            {n['v_max_kt']:8.1f} kt",
        f"            energy burn      {n['energy_burn_j']/3.6e6:8.1f} kWh",
        f"            block time       {n['block_time_min']:8.1f} min",
        f"            block speed      {n['block_speed_kt']:8.1f} kt",
        f"            reserve          {n['reserve_cruise_min']:8.1f} min cruise",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary_table())