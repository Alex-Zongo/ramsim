"""
Weight and balance: mass, centre of gravity and inertia from a loading.

    from ramsim.vehicle.mass import WeightBalance, joby_layout
    wb = WeightBalance.joby(layout)              # layout from the mesh manifest
    r = wb.evaluate(Loading(pilot=True, pax=4, cargo_kg=0, battery_kwh=198))
    r.mass_kg, r.cg_m, r.inertia_body, r.x_cg_aft_of_ref_m
    SixDOF(table, **r.sixdof_kwargs())

WHY THIS EXISTS

The aero table's mass block is a uniform-density estimate: OpenVSP spreads
the gross mass evenly through the enclosed volume, so the fuselage (70% of
the volume) carries 70% of the mass and the battery, motors and people are
nowhere in particular. Its CG sets the static margin, the trim deflection and
the hover thrust split; its inertia sets every rotational frequency. Neither
can move when the loading moves, which is the thing an operator actually
changes from one flight to the next.

This module builds the mass up from components instead, each at a station
on the geometry, so a loading -- battery size, who is sitting where, how much
cargo -- moves the CG and the inertia the way it would on the aircraft.

WHERE THE NUMBERS COME FROM (and what is assumed)

  Group split  [NASA-6TR] Jeong et al. 2024, Table 6, full-electric column:
               the NDARC weight statement for a six-tiltrotor of this class.
               Used as FRACTIONS of the airframe (empty minus battery), not as
               absolute masses -- that vehicle is 3010 kg, not Joby-sized.
  Empty, MTOW  [JOBY] 2404 kg MTOW (5,300 lb) and a 453 kg (1,000 lb) design
               payload for pilot + 4. EMPTY IS DERIVED, not input:
               empty = MTOW - design payload = 1951 kg (Joby's quoted
               4,300 lb / 1950 kg agrees). Everything that is not payload is
               in it, battery included.
  Occupant     453 kg / 5 seats = 90.6 kg, the published payload spread over
               the published seats. Comparable to FAA AC 120-27 standard
               average adult weights with carry-on; replace with a survey
               value for a specific operation.
  Battery      mass = kWh / pack specific energy. Pack level is a STUDY
               PARAMETER over 250-400 Wh/kg, default 300. For reference Joby's
               S4 sheet quotes 288 Wh/kg cell / 235 Wh/kg pack, i.e. below
               the study range; `config.BATTERY_TECH["current"]` is 210.
               Because empty is fixed, the pack density decides how much of
               the empty mass is airframe: airframe = empty - kWh_ref / (Wh/kg).
  Battery      FOUR packs, two per wing side [AOPA 2023: "four liquid-cooled
  location     battery packs, two in each wing"; Osinto 2023, from Joby's
               investor slides: "wings / forward nacelles"]. Default here:
               one pack per side in the inboard wing box (between the
               fuselage side and the inboard nacelle) and one in the fixed
               aft section of the inboard nacelle, under the wing. Exact
               stations are NOT published; `Layout.battery_mode` switches to
               "wing" (both in the wing box) or "floor" (under the cabin
               floor, the earlier assumption) for comparison.
  Stations     ASSUMED. Seat rows, cargo bay and battery position are placed on
               the fuselage by fraction of its length; Joby publishes none of
               them. Motors and rotors sit on the hubs and nacelles the
               geometry does carry. Every assumed station is a field of
               `Layout` and can be overridden.

THE CLOSURE THIS EXPOSES

With empty fixed at 1951 kg, a 198 kWh pack leaves an airframe (empty minus
battery) of 1159 kg at 250 Wh/kg, 1291 kg at 300 and 1456 kg at 400, i.e.
48-61% of MTOW, against NDARC's 57.5% for this class. NDARC's fraction is
reached at about 350 Wh/kg. At Joby's own 235 Wh/kg the airframe would be
45%. `closure()` reports these numbers rather than hiding them.

FRAME

Positions are in the OpenVSP frame, metres: x AFT, y right, z UP -- the frame
the aero table's CG and moment reference are already in. `inertia_body`
converts to body axes (x forward, y right, z down) for SixDOF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

__all__ = ["Layout", "Loading", "Component", "MassResult", "WeightBalance",
           "NASA_6TR_E_GROUPS_LB", "layout_from_manifest"]

G = 9.80665
LB = 0.45359237

# [NASA-6TR] Table 6, full-electric column, lb. Rows as printed.
NASA_6TR_E_GROUPS_LB = {
    "design_gross": 6636.0,
    "weight_empty": 5424.0,
    "wing_group": 444.0,          # front wing + V-tail ("rear wing") together
    "rotor_group": 300.0,
    "fuselage_group": 554.5,
    "alighting_gear": 332.2,
    "nacelle": 100.7,             # "engine section/nacelle"
    "engine_system": 438.3,       # motors (+ ESC)
    "battery": 1608.8,            # "fuel system (+fuel)"
    "drive_system": 223.7,
    "flight_controls": 467.4,
    "hydraulic": 149.3,
    "electric": 87.8,
    "system_and_equip": 1042.2,   # group total; the three rows above are part
}
# [NASA-6TR] Table 5: front wing 124.8 sq ft, rear wing (V-tail) 39.8 sq ft.
_FRONT_WING_SHARE = 124.8 / (124.8 + 39.8)


def _airframe_fractions() -> Dict[str, float]:
    """Each group as a fraction of the airframe (empty minus battery).

    Table 6 is a PARTIAL statement: the listed system rows fall 337.7 lb short
    of their own group total, and the three group totals fall 379.6 lb short
    of weight empty. Both remainders are kept, as `other_equipment` and
    `unitemised`, rather than silently renormalising them away.
    """
    t = NASA_6TR_E_GROUPS_LB
    airframe = t["weight_empty"] - t["battery"]
    listed_sys = t["flight_controls"] + t["hydraulic"] + t["electric"]
    groups = {
        "wing": t["wing_group"] * _FRONT_WING_SHARE,
        "tail": t["wing_group"] * (1.0 - _FRONT_WING_SHARE),
        "rotors": t["rotor_group"],
        "fuselage": t["fuselage_group"],
        "landing_gear": t["alighting_gear"],
        "nacelles": t["nacelle"],
        "motors": t["engine_system"],
        "drive": t["drive_system"],
        "flight_controls": t["flight_controls"],
        "hydraulic": t["hydraulic"],
        "electric": t["electric"],
        "other_equipment": t["system_and_equip"] - listed_sys,
    }
    groups["unitemised"] = airframe - sum(groups.values())
    return {k: v / airframe for k, v in groups.items()}


AIRFRAME_FRACTIONS = _airframe_fractions()


# ---------------------------------------------------------------------------
@dataclass
class Layout:
    """Where things are. OpenVSP frame, metres (x aft, y right, z up).

    Geometric fields come from the geometry (see `layout_from_manifest`);
    the `*_frac` fields are ASSUMED stations along the fuselage, expressed as
    a fraction of its length from the nose, because no source states them.
    """
    fus_x: Tuple[float, float]            # nose, tail
    fus_halfwidth: float
    fus_z: Tuple[float, float]            # bottom, top
    wing_x: Tuple[float, float]           # bbox fore/aft (incl. sweep)
    wing_span: float
    wing_z: float
    tail_x: Tuple[float, float]
    tail_span: float
    tail_z: float
    # rotors: list of (name, x, y, z) hub centres, both sides listed
    hubs: List[Tuple[str, float, float, float]]
    # nacelles: list of (name, x_centroid, y, z, length) -- one per rotor
    nacelles: List[Tuple[str, float, float, float, float]]
    moment_ref_x: float                   # aero table's 25% MAC, metres
    mac: float
    # tilt hinge per rotor (name -> (x, y, z)), OpenVSP frame; None = hub
    hinges: Optional[Dict[str, Tuple[float, float, float]]] = None
    # ---- ASSUMED stations ----
    # Seats moved forward 2026-11-10 (was pilot 0.22, rows 0.36 / 0.50, a
    # 1.0 m pitch) once the rotors were in the model: their normal force put
    # the power-on neutral point 0.18 MAC further forward, and the full-load
    # CG behind it. Pitch is now 0.90 m pilot-to-row-1 and 0.86 m between
    # rows -- still generous for forward-facing seats -- and the cabin moves
    # 0.2-0.3 m toward the wing.
    pilot_frac: float = 0.21
    row_fracs: Tuple[float, float] = (0.335, 0.455)  # two pax rows, 2 abreast
    seat_z_above_floor: float = 0.30
    floor_z_frac: float = 0.22            # cabin floor, fraction of fus height
    cargo_frac: float = 0.62
    # Battery: 4 packs. "wing_nacelle" (default): per side, one in the
    # inboard wing box and one in the fixed section of the inboard nacelle.
    # "wing": both per side in the wing box. "floor": one slab under the
    # cabin floor (the earlier assumption, kept for comparison).
    battery_mode: str = "wing_nacelle"
    # Wing-box pack centroid, MAC aft of the 25%-MAC ref: 0.12 puts it at
    # 37% chord, the middle of a box between spars at 15% and 60% chord.
    # (Was 0.36, i.e. 61% chord -- on the rear spar, which no pack can be.)
    battery_box_x_mac: float = 0.12
    battery_frac: float = 0.42            # "floor" mode: centroid along fuselage
    battery_z_frac: float = 0.10
    gear_frac: float = 0.52
    systems_frac: float = 0.30            # avionics / FCC / furnishings

    @property
    def fus_len(self):
        return self.fus_x[1] - self.fus_x[0]

    def at(self, frac):
        return self.fus_x[0] + frac * self.fus_len

    def z_at(self, frac):
        return self.fus_z[0] + frac * (self.fus_z[1] - self.fus_z[0])


def layout_from_manifest(manifest: dict, aero_meta: dict) -> Layout:
    """Build a Layout from the viewer's mesh manifest and the table's meta.

    The manifest is in the viewer frame (X span, Y up, Z aft); this converts
    to the OpenVSP frame, x = Z, y = X, z = Y.
    """
    comps = {}
    for c in manifest["components"]:
        comps.setdefault(c["name"], []).append(c)

    def box(name):
        b = comps[name][0]["bbox_m"]
        # viewer (X, Y, Z) -> vsp (x=Z, y=X, z=Y)
        return ((b[0][2], b[1][2]), (b[0][0], b[1][0]), (b[0][1], b[1][1]))

    fx, fy, fz = box([n for n in comps if "fuselage" in n.lower()][0])
    wing_name = (aero_meta.get("geometry") or {}).get("wing") \
        or [n for n in comps if "wing" in n.lower()][0]
    wx, wy, wz = box(wing_name)
    tail_name = [n for n in comps
                 if "tail" in n.lower() and not n.lower().startswith("engine")][0]
    tx, ty, tz = box(tail_name)

    hubs = []
    for r in manifest["rotors"]:
        X, Y, Z = r["centre_m"]
        hubs.append((r["name"], Z, X, Y))

    # One nacelle record per rotor: the body nearest each hub, by y then x.
    bodies = [c for c in manifest["components"]
              if c.get("role") == "body" and "fuselage" not in c["name"].lower()]
    nac = []
    for name, hx, hy, hz in hubs:
        same = [c for c in bodies
                if (c["centroid_m"][0] > 0) == (hy > 0)
                and abs(c["centroid_m"][0] - hy) < 0.6]
        if not same:
            nac.append((name, hx + 0.6, hy, hz, 1.2))
            continue
        # A nacelle split fore/aft (tilting front, fixed rear) is one nacelle.
        near = min(abs(c["centroid_m"][2] - hx) for c in same)
        grp = [c for c in same if abs(c["centroid_m"][2] - hx) < near + 1.6]
        z0 = min(c["bbox_m"][0][2] for c in grp)
        z1 = max(c["bbox_m"][1][2] for c in grp)
        nac.append((name, 0.5 * (z0 + z1), hy,
                    sum(c["centroid_m"][1] for c in grp) / len(grp), z1 - z0))

    hinges = {}
    for tg in manifest.get("tilt_groups") or []:
        X, Y, Z = tg["hinge_m"]
        hinges[tg["rotor"]] = (Z, X, Y)
    g = aero_meta.get("geometry") or {}
    to_m = g.get("to_metres", 1.0)
    return Layout(
        hinges=hinges or None,
        fus_x=fx, fus_halfwidth=0.5 * (fy[1] - fy[0]), fus_z=fz,
        wing_x=wx, wing_span=wy[1] - wy[0], wing_z=0.5 * (wz[0] + wz[1]),
        tail_x=tx, tail_span=ty[1] - ty[0], tail_z=0.5 * (tz[0] + tz[1]),
        hubs=hubs, nacelles=nac,
        moment_ref_x=(aero_meta.get("moment_reference") or {}).get("x", 0.0)
        * to_m,
        mac=g.get("mac_m", 1.0))


# ---------------------------------------------------------------------------
@dataclass
class Loading:
    """What is aboard for one flight."""
    pilot: bool = True
    pax: int = 4                       # 0..4, filled front row first
    cargo_kg: float = 0.0
    battery_kwh: float = 198.0         # build_joby's calibrated pack
    occupant_kg: float = 453.0 / 5     # published payload / published seats
    # None = the WeightBalance reference density, so a loading does not
    # silently re-close the airframe. Study range 250-400 Wh/kg.
    pack_wh_per_kg: Optional[float] = None
    label: str = ""

    def battery_kg_at(self, ref_wh_per_kg: float) -> float:
        return 1000.0 * self.battery_kwh / (self.pack_wh_per_kg or ref_wh_per_kg)


@dataclass
class Component:
    name: str
    group: str                          # structure / propulsion / systems / battery / payload
    mass_kg: float
    pos: Tuple[float, float, float]     # VSP frame, m
    size: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # box dims for own inertia


@dataclass
class MassResult:
    mass_kg: float
    cg_m: Tuple[float, float, float]                     # VSP frame
    inertia_vsp: Dict[str, float]                        # about CG, VSP axes
    components: List[Component]
    loading: Loading
    layout: Layout
    mtow_kg: float
    hover: dict = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def x_cg_aft_of_ref_m(self):
        return self.cg_m[0] - self.layout.moment_ref_x

    @property
    def cg_frac_mac(self):
        """CG as a fraction of MAC aft of the table's 25%-MAC reference."""
        return self.x_cg_aft_of_ref_m / self.layout.mac

    @property
    def inertia_body(self):
        """Body axes, x fwd / y right / z down. Diagonal terms are unchanged
        by the axis flips; Ixz = sum m x z picks up two sign flips and keeps
        its sign; Ixy and Iyz each pick up one."""
        I = self.inertia_vsp
        return {"Ixx": I["Ixx"], "Iyy": I["Iyy"], "Izz": I["Izz"],
                "Ixz": I["Ixz"], "Ixy": -I["Ixy"], "Iyz": -I["Iyz"]}

    def sixdof_kwargs(self, rotors: bool = True):
        """Keyword arguments for SixDOF. With rotors=True (default) the six
        rotors are resolved at their hubs (ramsim.vehicle.rotor); False
        gives the airframe alone with thrust at the CG -- 'power off' in
        stability terms."""
        kw = {"mass_kg": self.mass_kg, "inertia": self.inertia_body,
              "x_cg_aft_of_ref_m": self.x_cg_aft_of_ref_m, "cg_m": self.cg_m}
        if rotors:
            from ramsim.vehicle.rotor import RotorSet
            kw["rotors"] = RotorSet.from_layout(self.layout)
        return kw

    def by_group(self):
        out = {}
        for c in self.components:
            out[c.group] = out.get(c.group, 0.0) + c.mass_kg
        return out


# ---------------------------------------------------------------------------
class WeightBalance:
    """Component buildup on a Layout. See the module docstring."""

    PACK_RANGE_WH_PER_KG = (250.0, 400.0)

    def __init__(self, layout: Layout, mtow_kg: float = 2404.0,
                 design_payload_kg: float = 453.0,
                 ref_battery_kwh: float = 198.0,
                 ref_pack_wh_per_kg: float = 300.0,
                 thrust_per_rotor_max_n: float = 7000.0,
                 empty_kg: Optional[float] = None):
        self.layout = layout
        self.mtow_kg = mtow_kg
        self.design_payload_kg = design_payload_kg
        # Empty is what is left of MTOW once the design payload is off.
        self.empty_kg = (mtow_kg - design_payload_kg) if empty_kg is None \
            else empty_kg
        # The airframe (empty minus battery) is FIXED by the reference pack:
        # a bigger battery adds mass, it does not shrink the structure.
        self.ref_battery_kwh = ref_battery_kwh
        self.ref_pack_wh_per_kg = ref_pack_wh_per_kg
        self.ref_battery_kg = 1000.0 * ref_battery_kwh / ref_pack_wh_per_kg
        self.airframe_kg = self.empty_kg - self.ref_battery_kg
        self.t_max = thrust_per_rotor_max_n
        if self.airframe_kg <= 0:
            raise ValueError("reference battery outweighs the empty aircraft")

    @classmethod
    def joby(cls, layout: Layout, **kw):
        return cls(layout, **kw)

    # ------------------------------------------------------------- closure
    def closure(self) -> dict:
        nasa = NASA_6TR_E_GROUPS_LB
        frac_nasa = (nasa["weight_empty"] - nasa["battery"]) / nasa["design_gross"]
        lo, hi = self.PACK_RANGE_WH_PER_KG
        band = {"%g" % d: (self.empty_kg - 1000.0 * self.ref_battery_kwh / d)
                / self.mtow_kg for d in (lo, 300.0, hi, 235.0)}
        return {
            "empty_kg": self.empty_kg,
            "ref_pack_wh_per_kg": self.ref_pack_wh_per_kg,
            "battery_kg": self.ref_battery_kg,
            "airframe_frac_by_pack_wh_per_kg": band,
            "airframe_kg": self.airframe_kg,
            "airframe_frac_of_mtow": self.airframe_kg / self.mtow_kg,
            "nasa_airframe_frac_of_dgw": frac_nasa,
            "airframe_kg_at_nasa_frac": frac_nasa * self.mtow_kg,
            "implied_pack_wh_per_kg_at_nasa_frac":
                None if self.empty_kg <= frac_nasa * self.mtow_kg else
                1000.0 * self.ref_battery_kwh / (self.empty_kg - frac_nasa * self.mtow_kg),
        }

    # ---------------------------------------------------------- components
    def components(self, ld: Loading) -> List[Component]:
        L, A = self.layout, self.airframe_kg
        f = AIRFRAME_FRACTIONS
        C: List[Component] = []
        fl, hw = L.fus_len, L.fus_halfwidth
        fh = L.fus_z[1] - L.fus_z[0]

        # ---- structure ----
        wc = 0.5 * (L.wing_x[0] + L.wing_x[1])
        C.append(Component("wing", "structure", A * f["wing"],
                           (wc, 0.0, L.wing_z),
                           (L.wing_x[1] - L.wing_x[0], L.wing_span, 0.25)))
        tc = 0.5 * (L.tail_x[0] + L.tail_x[1])
        C.append(Component("V-tail", "structure", A * f["tail"],
                           (tc, 0.0, L.tail_z),
                           (L.tail_x[1] - L.tail_x[0], L.tail_span, 1.0)))
        # Fuselage structure: the shell's mass sits forward of the box
        # centre because the tail cone tapers; 45% of length is the
        # conventional estimate.
        C.append(Component("fuselage", "structure", A * f["fuselage"],
                           (L.at(0.45), 0.0, 0.5 * (L.fus_z[0] + L.fus_z[1])),
                           (fl, 2 * hw, fh)))
        C.append(Component("landing gear", "structure", A * f["landing_gear"],
                           (L.at(L.gear_frac), 0.0, L.fus_z[0] + 0.1)))

        # ---- propulsion, split evenly over the rotors ----
        n = len(L.hubs)
        per_rotor = {
            "rotor": A * f["rotors"] / n,
            "motor": A * f["motors"] / n,
            "nacelle": A * (f["nacelles"] + f["drive"]) / n,
            # NDARC's flight-control group on a collective-controlled
            # tiltrotor is dominated by rotor controls and tilt actuators.
            # Half to the nacelles, half to the fuselage: an assumption.
            "rotor controls": A * 0.5 * f["flight_controls"] / n,
        }
        for (name, hx, hy, hz), nc in zip(L.hubs, L.nacelles):
            _, nx, ny, nz, nlen = nc
            C.append(Component("rotor " + name, "propulsion",
                               per_rotor["rotor"], (hx, hy, hz)))
            # motor directly behind the hub
            C.append(Component("motor " + name, "propulsion",
                               per_rotor["motor"], (hx + 0.35, hy, hz)))
            C.append(Component("nacelle " + name, "propulsion",
                               per_rotor["nacelle"] + per_rotor["rotor controls"],
                               (nx, ny, nz), (nlen, 0.4, 0.4)))

        # ---- systems ----
        sys_kg = A * (0.5 * f["flight_controls"] + f["hydraulic"]
                      + f["electric"] + f["other_equipment"] + f["unitemised"])
        C.append(Component("systems & furnishings", "systems", sys_kg,
                           (L.at(L.systems_frac), 0.0, L.z_at(0.5)),
                           (0.4 * fl, 2 * hw, 0.6 * fh)))

        # ---- battery: four packs ----
        C.extend(self.battery_packs(ld.battery_kg_at(self.ref_pack_wh_per_kg)))

        # ---- payload ----
        seat_z = L.z_at(L.floor_z_frac) + L.seat_z_above_floor
        if ld.pilot:
            C.append(Component("pilot", "payload", ld.occupant_kg,
                               (L.at(L.pilot_frac), 0.0, seat_z)))
        seats = [(L.row_fracs[0], -0.4), (L.row_fracs[0], 0.4),
                 (L.row_fracs[1], -0.4), (L.row_fracs[1], 0.4)]
        for i in range(max(0, min(int(ld.pax), 4))):
            fr, y = seats[i]
            C.append(Component("pax %d" % (i + 1), "payload", ld.occupant_kg,
                               (L.at(fr), y, seat_z)))
        if ld.cargo_kg > 0:
            C.append(Component("cargo", "payload", ld.cargo_kg,
                               (L.at(L.cargo_frac), 0.0, L.z_at(0.35)),
                               (0.12 * fl, 1.4 * hw, 0.4 * fh)))
        return C

    def battery_packs(self, kg: float) -> List[Component]:
        L = self.layout
        fl, hw = L.fus_len, L.fus_halfwidth
        fh = L.fus_z[1] - L.fus_z[0]
        if L.battery_mode == "floor":
            return [Component("battery (floor)", "battery", kg,
                              (L.at(L.battery_frac), 0.0, L.z_at(L.battery_z_frac)),
                              (0.35 * fl, 1.6 * hw, 0.15 * fh))]
        # inboard wing nacelle: the one nearest the centreline on the wing
        wing_nac = [n for n in L.nacelles
                    if L.wing_x[0] - 2.0 < n[1] < L.wing_x[1] and n[2] > 0]
        ynac = min(n[2] for n in wing_nac) if wing_nac else 0.45 * L.wing_span / 2
        xbox = L.moment_ref_x + L.battery_box_x_mac * L.mac
        packs = []
        if L.battery_mode == "wing":
            stations = [("wing box inner", xbox, hw + 0.28 * (ynac - hw), L.wing_z,
                         (0.6, 0.5 * (ynac - hw), 0.18)),
                        ("wing box outer", xbox - 0.08, hw + 0.75 * (ynac - hw),
                         L.wing_z, (0.55, 0.45 * (ynac - hw), 0.16))]
        elif L.battery_mode == "wing_nacelle":
            n1 = min(wing_nac, key=lambda n: n[2])
            _, nx, ny, nz, nlen = n1
            # fixed (non-tilting) aft section of the nacelle: aft of the
            # tilt break, which is 25% of nacelle length behind the hub
            x0 = (nx - 0.5 * nlen) + 0.25 * nlen
            x1 = nx + 0.5 * nlen
            stations = [("wing box", xbox, hw + 0.5 * (ynac - hw), L.wing_z,
                         (0.6, 0.85 * (ynac - hw), 0.18)),
                        ("inboard nacelle", 0.5 * (x0 + x1), ny, nz - 0.05,
                         (0.9 * (x1 - x0), 0.35, 0.35))]
        else:
            raise ValueError("battery_mode must be wing_nacelle, wing or floor")
        for side in (+1, -1):
            for name, x, y, z, size in stations:
                packs.append(Component("battery %s %s" % (name, "R" if side > 0 else "L"),
                                       "battery", kg / 4.0, (x, side * y, z), size))
        return packs

    # ------------------------------------------------------------ evaluate
    def evaluate(self, ld: Loading) -> MassResult:
        C = self.components(ld)
        m = sum(c.mass_kg for c in C)
        cg = tuple(sum(c.mass_kg * c.pos[k] for c in C) / m for k in range(3))
        I = {"Ixx": 0.0, "Iyy": 0.0, "Izz": 0.0,
             "Ixy": 0.0, "Ixz": 0.0, "Iyz": 0.0}
        for c in C:
            x, y, z = (c.pos[k] - cg[k] for k in range(3))
            a, b, h = c.size
            mm = c.mass_kg
            # own inertia of a uniform box, plus parallel axis
            I["Ixx"] += mm * (b * b + h * h) / 12.0 + mm * (y * y + z * z)
            I["Iyy"] += mm * (a * a + h * h) / 12.0 + mm * (x * x + z * z)
            I["Izz"] += mm * (a * a + b * b) / 12.0 + mm * (x * x + y * y)
            I["Ixy"] += mm * x * y
            I["Ixz"] += mm * x * z
            I["Iyz"] += mm * y * z
        notes = []
        if m > self.mtow_kg + 0.5:
            notes.append("over MTOW by %.0f kg" % (m - self.mtow_kg))
        r = MassResult(mass_kg=m, cg_m=cg, inertia_vsp=I, components=C,
                       loading=ld, layout=self.layout, mtow_kg=self.mtow_kg,
                       notes=notes)
        r.hover = self.hover_split(m, cg[0])
        if not r.hover["feasible"]:
            notes.append("CG outside the hover thrust envelope")
        return r

    # --------------------------------------------------------------- hover
    def rotor_stations(self):
        """Distinct rotor x stations (pairs), and how many rotors at each."""
        xs = {}
        for _, hx, _, _ in self.layout.hubs:
            k = round(hx, 3)
            xs[k] = xs.get(k, 0) + 1
        return sorted(xs.items())

    def hover_split(self, mass_kg: float, x_cg: float) -> dict:
        """Static hover thrust per rotor at this mass and CG.

        Two equations (vertical force, pitching moment) over three rotor
        pairs: under-determined, so this returns the minimum-norm split --
        what a pseudo-inverse allocator would command -- and, separately, the
        CG range over which ANY split exists with every rotor between zero
        and its thrust limit. Thrust is taken as vertical through the hub;
        rotor torque, tilt and the wing are ignored. It is a feasibility
        check on the CG, not a hover model.
        """
        st = self.rotor_stations()
        W = mass_kg * G
        xs = [x - x_cg for x, _ in st]
        ns = [n for _, n in st]
        # min ||T||^2 over pair thrusts T_i (per rotor t_i = T_i / n_i)
        # s.t. sum T_i = W, sum T_i x_i = 0. Weighted so it minimises per-ROTOR
        # thrust: T_i = n_i (a + b x_i).
        s0 = sum(ns)
        s1 = sum(n * x for n, x in zip(ns, xs))
        s2 = sum(n * x * x for n, x in zip(ns, xs))
        det = s0 * s2 - s1 * s1
        a = W * s2 / det
        b = -W * s1 / det
        per_rotor = [a + b * x for x in xs]
        # Feasible CG range: extreme moment arms with 0 <= t <= t_max.
        lo, hi = self._cg_extreme(st, W, -1), self._cg_extreme(st, W, +1)
        feas = (lo is not None and hi is not None and lo <= x_cg <= hi
                and all(0.0 <= t <= self.t_max for t in per_rotor))
        return {"stations_x": [x for x, _ in st], "n_per_station": ns,
                "thrust_per_rotor_n": per_rotor,
                "equal_share_n": W / s0,
                "max_share": max(per_rotor) / (W / s0),
                "t_max_n": self.t_max,
                "cg_range_x": (lo, hi), "feasible": feas}

    def _cg_extreme(self, st, W, sign):
        """Most-aft (sign=+1) or most-forward CG that the rotors can hold:
        load the rotors at that end to t_max first."""
        order = sorted(st, key=lambda s: -sign * s[0])
        left, mom = W, 0.0
        for x, n in order:
            T = min(left, n * self.t_max)
            mom += T * x
            left -= T
            if left <= 1e-9:
                break
        if left > 1e-9:
            return None
        return mom / W
