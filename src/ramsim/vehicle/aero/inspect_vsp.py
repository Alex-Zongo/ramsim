"""
Read an OpenVSP .vsp3 and print what is actually in it.

Run this BEFORE any sweep, on any geometry, including one you think you know.
The things that silently ruin a polar are all visible here: what units the file
is in, which geoms are lifting surfaces versus bodies versus rotors, whether
control surfaces exist at all, and what the reference area really is.

    # with the OpenVSP python env (see ENVIRONMENT.md):
    python -m ramsim.vehicle.aero.inspect_vsp                  # every model
    python -m ramsim.vehicle.aero.inspect_vsp jobys4evtol      # one of them
    python -m ramsim.vehicle.aero.inspect_vsp path/to/x.vsp3   # any file

This module imports `openvsp`, which the simulator's environment does NOT have
and does not need. It is a developer tool, kept beside the geometry it reads;
nothing in ramsim imports it.
"""
from __future__ import annotations

import os
import sys

# How each geom type should enter a VSPAERO solve. "thin" = a lifting surface
# carrying a Kutta condition; "thick" = a closed body; None = keep it out.
#
# Rotors are kept OUT deliberately. These geometries model them as solid,
# non-rotating blades. A vortex-lattice solve of a static blade is wrong (no
# rotation, no inflow, wrong incidence) and expensive, and our own rotor model
# supplies thrust and power anyway. What the sweep wants from VSPAERO is the
# AIRFRAME polar.
ROLE = {"Wing": "thin", "Fuselage": "thick", "Stack": "thick", "Pod": "thick",
        "Propeller": None, "Disk": None, "BodyOfRevolution": "thick"}

# Geoms whose NAME says they are landing gear. In the RAM6 concept the gear is
# built out of Wing geoms, which would otherwise be swept up as lifting
# surfaces and silently add lift and induced drag to a clean-configuration
# polar.
GEAR_HINTS = ("gear", "wheel", "strut")


def role_of(type_name: str, geom_name: str):
    """(role, why) for one geom."""
    low = geom_name.lower()
    if any(h in low for h in GEAR_HINTS):
        return None, "name says landing gear"
    r = ROLE.get(type_name, "thick")
    if r is None:
        return None, "rotor: solid blades, excluded by design"
    return r, ""


def report(path: str, units: str = "?") -> None:
    import openvsp as vsp

    vsp.ClearVSPModel()
    vsp.ReadVSPFile(path)
    print("=" * 74)
    print("%s   [units: %s]" % (os.path.basename(path), units))
    print("=" * 74)

    thin, thick, off, nss = [], [], [], 0
    for gid in vsp.FindGeoms():
        t, n = vsp.GetGeomTypeName(gid), vsp.GetGeomName(gid)
        r, why = role_of(t, n)
        {"thin": thin, "thick": thick, None: off}[r].append((n, t, why))
        nss += len(vsp.GetSubSurfIDVec(gid))

        def p(name, grp):
            try:
                return vsp.GetParmVal(gid, name, grp)
            except Exception:
                return float("nan")

        if t == "Wing":
            print("  WING  %-16s span=%8.3f area=%9.3f AR=%6.3f mac=%6.3f"
                  % (n, p("TotalSpan", "WingGeom"), p("TotalArea", "WingGeom"),
                     p("TotalAR", "WingGeom"), p("TotalChord", "WingGeom")))
        elif t == "Propeller":
            print("  PROP  %-16s diam=%8.3f blades=%g"
                  % (n, p("Diameter", "Design"), p("NumBlade", "Design")))
        elif t in ("Fuselage", "Stack", "Pod"):
            print("  BODY  %-16s length=%8.3f  (%s)"
                  % (n, p("Length", "Design"), t))

    print("-" * 74)
    for label, items in (("thin  (lifting)", thin), ("thick (bodies) ", thick),
                         ("EXCLUDED       ", off)):
        if items:
            print("  %s : %s" % (label, ", ".join(
                "%s%s" % (n, " [%s]" % why if why else "") for n, _, why in items)))
    print("  control surfaces: %s"
          % ("%d subsurfaces" % nss if nss else
             "NONE -- no control derivatives can come from this file"))


def main(argv) -> int:
    from ramsim.vehicle import aero

    args = argv[1:]
    if not args:
        args = aero.models()
    for a in args:
        if a.endswith(".vsp3"):
            report(a)
            continue
        try:
            m = aero.verify(a)
        except aero.VspModelError as e:
            print("!! %s" % e)
            continue
        report(m.path, m.units)
        print("  %s, %s (%s)" % (m.name, m.author, m.year))
        print("  source: %s" % m.source_url)
        print("  licence: %s" % m.licence)
        for c in m.caveats:
            print("  - %s" % c)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
