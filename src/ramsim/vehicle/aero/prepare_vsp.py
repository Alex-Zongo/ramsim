"""
Turn a Hangar geometry into one that can actually be swept.

Neither of our .vsp3 files has a control surface, and both model rotors as
solid, non-rotating blades. Both are fixable IN CODE -- no GUI session, no
hand-edited file -- which matters because a scripted preparation is
reproducible and reviewable, while "I clicked some things in OpenVSP" is not.

    PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.prepare_vsp \\
        jobys4evtol --out build/joby_prepared.vsp3

WHAT IT DOES

  1. Adds control surfaces as SS_CONTROL subsurfaces on the lifting surfaces,
     positioned in normalised span (u) and chord fraction, then calls
     AutoGroupVSPAEROControlSurfaces() so VSPAERO can deflect each as a group.
     Without a control group VSPAERO has nothing to perturb and the sweep
     cannot produce control derivatives.

  2. Switches rotors to one of three treatments:

     disk     PROP_DISK. An actuator disk: a pressure jump across a circle,
              which is what a VLM can represent honestly and cheaply. Thrust
              and power come from OUR rotor model; the disk only tells the
              airframe that there is induced flow passing over it. This is the
              right choice for a cruise polar and for prop-wash-on-tail
              effects. Default.
     blades   PROP_BLADES, kept as geometry, for an unsteady rotating-blade
              analysis (VSPAERO_PROP_UNSTEADY). Orders of magnitude more
              expensive and only worth it for a specific question about blade
              loading or acoustics -- not for a sweep that must run thousands
              of points.
     off      Excluded from the analysis sets entirely. The clean airframe
              polar, nothing more.

  3. RIGS the lifting surfaces (incidence and linear washout), see RIGGING
     below. The downloaded Joby geometry carries a V-tail twisted 10.7 deg
     leading-edge-UP at the root, which pitches the aircraft nose-down so
     hard that no stable CG trims cruise with less than ~15 deg of
     ruddervator. That is a property of the third-party model, not of the
     aircraft, and it is corrected here, in code, with the reason recorded.

  4. Writes a NEW file. The downloaded geometry is never modified: it is
     third-party, hash-pinned in MANIFEST.json, and the pin is worthless if
     we mutate the file in place.

DESIGN NOTE. The control-surface layout below is a DEFAULT, not a claim about
the real aircraft. Neither author published hinge lines. Any derivative that
depends on these numbers is a derivative of our assumed layout, and that has
to be said out loud wherever such a number is used.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from dataclasses import dataclass

__all__ = ["ControlSurface", "Channel", "Rigging", "DEFAULT_LAYOUT",
           "DEFAULT_CHANNELS", "DEFAULT_RIGGING", "apply_rigging",
           "measure_incidence", "apply_tilt", "prepare", "main"]


@dataclass(frozen=True)
class ControlSurface:
    """One control surface, positioned by SPAN FRACTION.

    `eta` runs 0 at the root to 1 at the tip and is true fraction of
    semi-span, not the parametric u that OpenVSP uses internally. That
    distinction is the difference between a layout you can check against a
    three-view drawing and one you cannot: on the Joby wing, which has two
    panels of unequal span, eta 0.42..0.96 back-solves to u 0.499..0.733.
    OpenVSP does that conversion itself once EtaFlag is set.

    `chord_frac` is the fraction of local chord the surface occupies, hinged
    at its forward edge.
    """
    geom: str                 # which Wing geom, by name
    name: str
    eta_start: float
    eta_end: float
    chord_frac: float = 0.25

    def __post_init__(self):
        if not 0.0 <= self.eta_start < self.eta_end <= 1.0:
            raise ValueError("%s: need 0 <= eta_start < eta_end <= 1"
                             % self.name)
        if not 0.0 < self.chord_frac < 1.0:
            raise ValueError("%s: chord_frac must be in (0, 1)" % self.name)


@dataclass(frozen=True)
class Channel:
    """One control CHANNEL: a set of surfaces driven as a unit.

    `symmetric` is the physical question -- do both sides deflect the same
    way (flaperon as a flap, pitch) or opposite ways (roll, yaw)? It is NOT
    the gain sign, because VSPAERO applies a gain to each symmetric
    reflection and the mirrored surface already carries a sign flip of its
    own. Gains of (+1, +1) therefore give a MIXED deflection, and (+1, -1)
    the clean symmetric one. That is measured, not assumed: at 10 deg on the
    Joby wing, (+1, -1) leaves Cl = +7e-5 and Cn = -6e-5 -- zero to solver
    noise -- while (+1, +1) leaves Cl = +0.022 and shifts Cm by -0.13.

    A channel may drive SEVERAL surfaces. The Joby pitch channel moves all
    three ruddervator segments together, which is what makes it a pitch
    channel rather than three surfaces nobody has mixed.
    """
    name: str
    surfaces: tuple
    symmetric: bool

    @property
    def gains(self):
        return (1.0, -1.0) if self.symmetric else (1.0, 1.0)

    @property
    def surface(self):
        """Back-compatible single name, for a one-surface channel."""
        return self.surfaces[0]


@dataclass(frozen=True)
class Rigging:
    """Incidence of one lifting surface: `root_deg` at the root, falling
    linearly with span fraction by `washout_deg` to the tip. Leading edge up
    is positive. Applied as the absolute Twist of every cross-section (about
    its own quarter chord), so it REPLACES whatever twist the file had."""
    geom: str
    root_deg: float
    washout_deg: float = 0.0
    why: str = ""

    def at(self, eta: float) -> float:
        return self.root_deg - self.washout_deg * eta


# RIGGING. What the files have, measured from the surface (CompPnt01, chord
# line LE->TE in the x-z plane), and what we set.
#
# JOBY wing    as downloaded: 5.57 deg at the root falling to 0 at eta 0.42,
#              0 outboard. Effective (area-weighted) about 1.5 deg, so the
#              cabin rides 7 deg nose-up at 112 kt and MTOW. Rigged to 6 deg
#              root / 4 deg tip, so the cabin is ~3 deg nose-up at 112 kt
#              (the traffic model's cruise speed) and about level by 145 kt. 2 deg of linear washout keeps the tip lightly
#              loaded, the conventional choice for roll control near stall.
# JOBY V-tail  as downloaded: 10.7 deg at the root, 0 at the tip -- leading
#              edge UP, which loads the tail upward and pitches nose-down.
#              Rigged UNTWISTED at +1.4 deg, solved from a two-incidence
#              probe (tail at 0 and -4 deg, wing rigged, alpha 0/2/4):
#              dCm/di_t = -0.0556 /deg, dCL/di_t = +0.0228 /deg about 25%
#              MAC. Zero ruddervator then trims the mid-loading CG at 112 kt.
#              Re-solve if the CG model or the wing rigging changes
#              (ENVIRONMENT.md, "Rigging").
#
# RAM6: no change; its tail is not known to be mis-rigged.
DEFAULT_RIGGING = {
    "jobys4evtol": (
        Rigging("WingGeom", 6.0, 2.0,
                "cabin ~3 deg nose-up at 112 kt, level near 145 kt; 2 deg "
                "linear washout"),
        Rigging("V-tail", 1.4, 0.0,
                "untwisted; incidence solved for zero ruddervator at the "
                "mid-loading CG (2223 kg, 0.174 MAC aft of ref), 112 kt, "
                "5000 ft, with the body Munk correction"),
    ),
    "ram6evtolconcept": (),
}


def _xsec_eta(vsp, gid):
    """Span fraction of each cross-section of a Wing geom, from the panel
    spans (XSec 0 is the root)."""
    xs = vsp.GetXSecSurf(gid, 0)
    n = vsp.GetNumXSec(xs)
    spans = [0.0]
    for i in range(1, n):
        spans.append(vsp.GetParmVal(vsp.GetXSecParm(vsp.GetXSec(xs, i), "Span")))
    tot = sum(spans)
    acc, out = 0.0, []
    for s in spans:
        acc += s
        out.append(acc / tot if tot else 0.0)
    return out


def apply_rigging(vsp, gid, rig: Rigging):
    xs = vsp.GetXSecSurf(gid, 0)
    for i, eta in enumerate(_xsec_eta(vsp, gid)):
        pid = vsp.GetXSecParm(vsp.GetXSec(xs, i), "Twist")
        if not pid:
            raise RuntimeError("%s xsec %d has no Twist parm" % (rig.geom, i))
        vsp.SetParmVal(pid, rig.at(eta))
    vsp.Update()


def measure_incidence(vsp, gid, n=101):
    """Local section incidence (deg, LE up +) against span fraction, read
    off the BUILT surface -- the check that a rigging actually took.

    Measured in the plane normal to the local span direction, so a V-tail
    panel at 35 deg dihedral reads its true section incidence rather than
    the smaller x-z projection (tan i_xz = tan i * cos dihedral)."""
    def le_te(u):
        te = vsp.CompPnt01(gid, 0, u, 0.0)
        le = min((vsp.CompPnt01(gid, 0, u, w / 100.0) for w in range(101)),
                 key=lambda p: p.x())
        return le, te
    rows = []
    for k in range(n):
        u = k / (n - 1.0)
        le, te = le_te(u)
        # one-sided difference, pointing into the loft, so the root and tip
        # do not take their span direction from the end caps
        if u <= 0.5:
            le0, le2 = le, le_te(min(1.0, u + 0.02))[0]
        else:
            le0, le2 = le_te(max(0.0, u - 0.02))[0], le
        dy, dz = le2.y() - le0.y(), le2.z() - le0.z()
        h = math.hypot(dy, dz)
        if h < 1e-9:
            continue          # end cap: no span direction
        ny, nz = -dz / h, dy / h          # normal to span, in the y-z plane
        cx, cy, cz = te.x() - le.x(), te.y() - le.y(), te.z() - le.z()
        cn = cy * ny + cz * nz
        rows.append((abs(le.y()), math.degrees(math.atan2(-cn, cx))))
    y0 = min(r[0] for r in rows)
    y1 = max(r[0] for r in rows)
    out = []
    for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
        y, inc = min(rows, key=lambda r: abs((r[0] - y0) / (y1 - y0) - eta))
        out.append((round((y - y0) / (y1 - y0), 3), round(inc, 3)))
    return out


# ---------------------------------------------------------------------------
# Layouts, per model, because the geoms are named differently AND because the
# two aircraft have genuinely different control surfaces.
#
# JOBY. Follows the manufacturer's published three-view drawings: TWO surfaces
# per wing side and THREE per V-tail side. In particular the wing has NO
# FLAPS. What an earlier version here called `flap_inbd` does not exist on the
# aircraft; both wing surfaces are flaperons, doing roll and direct lift
# together. Joby's own technology page states the propulsion arrangement (six
# tilting units, 0 deg cruise / 90 deg vertical) but says nothing about
# control surfaces, so the SEGMENT COUNT comes from the drawings and the exact
# span stations and chord fractions remain our estimate.
#
# RAM6. Its author published no control-surface information at all, so this is
# a generic layout on a generic research model and is labelled as such. It is
# deliberately NOT a copy of the Joby one: pretending two different aircraft
# have the same controls would make the second model useless as a check that
# the pipeline is not hard-coded to the first.
DEFAULT_LAYOUT = {
    "jobys4evtol": (
        # ENLARGED INWARD (2026-11-10). Was 0.42-0.68 / 0.70-0.96 and
        # 0.15-0.94 at 30% chord. The inboard flaperon now runs from the
        # fuselage side (eta 0.16) to the inboard nacelle (eta 0.43); the
        # outboard one from just outboard of that nacelle to the tip
        # nacelle. Ruddervators start at the tail-cone junction and take
        # 35% chord. Still two + three segments a side, as in Joby's
        # drawings; spans and chords remain our estimate.
        ControlSurface("WingGeom", "flaperon_inbd", 0.17, 0.40, 0.25),
        ControlSurface("WingGeom", "flaperon_outbd", 0.46, 0.96, 0.25),
        ControlSurface("V-tail", "ruddervator_inbd", 0.06, 0.36, 0.35),
        ControlSurface("V-tail", "ruddervator_mid", 0.38, 0.66, 0.35),
        ControlSurface("V-tail", "ruddervator_outbd", 0.68, 0.94, 0.35),
    ),
    "ram6evtolconcept": (
        ControlSurface("Wing", "flap_inbd", 0.15, 0.55, 0.30),
        ControlSurface("Wing", "aileron_outbd", 0.62, 0.92, 0.25),
        ControlSurface("VTail", "elevon", 0.25, 0.90, 0.30),
    ),
}

# What a controller actually drives. A channel may span SEVERAL surfaces: the
# Joby pitch channel moves all three ruddervator segments on each side
# together, which is what makes it a pitch channel rather than three separate
# surfaces nobody has mixed.
#
# A V-tail has no separate elevator and rudder. Symmetric deflection is pitch,
# antisymmetric is yaw, so the same surfaces appear in two channels; each is
# perturbed alone to get its derivatives and a mixer combines them.
DEFAULT_CHANNELS = {
    "jobys4evtol": (
        Channel("flaperon", ("flaperon_inbd", "flaperon_outbd"), True),
        Channel("roll", ("flaperon_inbd", "flaperon_outbd"), False),
        Channel("pitch", ("ruddervator_inbd", "ruddervator_mid",
                          "ruddervator_outbd"), True),
        Channel("yaw", ("ruddervator_inbd", "ruddervator_mid",
                        "ruddervator_outbd"), False),
    ),
    "ram6evtolconcept": (
        Channel("flap", ("flap_inbd",), True),
        Channel("aileron", ("aileron_outbd",), False),
        Channel("elevator", ("elevon",), True),
        Channel("rudder", ("elevon",), False),
    ),
}

GEAR_HINTS = ("gear", "wheel", "strut")


def _add_control_surface(vsp, gid, cs: ControlSurface) -> str:
    sid = vsp.AddSubSurf(gid, vsp.SS_CONTROL)
    vsp.SetSubSurfName(gid, sid, cs.name)

    # The parms live in the SUBSURFACE container, not the geom's. Passing gid
    # here finds nothing: GetParm returns "" and SetParmVal on "" is a no-op,
    # so the surface is silently created at OpenVSP's default extent
    # (u 0.4-0.6, 25% chord) and the layout below is quietly discarded. Hence
    # the lookup against sid, and hence the raise -- a mis-set hinge line is
    # not something to find out about from a plot.
    # EtaFlag switches the span parms from parametric u to true span
    # fraction. Set it FIRST: with it off, EtaStart/EtaEnd are outputs that
    # OpenVSP recomputes from u, and writing them has no effect at all.
    ef = vsp.GetParm(sid, "EtaFlag", "SS_Control")
    if not ef:
        raise RuntimeError("no EtaFlag on %s; this OpenVSP cannot position a "
                           "control surface by span fraction" % cs.name)
    vsp.SetParmVal(ef, 1.0)
    vsp.Update()
    want = {"EtaStart": cs.eta_start, "EtaEnd": cs.eta_end,
            "Length_C_Start": cs.chord_frac, "Length_C_End": cs.chord_frac}
    for parm, val in want.items():
        pid = vsp.GetParm(sid, parm, "SS_Control")
        if not pid:
            raise RuntimeError(
                "control surface %r: no parm %r in group SS_Control. The "
                "OpenVSP API changed; re-read GetSubSurfParmIDs before "
                "trusting any derivative from this file." % (cs.name, parm))
        vsp.SetParmVal(pid, val)
    vsp.Update()

    # Read the values back. SE_Const_Flag links the two chord parms, and a
    # parm can also be clamped by its own limits, so what we asked for and
    # what the surface is are two different questions.
    got = {k: vsp.GetParmVal(vsp.GetParm(sid, k, "SS_Control")) for k in want}
    bad = {k: (want[k], got[k]) for k in want if abs(want[k] - got[k]) > 1e-9}
    if bad:
        raise RuntimeError("control surface %r did not take the requested "
                           "extent (asked, got): %s" % (cs.name, bad))
    return sid


def _build_channels(vsp, channels):
    """Build one VSPAERO control group per channel, with explicit gains.

    NOT AutoGroupVSPAEROControlSurfaces(). Auto-grouping makes one group per
    surface with gains (+1, +1), which is physically a mixed deflection: on
    the Joby flap it produces a rolling moment and a large pitch shift
    instead of a lift increment. A control law needs channels that are
    separable, so they are built by hand and each one's gains are set.
    """
    for gid in list(vsp.GetControlSurfaceGroupIDVec()):
        vsp.DeleteVSPAEROControlSurfaceGroupByID(gid)
    vsp.Update()

    by_name = {}
    for g in vsp.FindGeoms():
        for sid in vsp.GetSubSurfIDVec(g):
            by_name[vsp.GetSubSurfName(sid)] = sid

    built = []
    for ch in channels:
        missing = [n for n in ch.surfaces if n not in by_name]
        if missing:
            raise KeyError("channel %r wants surfaces %s; have: %s"
                           % (ch.name, missing, ", ".join(sorted(by_name))))
        gi = vsp.CreateVSPAEROControlSurfaceGroup()
        gid = vsp.GetControlSurfaceGroupIDVec()[gi]
        vsp.SetVSPAEROControlGroupName(ch.name, gi)
        # Reflections 0 and 1 are the right and left copies of each surface.
        # Adding both, with their own gains, is what makes the channel a
        # channel rather than a half-wing.
        for n in ch.surfaces:
            for r in (0, 1):
                vsp.AddSubSurfToCSGroup(gid, by_name[n], r)
        vsp.Update()
        gain_for = dict(zip((0, 1), ch.gains))
        got = {}
        for pid in vsp.FindContainerParmIDs(gid):
            nm = vsp.GetParmName(pid)
            if nm.startswith("Surf_") and nm.endswith("_Gain"):
                r = int(nm.rsplit("_", 2)[1])
                vsp.SetParmVal(pid, gain_for[r])
                got[nm] = vsp.GetParmVal(pid)
        expect = 2 * len(ch.surfaces)
        if len(got) != expect:
            raise RuntimeError("channel %r drives %d surfaces so it needs %d "
                               "gains; the group has %d"
                               % (ch.name, len(ch.surfaces), expect, len(got)))
        vsp.Update()
        built.append({"name": ch.name, "surfaces": list(ch.surfaces),
                      "symmetric": ch.symmetric, "gains": list(ch.gains),
                      "active": list(vsp.GetActiveCSNameVec(gi))})
    return built


def _bbox(vsp, g):
    mn = vsp.GetGeomBBoxMin(g, 0, True)
    mx = vsp.GetGeomBBoxMax(g, 0, True)
    return ((mn.x(), mn.y(), mn.z()), (mx.x(), mx.y(), mx.z()))


def _tilt_hinge_vsp(vsp, nac):
    """Pivot station for a tilting unit, in OpenVSP coordinates.

    The nacelle runs along X with the propeller at its forward (low-X) end;
    the hinge is aft, where it meets the wing or V-tail. Taken as 20% of its
    length forward of the aft end, the same rule the mesh exporter uses, so
    the picture and the geometry pivot about the same point.
    """
    (x0, y0, z0), (x1, y1, z1) = _bbox(vsp, nac)
    return (x1 - 0.20 * (x1 - x0), 0.5 * (y0 + y1), 0.5 * (z0 + z1))


def _rot_y(d, phi):
    c, s = math.cos(phi), math.sin(phi)
    return (d[0] * c + d[2] * s, d[1], -d[0] * s + d[2] * c)


# Nacelles that are hinged part-way along, so only the forward section with
# the propeller rotates. Matched as a substring of the geom name; see
# export_mesh.TILT_SPLIT, which has to agree with this.
PARTIAL_TILT = ("engine1",)

# Break station for a partially-tilting nacelle, aft of the propeller hub as
# a fraction of the nacelle's length. Must match
# export_mesh.PARTIAL_CUT_AFT_OF_HUB, and a test checks that it does.
PARTIAL_CUT_AFT_OF_HUB = 0.25


def apply_tilt(vsp, tilt_deg, log=print, partial_names=PARTIAL_TILT):
    """Rotate every tilting unit -- nacelle AND propeller -- by `tilt_deg`.

    Y_Rel_Rotation alone is not enough. OpenVSP rotates a geom about its own
    origin, and `Origin` does not move that for a Stack (measured: setting it
    to 0.0 or 0.8 gives bit-identical bounding boxes). A nacelle's origin is
    its FORWARD end, so a bare rotation swings the pod down and away from the
    wing -- at 90 degrees engine1 ends up spanning z = -4.78 to 3.92 on an
    aircraft whose wing sits at z = 2.6 to 4.5.

    So each unit is rotated and then translated back by (I - R)(h - o), which
    holds the hinge h fixed while the geom turns about it. The propeller is
    carried along the same way, since its hub is a point on the unit.

    Sign is measured, not assumed: Y_Rel_Rotation = +tilt takes the thrust
    axis from (-1, 0, 0) through (-0.707, 0, +0.707) to (0, 0, +1), i.e.
    forward at 0 degrees and straight up at 90, read back from the
    BladeElement export's Normal.
    """
    props = [g for g in vsp.FindGeoms()
             if vsp.GetGeomTypeName(g) in ("Propeller", "Disk")]
    nacs = [g for g in vsp.FindGeoms()
            if vsp.GetGeomTypeName(g) == "Stack"
            and not any(h in vsp.GetGeomName(g).lower() for h in GEAR_HINTS)]
    if not props:
        return []

    def loc(g):
        return tuple(vsp.GetParmVal(vsp.GetParm(g, k, "XForm"))
                     for k in ("X_Location", "Y_Location", "Z_Location"))

    # Pair by proximity, greedily, one nacelle per propeller.
    cand = []
    for pi, pg in enumerate(props):
        for ni, ng in enumerate(nacs):
            d = sum((a - b) ** 2 for a, b in zip(loc(pg), loc(ng))) ** 0.5
            cand.append((d, pi, ni))
    cand.sort()
    taken_p, taken_n, pair = set(), set(), {}
    for d, pi, ni in cand:
        if pi in taken_p or ni in taken_n:
            continue
        taken_p.add(pi)
        taken_n.add(ni)
        pair[pi] = ni

    phi = math.radians(tilt_deg)
    done = []
    for pi, pg in enumerate(props):
        ni = pair.get(pi)
        nac = nacs[ni] if ni is not None else None
        h = _tilt_hinge_vsp(vsp, nac) if nac is not None else loc(pg)
        # On a partially-tilting unit only the forward section rotates, and
        # OpenVSP cannot rotate half a Stack: a geom turns as one body. So
        # the propeller is rotated and the nacelle is left alone.
        #
        # That is aerodynamically faithful for this pipeline rather than a
        # compromise. The nacelles are excluded from the vortex lattice
        # entirely, and in the ParasiteDrag buildup they contribute wetted
        # area, which a rotation does not change. What the aero actually
        # sees of a tilt is the DISK orientation, and that is correct. The
        # viewer, where the shape is the point, does split the mesh.
        partial = nac is not None and any(
            k in vsp.GetGeomName(nac).lower() for k in partial_names)
        if partial:
            # The forward section hinges about where it breaks, just behind
            # the motor -- not at the wing, where a whole pod would pivot.
            (nx0, _, _), (nx1, _, _) = _bbox(vsp, nac)
            hub_x = loc(pg)[0]
            h = (hub_x + PARTIAL_CUT_AFT_OF_HUB * (nx1 - nx0), h[1], h[2])
        turn = [pg] if partial else ([pg] + ([nac] if nac is not None else []))
        for g in turn:
            o = loc(g)
            d = (h[0] - o[0], h[1] - o[1], h[2] - o[2])
            rd = _rot_y(d, phi)
            shift = (d[0] - rd[0], d[1] - rd[1], d[2] - rd[2])
            vsp.SetParmVal(vsp.GetParm(g, "Y_Rel_Rotation", "XForm"), tilt_deg)
            for k, i in (("X_Rel_Location", 0), ("Y_Rel_Location", 1),
                         ("Z_Rel_Location", 2)):
                pid = vsp.GetParm(g, k, "XForm")
                if pid:
                    vsp.SetParmVal(pid, o[i] + shift[i])
        vsp.Update()
        done.append({"rotor": vsp.GetGeomName(pg),
                     "nacelle": vsp.GetGeomName(nac) if nac is not None
                     else None,
                     "tilt_mode": "forward_section" if partial else "whole",
                     "hinge": [round(v, 4) for v in h]})
    log("tilt: %d units rotated to %.1f deg about their hinges"
        % (len(done), tilt_deg))
    return done


def prepare(src: str, out: str, layout=(), channels=(),
            rotors: str = "disk", drop_gear: bool = True,
            tilt_deg: float = 0.0, rigging=()) -> dict:
    """Write a sweep-ready copy of `src` at `out`. Returns what it did."""
    import openvsp as vsp

    if rotors not in ("disk", "blades", "off"):
        raise ValueError("rotors must be disk, blades or off")
    if os.path.abspath(src) == os.path.abspath(out):
        raise ValueError("refusing to overwrite the source geometry in place; "
                         "it is hash-pinned in MANIFEST.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    shutil.copy(src, out)

    vsp.ClearVSPModel()
    vsp.ReadVSPFile(out)
    by_name = {vsp.GetGeomName(g): g for g in vsp.FindGeoms()}
    did = {"control_surfaces": [], "rotors": rotors, "excluded": [],
           "rigging": {}}

    for rig in rigging:
        gid = by_name.get(rig.geom)
        if gid is None:
            raise KeyError("rigging: no geom named %r" % rig.geom)
        before = measure_incidence(vsp, gid)
        apply_rigging(vsp, gid, rig)
        after = measure_incidence(vsp, gid)
        want = [(e, rig.at(e)) for e, _ in after]
        # the built surface must show what was asked, root and tip
        for (e, got), (_, w) in zip(after, want):
            # The ROOT section of a dihedralled panel is cut in the x-z
            # plane (a vertical airfoil at the junction) while outboard ones
            # lie normal to the panel, so the root reads cos(dihedral)-short
            # in tangent: 4 deg of twist at 35 deg dihedral reads 3.29.
            # Hence the allowance at the root only.
            tol = 0.15 + (0.25 * abs(w) if e == 0.0 else 0.0)
            if e in (0.0, 1.0) and abs(got - w) > tol:
                raise RuntimeError("rigging %s did not take: eta %.2f has "
                                   "%.2f deg, asked %.2f" % (rig.geom, e, got, w))
        did["rigging"][rig.geom] = {"root_deg": rig.root_deg,
                                    "washout_deg": rig.washout_deg,
                                    "why": rig.why,
                                    "before_eta_deg": before,
                                    "after_eta_deg": after}

    for cs in layout:
        gid = by_name.get(cs.geom)
        if gid is None:
            raise KeyError("no geom named %r in %s; have: %s"
                           % (cs.geom, os.path.basename(src),
                              ", ".join(sorted(by_name))))
        _add_control_surface(vsp, gid, cs)
        did["control_surfaces"].append("%s/%s" % (cs.geom, cs.name))

    for gid in vsp.FindGeoms():
        if vsp.GetGeomTypeName(gid) != "Propeller":
            continue
        p = vsp.GetParm(gid, "PropMode", "Design")
        if not p:
            continue
        if rotors == "disk":
            vsp.SetParmVal(p, vsp.PROP_DISK)
        elif rotors == "blades":
            vsp.SetParmVal(p, vsp.PROP_BLADES)
    vsp.Update()

    if layout and channels:
        did["control_groups"] = _build_channels(vsp, channels)

    if tilt_deg:
        did["tilt_deg"] = tilt_deg
        did["tilt_units"] = apply_tilt(vsp, tilt_deg)
        did["tilt_note"] = (
            "A partially-tilting unit rotates only its propeller here: "
            "OpenVSP turns a geom as one body and cannot tilt half a "
            "Stack. The nacelles are not in the vortex lattice and their "
            "wetted area does not change with rotation, so the aero is "
            "unaffected; only the .vsp3's appearance is. The viewer splits "
            "the mesh and shows it properly.")
        vsp.Update()

    if drop_gear:
        did["excluded"] = [vsp.GetGeomName(g) for g in vsp.FindGeoms()
                           if any(h in vsp.GetGeomName(g).lower()
                                  for h in GEAR_HINTS)]

    vsp.SetVSP3FileName(out)
    vsp.Update()
    vsp.WriteVSPFile(out)

    # Reload and COUNT what survived. Setting a parm is not the same as the
    # file holding it, and actuator disks in particular only materialise after
    # a round trip -- so this is a check, not decoration.
    vsp.ClearVSPModel()
    vsp.ReadVSPFile(out)
    if tilt_deg:
        # Read the angle back off the written file. A tilt that did not
        # survive is a sweep silently run at cruise.
        got = [vsp.GetParmVal(vsp.GetParm(g, "Y_Rel_Rotation", "XForm"))
               for g in vsp.FindGeoms()
               if vsp.GetGeomTypeName(g) in ("Propeller", "Disk")]
        bad = [v for v in got if abs(v - tilt_deg) > 1e-6]
        if bad:
            raise RuntimeError("asked for %.1f deg of tilt; the written file "
                               "has %s" % (tilt_deg, got))
        did["tilt_after_write"] = got
    did["actuator_disks"] = vsp.GetNumActuatorDisks()
    did["subsurfaces"] = sum(len(vsp.GetSubSurfIDVec(g))
                             for g in vsp.FindGeoms())

    # Report the extent each surface actually has in the WRITTEN file, so the
    # layout can be checked against what OpenVSP will draw.
    did["extents"] = {}
    for g in vsp.FindGeoms():
        for sid in vsp.GetSubSurfIDVec(g):
            if vsp.GetSubSurfType(sid) != vsp.SS_CONTROL:
                continue
            e = {k: round(vsp.GetParmVal(vsp.GetParm(sid, k, "SS_Control")), 4)
                 for k in ("EtaStart", "EtaEnd", "UStart", "UEnd",
                           "Length_C_Start")}
            did["extents"]["%s/%s" % (vsp.GetGeomName(g),
                                      vsp.GetSubSurfName(sid))] = e
    if rotors == "disk" and did["actuator_disks"] == 0:
        raise RuntimeError("asked for actuator disks and the written file has "
                           "none -- do not sweep this")
    if layout and did["subsurfaces"] < len(layout):
        raise RuntimeError("control surfaces did not survive the write")
    did["groups_after_write"] = [
        {"name": vsp.GetVSPAEROControlGroupName(i),
         "gains": [vsp.GetParmVal(p)
                   for p in vsp.FindContainerParmIDs(
                       vsp.GetControlSurfaceGroupIDVec()[i])
                   if vsp.GetParmName(p).endswith("_Gain")]}
        for i in range(vsp.GetNumControlSurfaceGroups())]
    if channels and len(did["groups_after_write"]) != len(channels):
        raise RuntimeError("asked for %d control channels, the written file "
                           "has %d" % (len(channels),
                                       len(did["groups_after_write"])))
    return did


def main(argv=None) -> int:
    from ramsim.vehicle import aero

    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("model", nargs="?", help="manifest key, or a .vsp3 path")
    ap.add_argument("--out", required=True, help="file to write")
    ap.add_argument("--rotors", default="disk",
                    choices=("disk", "blades", "off"))
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="nacelle tilt in degrees: 0 = cruise (thrust "
                         "forward), 90 = vertical (thrust up). The swept "
                         "table is only valid at the tilt it was built at.")
    ap.add_argument("--no-controls", action="store_true",
                    help="skip control surfaces (clean-airframe polar)")
    ap.add_argument("--no-rig", action="store_true",
                    help="keep the file's own incidence and twist")
    ap.add_argument("--rig", default="",
                    help="override rigging: GEOM:root[:washout],... e.g. "
                         "V-tail:-2,WingGeom:6:2")
    a = ap.parse_args(argv)

    key = a.model or aero.models()[0]
    if key.endswith(".vsp3"):
        src, layout, chans = key, (), ()
    else:
        src = aero.verify(key).path
        layout = () if a.no_controls else DEFAULT_LAYOUT.get(key, ())
        chans = () if a.no_controls else DEFAULT_CHANNELS.get(key, ())
        if not a.no_controls and not layout:
            print("note: no default control-surface layout for %r" % key)

    rig = () if (a.no_rig or key.endswith(".vsp3")) else \
        DEFAULT_RIGGING.get(key, ())
    if a.rig:
        over = {}
        for tok in a.rig.split(","):
            f = tok.split(":")
            over[f[0]] = Rigging(f[0], float(f[1]),
                                 float(f[2]) if len(f) > 2 else 0.0, "override")
        rig = tuple(over.pop(r.geom, r) for r in rig) + tuple(over.values())
    did = prepare(src, a.out, layout=layout, channels=chans,
                  rotors=a.rotors, tilt_deg=a.tilt, rigging=rig)
    print("wrote %s" % a.out)
    for k, v in did.items():
        print("  %-18s %s" % (k, v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
