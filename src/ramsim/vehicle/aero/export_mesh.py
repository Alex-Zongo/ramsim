"""
Export the geometry as web meshes, so the viewer can show what the solver saw.

    PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.export_mesh \\
        jobys4evtol --out research/viewer/tigar/static/mesh/jobys4evtol

Writes one OBJ per component plus a manifest:

    manifest.json        components, roles, units, bounding box, aero link
    <Component>.obj      one file per geom, in METRES, Y-up
    cs_<channel>.obj     the control-surface patches, lifted from the solver
                         mesh via VSPAERO's .tag files

WHY PER COMPONENT, AND WHY IN METRES

Per component, because the useful questions are per component: is this geom in
the lifting set or the body set, is it excluded as gear, is it a rotor. One
merged mesh cannot answer any of them, and the roles are exactly the thing that
turned out to matter (see ENVIRONMENT.md: the bodies are excluded from the
lattice, and that is invisible in a picture of the whole aircraft).

In metres, because the two geometries are in different unit systems and a
viewer that reads raw file units will draw one of them 3.28x wrong with no
error. The conversion happens once, here, from the manifest's `units`.

Y-up, because that is what WebGL expects. OpenVSP is X-aft, Y-right, Z-up, so
the mapping is (x, y, z) -> (y, z, x): span along X, up along Y, aft along Z,
and the nose -- which sits at the SMALLEST x in OpenVSP -- at the smallest Z.

That permutation is cyclic, so its determinant is +1 and it does not mirror
the aircraft. An earlier version here used (y, z, -x), which has determinant
-1: it silently swapped left and right AND put the nose at +Z. Both faults
were invisible in a render of a near-symmetric aircraft, and the second one
broke every hinge line, because the hinge fit identifies a patch's forward
edge as the one at smaller Z. Hence the explicit note: a mirrored aircraft
looks fine and is wrong.

CONTROL SURFACES ARE NOT GEOMETRY

A control surface in OpenVSP is a subsurface: a tagged REGION of the wing, not
a separate body, and it does not deflect in the geometry. VSPAERO writes a
.tag file per surface listing the solver-mesh faces it covers, and those faces
are what this exports as cs_*.obj. So the viewer draws the real hinge
footprint, which is the thing worth checking, and not a deflected flap, which
does not exist in the file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

__all__ = ["export", "main", "ROLES", "parse_vspgeom", "parse_tag"]

GEAR_HINTS = ("gear", "wheel", "strut")

# Same split the sweep uses. Kept here as data so the viewer's colours and the
# solver's sets cannot drift apart silently.
ROLES = {"Wing": "lifting", "Fuselage": "body", "Stack": "body",
         "Pod": "body", "BodyOfRevolution": "body",
         "Propeller": "rotor", "Disk": "rotor"}


def role_of(vsp, g):
    if any(h in vsp.GetGeomName(g).lower() for h in GEAR_HINTS):
        return "gear"
    return ROLES.get(vsp.GetGeomTypeName(g), "other")


# --------------------------------------------------------------------------
# .vspgeom / .tag readers. Written here rather than imported because the
# format is small, stable and documented by example in the file header.
# --------------------------------------------------------------------------

def parse_vspgeom(path):
    """-> (nodes, faces). Nodes are (x, y, z); faces are 0-based index lists.

    Layout of a v3 file: a '# vspgeom v3' line, a part count, then
    'nnode nface <n>', nnode xyz lines, a repeat of nface, then nface lines of
    '<k> i1 .. ik' with ONE-BASED indices, then per-face parametric data we do
    not need. Faces are quads on a thin surface and triangles elsewhere.
    """
    with open(path) as fh:
        lines = [ln for ln in (x.strip() for x in fh) if ln]
    if not lines or not lines[0].startswith("# vspgeom"):
        raise ValueError("%s is not a vspgeom file" % path)
    i = 2                                     # skip header and part count
    nnode, nface = (int(x) for x in lines[i].split()[:2])
    i += 1
    nodes = [tuple(float(v) for v in lines[i + k].split()[:3])
             for k in range(nnode)]
    i += nnode
    if int(lines[i].split()[0]) != nface:
        raise ValueError("%s: face count %s does not match header %d"
                         % (path, lines[i], nface))
    i += 1
    faces = []
    for k in range(nface):
        parts = [int(v) for v in lines[i + k].split()]
        faces.append([v - 1 for v in parts[1:1 + parts[0]]])
    return nodes, faces


def parse_tag(path):
    """-> 0-based face indices. A .tag file is a count then one index a line."""
    with open(path) as fh:
        vals = [int(x) for x in (ln.strip() for ln in fh) if x]
    return [v - 1 for v in vals[1:1 + vals[0]]]


# --------------------------------------------------------------------------

def _hinge_line(verts, faces):
    """The patch's hinge: a point and a unit axis, in the viewer frame.

    A control surface in the file does not deflect, so the viewer has to
    rotate the patch itself, and for that it needs the hinge. The hinge is the
    patch's FORWARD boundary edge, so:

      1. the patch is nearly planar, so its two in-plane principal directions
         are the spanwise (long) and chordwise (short) axes;
      2. boundary edges are those belonging to exactly one face;
      3. the hinge is the boundary vertices at the forward end of the
         chordwise axis -- forward meaning toward the wing leading edge.

    Returns None when the patch is too degenerate to fit, rather than
    returning an axis that would swing the surface somewhere arbitrary.
    """
    import numpy as np

    P = np.asarray(verts, dtype=float)
    if len(P) < 4:
        return None
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    span_ax, chord_ax = vt[0], vt[1]

    edge_count = {}
    for f in faces:
        for k in range(len(f)):
            e = (f[k], f[(k + 1) % len(f)])
            edge_count[tuple(sorted(e))] = edge_count.get(tuple(sorted(e)), 0) + 1
    boundary = {v for e, n in edge_count.items() if n == 1 for v in e}
    if len(boundary) < 2:
        return None

    bi = sorted(boundary)
    t = (P[bi] - c) @ chord_ax
    # Which end of the chord axis is the hinge? The patch sits at the TRAILING
    # edge of the surface, so the hinge is its FORWARD edge -- the one nearer
    # the rest of the wing. In the viewer frame the nose is at -Z, so forward
    # is -Z: take the end whose mean Z is smaller. This depends entirely on
    # the frame above being right; when it was mirrored, this picked the
    # trailing edge and the surfaces hinged about their free edge.
    # np.ptp(t), not t.ptp(): numpy 2 removed the method.
    span = float(np.ptp(t))
    lo = [bi[i] for i in range(len(bi)) if t[i] < t.min() + 0.25 * span]
    hi = [bi[i] for i in range(len(bi)) if t[i] > t.max() - 0.25 * span]
    if not lo or not hi:
        return None
    edge = lo if P[lo][:, 2].mean() < P[hi][:, 2].mean() else hi
    E = P[edge]
    if len(E) < 2:
        return None
    ec = E.mean(axis=0)
    _, _, ev = np.linalg.svd(E - ec, full_matrices=False)
    axis = ev[0]
    # Point the axis outboard (+X is the right wing) so a positive deflection
    # means the same thing on both sides of the aircraft.
    if axis[0] < 0:
        axis = -axis
    sweep = float(np.ptp((E - ec) @ axis))
    if sweep <= 0:
        return None
    return {"point": [round(float(x), 6) for x in ec],
            "axis": [round(float(x), 6) for x in axis],
            "length": round(sweep, 6),
            "span_axis": [round(float(x), 6) for x in span_ax],
            "basis": "forward boundary edge of the patch, fitted by SVD"}


def to_viewer(nodes, to_m):
    """OpenVSP coordinates -> viewer frame, in metres.

    The ONLY place this permutation is written. It used to appear twice --
    once in the OBJ writer and once where the hinge was fitted -- and when
    the frame was corrected in one place and not the other, every mesh was
    drawn correctly while every hinge was computed in the old mirrored frame.
    The V-tail's hinge came out at z = -3.37 on an aircraft whose V-tail
    spans z = +2.0 to +3.9.
    """
    return [(y * to_m, z * to_m, x * to_m) for x, y, z in nodes]


def _write_obj_viewer(path, verts, faces, name):
    """Write vertices that are ALREADY in the viewer frame and in metres."""
    with open(path, "w") as fh:
        fh.write("# %s -- metres, Y-up, nose -Z\no %s\n" % (name, name))
        for x, y, z in verts:
            fh.write("v %.6f %.6f %.6f\n" % (x, y, z))
        for f in faces:
            fh.write("f " + " ".join(str(v + 1) for v in f) + "\n")


def _write_obj(path, nodes, faces, name, to_m):
    """OBJ in metres, Y-up, nose toward -Z. See the module docstring."""
    with open(path, "w") as fh:
        fh.write("# %s -- metres, Y-up, nose -Z\no %s\n" % (name, name))
        for x, y, z in to_viewer(nodes, to_m):
            fh.write("v %.6f %.6f %.6f\n" % (x, y, z))
        for f in faces:
            fh.write("f " + " ".join(str(v + 1) for v in f) + "\n")


def _rotors(vsp, to_m, log):
    """Every rotor, including the ones that exist only as symmetric copies.

    OpenVSP stores a mirrored rotor as a FLAG on one geom, not as a second
    geom, so FindGeoms returns three propellers for an aircraft that has six.
    Drawing three is not a cosmetic shortfall: half the thrust stations are
    missing, and the picture then disagrees with the aircraft it claims to
    show. Sym_Planar_Flag non-zero means a reflection in the XZ plane (y ->
    -y), which is the only planar symmetry these two models use.

    Each rotor carries its thrust axis so the viewer can orient the disc from
    data rather than assuming it faces forward -- the whole point of a
    tilt-rotor is that it does not.
    """
    out = []
    for g in vsp.FindGeoms():
        if vsp.GetGeomTypeName(g) not in ("Propeller", "Disk"):
            continue
        name = vsp.GetGeomName(g)
        d = (_pv(vsp, g, "Diameter", "Design") or 0.0) * to_m
        x = _pv(vsp, g, "X_Location", "XForm") or 0.0
        y = _pv(vsp, g, "Y_Location", "XForm") or 0.0
        z = _pv(vsp, g, "Z_Location", "XForm") or 0.0
        # Thrust axis: the prop's own x-axis, turned by its XForm rotations.
        # For both of our models the rotors are unrotated in the file, so this
        # is -X in OpenVSP (pointing at the nose) = -Z in the viewer frame.
        ax = _axis_from_rotation(
            _pv(vsp, g, "X_Rel_Rotation", "XForm") or 0.0,
            _pv(vsp, g, "Y_Rel_Rotation", "XForm") or 0.0,
            _pv(vsp, g, "Z_Rel_Rotation", "XForm") or 0.0)
        sym = _pv(vsp, g, "Sym_Planar_Flag", "Sym") or 0.0
        base = {"name": name, "diameter_m": d, "blades": _pv(
            vsp, g, "NumBlade", "Design"), "side": "right"}
        out.append(dict(base, centre_m=[y * to_m, z * to_m, x * to_m],
                        axis=list(ax)))
        if sym and abs(y) > 1e-9:
            out.append(dict(base, name=name + " (mirror)", side="left",
                            centre_m=[-y * to_m, z * to_m, x * to_m],
                            axis=[-ax[0], ax[1], ax[2]]))
    log("mesh: %d rotor stations (%d geoms plus symmetric copies)"
        % (len(out), sum(1 for r in out if r["side"] == "right")))
    return out


def _axis_from_rotation(rx, ry, rz):
    """Thrust axis in the VIEWER frame for a rotor with these XForm angles.

    Unrotated, a Propeller's thrust acts along -X in OpenVSP (toward the
    nose), which maps to -Z here. A nacelle tilt is a rotation about the
    aircraft's y axis (spanwise), which is the viewer's X: tilting 90 deg
    swings the thrust from -Z (forward) to +Y (up), which is the hover
    position. The viewer re-does this live from the tilt slider; this is the
    axis as the file stands.
    """
    import numpy as np

    v = np.array([-1.0, 0.0, 0.0])          # OpenVSP thrust direction
    for ang, axis in ((rx, 0), (ry, 1), (rz, 2)):
        if not ang:
            continue
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        R = np.eye(3)
        a, b = [i for i in range(3) if i != axis]
        R[a, a] = c; R[a, b] = -s; R[b, a] = s; R[b, b] = c
        v = R @ v
    # (x, y, z)_vsp -> (y, z, x)_viewer, the same permutation as the meshes.
    return (round(float(v[1]), 6), round(float(v[2]), 6), round(float(v[0]), 6))


def _tilt_groups(comps, rotors):
    """Pair each rotor with the nacelle it is mounted on, by PROXIMITY.

    Not by name. Name matching worked for the Joby file (Prop1 / engine1) and
    failed completely for RAM6, where all six propellers are called
    "PropGeom" and the nacelles are "Engine-1".."Engine-6": there is no
    shared token to match on. Distance is what the pairing actually means
    anyway -- a tilt unit is a rotor and the nacelle under it.

    A nacelle can only take one rotor, so the pairing is greedy over the
    sorted distances; anything left unpaired is reported as such rather than
    attached to whatever is nearest.
    """
    pods = [c for c in comps
            if c.get("role") == "body" and c.get("centroid_m")
            and any(k in c["name"].lower()
                    for k in ("engine", "nacelle", "motor", "pod"))]
    pairs = []
    for ri, r in enumerate(rotors):
        for pi, p in enumerate(pods):
            # Never pair across the centreline. Two nacelles mirror each
            # other, so the wrong one can easily be the nearer in 3-space
            # once the lobes are close together.
            if p.get("side") and p["side"] != r["side"]:
                continue
            d = sum((a - b) ** 2
                    for a, b in zip(r["centre_m"], p["centroid_m"])) ** 0.5
            pairs.append((d, ri, pi))
    pairs.sort()
    taken_r, taken_p, out = set(), set(), {}
    for d, ri, pi in pairs:
        if ri in taken_r or pi in taken_p:
            continue
        taken_r.add(ri)
        taken_p.add(pi)
        out[ri] = (pods[pi]["name"], round(d, 3))
    by_name = {c["name"]: c for c in comps}
    groups = []
    for i, r in enumerate(rotors):
        nac_name, dist = out.get(i, (None, None))
        nac = by_name.get(nac_name)
        groups.append({"rotor": r["name"], "side": r["side"],
                       "nacelle": nac_name, "distance_m": dist,
                       "hinge_m": _tilt_hinge(r, nac),
                       "hinge_axis": [1.0, 0.0, 0.0],
                       "tilt_mode": "whole",
                       "hinge_basis":
                           "ASSUMED: on the nacelle axis, 20% of its length "
                           "forward of its aft end, which is where it meets "
                           "the wing or V-tail. Neither the .vsp3 nor Joby's "
                           "public material gives a hinge station. Axis is "
                           "lateral and horizontal (viewer +X), so thrust "
                           "swings from forward to straight up."})
    return groups


def _bbox(verts):
    if not verts:
        return None
    return [[round(min(v[i] for v in verts), 4) for i in range(3)],
            [round(max(v[i] for v in verts), 4) for i in range(3)]]


def _tilt_hinge(rotor, nacelle):
    """Where the tilting unit pivots.

    NOT the propeller hub. A Joby nacelle runs from well ahead of the wing to
    behind it -- engine1 spans z = -2.80 to -0.15 while the wing occupies
    z = -0.97 to +0.85 -- and the prop sits at its FORWARD end. Pivoting
    about the hub swings the whole pod around the propeller, which is the
    wrong end: what rises when the unit tilts is the forward end, so the
    hinge has to be aft, where the nacelle meets its supporting surface.

    Taken as 20% of the nacelle's length forward of its aft end, which lands
    inside the wing chord for the wing units and inside the V-tail for the
    tail units. It is a geometric estimate, not a published station, and the
    manifest says so.
    """
    if not nacelle or not nacelle.get("bbox_m"):
        return [round(v, 4) for v in rotor["centre_m"]]
    (x0, y0, z0), (x1, y1, z1) = nacelle["bbox_m"]
    length = z1 - z0
    return [round(nacelle["centroid_m"][0], 4),
            round(nacelle["centroid_m"][1], 4),
            round(z1 - 0.20 * length, 4)]


def split_sides(nodes, faces, gap_frac=0.08):
    """Split a mirrored component into its left and right lobes.

    OpenVSP stores a mirrored nacelle as ONE geom, and ExportFile writes both
    copies into a single OBJ. That is unusable twice over: the merged
    centroid sits at x = 0 between the lobes, so proximity pairing cannot
    tell which rotor belongs to which nacelle, and the viewer cannot tilt one
    side without the other.

    A component is two-lobed only if it leaves a clear gap across the
    centreline -- `gap_frac` of its own span with no vertices in it. A
    fuselage straddles x = 0 continuously and must come through untouched,
    which is why this tests for the gap rather than just for vertices on both
    sides. Returns None when the mesh is single-bodied.
    """
    xs = [n[0] for n in nodes]
    if not xs:
        return None
    lo, hi = min(xs), max(xs)
    span = hi - lo
    if span <= 0 or lo >= 0 or hi <= 0:
        return None
    if min(abs(x) for x in xs) < gap_frac * span:
        return None                      # continuous across the centreline

    out = []
    for keep_right in (True, False):
        remap, verts, tri = {}, [], []
        for f in faces:
            cx = sum(nodes[v][0] for v in f) / len(f)
            if (cx > 0) != keep_right:
                continue
            nf = []
            for v in f:
                if v not in remap:
                    remap[v] = len(verts)
                    verts.append(nodes[v])
                nf.append(remap[v])
            tri.append(nf)
        out.append((verts, tri))
    right, left = out
    if not right[0] or not left[0]:
        return None
    return {"right": right, "left": left}


def _channels(vsp, cs, log):
    """Read the control channels out of the MODEL, not from a table here.

    prepare_vsp.py decides what the channels are and which surfaces each one
    drives, and that differs per aircraft -- the Joby pitch channel moves
    three ruddervator segments a side, RAM6's elevator moves one elevon. A
    copy of that mapping in this file would be a second source of truth,
    free to drift, and the drift would show up as a surface that does not
    move when its channel is driven.

    `symmetric` is read back from the GAINS, since that is what the solver
    will actually use: (+1, -1) per reflection pair is the symmetric
    deflection.
    """
    out = {}
    patch_names = {c["name"] for c in cs}
    for i in range(vsp.GetNumControlSurfaceGroups()):
        name = vsp.GetVSPAEROControlGroupName(i)
        gid = vsp.GetControlSurfaceGroupIDVec()[i]
        gains = [vsp.GetParmVal(pid)
                 for pid in vsp.FindContainerParmIDs(gid)
                 if vsp.GetParmName(pid).endswith("_Gain")]
        active = [n for n in vsp.GetActiveCSNameVec(i) if n in patch_names]
        missing = [n for n in vsp.GetActiveCSNameVec(i)
                   if n not in patch_names]
        out[name] = {"symmetric": bool(gains and gains[1] < 0),
                     "gains": gains, "patches": active}
        if missing:
            out[name]["patches_without_mesh"] = missing
        log("mesh: channel %-10s %-4s %d patches"
            % (name, "sym" if out[name]["symmetric"] else "anti", len(active)))
    return out


# Which nacelles tilt as a whole, and which split in two.
#
# On the Joby S4 the INBOARD wing units are hinged part-way along: the
# forward section carrying the propeller rotates, the aft fairing stays
# fixed to the wing. The wingtip and V-tail units rotate entire. Tilting the
# whole inboard pod -- which this did at first -- shows a nacelle swinging
# clear of the wing, which is not the mechanism the aircraft has.
#
# Keyed by a substring of the nacelle's name. Anything unmatched tilts whole.
TILT_SPLIT = {
    "jobys4evtol": {"engine1": "forward_section"},
    "ram6evtolconcept": {},
}

# Where a partially-tilting nacelle breaks, measured AFT OF THE PROPELLER HUB
# as a fraction of the nacelle's own length.
#
# A whole-tilting unit pivots near the wing, because the whole pod swings.
# A split unit does not: it breaks just behind the motor, so the tilting
# piece is the propeller and its drive, and the rest of the pod stays on the
# wing. Those are different stations and tying them to the same number put
# the break most of the way down the nacelle, leaving far too much of it
# swinging.
#
# 0.25 of the nacelle length behind the hub. Like the pivot station itself
# this is a geometric estimate -- Joby publishes no break station -- and it
# is one number to change.
PARTIAL_CUT_AFT_OF_HUB = 0.25


def split_at_hinge(verts, faces, z_hinge):
    """Cut a nacelle into the part that tilts and the part that does not.

    The hinge is a lateral line, so the cut is the plane z = z_hinge: faces
    forward of it (smaller z, toward the nose) belong to the tilting
    section. Faces are assigned whole, by their centroid -- a triangle
    straddling the plane goes to whichever side it is mostly on. That leaves
    a ragged seam of at most one face width, which is invisible at the scale
    anyone looks at this and avoids re-triangulating across the cut.
    """
    out = {}
    for key, fwd in (("fwd", True), ("aft", False)):
        remap, vv, ff = {}, [], []
        for f in faces:
            cz = sum(verts[v][2] for v in f) / len(f)
            if (cz < z_hinge) != fwd:
                continue
            nf = []
            for v in f:
                if v not in remap:
                    remap[v] = len(vv)
                    vv.append(verts[v])
                nf.append(remap[v])
            ff.append(nf)
        out[key] = (vv, ff)
    if not out["fwd"][0] or not out["aft"][0]:
        return None
    return out


def _split_partial_nacelles(comps, groups, out_dir, src, log, rotor_z=None):
    """Cut the partially-tilting nacelles and point their group at the
    forward half, leaving the aft fairing as an ordinary fixed component."""
    key = os.path.basename(src).replace("_prepared.vsp3", "").replace(
        ".vsp3", "")
    rotor_z = rotor_z or {}
    spec = TILT_SPLIT.get(key, {})
    if not spec:
        return
    by_name = {c["name"]: c for c in comps}
    for g in groups:
        nac = by_name.get(g.get("nacelle"))
        if not nac or not nac.get("obj"):
            continue
        if not any(k in nac["name"].lower() for k in spec):
            continue
        path = os.path.join(out_dir, nac["obj"])
        verts, faces = _read_obj(path)          # already in the viewer frame
        # The break is just behind the propeller, not at the wing: see
        # PARTIAL_CUT_AFT_OF_HUB. It is also the pivot, because the forward
        # section hinges about where it breaks.
        (bx0, by0, bz0), (bx1, by1, bz1) = nac["bbox_m"]
        hub_z = rotor_z.get(g["rotor"], g["hinge_m"][2])
        z_cut = hub_z + PARTIAL_CUT_AFT_OF_HUB * (bz1 - bz0)
        z_cut = min(max(z_cut, bz0 + 0.05 * (bz1 - bz0)),
                    bz1 - 0.05 * (bz1 - bz0))
        halves = split_at_hinge(verts, faces, z_cut)
        if not halves:
            log("mesh: %s does not split at its hinge; tilting it whole"
                % nac["name"])
            continue
        os.remove(path)
        comps.remove(nac)
        made = {}
        for part in ("fwd", "aft"):
            vv, ff = halves[part]
            nm = "%s %s" % (nac["name"], part)
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in nm)
            _write_obj_viewer(os.path.join(out_dir, "%s.obj" % safe), vv, ff,
                              nm)
            cen = [sum(c[i] for c in vv) / len(vv) for i in range(3)]
            comps.append({"name": nm, "role": nac["role"],
                          "obj": "%s.obj" % safe, "type": nac.get("type"),
                          "side": nac.get("side"), "mirror_of": nac["name"],
                          "tilts": part == "fwd",
                          "n_vertices": len(vv), "n_faces": len(ff),
                          "centroid_m": [round(v, 4) for v in cen],
                          "bbox_m": _bbox(vv)})
            made[part] = nm
        g["nacelle"] = made["fwd"]
        g["fixed_fairing"] = made["aft"]
        g["tilt_mode"] = "forward_section"
        # The pivot moves to the break: that is the mechanical hinge now.
        g["hinge_m"] = [round(comps[-1]["centroid_m"][0], 4),
                        round(comps[-1]["centroid_m"][1], 4), round(z_cut, 4)]
        g["hinge_basis"] = (
            "ASSUMED: the nacelle breaks %.2f of its length aft of the "
            "propeller hub, and the forward section pivots about that break. "
            "Joby publishes no break station." % PARTIAL_CUT_AFT_OF_HUB)
        log("mesh: %s breaks at z=%.3f (hub %.3f) -- %s tilts, %s stays"
            % (nac["name"], z_cut, hub_z, made["fwd"], made["aft"]))


def export(src, out_dir, *, units="m", aero_json=None, log=print) -> dict:
    """Write per-component OBJs and a manifest for `src` into `out_dir`."""
    import openvsp as vsp

    to_m = {"m": 1.0, "ft": 0.3048, "in": 0.0254}.get(units)
    if to_m is None:
        raise ValueError("unknown units %r -- refusing to guess a scale"
                         % (units,))
    os.makedirs(out_dir, exist_ok=True)

    vsp.ClearVSPModel()
    vsp.ReadVSPFile(src)
    work = os.path.join(out_dir, "_mesh_working.vsp3")
    vsp.SetVSP3FileName(work)

    SET = 7
    vsp.SetSetName(SET, "ramsim_export")
    comps, lifting = [], []
    for g in vsp.FindGeoms():
        name, role = vsp.GetGeomName(g), role_of(vsp, g)
        if role == "rotor":
            # An actuator disk has no surface to export, and a static blade
            # drawn in a cruise picture is misleading anyway. Position and
            # diameter are in the aero table; the viewer can draw a ring.
            comps.append({"name": name, "role": role, "obj": None,
                          "note": "rotor: no mesh exported"})
            continue
        for h in vsp.FindGeoms():
            vsp.SetSetFlag(h, SET, h == g)
        vsp.Update()
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        # Two geoms can share a name (RAM6 has six PropGeoms); make the file
        # name unique rather than silently overwriting.
        n, base = 1, safe
        while any(c.get("obj") == "%s.obj" % safe for c in comps):
            n += 1
            safe = "%s_%d" % (base, n)
        f = os.path.join(out_dir, "%s.obj" % safe)
        vsp.ExportFile(f, SET, vsp.EXPORT_OBJ)
        if not os.path.exists(f):
            comps.append({"name": name, "role": role, "obj": None,
                          "note": "OBJ export produced no file"})
            continue
        # OpenVSP writes OBJ in FILE units and its own axes. Rewrite it into
        # the viewer's frame here, once, instead of leaving every consumer to
        # apply a scale it has to look up.
        nodes, faces = _read_obj(f)
        # Mirrored nacelles arrive as one mesh with two lobes; split them so
        # each side can be paired with its own rotor and tilted on its own.
        halves = split_sides(to_viewer(nodes, to_m), faces) \
            if role == "body" else None
        if halves:
            os.remove(f)
            for side in ("right", "left"):
                hv, hf = halves[side]
                sname = "%s %s" % (name, side)
                ssafe = "%s_%s" % (safe, side)
                _write_obj_viewer(os.path.join(out_dir, "%s.obj" % ssafe),
                                  hv, hf, sname)
                cen = [sum(c[i] for c in hv) / len(hv) for i in range(3)]
                comps.append({"name": sname, "role": role,
                              "obj": "%s.obj" % ssafe,
                              "type": vsp.GetGeomTypeName(g), "side": side,
                              "mirror_of": name,
                              "n_vertices": len(hv), "n_faces": len(hf),
                              "centroid_m": [round(v, 4) for v in cen],
                              "bbox_m": _bbox(hv)})
                log("mesh: %-18s %-8s %5d verts %5d faces (split)"
                    % (sname, role, len(hv), len(hf)))
        else:
            _write_obj(f, nodes, faces, name, to_m)
            vv = to_viewer(nodes, to_m)
            cen = [sum(c[i] for c in vv) / len(vv) for i in range(3)] if vv \
                else [0.0, 0.0, 0.0]
            comps.append({"name": name, "role": role, "obj": "%s.obj" % safe,
                          "type": vsp.GetGeomTypeName(g),
                          "n_vertices": len(nodes), "n_faces": len(faces),
                          "centroid_m": [round(v, 4) for v in cen],
                          "bbox_m": _bbox(vv)})
            log("mesh: %-18s %-8s %5d verts %5d faces"
                % (name, role, len(nodes), len(faces)))
        if role == "lifting":
            lifting.append(g)

    # ---- control-surface patches, from the solver mesh
    cs = _export_control_surfaces(vsp, out_dir, lifting, to_m, log)
    channels = _channels(vsp, cs, log)

    rotors = _rotors(vsp, to_m, log)
    groups = _tilt_groups(comps, rotors)
    _split_partial_nacelles(comps, groups, out_dir, src, log,
                            rotor_z={r["name"]: r["centre_m"][2]
                                     for r in rotors})

    man = {
        "source_file": os.path.basename(src),
        "units_in_file": units,
        "scale_to_metres": to_m,
        "axes": {"note": "OBJ vertices are already in metres and in the "
                         "viewer frame; no further transform is needed.",
                 "transform": "(x,y,z)_vsp -> (y, z, x) * scale",
                 "determinant": 1,
                 "frame": "X = span (right +), Y = up, Z = aft (nose at -Z)"},
        "tilt": {
            "convention": "0 deg = cruise, propellers horizontal (thrust "
                          "forward, -Z). 90 deg = vertical mode, thrust up "
                          "(+Y). Joby states these two positions and a "
                          "transition speed of 45-90 knots; it does not "
                          "state the schedule between them, so any tilt "
                          "angle shown at an intermediate speed is OUR "
                          "assumption.",
            "axis": "rotation about the viewer X axis (spanwise)",
            "source": "https://www.jobyaviation.com/technology",
            "aero_validity": "The swept table is at tilt = 0 ONLY. No "
                             "coefficient here is valid at any other tilt; "
                             "the viewer will move the nacelles anyway, "
                             "because seeing the configuration is the point, "
                             "but the numbers do not follow."},
        "components": comps,
        "control_surfaces": cs,
        "channels": channels,
        "rotors": rotors,
        # A tilt-propeller unit is the nacelle AND the propeller: they turn
        # together. Paired by name because that is how both files name them.
        "tilt_groups": groups,
        "aero_table": aero_json,
        "roles": {"lifting": "in the vortex lattice (ThinGeomSet)",
                  "body": "NOT in the lattice; parasite drag only -- see "
                          "ENVIRONMENT.md",
                  "rotor": "excluded from the lattice; our rotor model",
                  "gear": "excluded entirely"},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=2)
        fh.write("\n")
    for junk in (work,):
        if os.path.exists(junk):
            os.remove(junk)
    log("mesh: wrote %s/manifest.json (%d components, %d control surfaces)"
        % (out_dir, len(comps), len(cs)))
    return man


def _pv(vsp, g, name, group):
    p = vsp.GetParm(g, name, group)
    return vsp.GetParmVal(p) if p else None


def _read_obj(path):
    nodes, faces = [], []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("v "):
                nodes.append(tuple(float(x) for x in ln.split()[1:4]))
            elif ln.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:]])
    return nodes, faces


def _export_control_surfaces(vsp, out_dir, lifting, to_m, log):
    """Lift each control surface's faces out of the solver mesh.

    Needs a VSPAEROComputeGeometry run first: the .tag files are written by
    the mesher, not by the geometry. Only the lifting surfaces go in, which is
    both what the solver uses and what keeps the mesh small.
    """
    if not lifting:
        return []
    SET_T, SET_B = 3, 4
    vsp.SetSetName(SET_T, "ramsim_thin")
    vsp.SetSetName(SET_B, "ramsim_thick")
    for g in vsp.FindGeoms():
        vsp.SetSetFlag(g, SET_T, g in lifting)
        vsp.SetSetFlag(g, SET_B, False)
    vsp.Update()
    A = "VSPAEROComputeGeometry"
    vsp.SetIntAnalysisInput(A, "GeomSet", [SET_B])
    vsp.SetIntAnalysisInput(A, "ThinGeomSet", [SET_T])
    vsp.Update()
    vsp.ExecAnalysis(A)

    stem = os.path.join(out_dir, "_mesh_working")
    geom = stem + ".vspgeom"
    if not os.path.exists(geom):
        log("mesh: no .vspgeom written; skipping control-surface patches")
        return []
    nodes, faces = parse_vspgeom(geom)
    out = []
    for tag in sorted(f for f in os.listdir(out_dir) if f.endswith(".tag")):
        idx = parse_tag(os.path.join(out_dir, tag))
        if not idx:
            continue
        label = tag[len("_mesh_working."):-len(".tag")]
        # Re-index to just this patch's own vertices, so each file stands
        # alone and the viewer need not load the whole solver mesh.
        used, remap = [], {}
        sub = []
        for fi in idx:
            if fi >= len(faces):
                continue
            f2 = []
            for v in faces[fi]:
                if v not in remap:
                    remap[v] = len(used)
                    used.append(nodes[v])
                f2.append(remap[v])
            sub.append(f2)
        safe = "cs_" + "".join(c if c.isalnum() or c in "-_" else "_"
                               for c in label)
        _write_obj(os.path.join(out_dir, "%s.obj" % safe), used, sub, label,
                   to_m)
        vverts = to_viewer(used, to_m)
        out.append({"name": label, "obj": "%s.obj" % safe,
                    "n_faces": len(sub),
                    "side": ("right" if "Surf0" in label else
                             "left" if "Surf1" in label else None),
                    "hinge": _hinge_line(vverts, sub)})
        log("mesh: control surface %-28s %4d faces" % (label, len(sub)))
    for f in os.listdir(out_dir):
        if f.startswith("_mesh_working"):
            os.remove(os.path.join(out_dir, f))
    return out


def main(argv=None) -> int:
    from ramsim.vehicle import aero

    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("model", nargs="?", help="manifest key")
    ap.add_argument("--out", required=True, help="directory to write into")
    ap.add_argument("--src", help="a .vsp3 to export instead of the prepared "
                                  "file (default: build/vsp/<key>_prepared)")
    a = ap.parse_args(argv)

    key = a.model or aero.models()[0]
    m = aero.verify(key)
    src = a.src or os.path.join("build", "vsp", "%s_prepared.vsp3" % key)
    if not os.path.exists(src):
        print("note: %s not found -- exporting the raw geometry, which has no "
              "control surfaces. Run prepare_vsp.py first." % src)
        src = m.path
    table = os.path.join("build", "aero", "%s.json" % key)
    export(src, a.out, units=m.units,
           aero_json=os.path.relpath(table) if os.path.exists(table) else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
