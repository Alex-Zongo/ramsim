"""
Tests for the OpenVSP tooling that do NOT need OpenVSP.

OpenVSP lives in a separate Python 3.13 environment (ENVIRONMENT.md), so the
test suite cannot import it. What it CAN do is pin the parts that are pure
Python and the parts that are easy to get wrong:

  - the .vspgeom and .tag readers, against hand-built files;
  - the hinge-line fit, against a patch whose answer is known by construction;
  - the control-CHANNEL definitions, because a wrong gain sign silently turns
    a flap into an aileron and the derivative still looks plausible;
  - the shape of any swept table that happens to be present, so a table built
    by an older version of the sweep is not read as a current one.

Nothing here asserts an aerodynamic value. Those come from the solver and are
pinned in the table's own provenance, not in a unit test.
"""
from __future__ import annotations

import json
import math
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------
# mesh-format readers
# --------------------------------------------------------------------------

VSPGEOM = """# vspgeom v3
1
4 2 2
0.0 0.0 0.0
1.0 0.0 0.0
1.0 1.0 0.0
0.0 1.0 0.0
2
4 1 2 3 4
3 1 2 3
0 0 0 0
0 0 0 0
"""


def test_vspgeom_reader_is_one_based(tmp_path):
    """VSPAERO writes ONE-based face indices. Off by one here puts every
    control surface on the wrong triangles, which looks like a plausible
    patch in the wrong place -- the worst kind of wrong."""
    from ramsim.vehicle.aero.export_mesh import parse_vspgeom

    p = tmp_path / "m.vspgeom"
    p.write_text(VSPGEOM)
    nodes, faces = parse_vspgeom(str(p))
    assert len(nodes) == 4
    assert nodes[0] == (0.0, 0.0, 0.0) and nodes[2] == (1.0, 1.0, 0.0)
    assert faces == [[0, 1, 2, 3], [0, 1, 2]], "indices must be 0-based"


def test_vspgeom_reader_rejects_a_non_vspgeom(tmp_path):
    from ramsim.vehicle.aero.export_mesh import parse_vspgeom

    p = tmp_path / "x.vspgeom"
    p.write_text("solid nonsense\n")
    with pytest.raises(ValueError):
        parse_vspgeom(str(p))


def test_vspgeom_reader_catches_a_truncated_file(tmp_path):
    """A short read must fail, not return a partial mesh: a patch silently
    missing half its faces is indistinguishable from a small patch."""
    from ramsim.vehicle.aero.export_mesh import parse_vspgeom

    p = tmp_path / "t.vspgeom"
    p.write_text("\n".join(VSPGEOM.splitlines()[:6]) + "\n")
    with pytest.raises((ValueError, IndexError)):
        parse_vspgeom(str(p))


def test_tag_reader(tmp_path):
    from ramsim.vehicle.aero.export_mesh import parse_tag

    p = tmp_path / "a.tag"
    p.write_text("3\n\n1\n5\n9\n")
    assert parse_tag(str(p)) == [0, 4, 8]


# --------------------------------------------------------------------------
# hinge-line fit
# --------------------------------------------------------------------------

def test_hinge_line_finds_the_forward_edge():
    """A flat patch in the viewer frame: X spanwise, Z aft, nose toward -Z.

    The patch runs x in [0, 4] and z in [0, 1]; z = 0 is the forward edge, so
    the hinge must sit on it and run along X. Built so the right answer is
    arithmetic, not judgement.
    """
    pytest.importorskip("numpy")
    from ramsim.vehicle.aero.export_mesh import _hinge_line

    verts, faces = [], []
    n = 9
    for i in range(n):                      # z = 0 row, then z = 1 row
        verts.append((i * 0.5, 0.0, 0.0))
    for i in range(n):
        verts.append((i * 0.5, 0.0, 1.0))
    for i in range(n - 1):
        faces.append([i, i + 1, n + i + 1, n + i])

    h = _hinge_line(verts, faces)
    assert h is not None
    assert h["point"][2] == pytest.approx(0.0, abs=1e-6), "hinge is at z = 0"
    assert abs(h["axis"][0]) == pytest.approx(1.0, abs=1e-6), "axis along span"
    assert h["axis"][0] > 0, "axis must point outboard, +X"
    assert h["length"] == pytest.approx(4.0, abs=1e-6)


def test_hinge_line_declines_a_degenerate_patch():
    """Better no hinge than an arbitrary one: a viewer with no hinge draws
    nothing, a viewer with a wrong hinge swings the surface somewhere and
    looks like it worked."""
    pytest.importorskip("numpy")
    from ramsim.vehicle.aero.export_mesh import _hinge_line

    assert _hinge_line([(0, 0, 0), (1, 0, 0)], [[0, 1]]) is None


# --------------------------------------------------------------------------
# control channels
# --------------------------------------------------------------------------

def test_channel_gain_signs():
    """(+1, -1) is the SYMMETRIC deflection, not (+1, +1).

    Measured, not assumed: at 10 deg on the Joby wing, (+1, -1) leaves
    Cl = +7e-5 and Cn = -6e-5, while (+1, +1) leaves Cl = +0.022 and shifts
    Cm by -0.13. The mirrored surface carries a sign flip of its own, so
    equal gains give a MIXED deflection. Getting this backwards produces a
    "flap" with no lift derivative and a large rolling moment, which is
    exactly what AutoGroupVSPAEROControlSurfaces() produced before this was
    pinned.
    """
    from ramsim.vehicle.aero.prepare_vsp import Channel

    assert Channel("f", ("s",), True).gains == (1.0, -1.0)
    assert Channel("a", ("s",), False).gains == (1.0, 1.0)


def test_joby_layout_follows_the_published_drawings():
    """Two surfaces a side on the wing, three on the V-tail, and NO flap.

    Joby's wing has no flaps: both wing surfaces are flaperons. An earlier
    layout here invented a `flap_inbd`, which is a control surface the
    aircraft does not have -- and a derivative for a surface that does not
    exist is worse than no derivative.
    """
    from ramsim.vehicle.aero.prepare_vsp import DEFAULT_CHANNELS, DEFAULT_LAYOUT

    layout = DEFAULT_LAYOUT["jobys4evtol"]
    names = [cs.name for cs in layout]
    assert not any("flap_" in n and "flaperon" not in n for n in names), names
    wing = [cs for cs in layout if cs.geom == "WingGeom"]
    tail = [cs for cs in layout if cs.geom == "V-tail"]
    assert len(wing) == 2, "two surfaces per wing side"
    assert len(tail) == 3, "three ruddervator segments per V-tail side"

    # Surfaces must not overlap in span, or VSPAERO meshes one over another.
    for group in (wing, tail):
        spans = sorted((cs.eta_start, cs.eta_end) for cs in group)
        for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
            assert a1 < b0, ("overlapping control surfaces", (a0, a1), (b0, b1))

    chans = {c.name: c for c in DEFAULT_CHANNELS["jobys4evtol"]}
    assert set(chans) == {"flaperon", "roll", "pitch", "yaw"}
    assert chans["flaperon"].symmetric and chans["pitch"].symmetric
    assert not chans["roll"].symmetric and not chans["yaw"].symmetric
    # A V-tail has no separate elevator and rudder: pitch and yaw are the
    # symmetric and antisymmetric modes of the SAME surfaces.
    assert chans["pitch"].surfaces == chans["yaw"].surfaces
    assert chans["flaperon"].surfaces == chans["roll"].surfaces
    assert len(chans["pitch"].surfaces) == 3


def test_control_surface_extent_is_validated():
    from ramsim.vehicle.aero.prepare_vsp import ControlSurface

    with pytest.raises(ValueError):
        ControlSurface("W", "bad", 0.6, 0.4)          # u_start >= u_end
    with pytest.raises(ValueError):
        ControlSurface("W", "bad", 0.1, 0.5, 1.5)     # chord_frac > 1
    ok = ControlSurface("W", "fine", 0.1, 0.5, 0.3)
    assert ok.chord_frac == 0.3


def test_every_layout_surface_has_a_channel():
    """A surface nobody drives cannot produce a derivative, and a channel
    pointing at a surface that does not exist raises at preparation time --
    so for every model the two lists have to agree exactly."""
    from ramsim.vehicle.aero.prepare_vsp import DEFAULT_CHANNELS, DEFAULT_LAYOUT

    assert set(DEFAULT_LAYOUT) == set(DEFAULT_CHANNELS)
    for key, layout in DEFAULT_LAYOUT.items():
        names = {cs.name for cs in layout}
        driven = set()
        for ch in DEFAULT_CHANNELS[key]:
            driven |= set(ch.surfaces)
        assert driven <= names, (key, "channels want surfaces not in layout",
                                 driven - names)
        assert names <= driven, (key, "layout has undriven surfaces",
                                 names - driven)


# --------------------------------------------------------------------------
# tilt
# --------------------------------------------------------------------------

def _rot_x(v, deg):
    """Rotate about the viewer's +X (lateral) axis, as vehicle.js does."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (v[0], v[1] * c - v[2] * s, v[1] * s + v[2] * c)


def test_tilt_sign_takes_thrust_from_forward_to_up():
    """+tilt must raise the thrust vector, not lower it.

    In the viewer frame the nose is at -Z, so cruise thrust is (0, 0, -1).
    A rotation about +X by +90 carries that to (0, +1, 0) -- straight up,
    which is the vertical-flight position. By -90 it goes to (0, -1, 0),
    straight down. The viewer had the second one, so the nacelles tilted
    into the ground.
    """
    assert _rot_x((0, 0, -1), 0) == pytest.approx((0, 0, -1), abs=1e-9)
    assert _rot_x((0, 0, -1), 90) == pytest.approx((0, 1, 0), abs=1e-9)
    assert _rot_x((0, 0, -1), 45) == pytest.approx(
        (0, 0.7071068, -0.7071068), abs=1e-6)
    # And the wrong sign, named so nobody reintroduces it.
    assert _rot_x((0, 0, -1), -90)[1] < 0, "negative tilt points thrust down"


def test_openvsp_tilt_sign_matches_the_viewer():
    """prepare_vsp and the viewer must agree about which way is up.

    In OpenVSP, X is aft and Z is up, so cruise thrust is (-1, 0, 0) and
    Y_Rel_Rotation = +tilt gives (-cos, 0, +sin) -- measured off the
    BladeElement export's Normal. The viewer's +X rotation gives
    (0, +sin, -cos) in its own frame. Under the export transform
    (x, y, z)_vsp -> (y, z, x), OpenVSP's (-cos, 0, +sin) maps to
    (0, +sin, -cos). Same vector: the two agree.
    """
    for deg in (0, 30, 45, 90):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        vsp_thrust = (-c, 0.0, s)                      # OpenVSP frame
        mapped = (vsp_thrust[1], vsp_thrust[2], vsp_thrust[0])   # -> viewer
        assert mapped == pytest.approx(_rot_x((0, 0, -1), deg), abs=1e-9), deg


@pytest.mark.parametrize("key", ["jobys4evtol", "ram6evtolconcept"])
def test_tilt_hinge_lies_on_its_supporting_surface(key):
    """Each unit must pivot where its own mechanism pivots.

    A WHOLE-tilting unit swings the entire pod, so its hinge belongs where
    the nacelle meets the wing or V-tail -- not at the propeller hub, which
    would swing the pod around its own propeller.

    A PARTIAL unit is the opposite case: it breaks just behind the motor and
    only the forward section turns, so its pivot is out near the propeller
    and has no business being on the wing. Asserting one rule for both is
    how this test failed when the break station was introduced.
    """
    man = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh",
                       key, "manifest.json")
    if not os.path.exists(man):
        pytest.skip("no exported mesh for %s" % key)
    with open(man) as fh:
        m = json.load(fh)

    lifting = [c for c in m["components"]
               if c.get("role") == "lifting" and c.get("bbox_m")]
    assert lifting, "no lifting surfaces in the manifest"
    groups = [g for g in m.get("tilt_groups") or [] if g.get("nacelle")]
    assert groups, "no tilt units were paired with a nacelle"

    rotors = {r["name"]: r for r in m["rotors"]}
    for g in groups:
        z = g["hinge_m"][2]
        assert g["hinge_axis"] == [1.0, 0.0, 0.0], "lateral, horizontal axis"
        if g.get("tilt_mode") == "forward_section":
            hub = rotors[g["rotor"]]["centre_m"][2]
            dia = rotors[g["rotor"]]["diameter_m"] or 1.0
            assert 0 < z - hub < dia, (
                key, g["rotor"],
                "a break station must sit just behind its propeller: "
                "hub %.3f, break %.3f" % (hub, z))
        else:
            inside = [c["name"] for c in lifting
                      if c["bbox_m"][0][2] - 0.25 <= z <= c["bbox_m"][1][2] + 0.25]
            assert inside, (key, g["rotor"],
                            "a whole-tilting unit pivots where it meets its "
                            "surface; z=%.3f is on none of them" % z)


def test_inboard_nacelles_tilt_only_their_forward_section():
    """The inboard wing units are hinged part-way along: the forward section
    carrying the propeller rotates and the aft fairing stays on the wing.
    Tilting the whole pod shows a nacelle swinging clear of the wing, which
    is not the mechanism the aircraft has."""
    man = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh",
                       "jobys4evtol", "manifest.json")
    if not os.path.exists(man):
        pytest.skip("no exported mesh")
    with open(man) as fh:
        m = json.load(fh)
    by = {g["rotor"]: g for g in m["tilt_groups"]}
    comps = {c["name"]: c for c in m["components"]}

    inboard = by["Prop1"]
    assert inboard["tilt_mode"] == "forward_section"
    # The break is near the propeller, not near the wing: the tilting piece
    # is the motor and prop, so it must be the SHORTER of the two.
    rotors = {r["name"]: r for r in m["rotors"]}
    hub_z = rotors["Prop1"]["centre_m"][2]
    f = comps[inboard["nacelle"]]["bbox_m"]
    a = comps[inboard["fixed_fairing"]]["bbox_m"]
    fwd_len, aft_len = f[1][2] - f[0][2], a[1][2] - a[0][2]
    assert fwd_len < aft_len, "the tilting section is the short forward one"
    assert inboard["hinge_m"][2] - hub_z < 0.5 * (fwd_len + aft_len), \
        "the break must sit near the propeller, not down by the wing"
    assert inboard.get("fixed_fairing"), "the aft fairing must stay behind"
    fwd, aft = comps[inboard["nacelle"]], comps[inboard["fixed_fairing"]]
    # Forward of the hinge means smaller Z: the nose end is at -Z. The cut
    # assigns whole faces by their centroid, so the seam is ragged by up to
    # one face width -- a tolerance, not a bug; re-triangulating across the
    # plane would buy nothing at the scale anyone views this.
    hz = inboard["hinge_m"][2]
    seam = 0.05 * (fwd["bbox_m"][1][2] - fwd["bbox_m"][0][2])
    assert fwd["bbox_m"][1][2] <= hz + seam, "the tilting half is forward"
    assert aft["bbox_m"][0][2] >= hz - seam, "the fixed half is aft"
    # The two halves must between them be the whole nacelle, not overlap it.
    assert fwd["bbox_m"][0][2] < aft["bbox_m"][0][2]
    assert fwd["bbox_m"][1][2] < aft["bbox_m"][1][2]
    assert fwd.get("tilts") is True and aft.get("tilts") is False

    # The wingtip and V-tail units rotate entire.
    for name in ("Prop2-wingtip", "Prop3-tail"):
        assert by[name]["tilt_mode"] == "whole", name
        assert not by[name].get("fixed_fairing"), name


def test_partial_tilt_lists_agree():
    """export_mesh and prepare_vsp each decide which nacelles split. If the
    two lists drift apart, the picture and the geometry disagree about the
    aircraft and nothing complains."""
    from ramsim.vehicle.aero.export_mesh import TILT_SPLIT
    from ramsim.vehicle.aero.prepare_vsp import PARTIAL_TILT

    assert set(TILT_SPLIT["jobys4evtol"]) == set(PARTIAL_TILT)
    from ramsim.vehicle.aero import export_mesh, prepare_vsp
    assert export_mesh.PARTIAL_CUT_AFT_OF_HUB == \
        prepare_vsp.PARTIAL_CUT_AFT_OF_HUB, \
        "the viewer and the geometry must break the nacelle at the same place"


def test_every_rotor_is_paired_and_mirrored():
    """Six rotor stations, each on a nacelle.

    OpenVSP stores a mirrored rotor as a flag on one geom, so FindGeoms
    returns three propellers for an aircraft that has six. Drawing three is
    not a cosmetic shortfall -- half the thrust stations are missing.
    """
    man = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh",
                       "jobys4evtol", "manifest.json")
    if not os.path.exists(man):
        pytest.skip("no exported mesh")
    with open(man) as fh:
        m = json.load(fh)
    assert len(m["rotors"]) == 6, "Joby has six tilt-propeller units"
    assert sum(1 for r in m["rotors"] if r["side"] == "left") == 3
    assert all(g["nacelle"] for g in m["tilt_groups"]), "every rotor paired"
    # And the frame must not mirror the aircraft.
    assert m["axes"]["determinant"] == 1


# --------------------------------------------------------------------------
# swept tables, if any are present
# --------------------------------------------------------------------------

def _tables():
    d = os.path.join(ROOT, "build", "aero")
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if f.endswith(".json") and not f.startswith("_")]


@pytest.mark.parametrize("path", _tables() or [None])
def test_swept_table_shape(path):
    """A table on disk must carry its own provenance and conditions.

    A coefficient with no record of the geometry, solver, Mach and moment
    reference it came from is not reusable, and the repo has no other place
    that records them.
    """
    if path is None:
        pytest.skip("no swept tables in build/aero/")
    with open(path) as fh:
        t = json.load(fh)

    meta = t["meta"]
    for k in ("source_file", "generated", "openvsp", "geometry",
              "moment_reference", "conditions", "method"):
        assert k in meta, (os.path.basename(path), k)
    assert meta["geometry"]["units"] in ("m", "ft", "in")
    assert meta["conditions"]["mach"] > 0
    # Rate derivatives come from `vspaero -stab`. Either they are there with
    # the full set, or they are absent and the table says why -- never a
    # silent partial set, and never a plausible zero.
    assert meta["rates_note"], "the table must always speak to the rates"
    if meta["rates"] is not None:
        for k in ("Cl_p", "Cm_q", "Cn_r", "CL_q", "CY_r"):
            assert k in meta["rates"], k
        r = meta["rates"]
        # The three damping derivatives must be negative on any aircraft that
        # is not divergent. Signs here are stability-axis; see
        # meta["sign_convention"].
        assert r["Cm_q"] < 0, "pitch damping must be negative"
        assert r["Cl_p"] < 0, "roll damping must be negative"
        assert r["Cn_r"] < 0, "yaw damping must be negative"

    sc = meta["sign_convention"]
    assert set(sc["flipped"]) == {"Cl", "Cn"}, \
        "roll and yaw are flipped out of VSPAERO's raw axes; if that changes, " \
        "every lateral sign in the table changes with it"

    p = t["polar"]
    n = len(p["alpha"])
    for k in ("CL", "CD", "CDi", "CDo", "Cm", "LD", "e"):
        assert len(p[k]) == n, (k, len(p[k]), n)
    assert p["CL_alpha_per_rad"] > 3.0, "a lift-curve slope below 3/rad for " \
                                        "a wing of this aspect ratio is not " \
                                        "physical"
    assert "x_neutral_point" in p and "static_margin_MAC" in p

    if t.get("parasite"):
        pa = t["parasite"]
        assert pa["CD0"] > 0
        # The ParasiteDrag analysis ignores its own Mach input and takes Vinf
        # instead; the sweep raises if they disagree, so a table that got
        # written must agree.
        assert abs(pa["mach"] - meta["conditions"]["mach"]) < 1e-3

    if t.get("controls"):
        for name, v in t["controls"]["groups"].items():
            assert v["measured_as"] in ("symmetric", "antisymmetric")
            for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
                assert "%s_delta_per_rad" % k in v, (name, k)

    # Lateral stability, in the convention the table declares. These are the
    # two signs that were wrong while the raw VSPAERO moments were read
    # straight through, with the right magnitudes throughout.
    if t.get("lateral"):
        l = t["lateral"]
        assert l["Cl_beta_per_rad"] < 0, "dihedral effect must be stabilising"
        assert l["Cn_beta_per_rad"] > 0, "must be directionally stable"
        assert l["CY_beta_per_rad"] < 0, "side force must oppose sideslip"

    xc = (t.get("controls") or {}).get("crosscheck")
    if xc:
        # Two independent routes to the same derivative. Every comparison is
        # either scored or explicitly marked as below the noise floor.
        for name, row in xc["by_group"].items():
            for k, v in row.items():
                if k.startswith("_"):
                    continue
                assert v["below_noise_floor"] == (v["rel_difference"] is None)
                # A coefficient that symmetry forbids must never be flagged
                # against the finite difference: if it ever is, the
                # controls stage is building a channel it thinks is
                # antisymmetric and is not.
                if "violates_symmetry" in v:
                    assert "finite_diff_5deg" not in v["violates_symmetry"], (
                        name, k, "the finite-difference solve broke a "
                                 "symmetry it should obey exactly")

    if t.get("mass"):
        m = t["mass"]
        if m.get("target_mass_kg"):
            # Densities were set, so the numbers must be physical.
            assert m["mass"] == pytest.approx(m["target_mass_kg"], rel=1e-3)
            I = m["I_kg_m2"]
            for k in ("Ixx", "Iyy", "Izz"):
                assert I[k] and I[k] > 0, k
            # For a body whose mass lies near one plane -- any aircraft --
            # the perpendicular axis theorem bounds Izz. A violation means
            # the tensor is not a tensor.
            assert I["Izz"] <= I["Ixx"] + I["Iyy"] * 1.02, \
                "Izz exceeds Ixx + Iyy, which no planar-ish body can do"
            assert abs(m["CG_m"][1]) < 0.05, "a symmetric aircraft's CG is " \
                                             "on the centreline"
            assert m.get("caveat"), "the uniform-density caveat must travel " \
                                    "with the inertia"
            frac = sum(c["mass_fraction"] for c in m["components"])
            assert frac == pytest.approx(1.0, abs=0.02)
        else:
            assert m.get("warning"), "no target mass means an unusable " \
                                     "inertia, and the table must say so"


@pytest.mark.parametrize("path", _tables() or [None])
def test_derivatives_are_given_across_alpha(path):
    """A 6DoF model needs derivatives as functions of alpha, not at one
    trim point: control power and the rates both move across the envelope.
    """
    if path is None:
        pytest.skip("no swept tables in build/aero/")
    with open(path) as fh:
        t = json.load(fh)
    by = t.get("by_alpha")
    if not by:
        pytest.skip("single-alpha table")

    alphas = sorted(float(a) for a in by)
    assert len(alphas) >= 2, "more than one reference alpha"
    # The top level must mirror the first alpha exactly, so a reader that
    # ignores by_alpha is not silently reading a different condition.
    first = by["%g" % alphas[0]]
    if first.get("lateral") and t.get("lateral"):
        assert t["lateral"]["Cn_beta_per_rad"] == \
            first["lateral"]["Cn_beta_per_rad"]

    for a, block in by.items():
        st = block.get("stability")
        if not st or not st.get("rates"):
            continue
        r = st["rates"]
        assert r["Cm_q"] < 0, (a, "pitch damping must be negative")
        assert r["Cl_p"] < 0, (a, "roll damping must be negative")
        assert r["Cn_r"] < 0, (a, "yaw damping must be negative")
        assert st.get("wake") == "fixed", \
            "the primary rates must be the repeatable fixed-wake ones"
        sp = st.get("rate_spread")
        assert sp and "Cm_q" in sp, \
            "the relaxed-wake comparison must travel with the rates"
