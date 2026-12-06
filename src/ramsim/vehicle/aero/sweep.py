"""
Offline VSPAERO sweep -> one JSON table of everything the 6DoF model needs.

    PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.sweep \\
        jobys4evtol --out build/aero/joby.json

This is the expensive, once-per-geometry step. It runs OpenVSP and VSPAERO,
which the simulator never does: the product is a data file that ramsim reads
(see table.py) and that can be versioned and shipped.

WHAT IT PRODUCES, AND FROM WHICH SOLVER

  polar        CL, CDi, CDo, CM vs alpha, from VSPAERO's vortex lattice on the
               LIFTING SURFACES ONLY.
  lateral      CY, Cl, Cn vs beta, same solve, for the lateral derivatives.
  controls     dC/d(delta) per control group, central-differenced from runs at
               +delta and -delta. These are the numbers an actuator model and a
               control law need, and nothing else here produces them.
  parasite     CD0 and a per-component wetted-area / form-factor buildup, from
               OpenVSP's ParasiteDrag analysis. This is where the fuselage,
               nacelles and gear are accounted for -- NOT in the vortex
               lattice. See WHY below.
  mass         mass, CG and the full inertia tensor from MassProp, which the
               6DoF equations need and which no aero solve provides.
  propulsion   rotor geometry plus a blade-element file per rotor.

WHY THE BODIES ARE NOT IN THE VORTEX LATTICE

A vortex lattice is a lifting-surface method. Putting this geometry's bodies
through VSPAERO's panel side produces a failed solve, not a bad estimate: a
component buildup on the Joby model gives span efficiency 0.91 for the wing
alone, 0.74 with the V-tail, 0.29 once the fuselage is in, and 1.97 for wing +
nacelles -- and 1.97 is BELOW the theoretical minimum induced drag, which is
arithmetically impossible. The nacelles are `Stack` geoms of zero length. The
numbers are in ENVIRONMENT.md.

So the split is by what each method is actually for: induced drag, lift curve
and control power from the lattice; skin friction and form drag from a wetted
-area buildup on the real geometry. That is how aircraft parasite drag is
estimated in practice, it reads the same .vsp3, and it is defensible in a way
that a panel solve on a degenerate body is not.

  stability    the FULL derivative matrix -- every coefficient with respect
               to alpha, beta, p, q, r, Mach, u and each control group -- plus
               the static margin and neutral point, from `vspaero -stab`. The
               Python API has no stability input, so this stage writes the
               solver's input files through the API and then calls the binary.
               This is where Cm_q, Cl_p and Cn_r come from.

WHAT THIS DOES NOT GIVE
  - Anything post-stall. A lattice has no separation. `CLMax2D` clips the
    sections but the result is not a stall model.
  - Rotor-on-wing interference, unless the disks are switched on and loaded
    deliberately. Actuator disks default to CT = 0.4, RPM 2000 -- about 10,500
    lbf per disk on this geometry, six of them, on a ~5,000 lb aircraft. They
    are left OFF here, and `prepare_vsp.py --rotors off` is the matching
    preparation. Turning them on means setting thrust per disk from OUR rotor
    model, per flight condition, which multiplies the sweep by the number of
    thrust settings.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

__all__ = ["run", "main", "SweepError"]

GEAR_HINTS = ("gear", "wheel", "strut")
THIN_TYPES = ("Wing",)
SET_THIN, SET_THICK, SET_ALL = 3, 4, 5


class SweepError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# small helpers over the VSPAERO API, each one hiding a trap documented in
# ENVIRONMENT.md
# --------------------------------------------------------------------------

def _lifting(vsp, geoms):
    """Lifting surfaces, gear excluded.

    RAM6 builds its landing gear out of Wing geoms, so a plain type test would
    sweep struts up as lift-producing surfaces.
    """
    out = []
    for g in geoms:
        n = vsp.GetGeomName(g)
        if any(h in n.lower() for h in GEAR_HINTS):
            continue
        if vsp.GetGeomTypeName(g) in THIN_TYPES:
            out.append(g)
    return out


def _assign_sets(vsp, lifting):
    """thin = lifting surfaces; thick = EMPTY; all = everything but gear.

    Leaving ThinGeomSet at its default puts the same geoms in both sets, which
    meshes them twice (VSPAERO error 33).
    """
    vsp.SetSetName(SET_THIN, "ramsim_thin")
    vsp.SetSetName(SET_THICK, "ramsim_thick")
    vsp.SetSetName(SET_ALL, "ramsim_all")
    for g in vsp.FindGeoms():
        gear = any(h in vsp.GetGeomName(g).lower() for h in GEAR_HINTS)
        vsp.SetSetFlag(g, SET_THIN, g in lifting)
        vsp.SetSetFlag(g, SET_THICK, False)
        vsp.SetSetFlag(g, SET_ALL, not gear)
    vsp.Update()


def _polar_result(vsp, rid):
    """The one VSPAERO_Polar among the many results a sweep returns.

    ResultsVec also holds a VSPAERO_History per solve point and a
    VSPAERO_Load per point; reading index 0 of each in turn is how you get
    plausible-looking nonsense.
    """
    ids = [r for r in vsp.GetStringResults(rid, "ResultsVec")
           if vsp.GetResultsName(r) == "VSPAERO_Polar"]
    if len(ids) != 1:
        raise SweepError("expected exactly one VSPAERO_Polar result, got %d"
                         % len(ids))
    return ids[0]


def _cg_from_wing(vsp, wing, mac):
    """Moment reference at 25% MAC, in the file's own axes and units.

    ref_frame=True is load-bearing: with False, GetGeomBBoxMin returns the
    geom's LOCAL coordinates. On the Joby model that put the reference at
    x = +0.29 instead of -2.19, 0.62 MAC too far aft, which was enough to
    flip Cm_alpha positive and make a conventionally stable aircraft look
    statically unstable.

    This is still the forwardmost LE point plus a quarter MAC, not the true
    MAC leading edge, so it is a DECLARED convention rather than a measured
    aerodynamic centre. The neutral point computed from the polar is the
    quantity that does not depend on this choice.
    """
    xmin = vsp.GetGeomBBoxMin(wing, 0, True)
    return xmin.x() + 0.25 * mac


def _setup_sweep(vsp, lifting, wing, *, alpha, beta, mach, recref, ncpu,
                 wake_iter, xcg, fixed_wake=False):
    A = "VSPAEROSweep"
    vsp.SetIntAnalysisInput(A, "GeomSet", [SET_THICK])
    vsp.SetIntAnalysisInput(A, "ThinGeomSet", [SET_THIN])
    # Sref/bref/cref default to 100/1/1 -- not the geometry's. COMPONENT_REF
    # makes VSPAERO read them off the wing; the solver log then prints the
    # value it used. (GetDoubleAnalysisInput("Sref") still returns 100
    # afterwards: that is the unused manual field.)
    vsp.SetIntAnalysisInput(A, "RefFlag", [vsp.COMPONENT_REF])
    vsp.SetStringAnalysisInput(A, "WingID", [wing])
    a0, a1, na = alpha
    vsp.SetDoubleAnalysisInput(A, "AlphaStart", [a0])
    vsp.SetDoubleAnalysisInput(A, "AlphaEnd", [a1])
    vsp.SetIntAnalysisInput(A, "AlphaNpts", [na])
    b0, b1, nb = beta
    vsp.SetDoubleAnalysisInput(A, "BetaStart", [b0])
    vsp.SetDoubleAnalysisInput(A, "BetaEnd", [b1])
    vsp.SetIntAnalysisInput(A, "BetaNpts", [nb])
    vsp.SetDoubleAnalysisInput(A, "MachStart", [mach])
    vsp.SetDoubleAnalysisInput(A, "MachEnd", [mach])
    vsp.SetIntAnalysisInput(A, "MachNpts", [1])
    vsp.SetDoubleAnalysisInput(A, "Machref", [mach])
    vsp.SetDoubleAnalysisInput(A, "ReCref", [recref])
    vsp.SetIntAnalysisInput(A, "ReCrefNpts", [1])
    vsp.SetDoubleAnalysisInput(A, "Xcg", [xcg])
    vsp.SetDoubleAnalysisInput(A, "Ycg", [0.0])
    vsp.SetDoubleAnalysisInput(A, "Zcg", [0.0])
    vsp.SetIntAnalysisInput(A, "NCPU", [ncpu])
    vsp.SetIntAnalysisInput(A, "WakeNumIter", [wake_iter])
    vsp.SetIntAnalysisInput(A, "FixedWakeFlag", [1 if fixed_wake else 0])
    vsp.Update()
    return A


def _read_polar(vsp, rid, keys):
    """Read fields out of the one VSPAERO_Polar result, in stability axes."""
    r = _polar_result(vsp, rid)
    return {k: [_sign(k) * float(x)
                for x in vsp.GetDoubleResults(r, _field(k))]
            for k in keys}


# VSPAERO_Polar's name for L/D is L_D; VSPAERO_History's is L/D. Mapping the
# repo's own names once here keeps that out of the call sites.
_FIELDS = {"alpha": "Alpha", "beta": "Beta", "CL": "CLtot", "CD": "CDtot",
           "CDi": "CDi", "CDo": "CDo", "CY": "CStot", "Cl": "CMxtot",
           "Cm": "CMytot", "Cn": "CMztot", "LD": "L_D", "e": "E"}

# SIGN CONVENTION, stated once and applied everywhere.
#
# VSPAERO reports BOTH its raw moments (CMx, CMy, CMz) and the stability-axis
# set (CMl, CMm, CMn), and they differ by a sign flip on roll and yaw:
# CMl = -CMx, CMn = -CMz, CMm = +CMy. VSPAERO_Polar only carries the raw set,
# so reading CMxtot straight through gives roll and yaw backwards from every
# flight-dynamics text -- and the error is invisible, because the magnitudes
# are right.
#
# The check that settles it: with the flip, the Joby model gives Cl_beta
# = -0.092 and Cn_beta = +0.104. Negative Cl_beta is the dihedral effect and
# positive Cn_beta is directional stability, which is what a conventional
# aircraft must have. Without the flip both have the unstable sign.
#
# Everything this module emits as Cl, Cm, Cn is therefore stability-axis.
_FLIP = {"Cl": -1.0, "Cn": -1.0}


def _field(k):
    return _FIELDS.get(k, k)


def _sign(k):
    return _FLIP.get(k, 1.0)


def _deflection_parms(vsp):
    """One DeflectionAngle parm per VSPAERO control-surface group, in order."""
    c = vsp.FindContainer("VSPAEROSettings", 0)
    return [p for p in vsp.FindContainerParmIDs(c)
            if vsp.GetParmName(p) == "DeflectionAngle"]


# --------------------------------------------------------------------------
# the stages
# --------------------------------------------------------------------------

def _stage_polar(vsp, lifting, wing, cfg, log):
    log("polar: alpha sweep, %d points" % cfg["alpha"][2])
    A = _setup_sweep(vsp, lifting, wing, alpha=cfg["alpha"], beta=(0.0, 0.0, 1),
                     **cfg["solver"])
    rid = vsp.ExecAnalysis(A)
    p = _read_polar(vsp, rid, ("alpha", "CL", "CD", "CDi", "CDo", "Cm", "LD", "e"))
    # dCL/dalpha by least squares over the linear part, which is the number a
    # trim solver differentiates; a two-point slope would depend on which two.
    a = [math.radians(x) for x in p["alpha"]]
    cl = p["CL"]
    n = len(a)
    sa, scl = sum(a), sum(cl)
    saa = sum(x * x for x in a)
    sacl = sum(x * y for x, y in zip(a, cl))
    den = n * saa - sa * sa
    p["CL_alpha_per_rad"] = (n * sacl - sa * scl) / den if den else None
    p["CL_0"] = (scl - p["CL_alpha_per_rad"] * sa) / n if den else None
    cm = p["Cm"]
    scm = sum(cm)
    sacm = sum(x * y for x, y in zip(a, cm))
    p["Cm_alpha_per_rad"] = (n * sacm - sa * scm) / den if den else None

    # The neutral point, which is the honest version of "where is the
    # aerodynamic centre". x_np = x_ref - (Cm_alpha / CL_alpha) * cref is
    # exact in the linear range and does NOT depend on the arbitrary 25%-MAC
    # reference: move x_ref and Cm_alpha moves with it, leaving x_np alone.
    # Static margin is then a number a trim or control design can use.
    cla, cma = p["CL_alpha_per_rad"], p["Cm_alpha_per_rad"]
    cref, xref = cfg["mac"], cfg["solver"]["xcg"]
    if cla:
        p["x_neutral_point"] = xref - (cma / cla) * cref
        p["static_margin_MAC"] = (p["x_neutral_point"] - xref) / cref
        p["stable_in_pitch"] = bool(cma < 0)
    return p


def _stage_lateral(vsp, lifting, wing, cfg, log):
    b = cfg["beta"]
    log("lateral: beta sweep %+g..%+g deg at alpha %g" % (b[0], b[1], cfg["alpha_ref"]))
    A = _setup_sweep(vsp, lifting, wing,
                     alpha=(cfg["alpha_ref"], cfg["alpha_ref"], 1),
                     beta=b, **cfg["solver"])
    rid = vsp.ExecAnalysis(A)
    p = _read_polar(vsp, rid, ("beta", "CY", "Cl", "Cn"))
    # Central difference about beta = 0 if the sweep straddles it, otherwise
    # an end-to-end slope. Either way it is a slope over the span swept, and
    # the sweep is reported alongside so nobody has to guess.
    if len(p["beta"]) >= 2:
        db = math.radians(p["beta"][-1] - p["beta"][0])
        for k in ("CY", "Cl", "Cn"):
            p["%s_beta_per_rad" % k] = (p[k][-1] - p[k][0]) / db if db else None
    return p


def _stage_controls(vsp, lifting, wing, cfg, log):
    """Control derivatives AND the large-deflection curve, per channel.

    The derivative is the central difference at the SMALLEST deflection
    (default +/-5 deg), as before. The curve is the same solve at every
    deflection in `deflect_deg` (default 5, 10, 20 deg, both signs) plus the
    undeflected base, so a consumer can see -- and model -- what is not
    linear. Drag is the reason: the lattice's CD change is close to
    quadratic in deflection, and extrapolating the +/-5 deg slope to a
    -20 deg trim deflection subtracted 0.02-0.03 from CD (trimmed L/D 25%
    optimistic). See table.TableAero, which fits a quadratic per coefficient.
    """
    n = vsp.GetNumControlSurfaceGroups()
    if n == 0:
        log("controls: no control-surface groups in this file -- skipping. "
            "Run prepare_vsp.py first, or there will be no control "
            "derivatives.")
        return None
    parms = _deflection_parms(vsp)
    if len(parms) != n:
        raise SweepError("%d control groups but %d DeflectionAngle parms"
                         % (n, len(parms)))
    ds = cfg["deflect_deg"]
    ds = sorted({abs(float(x)) for x in (ds if isinstance(ds, (list, tuple))
                                         else [ds])})
    d = ds[0]
    keys = ("CL", "CD", "CDi", "CY", "Cl", "Cm", "Cn")
    out = {"deflect_deg": d, "deflect_deg_all": ds, "groups": {}}
    a = cfg["alpha_ref"]

    def solve(i, defl):
        for p in parms:
            vsp.SetParmVal(p, 0.0)
        if i is not None:
            vsp.SetParmVal(parms[i], defl)
        vsp.Update()
        A = _setup_sweep(vsp, lifting, wing, alpha=(a, a, 1),
                         beta=(0.0, 0.0, 1), **cfg["solver"])
        rid = vsp.ExecAnalysis(A)
        r = _read_polar(vsp, rid, keys)
        return {k: r[k][0] for k in keys}

    base = solve(None, 0.0)
    out["base"] = base
    for i in range(n):
        name = vsp.GetVSPAEROControlGroupName(i)
        log("controls: %s, delta = +/-%s deg" % (name, ",".join("%g" % x for x in ds)))
        res = {}
        for x in ds:
            for sign in (+1, -1):
                res[sign * x] = solve(i, sign * x)
        dd = math.radians(2.0 * d)
        rec = {"%s_delta_per_rad" % k: (res[+d][k] - res[-d][k]) / dd
               for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")}
        sym = ("CL", "Cm")
        asym = ("CY", "Cl", "Cn")
        on = max(abs(rec["%s_delta_per_rad" % k]) for k in sym)
        off = max(abs(rec["%s_delta_per_rad" % k]) for k in asym)
        primary = "symmetric" if on >= off else "antisymmetric"
        rec["measured_as"] = primary
        rec["cross_coupling"] = (off / on if primary == "symmetric" and on
                                 else on / off if off else None)
        rec["at_plus"] = res[+d]
        rec["at_minus"] = res[-d]
        dl = sorted(res)
        rec["curve"] = {"delta_deg": dl,
                        **{k: [res[x][k] - base[k] for x in dl] for k in keys},
                        "note": "increments over the undeflected base at "
                                "this alpha"}
        out["groups"][name] = rec
        log("controls: %s reads as %s, cross-coupling %.3f; dCD at -%g/+%g: "
            "%+.4f/%+.4f" % (name, primary, rec["cross_coupling"] or float("nan"),
                             ds[-1], ds[-1], res[-ds[-1]]["CD"] - base["CD"],
                             res[ds[-1]]["CD"] - base["CD"]))
    for p in parms:
        vsp.SetParmVal(p, 0.0)
    vsp.Update()
    return out


def _stage_bodies(vsp, wing, cfg, mass, log):
    """Geometry of every non-lifting body, for the body corrections that the
    lattice cannot make (it excludes the bodies; see the module docstring).
    table.TableAero turns these into Cm_alpha and Cn_beta increments."""
    to_m = {"m": 1.0, "ft": 0.3048, "in": 0.0254}.get(cfg["units"], 1.0)
    vols = {}
    for c in (mass or {}).get("components") or []:
        vols.setdefault(c["name"], []).append(c["volume"])
    out = []
    for g in vsp.FindGeoms():
        t = vsp.GetGeomTypeName(g)
        n = vsp.GetGeomName(g)
        if t in ("Wing", "Propeller", "Disk", "Blank", "Mesh", "NGonMesh") or \
                any(h in n.lower() for h in GEAR_HINTS):
            continue
        copies = max(1, len(vols.get(n, [])) or 1)
        mn = vsp.GetGeomBBoxMin(g, 0, True)
        mx = vsp.GetGeomBBoxMax(g, 0, True)
        v = vols.get(n)
        out.append({
            "name": n, "type": t, "copies": copies,
            "volume_m3": (v[0] * to_m ** 3) if v else None,
            "x_m": [mn.x() * to_m, mx.x() * to_m],
            "y_m": [mn.y() * to_m, mx.y() * to_m],
            "z_m": [mn.z() * to_m, mx.z() * to_m],
        })
    xs = vsp.GetXSecSurf(wing, 0)
    root = vsp.GetXSec(xs, 1)
    rc = vsp.GetParmVal(vsp.GetXSecParm(root, "Root_Chord"))
    # root LE: the surface point at u=0 nearest the nose
    p0 = min((vsp.CompPnt01(wing, 0, 0.0, w / 100.0) for w in range(101)),
             key=lambda p: p.x())
    log("bodies: %d non-lifting bodies recorded" % len(out))
    return {"bodies": out,
            "wing_root_quarter_chord_x_m": (p0.x() + 0.25 * rc) * to_m,
            "wing_root_chord_m": rc * to_m}


COEFS = ("CFx", "CFy", "CFz", "CMx", "CMy", "CMz",
         "CL", "CD", "CS", "CMl", "CMm", "CMn")

# VSPAERO's column names -> the names a flight-dynamics model uses. p, q and r
# are the rate derivatives: see _stage_stability for why they need no further
# non-dimensionalising.
DERIV_COL = {"Alpha": "alpha", "Beta": "beta", "p": "p", "q": "q", "r": "r",
             "Mach": "mach", "U": "u"}


def parse_stab(path, group_names=()):
    """Read a VSPAERO .stab file into {coefficient: {wrt: value}}.

    Layout: a flight-condition block, a table of perturbed cases, then the
    derivative matrix under a line beginning 'Coef', then a results block
    carrying SM and X_np. Control-group columns come through as ConGrp_1..N
    and are renamed from `group_names`, in the order the groups were created,
    because 'ConGrp_3' is not a thing anyone can check by eye.
    """
    with open(path) as fh:
        lines = fh.read().splitlines()

    cols, derivs, results = None, {}, {}
    for ln in lines:
        t = ln.split()
        if not t:
            continue
        if t[0] == "Coef" and cols is None:
            # Coef <base> <wrt...>; the base column is unnamed in the header.
            cols = t[2:]
            continue
        if cols and t[0] in COEFS and len(t) >= 2:
            rec = {"base": float(t[1])}
            for i, c in enumerate(cols):
                j = i + 2
                if j >= len(t):
                    break
                key = DERIV_COL.get(c)
                if key is None and c.startswith("ConGrp_"):
                    n = int(c.split("_")[1]) - 1
                    key = ("d_%s" % group_names[n]) if n < len(group_names) \
                        else "d_%s" % c
                if key:
                    rec[key] = float(t[j])
            derivs[t[0]] = rec
        elif t[0] in ("SM", "X_np") and len(t) >= 2:
            results[t[0]] = float(t[1])
    if not derivs:
        raise SweepError("no derivative matrix found in %s" % path)
    return derivs, results


def _stage_stability(vsp, lifting, wing, cfg, out_dir, log, unsteady=()):
    """The full stability matrix, rate derivatives included.

    The Python API has no input for this: VSPAEROSweep exposes no stability
    mode and the STABILITY_* enums are unreachable from it. The SOLVER has it
    -- `vspaero -stab` -- so this stage writes the solver's input files
    through the API (StopBeforeRun), then invokes the binary itself. That is
    not a workaround; -stab is the documented interface, and the API simply
    does not wrap it.

    WHY THE RATES NEED NO FURTHER SCALING. VSPAERO perturbs p, q and r by
    0.01 rad/Tunit and reports per-radian derivatives, which leaves the
    question of whether they are per physical rate or per the conventional
    reduced rate (q*cref/2V). Measured: over Vinf 100 -> 200 -> 400, Cm_q
    moves -15.700 -> -15.746 -> -15.837, i.e. 0.9% across a 4x speed change,
    and Cl_p and Cn_r hold to 0.1%. A per-physical-rate derivative would have
    changed by 4x. So these are already the conventional non-dimensional
    derivatives, and the residual drift is the finite-difference step
    interacting with the wake, not a scale factor.

    SIGN CONVENTION. Use CMl/CMm/CMn, not CMx/CMy/CMz: the file carries both,
    and they differ by a sign flip on the roll and yaw axes. CMl/CMm/CMn are
    the stability-axis set a 6DoF model expects.

    `-stab` perturbs the rates quasi-steadily. `-pstab`/`-qstab`/`-rstab` run
    a genuinely unsteady rate sweep: more faithful, much slower, and left to
    the caller to ask for.
    """
    import subprocess

    exe = os.path.join(os.path.dirname(openvsp_dir()), "vspaero")
    if not os.path.exists(exe):
        exe = os.path.join(openvsp_dir(), "vspaero")
    if not os.path.exists(exe):
        return {"error": "vspaero binary not found next to the openvsp "
                         "package; cannot run -stab"}

    a = cfg["alpha_ref"]
    A = _setup_sweep(vsp, lifting, wing, alpha=(a, a, 1), beta=(0.0, 0.0, 1),
                     fixed_wake=cfg.get("fixed_wake", False), **cfg["solver"])
    # Write the solver's input files and stop. Without this the API would
    # solve the case first, which is pure waste: -stab solves it again.
    vsp.SetIntAnalysisInput(A, "StopBeforeRun", [1])
    vsp.Update()
    vsp.ExecAnalysis(A)
    vsp.SetIntAnalysisInput(A, "StopBeforeRun", [0])
    vsp.Update()

    stem = os.path.join(out_dir, "_sweep_working")
    if not os.path.exists(stem + ".vspaero"):
        return {"error": "no %s.vspaero written; cannot run -stab" % stem}

    names = [vsp.GetVSPAEROControlGroupName(i)
             for i in range(vsp.GetNumControlSurfaceGroups())]
    out = {"control_groups": names, "modes": {}}

    for flag in ("-stab",) + tuple(unsteady):
        log("stability: %s" % flag)
        cmd = [exe, "-omp", str(cfg["solver"]["ncpu"]), flag, stem]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        f = stem + ".stab"
        if not os.path.exists(f):
            out["modes"][flag] = {
                "error": "no .stab file; vspaero exited %d" % r.returncode,
                "tail": (r.stdout or r.stderr or "")[-400:]}
            continue
        derivs, res = parse_stab(f, names)
        # Keep a copy per mode: each run overwrites the same .stab.
        keep = stem + flag.replace("-", "_") + ".stab"
        os.replace(f, keep)
        out["modes"][flag] = {
            "derivatives": derivs,
            "static_margin_MAC": res.get("SM"),
            "x_neutral_point": res.get("X_np"),
            "file": os.path.relpath(keep, out_dir),
        }

    st = out["modes"].get("-stab", {}).get("derivatives")
    out["wake"] = "fixed" if cfg.get("fixed_wake") else "relaxed"
    if st:
        # The six a 6DoF model asks for first, in the stability-axis
        # convention, named the way a flight-dynamics text names them.
        out["rates"] = {
            "Cl_p": st["CMl"].get("p"), "Cl_r": st["CMl"].get("r"),
            "Cm_q": st["CMm"].get("q"), "Cm_alpha": st["CMm"].get("alpha"),
            "Cn_r": st["CMn"].get("r"), "Cn_p": st["CMn"].get("p"),
            "CL_q": st["CL"].get("q"), "CY_p": st["CS"].get("p"),
            "CY_r": st["CS"].get("r"),
        }
        out["rates_units"] = ("per radian of the conventional reduced rate "
                             "(p*b/2V, q*cref/2V, r*b/2V); verified "
                             "Vinf-independent")
    return out


def _crosscheck_controls(controls, stab, log):
    """Compare the two independent routes to each control derivative.

    The controls stage central-differences the whole solve at +/-5 degrees;
    `-stab` perturbs by 0.1 degrees inside the solver. Same quantity, nothing
    shared but the geometry, so agreement is evidence and disagreement is
    information: a large gap means the derivative is NONLINEAR over +/-5
    degrees, which is a fact about the surface, not an error in either method.

    Reported, never reconciled. Picking one silently would throw away the only
    check available.
    """
    if not controls or not stab or "derivatives" not in \
            (stab.get("modes", {}).get("-stab") or {}):
        return None
    d = stab["modes"]["-stab"]["derivatives"]
    # CMl/CMm/CMn are the stability-axis moments, matching the sign
    # convention the controls stage reads out of VSPAERO_Polar's CMxtot etc.
    # Both sides are stability-axis now: the controls stage flips CMx and CMz
    # on the way out (see _FLIP), and the .stab file's CMl/CMm/CMn are
    # already that set. Pairing the flipped values against CMx/CMz instead is
    # how this check first reported 200% "nonlinearity" that was a sign.
    pair = {"CL": "CL", "CD": "CD", "CY": "CS",
            "Cl": "CMl", "Cm": "CMm", "Cn": "CMn"}
    out, flagged = {}, []
    for name, rec in controls["groups"].items():
        row = {}
        got = {}
        for ours, theirs in pair.items():
            a = rec.get("%s_delta_per_rad" % ours)
            b = (d.get(theirs) or {}).get("d_%s" % name)
            if a is not None and b is not None:
                got[ours] = (a, b)
        # The floor is 5% of this channel's OWN largest derivative, not a
        # fixed number. An aileron's pitching moment is 0.009 against a
        # rolling moment of 0.21: the two methods "disagree" about it by 97%,
        # and both are saying an aileron does not pitch the aircraft. A fixed
        # floor either keeps that noise or suppresses a real term on a channel
        # whose authority is small.
        biggest = max((max(abs(a), abs(b)) for a, b in got.values()),
                      default=0.0)
        floor = max(0.05 * biggest, 1e-4)
        # A deflection that is antisymmetric about the centreline cannot
        # produce lift, drag or pitching moment on a symmetric aircraft at
        # zero sideslip -- the two sides cancel exactly. A symmetric one
        # cannot produce side force, roll or yaw. That is a symmetry
        # argument, not a modelling assumption, so whichever method breaks it
        # is the one that is wrong, and no amount of agreement elsewhere
        # rescues it.
        anti = rec.get("measured_as") == "antisymmetric"
        must_vanish = ("CL", "CD", "Cm") if anti else ("CY", "Cl", "Cn")
        for ours, (a, b) in got.items():
            scale = max(abs(a), abs(b))
            rel = None if scale < floor else abs(a - b) / scale
            r = {"finite_diff_5deg": a, "stab_0p1deg": b,
                 "rel_difference": rel, "below_noise_floor": rel is None}
            if ours in must_vanish and biggest:
                r["must_vanish_by_symmetry"] = True
                r["finite_diff_residual"] = abs(a) / biggest
                r["stab_residual"] = abs(b) / biggest
                bad = [m for m, v in (("finite_diff_5deg", a),
                                      ("stab_0p1deg", b))
                       if abs(v) / biggest > 0.05]
                if bad:
                    r["violates_symmetry"] = bad
                    flagged.append("%s/%s: %s non-zero where symmetry "
                                   "forbids it" % (name, ours, "+".join(bad)))
            elif rel is not None and rel > 0.25:
                flagged.append("%s/%s nonlinear (%.0f%%)"
                               % (name, ours, 100 * rel))
            row[ours] = r
        row["_noise_floor"] = floor
        row["_measured_as"] = rec.get("measured_as")
        out[name] = row
    if flagged:
        log("stability: %s" % "; ".join(flagged))
    return {"note": "finite_diff_5deg central-differences the full solve at "
                    "+/-5 deg; stab_0p1deg is VSPAERO's own 0.1 deg "
                    "perturbation. Nothing is shared but the geometry, so "
                    "agreement is evidence. A large rel_difference means the "
                    "derivative is nonlinear over +/-5 deg, not that one is "
                    "wrong: use the 0.1 deg value for a linear model and the "
                    "5 deg value for large-deflection work. Terms below the "
                    "per-channel noise floor are marked and not flagged.",
            "agreement": "On the derivatives each channel is FOR, the two "
                         "methods agree to 4-10%: roll Cl, pitch Cm, yaw "
                         "Cn/CY, flaperon CL. Differences on the remaining "
                         "terms are classified below as nonlinearity or as a "
                         "symmetry violation.",
            "stab_control_columns_warning":
                "USE THE FINITE DIFFERENCE FOR CONTROL DERIVATIVES. On an "
                "ANTISYMMETRIC channel, `vspaero -stab` returns large "
                "non-zero CL, CD and Cm -- on the Joby roll channel, CL "
                "+0.359 and Cm -1.220 -- for a deflection whose two sides "
                "must cancel exactly. The finite difference returns 2e-4 and "
                "-6e-4, which is zero to solver noise. The most likely cause "
                "is that -stab's control-group perturbation does not apply "
                "the per-surface GAINS, so it deflects an antisymmetric "
                "group as though it were symmetric. This affects only the "
                "ConGrp_* columns: the alpha, beta and RATE columns involve "
                "no control group and are unaffected, and the rate "
                "derivatives remain the reason this stage exists.",
            "nonlinear_above_25pct": flagged,
            "by_group": out}


def _rate_spread(fixed, relaxed):
    """How far apart the two wake models are, per rate derivative.

    This is the uncertainty to carry into a 6DoF model. It is not solver
    noise -- the fixed-wake number is exactly repeatable -- it is a real
    disagreement between a prescribed and a relaxed wake, and the truth is
    somewhere between them.
    """
    a, b = fixed.get("rates"), (relaxed or {}).get("rates")
    if not a or not b:
        return None
    out = {}
    for k in a:
        if a[k] is None or b.get(k) is None:
            continue
        scale = max(abs(a[k]), abs(b[k]))
        out[k] = {"fixed_wake": a[k], "relaxed_wake": b[k],
                  "rel_spread": (abs(a[k] - b[k]) / scale) if scale > 1e-9
                  else None}
    return out


def openvsp_dir():
    import openvsp
    return os.path.dirname(os.path.abspath(openvsp.__file__))


def _stage_parasite(vsp, wing, cfg, log):
    log("parasite: wetted-area buildup over the full configuration")
    A = "ParasiteDrag"
    imperial = cfg["units"] in ("ft", "in")
    vsp.SetIntAnalysisInput(A, "GeomSet", [SET_ALL])
    vsp.SetIntAnalysisInput(A, "LengthUnit",
                            [vsp.LEN_FT if cfg["units"] == "ft" else
                             vsp.LEN_IN if cfg["units"] == "in" else vsp.LEN_M])
    vsp.SetIntAnalysisInput(A, "AltLengthUnit",
                            [vsp.PD_UNITS_IMPERIAL if imperial
                             else vsp.PD_UNITS_METRIC])
    vsp.SetIntAnalysisInput(A, "RefFlag", [vsp.COMPONENT_REF])
    vsp.SetStringAnalysisInput(A, "WingID", [wing])
    # ParasiteDrag IGNORES its own "Mach" input: Vinf drives the condition,
    # and Vinf defaults to 500 (ft/s here) -- Mach 0.456 at 5000 ft, Re 1.1e7
    # on the wing instead of 4.2e6, and CD0 20% low because Cf falls with Re.
    # Asking in Mach directly removes the unit question as well.
    vsp.SetIntAnalysisInput(A, "VelocityUnit", [vsp.V_UNIT_MACH])
    vsp.SetDoubleAnalysisInput(A, "Vinf", [cfg["solver"]["mach"]])
    vsp.SetDoubleAnalysisInput(A, "Altitude", [cfg["altitude"]])
    vsp.SetIntAnalysisInput(A, "TurbCfEqnChoice",
                            [vsp.CF_TURB_IMPLICIT_KARMAN_SCHOENHERR])
    vsp.Update()
    rid = vsp.ExecAnalysis(A)
    g = lambda k: [float(x) for x in vsp.GetDoubleResults(rid, k)]
    comps = []
    labels = list(vsp.GetStringResults(rid, "Comp_Label"))
    cd, swet, f, re, ff, q, lref = (g("Comp_CD"), g("Comp_Swet"), g("Comp_f"),
                                    g("Comp_Re"), g("Comp_FFOut"), g("Comp_Q"),
                                    g("Comp_Lref"))
    for i, name in enumerate(labels):
        pick = lambda v: (v[i] if i < len(v) else None)
        comps.append({"name": name, "CD": pick(cd), "Swet": pick(swet),
                      "f": pick(f), "Re": pick(re), "form_factor": pick(ff),
                      "interference_Q": pick(q), "Lref": pick(lref)})
    return {"CD0": g("Total_CD_Total")[0],
            "CD0_geometry_only": (g("Geom_CD_Total") or [None])[0],
            "Sref": (g("FC_Sref") or [None])[0],
            "mach": (g("FC_Mach") or [None])[0],
            "altitude": cfg["altitude"],
            "turb_cf_eqn": (list(vsp.GetStringResults(rid, "TurbCfEqnName"))
                            or [None])[0],
            "components": comps,
            "note": "Rotor/propeller geoms are not included by ParasiteDrag; "
                    "their drag belongs to the rotor model."}


def _stage_mass(vsp, cfg, log):
    """Mass, CG and the inertia tensor -- the terms a 6DoF model cannot run
    without and that no aero solve provides.

    The .vsp3 assigns no material densities, so MassProp on its own returns
    mass == volume and a zero inertia tensor. The volumes ARE real geometry,
    so this stage uses them: every component is given the SAME density,
    chosen so the total comes to the aircraft's known gross mass, and
    MassProp is run again.

    That is a uniform-density approximation and it is wrong in a knowable
    direction. A real airframe carries its mass in the structure, the
    battery and the payload, not spread evenly through the enclosed volume,
    and the fuselage is 70% of this aircraft's volume. Expect the inertia to
    be biased by tens of percent, and expect Ixx -- which depends on how
    much mass sits out at the wingtips and nacelles -- to be the worst of
    the three. It is an order-of-magnitude figure to start a 6DoF model
    with and to replace component by component, not a mass properties
    report. The per-component masses are included so that re-weighting is a
    matter of editing numbers rather than re-deriving them.
    """
    A = "MassProp"
    vsp.SetIntAnalysisInput(A, "Set", [SET_ALL])
    vsp.SetIntAnalysisInput(A, "NumMassSlices", [40])
    vsp.Update()
    rid = vsp.ExecAnalysis(A)
    g = lambda k: _num1(vsp, rid, k)
    vol = g("Total_Volume")

    out = {"volume": vol, "units_of_length": cfg["units"]}
    target = cfg.get("mass_kg")
    if not target or not vol:
        out["warning"] = (
            "No target mass given, so densities were not set: mass == volume "
            "and the inertia tensor is zero. Pass mass_kg to get an "
            "estimate.")
        out["mass"], out["CG"], out["I"] = g("Total_Mass"), None, {}
        return out

    # One density for everything, scaled so the total lands on the target.
    rho = target / vol
    n = 0
    for geom in vsp.FindGeoms():
        pid = vsp.GetParm(geom, "Density", "Mass_Props")
        if pid:
            vsp.SetParmVal(pid, rho)
            n += 1
    vsp.Update()
    rid = vsp.ExecAnalysis(A)
    g = lambda k: _num1(vsp, rid, k)

    def cg():
        try:
            v = vsp.GetVec3dResults(rid, "Total_CG")[0]
            return [v.x(), v.y(), v.z()]
        except Exception:                                        # noqa: BLE001
            return None

    to_m = {"m": 1.0, "ft": 0.3048, "in": 0.0254}.get(cfg["units"], 1.0)
    I = {k: g("Total_" + k)
         for k in ("Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz")}
    c = cg()
    out.update({
        "mass": g("Total_Mass"),
        "target_mass_kg": target,
        "uniform_density": rho,
        "n_geoms_with_density": n,
        "CG": c,
        "CG_m": [round(v * to_m, 4) for v in c] if c else None,
        "I": I,
        # Inertia comes out in mass x length^2 of the FILE's length unit.
        "I_kg_m2": {k: (round(v * to_m ** 2, 2) if v is not None else None)
                    for k, v in I.items()},
        "components": [
            {"name": nm, "volume": v, "mass_kg": round(mm, 2),
             "mass_fraction": round(mm / target, 4) if target else None}
            for nm, v, mm in zip(
                list(vsp.GetStringResults(rid, "Comp_Name")),
                [float(x) for x in vsp.GetDoubleResults(rid, "Comp_Vol")],
                [float(x) for x in vsp.GetDoubleResults(rid, "Comp_Mass")])],
        "method": "uniform density scaled to the target gross mass",
        "caveat": "UNIFORM DENSITY. Mass is spread evenly through the "
                  "enclosed volume, so the fuselage -- about 70% of this "
                  "aircraft's volume -- carries about 70% of its mass, and "
                  "the battery, structure and payload are nowhere in "
                  "particular. Treat the inertia as order-of-magnitude, "
                  "worst in Ixx, and replace it component by component.",
    })
    log("mass: %.0f kg over %d components, Ixx/Iyy/Izz = %.0f/%.0f/%.0f kg.m2"
        % (out["mass"], len(out["components"]),
           out["I_kg_m2"]["Ixx"] or 0, out["I_kg_m2"]["Iyy"] or 0,
           out["I_kg_m2"]["Izz"] or 0))
    return out


def _rotor_placement(vsp, log):
    """Where each rotor is and which way it points, from the live model.

    The 6DoF model needs this to put a thrust vector somewhere: a rotor at an
    unknown station produces a moment of unknown sign.
    """
    out = []
    for g in vsp.FindGeoms():
        if vsp.GetGeomTypeName(g) not in ("Propeller", "Disk"):
            continue
        rec = {"name": vsp.GetGeomName(g), "geom_id": g,
               "type": vsp.GetGeomTypeName(g)}
        for parm, group in (("Diameter", "Design"), ("PropMode", "Design"),
                            ("NumBlade", "Design"), ("Feather", "Design"),
                            ("Beta34", "Design"), ("Precone", "Design"),
                            ("Solidity", "Design"), ("Rotate", "Design"),
                            ("ReverseFlag", "Design"),
                            # ABSOLUTE station, not relative: a rotor's moment
                            # arm is about the aircraft, not its parent geom.
                            ("X_Location", "XForm"), ("Y_Location", "XForm"),
                            ("Z_Location", "XForm"), ("X_Rotation", "XForm"),
                            ("Y_Rotation", "XForm"), ("Z_Rotation", "XForm"),
                            ("Sym_Planar_Flag", "Sym")):
            pid = vsp.GetParm(g, parm, group)
            if pid:
                rec[parm] = vsp.GetParmVal(pid)
        out.append(rec)
    log("propulsion: %d rotor geoms placed" % len(out))
    return out


def _stage_propulsion(vsp, blade_src, out_dir, cfg, log):
    """Rotor placement, plus the radial blade geometry per distinct rotor.

    Two separate reads, for a reason that bit once already: BladeElement
    SEGFAULTS on a Propeller whose PropMode is PROP_DISK -- an actuator disk
    has no blade to export. So placement comes from the live (prepared) model,
    and the blade geometry from a fresh load of the UNPREPARED file, where the
    blades are still blades.
    """
    placement = _rotor_placement(vsp, log)
    if not placement:
        return None

    blades, err = {}, None
    try:
        vsp.ClearVSPModel()
        vsp.ReadVSPFile(blade_src)
        bem_dir = os.path.join(out_dir, "bem")
        os.makedirs(bem_dir, exist_ok=True)
        seen = set()
        for g in vsp.FindGeoms():
            if vsp.GetGeomTypeName(g) != "Propeller":
                continue
            mode = vsp.GetParm(g, "PropMode", "Design")
            # PROP_BLADES (0) and PROP_BOTH (1) both carry blade geometry;
            # only PROP_DISK (2) has none, and BladeElement SEGFAULTS on it.
            # RAM6 ships as PROP_BOTH, which an == PROP_BLADES test skips.
            if mode and int(round(vsp.GetParmVal(mode))) == int(vsp.PROP_DISK):
                continue
            name = vsp.GetGeomName(g)
            if name in seen:
                continue                      # identical geoms, e.g. RAM6's
            seen.add(name)
            f = os.path.join(bem_dir, "%s.bem" % name.replace("/", "_"))
            A = "BladeElement"
            vsp.SetStringAnalysisInput(A, "PropID", [g])
            vsp.SetIntAnalysisInput(A, "ExportBEMFlag", [1])
            vsp.SetStringAnalysisInput(A, "BEMFileName", [f])
            vsp.Update()
            rid = vsp.ExecAnalysis(A)
            g1 = lambda k: _num1(vsp, rid, k)
            gv = lambda k: [float(x) for x in vsp.GetDoubleResults(rid, k)]
            # Center and Normal come out of the BEM export in ABSOLUTE model
            # coordinates, which is exactly the hub station and thrust axis a
            # 6DoF model needs -- better than reassembling them from parms.
            def vec3(k):
                try:
                    v = vsp.GetVec3dResults(rid, k)[0]
                    return [v.x(), v.y(), v.z()]
                except Exception:                                # noqa: BLE001
                    return None
            blades[name] = {
                "diameter": g1("Diameter"), "n_blade": g1("Num_Blade"),
                "n_sections": g1("Num_Sections"), "beta_3_4": g1("Beta34"),
                "feather": g1("Feather"), "pre_cone": g1("Pre_Cone"),
                # Radial distributions: r/R and the blade's chord, twist and
                # thickness at each station. This IS the blade-element input.
                "r_over_R": gv("Radius"), "chord_over_R": gv("Chord"),
                "twist_deg": gv("Twist"), "thick_over_chord": gv("Thick"),
                "sweep_deg": gv("Sweep"), "rake": gv("Rake"),
                "skew": gv("Skew"), "CLi": gv("CLi"),
                "hub_center": vec3("Center"),
                "thrust_axis": vec3("Normal"),
                "angle_convention": "OpenVSP BEM: Twist is the local blade "
                                    "angle in degrees as written to the .bem "
                                    "file's header block; check that header "
                                    "before feeding it to a BE model.",
                "bem_file": (os.path.relpath(f, out_dir)
                             if os.path.exists(f) else None),
            }
            log("propulsion: blade geometry for %s, %d stations"
                % (name, len(blades[name]["r_over_R"])))
    except Exception as e:                                       # noqa: BLE001
        err = "%s: %s" % (type(e).__name__, e)
        log("propulsion: blade export failed (%s)" % err)

    return {"placement": placement, "blades": blades, "blade_error": err,
            "blade_source": os.path.basename(blade_src),
            "note": "Blade GEOMETRY, not a performance map. VSPAERO is not "
                    "asked for CT(J) here: that needs one unsteady propeller "
                    "run per advance ratio. Feed these distributions to a "
                    "blade-element model, or keep using the rotor model in "
                    "ramsim.vehicle.dynamics."}


# --------------------------------------------------------------------------

def run(src, out, *, alpha=(-4.0, 12.0, 9), beta=(-6.0, 6.0, 3),
        alpha_ref=2.0, mach=0.17, altitude=5000.0, recref=1.0e7,
        deflect_deg=(5.0, 10.0, 20.0), ncpu=8, wake_iter=5, units="m", stages=None,
        blade_src=None, unsteady=(), mass_kg=None, log=print) -> dict:
    """Sweep `src` (a prepared .vsp3) and write a JSON table at `out`."""
    import openvsp as vsp

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    out_dir = os.path.dirname(os.path.abspath(out))

    vsp.ClearVSPModel()
    vsp.ReadVSPFile(src)
    # VSPAERO writes its working files next to the .vsp3 it is told about.
    vsp.SetVSP3FileName(os.path.join(out_dir, "_sweep_working.vsp3"))

    lifting = _lifting(vsp, vsp.FindGeoms())
    if not lifting:
        raise SweepError("no lifting surfaces found in %s" % src)
    _assign_sets(vsp, lifting)
    wing = max(lifting, key=lambda g: _area(vsp, g))
    mac = _mac(vsp, wing)
    xcg = _cg_from_wing(vsp, wing, mac)
    log("reference wing %s, MAC %.4f, moment ref x = %.4f (25%% MAC), units %s"
        % (vsp.GetGeomName(wing), mac, xcg, units))

    # One reference alpha or several. A 6DoF model wants its derivatives as
    # functions of alpha, not at a single trim point: Cm_q and the control
    # powers all move across the envelope, and a linear model built from one
    # point is only right where it was built.
    alphas = ([float(alpha_ref)] if isinstance(alpha_ref, (int, float))
              else [float(a) for a in alpha_ref])
    cfg = {"alpha": alpha, "beta": beta, "alpha_ref": alphas[0],
           "altitude": altitude, "units": units, "mac": mac,
           "mass_kg": mass_kg, "deflect_deg": deflect_deg,
           "solver": {"mach": mach, "recref": recref, "ncpu": ncpu,
                      "wake_iter": wake_iter, "xcg": xcg}}
    # Sref/bref/cref are not here: COMPONENT_REF makes VSPAERO read them off
    # the reference wing, which is the only way to be sure they match it.

    log("meshing (VSPAEROComputeGeometry)")
    A = "VSPAEROComputeGeometry"
    vsp.SetIntAnalysisInput(A, "GeomSet", [SET_THICK])
    vsp.SetIntAnalysisInput(A, "ThinGeomSet", [SET_THIN])
    vsp.Update()
    vsp.ExecAnalysis(A)

    want = set(stages or ("polar", "lateral", "controls", "stability",
                          "parasite", "mass", "propulsion"))
    table = {}
    if "polar" in want:
        table["polar"] = _stage_polar(vsp, lifting, wing, cfg, log)
    # Everything below is taken AT an angle of attack, so it is run once per
    # reference alpha. The first one is also mirrored to the top level, so a
    # single-alpha table keeps exactly the shape it had.
    per_alpha = {}
    for a_ref in alphas:
        cfg["alpha_ref"] = a_ref
        block = {}
        if "lateral" in want:
            block["lateral"] = _stage_lateral(vsp, lifting, wing, cfg, log)
        if "controls" in want:
            block["controls"] = _stage_controls(vsp, lifting, wing, cfg, log)
        if "stability" in want:
            # Twice, with each wake model, because neither alone is
            # trustworthy on its own terms.
            #
            # RELAXED wake does not converge for Cm_q on this configuration:
            # at alpha = 0 it gives -15.6, -21.6, -18.3, -18.5 at 5, 10, 20
            # and 40 wake iterations -- scatter with no trend, because the
            # V-tail sits in the wing's wake and the relaxed wake's position
            # keeps moving under it.
            #
            # FIXED wake is exactly repeatable: 10 and 30 iterations give
            # bit-identical answers, since a prescribed wake has nothing to
            # relax. It is also biased -- Cl_p comes out -0.60 against the
            # relaxed -0.83 at alpha = 4, because a rolled-up wake really
            # does change roll damping.
            #
            # So the fixed-wake value is the one to build a model on, and
            # the relaxed one is carried beside it as the honest width of
            # the disagreement. Reporting one without the other would hide
            # either the irreproducibility or the bias.
            cfg["fixed_wake"] = True
            fixed = _stage_stability(vsp, lifting, wing, cfg, out_dir, log,
                                     unsteady=unsteady or ())
            cfg["fixed_wake"] = False
            relaxed = _stage_stability(vsp, lifting, wing, cfg, out_dir, log)
            block["stability"] = fixed
            block["stability"]["relaxed_wake"] = relaxed
            block["stability"]["rate_spread"] = _rate_spread(fixed, relaxed)
        if block.get("controls") and block.get("stability"):
            block["controls"]["crosscheck"] = _crosscheck_controls(
                block["controls"], block["stability"], log)
        per_alpha["%g" % a_ref] = block
    cfg["alpha_ref"] = alphas[0]
    if per_alpha:
        table["by_alpha"] = per_alpha
        table.update(per_alpha["%g" % alphas[0]])
    if "parasite" in want:
        table["parasite"] = _stage_parasite(vsp, wing, cfg, log)
    if "mass" in want:
        table["mass"] = _stage_mass(vsp, cfg, log)
        table["bodies"] = _stage_bodies(vsp, wing, cfg, table["mass"], log)
    # LAST: this stage reloads the model, so nothing may follow it.
    if "propulsion" in want:
        table["propulsion"] = _stage_propulsion(vsp, blade_src or src,
                                                out_dir, cfg, log)

    to_m = {"m": 1.0, "ft": 0.3048, "in": 0.0254}.get(units)
    geom = {"wing": vsp.GetGeomName(wing),
            "span": _span(vsp, wing), "area": _area(vsp, wing), "mac": mac,
            "AR": (_span(vsp, wing) ** 2 / _area(vsp, wing)
                   if _area(vsp, wing) else None),
            "lifting_surfaces": [vsp.GetGeomName(g) for g in lifting],
            "units": units, "to_metres": to_m}
    if to_m:
        geom["span_m"] = geom["span"] * to_m
        geom["area_m2"] = geom["area"] * to_m ** 2
        geom["mac_m"] = mac * to_m

    table["meta"] = {
        "source_file": os.path.basename(src),
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "openvsp": vsp.GetVSPVersion(),
        "generator": "ramsim.vehicle.aero.sweep",
        "wall_seconds": round(time.time() - t0, 1),
        "conditions": {"mach": mach, "altitude": altitude, "ReCref": recref,
                       "alpha_deg": list(alpha), "beta_deg": list(beta),
                       "alpha_ref_deg": alphas[0],
                       "alpha_ref_deg_all": alphas,
                       "deflect_deg": deflect_deg,
                       "wake_iterations": wake_iter},
        "geometry": geom,
        "moment_reference": {"x": xcg, "y": 0.0, "z": 0.0,
                             "basis": "25% MAC of the reference wing; the "
                                      "file carries no CG"},
        "sign_convention": {
            "axes": "stability axes: Cl roll, Cm pitch, Cn yaw",
            "note": "VSPAERO_Polar reports raw CMx/CMy/CMz; this table flips "
                    "roll and yaw to match CMl/CMm/CMn, so Cl_beta < 0 and "
                    "Cn_beta > 0 mean stable, as in any flight-dynamics "
                    "text. Reading CMxtot straight through gives the right "
                    "magnitude with the wrong sign.",
            "flipped": ["Cl", "Cn"]},
        "method": {
            "lifting": "VSPAERO vortex lattice, lifting surfaces only "
                       "(ThinGeomSet); bodies deliberately excluded",
            "parasite": "OpenVSP ParasiteDrag, wetted-area and form-factor "
                        "buildup over the full configuration",
            "why": "A vortex lattice is a lifting-surface method. On this "
                   "geometry the panel side fails outright -- span "
                   "efficiency 1.97 with the nacelles in, which is below "
                   "the theoretical minimum. See ENVIRONMENT.md.",
            "lateral_caveat":
                "Excluding the bodies costs real physics in the LATERAL set, "
                "not just drag. Cn_beta and Cn_r here come from the V-tail "
                "alone; a fuselage contributes a destabilising Cn_beta and "
                "the nacelles add side area. Cn_r of about -0.03 is well "
                "below the -0.1 to -0.3 typical of a complete aircraft, and "
                "that gap is the missing bodies. Treat the lateral "
                "derivatives as a lifting-surface contribution to be added "
                "to a body estimate, not as the aircraft's.",
        },
    }
    st = (table.get("stability") or {}).get("rates")
    table["meta"]["rates"] = st
    table["meta"]["rates_by_alpha"] = {
        a: (b.get("stability") or {}).get("rates")
        for a, b in (table.get("by_alpha") or {}).items()}
    table["meta"]["rates_note"] = (
        "From `vspaero -stab`, invoked as a binary: the Python API exposes no "
        "stability mode, but the solver has one. Non-dimensional per the "
        "conventional reduced rates, verified Vinf-independent. These are the "
        "FIXED-WAKE values, which are exactly repeatable; the relaxed-wake "
        "values and the spread between them are in "
        "stability.rate_spread, and that spread is the uncertainty to "
        "carry, not solver noise. Quasi-steady; pass unsteady=('-qstab',) "
        "for a true unsteady pitch-rate run."
        if st else
        "ABSENT from this table -- the stability stage did not run or "
        "failed. Do not substitute zero: check table['stability'] for the "
        "error.")

    with open(out, "w") as fh:
        json.dump(table, fh, indent=2, sort_keys=False)
        fh.write("\n")
    log("wrote %s (%.1f s)" % (out, time.time() - t0))
    return table


def _num1(vsp, rid, key):
    """First value of a result field, whether VSPAERO stored it as a double or
    an int. Num_Blade is an int, Diameter a double, and asking for the wrong
    one returns an empty vector rather than raising."""
    v = vsp.GetDoubleResults(rid, key)
    if not v:
        v = vsp.GetIntResults(rid, key)
    return float(v[0]) if v else None


def _parm(vsp, g, name, group):
    p = vsp.GetParm(g, name, group)
    return vsp.GetParmVal(p) if p else float("nan")


def _span(vsp, g):
    return _parm(vsp, g, "TotalSpan", "WingGeom")


def _area(vsp, g):
    return _parm(vsp, g, "TotalArea", "WingGeom")


def _mac(vsp, g):
    """The MAC parm, not TotalChord.

    TotalChord is the planform's tip-to-root chord bookkeeping (3.95 ft on
    the Joby wing); MAC is the mean aerodynamic chord (3.998 ft). Cm is
    normalised by cref, so the difference goes straight into every pitching
    moment.
    """
    return _parm(vsp, g, "MAC", "WingGeom")


def main(argv=None) -> int:
    from ramsim.vehicle import aero

    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("model", nargs="?", help="manifest key, or a .vsp3 path")
    ap.add_argument("--out", required=True, help="JSON table to write")
    ap.add_argument("--alpha", default="-4,12,9", help="start,end,npts (deg)")
    ap.add_argument("--beta", default="-6,6,3", help="start,end,npts (deg)")
    ap.add_argument("--alpha-ref", default="2",
                    help="reference alpha(s) for the beta, control and "
                         "stability runs; comma-separated for several")
    ap.add_argument("--mass-kg", type=float, default=None,
                    help="gross mass to scale the uniform density to, for "
                         "the inertia estimate")
    ap.add_argument("--mach", type=float, default=0.17)
    ap.add_argument("--altitude", type=float, default=5000.0)
    ap.add_argument("--deflect", default="5,10,20",
                    help="control deflections (deg, both signs); the "
                         "smallest gives the derivative, all give the curve")
    ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--wake-iter", type=int, default=5)
    ap.add_argument("--stages", default="",
                    help="comma-separated subset: polar,lateral,controls,"
                         "stability,parasite,mass,propulsion")
    ap.add_argument("--unsteady", default="",
                    help="also run these unsteady rate modes, e.g. "
                         "-pstab,-qstab,-rstab. Much slower.")
    a = ap.parse_args(argv)

    key = a.model or aero.models()[0]
    if key.endswith(".vsp3"):
        src, units = key, "m"
        print("note: raw .vsp3 path given; assuming metres. Use a manifest "
              "key to get the recorded units.")
    else:
        m = aero.verify(key)
        src, units = m.path, m.units
        prepared = os.path.join("build", "vsp", "%s_prepared.vsp3" % key)
        if os.path.exists(prepared):
            src = prepared
            print("using prepared geometry %s" % prepared)
        else:
            print("note: %s not found -- sweeping the raw geometry, which has "
                  "no control surfaces, so there will be no control "
                  "derivatives. Run prepare_vsp.py first." % prepared)

    tri = lambda s: tuple(float(x) if i < 2 else int(float(x))
                          for i, x in enumerate(s.split(",")))
    run(src, a.out, alpha=tri(a.alpha), beta=tri(a.beta),
        alpha_ref=[float(x) for x in a.alpha_ref.split(",") if x],
        mach=a.mach, altitude=a.altitude, mass_kg=a.mass_kg,
        deflect_deg=[float(x) for x in a.deflect.split(",") if x], ncpu=a.ncpu, wake_iter=a.wake_iter,
        units=units, stages=[s for s in a.stages.split(",") if s] or None,
        unsteady=tuple(x for x in a.unsteady.split(",") if x))
    return 0


if __name__ == "__main__":
    sys.exit(main())
