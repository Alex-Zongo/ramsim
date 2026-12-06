"""
Rotor-on-wing interference from VSPAERO actuator disks, at a few transition
points: the independent check on `ramsim.vehicle.slipstream`.

Two steps, two environments, because OpenVSP lives in its own venv:

    # 1. in the repo venv: the operating points, from OUR models
    PYTHONPATH=src .venv/bin/python -m ramsim.vehicle.aero.disk_check cases
    # 2. in the OpenVSP venv: solve each point with the disks loaded and
    #    with them unloaded, same mesh, same everything else
    PYTHONPATH=src ~/.venvs/vsp/bin/python -m ramsim.vehicle.aero.disk_check run
    # 3. back in the repo venv: compare with the strip model
    PYTHONPATH=src .venv/bin/python -m ramsim.vehicle.aero.disk_check compare

WHAT A POINT IS. Airspeed and tilt come from the point-mass transition trim
(`dynamics.trim_solve`, the model the traffic simulation flies), so the disks
carry the thrust the aircraft would actually need there. Rotor speed is our
schedule; the disk's CT and CP are our blade-element rotor's at that thrust,
converted to VSPAERO's definitions (T = CT rho n^2 D^4, P = CP rho n^3 D^5,
n in rev/s, file units). All six disks carry the same thrust: the
interference is wanted, not a trimmed pitching moment.

WHAT IS COMPARED. VSPAERO's integrated coefficients are the vortex-lattice
surfaces' -- the disks are a boundary condition, their own thrust is not in
CLtot. So (disks loaded) - (disks unloaded), same alpha, is the slipstream's
effect on the wing and tail. That is exactly what the strip model claims to
predict.

DISKS MUST BE IN THE ANALYSED SET. The sweep puts only Wing geoms in the thin
set, which silently leaves actuator disks out of the solve. Here the
propeller geoms are added to it, and the .vspaero file is read back to check
VSPAERO counted six rotors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
OUT_DIR = os.path.join(ROOT, "build", "aero", "disk")
CASES = os.path.join(OUT_DIR, "cases.json")
RESULTS = os.path.join(OUT_DIR, "results.json")
FT = 0.3048
SLUG_FT3 = 515.379          # kg/m^3 per slug/ft^3
LBF = 4.448222
ALPHAS = (-4.0, 0.0, 4.0, 8.0)
LATTICE = True            # compare the lifting-surface model (False: strip theory)

# (airspeed kt, label). Tilt and thrust come from the point-mass trim.
POINTS = ((112.0, "cruise"), (90.0, "late transition"), (75.0, "mid transition"),
          (55.0, "early transition"), (35.0, "near hover"))


def make_cases(alt_m=0.0):
    """Operating points from the models the rest of the repo uses."""
    import numpy as np
    from ramsim.vehicle import build_joby
    from ramsim.vehicle import dynamics as dyn
    from ramsim.vehicle.rotor import RotorSet, Blade
    from ramsim.vehicle.mass import layout_from_manifest
    man = json.load(open(os.path.join(ROOT, "research", "viewer", "tigar", "static",
                                      "mesh", "jobys4evtol", "manifest.json")))
    meta = json.load(open(os.path.join(ROOT, "build", "aero", "jobys4evtol.json")))["meta"]
    rs = RotorSet.from_layout(layout_from_manifest(man, meta))
    m = build_joby("current")
    rho = m.env.rho(alt_m)
    cases = []
    for kt, label in POINTS:
        V = kt * 0.514444
        tr = dyn.trim_solve(m.ac, m.env, alt_m, V, 0.0, 0.0, 0.0)
        tilt = float(tr["tilt"])
        T = float(tr["thrust"]) / 6.0
        n = rs.n
        tilts = np.full(n, tilt)
        om = rs.omega_schedule(tilts)
        # hub velocity: body level, freestream along -x of the aircraft
        v = np.tile([V, 0.0, 0.0], (n, 1))
        th = rs.collective_for_thrust(np.full(n, T), v, np.zeros(3), om, tilts, rho)
        o = rs.loads(v, np.zeros(3), om, th, tilts, rho, iters=40, warm=False)
        nrev = float(om[0]) / (2 * math.pi)
        D = 2 * rs.blade.radius
        rho_s = rho / SLUG_FT3
        D_ft = D / FT
        T_lbf = T / LBF
        P_ftlbf = float(o["P"][0]) / LBF / FT
        cases.append({
            "label": label, "kt": kt, "V_mps": V, "V_fps": V / FT, "rho": rho,
            "rho_slug_ft3": rho_s, "mach": V / 340.3, "tilt_deg": math.degrees(tilt),
            "thrust_per_rotor_n": T, "power_per_rotor_w": float(o["P"][0]),
            "rpm": nrev * 60.0, "vi_mps": float(o["vi"][0]),
            "CT_vsp": T_lbf / (rho_s * nrev ** 2 * D_ft ** 4),
            "CP_vsp": P_ftlbf / (rho_s * nrev ** 3 * D_ft ** 5),
            "D_ft": D_ft, "wing_lift_share": float(tr["lift_share"]),
            "alphas": list(ALPHAS)})
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(CASES, "w") as fh:
        json.dump({"alt_m": alt_m, "cases": cases}, fh, indent=1)
    for c in cases:
        print("%-18s %5.0f kt tilt %5.1f  T %6.0f N  rpm %5.0f  CT %.4f CP %.4f  vi %.1f m/s"
              % (c["label"], c["kt"], c["tilt_deg"], c["thrust_per_rotor_n"], c["rpm"],
                 c["CT_vsp"], c["CP_vsp"], c["vi_mps"]))
    print("wrote", CASES)


def run_cases(key="jobys4evtol", only=None, ncpu=8, wake_iter=5):
    """Solve every case with disks loaded and unloaded. OpenVSP venv."""
    import openvsp as vsp
    from ramsim.vehicle import aero
    from ramsim.vehicle.aero import prepare_vsp as pv
    from ramsim.vehicle.aero import sweep as sw

    cases = json.load(open(CASES))["cases"]
    src = aero.verify(key).path
    out = {}
    if os.path.exists(RESULTS):
        out = json.load(open(RESULTS))
    for c in cases:
        if only and c["label"] not in only:
            continue
        tag = "%s_t%02d" % (key, round(c["tilt_deg"]))
        geo = os.path.join(OUT_DIR, tag + ".vsp3")
        pv.prepare(src, geo, layout=pv.DEFAULT_LAYOUT.get(key, ()),
                   channels=pv.DEFAULT_CHANNELS.get(key, ()), rotors="disk",
                   tilt_deg=c["tilt_deg"], rigging=pv.DEFAULT_RIGGING.get(key, ()))
        rec = {"case": c}
        for loaded in (True, False):
            vsp.ClearVSPModel()
            vsp.ReadVSPFile(geo)
            vsp.SetVSP3FileName(os.path.join(OUT_DIR, "_w_" + tag + ".vsp3"))
            lifting = sw._lifting(vsp, vsp.FindGeoms())
            sw._assign_sets(vsp, lifting)
            props = [g for g in vsp.FindGeoms() if vsp.GetGeomTypeName(g) == "Propeller"]
            for g in props:
                vsp.SetSetFlag(g, sw.SET_THIN, True)
            vsp.Update()
            wing = max(lifting, key=lambda g: sw._area(vsp, g))
            mac = sw._mac(vsp, wing)
            xcg = sw._cg_from_wing(vsp, wing, mac)
            A = "VSPAEROComputeGeometry"
            vsp.SetIntAnalysisInput(A, "GeomSet", [sw.SET_THICK])
            vsp.SetIntAnalysisInput(A, "ThinGeomSet", [sw.SET_THIN])
            vsp.Update()
            vsp.ExecAnalysis(A)
            # Disks AFTER meshing: VSPAEROComputeGeometry regenerates the
            # actuator-disk list from the propeller geoms with OpenVSP's
            # defaults (CT 0.4, 2000 rpm, ~10,500 lbf each), and anything set
            # before it is silently discarded. The RPM's sign is the rotation
            # sense VSPAERO took from the geometry; keep it.
            # ...and the settings' OWN geometry sets must already be ours:
            # when the sweep's GeomSet/ThinGeomSet inputs differ from them,
            # the disk list is rebuilt for the "new" set, defaults again.
            sett = vsp.FindContainer("VSPAEROSettings", 0)
            for p in vsp.FindContainerParmIDs(sett):
                nm = vsp.GetParmName(p)
                if nm == "UniformPropRPMFlag":
                    vsp.SetParmVal(p, 0.0)
                elif nm == "GeomSet":
                    vsp.SetParmVal(p, float(sw.SET_THICK))
                elif nm == "ThinGeomSet":
                    vsp.SetParmVal(p, float(sw.SET_THIN))
            vsp.Update()
            for i in range(vsp.GetNumActuatorDisks()):
                d = vsp.FindActuatorDisk(i)
                prpm = vsp.FindParm(d, "RotorRPM", "Rotor")
                sgn = -1.0 if vsp.GetParmVal(prpm) < 0 else 1.0
                vsp.SetParmVal(prpm, sgn * c["rpm"])
                vsp.SetParmVal(vsp.FindParm(d, "RotorDiameter", "Rotor"), c["D_ft"])
                vsp.SetParmVal(vsp.FindParm(d, "RotorCT", "Rotor"), c["CT_vsp"] if loaded else 1e-6)
                vsp.SetParmVal(vsp.FindParm(d, "RotorCP", "Rotor"), c["CP_vsp"] if loaded else 1e-6)
            vsp.Update()
            a = c["alphas"]
            A = sw._setup_sweep(vsp, lifting, wing, alpha=(a[0], a[-1], len(a)),
                                beta=(0.0, 0.0, 1), mach=c["mach"], recref=1e7,
                                ncpu=ncpu, wake_iter=wake_iter, xcg=xcg)
            vsp.SetDoubleAnalysisInput(A, "Vinf", [c["V_fps"]])
            vsp.SetDoubleAnalysisInput(A, "Vref", [c["V_fps"]])
            vsp.SetIntAnalysisInput(A, "ManualVrefFlag", [1])
            vsp.SetDoubleAnalysisInput(A, "Rho", [c["rho_slug_ft3"]])
            vsp.Update()
            rid = vsp.ExecAnalysis(A)
            pol = sw._read_polar(vsp, rid, ("alpha", "CL", "CD", "CDi", "Cm"))
            # what VSPAERO itself was told: count the rotors in its input file
            nrot, ct_in = None, []
            vf = os.path.join(OUT_DIR, "_w_" + tag + ".vspaero")
            if os.path.exists(vf):
                lines = open(vf).read().splitlines()
                for k, line in enumerate(lines):
                    if line.strip().startswith("NumberOfRotors"):
                        nrot = int(line.split("=")[1])
                    if line.startswith("PropElement_"):
                        # index, xyz, normal, radius, hub radius, RPM, CT, CP
                        ct_in.append([float(lines[k + 6]), float(lines[k + 7])])
            lod = os.path.join(OUT_DIR, "_w_" + tag + ".lod")
            if os.path.exists(lod):
                import shutil
                shutil.copy(lod, os.path.join(OUT_DIR, "%s_%s.lod" % (
                    c["label"].replace(" ", "_"), "loaded" if loaded else "unloaded")))
            rec["loaded" if loaded else "unloaded"] = {**pol, "n_rotors_in_input": nrot,
                                                       "rpm_ct_in_input": ct_in}
            print("%-18s tilt %5.1f %s: CL %s  rotors %s, rpm/CT in input %s"
                  % (c["label"], c["tilt_deg"], "loaded  " if loaded else "unloaded",
                     ["%.3f" % x for x in pol["CL"]], nrot, ct_in[:1]), flush=True)
        out[c["label"]] = rec
        with open(RESULTS, "w") as fh:
            json.dump(out, fh, indent=1)
    print("wrote", RESULTS)


def strip_model_case(c, alpha_deg, k_aug=None, ctx=None):
    """The strip model at one VSPAERO case: same thrust per disk, same tilt,
    same airspeed and alpha. Returns dCL, dCm (about the 25%-MAC ref), dCD."""
    import numpy as np
    from ramsim.vehicle import slipstream as ssm
    t, L, rs, strips, P_ref, nu, up_tail = ctx[:7]
    ctx_lat = ctx[7] if len(ctx) > 7 else None
    V, rho = c["V_mps"], c["rho"]
    a = math.radians(alpha_deg)
    tilt = math.radians(c["tilt_deg"])
    n = rs.n
    ref = (L.moment_ref_x, 0.0, L.wing_z)
    hubs = rs.arms_body(ref, tilt)                      # about the reference
    t_hat = np.tile([math.cos(tilt), 0.0, -math.sin(tilt)], (n, 1))
    U = np.array([-V * math.cos(a), 0.0, -V * math.sin(a)])   # air rel. to aircraft
    om = rs.omega_schedule(np.full(n, tilt))
    v_hub = np.tile(-U, (n, 1))
    th = rs.collective_for_thrust(np.full(n, c["thrust_per_rotor_n"]), v_hub, np.zeros(3),
                                  om, np.full(n, tilt), rho)
    o = rs.loads(v_hub, np.zeros(3), om, th, np.full(n, tilt), rho, iters=40, warm=False)
    Us = np.tile(U, (strips.n, 1))
    # wing downwash at the tail strips (lifting line, per unit V*CL; +up)
    CL = t.coeffs(min(max(a, t.alpha_min), t.alpha_max))["CL"]
    Us[:, 2] += up_tail * CL * V            # air moving down (+z body) = downwash
    kw = {} if k_aug is None else {"k_aug": k_aug}
    if ctx_lat is not None:
        lat = ctx_lat
        Ucp = np.tile(U, (strips.n, 1)); Ucp[:, 2] += up_tail * CL * V
        dF, dM, info = ssm.lattice_loads(lat, hubs, t_hat, o["vi"], o["Q"], rs.spin,
                                         rs.blade.radius, np.tile(U, (n, 1)), Ucp, Us, rho, **kw)
    else:
        dF, dM, info = ssm.slipstream_loads(P_ref, strips.chord, strips.ds, nu, strips.a,
                                            strips.ashift, hubs, t_hat,
                                            o["vi"], o["Q"], rs.spin, rs.blade.radius,
                                            np.tile(U, (n, 1)), Us, rho, **kw)
    q = 0.5 * rho * V * V
    L_ = -dF[2] * math.cos(a) + dF[0] * math.sin(a)
    D_ = -dF[0] * math.cos(a) - dF[2] * math.sin(a)
    return {"dCL": L_ / (q * t.S), "dCD": D_ / (q * t.S), "dCm": dM[1] / (q * t.S * t.c),
            "vi": float(o["vi"][0])}


def _context():
    import numpy as np
    from ramsim.vehicle.aero.table import TableAero
    from ramsim.vehicle.mass import layout_from_manifest
    from ramsim.vehicle.rotor import RotorSet
    from ramsim.vehicle.geometry import Strips
    from ramsim.vehicle.rotor import wing_induced_per_cl
    man = json.load(open(os.path.join(ROOT, "research", "viewer", "tigar", "static",
                                      "mesh", "jobys4evtol", "manifest.json")))
    t = TableAero.load("jobys4evtol")
    L = layout_from_manifest(man, t.meta)
    rs = RotorSet.from_layout(L)
    lo, hi = t.alpha_min, t.alpha_max
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if t.coeffs(m)["CL"] > 0:
            hi = m
        else:
            lo = m
    strips = Strips.from_mesh(man, L, alpha_zl_body=0.5 * (lo + hi))
    ref = (L.moment_ref_x, 0.0, L.wing_z)
    P_ref, nu = strips.body(ref)
    up = wing_induced_per_cl(strips.P, L.wing_span, L.mac * L.wing_span, L.moment_ref_x, L.wing_z)
    # downwash only at the tail; the wing's own induced flow is in the table
    up_tail = np.where(strips.surface == 1, -up, 0.0)
    from ramsim.vehicle.slipstream import Lattice
    lat = Lattice(strips, ref) if LATTICE else None
    return t, L, rs, strips, P_ref, nu, up_tail, lat


def vsp_comparison(results, k_aug=None):
    import numpy as np
    ctx = _context()
    rows = []
    for lab, rec in results.items():
        c = rec["case"]
        if "loaded" not in rec or "unloaded" not in rec:
            continue
        for i, a in enumerate(rec["loaded"]["alpha"]):
            m = strip_model_case(c, a, k_aug, ctx)
            rows.append({"label": lab, "tilt": c["tilt_deg"], "V": c["V_mps"],
                         "T": c["thrust_per_rotor_n"], "alpha": a, "vi": m["vi"],
                         "dCL_vsp": rec["loaded"]["CL"][i] - rec["unloaded"]["CL"][i],
                         "dCm_vsp": rec["loaded"]["Cm"][i] - rec["unloaded"]["Cm"][i],
                         "dCD_vsp": rec["loaded"]["CD"][i] - rec["unloaded"]["CD"][i],
                         "dCL_strip": m["dCL"], "dCm_strip": m["dCm"], "dCD_strip": m["dCD"]})
    ax = [r for r in rows if r["tilt"] < 1.0]
    x = np.array([r["dCL_strip"] for r in ax]); y = np.array([r["dCL_vsp"] for r in ax])
    rms = float(np.sqrt(np.mean((x - y) ** 2))) if len(ax) else None
    r_ = float(np.corrcoef(x, y)[0, 1]) if len(ax) > 2 else None
    k_fit = None
    if k_aug is None and ax:
        # least squares for (k_axial, k_swirl) on dCL and dCm together
        ctx = _context()
        A, bb = [], []
        for r in ax:
            c = results[r["label"]]["case"]
            m1 = strip_model_case(c, r["alpha"], (1.0, 0.0), ctx)
            m2 = strip_model_case(c, r["alpha"], (0.0, 1.0), ctx)
            A += [[m1["dCL"], m2["dCL"]], [m1["dCm"], m2["dCm"]]]
            bb += [r["dCL_vsp"], r["dCm_vsp"]]
        k_fit = [float(v) for v in np.linalg.lstsq(np.array(A), np.array(bb), rcond=None)[0]]
    return {"rows": rows, "axial_k_fit": k_fit, "rms_dCL": rms, "r_dCL": r_,
            "note": "Axial cases (tilt 0) are the calibration set: VSPAERO's actuator "
                    "disk is an axial-flow model. At high tilt its disks induce "
                    "hover-like velocities whatever the edgewise speed, so those rows "
                    "are shown, not fitted."}


def compare(k_aug=None):
    """With k_aug None: the model as configured (slipstream.K_AUG), plus the
    least-squares (k_axial, k_swirl) on the axial rows."""
    """Strip model against VSPAERO, case by case. Repo venv."""
    from ramsim.vehicle import slipstream as ssm
    rep = vsp_comparison(json.load(open(RESULTS)), k_aug)
    rep["k_aug_used"] = list(ssm.K_AUG) if k_aug is None else k_aug
    for r in rep["rows"]:
        print("%-20s t%5.1f V%5.1f a %5.1f vi %4.1f | dCL vsp %+.3f strip %+.3f | dCm vsp %+.3f strip %+.3f"
              % (r["label"], r["tilt"], r["V"], r["alpha"], r["vi"], r["dCL_vsp"], r["dCL_strip"],
                 r["dCm_vsp"], r["dCm_strip"]))
    print("axial rows: rms dCL %.3f, r %.2f; best-fit (k_axial, k_swirl) %s"
          % (rep["rms_dCL"], rep["r_dCL"], rep["axial_k_fit"]))
    with open(os.path.join(OUT_DIR, "comparison.json"), "w") as fh:
        json.dump(rep, fh, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("what", choices=("cases", "run", "compare"))
    ap.add_argument("--only", default="", help="comma-separated case labels")
    ap.add_argument("--wake-iter", type=int, default=5)
    a = ap.parse_args(argv)
    if a.what == "cases":
        make_cases()
    elif a.what == "run":
        run_cases(only=[x for x in a.only.split(",") if x] or None, wake_iter=a.wake_iter)
    else:
        compare()


if __name__ == "__main__":
    sys.exit(main())
