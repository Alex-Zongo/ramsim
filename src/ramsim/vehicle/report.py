"""
Vehicle report: everything needed to judge whether the aero table, the mass
model and the 6DoF that results from them make physical sense, in one JSON.

    PYTHONPATH=src .venv/bin/python -m ramsim.vehicle.report jobys4evtol \
        --out build/report/jobys4evtol.json

It is consumed by the Vehicle tab of the architecture page and, later, by the
tigar viewer. Nothing here changes a model: it evaluates them and grades the
result against independent references, and every grade carries the reference
it was graded against, so a reader can disagree with the threshold rather
than with an opaque verdict.

Grades: "ok" inside the reference band; "flag" outside it for a known,
stated reason that limits use; "fail" outside it in a way that makes a
downstream number wrong.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

from ramsim.vehicle.aero.table import TableAero
from ramsim.vehicle.mass import (Loading, WeightBalance, layout_from_manifest,
                                 NASA_6TR_E_GROUPS_LB, AIRFRAME_FRACTIONS)
from ramsim.vehicle.sixdof import SixDOF, State, Controls

KT = 0.514444
G = 9.80665
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MESH_DIR = os.path.join(ROOT, "research", "viewer", "tigar", "static", "mesh")

LOADINGS = [
    Loading(pilot=True, pax=0, label="Pilot only"),
    Loading(pilot=True, pax=2, label="Pilot + 2 (front row)"),
    Loading(pilot=True, pax=4, label="Full, 5 aboard (MTOW)"),
    Loading(pilot=True, pax=4, battery_kwh=150.0, label="Full, 150 kWh pack"),
]
SPEEDS_KT = [95, 105, 112, 120, 130, 140, 150, 160, 170]


def _r(x, n=4):
    if x is None:
        return None
    if type(x).__module__ == "numpy":
        x = x.item() if hasattr(x, "item") and getattr(x, "ndim", 0) == 0 else x.tolist()
    if isinstance(x, bool):
        return x
    if isinstance(x, complex):
        return [round(x.real, n), round(x.imag, n)]
    if isinstance(x, float):
        return round(x, n) if math.isfinite(x) else None
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    return x


def _grade(value, lo, hi, flag_reason=None, fail=False):
    if value is None:
        return "flag"
    if lo <= value <= hi:
        return "ok"
    return "fail" if fail else "flag"


# ------------------------------------------------------------------ checks
def _alpha_at_cl(t, cl, lo=None, hi=None):
    """alpha (rad) where the (smoothed) table gives this CL, by bisection."""
    lo = t.alpha_min if lo is None else lo
    hi = t.alpha_max if hi is None else hi
    f = lambda a: t.coeffs(a)["CL"] - cl
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if f(lo) * f(m) <= 0:
            hi = m
        else:
            lo = m
    return 0.5 * (lo + hi)


def aero_checks(t: TableAero, cal_ld: Dict[int, float], trimmed: dict,
                wb_full, sm_full, trimmed_all=None, wb_closure=None) -> List[dict]:
    p = t._p
    A = t.meta["geometry"]["AR"]
    S, b = t.S, t.b
    C = []

    # Lift-curve slope: Helmholtz/DATCOM lifting line for the wing alone,
    # plus a tail increment of a_t (S_t/S)(1 - de/da), de/da ~ 0.4.
    a2d = 2 * math.pi * 0.95
    a_w = 2 * math.pi * A / (2 + math.sqrt(4 + (A * 2 * math.pi / a2d) ** 2))
    St = 39.8 / 124.8   # NASA 6TR tail-to-wing area ratio as a class value
    a_t = 2 * math.pi * 3.45 / (2 + math.sqrt(4 + 3.45 ** 2)) * math.cos(math.radians(37)) ** 2
    est = a_w + a_t * St * 0.6
    C.append(dict(id="cla", group="Longitudinal", name="Lift-curve slope CL_α",
                  value=p["CL_alpha_per_rad"], unit="/rad",
                  ref="%.2f (lifting line, AR %.1f, + V-tail)" % (est, A),
                  lo=0.85 * est, hi=1.15 * est,
                  grade=_grade(p["CL_alpha_per_rad"], 0.85 * est, 1.15 * est),
                  why="Independent closed-form estimate. ±15% covers fuselage "
                      "carry-over and downwash uncertainty."))

    # Oswald efficiency from the slope of CDi against CL^2, in the linear range.
    pts = [(cl * cl, cdi) for cl, cdi in zip(p["CL"], p["CDi"]) if 0.3 < cl < 1.5]
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    k = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    e = 1.0 / (math.pi * A * k)
    C.append(dict(id="e", group="Longitudinal", name="Span efficiency e (CDi vs CL² fit)",
                  value=e, unit="", ref="0.70–0.90 for a clean high-AR wing + tail",
                  lo=0.70, hi=0.90, grade=_grade(e, 0.70, 0.90),
                  why="Lattice span efficiency, which has no fuselage or nacelles in the "
                      "span loading; TableAero scales CDi to Raymer's %.2f (drag "
                      "allowance)." % t.e_raymer))

    # Parasite drag area against NASA's NDARC D/q, scaled by gross weight^(2/3).
    dq = t.CD0 * S
    nasa_dq = 4.75 * 0.3048 ** 2 * (2404 / 3010) ** (2 / 3)
    C.append(dict(id="dq", group="Drag", name="Drag area D/q = CD0·S",
                  value=dq, unit="m²",
                  ref="%.3f (NASA 6TR NDARC 0.441 m², scaled by W^⅔)" % nasa_dq,
                  lo=0.8 * nasa_dq, hi=1.25 * nasa_dq,
                  grade=_grade(dq, 0.8 * nasa_dq, 1.25 * nasa_dq),
                  why="Raw buildup. It omits rotors, hubs, spinners, gear, "
                      "interference and excrescences, all of which NDARC "
                      "carries; TableAero adds ΔCD0 = %.4f to reach the scaled NDARC "
                      "value (drag allowance)." % t.dCD0))

    # The L/D comparisons need the calibrated model; skipped without it.
    cmp = {k: v for k, v in trimmed.items() if "ld_cal" in v and k in (105, 112, 130)}
    if cmp:
        worst_untr = max(abs(v["ld_untrimmed"] / v["ld_cal"] - 1) for v in cmp.values())
        C.append(dict(id="ld_gate", group="Drag", name="L/D untrimmed vs calibrated model",
                      value=100 * worst_untr, unit="% worst, 105–130 kt",
                      ref="< 6% (test_agrees_with_the_calibrated_model)",
                      lo=0, hi=6, grade=_grade(100 * worst_untr, 0, 6),
                      why="Equal-CL, no deflection, WITH the drag allowances (CD0 "
                          "%.4f → %.4f to NDARC's D/q; CDi × %.3f for e %.2f → %.2f, "
                          "Raymer). Raw solver output, rigged, is ~25%% high: L/D 16.7 "
                          "against 13.5 at 112 kt. The pre-rigging 2%% agreement was a "
                          "coincidence of the mis-rigged tail's extra induced drag."
                          % (t.CD0, t.CD0 + t.dCD0, t.k_induced, t.e_lattice or 0,
                             t.e_raymer)))
        worst_tr = max(abs(v["ld_trimmed"] / v["ld_cal"] - 1) for v in cmp.values())
        C.append(dict(id="ld_trim", group="Drag", name="L/D TRIMMED (as the 6DoF flies) vs calibrated",
                      value=100 * worst_tr, unit="% worst, 105–130 kt",
                      ref="< 6%", lo=0, hi=6, grade=_grade(100 * worst_tr, 0, 6, fail=True),
                      why="Deflection drag is c₁δ + c₂δ² fitted through lattice "
                          "solves at ±5, ±10, ±20°, and the re-rigged tail trims near "
                          "δ = 0, so trim drag is small and measured, not extrapolated."))

    # Static stability, signs.
    cma_cg = t.Cm_alpha_mean + wb_full.cg_frac_mac * t.CL_alpha_mean
    C.append(dict(id="cma", group="Longitudinal", name="Cm_α about the W&B CG, bodies included",
                  value=cma_cg, unit="/rad", ref="< 0 (statically stable)", lo=-99, hi=0,
                  grade=_grade(cma_cg, -99, 0, fail=True),
                  why="Lattice Cm_α %+.2f plus the fuselage and nacelle Munk term %+.2f, "
                      "transferred to the component CG at MTOW."
                      % (p["Cm_alpha_per_rad"], t._cma_body)))
    C.append(dict(id="sm", group="Longitudinal", name="Static margin, full load",
                  value=sm_full, unit="MAC", ref="0.05–0.20 (conventional transport/GA)",
                  lo=0.05, hi=0.20, grade=_grade(sm_full, 0.05, 0.20),
                  why="Neutral point %.2f MAC aft of 25%% MAC with bodies (%.2f lattice "
                      "only). High margin = heavy, slow pitch response and more trim "
                      "load; the band is a design convention, not a law."
                      % (t.np_aft_of_ref_mac, t.np_aft_of_ref_mac_lattice)))
    a0 = _alpha_at_cl(t, 0.0)
    cm0 = t.coeffs(a0)["Cm"] if a0 is not None else None
    C.append(dict(id="cm0", group="Longitudinal", name="Cm at CL = 0 (about 25% MAC)",
                  value=cm0, unit="", ref="> 0 needed to trim a stable aircraft near δ = 0",
                  lo=0.0, hi=1.0, grade=_grade(cm0, 0.0, 1.0, fail=True),
                  why="Set by the tail incidence relative to the wing (longitudinal "
                      "dihedral). The downloaded V-tail was twisted 10.7° leading-edge "
                      "UP at the root, which gave −0.19; prepare_vsp.py now rigs it."))
    worst = max(trimmed_all.items(), key=lambda kv: abs(kv[1]))
    C.append(dict(id="de", group="Longitudinal", name="Trim ruddervator at 112 kt, worst loading",
                  value=worst[1], unit="°", ref="|δ| < 8° at cruise",
                  lo=-8, hi=8, grade=_grade(worst[1], -8, 8, fail=True),
                  why="Worst of the named loadings (%s). Keeps most of the travel for "
                      "manoeuvre and gusts, and keeps trim drag small." % worst[0]))

    d0 = t.derivatives(math.radians(4.0))
    for key, nm, lo, hi, why in [
        ("Cl_beta", "Dihedral effect Cl_β", -0.15, -0.03, "Negative = stable."),
        ("Cn_beta", "Weathercock Cn_β, airframe", 0.04, 0.20, "Positive = stable. V-tail "
         "(lattice) minus the bodies' Munk yaw moment, which nearly cancels it. "
         "Airframe alone; the rotors' side forces are in 'Cn_β about the CG, power on'."),
        ("Cl_p", "Roll damping Cl_p, airframe", -0.70, -0.35, "Typical straight wing, AR 8–10."),
        ("Cm_q", "Pitch damping Cm_q", -40.0, -8.0, "Tail volume dominated."),
        ("Cn_r", "Yaw damping Cn_r, airframe", -0.30, -0.10,
         "Lifting surfaces only; bodies add little. The rotors add nine times "
         "this -- see 'Yaw damping Cn_r, power on'."),
    ]:
        v = d0.get(key)
        C.append(dict(id=key, group="Lateral / rates" if key != "Cm_q" else "Longitudinal",
                      name=nm, value=v, unit="/rad", ref="%.2f … %.2f" % (lo, hi),
                      lo=lo, hi=hi, grade=_grade(v, lo, hi), why=why + " At α = 4°."))

    # Geometry and mass consistency with the calibrated model.
    C.append(dict(id="sref", group="Consistency", name="Wing area, VSP vs point-mass model",
                  value=100 * (S / 11.38 - 1), unit="%", ref="± 5%",
                  lo=-5, hi=5, grade=_grade(100 * (S / 11.38 - 1), -5, 5),
                  why="VSP %.2f m² vs build_joby 11.38 m² (35 ft span, AR 10). "
                      "The two models fly different wings at the same weight." % S))
    clo = wb_closure
    band = clo["airframe_frac_by_pack_wh_per_kg"]
    C.append(dict(id="closure", group="Mass", name="Airframe fraction (empty − battery) / MTOW",
                  value=clo["airframe_frac_of_mtow"], unit="",
                  ref="%.3f (NASA 6TR NDARC)" % clo["nasa_airframe_frac_of_dgw"],
                  lo=0.50, hi=0.62, grade=_grade(clo["airframe_frac_of_mtow"], 0.50, 0.62),
                  why="Empty = MTOW − design payload = %.0f kg. A 198 kWh pack at "
                      "%.0f Wh/kg is %.0f kg, leaving the airframe at %.0f%% of MTOW; "
                      "over the study range 250–400 Wh/kg it is %.0f–%.0f%% (Joby's own "
                      "235 Wh/kg: %.0f%%). NDARC's %.1f%% is reached at %.0f Wh/kg."
                      % (clo["empty_kg"], clo["ref_pack_wh_per_kg"], clo["battery_kg"],
                         100 * clo["airframe_frac_of_mtow"], 100 * band["250"],
                         100 * band["400"], 100 * band["235"],
                         100 * clo["nasa_airframe_frac_of_dgw"],
                         clo["implied_pack_wh_per_kg_at_nasa_frac"])))
    Vs = math.sqrt(2 * 2404 * G / (1.0555 * S * 1.55))
    C.append(dict(id="stall", group="Limits", name="Stall: table has no CL_max",
                  value=max(p["CL"]), unit="CL at %g°" % p["alpha"][-1],
                  ref="CL_max 1.55 (build_joby)",
                  lo=0, hi=1.55, grade=_grade(max(p["CL"]), 0, 1.55),
                  why="Vortex lattice never separates. At CL_max 1.55 the 1-g "
                      "wingborne stall at MTOW, 5000 ft, is %.0f kt: everything "
                      "slower is rotor-borne and outside this table." % (Vs / KT)))
    C.append(dict(id="smooth", group="Consistency", name="Polar smoothing residual (Cm, rms)",
                  value=t.fit_rms["Cm"], unit="", ref="< 0.01",
                  lo=0, hi=0.01, grade=_grade(t.fit_rms["Cm"], 0, 0.01),
                  why="TableAero fits cubics in α to the lattice points; this is how "
                      "far the points sit off the fit. Larger would mean the cubic is "
                      "hiding real shape, not scatter."))

    I = wb_full.inertia_body
    m = wb_full.mass_kg
    Rx = 2 * math.sqrt(I["Ixx"] / m) / b
    C.append(dict(id="rx", group="Mass", name="Roll radius of gyration R̄x = 2kx/b",
                  value=Rx, unit="", ref="0.25–0.38 (Roskam, twin props)",
                  lo=0.25, hi=0.38, grade=_grade(Rx, 0.25, 0.38),
                  why="Component buildup: wingtip motors and nacelles, plus the four "
                      "wing/nacelle battery packs, sit far out. Slower roll mode."))
    return C


def _interp(x, xs, ys):
    pairs = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


# ------------------------------------------------------------- trim/modes
def _ld_variants(model: SixDOF, tr, cal):
    """L/D three ways at one trim: as the 6DoF computes it, with CDi taken at
    the trimmed total CL, and untrimmed at the same CL."""
    t = model.aero
    a = tr.state.alpha
    co = t.coeffs(a, 0.0, deltas=tr.controls.deltas, clamp=True)
    cdi_tot = _interp(co["CL"], t._p["CL"], t._p["CDi"]) * t.k_induced
    al_untr = t.trim_alpha_for_CL(co["CL"])
    cu = t.coeffs(al_untr)
    return {"ld_trimmed": co["CL"] / co["CD"],
            "ld_cdi_total": co["CL"] / (cdi_tot + t.CD0 + t.dCD0),
            "ld_untrimmed": cu["CL"] / cu["CD"],
            "CL": co["CL"]}


def _modes_rec(md):
    return {k: {"wn": v["wn_rad_s"], "zeta": v["zeta"],
                "re": v["eigenvalue"].real, "im": v["eigenvalue"].imag,
                "period_s": v["period_s"], "t_half": v["halving_time_s"],
                "t_double": v["doubling_time_s"], "shape": v["shape"]}
            for k, v in md["named"].items()}


def trim_sweep(t, wb_res, speeds, cal_model=None, m=None):
    """Trim and linearise at each speed twice: POWER ON (the six rotors
    resolved at their hubs -- what the aircraft flies) and POWER OFF (the
    airframe alone, thrust at the CG -- what the aero table describes, and
    what the drag checks are about)."""
    m = m if m is not None else SixDOF(t, **wb_res.sixdof_kwargs())
    m_off = SixDOF(t, **wb_res.sixdof_kwargs(rotors=False))
    out = []
    for kt in speeds:
        V = kt * KT
        try:
            tr = m.trim(V, 1524.0)
            tr_off = m_off.trim(V, 1524.0)
        except Exception as e:                                   # noqa: BLE001
            out.append({"kt": kt, "error": str(e)})
            continue
        de = list(tr.controls.deltas.values())[0]
        po = m.power_on(tr)
        ro = tr.rotor
        rec = {"kt": kt, "alpha_deg": tr.alpha_deg, "delta_deg": math.degrees(de),
               "sm_local": po["sm_off"], "sm_on": po["sm_on"],
               "np_on": po["np_on"], "np_off": po["np_off"],
               "rotor_inc": {k: v for k, v in po["increments"].items()},
               "thrust_n": ro["thrust_total_n"],
               "thrust_power_kw": ro["thrust_total_n"] * V / 1e3,
               "shaft_power_kw": ro["power_total_w"] / 1e3,
               "collective_deg": ro["collective_deg"],
               "thrust_per_rotor_n": ro["thrust_n"],
               "converged": tr.converged, "notes": tr.notes,
               "off": {"alpha_deg": tr_off.alpha_deg,
                       "delta_deg": math.degrees(list(tr_off.controls.deltas.values())[0])}}
        rec["off"].update(_ld_variants(m_off, tr_off, None))
        rec.update(rec["off"] and {k: rec["off"][k] for k in
                                   ("ld_trimmed", "ld_cdi_total", "ld_untrimmed", "CL")})
        if cal_model is not None:
            ev = cal_model.evaluate(450.0, V, 0.0, 0.0, 0.0, 0.6)
            rec["ld_cal"] = ev["ld"]
        try:
            A, B = m.linearize(tr)
            md = m.modes(A, V)
            rec["eig"] = [[z.real, z.imag] for z in md["eigenvalues"] if abs(z) > 1e-4]
            rec["modes"] = _modes_rec(md)
            A0, _ = m_off.linearize(tr_off)
            md0 = m_off.modes(A0, V)
            rec["eig_off"] = [[z.real, z.imag] for z in md0["eigenvalues"] if abs(z) > 1e-4]
            rec["modes_off"] = _modes_rec(md0)
            if kt == 112:
                rec["A"] = A
                rec["B"] = B
                rec["A_off"] = A0
                rec["inputs"] = list(m.input_names)
        except Exception as e:                                   # noqa: BLE001
            rec["modes_error"] = str(e)
        out.append(rec)
    return m, out


def quasi_trim(t: TableAero, CLreq: float, frac: float, ch: str = "pitch"):
    """Longitudinal trim with lift = weight and Cm about the CG = 0, solved
    for (alpha, delta) by Newton on the table's smoothed, quadratic-control
    model. Ignores thrust and the CD lever in the moment transfer (SixDOF
    does not); within ~0.3 deg of SixDOF.trim in cruise. Mirrored in JS."""
    a, d = _alpha_at_cl(t, CLreq) or 0.05, 0.0
    lim = t.max_deflection.get(ch, math.radians(20))

    def F(a, d):
        c = t.coeffs(a, 0.0, deltas={ch: d}, clamp=True)
        return c["CL"] - CLreq, c["Cm"] + frac * c["CL"]
    for _ in range(40):
        f1, f2 = F(a, d)
        if abs(f1) < 1e-9 and abs(f2) < 1e-9:
            break
        h = 1e-5
        a1, a2 = F(a + h, d)
        d1, d2 = F(a, d + h)
        J = [[(a1 - f1) / h, (d1 - f1) / h], [(a2 - f2) / h, (d2 - f2) / h]]
        det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
        if abs(det) < 1e-14:
            break
        da = (f1 * J[1][1] - f2 * J[0][1]) / det
        dd = (J[0][0] * f2 - J[1][0] * f1) / det
        a, d = a - da, d - dd
        a = min(max(a, t.alpha_min), t.alpha_max)
        d = min(max(d, -1.5 * lim), 1.5 * lim)
    return {"alpha_deg": math.degrees(a), "delta_deg": math.degrees(d),
            "saturated": abs(d) > lim + 1e-9}


def local_np(t: TableAero, alpha: float) -> float:
    """Neutral point (MAC aft of 25% MAC) from the LOCAL slopes at alpha."""
    d = t.derivatives(alpha)
    return -d["Cm_alpha"] / d["CL_alpha"]


def cg_envelope(t: TableAero, wb: WeightBalance, delta_lim_deg=20.0, sm_min=0.05,
                vs_factor=1.2, cl_max=1.55, v_max_kt=170.0, rho=1.0556,
                m_min=None, trims=None):
    """Where the CG may be, and what sets each edge.

    AFT  wingborne: static margin >= sm_min against the LOCAL neutral
         point, at its most forward over the wingborne envelope (lightest
         mass at v_max_kt; bodies included).
    FWD  wingborne: the pitch channel can trim at vs_factor * V_stall,
         i.e. CL = CL_max / vs_factor^2, with |delta| <= delta_lim_deg.
         20 deg is taken as two-thirds of an assumed +/-30 deg travel,
         leaving a third for manoeuvre and gusts. It is also the largest
         deflection the sweep solved.
    HOVER from the rotor thrust limits (WeightBalance.hover_split), at MTOW.
    All in fraction of MAC aft of the 25%-MAC reference."""
    # The lattice's Cm(alpha) curves, so the local neutral point moves with
    # alpha: it is furthest FORWARD at the lowest alpha flown, i.e. the
    # lightest aircraft at the highest speed. The aft limit is set there.
    m_min = m_min or wb.empty_kg + 90.6
    V = v_max_kt * KT
    cl_vmax = m_min * G / (0.5 * rho * V * V * t.S)
    a_lo = _alpha_at_cl(t, cl_vmax) or t.alpha_min
    a_hi = _alpha_at_cl(t, cl_max / vs_factor ** 2) or t.alpha_max
    grid = [a_lo + i * (a_hi - a_lo) / 20 for i in range(21)]
    nps = [(a, local_np(t, a)) for a in grid]
    a_crit, np_crit = min(nps, key=lambda q: q[1])
    aft = np_crit - sm_min
    aft_mean = t.np_aft_of_ref_mac - sm_min
    clt = cl_max / vs_factor ** 2
    target = -abs(delta_lim_deg)

    def dtrim(fr):
        return quasi_trim(t, clt, fr)["delta_deg"]
    lo, hi = -1.0, aft
    fwd = None
    # delta_trim falls (more nose-up) as the CG moves forward
    if dtrim(lo) < target < dtrim(hi):
        for _ in range(50):
            m = 0.5 * (lo + hi)
            if dtrim(m) < target:
                lo = m
            else:
                hi = m
        fwd = 0.5 * (lo + hi)
    hv = wb.hover_split(wb.mtow_kg, 0.0)["cg_range_x"]
    L = wb.layout
    to_frac = lambda x: None if x is None else (x - L.moment_ref_x) / L.mac
    # POWER ON: the rotors' normal force moves the neutral point forward by
    # an amount that depends on thrust and advance ratio, so take the most
    # forward power-on NP over every trimmed loading and speed.
    on = None
    if trims:
        pts = [(r["np_on"], lab, r["kt"]) for lab, sw in trims.items()
               for r in sw if r.get("np_on") is not None]
        if pts:
            npo, lab_o, kt_o = min(pts, key=lambda q: q[0])
            on = {"aft_frac": npo - sm_min, "np_on": npo, "loading": lab_o, "kt": kt_o,
                  "np_on_by_kt": {lab: [[r["kt"], r["np_on"]] for r in sw if "np_on" in r]
                                  for lab, sw in trims.items()}}
    return {"aft_frac": on["aft_frac"] if on else aft, "aft_frac_power_off": aft,
            "power_on": on,
            "aft_frac_mean_slope": aft_mean, "fwd_frac": fwd,
            "aft_set_at": {"alpha_deg": math.degrees(a_crit), "v_kt": v_max_kt,
                           "mass_kg": m_min, "np_local": np_crit},
            "np_local_vs_alpha": [[math.degrees(a), n] for a, n in nps],
            "hover_fwd_frac": to_frac(hv[0]), "hover_aft_frac": to_frac(hv[1]),
            "basis": {"sm_min": sm_min, "delta_lim_deg": delta_lim_deg,
                      "cl_trim": clt, "vs_factor": vs_factor, "cl_max": cl_max},
            "delta_at_cl": [[fr, dtrim(fr)] for fr in
                            [x / 20.0 for x in range(-10, 11)]]}


# ------------------------------------------------------ flying qualities
# MIL-F-8785C, Class I (small, light; < 12,500 lb), Category B (cruise,
# gradual manoeuvres). Level 1 = clearly adequate; Level 2 = adequate with
# some increase in pilot workload; worse = Level 3. A fly-by-wire aircraft
# will be augmented to Level 1; these grade the BARE AIRFRAME, which is what
# tells the control designer how much work the augmentation has to do.
FQ = [
    # id, name, key, level1 (lo, hi), level2 (lo, hi), unit, why
    ("fq_sp_zeta", "Short-period damping ζ_sp", "sp_zeta", (0.30, 2.00), (0.20, 2.00), "",
     "Pitch response that neither oscillates nor feels sluggish."),
    ("fq_cap", "Control anticipation parameter ω²_sp/(n/α)", "cap", (0.085, 3.6), (0.038, 10.0),
     "1/(g·s²)", "Initial pitch acceleration per g of steady load factor: how 'quick' the nose is."),
    ("fq_ph_zeta", "Phugoid damping ζ_ph", "ph_zeta", (0.04, 99), (0.0, 99), "",
     "Slow speed/height exchange; must not grow on its own."),
    ("fq_dr_zeta", "Dutch roll damping ζ_d", "dr_zeta", (0.08, 99), (0.02, 99), "",
     "Yaw-roll wobble; the classic yaw-damper requirement."),
    ("fq_dr_zw", "Dutch roll ζ_d·ω_d", "dr_zw", (0.15, 99), (0.05, 99), "rad/s",
     "How fast the wobble dies in absolute time."),
    ("fq_dr_wn", "Dutch roll frequency ω_d", "dr_wn", (0.4, 99), (0.4, 99), "rad/s", ""),
    ("fq_roll_tau", "Roll-mode time constant τ_R", "roll_tau", (0, 1.4), (0, 3.0), "s",
     "Time for roll rate to build after an aileron step."),
    ("fq_spiral_t2", "Spiral time to double", "spiral_t2", (20.0, 1e9), (8.0, 1e9), "s",
     "A slowly divergent spiral is normal; it must not run away faster than this."),
]


def fq_values(rec, t, m, V, modes_key="modes"):
    """Flying-qualities numbers from one trim's modes. When the short period
    has split (statically unstable) there is no ζ_sp or CAP to grade: they
    are reported as the sentinel -1, which no Level band contains, so the
    grade is Level 3 and the reason travels in `split`."""
    md = rec.get(modes_key) or {}
    out = {}
    sp, ph, dr = md.get("short_period"), md.get("phugoid"), md.get("dutch_roll")
    if sp:
        out["sp_zeta"] = sp["zeta"]
        rho = m.rho
        q = 0.5 * rho * V * V
        cla = t.derivatives(math.radians(rec["alpha_deg"]))["CL_alpha"]
        if modes_key == "modes":
            cla += (rec.get("rotor_inc") or {}).get("CL_alpha", 0.0)
        n_alpha = q * t.S * cla / (m.m * G)
        out["cap"] = sp["wn"] ** 2 / n_alpha
    elif "pitch_phugoid" in md or "pitch_divergence" in md:
        out["sp_zeta"] = -1.0
        out["cap"] = -1.0
        out["split"] = True
    if ph:
        out["ph_zeta"] = ph["zeta"]
    elif "pitch_phugoid" in md:
        out["ph_zeta"] = md["pitch_phugoid"]["zeta"]
    if dr:
        out["dr_zeta"], out["dr_wn"] = dr["zeta"], dr["wn"]
        out["dr_zw"] = dr["zeta"] * dr["wn"]
    rl, spi = md.get("roll_subsidence"), md.get("spiral")
    if rl and rl["re"] < 0:
        out["roll_tau"] = -1.0 / rl["re"]
    if spi:
        out["spiral_t2"] = (math.log(2) / spi["re"]) if spi["re"] > 0 else 1e9
    rs = md.get("roll_spiral")
    if rs:
        out["roll_spiral_zeta"] = rs["zeta"]
        if rs["re"] > 0:
            out["spiral_t2"] = min(out.get("spiral_t2", 1e9), math.log(2) / rs["re"])
    return out


def _level(v, l1, l2):
    if v is None:
        return None
    if l1[0] <= v <= l1[1]:
        return 1
    if l2[0] <= v <= l2[1]:
        return 2
    return 3


def mode_approximations(t: TableAero, m: SixDOF, tr, V):
    """The textbook literal approximations, evaluated on THIS model, so each
    mode can be traced to the one or two derivatives that set it. Etkin &
    Reid / Nelson forms; dimensional derivatives per unit mass or inertia.
    Each derivative is airframe (TableAero, about the CG) + rotors
    (SixDOF.rotor_increments, about the CG); both parts are reported."""
    a = tr.state.alpha
    d = t.derivatives(a)
    ri = m.rotor_increments(tr) if m.rotors is not None else {}
    co = t.coeffs(a, 0.0, deltas=tr.controls.deltas, clamp=True)
    q = 0.5 * m.rho * V * V
    S, b, c = t.S, t.b, t.c
    frac = m.dx_cg / c

    def part(key, air, rot_key=None):
        rot = ri.get(rot_key or key, 0.0)
        return {"airframe": air, "rotors": rot, "total": air + rot}
    P = {
        "CL_alpha": part("CL_alpha", d["CL_alpha"]),
        "Cm_alpha_cg": part("Cm_alpha_cg", d["Cm_alpha"] + frac * d["CL_alpha"]),
        "Cm_q": part("Cm_q", d["Cm_q"]),
        "Cl_p": part("Cl_p", d["Cl_p"]),
        "Cn_beta": part("Cn_beta", d["Cn_beta"] - (m.dx_cg / b) * d["CY_beta"], "Cn_beta_cg"),
        "Cn_r": part("Cn_r", d["Cn_r"]),
        "CY_beta": part("CY_beta", d["CY_beta"]),
        "Cl_beta": part("Cl_beta", d["Cl_beta"]),
        "Cl_r": part("Cl_r", d["Cl_r"]),
        "Cn_p": part("Cn_p", d["Cn_p"]),
    }
    T = {k: v["total"] for k, v in P.items()}
    Za = -q * S * (T["CL_alpha"] + co["CD"]) / m.m          # m/s^2 per rad
    Ma = q * S * c * T["Cm_alpha_cg"] / m.Iyy
    Mq = q * S * c * (c / (2 * V)) * T["Cm_q"] / m.Iyy
    sp_w2 = Mq * Za / V - Ma
    sp_wn = math.sqrt(sp_w2) if sp_w2 > 0 else None
    sp_z = (-(Mq + Za / V) / (2 * sp_wn)) if sp_wn else None
    LD = co["CL"] / co["CD"]
    Lp = q * S * b * (b / (2 * V)) * T["Cl_p"] / m.Ixx
    Nb = q * S * b * T["Cn_beta"] / m.Izz
    Nr = q * S * b * (b / (2 * V)) * T["Cn_r"] / m.Izz
    Yb = q * S * T["CY_beta"] / m.m
    dr_wn = math.sqrt(Nb) if Nb > 0 else None
    dr_z = (-(Nr + Yb / V) / (2 * dr_wn)) if dr_wn else None
    spiral = T["Cl_beta"] * T["Cn_r"] - T["Cl_r"] * T["Cn_beta"]
    D = m.m * G / LD
    Xu_air = -2 * D / V
    Xu_rot = ri.get("X_u_N_per_mps", 0.0)
    ph_wn = math.sqrt(2) * G / V
    return {
        "parts": P,
        "inputs": {**T, "LD": LD, "V": V, "q": q, "Iyy": m.Iyy, "Ixx": m.Ixx,
                   "Izz": m.Izz, "mass": m.m, "X_u_airframe": Xu_air,
                   "X_u_rotors": Xu_rot},
        "dimensional": {"Z_alpha": Za, "M_alpha": Ma, "M_q": Mq, "L_p": Lp,
                        "N_beta": Nb, "N_r": Nr, "Y_beta": Yb},
        "short_period": {"wn": sp_wn, "zeta": sp_z, "wn2": sp_w2,
                         "formula": "ωn² = M_q·Z_α/V − M_α ; 2ζωn = −(M_q + Z_α/V)",
                         "note": None if sp_wn else
                         "ωn² < 0: M_α is positive (statically unstable) and outweighs "
                         "the damping product, so there is no oscillation -- the two "
                         "roots are real, one of them divergent."},
        "phugoid": {"wn": ph_wn, "zeta": 1 / (math.sqrt(2) * LD),
                    "zeta_with_rotor_droop": -(Xu_air + Xu_rot) / (2 * m.m * ph_wn),
                    "formula": "Lanchester: ωn = √2·g/V ; ζ = 1/(√2·L/D) at constant "
                               "thrust; ζ = −X_u/(2mωn) when thrust falls with speed"},
        "roll_subsidence": {"tau": (-1 / Lp) if Lp < 0 else None,
                            "formula": "τ_R = −1/L_p"},
        "dutch_roll": {"wn": dr_wn, "zeta": dr_z,
                       "formula": "ωn² ≈ N_β ; 2ζωn ≈ −(N_r + Y_β/V)"},
        "spiral": {"criterion": spiral, "stable": spiral > 0,
                   "formula": "stable if Cl_β·Cn_r − Cl_r·Cn_β > 0"},
    }

# ------------------------------------------------------------- responses
def simulate(model: SixDOF, tr, inputs, t_end=20.0, dt=0.02):
    """Open-loop RK4 from a trim. `inputs(t)` returns a dict of deflection
    INCREMENTS (deg) on top of the trim deflections. No controller: this is
    the bare airframe, which is what a sanity check needs to see."""
    import dataclasses
    x = tr.state.vec()
    base = dict(tr.controls.deltas)
    names = list(model.rotors.names) if model.rotors is not None else []
    col0 = tr.controls.collective

    def ctl(tt):
        d = dict(base)
        col = None if col0 is None else [float(col0)] * len(names) \
            if not hasattr(col0, "__len__") else list(col0)
        for k, v in inputs(tt).items():
            if k.startswith("rotor:"):
                col[names.index(k[6:])] += math.radians(v)
            else:
                d[k] = d.get(k, 0.0) + math.radians(v)
        return dataclasses.replace(tr.controls, deltas=d, collective=col)

    def f(tt, xv):
        return model.derivative(State.from_vec(xv), ctl(tt))

    rows = []
    tt = 0.0
    every = max(1, int(round(0.1 / dt)))
    i = 0
    while tt <= t_end + 1e-9:
        s = State.from_vec(x)
        if i % every == 0:
            raw = inputs(tt)
            # the plotted input: surface increments summed, or for a rotor
            # input the first rotor's collective increment
            inc = {k: v for k, v in raw.items() if not k.startswith("rotor:")} \
                or dict(list(raw.items())[:1])
            rows.append([tt, s.V, math.degrees(s.alpha), math.degrees(s.beta),
                         math.degrees(s.p), math.degrees(s.q), math.degrees(s.r),
                         math.degrees(s.phi), math.degrees(s.theta),
                         math.degrees(s.psi), -s.z,
                         sum(inc.values()) if inc else 0.0])
        try:
            k1 = f(tt, x)
            k2 = f(tt + dt / 2, [a + dt / 2 * b for a, b in zip(x, k1)])
            k3 = f(tt + dt / 2, [a + dt / 2 * b for a, b in zip(x, k2)])
            k4 = f(tt + dt, [a + dt * b for a, b in zip(x, k3)])
        except Exception:                                        # noqa: BLE001
            break   # left the table's alpha range or went singular
        x = [a + dt / 6 * (b + 2 * c + 2 * d + e)
             for a, b, c, d, e in zip(x, k1, k2, k3, k4)]
        tt += dt
        i += 1
    return {"cols": ["t", "V", "alpha", "beta", "p", "q", "r", "phi",
                     "theta", "psi", "alt", "input"], "rows": rows}


def _pulse(ch, amp, t0, t1):
    return lambda t: {ch: amp} if t0 <= t < t1 else {}


def _diff_collective(names, amp, t0, t1):
    """Left rotors +amp, right rotors -amp (deg): more thrust on the left
    yaws the nose right in cruise; in hover it would roll right."""
    def f(t):
        if not (t0 <= t < t1):
            return {}
        return {"rotor:" + n: (amp if "mirror" in n else -amp) for n in names}
    return f


def _doublet(ch, amp, t0, w):
    return lambda t: ({ch: amp} if t0 <= t < t0 + w else
                      {ch: -amp} if t0 + w <= t < t0 + 2 * w else {})


# ------------------------------------------------------------------ build
def build_report(key: str, manifest: dict, cal_model=None) -> dict:
    mesh_key = key
    t = TableAero.load(key)
    L = layout_from_manifest(manifest, t.meta)
    wb = WeightBalance(L)
    p = t._p

    loadings = []
    trims = {}
    full_model = full_tr = full_res = None
    from ramsim.vehicle.assemble import assemble
    for ld in LOADINGS:
        r = wb.evaluate(ld)
        # the complete model: wide-angle airframe, rotors, slipstream on wing & tail
        m, sweep = trim_sweep(t, r, SPEEDS_KT, cal_model, m=assemble(ld))
        trims[ld.label] = sweep
        loadings.append({
            "label": ld.label, "pilot": ld.pilot, "pax": ld.pax,
            "cargo_kg": ld.cargo_kg, "battery_kwh": ld.battery_kwh,
            "battery_kg": ld.battery_kg_at(wb.ref_pack_wh_per_kg), "mass_kg": r.mass_kg,
            "cg_m": r.cg_m, "cg_frac_mac": r.cg_frac_mac,
            "static_margin": m.static_margin, "inertia": r.inertia_body,
            "hover": r.hover, "by_group": r.by_group(), "notes": r.notes})
        r112 = [q for q in sweep if q["kt"] == 112 and "error" not in q]
        loadings[-1]["sm_on_112"] = r112[0]["sm_on"] if r112 else None
        loadings[-1]["np_on_112"] = r112[0]["np_on"] if r112 else None
        if ld.pax == 4 and ld.battery_kwh == 198.0:
            full_model, full_res = m, r
            full_tr = m.trim(112 * KT, 1524.0)
            full_sm = m.static_margin
            full_off = SixDOF(t, **r.sixdof_kwargs(rotors=False))
            full_tr_off = full_off.trim(112 * KT, 1524.0)

    # Uniform-density reference for comparison.
    uni = SixDOF(t)
    ref_uniform = {"cg_m": t.cg_m, "cg_frac_mac": uni.dx_cg / t.c,
                   "static_margin": uni.static_margin,
                   "inertia": dict(t.inertia_kg_m2), "mass_kg": t.mass_kg}

    by_kt = {r["kt"]: r for r in trims["Full, 5 aboard (MTOW)"] if "error" not in r}
    at112 = {lab: [r for r in sw if r["kt"] == 112 and "error" not in r][0]["delta_deg"]
             for lab, sw in trims.items()}
    checks = aero_checks(t, {}, by_kt, full_res, full_sm, trimmed_all=at112,
                         wb_closure=wb.closure())

    # ---- flying qualities, bare airframe, every loading and speed ----
    fq_rows = []
    worst = {}
    for ld in LOADINGS:
        r = wb.evaluate(ld)
        m = SixDOF(t, **r.sixdof_kwargs(rotors=False))
        for rec in trims[ld.label]:
            if "modes" not in rec:
                continue
            v = fq_values(rec, t, m, rec["kt"] * KT)
            v_off = fq_values(rec, t, m, rec["kt"] * KT, modes_key="modes_off")
            row = {"loading": ld.label, "kt": rec["kt"], **v,
                   "off": {k: vv for k, vv in v_off.items()}}
            for fid, nm, fkey, l1, l2, unit, why in FQ:
                row["off"][fkey + "_level"] = _level(v_off.get(fkey), l1, l2)
            for fid, nm, fkey, l1, l2, unit, why in FQ:
                lv = _level(v.get(fkey), l1, l2)
                row[fkey + "_level"] = lv
                if lv is not None and (fid not in worst or lv > worst[fid][0]):
                    worst[fid] = (lv, v[fkey], ld.label, rec["kt"])
            fq_rows.append(row)
    for fid, nm, fkey, l1, l2, unit, why in FQ:
        if fid not in worst:
            continue
        lv, val, lab, kt = worst[fid]
        checks.append(dict(
            id=fid, group="Flying qualities (bare airframe)", name=nm, value=val, unit=unit,
            ref="Level 1: %s" % (("%g–%g" % l1) if l1[1] < 1e8 and l1[1] < 99
                                 else "≥ %g" % l1[0] if l1[0] > 0 else "≤ %g" % l1[1]),
            lo=l1[0], hi=l1[1], grade={1: "ok", 2: "flag", 3: "fail"}[lv],
            why="MIL-F-8785C Class I, Cat. B, power on (rotors resolved). Worst case: "
                "%s at %d kt (Level %d).%s %s"
                % (lab, kt, lv, " The short period has split: the airframe is "
                   "statically unstable there, so there is no ζ or CAP to grade."
                   if val == -1.0 else "", why)))

    envelope = cg_envelope(t, wb, trims=trims)
    worst_sm = min(((r["sm_local"], lab, r["kt"]) for lab, sw in trims.items()
                    for r in sw if "sm_local" in r), key=lambda q: q[0])
    checks.append(dict(
        id="sm_local", group="Longitudinal", name="Local static margin POWER OFF, worst",
        value=worst_sm[0], unit="MAC", ref="≥ 0.05 everywhere in 95–170 kt",
        lo=0.05, hi=1.0, grade=_grade(worst_sm[0], 0.05, 1.0),
        why="%s at %d kt, airframe alone. The lattice's Cm(α) curves: the local "
            "neutral point moves forward as α falls, so margin shrinks with speed. "
            "Power-off aft limit %.3f MAC aft of ref; the mean-slope limit would be %.3f."
            % (worst_sm[1], worst_sm[2], envelope["aft_frac_power_off"],
               envelope["aft_frac_mean_slope"])))
    worst_on = min(((r["sm_on"], lab, r["kt"]) for lab, sw in trims.items()
                    for r in sw if "sm_on" in r), key=lambda q: q[0])
    sm_on_112 = [q["sm_on"] for q in by_kt.values() if q["kt"] == 112][0]
    pon = envelope["power_on"] or {}
    checks.append(dict(
        id="sm_on", group="Longitudinal", name="Static margin POWER ON, worst loading & speed",
        value=worst_on[0], unit="MAC", ref="≥ 0.05 bare; < 0 needs augmentation",
        lo=0.05, hi=1.0, grade=_grade(worst_on[0], 0.05, 1.0),
        why="%s at %d kt. The six rotors' normal force -- a propeller at an angle to "
            "the flow pushes sideways, toward the cross-flow -- acts ahead of the CG "
            "on four rotors and behind it on two, and the wing's upwash amplifies the "
            "front ones while its downwash weakens the tail pair. Net: the neutral "
            "point moves forward by about %.2f MAC at 112 kt, full load (power-on SM "
            "%+.3f there). Seats and wing-box packs were moved forward to bring the "
            "cruise CG near neutral; the remaining instability at high speed is the "
            "fly-by-wire's to remove. Bare-airframe power-on aft limit: %.3f MAC aft of ref."
            % (worst_on[1], worst_on[2],
               by_kt[112]["np_off"] - by_kt[112]["np_on"], sm_on_112,
               pon.get("aft_frac", float("nan")))))
    approx = mode_approximations(t, full_model, full_tr, 112 * KT)
    approx_off = mode_approximations(t, full_off, full_tr_off, 112 * KT)
    for dkey, nm, lo, hi, why in [
        ("Cn_beta", "Weathercock Cn_β about the CG, power on", 0.04, 0.20,
         "Rotor side forces in sideslip: the four forward rotors destabilise, the two "
         "tail rotors (furthest from the CG) stabilise, and they net slightly positive."),
        ("Cn_r", "Yaw damping Cn_r, power on", -0.80, -0.10,
         "A yaw rate changes the axial speed through each disk by ±r·y, so the "
         "outboard rotors' thrust changes in the sense that resists the rate "
         "(propeller thrust falls with speed at fixed pitch), plus side force × x². "
         "This is what makes the dutch roll damped once the rotors are in."),
        ("Cl_p", "Roll damping Cl_p, power on", -1.2, -0.35,
         "Roll rate puts a vertical cross-flow ±p·y through the wingtip disks; their "
         "normal force resists it, adding to the wing's own damping."),
    ]:
        pr = approx["parts"][dkey]
        C_ = dict(id=dkey + "_on", group="Lateral / rates (power on)", name=nm,
                  value=pr["total"], unit="/rad", ref="%.2f … %.2f" % (lo, hi),
                  lo=lo, hi=hi, grade=_grade(pr["total"], lo, hi),
                  why="%s Airframe %+.3f, rotors %+.3f, at 112 kt full load."
                      % (why, pr["airframe"], pr["rotors"]))
        checks.append(C_)
    jac = by_kt[112].get("modes", {})
    jac_off = by_kt[112].get("modes_off", {})

    # Short-period frequency should rise roughly in proportion to airspeed
    # (wn ~ V at fixed derivatives). Reversals mean the derivatives are
    # changing faster with alpha than physics would have them, or the mode
    # classifier picked the wrong root.
    sp = [(r["kt"], r["modes_off"]["short_period"]["wn"])
          for r in trims["Full, 5 aboard (MTOW)"]
          if "modes_off" in r and "short_period" in r["modes_off"]]
    rev = sum(1 for (_, a), (_, b) in zip(sp, sp[1:]) if b < a)
    loc = [t.derivatives(math.radians(a))["Cm_alpha"]
           + full_res.cg_frac_mac * t.derivatives(math.radians(a))["CL_alpha"]
           for a in p["alpha"]]
    ap_sp = approx_off["short_period"]["wn"]
    jsp = (jac_off.get("short_period") or {}).get("wn")
    err = (100 * (ap_sp / jsp - 1)) if (ap_sp and jsp) else None
    checks.append(dict(
        id="sp_mono", group="Dynamics", name="Short period: full model vs literal approximation",
        value=err, unit="% at 112 kt", ref="± 15%", lo=-15, hi=15,
        grade=_grade(err, -15, 15),
        why="Power off, so both routes see the same airframe. Two routes with no "
            "shared code: the 12-state Jacobian and "
            "ωn² = M_q·Z_α/V − M_α. ωn falls %d times in %d speed steps, which is "
            "physical here, not noise: the lattice's local Cm_α about the CG "
            "stiffens from %.2f to %.2f /rad as α rises (the tail moving out of "
            "the wing wake), faster than q falls." % (rev, len(sp) - 1, max(loc), min(loc))))

    # Solver outliers in the relaxed-wake stability solves: a value that
    # disagrees with its fixed-wake twin in sign AND by more than 3x in
    # magnitude is not modelling spread, it is a failed solve.
    bad = []
    for ak, blk in t.data["by_alpha"].items():
        for kk, v in ((blk["stability"].get("rate_spread")) or {}).items():
            f, r = v["fixed_wake"], v["relaxed_wake"]
            if f and r and f * r < 0 and abs(r) > 3 * abs(f):
                bad.append("%s at α=%s°: fixed %.3g, relaxed %.3g" % (kk, ak, f, r))
    checks.append(dict(
        id="outliers", group="Dynamics", name="Relaxed-wake solver outliers",
        value=len(bad), unit="", ref="0", lo=0, hi=0,
        grade="ok" if not bad else "flag",
        why=("; ".join(bad) + ". Not used by SixDOF (it uses fixed wake), but "
             "it inflates the per-alpha 'spread' carried as uncertainty.")
            if bad else "None found."))

    ch = t.channels
    pitch ="pitch" if "pitch" in ch else ch[0]
    roll = "roll" if "roll" in ch else ch[0]
    yaw = "yaw" if "yaw" in ch else ch[0]
    responses = {
        "pitch_doublet": dict(label="Ruddervator doublet ±2°, 1 s each",
                              **simulate(full_model, full_tr, _doublet(pitch, 2.0, 1.0, 1.0), 40.0)),
        "roll_pulse": dict(label="Aileron pulse 5°, 1 s",
                           **simulate(full_model, full_tr, _pulse(roll, 5.0, 1.0, 2.0), 20.0)),
        "yaw_pulse": dict(label="Rudder-mode pulse 5°, 1 s",
                          **simulate(full_model, full_tr, _pulse(yaw, 5.0, 1.0, 2.0), 20.0)),
        "diff_collective": dict(label="Differential collective ±0.5°, 1 s (left up)",
                                **simulate(full_model, full_tr,
                                           _diff_collective(full_model.rotors.names, 0.5, 1.0, 2.0),
                                           20.0)),
    }

    lat = {}
    for k, blk in sorted(t.data["by_alpha"].items(), key=lambda kv: float(kv[0])):
        lt = blk["lateral"]
        lat[k] = {kk: lt[kk] for kk in ("beta", "CY", "Cl", "Cn")}
    deriv_by_alpha = []
    for ad in [-2, 0, 2, 4, 6, 8]:
        d = t.derivatives(math.radians(ad))
        deriv_by_alpha.append({"alpha": ad, **{k: d.get(k) for k in (
            "CL_alpha", "Cm_alpha", "CY_beta", "Cl_beta", "Cn_beta", "Cl_p",
            "Cl_r", "Cn_p", "Cn_r", "Cm_q", "CL_q", "CY_p", "CY_r")},
            "controls": d["controls"]})
    spread = {}
    for k, blk in t.data["by_alpha"].items():
        rs = blk["stability"].get("rate_spread") or {}
        spread[k] = {kk: {"fixed": v["fixed_wake"], "relaxed": v["relaxed_wake"]}
                     for kk, v in rs.items()}

    outline = {
        "fus_x": L.fus_x, "fus_z": L.fus_z, "fus_halfwidth": L.fus_halfwidth,
        "wing_x": L.wing_x, "wing_z": L.wing_z, "wing_span": L.wing_span,
        "tail_x": L.tail_x, "tail_z": L.tail_z, "tail_span": L.tail_span,
        "hubs": L.hubs, "moment_ref_x": L.moment_ref_x, "mac": L.mac,
        "stations": {k: getattr(L, k) for k in (
            "pilot_frac", "row_fracs", "cargo_frac", "battery_frac",
            "gear_frac", "systems_frac", "floor_z_frac", "seat_z_above_floor",
            "battery_z_frac")},
        "neutral_point_x": L.moment_ref_x + t.np_aft_of_ref_mac * L.mac,
        "neutral_point_x_lattice": L.moment_ref_x + p["static_margin_MAC"] * L.mac,
        "battery_mode": L.battery_mode,
    }
    # Battery pack stations for each placement option, per kg of battery, so
    # the browser can move the packs without re-deriving the layout.
    import dataclasses as _dc
    bstations = {}
    for mode in ("wing_nacelle", "wing", "floor"):
        wbm = WeightBalance(_dc.replace(L, battery_mode=mode))
        bstations[mode] = [{"name": c.name, "share": c.mass_kg, "pos": c.pos, "size": c.size}
                           for c in wbm.battery_packs(1.0)]

    rotor = rotor_block(t, wb, full_res, full_model, full_tr, trims)
    outline["neutral_point_x_power_on_112"] = L.moment_ref_x + by_kt[112]["np_on"] * L.mac
    outline["mac_le_x"] = L.moment_ref_x - 0.25 * L.mac
    from ramsim.vehicle.geometry import silhouettes as _sil
    outline["silhouettes"] = _sil(manifest, mesh_key)
    outline["mac_y"] = _mac_y(outline["silhouettes"], L)
    comps = [{"name": c.name, "group": c.group, "mass_kg": c.mass_kg,
              "pos": c.pos, "size": c.size} for c in full_res.components]
    ld0 = Loading()
    wb_params = {"occupant_kg": ld0.occupant_kg, "pack_wh_per_kg": wb.ref_pack_wh_per_kg,
                 "pack_range": list(wb.PACK_RANGE_WH_PER_KG),
                 "ref_battery_kwh": wb.ref_battery_kwh, "mtow_kg": wb.mtow_kg,
                 "design_payload_kg": wb.design_payload_kg,
                 "empty_kg": wb.empty_kg, "t_max_n": wb.t_max,
                 "rho": full_model.rho, "v_ref_kt": 112.0,
                 "sm_about_ref": t.np_aft_of_ref_mac,
                 "sm_about_ref_lattice": p["static_margin_MAC"]}

    # ---- the model as the browser evaluates it (mirror of TableAero) ----
    ch = t.channels
    model = {"fit": t._fit, "fit_rms": t.fit_rms, "cma_body": t._cma_body,
             "cnb_body": t._cnb_body,
             "rotor_112": {k: by_kt[112]["rotor_inc"].get(k) for k in
                           ("CL_alpha", "Cm_alpha", "CL0", "Cm0", "alpha_deg")},
             "alpha_range_deg": [math.degrees(t.alpha_min),
                                                          math.degrees(t.alpha_max)],
             "max_deflection_deg": {k: math.degrees(v) for k, v in t.max_deflection.items()},
             "controls_by_alpha": [{"alpha": r["alpha"], **{c: {q: r["controls"][c].get(q)
                                    for q in ("CL_q1", "CL_q2", "Cm_q1", "Cm_q2", "CD_q1", "CD_q2")}
                                    for c in ch}} for r in deriv_by_alpha]}
    fine = [t.alpha_min + i * (t.alpha_max - t.alpha_min) / 80 for i in range(81)]
    polar_fit = {"alpha": [math.degrees(a) for a in fine],
                 "CL": [t.coeffs(a)["CL"] for a in fine],
                 "CDi": [t.coeffs(a)["CDi"] for a in fine],
                 "Cm": [t.coeffs(a)["Cm"] for a in fine],
                 "Cm_lattice": [t.coeffs(a)["Cm"] - t._cma_body * a for a in fine]}
    curves = {}
    for ak, blk in t.data["by_alpha"].items():
        for name, g in ((blk.get("controls") or {}).get("groups") or {}).items():
            if "curve" in g:
                curves.setdefault(name, {})[ak] = {k: g["curve"][k] for k in
                                                   ("delta_deg", "CL", "CD", "Cm", "Cl", "Cn")}
                curves[name][ak]["fit"] = {q: [g[q + "_q1"], g[q + "_q2"]]
                                           for q in ("CL", "CD", "Cm", "Cl", "Cn")}

    return _r({
        "key": mesh_key,
        "meta": {"generated_from": t.meta.get("source_file"),
                 "openvsp": t.meta.get("openvsp"),
                 "conditions": t.meta.get("conditions"),
                 "S": t.S, "b": t.b, "c": t.c, "CD0": t.CD0 + t.dCD0,
                 "CD0_buildup": t.CD0, "drag_basis": t.drag_basis,
                 "AR": t.meta["geometry"]["AR"],
                 "channels": t.channels},
        "polar": {k: p[k] for k in ("alpha", "CL", "CDi", "Cm")},
        "polar_fit": polar_fit,
        "model": model,
        "bodies": t.bodies,
        "control_curves": curves,
        "rigging": rigging_info(t),
        "fq": {"rows": fq_rows, "spec": [{"id": f[0], "name": f[1], "key": f[2], "l1": f[3],
                                          "l2": f[4], "unit": f[5], "why": f[6]} for f in FQ]},
        "envelope": envelope,
        "approx": {"approx": approx, "jacobian": jac, "kt": 112,
                   "approx_off": approx_off, "jacobian_off": jac_off},
        "rotor": rotor,
        "eom": eom_block(full_model, full_tr, by_kt[112]),
        "transition": transition_block(full_model),
        "slipstream_check": slipstream_check(),
        "batch": batch_block(full_model, full_tr),
        "control": control_block(full_model),
        "indi": indi_primer(full_model),
        "stability": stability_block(full_model),
        "polar_derived": {k: p[k] for k in ("CL_alpha_per_rad", "CL_0",
                                            "Cm_alpha_per_rad", "static_margin_MAC")},
        "parasite": [{"name": c["name"], "CD": c["CD"], "Swet": c["Swet"],
                      "FF": c["form_factor"]} for c in t.data["parasite"]["components"]]
                    + ([{"name": "allowance*", "CD": t.dCD0, "Swet": None, "FF": None}]
                       if t.dCD0 else []),
        "lateral": lat,
        "derivatives": deriv_by_alpha,
        "rate_spread": spread,
        "checks": checks,
        "mass": {"loadings": loadings, "components": comps,
                 "uniform_density": ref_uniform, "outline": outline,
                 "closure": wb.closure(),
                 "nasa_groups_lb": NASA_6TR_E_GROUPS_LB,
                 "airframe_fractions": AIRFRAME_FRACTIONS,
                 "airframe_kg": wb.airframe_kg, "params": wb_params,
                 "battery_stations": bstations},
        "trim": trims,
        "responses": responses,
        "caveats": t.caveats,
    })


# ----------------------------------------------------------------- rotors
def rotor_block(t, wb, res, m, tr, trims):
    """What the rotor model is, what it adds at cruise, and what each rotor
    can do as a control -- for the page and for the allocation work."""
    import numpy as np
    import dataclasses
    rs, b = m.rotors, m.rotors.blade
    rho = m.rho
    V = tr.state.V
    a0 = tr.state.alpha
    q = 0.5 * rho * V * V
    out = {
        "blade": {"radius_m": b.radius, "n_blades": b.n_blades,
                  "r_frac": list(b.r_frac), "chord_m": list(b.chord),
                  "twist_deg": [math.degrees(x) for x in b.twist],
                  "sigma": b.solidity, "sigma_thrust_weighted": b.solidity_thrust_weighted,
                  "a0": b.a0, "cd0": b.cd0, "source": b.source},
        "names": rs.names, "hubs_vsp": rs.hubs_vsp.tolist(), "spin": rs.spin.tolist(),
        "up_per_cl": rs.up_per_cl.tolist(), "arms_cg_body": m.arm.tolist(),
        "omega_cruise": float(rs.omega_by_speed(112 * KT)),
        "omega_hover": float(rs.omega_by_speed(0.0)),
        "assumptions": [
            "Blade planform from the OpenVSP model, scaled to NASA's thrust-weighted "
            "solidity 0.228; twist linear −40°/R (the VSP blade's twist is a visual model).",
            "Rigid blades, quasi-steady uniform momentum inflow with Pitt–Peters skew.",
            "Spin mirror-symmetric, inboard-up (opposes the tip vortex); not published.",
            "Rotor speed scheduled: 168 m/s tip in hover, 55% of it in cruise (build_joby).",
            "Wing upwash/downwash at each disk from an elliptic lifting line, disk-averaged.",
            "No slipstream effect on the wing or tail (≈1% of q in cruise).",
        ],
    }
    # ---- per-rotor normal force and its moment, at cruise
    CL = t.coeffs(a0, 0.0, deltas=tr.controls.deltas, clamp=True)["CL"]
    tilt, om, th = m._rotor_inputs(tr.controls, tr.state.V)

    def per_rotor(alpha=a0, beta=0.0):
        st = State(u=V * math.cos(alpha) * math.cos(beta), v=V * math.sin(beta),
                   w=V * math.sin(alpha) * math.cos(beta))
        cl = t.coeffs(alpha, beta, deltas=tr.controls.deltas, clamp=True)["CL"]
        vh = np.array([[st.u, st.v, st.w]] * rs.n, float)
        vh[:, 2] += rs.up_per_cl * cl * V
        o = rs.loads(vh, np.zeros(3), om, th, tilt, rho, iters=30, warm=False)
        Mcg = o["M"] + np.cross(m.arm, o["F"])
        return o, Mcg
    h = 1e-3
    op, Mp = per_rotor(a0 + h)
    om_, Mm = per_rotor(a0 - h)
    bp, Mbp = per_rotor(beta=h)
    bm, Mbm = per_rotor(beta=-h)
    A = rs.disk_area
    rows = []
    for i, nm in enumerate(rs.names):
        dN = -(op["F"][i, 2] - om_["F"][i, 2]) / (2 * h)       # up-positive normal force
        dY = (bp["F"][i, 1] - bm["F"][i, 1]) / (2 * h)
        rows.append({
            "name": nm, "arm_x_m": float(m.arm[i, 0]), "arm_y_m": float(m.arm[i, 1]),
            "arm_z_m": float(m.arm[i, 2]),
            "CN_alpha_qA": float(dN / (q * A)),
            "upwash_factor": float(1 + rs.up_per_cl[i] * (t.derivatives(a0)["CL_alpha"])),
            "dCm_alpha_cg": float((Mp[i, 1] - Mm[i, 1]) / (2 * h) / (q * t.S * t.c)),
            "dCn_beta_cg": float((Mbp[i, 2] - Mbm[i, 2]) / (2 * h) / (q * t.S * t.b)),
            "dCY_beta": float(dY / (q * t.S)),
            "thrust_n": float(tr.rotor["thrust_n"][i]),
            "power_kw": float(tr.rotor["power_w"][i] / 1e3),
            # fully developed slipstream: V_w = V sqrt(1 + T/(qA)), so dq/q = T/(qA);
            # at the wing, half a radius or so behind the disk, about half of it
            "slipstream_dq_over_q": float(tr.rotor["thrust_n"][i] / (q * A)),
        })
    po = m.power_on(tr)
    out["cruise"] = {"kt": 112, "V": V, "alpha_deg": math.degrees(a0),
                     "collective_deg": tr.rotor["collective_deg"],
                     "thrust_total_n": tr.rotor["thrust_total_n"],
                     "shaft_power_kw": tr.rotor["power_total_w"] / 1e3,
                     "advance_ratio_J": V / (out["omega_cruise"] / (2 * math.pi) * 2 * b.radius),
                     "per_rotor": rows, "increments": po["increments"],
                     "np_off": po["np_off"], "np_on": po["np_on"],
                     "sm_off": po["sm_off"], "sm_on": po["sm_on"]}
    # NP walk: what each piece of physics does to the neutral point
    full = trims["Full, 5 aboard (MTOW)"]
    r170 = [r for r in full if r["kt"] == 170 and "np_on" in r]
    walk_mid = []
    if m.lattice is not None:
        from ramsim.vehicle.assemble import assemble
        m_ns = assemble(res.loading, slipstream=False)
        tr_ns = m_ns.trim(112 * KT, 1524.0)
        walk_mid = [{"step": "+ six rotors (normal force), 112 kt", "np": m_ns.power_on(tr_ns)["np_on"]}]
    out["np_walk"] = [
        {"step": "Vortex lattice, wing + V-tail", "np": t.np_aft_of_ref_mac_lattice},
        {"step": "+ fuselage and nacelles (Munk)", "np": t.np_aft_of_ref_mac},
        {"step": "local slope at 112 kt trim α", "np": po["np_off"]},
    ] + walk_mid + [
        {"step": "+ slipstream on wing & tail, 112 kt" if walk_mid else "+ six rotors, 112 kt",
         "np": po["np_on"]},
    ] + ([{"step": "+ all of it, 170 kt", "np": r170[0]["np_on"]}] if r170 else [])

    # ---- control authority: cruise (from B) and hover (rotor only)
    rec = [r for r in full if r["kt"] == 112][0]
    B, names = rec.get("B"), rec.get("inputs")
    cruise_auth = []
    if B:
        d2r = math.pi / 180
        for j, nm in enumerate(names):
            col = [B[i][j] * d2r for i in range(12)]
            cruise_auth.append({"input": nm, "per_deg": {
                "u_dot": col[0], "w_dot": col[2], "p_dot_deg": math.degrees(col[3]),
                "q_dot_deg": math.degrees(col[4]), "r_dot_deg": math.degrees(col[5])}})
    out["authority_cruise"] = cruise_auth
    # hover at MTOW and the full-load CG: min-norm split, then per-rotor slopes
    hs = wb.hover_split(res.mass_kg, res.cg_m[0])
    st_x = hs["stations_x"]
    T_of = {round(x, 3): tq for x, tq in zip(st_x, hs["thrust_per_rotor_n"])}
    Treq = np.array([T_of[round(hx, 3)] for hx in rs.hubs_vsp[:, 0]])
    tilt_h = np.full(rs.n, math.pi / 2)
    om_h = np.full(rs.n, float(rs.omega_by_speed(0.0)))
    rho0 = 1.225
    th_h = rs.collective_for_thrust(Treq, np.zeros((rs.n, 3)), np.zeros(3), om_h, tilt_h, rho0)
    oh = rs.loads(np.zeros((rs.n, 3)), np.zeros(3), om_h, th_h, tilt_h, rho0, iters=40, warm=False)
    hov = []
    dth = math.radians(0.25)
    for i, nm in enumerate(rs.names):
        tp, tm = th_h.copy(), th_h.copy()
        tp[i] += dth
        tm[i] -= dth
        a_ = rs.loads(np.zeros((rs.n, 3)), np.zeros(3), om_h, tp, tilt_h, rho0, iters=40, warm=False)
        b_ = rs.loads(np.zeros((rs.n, 3)), np.zeros(3), om_h, tm, tilt_h, rho0, iters=40, warm=False)
        dF = (a_["F"] - b_["F"]).sum(axis=0) / (2 * math.degrees(dth))
        dM = ((a_["M"] + np.cross(m.arm, a_["F"])) - (b_["M"] + np.cross(m.arm, b_["F"]))
              ).sum(axis=0) / (2 * math.degrees(dth))
        hov.append({"input": "collective " + nm, "thrust_n": float(oh["T"][i]),
                    "collective_deg": math.degrees(th_h[i]),
                    "power_kw": float(oh["P"][i] / 1e3),
                    "per_deg": {"Fz_up_n": float(-dF[2]), "L_nm": float(dM[0]),
                                "M_nm": float(dM[1]), "N_nm": float(dM[2])}})
    W = res.mass_kg * G
    Pid = W * math.sqrt(W / (2 * rho0 * rs.n * A))
    out["hover"] = {"mass_kg": res.mass_kg, "rho": rho0, "per_rotor": hov,
                    "power_total_kw": float(oh["P"].sum() / 1e3),
                    "figure_of_merit": float(Pid / oh["P"].sum()),
                    "note": "Rotor-only (no airframe download), tilt 90°, min-norm "
                            "thrust split at the full-load CG. Per-degree slopes are the "
                            "hover control-effectiveness matrix an allocator inverts."}
    # spin sensitivity
    from ramsim.vehicle.rotor import RotorSet
    kw = res.sixdof_kwargs(rotors=False)
    m_rev = SixDOF(t, rotors=RotorSet(rs.blade, rs.names, rs.hubs_vsp, -rs.spin,
                                      rs.up_per_cl), **kw)
    tr_rev = m_rev.trim(112 * KT, 1524.0)
    md_rev = m_rev.modes(m_rev.linearize(tr_rev)[0], tr_rev.state.V)
    ri_rev = m_rev.rotor_increments(tr_rev)
    out["spin_reversed"] = {
        "modes": {k: {"re": v["eigenvalue"].real, "im": v["eigenvalue"].imag,
                      "zeta": v["zeta"], "wn": v["wn_rad_s"]} for k, v in md_rev["named"].items()},
        "Cn_p": ri_rev["Cn_p"], "Cl_r": ri_rev["Cl_r"],
        "note": "Same aircraft with every rotor turning the other way (top blade "
                "inboard). Cn_p and Cl_r change sign; compare the lateral modes."}
    return out


def transition_block(m):
    """Conversion corridor, least-power schedule, and the hover trim."""
    from ramsim.vehicle.transition import corridor
    g = corridor(m)
    trh = m.trim(0.0, 0.0, tilt=math.pi / 2, pitch="rotors")
    W = m.m * G
    r = trh.rotor
    g["hover"] = {"converged": trh.converged, "theta_deg": math.degrees(trh.state.theta),
                  "fa_collective_deg": r["fa_collective_deg"],
                  "collective_deg": r["collective_deg"], "thrust_n": r["thrust_n"],
                  "power_kw": r["power_total_w"] / 1e3,
                  "download_n": r["slip_F"][2], "download_frac": r["slip_F"][2] / W,
                  "names": list(m.rotors.names)}
    # power along the least-power schedule against the calibrated point mass
    try:
        from ramsim.vehicle import build_joby
        pm_ = build_joby("current")
        g["power_compare"] = {
            "on": g["min_power_schedule"],
            "pm": {str(kt): pm_.evaluate(0.0, kt * KT, 0, 0, 0, 0.8)["p_shaft"] / 1e3
                   for kt in g["speeds_kt"]}}
        # the same schedule (tilt, rpm) with the slipstream on the airframe off:
        # how much of the gap is the slipstream model
        from ramsim.vehicle.assemble import assemble as _asm
        m_off = _asm(m.mass_result.loading if hasattr(m, "mass_result") else None,
                     slipstream=False)
        off = []
        for q in g["min_power_schedule"]:
            kw = dict(tilt=math.radians(q["tilt_deg"]), omega=q.get("omega"))
            if q["kt"] < 60:
                kw["pitch"] = "rotors"
            try:
                t_ = m_off.trim(q["kt"] * KT, 0.0, **kw)
                if t_.converged:
                    off.append({"kt": q["kt"], "power_kw": t_.rotor["power_total_w"] / 1e3})
            except Exception:                                    # noqa: BLE001
                pass
        g["power_compare"]["off_same_schedule"] = off
    except Exception:                                            # noqa: BLE001
        pass
    # the point-mass model's own tilt schedule, for comparison
    try:
        from ramsim.vehicle import build_joby
        from ramsim.vehicle import dynamics as dyn
        pm = build_joby("current")
        g["point_mass_tilt"] = [[kt, math.degrees(dyn.trim_solve(pm.ac, pm.env, 0.0, kt * KT,
                                                                 0.0, 0.0, 0.0)["tilt"])]
                                for kt in g["speeds_kt"] if kt > 0]
    except Exception:                                            # noqa: BLE001
        g["point_mass_tilt"] = None
    return g


def slipstream_check():
    """The slipstream model against VSPAERO actuator disks, if run."""
    from ramsim.vehicle.aero import disk_check as dc
    from ramsim.vehicle import slipstream as ssm
    if not os.path.exists(dc.RESULTS):
        return None
    with open(dc.RESULTS) as fh:
        res = json.load(fh)
    rep = dc.vsp_comparison(res, k_aug=tuple(ssm.K_AUG))
    fit = dc.vsp_comparison(res)["axial_k_fit"]
    rep["k_aug_used"] = list(ssm.K_AUG)
    rep["k_fit_vsp_axial"] = fit
    rep["cases"] = {k: {kk: v["case"][kk] for kk in ("tilt_deg", "V_mps", "thrust_per_rotor_n",
                                                     "CT_vsp", "CP_vsp", "label")}
                    for k, v in res.items()}
    return rep


def batch_block(m, tr):
    """Parity of the batched 6DoF against the scalar one, and throughput."""
    import time
    import numpy as np
    from ramsim.vehicle.batch import BatchSixDOF
    from ramsim.vehicle.sixdof import State as S_, Controls as C_
    out = {}
    bb = BatchSixDOF(m, "bet")
    bm = BatchSixDOF(m, "map")
    X, U = BatchSixDOF.from_trim(tr, 8, m.aero.channels, m.rotors.n)
    rng = np.random.default_rng(3)
    X = X + rng.normal(0, 1, X.shape) * np.array([2, 1, 1, .05, .05, .05, .05, .03, .1, 0, 0, 0])
    Db = bb.derivative(X, U, rho=m.rho)
    Dm = bm.derivative(X, U, rho=m.rho)
    errs = []
    for i in range(8):
        c = C_(deltas={k: float(v[i]) for k, v in U["deltas"].items()},
               collective=list(U["collective"][i]), tilt=list(U["tilt"][i]))
        ds = np.array(m.derivative(S_.from_vec(list(X[i])), c))
        errs.append(float(np.max(np.abs(Db[i] - ds) / (np.abs(ds) + 1e-3))))
    out["parity_bet_max_rel"] = max(errs)
    out["map_vs_bet_abs"] = {"accel_mps2": float(np.max(np.abs(Dm[:, :3] - Db[:, :3]))),
                             "ang_accel_rps2": float(np.max(np.abs(Dm[:, 3:6] - Db[:, 3:6])))}
    timing = []
    bt = BatchSixDOF(m, "map", slipstream="transition_only")
    for mode, bx in (("full", bm), ("transition_only", bt)):
        for n in (1, 10, 100, 1000):
            Xn, Un = BatchSixDOF.from_trim(tr, n, m.aero.channels, m.rotors.n)
            Xn[:, 11] = -1524.0
            reps = max(1, int(20 / n ** 0.5))
            bx.derivative(Xn, Un, rho=m.rho)
            t0 = time.perf_counter()
            for _ in range(reps):
                bx.derivative(Xn, Un, rho=m.rho)
            dt_eval = (time.perf_counter() - t0) / reps
            timing.append({"mode": mode, "n": n, "eval_ms": dt_eval * 1e3,
                           "aircraft_seconds_per_s_at_50hz": n * 0.02 / (4 * dt_eval)})
    t0 = time.perf_counter()
    Db1, _ = bb.derivative(X[:1], {k: (v[:1] if not isinstance(v, dict) else {kk: vv[:1] for kk, vv in v.items()}) for k, v in U.items()}, rho=m.rho), None
    out["bet_eval_ms_per_aircraft"] = (time.perf_counter() - t0) * 1e3
    out["timing_map"] = timing
    return out


def indi_primer(m):
    """What the inner loop sees and does, at three real states: hover, mid-
    conversion (taken from the closed-loop acceleration at ~50 kt) and cruise.

    G: effect of each of the 15 effectors on the five tracked quantities,
    per degree. B: how the allocator splits a unit request on each tracked
    quantity across the effectors (degrees per unit), i.e. the weighted
    pseudo-inverse it actually uses at that state. Plus one worked INDI step.
    """
    import numpy as np
    from ramsim.vehicle.control import ClosedLoop
    nr = m.rotors.n
    lab = ["front R", "front L", "wingtip R", "wingtip L", "tail R", "tail L"]
    eff = ([{"name": "collective " + n, "group": "collective"} for n in lab]
           + [{"name": "tilt " + n, "group": "tilt"} for n in lab]
           + [{"name": "ruddervator " + c, "group": "surface"} for c in ("pitch", "roll", "yaw")])
    rows = [{"key": "fx", "name": "forward force", "unit": "m/s²"},
            {"key": "fz", "name": "down force", "unit": "m/s²"},
            {"key": "pd", "name": "roll accel.", "unit": "rad/s²"},
            {"key": "qd", "name": "pitch accel.", "unit": "rad/s²"},
            {"key": "rd", "name": "yaw accel.", "unit": "rad/s²"}]
    states = {}
    # hover and cruise from trim; conversion from the closed loop itself
    hov = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous")
    cru = ClosedLoop(m, n=1, start="cruise", pilot_mode="autonomous", alt_m=460.0)
    conv = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous")
    conv.pilot.issue(0.0, 0, "speed", 112.0)
    conv.pilot.issue(0.0, 0, "alt", 150.0)
    for _ in range(120):
        conv.run(1.0, record=1.0)
        if np.linalg.norm(conv.X[0, :3]) >= 50 * KT:
            break
    D = math.pi / 180
    for key, cl in (("hover", hov), ("conversion", conv), ("cruise", cru)):
        ctl = cl.ctl
        G = ctl.effectiveness(cl.X, cl.u)[0]                       # per rad
        V = float(np.linalg.norm(cl.X[0, :3]))
        Vv = np.array([V])
        B = np.zeros((15, 5))
        for k in range(5):
            e = np.zeros((1, 5)); e[0, k] = 1.0
            B[:, k] = ctl.allocate(e, cl.u, cl.u, np.ones((1, 5)), V=Vv)[0]
        W = np.tile(ctl.W, 1).astype(float)
        sp = min(max((V - 35.0) / 15.0, 0.0), 1.0)
        W[nr:2 * nr] *= 1 + 5 * sp
        W[:nr] *= 1 + 3 * min(max((V - 45.0) / 10.0, 0.0), 1.0)
        states[key] = {"V_kt": V / KT, "tilt_deg": float(np.degrees(cl.u[0, nr:2 * nr].mean())),
                       "G_per_deg": (G * D).round(5).tolist(),
                       "B_deg_per_unit": (B / D).round(4).tolist(),
                       "cost": W.round(3).tolist()}
    # one worked step: hover, ask for 0.2 rad/s^2 of yaw acceleration
    G = np.array(states["hover"]["G_per_deg"])
    Bh = np.array(states["hover"]["B_deg_per_unit"])
    want = np.array([0, 0, 0, 0, 0.2])
    du = Bh @ want
    return {"effectors": eff, "rows": rows, "states": states,
            "example": {"state": "hover", "request": want.tolist(), "du_deg": du.round(3).tolist(),
                        "achieved": (G @ du).round(4).tolist()}}


def control_block(m):
    """Closed-loop scenarios on the batched 6DoF (ramsim.vehicle.control),
    and the energy comparison with the calibrated point-mass model along the
    same trajectories."""
    import numpy as np
    from ramsim.vehicle import build_joby
    from ramsim.vehicle.control import ClosedLoop
    pm = build_joby("current")
    out = {}

    def ts(h, keys, i=0):
        return {k: [round(float(x), 3) for x in h[k][:, i]] if h[k].ndim == 2 else
                [round(float(x), 3) for x in h[k]] for k in keys}

    def pm_power(h):
        t, V, alt = h["t"], h["V"][:, 0], h["h"][:, 0]
        hd, Vd = np.gradient(alt, t), np.gradient(V, t)
        return np.array([pm.evaluate(max(hi, 0.0), Vi,
                                     math.asin(max(-1, min(1, hdi / Vi))) if Vi > 1 else 0.0,
                                     ai, hdi if Vi <= 1 else 0.0, 0.8)["p_shaft"] / 1e3
                         for Vi, hdi, ai, hi in zip(V, hd, Vd, alt)])
    # ---- transitions ----
    tr = {}
    for lab, start, alt0, cmds, T in (
            ("accel", "hover", 0.0, (("speed", 112.0), ("alt", 460.0)), 170.0),
            ("decel", "cruise", 460.0, (("speed", 0.0), ("alt", 15.0)), 180.0)):
        cl = ClosedLoop(m, n=1, start=start, pilot_mode="autonomous", alt_m=alt0)
        ev = [(2.0, lambda c, cmds=cmds: [c.pilot.issue(2.0, 0, k, v) for k, v in cmds])]
        h = cl.run(T, events=ev, record=1.0)
        rec = ts(h, ("t", "V", "h", "theta", "alpha", "tilt", "tilt_ff", "coll", "pitch_s",
                     "P_kW", "T_max"))
        rec["P_pm_kW"] = [round(float(x), 2) for x in pm_power(h)]
        tr[lab] = rec
    out["transitions"] = tr
    # mission energy by superposition: accel (until at 112 kt and 460 m) +
    # cruise + decel (until in the 15 m hover) + 60 s hover
    def done(rec, V, h):
        t, Va, ha = np.array(rec["t"]), np.array(rec["V"]), np.array(rec["h"])
        ok = (np.abs(Va - V) < 0.5) & (np.abs(ha - h) < 2.0)
        return float(t[np.argmax(ok)]) if ok.any() else float(t[-1])
    def seg(rec, t1):
        t = np.array(rec["t"]); s_ = t <= t1
        P6 = np.maximum(np.array(rec["P_kW"])[s_], 0.0)
        Pp = np.array(rec["P_pm_kW"])[s_]
        return (np.trapezoid(P6, t[s_]) / 3600, np.trapezoid(Pp, t[s_]) / 3600,
                np.trapezoid(np.array(rec["V"])[s_], t[s_]))
    t_acc, t_dec = done(tr["accel"], 112 * KT, 460.0), done(tr["decel"], 0.0, 15.0)
    A, D = seg(tr["accel"], t_acc), seg(tr["decel"], t_dec)
    trc = m.trim(112 * KT, 460.0)
    cr6 = trc.rotor["power_total_w"] / 1e3
    crpm = pm.evaluate(460.0, 112 * KT, 0, 0, 0, 0.8)["p_shaft"] / 1e3
    hv6 = m.trim(0.0, 0.0, tilt=math.pi / 2, pitch="rotors").rotor["power_total_w"] / 1e3
    hvpm = pm.evaluate(0.0, 0.0, 0, 0, 0, 0.8)["p_shaft"] / 1e3
    rows = []
    for km in (25, 50, 100, 150):
        tc = max(km * 1e3 - A[2] - D[2], 0.0) / (112 * KT)
        e6 = A[0] + D[0] + cr6 * tc / 3600 + hv6 * 60 / 3600
        ep = A[1] + D[1] + crpm * tc / 3600 + hvpm * 60 / 3600
        rows.append({"km": km, "E6_kwh": e6, "Epm_kwh": ep, "ratio": e6 / ep,
                     "trans6": A[0] + D[0], "transpm": A[1] + D[1],
                     "cruise6": cr6 * tc / 3600, "cruisepm": crpm * tc / 3600,
                     "hover6": hv6 / 60, "hoverpm": hvpm / 60})
    out["mission"] = {"rows": rows, "t_accel_s": t_acc, "t_decel_s": t_dec, "cruise_kw": [cr6, crpm], "hover_kw": [hv6, hvpm],
                      "note": "Same trajectory for both models: the point mass is evaluated "
                              "at the 6DoF's own speed, climb angle and acceleration. Negative "
                              "6DoF power (windmilling) counted as zero: no regeneration."}
    # ---- hover yaw ----
    yaw = []
    for kt_w in (0, 15, 25):
        for yt in (True, False):
            cl = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous", yaw_tilt=yt,
                            wind=[0.0, -kt_w * KT, 0.0])
            h = cl.run(30.0, events=[(5.0, lambda c: c.pilot.issue(5.0, 0, "heading", 90.0))],
                       record=0.2)
            psi, t = h["psi"][:, 0], h["t"]
            t90 = float(t[np.argmax(psi >= 81)] - 5.0) if (psi >= 81).any() else None
            yaw.append({"wind_kt": kt_w, "diff_tilt": yt, "t90_s": t90,
                        "max_dtilt_deg": float(np.abs(h["tilt_diff"]).max()),
                        "P_max_kw": float(h["P_kW"].max()), "T_max_n": float(h["T_max"].max()),
                        "hold_err_deg": float(np.abs(psi[t < 5.0]).max()),
                        "max_roll_deg": float(np.abs(h["phi"][:, 0]).max()),
                        "max_dh_m": float(np.abs(h["h"][:, 0]).max()),
                        "final_psi_deg": float(psi[-1])})
    out["hover_yaw"] = yaw
    # ---- advisory response: human vs autonomous ----
    adv = {}
    for mode in ("human", "autonomous"):
        cl = ClosedLoop(m, n=8 if mode == "human" else 1, start="cruise", pilot_mode=mode,
                        alt_m=460.0, seed=7)
        n_ = cl.n
        ev = [(5.0, lambda c, n_=n_: (c.pilot.issue(5.0, list(range(n_)), "heading", 30.0),
                                     c.pilot.issue(5.0, list(range(n_)), "alt", 560.0)))]
        h = cl.run(70.0, events=ev, record=0.5)
        t = h["t"]
        reach = []
        alt_set = {l["i"]: l["set"] for l in cl.pilot.log if l["kind"] == "alt"}
        for i in range(n_):
            psi, alt = h["psi"][:, i], h["h"][:, i]
            reach.append({"heading_start_s": float(t[np.argmax(psi >= 1.0)] - 5.0),
                          "heading_90_s": float(t[np.argmax(psi >= 27.0)] - 5.0),
                          "alt_90_s": float(t[np.argmax(alt >= 460.0 + 0.9 * (alt_set[i] - 460.0))] - 5.0)
                          if (alt >= 460.0 + 0.9 * (alt_set[i] - 460.0)).any() else None,
                          "max_bank_deg": float(np.abs(h["phi"][:, i]).max())})
        adv[mode] = {"aircraft": reach, "t": [float(x) for x in t],
                     "psi": [[round(float(x), 2) for x in h["psi"][:, i]] for i in range(n_)],
                     "h": [[round(float(x), 2) for x in h["h"][:, i]] for i in range(n_)],
                     "log": cl.pilot.log}
    out["advisory"] = adv
    out["pilot_model"] = {"median_first_s": 5.0, "median_next_s": 2.5, "sigma_ln": 0.4,
                          "a_vert_g": [0.25, 0.35], "quantum": {"heading_deg": 5, "speed_kt": 5,
                                                                "alt_ft": 100},
                          "basis": "ICAO Annex 10 Vol IV ACAS II standard pilot model "
                                   "(5 s / 2.5 s, 0.25 g / 0.35 g), used for every advisory"}
    return out


def silhouettes(manifest, key="jobys4evtol", n_bins=48):
    """Top (x, y) and side (x, z) outlines of every non-rotor component, in
    the OpenVSP frame (x aft, y right, z up), from the exported OBJ meshes.
    Each outline is the min/max envelope of the vertices in bins along the
    component's natural axis -- x for bodies, span for planforms -- which is
    exact for slender bodies and straight-edged surfaces and small enough to
    ship."""
    import numpy as np
    d = os.path.join(MESH_DIR, key)
    out = {}
    for c in manifest["components"]:
        if c.get("role") == "rotor":
            continue
        path = os.path.join(d, c["obj"])
        if not os.path.exists(path):
            continue
        V = []
        with open(path) as fh:
            for line in fh:
                if line.startswith("v "):
                    X, Y, Z = (float(v) for v in line.split()[1:4])
                    V.append((Z, X, Y))              # viewer -> vsp
        P = np.array(V)
        if len(P) < 3:
            continue

        def env(ax, ay):
            a, v = P[:, ax], P[:, ay]
            edges = np.linspace(a.min(), a.max(), n_bins + 1)
            idx = np.clip(np.digitize(a, edges) - 1, 0, n_bins - 1)
            up, lo = [], []
            for k in range(n_bins):
                sel = idx == k
                if not sel.any():
                    continue
                am = float(a[sel].mean())
                up.append((am, float(v[sel].max())))
                lo.append((am, float(v[sel].min())))
            # ensure the ends close at the extreme stations
            pts = up + lo[::-1]
            return pts
        lifting = c.get("role") == "lifting"
        top = env(1, 0) if lifting else env(0, 1)       # lifting: bins along y
        # a lifting surface seen from the side is a thin, convex-ish sliver
        # (the V-tail's two panels overlap in projection); binning follows
        # the mesh's chordwise jaggedness, so take the convex hull instead
        side = _hull(P[:, [0, 2]]) if lifting else env(0, 2)
        # store as [x, y] / [x, z] whatever the binning axis
        if lifting:
            top = [(x, y) for (y, x) in top]
        rec = {"role": c.get("role"),
               "top": [[round(x, 3), round(y, 3)] for x, y in top],
               "side": [[round(x, 3), round(z, 3)] for x, z in side]}
        if c["name"] == (manifest.get("wing") or "WingGeom"):
            a, xs = P[:, 1], P[:, 0]
            edges = np.linspace(0.0, a.max(), 25)
            ch = []
            for k in range(24):
                sel = (a >= edges[k]) & (a < edges[k + 1])
                if sel.any():
                    ch.append([float(0.5 * (edges[k] + edges[k + 1])),
                               float(xs[sel].min()), float(xs[sel].max())])
            rec["chord_by_y"] = ch
        out[c["name"]] = rec
    return out


def _hull(pts):
    """2-D convex hull, Andrew's monotone chain."""
    P = sorted(set((round(float(x), 4), round(float(y), 4)) for x, y in pts))
    if len(P) < 3:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p_ in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p_) <= 0:
            lo.pop()
        lo.append(p_)
    for p_ in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p_) <= 0:
            up.pop()
        up.append(p_)
    return lo[:-1] + up[:-1]


def _mac_y(sil, L):
    """Spanwise station of the MAC, from the wing's chord distribution:
    y_mac = integral(c y dy) / integral(c dy) over the semi-span."""
    w = sil.get("WingGeom") or {}
    ch = w.get("chord_by_y")
    if not ch:
        return None
    num = sum((r_[2] - r_[1]) * r_[0] for r_ in ch)
    den = sum((r_[2] - r_[1]) for r_ in ch)
    return num / den if den else None


def eom_block(m, tr, rec):
    """The linearised equations at 112 kt, full load, for the Primer:
    A (power on and off), B, the state and input names, and the trim."""
    st = tr.state
    return {"states": ["u", "v", "w", "p", "q", "r", "φ", "θ", "ψ", "x", "y", "z"],
            "units": ["m/s"] * 3 + ["rad/s"] * 3 + ["rad"] * 3 + ["m"] * 3,
            "A": rec.get("A"), "A_off": rec.get("A_off"), "B": rec.get("B"),
            "inputs": rec.get("inputs"),
            "trim": {"u": st.u, "w": st.w, "theta_deg": math.degrees(st.theta),
                     "alpha_deg": tr.alpha_deg, "V": st.V,
                     "delta_deg": {k: math.degrees(v) for k, v in tr.controls.deltas.items()},
                     "collective_deg": tr.rotor.get("collective_deg")},
            "mass": {"m": m.m, "Ixx": m.Ixx, "Iyy": m.Iyy, "Izz": m.Izz, "Ixz": m.Ixz},
            "lon_idx": [0, 2, 4, 7], "lat_idx": [1, 3, 5, 6]}


def rigging_info(t):
    """What prepare_vsp did to the geometry before the sweep, if recorded,
    plus the before/after numbers that motivated it."""
    try:
        from ramsim.vehicle.aero.prepare_vsp import DEFAULT_RIGGING, DEFAULT_LAYOUT
    except Exception:                                            # noqa: BLE001
        return None
    key = os.path.splitext(os.path.basename(t.path or ""))[0]
    return {"rigging": [{"geom": r.geom, "root_deg": r.root_deg,
                         "washout_deg": r.washout_deg, "why": r.why}
                        for r in DEFAULT_RIGGING.get(key, ())],
            "surfaces": [{"geom": c.geom, "name": c.name, "eta": [c.eta_start, c.eta_end],
                          "chord_frac": c.chord_frac} for c in DEFAULT_LAYOUT.get(key, ())],
            "before": {"cm_at_cl0": -0.19, "trim_delta_112kt_full": -23.3,
                       "ld_trimmed_vs_cal_pct": 28, "vtail_root_twist_deg": 10.72,
                       "wing_root_twist_deg": 5.57,
                       "note": "the unrigged table, 2026-11-10 report"}}



# ----------------------------------------------------------------------------
_FAMILY = {"pitch": "pitch-heave", "heave": "pitch-heave", "roll": "lateral",
           "yaw": "lateral", "sideslip": "lateral", "height": "height", "integrator": "height",
           "speed": "speed", "heading": "heading"}


def _family(md):
    top = md["in"][0][0]
    return _FAMILY.get(top)


def stability_block(m, n_mc=20, n_design=40):
    """Is the controlled aircraft stable, by how much, and what breaks it.
    Closed-loop linearisation over speed (stability.py), the same with a
    realistic sensor chain, a Dryden Monte Carlo, the design levers that
    matter, and the before/after of the fixes this study made."""
    import math as _m
    import numpy as np
    from ramsim.vehicle import stability as st
    from ramsim.vehicle.control import Sensors, ClosedLoop, Actuators, Controller
    pts = st.equilibria(m)
    sweep = []
    for c in pts:
        a = st.analyse(c, with_margins=True)
        fam = {}
        for md in a["modes"]:
            f = _family(md)
            if f is None or md["wn"] < 0.05 or md["wn"] > 8.0:
                continue
            if f not in fam or md["zeta"] < fam[f]["zeta"]:
                fam[f] = {"wn": md["wn"], "zeta": md["zeta"], "in": md["in"]}
        # the same point behind the typical sensor chain: extra delay it takes
        typ = st.with_sensors(c, Sensors.typical(1, noise=False))
        r_typ, _ = st.rho_max(typ)
        d_typ = None
        for d in np.arange(0.02, 0.42, 0.02):
            s2 = Sensors(1, delay=0.02 + float(d), f_cut=25.0, derived=True, sync=True)
            r2, _ = st.rho_max(st.with_sensors(c, s2))
            if r2 > 1 + 1e-6:
                d_typ = float(d)
                break
        r_un, _ = st.rho_max(st.with_sensors(c, Sensors.typical(1, noise=False, sync=False)))
        sweep.append({"kt": a["kt"], "V": a["V"], "rho": a["rho"], "tilt_deg": a["tilt_deg"],
                      "theta_deg": a["theta_deg"], "residual": a["residual"],
                      "gain_up": a["margins"]["gain_up"], "gain_down": a["margins"]["gain_down"],
                      "delay_s": a["margins"]["delay_s"], "rho_typical": r_typ,
                      "delay_extra_typical_s": d_typ, "rho_unsync": r_un, "family": fam})
    turb = {}
    for sc, levels in (("hover", ("light", "moderate", "severe")),
                       ("cruise", ("light", "moderate", "severe")),
                       ("accel", (None, "moderate")), ("decel", (None, "moderate"))):
        turb[sc] = {}
        for lv in levels:
            r = st.turbulence(m, sc, lv, n=n_mc)
            turb[sc][lv or "calm"] = r["summary"]
    design = []
    for name, setup in (("as designed (tilt stop 95 deg, 7 kN per rotor)", None),
                        ("nacelle aft tilt to 100 deg", "tilt"),
                        ("rotor thrust limit 8 kN", "thrust")):
        a_init, c_init = Actuators.__init__, Controller.__init__
        try:
            if setup == "tilt":
                def a2(self, *a, **k):
                    a_init(self, *a, **k)
                    self.hi[6:12] = _m.radians(100.0)
                Actuators.__init__ = a2
            elif setup == "thrust":
                def c2(self, *a, **k):
                    c_init(self, *a, **k)
                    self.T_max = 8000.0
                Controller.__init__ = c2
            r = st.turbulence(m, "hover", "severe", n=n_design, seed=100)
        finally:
            Actuators.__init__, Controller.__init__ = a_init, c_init
        sm = r["summary"]
        design.append({"name": name, "n": sm["n"], "departures": sm["departures"],
                       "h_err_p95": sm["h_err_max"]["p95"], "h_err_max": sm["h_err_max"]["max"],
                       "theta_max": sm["theta_max"]["max"], "phi_max": sm["phi_max"]["max"]})
    # before / after: the climbing conversion with the study's fixes off and on
    ba = {}
    for tag, on in (("before", False), ("after", True)):
        cl = ClosedLoop(m, n=1, start="hover", pilot_mode="autonomous")
        c = cl.ctl
        c.governor = c.gamma_ff = c.surf_pref_zero = c.resolve_surfaces = on
        h = cl.run(170.0, events=[(2.0, lambda q: (q.pilot.issue(2.0, 0, "speed", 112.0),
                                                  q.pilot.issue(2.0, 0, "alt", 460.0)))],
                   record=1.0)
        V, hh = h["V"][:, 0], h["h"][:, 0]
        dip = float(np.where(V < 50, np.maximum.accumulate(hh) - hh, 0).max())
        ba[tag] = {"t": h["t"].tolist(), "V": V.tolist(), "h": hh.tolist(),
                   "theta": h["theta"][:, 0].tolist(), "alpha": h["alpha"][:, 0].tolist(),
                   "P_kW": h["P_kW"][:, 0].tolist(), "f_rpm": h["f_rpm"][:, 0].tolist(),
                   "dip_m": dip, "theta_min": float(h["theta"][:, 0].min()),
                   "E_kWh": float(h["P_kW"][:, 0].sum() / 3600.0)}
    return {"sweep": sweep, "turb": turb, "design": design, "climb": ba,
            "sensors": {"delay_s": 0.02, "f_cut": 25.0, "noise": Sensors.NOISE},
            "intensity_W20_kt": {"light": 15, "moderate": 30, "severe": 45},
            "alpha_stall_deg": float(np.degrees(m.aero.alpha_stall))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("key", nargs="?", default="jobys4evtol")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-calibrated", action="store_true",
                    help="skip the comparison with build_joby")
    a = ap.parse_args(argv)
    with open(os.path.join(MESH_DIR, a.key, "manifest.json")) as fh:
        manifest = json.load(fh)
    cal = None
    if not a.no_calibrated:
        from ramsim.vehicle.build import build_joby
        cal = build_joby("current")
    rep = build_report(a.key, manifest, cal)
    out = a.out or os.path.join(ROOT, "build", "report", a.key + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rep, fh, separators=(",", ":"))
    for c in rep["checks"]:
        print("%-5s %-45s %10s  %s" % (c["grade"].upper(), c["name"][:45],
                                       c["value"], c["ref"]))
    print("wrote", out, "%.0f kB" % (os.path.getsize(out) / 1024))


if __name__ == "__main__":
    main()
