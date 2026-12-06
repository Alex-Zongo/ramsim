"""
TableAero -- read a swept aero table and answer aerodynamic questions from it.

    from ramsim.vehicle.aero.table import TableAero
    aero = TableAero.load("jobys4evtol")
    c = aero.coeffs(alpha=math.radians(4.0), beta=0.0)
    d = aero.derivatives(alpha=math.radians(4.0))

This is the bridge between the offline OpenVSP sweep (sweep.py, which needs
OpenVSP) and everything that consumes aerodynamics (the 6DoF model, control
design, trajectory work), which must not. Nothing here imports OpenVSP; it
reads one JSON file.

THE DRAG COMBINATION RULE, WHICH THIS CLASS EXISTS TO ENFORCE

The sweep produces drag from two solvers, and they overlap:

  * the vortex lattice gives CDi (induced) AND its own viscous estimate CDo,
    for the LIFTING SURFACES only;
  * ParasiteDrag gives CD0 by wetted-area buildup for the WHOLE AIRCRAFT,
    which includes those same lifting surfaces.

Adding `CDtot + CD0` therefore counts the wing and tail viscous drag twice.
On the Joby table at alpha = 2 that gives CD = 0.0637 and L/D = 10.3, against
0.0481 and 13.6 done correctly -- a 24% error that looks entirely plausible.

So: **CD = CDi (lattice) + CD0 (ParasiteDrag, whole aircraft)**. The lattice's
CDo is discarded. It is reachable as `cdo_lattice` for comparison, never in
the total.

VALIDATION

Combined that way, this table agrees with `build_joby("current")` -- an
independently calibrated empirical model -- to better than 2% between 100 and
130 kt, matched at equal CL:

    kt    L/D calibrated   L/D from table
    100       12.70            12.42
    112       13.52            13.45
    130       13.64            13.90

The ends diverge for known reasons: 90 kt is inside the transition, where the
calibrated model blends in VTOL drag this table knows nothing about, and
150 kt is off the table's Mach 0.17 condition.

THREE MODELLING CHOICES MADE HERE (2026-11-10), each switchable

  smooth=True   CL, CDi, CDo and Cm are least-squares CUBICS in alpha over
                the swept range, not piecewise-linear. The lattice's points
                carry wake-relaxation scatter of ~0.005 in Cm; piecewise-linear
                interpolation turned that into slope jumps of x10 between 2-deg
                cells, which the linearisation then read as a short-period
                frequency that jumped with speed. The fit residual is kept in
                `fit_rms` so the smoothing is visible, not silent.
  controls      Each control's increment is c1*delta + c2*delta^2, fitted per
                coefficient through the swept deflections (5/10/20 deg, both
                signs). Drag is the reason: it is close to quadratic, and the
                old linear +/-5 deg slope, extrapolated to a -23 deg trim,
                SUBTRACTED 0.02-0.03 from CD. Deflections beyond the largest
                swept one raise (or clamp, if asked).
  bodies=True   The lattice excludes the bodies, so their destabilising
                moments are added back: slender-body (Munk) theory with Lamb's
                apparent-mass factor k2-k1 for each body's fineness ratio,
                dCm/dalpha = 2(k2-k1)Vol/(S c) and dCn/dbeta = -2(k2-k1)Vol/(S b)
                per rad. On the Joby geometry this moves the neutral point
                ~0.17 MAC forward. Raymer's empirical fuselage yaw term,
                -1.3 Vol/(S b) (D/W), is carried beside it as a cross-check.
                Propeller normal force (large rotors ahead of the CG are
                destabilising in pitch and yaw) is NOT included.
  drag_allowances=True
                Two increments for what neither solver sees, each from a
                source independent of the calibrated point-mass model:
                (a) parasite: the wetted-area buildup omits rotors in cruise,
                hubs, spinners, gear, interference and excrescences, so
                CD0 is raised to NASA NDARC's D/q for the six-tiltrotor
                (4.75 ft^2 at 3010 kg) scaled by (mass/3010)^(2/3);
                (b) induced: the lattice has no fuselage or nacelles in the
                span loading and finds e = 0.91; CDi is scaled by
                e_lattice / e_Raymer, with Raymer's straight-wing estimate
                e = 1.78(1 - 0.045 AR^0.68) - 0.64 (Aircraft Design, eq.
                12.48). Off, the table is the raw solver output.
                Found 2026-11-10: once the tail was rigged, the RAW table
                gave L/D 16.7 at 112 kt against 13.5 for the calibrated
                model. The earlier 2% agreement had been a coincidence of
                the mis-rigged tail's extra induced drag.

WHAT THIS CLASS REFUSES TO DO

It does not extrapolate. Outside the swept alpha range, past stall, or away
from the tilt and Mach the sweep was run at, it raises. A quietly
extrapolated coefficient is indistinguishable from a real one and there is no
later point at which the error announces itself.

SIGN CONVENTION

Stability axes throughout: Cl roll, Cm pitch, Cn yaw, with Cl_beta < 0 and
Cn_beta > 0 meaning stable. The table carries this in
meta["sign_convention"]; this class checks it on load rather than trusting it.
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional

__all__ = ["TableAero", "AeroTableError", "Coefficients"]

HERE = os.path.dirname(os.path.abspath(__file__))
# <repo>/src/ramsim/vehicle/aero -> <repo>
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DEFAULT_DIR = os.path.join(ROOT, "build", "aero")


class AeroTableError(RuntimeError):
    """The table is missing, malformed, or is being asked something it
    cannot answer."""


def _lerp(xs, ys, x):
    """Linear interpolation on a sorted x. Callers check the range first."""
    if len(xs) == 1:
        return ys[0]
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    span = xs[hi] - xs[lo]
    f = 0.0 if span == 0 else (x - xs[lo]) / span
    return ys[lo] + f * (ys[hi] - ys[lo])


def _polyfit(xs, ys, deg):
    """Least-squares polynomial, coefficients lowest order first. Normal
    equations; the sizes here are ~10 points and degree <= 3."""
    n = deg + 1
    A = [[sum(x ** (i + j) for x in xs) for j in range(n)] for i in range(n)]
    b = [sum(y * x ** i for x, y in zip(xs, ys)) for i in range(n)]
    for i in range(n):                       # Gauss-Jordan, partial pivot
        piv = max(range(i, n), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(n):
            if r != i and A[i][i]:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * c for a, c in zip(A[r], A[i])]
                b[r] -= f * b[i]
    return [b[i] / A[i][i] for i in range(n)]


def _polyval(c, x):
    return sum(ci * x ** i for i, ci in enumerate(c))


def _polyder(c, x):
    return sum(i * ci * x ** (i - 1) for i, ci in enumerate(c) if i)


def _fit_through_origin(xs, ys):
    """y = c1 x + c2 x^2 by least squares (no constant: zero at x = 0)."""
    s11 = sum(x * x for x in xs)
    s12 = sum(x ** 3 for x in xs)
    s22 = sum(x ** 4 for x in xs)
    b1 = sum(x * y for x, y in zip(xs, ys))
    b2 = sum(x * x * y for x, y in zip(xs, ys))
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-30:
        return (b1 / s11 if s11 else 0.0), 0.0
    return (b1 * s22 - b2 * s12) / det, (s11 * b2 - s12 * b1) / det


def lamb_k(fineness: float) -> float:
    """Lamb's apparent-mass factor k2 - k1 for a prolate spheroid of this
    length/diameter ratio (0 for a sphere, -> 1 for a slender body)."""
    f = max(fineness, 1.0001)
    e = math.sqrt(1.0 - 1.0 / (f * f))
    L = math.log((1.0 + e) / (1.0 - e))
    a0 = 2.0 * (1.0 - e * e) / e ** 3 * (0.5 * L - e)
    b0 = 1.0 / (e * e) - (1.0 - e * e) / (2.0 * e ** 3) * L
    return b0 / (2.0 - b0) - a0 / (2.0 - a0)


def body_increments(data: dict, S: float, b: float, c: float) -> dict:
    """Munk slender-body pitch and yaw increments for every body in the
    table's `bodies` block. Returns per-rad Cm_alpha and Cn_beta (moment is
    a pure couple in potential flow, so it does not depend on the moment
    reference) and the per-body terms."""
    blk = data.get("bodies") or {}
    terms, cma, cnb = [], 0.0, 0.0
    for bd in blk.get("bodies") or []:
        v = bd.get("volume_m3")
        if not v:
            continue
        L = bd["x_m"][1] - bd["x_m"][0]
        W = bd["y_m"][1] - bd["y_m"][0]
        H = bd["z_m"][1] - bd["z_m"][0]
        d = math.sqrt(max(W * H, 1e-9))
        k = lamb_k(L / d)
        n = bd.get("copies", 1)
        dm = n * 2.0 * k * v / (S * c)
        dn = -n * 2.0 * k * v / (S * b)
        t = {"name": bd["name"], "copies": n, "volume_m3": v, "length_m": L,
             "fineness": L / d, "k2_k1": k, "Cm_alpha": dm, "Cn_beta": dn}
        if bd.get("type") == "Fuselage":
            t["Cn_beta_raymer"] = -1.3 * v / (S * b) * (H / W)
        terms.append(t)
        cma += dm
        cnb += dn
    return {"Cm_alpha": cma, "Cn_beta": cnb, "terms": terms,
            "present": bool(terms)}


class Coefficients(dict):
    """Force and moment coefficients, stability axes. A dict with names."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


class TableAero:
    """Aerodynamic coefficients interpolated from one swept table."""

    def __init__(self, data: dict, path: Optional[str] = None,
                 smooth: bool = True, bodies: bool = True,
                 drag_allowances: bool = True):
        self.data = data
        self.path = path
        meta = data.get("meta") or {}
        self.meta = meta

        sc = meta.get("sign_convention") or {}
        if set(sc.get("flipped") or []) != {"Cl", "Cn"}:
            raise AeroTableError(
                "this table does not declare the stability-axis sign "
                "convention (flipped Cl and Cn). Reading it as if it did "
                "would give the right magnitudes with the wrong signs on "
                "roll and yaw. Re-sweep with the current sweep.py.")

        g = meta.get("geometry") or {}
        to_m = g.get("to_metres")
        if not to_m:
            raise AeroTableError("table does not record a length conversion")
        self.S = g.get("area_m2") or (g["area"] * to_m ** 2)
        self.b = g.get("span_m") or (g["span"] * to_m)
        self.c = g.get("mac_m") or (g["mac"] * to_m)
        self.AR = g.get("AR")
        self.units_in_file = g.get("units")

        p = data.get("polar") or {}
        if not p.get("alpha"):
            raise AeroTableError("table has no polar")
        self._a = [math.radians(a) for a in p["alpha"]]
        self._p = p
        self.alpha_min, self.alpha_max = self._a[0], self._a[-1]

        self.CD0 = (data.get("parasite") or {}).get("CD0")
        if self.CD0 is None:
            raise AeroTableError(
                "table has no ParasiteDrag CD0, so total drag cannot be "
                "formed: the lattice only covers the lifting surfaces.")

        # Reference alphas for the derivative blocks.
        by = data.get("by_alpha") or {}
        self._da = sorted(float(k) for k in by)
        self._by = by
        self._dr = [math.radians(a) for a in self._da]

        self.mach = (meta.get("conditions") or {}).get("mach")
        self.moment_ref = meta.get("moment_reference") or {}

        m = data.get("mass") or {}
        self.mass_kg = m.get("mass")
        self.cg_m = m.get("CG_m")
        self.inertia_kg_m2 = m.get("I_kg_m2") or {}
        self.mass_caveat = m.get("caveat")

        self.channels = sorted((data.get("controls") or {}).get("groups") or {})

        # ---- smoothing ----
        self.smooth = smooth
        self._fit, self.fit_rms = {}, {}
        for k in ("CL", "CDi", "CDo", "Cm"):
            c3 = _polyfit(self._a, p[k], 3)
            self._fit[k] = c3
            self.fit_rms[k] = math.sqrt(sum((_polyval(c3, a) - y) ** 2
                                            for a, y in zip(self._a, p[k]))
                                        / len(p[k]))

        # ---- drag allowances ----
        pts = [(cl * cl, cdi) for cl, cdi in zip(p["CL"], p["CDi"]) if 0.3 < cl < 1.5]
        if len(pts) >= 3 and self.AR:
            mx = sum(x for x, _ in pts) / len(pts)
            my = sum(y for _, y in pts) / len(pts)
            kk = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
            self.e_lattice = 1.0 / (math.pi * self.AR * kk)
        else:
            self.e_lattice = None
        self.e_raymer = 1.78 * (1 - 0.045 * (self.AR or 9.0) ** 0.68) - 0.64
        m_ref = self.mass_kg or 2404.0
        dq_ref = 4.75 * 0.3048 ** 2 * (m_ref / 3010.0) ** (2.0 / 3.0)
        self.drag_allowances = drag_allowances
        if drag_allowances:
            self.k_induced = max(1.0, (self.e_lattice or self.e_raymer) / self.e_raymer)
            self.dCD0 = max(0.0, dq_ref / self.S - self.CD0)
        else:
            self.k_induced, self.dCD0 = 1.0, 0.0
        self.drag_basis = {"e_lattice": self.e_lattice, "e_raymer": self.e_raymer,
                           "k_induced": self.k_induced, "CD0_buildup": self.CD0,
                           "dCD0": self.dCD0, "Dq_ndarc_scaled_m2": dq_ref}

        # ---- bodies ----
        self.bodies = body_increments(data, self.S, self.b, self.c) if bodies \
            else {"Cm_alpha": 0.0, "Cn_beta": 0.0, "terms": [], "present": False}
        self._cma_body = self.bodies["Cm_alpha"]
        self._cnb_body = self.bodies["Cn_beta"]

        # ---- neutral point (about the 25% MAC reference) ----
        # Global least-squares slopes over the polar, bodies included. Same
        # definition as the sweep's, which is lattice-only.
        cla = p.get("CL_alpha_per_rad")
        cma = (p.get("Cm_alpha_per_rad") or 0.0) + self._cma_body
        self.CL_alpha_mean, self.Cm_alpha_mean = cla, cma
        self.np_aft_of_ref_mac = (-cma / cla) if cla else None
        self.np_aft_of_ref_mac_lattice = p.get("static_margin_MAC")

        # ---- controls: c1 delta + c2 delta^2 per coefficient, per block ----
        self.max_deflection = {}
        for blk in self._by.values():
            for name, g in (((blk.get("controls") or {}).get("groups")) or {}).items():
                cv = g.get("curve")
                if cv:
                    dr = [math.radians(x) for x in cv["delta_deg"]]
                    for q in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
                        c1, c2 = _fit_through_origin(dr, cv[q])
                        g["%s_q1" % q], g["%s_q2" % q] = c1, c2
                    self.max_deflection[name] = max(abs(x) for x in dr)
                else:
                    for q in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
                        g["%s_q1" % q] = g.get("%s_delta_per_rad" % q)
                        g["%s_q2" % q] = 0.0
                    dd = (blk.get("controls") or {}).get("deflect_deg") or 5.0
                    self.max_deflection.setdefault(name, math.radians(dd))

    # ---------------------------------------------------------------- load
    @classmethod
    def load(cls, key_or_path: str, directory: Optional[str] = None, **kw):
        p = key_or_path
        if not p.endswith(".json"):
            p = os.path.join(directory or DEFAULT_DIR, "%s.json" % p)
        if not os.path.exists(p):
            raise AeroTableError(
                "no aero table at %s. Build one with:\n"
                "  PYTHONPATH=src ~/.venvs/vsp/bin/python -m "
                "ramsim.vehicle.aero.sweep <model> --out %s" % (p, p))
        with open(p) as fh:
            return cls(json.load(fh), path=p, **kw)

    @staticmethod
    def available(directory: Optional[str] = None) -> list:
        d = directory or DEFAULT_DIR
        if not os.path.isdir(d):
            return []
        return sorted(f[:-5] for f in os.listdir(d)
                      if f.endswith(".json") and not f.startswith("_"))

    # ------------------------------------------------------------ guarding
    def _check_alpha(self, alpha: float, what: str = "coefficients"):
        if not (self.alpha_min - 1e-9 <= alpha <= self.alpha_max + 1e-9):
            raise AeroTableError(
                "alpha %.2f deg is outside the swept range %.1f..%.1f deg, "
                "so %s cannot be read from this table. It was not solved "
                "there, and a lattice has no stall model to extrapolate "
                "into. Widen the sweep or clamp before calling."
                % (math.degrees(alpha), math.degrees(self.alpha_min),
                   math.degrees(self.alpha_max), what))

    # -------------------------------------------------------- coefficients
    def coeffs(self, alpha: float, beta: float = 0.0,
               deltas: Optional[dict] = None, clamp: bool = False
               ) -> Coefficients:
        """Total coefficients at this angle of attack and sideslip, radians.

        `deltas` maps channel name -> deflection in RADIANS. Control effects
        are added from the derivatives at this alpha, so they are linear in
        deflection: see `control_nonlinearity` for where that is known to
        break down.
        """
        if clamp:
            alpha = min(max(alpha, self.alpha_min), self.alpha_max)
        self._check_alpha(alpha)
        p = self._p
        if self.smooth:
            cl = _polyval(self._fit["CL"], alpha)
            cdi = _polyval(self._fit["CDi"], alpha)
            cm = _polyval(self._fit["Cm"], alpha)
            cdo = _polyval(self._fit["CDo"], alpha)
        else:
            cl = _lerp(self._a, p["CL"], alpha)
            cdi = _lerp(self._a, p["CDi"], alpha)
            cm = _lerp(self._a, p["Cm"], alpha)
            cdo = _lerp(self._a, p["CDo"], alpha)
        cm += self._cma_body * alpha

        # The rule this class exists for. The lattice's own CDo is NOT added.
        cdi = cdi * self.k_induced
        cd = cdi + self.CD0 + self.dCD0

        d = self.derivatives(alpha)
        cy = d["CY_beta"] * beta
        croll = d["Cl_beta"] * beta
        cn = d["Cn_beta"] * beta          # bodies included, see derivatives()

        if deltas:
            for name, defl in deltas.items():
                if not defl:
                    continue
                if name not in self.channels:
                    raise AeroTableError(
                        "no control channel %r in this table; it has %s"
                        % (name, ", ".join(self.channels)))
                lim = self.max_deflection.get(name)
                if lim and abs(defl) > lim + 1e-9:
                    if not clamp:
                        raise AeroTableError(
                            "%s deflection %.1f deg is beyond the swept "
                            "+/-%.0f deg" % (name, math.degrees(defl),
                                             math.degrees(lim)))
                    defl = math.copysign(lim, defl)
                g = d["controls"][name]
                q1 = lambda k: g["%s_q1" % k] * defl + g["%s_q2" % k] * defl * defl
                cl += q1("CL")
                cd += q1("CD")
                cy += q1("CY")
                croll += q1("Cl")
                cm += q1("Cm")
                cn += q1("Cn")

        return Coefficients(CL=cl, CD=cd, CY=cy, Cl=croll, Cm=cm, Cn=cn,
                            CDi=cdi, CD0=self.CD0 + self.dCD0,
                            cdo_lattice=cdo,
                            alpha=alpha, beta=beta)

    # --------------------------------------------------------- derivatives
    def derivatives(self, alpha: float, clamp: bool = True) -> dict:
        """All derivatives at this alpha, interpolated across the reference
        alphas the sweep used.

        Clamped by default, unlike `coeffs`. Derivatives vary slowly and
        smoothly with alpha -- Cm_q moves 20% across the whole swept range --
        so holding the end value a degree outside it is a far smaller error
        than refusing to answer, and a controller asking at the edge of the
        envelope needs a number.
        """
        if not self._dr:
            raise AeroTableError("table has no per-alpha derivative blocks")
        if clamp:
            a = min(max(alpha, self._dr[0]), self._dr[-1])
        else:
            self._check_alpha(alpha, "derivatives")
            a = alpha

        def across(get):
            vals = []
            for k in self._da:
                v = get(self._by["%g" % k])
                vals.append(float("nan") if v is None else v)
            return _lerp(self._dr, vals, a)

        # LOCAL slopes of the (smoothed) polar at this alpha, bodies
        # included -- what a linearisation at this alpha actually sees. The
        # global least-squares slopes are CL_alpha_mean / Cm_alpha_mean.
        aa = min(max(alpha, self.alpha_min), self.alpha_max)
        out = {
            "CL_alpha": _polyder(self._fit["CL"], aa),
            "Cm_alpha": _polyder(self._fit["Cm"], aa) + self._cma_body,
            "CY_beta": across(lambda b: (b.get("lateral") or {})
                              .get("CY_beta_per_rad")),
            "Cl_beta": across(lambda b: (b.get("lateral") or {})
                              .get("Cl_beta_per_rad")),
            "Cn_beta": across(lambda b: (b.get("lateral") or {})
                              .get("Cn_beta_per_rad")) + self._cnb_body,
        }
        for k in ("Cl_p", "Cl_r", "Cm_q", "Cn_r", "Cn_p", "CL_q",
                  "CY_p", "CY_r"):
            out[k] = across(lambda b, k=k: ((b.get("stability") or {})
                                            .get("rates") or {}).get(k))

        ctl = {}
        for name in self.channels:
            rec = {}
            for q in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
                for key, src in (("%s_delta" % q, "%s_delta_per_rad" % q),
                                 ("%s_q1" % q, "%s_q1" % q),
                                 ("%s_q2" % q, "%s_q2" % q)):
                    rec[key] = across(
                        lambda b, n=name, src=src: (((b.get("controls") or {})
                                                     .get("groups") or {})
                                                    .get(n) or {}).get(src))
            ctl[name] = rec
        out["controls"] = ctl
        out["alpha"] = a
        return out

    def rates(self, alpha: float) -> dict:
        """Just the rate derivatives, with their fixed/relaxed-wake spread.

        The spread is real modelling uncertainty, not solver noise: the
        fixed-wake value is exactly repeatable, and the relaxed-wake one
        disagrees with it by up to 19% (Cm_q), 27% (Cl_p) and 52% (Cn_r).
        Anything sized off these should be checked against both ends.
        """
        d = self.derivatives(alpha)
        out = {k: d[k] for k in ("Cl_p", "Cl_r", "Cm_q", "Cn_r", "Cn_p",
                                 "CL_q", "CY_p", "CY_r")}
        blk = self._nearest_block(alpha)
        out["_spread"] = (blk.get("stability") or {}).get("rate_spread")
        out["_wake"] = (blk.get("stability") or {}).get("wake")
        return out

    def _nearest_block(self, alpha: float) -> dict:
        if not self._dr:
            return {}
        i = min(range(len(self._dr)),
                key=lambda j: abs(self._dr[j] - alpha))
        return self._by["%g" % self._da[i]]

    # ------------------------------------------------------------- queries
    def trim_alpha_for_CL(self, CL: float) -> float:
        """The angle of attack that gives this CL, by inverse interpolation.

        Raises outside the swept CL range rather than extrapolating a lift
        curve that has no stall in it.
        """
        cls = self._p["CL"]
        if not (min(cls) <= CL <= max(cls)):
            raise AeroTableError(
                "CL %.3f is outside the swept range %.3f..%.3f"
                % (CL, min(cls), max(cls)))
        return _lerp(cls, self._a, CL)

    def control_nonlinearity(self, channel: str) -> dict:
        """What the two independent routes to this channel's derivatives
        disagree about, and by how much."""
        xc = ((self.data.get("controls") or {}).get("crosscheck") or {})
        return (xc.get("by_group") or {}).get(channel, {})

    @property
    def caveats(self) -> list:
        """Everything a consumer of this table needs to have been told."""
        out = [
            "Solved at ONE condition: Mach %s, tilt 0 (cruise), %s ft."
            % (self.mach, (self.meta.get("conditions") or {}).get("altitude")),
            "Lifting surfaces only in the lattice. Bodies add parasite drag "
            "(wetted-area buildup) and, if bodies=True, a slender-body Munk "
            "increment to Cm_alpha (%+.3f /rad) and Cn_beta (%+.3f /rad). "
            "Their contribution to CY_beta, Cl_beta and the rate damping is "
            "NOT modelled; Cn_r stays a lifting-surface value." % (
                self._cma_body, self._cnb_body),
            "Rotors are not in the aerodynamics: the propeller normal force "
            "of six 3 m rotors (four ahead of the CG) is destabilising in "
            "pitch and yaw and is missing.",
            "No stall. A vortex lattice has no separation; alpha is limited "
            "to the swept range and this class refuses to leave it.",
            "Rate derivatives are fixed-wake values. The relaxed-wake "
            "disagreement is up to 19% (Cm_q), 27% (Cl_p), 52% (Cn_r) and "
            "is carried per alpha in rates()['_spread'].",
            "Control effects are c1*d + c2*d^2 through the swept "
            "deflections (lattice: no flow separation, so control power at "
            "large deflection is optimistic). Derivatives are the +/-5 deg "
            "difference, NOT vspaero -stab, whose control columns violate "
            "symmetry on antisymmetric channels.",
            "Geometry is a third-party representation built from public "
            "information, not a manufacturer release.",
        ]
        if self.mass_caveat:
            out.append("Mass properties: " + self.mass_caveat)
        return out

    def __repr__(self):
        return ("<TableAero %s S=%.2fm2 b=%.2fm c=%.3fm alpha %.0f..%.0f deg "
                "channels=%s>"
                % (os.path.basename(self.path or "?"), self.S, self.b, self.c,
                   math.degrees(self.alpha_min), math.degrees(self.alpha_max),
                   ",".join(self.channels)))
