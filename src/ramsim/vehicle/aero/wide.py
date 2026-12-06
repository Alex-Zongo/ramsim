"""
The airframe at any angle: the swept table where it is valid, a flat plate
where it is not, and a stall between them. Vectorised (numpy) so the batched
6DoF and the scalar one evaluate the same model.

    from ramsim.vehicle.aero.wide import WideAero
    w = WideAero(TableAero.load("jobys4evtol"), planform=planform(sil), x_ref=...)
    w.coeffs(alpha, beta, deltas)          # scalar, TableAero-compatible
    w.coeffs_v(alpha[N], beta[N], {ch: delta[N]})   # vectorised

WHY. The vortex lattice was swept from -8 to +12 deg of body alpha and never
separates. An eVTOL leaves that box every flight: at low speed in transition
the wing meets the air at large angles, in a vertical descent at 90 deg, and
in hover the angle is undefined because there is no airspeed. The 6DoF needs
SOMETHING there, and it must be continuous, or trim and linearisation fail.

THE MODEL, AND ITS ASSUMPTIONS
  * Attached flow: the table (TableAero, smoothed polar, bodies, drag
    allowances), extrapolated linearly in CL and Cm beyond the swept range.
  * Stall at CL_max = 1.55 (build_joby's value; the lattice cannot provide
    one), negative stall at CL = -1.0. Blended over +-2 deg with a C2
    smoothstep, so cruise trims are untouched (they sit below 7 deg).
  * Separated: Viterna-Corrigan post-stall, which matches CL and CD at the
    stall angle and decays to a flat plate broadside --
      CL = (CN90/2) sin 2a + A2 cos^2 a / sin a,   CD = CN90 sin^2 a + B2 cos a
    -- with A2, B2 fixed by continuity at each stall. So lift falls the way a
    real wing's does just past stall (to ~1.1 by 15 deg, not to the plate's
    0.5), and at 90 deg the airframe is a plate: CN90 = 1.2 (the finite-plate
    value) on the aircraft's TOP-VIEW area measured off the mesh, acting at
    that area's centroid. In a vertical descent CD = CD0 + CN90 on wing area:
    the download area every hover-power estimate needs. Beyond 90 deg
    (flying backwards) it is the plate alone.
  * Sideslip beyond the swept +-8 deg blends to a side-area flat plate the
    same way, at |beta| 15-25 deg.
  * Control surfaces lose effectiveness with the stall blend (x (1 - s)).
  * Rate derivatives come from the table at the clamped alpha, halved in
    fully separated flow. Crude, stated; they matter little there because
    the rotors dominate the damping at low speed.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

__all__ = ["WideAero"]


def _smooth01(x):
    """C2 smoothstep on [0, 1] (quintic)."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


class WideAero:
    """A TableAero, extended to every angle. Delegates everything else."""

    def __init__(self, table, planform: dict, x_ref_m: float,
                 cl_max: float = 1.55, cl_min: float = -1.0, blend_deg: float = 2.0,
                 cn90: float = 1.2):
        self.t = table
        self.wide = True
        self.cl_max, self.cl_min = cl_max, cl_min
        self.blend = math.radians(blend_deg)
        S, c = table.S, table.c
        self.CN90 = cn90 * planform["A_top_m2"] / S
        self.CS90 = cn90 * planform["A_side_m2"] / S
        self.x_cp_mac = (planform["x_top_m"] - x_ref_m) / c        # aft of ref, MAC
        self.x_sp_b = (planform["x_side_m"] - x_ref_m) / table.b   # aft of ref, span
        self.planform = planform
        # polar fits as numpy polynomials (highest power first for np.polyval)
        self._cl = np.array(table._fit["CL"][::-1])
        self._cdi = np.array(table._fit["CDi"][::-1])
        self._cm = np.array(table._fit["Cm"][::-1])
        self.a0, self.a1 = table.alpha_min, table.alpha_max
        self._cma_body = table._cma_body
        self.k_ind = table.k_induced
        self.CD0 = table.CD0 + table.dCD0
        # stall angles from the attached polar, and the Viterna constants
        self.alpha_stall = self._solve_alpha(cl_max)
        self.alpha_stall_neg = self._solve_alpha(cl_min)
        A1, B1 = 0.5 * self.CN90, self.CN90
        self._vit = {}
        for sgn, a_s in ((1, self.alpha_stall), (-1, self.alpha_stall_neg)):
            cl_s = float(self._cl_att(np.array(a_s)))
            cd_s = float(self._cdi_att(np.array(a_s))) + self.CD0
            sa_, ca_ = math.sin(a_s), math.cos(a_s)
            A2 = (cl_s - A1 * math.sin(2 * a_s)) * sa_ / ca_ ** 2
            B2 = (cd_s - B1 * sa_ ** 2) / ca_
            self._vit[sgn] = (a_s, A2, B2)
        # derivative blocks as arrays over the reference alphas, for np.interp
        self._dr = np.array(table._dr)
        d = [table.derivatives(a) for a in table._dr]
        self._D = {k: np.array([x[k] for x in d]) for k in
                   ("CY_beta", "Cl_beta", "Cn_beta", "Cl_p", "Cl_r", "Cm_q",
                    "Cn_r", "Cn_p", "CL_q", "CY_p", "CY_r")}
        self.channels = list(table.channels)
        self._C = {ch: {q: np.array([x["controls"][ch][q] for x in d])
                        for q in ["%s_q%d" % (c_, i) for c_ in
                                  ("CL", "CD", "CY", "Cl", "Cm", "Cn") for i in (1, 2)]}
                   for ch in self.channels}
        self.max_deflection = dict(table.max_deflection)

    # delegate attributes the 6DoF and report read off a TableAero
    def __getattr__(self, k):
        return getattr(self.t, k)

    # ------------------------------------------------------------ helpers
    def _solve_alpha(self, cl):
        lo, hi = -0.6, 0.6
        f = lambda a: float(self._cl_att(np.array(a))) - cl
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if f(lo) * f(m) <= 0:
                hi = m
            else:
                lo = m
        return 0.5 * (lo + hi)

    def _cl_att(self, a):
        """Attached CL: the polar fit inside the swept range, its tangent line
        outside it."""
        a = np.asarray(a, float)
        ac = np.clip(a, self.a0, self.a1)
        d = np.polyder(self._cl)
        return np.polyval(self._cl, ac) + np.polyval(d, ac) * (a - ac)

    def _cm_att(self, a):
        a = np.asarray(a, float)
        ac = np.clip(a, self.a0, self.a1)
        d = np.polyder(self._cm)
        return np.polyval(self._cm, ac) + np.polyval(d, ac) * (a - ac) + self._cma_body * a

    def _cdi_att(self, a):
        """Attached induced drag: the polar fit inside, CDi ~ CL^2 outside."""
        a = np.asarray(a, float)
        ac = np.clip(a, self.a0, self.a1)
        cdi_c = np.polyval(self._cdi, ac)
        cl_c, cl = self._cl_att(ac), self._cl_att(a)
        k = cdi_c / np.maximum(cl_c * cl_c, 1e-3)
        return np.where((a >= self.a0) & (a <= self.a1), cdi_c, k * cl * cl) * self.k_ind

    def _separated(self, a):
        A1, B1 = 0.5 * self.CN90, self.CN90
        CL = A1 * np.sin(2 * a)
        CD = self.CD0 + B1 * np.sin(a) ** 2
        for sgn in (1, -1):
            a_s, A2, B2 = self._vit[sgn]
            sel = (a * sgn > 0) & (np.abs(a) <= math.pi / 2)
            # evaluated no closer to zero than (stall - blend): the blend
            # weight is zero there anyway, and cos^2/sin blows up at 0
            av = np.where(sel, sgn * np.clip(np.abs(a), abs(a_s) - self.blend, math.pi / 2), a_s)
            cl_v = A1 * np.sin(2 * av) + A2 * np.cos(av) ** 2 / np.sin(av)
            cd_v = B1 * np.sin(av) ** 2 + B2 * np.cos(av)
            CL = np.where(sel, cl_v, CL)
            CD = np.where(sel, np.maximum(cd_v, self.CD0), CD)
        return CL, CD

    def stall_fraction(self, a):
        """0 attached, 1 fully separated; both stalls, wrapped angle."""
        a = np.asarray(a, float)
        sp = _smooth01((a - (self.alpha_stall - self.blend)) / (2 * self.blend))
        sn = _smooth01(((self.alpha_stall_neg + self.blend) - a) / (2 * self.blend))
        # past +-90 deg the aircraft is flying backwards: fully separated
        return np.clip(sp + sn, 0.0, 1.0)

    # --------------------------------------------------------- vectorised
    def coeffs_v(self, alpha, beta=0.0, deltas: Optional[dict] = None):
        """Total coefficients, arrays in, arrays out (stability axes, about
        the 25%-MAC reference, as TableAero). Any alpha, any beta."""
        a = np.arctan2(np.sin(alpha), np.cos(alpha))          # wrap to (-pi, pi]
        b = np.asarray(beta, float) + 0 * a
        s = self.stall_fraction(a)
        sa, ca = np.sin(a), np.cos(a)
        # attached (only meaningful near the swept range; s -> 1 elsewhere)
        CL_a = self._cl_att(a)
        CD_a = self._cdi_att(a) + self.CD0
        Cm_a = self._cm_att(a)
        # separated: Viterna-Corrigan within +-90 deg, flat plate beyond
        CL_f, CD_f = self._separated(a)
        CN_f = CL_f * ca + (CD_f - self.CD0) * sa
        Cm_f = -CN_f * self.x_cp_mac
        CL = (1 - s) * CL_a + s * CL_f
        CD = (1 - s) * CD_a + s * CD_f
        Cm = (1 - s) * Cm_a + s * Cm_f
        # lateral: linear within the swept beta, side plate beyond
        ac = np.clip(a, self._dr[0], self._dr[-1])
        D = {k: np.interp(ac, self._dr, v) for k, v in self._D.items()}
        sb = _smooth01((np.abs(b) - math.radians(15)) / math.radians(10))
        CY_l, Cl_l, Cn_l = D["CY_beta"] * b, D["Cl_beta"] * b, D["Cn_beta"] * b
        CS = -self.CS90 * np.sin(b)
        CY = (1 - sb) * CY_l + sb * CS
        Cl_ = (1 - sb) * Cl_l
        Cn = (1 - sb) * Cn_l + sb * (-CS * self.x_sp_b)
        if deltas:
            for ch, dlt in deltas.items():
                if ch not in self._C:
                    raise KeyError("no control channel %r" % ch)
                dl = np.asarray(dlt, float)
                lim = self.max_deflection.get(ch)
                if lim:
                    dl = np.clip(dl, -lim, lim)
                g = {k: np.interp(ac, self._dr, v) for k, v in self._C[ch].items()}
                eff = 1 - s
                inc = lambda q: eff * (g[q + "_q1"] * dl + g[q + "_q2"] * dl * dl)
                CL = CL + inc("CL")
                CD = CD + inc("CD")
                CY = CY + inc("CY")
                Cl_ = Cl_ + inc("Cl")
                Cm = Cm + inc("Cm")
                Cn = Cn + inc("Cn")
        return {"CL": CL, "CD": CD, "CY": CY, "Cl": Cl_, "Cm": Cm, "Cn": Cn,
                "stall": s, "alpha": a, "beta": b}

    def rates_v(self, alpha):
        """Rate derivatives at alpha (clamped to the table), halved when
        fully separated."""
        a = np.arctan2(np.sin(alpha), np.cos(alpha))
        ac = np.clip(a, self._dr[0], self._dr[-1])
        f = 1 - 0.5 * self.stall_fraction(a)
        return {k: np.interp(ac, self._dr, self._D[k]) * f for k in
                ("Cl_p", "Cl_r", "Cm_q", "Cn_r", "Cn_p", "CL_q", "CY_p", "CY_r")}

    # ------------------------------------------- scalar, TableAero-shaped
    def coeffs(self, alpha, beta=0.0, deltas=None, clamp=True):
        v = self.coeffs_v(np.array(alpha, float), np.array(beta, float), deltas)
        out = {k: float(x) for k, x in v.items()}
        out["CD0"] = self.CD0
        return out

    def derivatives(self, alpha, clamp=True):
        """TableAero.derivatives at the clamped alpha, with the static slopes
        replaced by those of the wide model itself (finite differences), so
        linearisations see the stall."""
        d = dict(self.t.derivatives(min(max(alpha, self.t._dr[0]), self.t._dr[-1])))
        r = self.rates_v(np.array(alpha))
        d.update({k: float(v) for k, v in r.items()})
        h = 1e-4
        cp, cm_ = self.coeffs(alpha + h), self.coeffs(alpha - h)
        d["CL_alpha"] = (cp["CL"] - cm_["CL"]) / (2 * h)
        d["Cm_alpha"] = (cp["Cm"] - cm_["Cm"]) / (2 * h)
        return d
