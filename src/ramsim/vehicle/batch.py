"""
The 6DoF for N aircraft at once: states are arrays (N, 12), one vectorised
evaluation advances every aircraft. The scalar `SixDOF` is the reference;
this is the same model with an aircraft axis.

    from ramsim.vehicle.assemble import assemble
    from ramsim.vehicle.batch import BatchSixDOF
    b = BatchSixDOF(assemble())                  # rotor map (fast) by default
    X = b.trim_state(V=57.6, n=500)              # (500, 12)
    U = b.trim_controls(n=500)
    X = b.step(X, U, dt=0.02)                    # RK4, every aircraft

WHAT IS SHARED, WHAT IS PER AIRCRAFT
  Shared: the airframe (WideAero), the rotors, the lattice, the CG -- one
  loading per instance, because the CG moves every moment arm and the
  lattice is built about it. A traffic simulation holds one instance per
  loading class (a handful).
  Per aircraft: state, controls (surface deflections, per-rotor collective,
  per-rotor tilt), mass and inertia scaling, air density.
  Density: aero and rotors use each aircraft's own; the slipstream model
  uses the batch mean (it varies ~10% over a vertiport's altitude band).

ROTORS: MAP OR BLADE ELEMENT
  "bet": the full blade-element model, every element of every rotor of
  every aircraft -- exact parity with SixDOF, ~1k elements per rotor.
  "map" (default): the same model tabulated once in non-dimensional form
  against axial inflow ratio, edgewise advance ratio and collective, in a
  frame aligned with each rotor's own in-plane wind, and interpolated
  trilinearly. The opposite spin follows by mirror symmetry, so one table
  serves all six. What the map omits: the airframe's rotation acting on the
  blade elements themselves (omega x r_blade, ~1% of tip speed); the hub's
  motion from that rotation IS included, through each hub's own velocity.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from ramsim.vehicle.slipstream import lattice_loads

__all__ = ["RotorMap", "BatchSixDOF"]

G = 9.80665
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def isa_rho(alt_m):
    T = 288.15 - 0.0065 * np.asarray(alt_m, float)
    return 1.225 * (T / 288.15) ** (G / (0.0065 * 287.053) - 1.0)


# ----------------------------------------------------------------------------
class RotorMap:
    """Blade-element rotor tabulated in non-dimensional form.

    Grid: lam = V_axial/(Omega R) (flow INTO the disk from the front > 0),
    mu = V_inplane/(Omega R), theta75. Outputs per unit rho A (Omega R)^2
    (forces) or rho A (Omega R)^2 R (moments), in the frame
      t = thrust axis,  w = direction of the hub's in-plane motion,
      p = t x w,
    for a right-handed (spin +1) rotor; spin -1 is the mirror image in the
    t-w plane: F_p, M_t, M_w change sign.

    Airframe rotation: its component along the shaft adds to the rotor
    speed (exact: Omega_eff = Omega + spin * omega.t). The in-plane
    components tilt the disk through the air -- the gyro-aerodynamic hub
    moments of a rigid propeller -- and are carried as first derivatives of
    all six loads in (omega.w / Omega, omega.p / Omega), by central
    differences of the blade-element model at every grid point.
    """
    KEYS = ("T", "Hw", "Hp", "Mt", "Mw", "Mp", "vi", "P")

    def __init__(self, lam, mu, th, data, R, drate=None):
        self.lam, self.mu, self.th = lam, mu, th
        self.data = data            # (len(lam), len(mu), len(th), 8)
        self.drate = drate          # (..., 2, 6): d(F,M)/d(omega_w, omega_p)/Omega
        self.R = R

    @classmethod
    def build(cls, rs, lam=None, mu=None, th=None, chunk=2500, log=print):
        lam = np.linspace(-0.15, 1.30, 50) if lam is None else lam
        mu = np.linspace(0.0, 0.70, 22) if mu is None else mu
        th = np.radians(np.linspace(-6.0, 70.0, 77)) if th is None else th
        L, M_, T_ = np.meshgrid(lam, mu, th, indexing="ij")
        pts = np.stack([L.ravel(), M_.ravel(), T_.ravel()], axis=1)
        Om = 100.0
        R = rs.blade.radius
        Vt = Om * R
        A = rs.disk_area
        q = A * Vt * Vt
        dw = 0.01 * Om
        out = np.zeros((len(pts), 8))
        drt = np.zeros((len(pts), 2, 6))
        t0 = time.time()

        def run(P, W):
            n = len(P)
            v = np.stack([P[:, 0] * Vt, P[:, 1] * Vt, np.zeros(n)], axis=1)
            return rs.loads(v, W, np.full(n, Om), P[:, 2], np.zeros(n), 1.0,
                            iters=30, warm=False, spin=np.ones(n))

        def fm(o):
            return np.concatenate([o["F"] / q, o["M"] / (q * R)], axis=1)
        for i in range(0, len(pts), chunk):
            P = pts[i:i + chunk]
            n = len(P)
            o = run(P, np.zeros((n, 3)))
            F, M = o["F"], o["M"]
            out[i:i + n] = np.concatenate([fm(o), (o["vi"] / Vt)[:, None],
                                           (o["P"] / (q * Vt))[:, None]], axis=1)
            # frame here: t = +x, w = +y (hub moves along +y), p = t x w = +z
            for k, axis in enumerate((1, 2)):
                Wp = np.zeros((n, 3)); Wp[:, axis] = dw
                d = (fm(run(P, Wp)) - fm(run(P, -Wp))) / (2 * dw / Om)
                drt[i:i + n, k] = d
        log("rotor map: %d points in %.1f s" % (len(pts), time.time() - t0))
        sh = (len(lam), len(mu), len(th))
        return cls(lam, mu, th, out.reshape(*sh, 8), R, drt.reshape(*sh, 2, 6))

    @classmethod
    def load_or_build(cls, rs, key="jobys4evtol", log=print):
        path = os.path.join(ROOT, "build", "rotor", "%s_map.npz" % key)
        sig = np.array([rs.blade.radius, rs.blade.n_blades, *rs.blade.chord, *rs.blade.twist,
                        rs.blade.a0, rs.blade.cd0, rs.n_psi])
        if os.path.exists(path):
            z = np.load(path)
            if "drate" in z and z["sig"].shape == sig.shape and np.allclose(z["sig"], sig):
                return cls(z["lam"], z["mu"], z["th"], z["data"], float(z["R"]), z["drate"])
        m = cls.build(rs, log=log)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, lam=m.lam, mu=m.mu, th=m.th, data=m.data, R=m.R, sig=sig, drate=m.drate)
        return m

    def _interp(self, lam, mu, th, D=None):
        """Trilinear on the regular grid, clamped at the edges. (N,) -> (N,...)."""
        def idx(g, x):
            x = np.clip(x, g[0], g[-1])
            h = g[1] - g[0]
            i = np.clip(((x - g[0]) / h).astype(int), 0, len(g) - 2)
            return i, (x - g[i]) / h
        i, a = idx(self.lam, lam)
        j, b = idx(self.mu, mu)
        k, c = idx(self.th, th)
        D = self.data if D is None else D
        out = 0.0
        for di, wi in ((0, 1 - a), (1, a)):
            for dj, wj in ((0, 1 - b), (1, b)):
                for dk, wk in ((0, 1 - c), (1, c)):
                    wt = (wi * wj * wk).reshape((-1,) + (1,) * (D.ndim - 3))
                    out = out + wt * D[i + di, j + dj, k + dk]
        return out

    def loads(self, v, Om, th, t_hat, spin, rho, w=None):
        """v (N,3) hub velocity through the air, body axes; Om, th, spin (N,);
        t_hat (N,3); rho scalar or (N,); w (N,3) airframe rates. Returns the
        same keys as RotorSet.loads that the 6DoF uses."""
        if w is not None:
            Om = Om + spin * np.einsum("ij,ij->i", w, t_hat)      # shaft-axis rate
        Vt = Om * self.R
        Vax = np.einsum("ij,ij->i", v, t_hat)
        vip = v - Vax[:, None] * t_hat
        sp = np.linalg.norm(vip, axis=1)
        # in-plane wind direction; any in-plane vector when there is none
        fall = np.cross(t_hat, np.array([0.0, 0.0, 1.0]))
        fall = np.where(np.linalg.norm(fall, axis=1, keepdims=True) > 1e-6, fall,
                        np.array([0.0, 1.0, 0.0]))
        ew = np.where(sp[:, None] > 1e-9, vip / np.maximum(sp, 1e-12)[:, None],
                      fall / np.linalg.norm(fall, axis=1, keepdims=True))
        ep = np.cross(t_hat, ew)
        lam_, mu_ = Vax / Vt, sp / Vt
        c = self._interp(lam_, mu_, th)
        s = spin
        # in the spin +1 frame, components along (t, w, p); spin -1 mirrors p
        f = np.stack([c[:, 0], c[:, 1], s * c[:, 2]], axis=1)
        mm = np.stack([s * c[:, 3], s * c[:, 4], c[:, 5]], axis=1)
        if w is not None and self.drate is not None:
            dr = self._interp(lam_, mu_, th, self.drate)            # (N,2,6)
            ow = np.einsum("ij,ij->i", w, ew) / Om
            op = np.einsum("ij,ij->i", w, ep) / Om
            # in the mirrored (spin -1) frame the p-axis rate changes sign
            # (a pseudovector's in-plane component normal to the mirror)
            dmir = dr
            # mirror rules: forces (t, w, -p); moments (-t, -w, p); rate_w -> -rate_w, rate_p -> rate_p
            ow_m = np.where(s > 0, ow, -ow)
            dF = ow_m[:, None] * dmir[:, 0, :3] + op[:, None] * dmir[:, 1, :3]
            dM = ow_m[:, None] * dmir[:, 0, 3:] + op[:, None] * dmir[:, 1, 3:]
            f = f + np.stack([dF[:, 0], dF[:, 1], s * dF[:, 2]], axis=1)
            mm = mm + np.stack([s * dM[:, 0], s * dM[:, 1], dM[:, 2]], axis=1)
        A = math.pi * self.R ** 2
        q = rho * A * Vt * Vt
        F = (q[:, None] if np.ndim(q) else q) * (f[:, 0:1] * t_hat + f[:, 1:2] * ew + f[:, 2:3] * ep)
        qR = q * self.R
        Mv = mm[:, 0:1] * t_hat + mm[:, 1:2] * ew + mm[:, 2:3] * ep
        M = (qR[:, None] if np.ndim(qR) else qR) * Mv
        T = np.einsum("ij,ij->i", F, t_hat)
        return {"F": F, "M": M, "T": T, "vi": c[:, 6] * Vt, "P": c[:, 7] * q * Vt,
                "Q": c[:, 7] * q * Vt / np.maximum(Om, 1e-9), "t_hat": t_hat}


# ----------------------------------------------------------------------------
class BatchSixDOF:
    """N copies of one SixDOF, as arrays. See the module docstring."""

    def __init__(self, m, rotor_model="map", key="jobys4evtol", slipstream="full"):
        """slipstream: "full" (every aircraft) or "transition_only" (skip
        aircraft whose rotors are all tilted below 5 deg: the slipstream is
        ~95% of the cost, and in cruise it is a ~4% lift increment that the
        trim absorbs as ~0.4 deg of alpha). Default full."""
        self.slipstream_mode = slipstream
        if not getattr(m.aero, "wide", False):
            raise ValueError("BatchSixDOF needs the wide-angle aero (assemble(wide=True))")
        if m.rotors is None:
            raise ValueError("BatchSixDOF needs resolved rotors")
        self.m = m
        self.aero = m.aero
        self.rs = m.rotors
        self.n_rot = m.rotors.n
        self.S, self.b, self.c = m.aero.S, m.aero.b, m.aero.c
        self.dx_cg = m.dx_cg
        self.cg_vsp = m._cg_vsp
        self.lat = m.lattice
        self.dw_tail = getattr(m, "_dw_tail", None)
        self.mass = m.m
        self.I = (m.Ixx, m.Iyy, m.Izz, m.Ixz)
        self.rotor_model = rotor_model
        self.map = RotorMap.load_or_build(m.rotors, key) if rotor_model == "map" else None
        self.channels = list(m.aero.channels)

    # ----------------------------------------------------------- helpers
    def _rotors(self, vh, w, Om, th, tilt, rho):
        """vh (B,n,3), w (B,3), Om/th/tilt (B,n), rho (B,). Per-rotor loads
        flattened then reshaped."""
        B, n = th.shape
        t_hat = np.stack([np.cos(tilt), np.zeros_like(tilt), -np.sin(tilt)], axis=-1)
        spin = np.broadcast_to(self.rs.spin, (B, n))
        rr = np.repeat(rho, n)
        if self.map is not None:
            o = self.map.loads(vh.reshape(-1, 3), Om.ravel(), th.ravel(), t_hat.reshape(-1, 3),
                               spin.ravel(), rr, w=np.repeat(w, n, axis=0))
        else:
            if np.ptp(rho) > 1e-12:
                raise ValueError("rotor_model='bet' takes one density per call")
            o = self.rs.loads(vh.reshape(-1, 3), np.repeat(w, n, axis=0), Om.ravel(), th.ravel(),
                              tilt.ravel(), float(rho[0]), iters=30, warm=False,
                              spin=spin.ravel())
        return {k: (v.reshape(B, n, 3) if v.ndim == 2 else v.reshape(B, n))
                for k, v in o.items() if k in ("F", "M", "T", "vi", "P", "Q", "t_hat")}

    def forces_moments(self, X, U, rho=None, wind=None):
        """X (B,12); U: dict with 'deltas' {channel: (B,)}, 'collective'
        (B,n), 'tilt' (B,) or (B,n), optional 'omega_rotor' (B,n). rho:
        scalar, (B,), or None for ISA at each aircraft's altitude."""
        X = np.atleast_2d(X)
        B = X.shape[0]
        n = self.n_rot
        u, v, w = X[:, 0], X[:, 1], X[:, 2]
        if wind is not None:
            # state velocity is over the ground; forces see the air. Wind
            # (north, east, down) rotated into body axes and subtracted.
            Wn = np.broadcast_to(np.asarray(wind, float), (B, 3))
            ph_, th_, ps_ = X[:, 6], X[:, 7], X[:, 8]
            cf, sf, ct_, st_, cp_, sp_ = (np.cos(ph_), np.sin(ph_), np.cos(th_), np.sin(th_),
                                          np.cos(ps_), np.sin(ps_))
            wx = ct_ * cp_ * Wn[:, 0] + ct_ * sp_ * Wn[:, 1] - st_ * Wn[:, 2]
            wy = ((sf * st_ * cp_ - cf * sp_) * Wn[:, 0] + (sf * st_ * sp_ + cf * cp_) * Wn[:, 1]
                  + sf * ct_ * Wn[:, 2])
            wz = ((cf * st_ * cp_ + sf * sp_) * Wn[:, 0] + (cf * st_ * sp_ - sf * cp_) * Wn[:, 1]
                  + cf * ct_ * Wn[:, 2])
            u, v, w = u - wx, v - wy, w - wz
        p, q, r = X[:, 3], X[:, 4], X[:, 5]
        phi, theta = X[:, 6], X[:, 7]
        rho = isa_rho(-X[:, 11]) if rho is None else np.broadcast_to(np.asarray(rho, float), (B,))
        V = np.sqrt(u * u + v * v + w * w)
        a = np.arctan2(w, u)
        bta = np.where(V > 1e-6, np.arcsin(np.clip(v / np.maximum(V, 1e-12), -1, 1)), 0.0)
        qS = 0.5 * rho * V * V * self.S
        co = self.aero.coeffs_v(a, bta, U.get("deltas"))
        d = self.aero.rates_v(a)
        Vr = np.maximum(V, 1.0)
        ph, qh, rh = p * self.b / (2 * Vr), q * self.c / (2 * Vr), r * self.b / (2 * Vr)
        CL = co["CL"] + d["CL_q"] * qh
        CD = co["CD"]
        CY = co["CY"] + d["CY_p"] * ph + d["CY_r"] * rh
        Cl = co["Cl"] + d["Cl_p"] * ph + d["Cl_r"] * rh
        Cm = co["Cm"] + d["Cm_q"] * qh
        Cn = co["Cn"] + d["Cn_p"] * ph + d["Cn_r"] * rh
        if self.dx_cg:
            ca_, sa_ = np.cos(a), np.sin(a)
            Cz = -(CL * ca_ + CD * sa_)
            Cm = Cm + (self.dx_cg / self.c) * (-Cz)
            Cn = Cn + (-self.dx_cg / self.b) * CY
        ca, sa = np.cos(a), np.sin(a)
        F = np.stack([qS * (CL * sa - CD * ca), qS * CY, qS * (-CL * ca - CD * sa)], axis=1)
        M = np.stack([qS * self.b * Cl, qS * self.c * Cm, qS * self.b * Cn], axis=1)

        # ---- rotors ----
        tilt = np.broadcast_to(np.asarray(U.get("tilt", 0.0), float).reshape(B, -1), (B, n))
        Om = (np.broadcast_to(self.rs.omega_by_speed(V)[:, None], (B, n))
              if U.get("omega_rotor") is None
              else np.broadcast_to(np.asarray(U["omega_rotor"], float).reshape(B, -1), (B, n)))
        if U.get("omega_scale") is not None:          # rotor-speed governor
            Om = Om * np.asarray(U["omega_scale"], float).reshape(B, -1)
        th = np.broadcast_to(np.asarray(U["collective"], float).reshape(B, -1), (B, n))
        arm = self.rs.arms_body(self.cg_vsp, tilt)                  # (B,n,3)
        W = np.stack([p, q, r], axis=1)
        vb = np.stack([u, v, w], axis=1)
        vh = vb[:, None, :] + np.cross(W[:, None, :], arm)
        vh[..., 2] += self.rs.up_per_cl[None, :] * (co["CL"] * V)[:, None]
        o = self._rotors(vh, W, Om, th, tilt, rho)
        # inflow angle at 0.75 R per rotor: the attached-flow reference for
        # collective (stall protection in the flight controller)
        Vax = np.einsum("bnk,bnk->bn", vh, o["t_hat"])
        # Induced velocity at a REFERENCE thrust (half the rotor limit), not the
        # current one: a bound computed from the current vi falls as collective
        # falls and would drag collective down with it.
        Vip = np.linalg.norm(vh - Vax[..., None] * o["t_hat"], axis=-1)
        A = math.pi * self.rs.blade.radius ** 2
        rho_b = np.asarray(rho, float)[:, None] if np.ndim(rho) else rho
        Tref = 0.5 * self.rs.t_max_n
        vh_ = np.sqrt(Tref / (2 * rho_b * A))
        v_ref = Tref / (2 * rho_b * A * np.maximum(np.sqrt(Vip ** 2 + Vax ** 2), vh_))
        o["phi75"] = np.arctan2(Vax + v_ref, 0.75 * Om * self.rs.blade.radius)
        F = F + o["F"].sum(axis=1)
        M = M + (o["M"] + np.cross(arm, o["F"])).sum(axis=1)

        # ---- slipstream on wing and tail ----
        if self.lat is not None:
            sel = np.ones(B, bool) if self.slipstream_mode == "full" else \
                (np.max(tilt, axis=1) > math.radians(5.0))
            if sel.any():
                lat = self.lat
                ix = np.nonzero(sel)[0]
                vbs, Ws = vb[ix], W[ix]
                U_cp = -(vbs[:, None, :] + np.cross(Ws[:, None, :], lat.C[None]))
                U_qc = -(vbs[:, None, :] + np.cross(Ws[:, None, :], lat.P[None]))
                dw = self.dw_tail[None, :] * (co["CL"][ix] * V[ix])[:, None]
                U_cp[..., 2] += dw
                U_qc[..., 2] += dw
                dF, dM, _ = lattice_loads(lat, arm[ix], o["t_hat"][ix], o["vi"][ix], o["Q"][ix],
                                          self.rs.spin, self.rs.blade.radius, -vh[ix], U_cp, U_qc,
                                          float(np.mean(rho[ix])))
                F[ix] = F[ix] + dF
                M[ix] = M[ix] + dM

        # ---- gravity ----
        o = dict(o)
        o["F_nograv"] = F.copy()          # what an accelerometer measures, x m
        mg = self.mass * G
        F = F + np.stack([-mg * np.sin(theta), mg * np.cos(theta) * np.sin(phi),
                          mg * np.cos(theta) * np.cos(phi)], axis=1)
        return F, M, o

    def derivative(self, X, U, rho=None, info=False, wind=None):
        X = np.atleast_2d(X)
        (F, M, o) = self.forces_moments(X, U, rho, wind)
        u, v, w, p, q, r, phi, th, psi = (X[:, k] for k in range(9))
        m = self.mass
        du = F[:, 0] / m + r * v - q * w
        dv = F[:, 1] / m + p * w - r * u
        dw = F[:, 2] / m + q * u - p * v
        Ix, Iy, Iz, Ixz = self.I
        L, Mm, N = M[:, 0], M[:, 1], M[:, 2]
        den = Ix * Iz - Ixz ** 2
        dp = (Iz * L + Ixz * N - (Ixz * (Iy - Ix - Iz)) * p * q
              - (Iz * (Iz - Iy) + Ixz ** 2) * q * r) / den
        dr = (Ixz * L + Ix * N - (Ixz * (Iy - Ix - Iz)) * q * r
              - (Ix * (Ix - Iy) + Ixz ** 2) * p * q) / den
        dq = (Mm - (Ix - Iz) * p * r - Ixz * (p * p - r * r)) / Iy
        tt, ct, st = np.tan(th), np.cos(th), np.sin(th)
        sp, cp = np.sin(phi), np.cos(phi)
        dphi = p + (q * sp + r * cp) * tt
        dth = q * cp - r * sp
        dpsi = (q * sp + r * cp) / ct
        cps, sps = np.cos(psi), np.sin(psi)
        dx = u * ct * cps + v * (sp * st * cps - cp * sps) + w * (cp * st * cps + sp * sps)
        dy = u * ct * sps + v * (sp * st * sps + cp * cps) + w * (cp * st * sps - sp * cps)
        dz = -u * st + v * sp * ct + w * cp * ct
        Xd = np.stack([du, dv, dw, dp, dq, dr, dphi, dth, dpsi, dx, dy, dz], axis=1)
        if info:
            return Xd, {"f_body": o["F_nograv"] / m, "P": o["P"], "T": o["T"],
                        "phi75": o["phi75"]}
        return Xd

    def step(self, X, U, dt, rho=None, wind=None):
        """One RK4 step for every aircraft; U and wind held over the step.
        wind: (3,) or (N,3) north-east-down, m/s; the state stays ground-
        relative."""
        k1 = self.derivative(X, U, rho, wind=wind)
        k2 = self.derivative(X + 0.5 * dt * k1, U, rho, wind=wind)
        k3 = self.derivative(X + 0.5 * dt * k2, U, rho, wind=wind)
        k4 = self.derivative(X + dt * k3, U, rho, wind=wind)
        return X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    # ------------------------------------------------------ conveniences
    @staticmethod
    def from_trim(tr, n, channels, n_rot):
        """Replicate a scalar TrimPoint into (n,12) states and controls."""
        X = np.tile(np.array(tr.state.vec(), float), (n, 1))
        col = np.asarray(tr.controls.collective, float)
        U = {"deltas": {k: np.full(n, v) for k, v in tr.controls.deltas.items()},
             "collective": np.tile(np.broadcast_to(col, (n_rot,)), (n, 1)),
             "tilt": np.tile(np.broadcast_to(np.asarray(tr.controls.tilt, float), (n_rot,)), (n, 1))}
        return X, U
