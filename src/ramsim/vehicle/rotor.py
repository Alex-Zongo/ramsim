"""
Blade-element rotors: the forces and moments six tilting rotors put on the
airframe, in any flight condition, as a function of what each rotor is doing.

    from ramsim.vehicle.rotor import RotorSet
    rs = RotorSet.from_layout(layout)                 # hubs from the mesh
    out = rs.loads(v_hub_air, omega_body, Omega, theta75, tilt, rho)
    out["F"], out["M"], out["T"], out["P"]            # (n,3) (n,3) (n,) (n,)

WHY THIS EXISTS

The 6DoF used to apply one thrust vector at the CG. That is enough for
performance, and it is wrong for stability, for three reasons:

  1. A propeller at an angle to the flow makes a NORMAL force in the disk
     plane, in the direction of the cross-flow -- the same direction as lift.
     A rotor ahead of the CG therefore DE-stabilises in pitch (Cm_alpha) and
     in yaw (Cn_beta); one behind stabilises. The Joby layout has four rotors
     ahead of the CG and two behind, so the sum is not obvious.
  2. A rotor away from the CG adds DAMPING: a pitch or yaw rate changes the
     cross-flow at the disk (normal force times arm, squared), and a roll or
     yaw rate changes the axial speed through the wingtip disks, so their
     thrust changes in the sense that opposes the motion.
  3. Six rotors are six CONTROL inputs. Differential collective is pitch,
     roll and yaw authority that does not depend on dynamic pressure -- the
     only authority there is in hover -- and allocation needs them separate.

THE MODEL, FROM FIRST PRINCIPLES

Each blade is a stack of 2-D aerofoil sections (blade-element theory). At
every radius r and azimuth psi the section sees the air at a velocity made of

    hub motion through the air (body velocity + omega x r_hub)
  + the airframe's rotation about the hub             (omega x r_element)
  + its own spin                                      (Omega x r_element)
  + the rotor's induced inflow                        (momentum theory)
  + the wing's upwash or downwash at the hub          (lifting line)

The section's angle of attack is its pitch minus the inflow angle; lift and
drag follow from a linear lift curve with a soft stall and a parabolic drag
polar; the loads are integrated over radius and averaged over azimuth. The
induced inflow is Glauert's momentum result, solved together with the
blade-element thrust, and skewed across the disk by the Pitt-Peters linear
distribution in edgewise flow. Nothing is fitted.

What it does not have, so what not to use it for:
  * rigid blades: no flapping, no lag, no elastic twist. Joby's rotors are
    variable-pitch propellers on tilting nacelles, not articulated rotors, so
    this is the right idealisation -- but a hingeless hub's moment will be
    somewhat less than a perfectly rigid one's.
  * quasi-steady inflow: no dynamic-inflow lag (about 0.1 s), so rotor
    response to collective is instantaneous here.
  * rotor-on-wing interference is NOT here: it is ramsim.vehicle.slipstream,
    which takes each rotor's induced velocity and torque from this model.
  * no compressibility: cruise tip Mach is about 0.3, hover about 0.5.
  * blade geometry is ASSUMED (see `Blade.joby`); the swept VSP model's
    blade is a visual model whose twist increases toward the tip.

VECTORISATION

Every array is (rotor, radius, azimuth). Adding a leading aircraft axis is
mechanical; nothing in here loops in Python except the inflow iteration,
which is a fixed small number of passes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

__all__ = ["Blade", "RotorSet", "wing_induced_per_cl"]

# Thrust-weighted solidity, NASA six-tiltrotor (NDARC) Table 5.
NASA_SIGMA_T = 0.2284
# NASA standard hover tip speed, 550 ft/s; cruise 55% of it, as build_joby.
TIP_SPEED_HOVER = 550.0 * 0.3048
TIP_SPEED_CRUISE_FRAC = 0.55


@dataclass
class Blade:
    """One blade, shared by every rotor of a set.

    chord and twist are given at `r_frac` (fractions of radius, element
    centres). Twist is RELATIVE to 0.75 R: section pitch = theta75 + twist.
    """
    radius: float
    n_blades: int
    r_frac: np.ndarray
    chord: np.ndarray
    twist: np.ndarray
    a0: float = 5.73            # lift-curve slope, per rad (thin aerofoil x 0.91)
    cd0: float = 0.011          # profile drag, as build_joby's calibration
    cd2: float = 0.8            # per rad^2: drag rise with section alpha
    cl_max: float = 1.35
    tip_loss: float = 0.97      # Prandtl's tip loss as an effective radius
    source: str = ""

    @property
    def dr(self):
        e = np.concatenate([[self.r_frac[0] - 0.5 * (self.r_frac[1] - self.r_frac[0])],
                            0.5 * (self.r_frac[1:] + self.r_frac[:-1]),
                            [1.0]])
        return np.diff(e) * self.radius

    @property
    def solidity(self):
        """Geometric solidity (area-weighted)."""
        return float(self.n_blades * np.sum(self.chord * self.dr)
                     / (math.pi * self.radius ** 2))

    @property
    def solidity_thrust_weighted(self):
        x = self.r_frac
        return float(3.0 * np.sum(self.n_blades * self.chord / (math.pi * self.radius)
                                  * x * x * self.dr / self.radius))

    @classmethod
    def joby(cls, radius=1.524, n_blades=5, n_el=12, twist_deg_per_R=-40.0,
             sigma_t=NASA_SIGMA_T, root_cutout=0.15):
        """The Joby blade as assumed here.

        Planform: the swept OpenVSP model's chord distribution (c/R at ten
        stations), scaled so the thrust-weighted solidity is NASA's 0.2284 --
        the value build_joby's calibrated power model uses, so this rotor and
        that one share a disk. The VSP planform alone gives 0.276.
        Twist: linear, -40 deg per radius. A tiltrotor blade is a compromise
        between hover (wants about -20) and cruise at J ~ 2 (wants about -45);
        the XV-15 carries -41 deg, non-linear. ASSUMED.
        """
        r_vsp = np.array([0.1, 0.2677, 0.4354, 0.6031, 0.6934, 0.7836, 0.8738,
                          0.9159, 0.9579, 1.0])
        c_vsp = np.array([0.163, 0.2954, 0.2241, 0.1782, 0.1528, 0.1019, 0.1019,
                          0.0917, 0.0917, 0.0764])
        edges = np.linspace(root_cutout, 1.0, n_el + 1)
        x = 0.5 * (edges[1:] + edges[:-1])
        c = np.interp(x, r_vsp, c_vsp) * radius
        tw = np.radians(twist_deg_per_R) * (x - 0.75)
        b = cls(radius=radius, n_blades=n_blades, r_frac=x, chord=c, twist=tw,
                source="chord: OpenVSP model planform; scaled to sigma_T")
        b.chord = c * sigma_t / b.solidity_thrust_weighted
        return b


def wing_induced_per_cl(points, span, area, x_qc, z_wing, n=60, core=0.10):
    """Vertical velocity the wing induces at each point, per unit (V * CL).

    A lifting line with an elliptic load, discretised into n horseshoe
    vortices along the quarter-chord line (straight, at x_qc, z_wing), with
    trailing legs running straight aft. OpenVSP frame: x aft, y right, z up.
    Returns w/(V CL), positive UP -- upwash ahead of the wing, downwash
    behind it. Points on a vortex line would be singular; a core radius of
    `core` metres regularises them (|r1 x r2|^2 + core^2 |r0|^2).

    Elliptic loading: CL = pi b Gamma0 / (2 V S), so Gamma(y)/(V CL) =
    (2S / (pi b)) sqrt(1 - (2y/b)^2).
    """
    P = np.asarray(points, float)
    s = 0.5 * span
    yb = np.linspace(-s, s, n + 1)
    yc = 0.5 * (yb[1:] + yb[:-1])
    # horseshoe k spans yb[k]..yb[k+1] and carries the midpoint circulation
    gk = (2.0 * area / (math.pi * span)) * np.sqrt(np.clip(1 - (yc / s) ** 2, 0, 1))
    out = np.zeros(len(P))
    for k in range(n):
        A = np.array([x_qc, yb[k], z_wing])
        B = np.array([x_qc, yb[k + 1], z_wing])
        for (p1, p2) in ((A + [1e4, 0, 0], A), (A, B), (B, B + [1e4, 0, 0])):
            r1 = P - p1
            r2 = P - p2
            r0 = p2 - p1
            cr = np.cross(r1, r2)
            cr2 = np.sum(cr * cr, axis=1) + (core * np.linalg.norm(r0)) ** 2
            n1 = np.linalg.norm(r1, axis=1)
            n2 = np.linalg.norm(r2, axis=1)
            k_ = ((r1 @ r0) / n1 - (r2 @ r0) / n2) / (4 * math.pi * cr2)
            out += gk[k] * (cr[:, 2] * k_)
    # The bound leg runs +y and trailing legs carry the circulation aft-to-
    # fore on the left and fore-to-aft on the right; with x aft and z up
    # that orientation gives downwash behind and upwash ahead for positive
    # lift. Checked in tests against the 2-D bound-vortex limit.
    return out


@dataclass
class RotorSet:
    """n rotors sharing a blade. Positions in BODY axes (x fwd, y right,
    z down) relative to whatever point the caller takes moments about.

    spin: +1 turns right-handed about the thrust axis, -1 left-handed.
    up_per_cl: wing-induced vertical air velocity at each hub per (V * CL),
        positive UP. Ahead of the wing this is upwash (raises the hub's
        angle of attack); behind it, downwash.
    """
    blade: Blade
    names: List[str]
    hubs_vsp: np.ndarray           # (n,3) OpenVSP frame, metres
    spin: np.ndarray               # (n,)
    up_per_cl: np.ndarray          # (n,)
    n_psi: int = 16
    t_max_n: float = 7000.0
    notes: List[str] = field(default_factory=list)
    hinges_vsp: Optional[np.ndarray] = None    # (n,3) tilt pivots; None = hubs

    def __post_init__(self):
        self.hubs_vsp = np.asarray(self.hubs_vsp, float)
        self.spin = np.asarray(self.spin, float)
        self.up_per_cl = np.asarray(self.up_per_cl, float)
        self._vi = None             # warm start for the inflow iteration
        if self.hinges_vsp is None:
            self.hinges_vsp = self.hubs_vsp.copy()
        self.hinges_vsp = np.asarray(self.hinges_vsp, float)
        psi = (np.arange(self.n_psi) + 0.5) * 2 * math.pi / self.n_psi
        self._cps, self._sps = np.cos(psi), np.sin(psi)

    @property
    def n(self):
        return len(self.names)

    @property
    def disk_area(self):
        return math.pi * self.blade.radius ** 2

    # ------------------------------------------------------------ build
    @classmethod
    def from_layout(cls, layout, blade: Optional[Blade] = None, spin=None):
        """Hubs from the mass Layout (mesh manifest), wing from its outline.

        Spin is ASSUMED mirror-symmetric and INBOARD-UP: seen from behind,
        the right-side rotors turn clockwise, so the blade on the inboard
        side of each disk rises. That is the sense that opposes the wingtip
        vortex and recovers some of its swirl (Miranda & Brennan, AIAA
        86-1802; Patterson & Bartlett 1987), and the usual choice for a tip-
        mounted propeller; Joby does not publish theirs. It is not a detail:
        the rotors' hub yawing moments and differential torque give Cn_p and
        Cl_r whose SIGN follows the spin, and with the opposite sense the
        bare airframe's roll-spiral pair becomes an unstable oscillation.
        `spin` overrides (per rotor, +1 = right-handed about the thrust).
        """
        blade = blade or Blade.joby()
        names = [h[0] for h in layout.hubs]
        P = np.array([[h[1], h[2], h[3]] for h in layout.hubs])
        if spin is None:
            # right side: right-handed about +x_body (thrust forward) is
            # clockwise seen from behind -> inboard blade moving up
            spin = np.where(P[:, 1] > 0, 1.0, -1.0)
        up = disk_average_induced(P, blade.radius, layout)
        hg = layout.hinges or {}
        H = np.array([hg.get(nm, (h[1], h[2], h[3])) for nm, h in zip(names, layout.hubs)])
        return cls(blade=blade, names=names, hubs_vsp=P, spin=np.asarray(spin, float),
                   up_per_cl=up, t_max_n=7000.0, hinges_vsp=H)

    def hubs_at_tilt(self, tilt):
        """(..., n, 3) hub positions, OpenVSP frame, with each unit swung
        about its hinge by `tilt` (scalar, (n,) or (B, n)). The same rotation
        prepare_vsp and the mesh exporter apply: about +y, taking the thrust
        axis (-1, 0, 0) -> (-cos t, 0, sin t)."""
        tau = np.asarray(tilt, float)
        tau = np.broadcast_to(tau, tau.shape[:-1] + (self.n,)) if tau.ndim else np.full(self.n, float(tau))
        d = self.hubs_vsp - self.hinges_vsp                     # (n,3)
        c, s_ = np.cos(tau), np.sin(tau)
        x = d[:, 0] * c + d[:, 2] * s_
        z = -d[:, 0] * s_ + d[:, 2] * c
        return self.hinges_vsp + np.stack([x, np.broadcast_to(d[:, 1], x.shape), z], axis=-1)

    def arms_body(self, cg_vsp, tilt=None):
        """(..., n, 3) hub positions relative to cg_vsp, body axes."""
        H = self.hubs_vsp if tilt is None else self.hubs_at_tilt(tilt)
        d = H - np.asarray(cg_vsp, float)
        return np.stack([-d[..., 0], d[..., 1], -d[..., 2]], axis=-1)

    @staticmethod
    def omega_by_speed(V):
        """Rotor speed against AIRSPEED, rad/s: the calibrated point-mass
        model's own schedule (dynamics.rotor_speed's regime-weighted blend of
        hover, transition and cruise rpm), tabulated once so the scalar and
        batched 6DoF share it. Rotor speed is an operating choice, not
        physics; flying both models on the same one is what makes their
        power comparable. ~1067 rpm in hover, 860 at 40 kt, 705 at 60 kt,
        587 in cruise."""
        tab = _rpm_table()
        return np.interp(np.asarray(V, float), tab[0], tab[1])

    @staticmethod
    def omega_schedule(tilt):
        """Scheduled rotor speed, rad/s: hover tip speed at tilt = 90 deg,
        55% of it at tilt = 0, as build_joby. tilt may be an array."""
        R = 1.524
        f = TIP_SPEED_CRUISE_FRAC + (1 - TIP_SPEED_CRUISE_FRAC) * np.sin(np.asarray(tilt))
        return TIP_SPEED_HOVER * f / R

    # ------------------------------------------------------------ loads
    def loads(self, v_hub_air, omega_body, Omega, theta75, tilt, rho,
              iters=None, warm=True, spin=None):
        """Forces and moments of every rotor, body axes.

        v_hub_air  (n,3) velocity of each hub RELATIVE TO THE LOCAL AIR
                   (wing-induced flow already removed by the caller)
        omega_body (3,) or (n,3)  airframe angular velocity p, q, r
        spin       (n,)  optional override of the set's spin senses. Any
                   number of rotors may be passed (a batch of aircraft is
                   just B*6 rotors); warm starting applies only when the
                   count is this set's own.
        Omega      (n,)  rotor speed, rad/s, >= 0
        theta75    (n,)  collective pitch at 0.75 R, rad
        tilt       (n,)  thrust-axis angle up from body +x, rad (0 cruise,
                         pi/2 hover), tilt about body y

        Returns dict: F (n,3) force on the airframe, M (n,3) moment about
        each hub, T (n,) thrust along the shaft, H (n,) in-plane force
        magnitude, P (n,) shaft power, vi (n,) mean induced velocity,
        CT (n,), mu (n,), lam (n,).
        """
        b = self.blade
        V = np.asarray(v_hub_air, float).reshape(-1, 3)
        n = V.shape[0]
        W = np.broadcast_to(np.asarray(omega_body, float), (n, 3))
        spin = self.spin if spin is None else np.broadcast_to(np.asarray(spin, float), (n,))
        warm = warm and n == self.n
        Om = np.broadcast_to(np.asarray(Omega, float), (n,))
        th = np.broadcast_to(np.asarray(theta75, float), (n,))
        tau = np.broadcast_to(np.asarray(tilt, float), (n,))
        R, A = b.radius, self.disk_area

        ct, st = np.cos(tau), np.sin(tau)
        t_hat = np.stack([ct, np.zeros(n), -st], axis=1)        # thrust axis
        e2 = np.tile([0.0, 1.0, 0.0], (n, 1))                   # body y
        e1 = np.cross(e2, t_hat)                                # in disk plane
        # e_psi = cos e1 + sin e2 ; t x e_psi = cos e2 - sin e1
        cps, sps = self._cps, self._sps
        epsi = (e1[:, None, :] * cps[None, :, None]
                + e2[:, None, :] * sps[None, :, None])          # (n,P,3)
        eperp = (e2[:, None, :] * cps[None, :, None]
                 - e1[:, None, :] * sps[None, :, None])
        eT = spin[:, None, None] * eperp                        # blade motion dir

        r = b.r_frac * R                                        # (E,)
        pos = epsi[:, None, :, :] * r[None, :, None, None]      # (n,E,P,3)
        # element velocity through the air, without induced flow
        vel = (V[:, None, None, :]
               + np.cross(np.broadcast_to(W[:, None, None, :], pos.shape), pos)
               + (Om * spin)[:, None, None, None]
               * r[None, :, None, None] * eperp[:, None, :, :])

        # momentum inflow
        V_ax = np.einsum("ij,ij->i", V, t_hat)                  # +ve: air in from front
        V_ip_vec = V - V_ax[:, None] * t_hat
        V_ip = np.linalg.norm(V_ip_vec, axis=1)
        e_w = np.where(V_ip[:, None] > 1e-6,
                       -V_ip_vec / np.maximum(V_ip, 1e-9)[:, None], 0.0)
        xw = np.einsum("npk,nk->np", epsi, e_w)                 # cos(psi - psi_w)
        xr = b.r_frac

        vtip = np.maximum(Om * R, 1e-6)
        theta = th[:, None] + b.twist[None, :]                  # (n,E)
        c = b.chord
        dr = b.dr
        vi = self._vi if (warm and self._vi is not None and len(self._vi) == n) \
            else np.sqrt(np.abs(V_ax) ** 2 / 4 + 400.0) - np.abs(V_ax) / 2
        iters = iters or (6 if warm and self._vi is not None else 25)
        mask = (xr <= b.tip_loss).astype(float)[None, :, None]
        # dT/dv for a linear lift curve: each element loses a0 * c * U_T
        # per unit of inflow. The Newton Jacobian; exactness is not needed.
        kT = 0.5 * rho * b.a0 * b.n_blades * np.sum(c * r * dr * (xr <= b.tip_loss)) * Om
        for it in range(iters):
            chi = np.arctan2(V_ip, np.maximum(V_ax + vi, 1e-3))
            kx = (15 * math.pi / 32) * np.tan(0.5 * np.clip(chi, 0, 1.45))
            vloc = vi[:, None, None] * (1 + kx[:, None, None]
                                        * xr[None, :, None] * xw[:, None, :])
            rel = vel + vloc[..., None] * t_hat[:, None, None, :]
            UT = np.einsum("nepk,npk->nep", rel, eT)
            UP = np.einsum("nepk,nk->nep", rel, t_hat)
            phi = np.arctan2(UP, UT)
            al = theta[:, :, None] - phi
            al = np.arctan2(np.sin(al), np.cos(al))
            # linear lift with a soft stall, flat plate beyond
            cl_lin = b.a0 * al
            cl_fp = 1.1 * np.sin(2 * al)
            w_st = 1.0 / (1.0 + np.exp((np.abs(cl_lin) - b.cl_max) * 8.0))
            cl = w_st * np.clip(cl_lin, -1.6, 1.6) + (1 - w_st) * cl_fp
            cd = w_st * (b.cd0 + b.cd2 * al * al) + (1 - w_st) * (0.1 + 1.8 * np.sin(al) ** 2)
            q = 0.5 * rho * (UT * UT + UP * UP)
            dL = q * c[None, :, None] * cl * dr[None, :, None] * mask
            dD = q * c[None, :, None] * cd * dr[None, :, None]
            cph, sph = np.cos(phi), np.sin(phi)
            dT = dL * cph - dD * sph                             # along t_hat
            dQ = dL * sph + dD * cph                             # against motion
            T = b.n_blades * dT.sum(axis=1).mean(axis=1)
            if it == iters - 1:
                break
            # Glauert momentum: g(v) = v - T / (2 rho A sqrt(V_ip^2 + (V_ax+v)^2)) = 0
            vh = np.sqrt(np.abs(T) / (2 * rho * A))
            den = np.maximum(np.sqrt(V_ip ** 2 + (V_ax + vi) ** 2), 0.3 * vh + 0.3)
            g = vi - T / (2 * rho * A * den)
            dg = 1 + kT / (2 * rho * A * den) + T * (V_ax + vi) / (2 * rho * A * den ** 3)
            step = -g / np.where(np.abs(dg) > 0.2, dg, 0.2)
            vi = vi + np.clip(step, -10.0, 10.0)
        resid = np.abs(g) if iters > 1 else np.zeros(n)
        if n == self.n:
            self._vi = vi.copy()

        dF = (dT[..., None] * t_hat[:, None, None, :]
              - dQ[..., None] * eT[:, None, :, :])               # (n,E,P,3)
        F = b.n_blades * dF.sum(axis=1).mean(axis=1)
        M = b.n_blades * np.cross(pos, dF).sum(axis=1).mean(axis=1)
        T = np.einsum("ij,ij->i", F, t_hat)
        H = np.linalg.norm(F - T[:, None] * t_hat, axis=1)
        Q = -np.einsum("ij,ij->i", M, t_hat) * spin              # drag torque
        P = Q * Om
        return {"F": F, "M": M, "T": T, "H": H, "P": P, "Q": Q, "vi": vi,
                "t_hat": t_hat, "CT": T / (rho * A * vtip ** 2),
                "mu": V_ip / vtip, "lam": (V_ax + vi) / vtip,
                "inflow_residual": float(np.max(resid))}

    def collective_for_thrust(self, T_req, v_hub_air, omega_body, Omega, tilt, rho):
        """Per-rotor collective giving thrust T_req (n,), on the ATTACHED
        branch. Thrust rises with pitch until the sections stall and then
        falls, so a thrust below the peak has two roots; the stalled one
        costs several times the power. Scan up from 10 deg below the 0.75 R
        inflow angle in 1 deg steps to the first crossing, then bisect in it.
        Rotors whose required thrust exceeds the attainable peak return the
        peak's pitch (the caller sees the shortfall in the thrust)."""
        n = self.n
        T_req = np.broadcast_to(np.asarray(T_req, float), (n,)).copy()
        V = np.asarray(v_hub_air, float).reshape(n, 3)
        Om = np.broadcast_to(np.asarray(Omega, float), (n,))
        tau = np.broadcast_to(np.asarray(tilt, float), (n,))
        V_ax = V[:, 0] * np.cos(tau) - V[:, 2] * np.sin(tau)
        vh = np.sqrt(np.abs(T_req) / (2 * rho * self.disk_area))
        phi75 = np.arctan2(V_ax + vh, 0.75 * Om * self.blade.radius)

        def f(x):
            return self.loads(V, omega_body, Om, x, tau, rho, iters=40,
                              warm=False)["T"] - T_req
        step = math.radians(1.0)
        lo = phi75 - math.radians(10)
        flo = f(lo)
        a, b = lo.copy(), lo.copy()
        found = np.zeros(n, bool)
        best, fbest = lo.copy(), flo.copy()
        x = lo
        for _ in range(40):
            x2 = x + step
            f2 = f(x2)
            hit = (~found) & (flo < 0) & (f2 >= 0)
            a = np.where(hit, x, a)
            b = np.where(hit, x2, b)
            found |= hit
            better = f2 > fbest
            best, fbest = np.where(better & ~found, x2, best), np.where(better, f2, fbest)
            if found.all():
                break
            x, flo = x2, f2
        fa = f(a)
        for _ in range(30):
            m = 0.5 * (a + b)
            fm = f(m)
            left = np.sign(fm) == np.sign(fa)
            a, fa = np.where(left, m, a), np.where(left, fm, fa)
            b = np.where(left, b, m)
        return np.where(found, 0.5 * (a + b), best)


_RPM_TAB = None


def set_rpm_schedule(kt, omega):
    """Install a rotor-speed schedule (airspeed kt -> rad/s), e.g. the
    least-power one from transition.corridor."""
    global _RPM_TAB
    _RPM_TAB = (np.asarray(kt, float) * 0.514444, np.asarray(omega, float))


def _rpm_table():
    """The least-power rotor-speed schedule along the conversion path if the
    vehicle report has computed one (build/report/<key>.json, transition
    block), else the point-mass model's own schedule."""
    global _RPM_TAB
    if _RPM_TAB is None:
        import json as _j
        import os as _o
        path = _o.path.join(_o.path.dirname(__file__), "..", "..", "..", "build", "report",
                            "jobys4evtol.json")
        try:
            with open(path) as fh:
                sch = (_j.load(fh).get("transition") or {}).get("min_power_schedule") or []
            if sch and all("omega" in q for q in sch):
                om = np.minimum.accumulate(np.array([q["omega"] for q in sch], float))
                _RPM_TAB = (np.array([q["kt"] for q in sch], float) * 0.514444, om)
                return _RPM_TAB
        except (OSError, ValueError):
            pass
        from ramsim.vehicle import build_joby
        from ramsim.vehicle.dynamics import regime_weights
        ac = build_joby("current").ac
        Vg = np.linspace(0.0, 120.0, 481)
        om = []
        for v in Vg:
            _, wv, wt, wc = regime_weights(ac, float(v))
            om.append((wv * ac.rpm_hover + wt * ac.rpm_transition + wc * ac.rpm_cruise)
                      * 2 * math.pi / 60)
        _RPM_TAB = (Vg, np.array(om))
    return _RPM_TAB


def disk_average_induced(hubs_vsp, radius, layout, n_ring=(1, 6, 12)):
    """Wing-induced vertical velocity per (V CL), averaged over each disk
    (cruise orientation: the disk in the y-z plane at the hub). Area-
    weighted rings at 0, 0.5 R and 0.85 R. A hub value alone would be wrong
    for the wingtip rotor, whose disk straddles the tip vortex."""
    H = np.asarray(hubs_vsp, float)
    pts, wts = [], []
    radii = (0.0, 0.5, 0.85)
    area_w = (0.15, 0.40, 0.45)
    for rr, nn, aw in zip(radii, n_ring, area_w):
        for k in range(nn):
            a = 2 * math.pi * (k + 0.5) / nn
            pts.append((0.0, rr * radius * math.cos(a), rr * radius * math.sin(a)))
            wts.append(aw / nn)
    pts, wts = np.array(pts), np.array(wts)
    P = (H[:, None, :] + pts[None, :, :]).reshape(-1, 3)
    w = wing_induced_per_cl(P, layout.wing_span, _wing_area(layout),
                            layout.moment_ref_x, layout.wing_z)
    return (w.reshape(len(H), -1) * wts[None, :]).sum(axis=1)


def _wing_area(layout):
    """Reference area of the wing in m^2 from the layout's MAC and span
    (S = MAC * b is exact for a trapezoid only to O(taper); good enough for
    the induced-flow gradient, which scales as S/b)."""
    return layout.mac * layout.wing_span
