"""
Six-degree-of-freedom rigid-body dynamics for the eVTOL.

    from ramsim.vehicle.sixdof import SixDOF
    m = SixDOF.from_table("jobys4evtol")
    tr = m.trim(v_air=57.6, alt_m=1524.0)        # 112 kt at 5000 ft
    A, B = m.linearize(tr)
    modes = m.modes(A)

WHAT THIS IS FOR, AND WHAT IT IS NOT

It is for attitude dynamics: trim, stability modes, control law design, and
short manoeuvre studies. It propagates twelve states and needs aerodynamic
derivatives to do it.

It is NOT the model the traffic simulation runs on. `ramsim.vehicle.dynamics`
already carries a calibrated point-mass performance model -- trim_solve,
rotor_power, available_shaft_power, Battery -- and the network simulation
evaluates it millions of times per run. This module does not replace any of
that and must not: the golden baseline pins 19 KPIs against it. The two sit
beside each other, and the division is deliberate:

    dynamics.EVTOLModel   energy, time, power, range     fast path, traffic
    sixdof.SixDOF         attitude, rates, handling      slow path, design

AXES AND SIGNS

Body axes: x forward, y right, z down. Euler angles in the usual 3-2-1 order.
Aerodynamic coefficients arrive from TableAero in STABILITY axes, where
Cl_beta < 0 and Cn_beta > 0 mean stable, and are rotated into body axes here.

WHERE THE NUMBERS COME FROM, AND WHAT IS WRONG WITH THEM

Everything aerodynamic is from the OpenVSP sweep via TableAero, which carries
its own caveats (`aero.caveats`). Three of them bite this module directly and
are repeated because they change what you may conclude:

  1. ONE FLIGHT CONDITION. The table is Mach 0.17, cruise tilt, 5000 ft.
     This module is therefore honest in WINGBORNE flight only. It will trim
     and linearise at other speeds, but the coefficients it uses were not
     solved there, and nothing in it models the transition.

  2. THE AIRFRAME'S RATE DERIVATIVES ARE LIFTING-SURFACE ONLY. Cn_r about
     -0.07 alone. With `rotors` the six disks add about nine times that, so
     power-on lateral damping is dominated by the rotor model and its
     assumptions (rigid blades, quasi-steady inflow, ASSUMED spin sense --
     Cn_p and Cl_r change sign with it). Power off, the lateral modes are
     pessimistic.

  3. THE INERTIA IS A UNIFORM-DENSITY ESTIMATE. Mass is spread through the
     enclosed volume, so the fuselage carries 70% of it. Every rotational
     frequency scales as 1/sqrt(I), so a 30% inertia error is a 14%
     frequency error, worst about the roll axis.

THE MOMENT REFERENCE IS NOT THE CG

The table's moments are about 25% MAC of the wing. This module transfers them
to the centre of gravity, because that is the only point rigid-body dynamics
can be written about. On the Joby table the CG is 0.40 MAC aft of the
reference, which takes the static margin from 0.55 to 0.15 -- the difference
between an aircraft that needs 46 degrees of ruddervator to trim and one that
needs about 7.

The CG itself comes from the uniform-density mass estimate, so it is no
better than that estimate. `x_cg_aft_of_ref_m` overrides it, and everything
downstream -- trim, static margin, short-period frequency -- moves with it.

ROTORS

Pass `rotors=RotorSet` (ramsim.vehicle.rotor; `MassResult.sixdof_kwargs()`
does by default) and the six rotors are resolved individually: each hub sees
its own velocity through the air -- body velocity, omega x arm, and the
wing's upwash or downwash -- and a blade-element model returns its force and
moment, which act at the hub. Collective pitch per rotor is then a control
input, trim solves a common collective instead of a thrust, and the
linearisation has one B column per rotor. That is what puts the rotors'
normal force (destabilising ahead of the CG), their rate damping, and
differential-collective control authority into the dynamics.

Without `rotors`, thrust is a magnitude and tilt applied at the CG, as before.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

__all__ = ["SixDOF", "State", "Controls", "TrimPoint", "SixDOFError"]

import numpy as np


def rotors_span(rotors, strips):
    """Wing span from the strips (the wing's own tip-to-tip extent)."""
    w = strips.P[strips.surface == 0]
    return float(w[:, 1].max() - w[:, 1].min())


def _wing_area(aero):
    return float(aero.S)

G = 9.80665


class SixDOFError(RuntimeError):
    pass


@dataclass
class State:
    """Twelve states, SI, body axes unless noted."""
    u: float = 0.0      # body forward velocity, m/s
    v: float = 0.0      # body lateral
    w: float = 0.0      # body down
    p: float = 0.0      # roll rate, rad/s
    q: float = 0.0      # pitch rate
    r: float = 0.0      # yaw rate
    phi: float = 0.0    # roll angle, rad
    theta: float = 0.0  # pitch angle
    psi: float = 0.0    # heading
    x: float = 0.0      # north, m
    y: float = 0.0      # east
    z: float = 0.0      # DOWN, so altitude is -z

    def vec(self):
        return [self.u, self.v, self.w, self.p, self.q, self.r,
                self.phi, self.theta, self.psi, self.x, self.y, self.z]

    @classmethod
    def from_vec(cls, v):
        return cls(*v)

    @property
    def V(self):
        return math.sqrt(self.u ** 2 + self.v ** 2 + self.w ** 2)

    @property
    def alpha(self):
        return math.atan2(self.w, self.u)

    @property
    def beta(self):
        V = self.V
        return math.asin(max(-1.0, min(1.0, self.v / V))) if V > 1e-6 else 0.0


@dataclass
class Controls:
    """Deflections in RADIANS, thrust in newtons, tilt in radians.

    With a rotor model: `collective` (rad at 0.75 R, scalar or one per
    rotor) replaces `thrust`; `omega_rotor` (rad/s, scalar or per rotor,
    None = scheduled with tilt); `tilt` may be scalar or per rotor."""
    deltas: dict = field(default_factory=dict)
    thrust: float = 0.0
    tilt: object = 0.0         # 0 = thrust along body +x, pi/2 = along -z
    collective: object = None
    omega_rotor: object = None


@dataclass
class TrimPoint:
    state: State
    controls: Controls
    residual: float
    alpha_deg: float
    converged: bool
    notes: list = field(default_factory=list)
    rotor: dict = field(default_factory=dict)   # per-rotor T, P at trim


class SixDOF:
    def __init__(self, aero, mass_kg=None, inertia=None, rho=None,
                 cg_m=None, x_cg_aft_of_ref_m=None, rotors=None, strips=None):
        self.aero = aero
        self.m = mass_kg if mass_kg is not None else aero.mass_kg
        if not self.m:
            raise SixDOFError("no mass: the table carries none and none was "
                              "given. Pass mass_kg.")
        I = inertia or aero.inertia_kg_m2
        for k in ("Ixx", "Iyy", "Izz"):
            if not I.get(k):
                raise SixDOFError("inertia %s missing or zero" % k)
        self.Ixx, self.Iyy, self.Izz = I["Ixx"], I["Iyy"], I["Izz"]
        self.Ixz = I.get("Ixz") or 0.0
        self.cg_m = cg_m or aero.cg_m
        self.rho = rho if rho is not None else self._rho_at(
            (aero.meta.get("conditions") or {}).get("altitude", 0.0) * 0.3048)

        # ---- moment reference transfer, which is not optional ----
        #
        # The table's moments are taken about 25% MAC of the wing, because
        # that is a convention the geometry alone can supply. They are NOT
        # about the centre of gravity, and a 6DoF model needs them to be.
        #
        # On the Joby table the CG sits 0.49 m -- 0.40 MAC -- AFT of that
        # reference. Trimming without the transfer asks the aircraft to fly
        # with a static margin of 0.55 MAC, which it answers by pulling 46
        # degrees of ruddervator: beyond any real surface's travel, and
        # obviously wrong only because a control deflection has a physical
        # limit to be compared against. The aerodynamic numbers themselves
        # give no such signal.
        #
        # Positive = CG aft of the reference = less statically stable.
        if x_cg_aft_of_ref_m is not None:
            self.dx_cg = float(x_cg_aft_of_ref_m)
            self.dx_cg_source = "given"
        else:
            self.dx_cg, self.dx_cg_source = self._cg_offset(aero)
        # Neutral point from the table reader, which includes the body
        # (Munk) correction when it is on; the sweep's own static_margin_MAC
        # is lattice-only.
        np_ref = getattr(aero, "np_aft_of_ref_mac", None)
        if np_ref is None:
            np_ref = aero._p.get("static_margin_MAC") or 0.0
        self.np_aft_of_ref_mac = np_ref
        # POWER-OFF static margin: airframe only. With rotors the margin
        # depends on the trim (thrust, rpm, alpha); see power_on().
        self.static_margin = np_ref - self.dx_cg / self.c_ref

        self.rotors = rotors
        if rotors is not None:
            to_m = (aero.meta.get("geometry") or {}).get("to_metres", 1.0)
            x_ref = (aero.meta.get("moment_reference") or {}).get("x", 0.0) * to_m
            z_cg = self.cg_m[2] if self.cg_m else float(rotors.hubs_vsp[:, 2].mean())
            self._ref_vsp = (x_ref, 0.0, z_cg)
            self._cg_vsp = (x_ref + self.dx_cg, 0.0, z_cg)
            self.arm = rotors.arms_body(self._cg_vsp)          # (n,3) about CG
            self.arm_ref = rotors.arms_body(self._ref_vsp)     # about the 25% MAC ref
            # rotors ahead of the CG get +, behind it -, in fore/aft differential collective
            self.fa_sign = np.where(self.arm[:, 0] > 0, 1.0, -1.0)
        self.lattice = None
        if strips is not None:
            if rotors is None:
                raise SixDOFError("the slipstream model needs the rotors")
            from ramsim.vehicle.slipstream import Lattice
            from ramsim.vehicle.rotor import wing_induced_per_cl
            self.strips = strips
            self.lattice = Lattice(strips, self._cg_vsp)
            # wing downwash at the tail strips, per (V * CL), +down (body z)
            wing_x = self._ref_vsp[0]
            up = wing_induced_per_cl(strips.P, rotors_span(rotors, strips), _wing_area(aero),
                                     wing_x, float(np.mean(strips.P[strips.surface == 0, 2])))
            self._dw_tail = np.where(strips.surface == 1, -up, 0.0)

    @property
    def c_ref(self):
        return self.aero.c

    @staticmethod
    def _cg_offset(aero):
        """How far aft of the table's moment reference the CG sits, metres.

        Both quantities are in the OpenVSP frame, where x runs AFT, so the
        difference is positive when the CG is behind the reference. The CG
        comes from the table's uniform-density mass estimate and inherits
        every caveat of it; pass x_cg_aft_of_ref_m to override.
        """
        ref = (aero.meta.get("moment_reference") or {}).get("x")
        cg = aero.cg_m
        if ref is None or not cg:
            return 0.0, ("no CG or moment reference in the table; moments "
                         "are left about 25% MAC and the trim will be wrong")
        to_m = (aero.meta.get("geometry") or {}).get("to_metres", 1.0)
        return cg[0] - ref * to_m, "from the table's uniform-density CG"

    @classmethod
    def from_table(cls, key_or_path, **kw):
        from ramsim.vehicle.aero.table import TableAero
        return cls(TableAero.load(key_or_path), **kw)

    @staticmethod
    def _rho_at(alt_m: float) -> float:
        """ISA density. Enough for a stability model; the table's own
        condition is what limits accuracy, not this."""
        T = 288.15 - 0.0065 * alt_m
        return 1.225 * (T / 288.15) ** (G / (0.0065 * 287.053) - 1.0)

    # ------------------------------------------------------------- forces
    def forces_moments(self, s: State, c: Controls, rho: Optional[float] = None):
        """Body-axis forces (N) and moments (N.m) at this state.

        Returns (X, Y, Z, L, M, N) plus the coefficient set, so a caller can
        see what the aero contributed rather than only the sum.
        """
        rho = self.rho if rho is None else rho
        V = s.V
        if V < 1e-3 and not getattr(self.aero, "wide", False):
            raise SixDOFError(
                "airspeed is %.3g m/s. This model is wingborne-only: with no "
                "dynamic pressure there is no aerodynamic force, and thrust "
                "vectoring at the CG produces no moment, so hover is not "
                "something it can represent." % V)
        a, b = s.alpha, s.beta
        qS = 0.5 * rho * V * V * self.aero.S

        co = self.aero.coeffs(a, b, deltas=c.deltas, clamp=True)
        d = self.aero.derivatives(a)

        # Non-dimensional rates. The conventional reduced forms, matching
        # what the derivatives were non-dimensionalised by.
        # (below 1 m/s the reduced rates are formed with 1 m/s: qS -> 0
        # anyway, so the rate moments vanish continuously into hover)
        Vr = max(V, 1.0)
        ph = s.p * self.aero.b / (2.0 * Vr)
        qh = s.q * self.aero.c / (2.0 * Vr)
        rh = s.r * self.aero.b / (2.0 * Vr)

        CL = co["CL"] + d["CL_q"] * qh
        CD = co["CD"]
        CY = co["CY"] + d["CY_p"] * ph + d["CY_r"] * rh
        Cl = co["Cl"] + d["Cl_p"] * ph + d["Cl_r"] * rh
        Cm = co["Cm"] + d["Cm_q"] * qh
        Cn = co["Cn"] + d["Cn_p"] * ph + d["Cn_r"] * rh

        # Transfer the moments from the table's 25%-MAC reference to the CG.
        # In body axes (x forward) the CG lies dx_cg FORWARD of... no: the
        # offset is measured in the OpenVSP frame where x is aft, so a
        # positive dx_cg puts the CG behind the reference, and the body-axis
        # separation is -dx_cg. Pitch: dCm = -(x_ref - x_cg)_body * Cz / c.
        if self.dx_cg:
            ca_, sa_ = math.cos(a), math.sin(a)
            Cz = -(CL * ca_ + CD * sa_)
            Cm += (self.dx_cg / self.aero.c) * (-Cz)
            Cn += (-self.dx_cg / self.aero.b) * CY

        # Stability axes -> body axes. Lift acts perpendicular to the
        # relative wind, drag along it, so both rotate with alpha.
        ca, sa = math.cos(a), math.sin(a)
        X_a = qS * (CL * sa - CD * ca)
        Z_a = qS * (-CL * ca - CD * sa)
        Y_a = qS * CY

        L_a = qS * self.aero.b * Cl
        M_a = qS * self.aero.c * Cm
        N_a = qS * self.aero.b * Cn

        if self.rotors is not None:
            Fr, Mr, ro = self._rotor_fm(s, c, rho, co["CL"])
            co = dict(co)
            co["rotor"] = ro
            X_t, Y_t, Z_t = Fr
            L_a, M_a, N_a = L_a + Mr[0], M_a + Mr[1], N_a + Mr[2]
        else:
            # Thrust, applied at the CG: no moment.
            X_t = c.thrust * math.cos(c.tilt)
            Y_t = 0.0
            Z_t = -c.thrust * math.sin(c.tilt)

        # Gravity, rotated into body axes.
        X_g = -self.m * G * math.sin(s.theta)
        Y_g = self.m * G * math.cos(s.theta) * math.sin(s.phi)
        Z_g = self.m * G * math.cos(s.theta) * math.cos(s.phi)

        return (X_a + X_t + X_g, Y_a + Y_t + Y_g, Z_a + Z_t + Z_g,
                L_a, M_a, N_a), co

    def _rotor_inputs(self, c: Controls, V=None):
        import numpy as np
        n = self.rotors.n
        tilt = np.broadcast_to(np.asarray(c.tilt, float), (n,))
        sched = (self.rotors.omega_schedule(tilt) if V is None
                 else np.full(n, float(self.rotors.omega_by_speed(V))))
        om = (sched if c.omega_rotor is None
              else np.broadcast_to(np.asarray(c.omega_rotor, float), (n,)))
        if c.collective is None:
            raise SixDOFError("this model resolves the rotors: give "
                              "Controls.collective (rad), not thrust")
        th = np.broadcast_to(np.asarray(c.collective, float), (n,))
        return tilt, om, th

    def _rotor_fm(self, s: State, c: Controls, rho, CL, about="cg"):
        """Total rotor force (body axes, N) and moment about the CG (or the
        25%-MAC reference), plus the per-rotor record. With strips, the
        slipstream's interference on the wing and V-tail is included."""
        rs = self.rotors
        tilt, om, th = self._rotor_inputs(c, s.V)
        if np.any(tilt != 0.0):
            arm = rs.arms_body(self._cg_vsp, tilt)
        else:
            arm = self.arm
        w = np.array([s.p, s.q, s.r])
        v = np.array([s.u, s.v, s.w])
        # each hub's velocity through the air: body velocity + omega x arm,
        # less the wing-induced flow there (upwash makes the hub see more
        # angle of attack: relative velocity gains +z, i.e. downward)
        vh = v[None, :] + np.cross(np.broadcast_to(w, arm.shape), arm)
        vh[:, 2] += rs.up_per_cl * CL * s.V
        out = rs.loads(vh, w, om, th, tilt, rho)
        F = out["F"].sum(axis=0)
        M = (out["M"] + np.cross(arm, out["F"])).sum(axis=0)
        if self.lattice is not None:
            from ramsim.vehicle.slipstream import lattice_loads
            lat = self.lattice
            U_cp = -(v[None, :] + np.cross(np.broadcast_to(w, lat.C.shape), lat.C))
            U_qc = -(v[None, :] + np.cross(np.broadcast_to(w, lat.P.shape), lat.P))
            dw = self._dw_tail * CL * s.V
            U_cp[:, 2] += dw
            U_qc[:, 2] += dw
            dF, dM, info = lattice_loads(lat, arm, out["t_hat"], out["vi"], out["Q"], rs.spin,
                                         rs.blade.radius, -vh, U_cp, U_qc, rho)
            F = F + dF
            M = M + dM
            out = dict(out)
            out["slip_F"], out["slip_M"] = dF, dM
        if about != "cg":
            r_c = self.arm_ref[0] - self.arm[0]          # CG relative to the reference
            M = M + np.cross(r_c, F)
        return F, M, out

    # ------------------------------------------------------------ dynamics
    def derivative(self, s: State, c: Controls) -> list:
        """State derivative. Standard rigid-body equations with a full
        inertia tensor including the Ixz cross term."""
        (X, Y, Z, L, M, N), _ = self.forces_moments(s, c)
        m = self.m
        du = X / m - G * 0 + s.r * s.v - s.q * s.w
        dv = Y / m + s.p * s.w - s.r * s.u
        dw = Z / m + s.q * s.u - s.p * s.v

        Ix, Iy, Iz, Ixz = self.Ixx, self.Iyy, self.Izz, self.Ixz
        den = Ix * Iz - Ixz ** 2
        dp = (Iz * L + Ixz * N
              - (Ixz * (Iy - Ix - Iz)) * s.p * s.q
              - (Iz * (Iz - Iy) + Ixz ** 2) * s.q * s.r) / den
        dr = (Ixz * L + Ix * N
              - (Ixz * (Iy - Ix - Iz)) * s.q * s.r
              - (Ix * (Ix - Iy) + Ixz ** 2) * s.p * s.q) / den
        dq = (M - (Ix - Iz) * s.p * s.r - Ixz * (s.p ** 2 - s.r ** 2)) / Iy

        tt, ct, st = math.tan(s.theta), math.cos(s.theta), math.sin(s.theta)
        if abs(ct) < 1e-6:
            raise SixDOFError("pitch is at +/-90 deg; Euler angles are "
                              "singular there. Use quaternions for that.")
        sp, cp = math.sin(s.phi), math.cos(s.phi)
        dphi = s.p + (s.q * sp + s.r * cp) * tt
        dtheta = s.q * cp - s.r * sp
        dpsi = (s.q * sp + s.r * cp) / ct

        cps, sps = math.cos(s.psi), math.sin(s.psi)
        dx = (s.u * ct * cps
              + s.v * (sp * st * cps - cp * sps)
              + s.w * (cp * st * cps + sp * sps))
        dy = (s.u * ct * sps
              + s.v * (sp * st * sps + cp * cps)
              + s.w * (cp * st * sps - sp * cps))
        dz = -s.u * st + s.v * sp * ct + s.w * cp * ct
        return [du, dv, dw, dp, dq, dr, dphi, dtheta, dpsi, dx, dy, dz]

    # ---------------------------------------------------------------- trim
    def trim(self, v_air: float, alt_m: float = 1524.0, gamma: float = 0.0,
             pitch_channel: Optional[str] = None,
             max_iter: int = 200, tilt: float = 0.0, pitch: str = "surface",
             delta_fixed: float = 0.0, x0=None, omega=None) -> TrimPoint:
        """Straight, wings-level, symmetric trim at this airspeed.

        Three unknowns -- angle of attack, thrust, and the pitch channel's
        deflection -- against three equations: forces along body x and z, and
        the pitching moment. Solved by Newton with a numerical Jacobian,
        which is reliable here because every residual is smooth in all three.

        With rotors: `tilt` (rad) sets the nacelles, the second unknown is a
        common collective, and `pitch` chooses the third: "surface" (the
        pitch channel's deflection) or "rotors" (fore/aft differential
        collective, + on rotors ahead of the CG, - behind, with the surface
        held at `delta_fixed`). In hover there is no dynamic pressure and
        only the rotors can trim pitch. At zero airspeed the first unknown is
        simply the pitch attitude.
        """
        aero = self.aero
        if pitch_channel is None:
            for cand in ("pitch", "elevator"):
                if cand in aero.channels:
                    pitch_channel = cand
                    break
        if pitch_channel is None:
            raise SixDOFError("no pitch channel in the table (%s)"
                              % ", ".join(aero.channels))
        rho = self._rho_at(alt_m)
        notes = []

        rot = self.rotors is not None

        use_rot = rot and pitch == "rotors"

        def ctl(T, de):
            if use_rot:
                return Controls(deltas={pitch_channel: delta_fixed},
                                collective=list(T + de * self.fa_sign), tilt=tilt,
                                omega_rotor=omega)
            if rot:
                return Controls(deltas={pitch_channel: de}, collective=T, tilt=tilt,
                                omega_rotor=omega)
            return Controls(deltas={pitch_channel: de}, thrust=T, tilt=0.0)

        def residual(x):
            a, T, de = x
            s = State(u=v_air * math.cos(a), w=v_air * math.sin(a),
                      theta=a + gamma)
            (X, Y, Z, L, M, N), _ = self.forces_moments(s, ctl(T, de), rho)
            return [X, Z, M]

        if rot:
            # collective at which the rotors carry a twelfth of the weight
            # (L/D 12) with the disk axial: a starting point only
            import numpy as np
            om = self.rotors.omega_by_speed(v_air) if omega is None else omega
            n = self.rotors.n
            T0 = self.m * G / n * (math.sin(tilt) + math.cos(tilt) / 12.0)
            th0 = self.rotors.collective_for_thrust(
                T0, np.tile([v_air, 0, 0], (n, 1)),
                np.zeros(3), om, np.full(n, tilt), rho)
            x = [math.radians(2.0), float(np.mean(th0)), 0.0]
            step = [1e-5, 1e-5, 1e-5]
        else:
            x = [math.radians(2.0), self.m * G / 12.0, 0.0]
            step = [1e-5, 1.0, 1e-5]
        if x0 is not None:
            x = list(x0)
        res = residual(x)
        for _ in range(max_iter):
            if max(abs(v) for v in res) < 1e-6:
                break
            J = []
            for j in range(3):
                xp = list(x)
                xp[j] += step[j]
                rp = residual(xp)
                J.append([(rp[i] - res[i]) / step[j] for i in range(3)])
            # Transpose into row-major and solve 3x3 by elimination.
            A = [[J[j][i] for j in range(3)] for i in range(3)]
            dx = _solve3(A, [-v for v in res])
            if dx is None:
                notes.append("Jacobian became singular; stopped early")
                break
            damp = 1.0
            for _ in range(20):
                xt = [x[k] + damp * dx[k] for k in range(3)]
                try:
                    rt = residual(xt)
                except Exception:                                # noqa: BLE001
                    damp *= 0.5
                    continue
                if max(abs(v) for v in rt) < max(abs(v) for v in res):
                    x, res = xt, rt
                    break
                damp *= 0.5
            else:
                notes.append("line search stalled")
                break

        a, T, de = x
        s = State(u=v_air * math.cos(a), w=v_air * math.sin(a),
                  theta=a + gamma)
        c = ctl(T, de)
        rotor = {}
        if rot:
            _, co = self.forces_moments(s, c, rho)
            ro = co["rotor"]
            rotor = {"collective_deg": math.degrees(T),
                     "pitch_mode": "rotors" if use_rot else "surface",
                     "fa_collective_deg": math.degrees(de) if use_rot else 0.0,
                     "tilt_deg": math.degrees(tilt), "x": [a, T, de],
                     "slip_F": [float(v) for v in ro.get("slip_F", np.zeros(3))],
                     "slip_M": [float(v) for v in ro.get("slip_M", np.zeros(3))],
                     "thrust_n": [float(t) for t in ro["T"]],
                     "power_w": [float(p) for p in ro["P"]],
                     "thrust_total_n": float(ro["T"].sum()),
                     "power_total_w": float(ro["P"].sum()),
                     "inplane_n": [float(h) for h in ro["H"]],
                     "omega": float(self.rotors.omega_by_speed(v_air) if omega is None else omega),
                     "CT": [float(x) for x in ro["CT"]]}
            c.thrust = rotor["thrust_total_n"]       # for display only
        worst = max(abs(v) for v in res)
        if a < aero.alpha_min or a > aero.alpha_max:
            notes.append("trim alpha %.1f deg is outside the swept range"
                         % math.degrees(a))
        # A control surface has travel. A trim that needs more than about 25
        # degrees is not a trim, and the aerodynamics alone will not say so.
        if not use_rot and abs(math.degrees(de)) > 25.0:
            notes.append(
                "trim needs %.0f deg of %s, beyond any realistic travel. "
                "Check the CG: moments are taken about %s, and the static "
                "margin here is %.2f MAC."
                % (math.degrees(de), pitch_channel, self.dx_cg_source,
                   self.static_margin))
        return TrimPoint(state=s, controls=c, residual=worst,
                         alpha_deg=math.degrees(a),
                         converged=worst < 1e-3, notes=notes, rotor=rotor)

    # --------------------------------------------------------- linearisation
    def linearize(self, tr: TrimPoint, eps=None):
        """A and B about a trim point, by central differences.

        Central rather than forward: the residuals are smooth and a one-sided
        difference on a quantity like Cm_q, which is itself interpolated,
        picks up the interpolation's kink.
        """
        import dataclasses
        x0 = tr.state.vec()
        chans = sorted(tr.controls.deltas) or []
        rot = self.rotors is not None
        if rot:
            n_r = self.rotors.n
            col = list(_as_list(tr.controls.collective, n_r))
            u0 = [tr.controls.deltas[k] for k in chans] + col
            self.input_names = chans + ["collective %s" % nm for nm in self.rotors.names]
        else:
            u0 = [tr.controls.deltas[k] for k in chans] + [tr.controls.thrust]
            self.input_names = chans + ["thrust"]
        if eps is None:
            eps = [1e-4] * 6 + [1e-5] * 3 + [1e-2] * 3

        def f(xv, uv):
            s = State.from_vec(xv)
            d = {k: uv[i] for i, k in enumerate(chans)}
            if rot:
                c = dataclasses.replace(tr.controls, deltas=d,
                                        collective=list(uv[len(chans):]))
            else:
                c = Controls(deltas=d, thrust=uv[len(chans)], tilt=tr.controls.tilt)
            return self.derivative(s, c)

        n = len(x0)
        A = [[0.0] * n for _ in range(n)]
        for j in range(n):
            xp, xm = list(x0), list(x0)
            xp[j] += eps[j]
            xm[j] -= eps[j]
            fp, fm = f(xp, u0), f(xm, u0)
            for i in range(n):
                A[i][j] = (fp[i] - fm[i]) / (2 * eps[j])

        B = [[0.0] * len(u0) for _ in range(n)]
        for j in range(len(u0)):
            du = 1e-5 if (j < len(chans) or rot) else 1.0
            up, um = list(u0), list(u0)
            up[j] += du
            um[j] -= du
            fp, fm = f(x0, up), f(x0, um)
            for i in range(n):
                B[i][j] = (fp[i] - fm[i]) / (2 * du)
        return A, B

    def modes(self, A, V=None) -> dict:
        """Classify the eigenvalues of A into the classical modes.

        Classification is by what each mode DOES, read off its eigenvector
        in physical units (u/V, alpha, beta in rad; rates rad/s; angles
        rad), not by frequency ordering -- which mislabels things as soon as
        a configuration is unconventional, and this one is: with the rotors
        the bare airframe is statically unstable, the short period splits
        into two real roots, and the phugoid couples with pitch into a
        single 'third oscillatory' mode.

        Names used (only those present are returned):
          short_period      oscillatory, alpha/q dominated, the faster one
          phugoid           oscillatory, speed/pitch-attitude exchange
          pitch_phugoid     the coupled oscillation when the short period
                            has split (static margin < 0)
          pitch_divergence / pitch_subsidence / heave_subsidence  real roots
                            (only when the short period has split)
          dutch_roll        the lateral oscillation (with most sideslip per bank)
          roll_spiral       a second lateral oscillation: roll and spiral coalesced
          roll_subsidence   fastest real lateral root
          spiral            slowest real lateral root
        Each record carries the eigenvector ('shape') so a mode can be drawn.
        """
        import numpy as np

        M = np.array(A)
        if V is None:
            V = 50.0
        names = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "z"]
        IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]
        LON = [0, 2, 4, 7, 11]      # u w q theta z
        LAT = [1, 3, 5, 6, 8]       # v p r phi psi
        out = {"eigenvalues": [complex(x) for x in np.linalg.eigvals(M)], "modes": []}
        # A symmetric trim decouples exactly; solving the blocks separately
        # stops near-equal lon/lat roots from mixing their eigenvectors.
        cpl = np.abs(M[np.ix_(LON, LAT)]).max() + np.abs(M[np.ix_(LAT, LON)]).max()
        blocks = ([("longitudinal", LON), ("lateral", LAT)]
                  if cpl < 1e-4 * max(np.abs(M).max(), 1.0) else [(None, list(range(12)))])
        sc = {0: 1 / V, 1: 1 / V, 2: 1 / V}
        for axis, idx in blocks:
            w, Vec = np.linalg.eig(M[np.ix_(idx, idx)])
            for i, ev in enumerate(w):
                if abs(ev) < 1e-4 or ev.imag < -1e-9:
                    continue                 # neutral (psi, x, y, z) or conjugate
                full = np.zeros(12, complex)
                full[idx] = Vec[:, i]
                vec = np.array([full[k] * sc.get(k, 1.0) for k in IDX])
                mag = np.abs(vec[:9])         # normalise on the 9 attitude/rate states
                if mag.sum() < 1e-12:
                    continue
                ref = vec[int(np.argmax(mag))]
                shape = {nm: [float(abs(vec[j]) / abs(ref)),
                              float(np.angle(vec[j] / ref, deg=True)) if abs(vec[j]) > 1e-12 else 0.0]
                         for j, nm in enumerate(names)}
                if axis is None:
                    ax = "longitudinal" if mag[[0, 2, 4, 7]].sum() > mag[[1, 3, 5, 6, 8]].sum() \
                        else "lateral"
                else:
                    ax = axis
                wn = float(abs(ev))
                zeta = float(-ev.real / wn) if wn > 1e-12 else float("nan")
                out["modes"].append({
                    "eigenvalue": complex(ev), "axis": ax,
                    "wn_rad_s": wn, "zeta": zeta,
                    "period_s": (2 * math.pi / abs(ev.imag)) if abs(ev.imag) > 1e-9 else None,
                    "halving_time_s": (math.log(2) / -ev.real) if ev.real < -1e-12 else None,
                    "doubling_time_s": (math.log(2) / ev.real) if ev.real > 1e-12 else None,
                    "stable": bool(ev.real < 0), "shape": shape})

        def m_(rec, nm):
            return rec["shape"][nm][0]
        osc = [m for m in out["modes"] if m["period_s"]]
        real = [m for m in out["modes"] if not m["period_s"]]
        named = {}
        lon_osc = sorted([m for m in osc if m["axis"] == "longitudinal"],
                         key=lambda m: -m["wn_rad_s"])
        lon_real = sorted([m for m in real if m["axis"] == "longitudinal"],
                          key=lambda m: m["eigenvalue"].real)
        # Four longitudinal states, so the ROOT STRUCTURE says which case
        # this is: two pairs = short period + phugoid; one pair and two real
        # roots = the short period has split (static margin < 0) and the
        # pair is the coupled pitch-phugoid.
        if len(lon_osc) >= 2:
            named["short_period"], named["phugoid"] = lon_osc[0], lon_osc[-1]
        elif len(lon_osc) == 1:
            named["pitch_phugoid" if len(lon_real) >= 2 else "phugoid"] = lon_osc[0]
        if "short_period" not in named and lon_real:
            pos = [m for m in lon_real if m["eigenvalue"].real > 0]
            if pos:
                named["pitch_divergence"] = max(pos, key=lambda m: m["eigenvalue"].real)
            neg = [m for m in lon_real if m["eigenvalue"].real < 0]
            if neg:
                named["pitch_subsidence"] = max(neg, key=lambda m: m_(m, "q"))
                rest = [m for m in neg if m is not named["pitch_subsidence"]]
                if rest:
                    named["heave_subsidence"] = rest[0]

        # Four lateral states, same idea: one pair + two real = dutch roll,
        # roll subsidence, spiral; two pairs = dutch roll (the one with more
        # sideslip per bank) + a coupled roll-spiral oscillation.
        lat_osc = sorted([m for m in osc if m["axis"] == "lateral"],
                         key=lambda m: -(m_(m, "v") / max(m_(m, "phi"), 1e-9)))
        lat_real = sorted([m for m in real if m["axis"] == "lateral"],
                          key=lambda m: m["eigenvalue"].real)
        if lat_osc:
            named["dutch_roll"] = lat_osc[0]
            if len(lat_osc) > 1:
                named["roll_spiral"] = lat_osc[1]
        if lat_real:
            named["roll_subsidence"] = lat_real[0]
            if len(lat_real) > 1:
                named["spiral"] = lat_real[-1]
        if len(lat_osc) == 0 and len(lat_real) >= 4:
            named["yaw_subsidence"] = lat_real[1]
        out["named"] = named
        return out

    # ------------------------------------------------------- rotor effects
    def rotor_increments(self, tr: TrimPoint, rho=None) -> dict:
        """What the rotors add to the airframe's derivatives at this trim,
        in the table's own coefficient form: forces on qS, moments on qSc
        or qSb, moments about the 25%-MAC reference (so they add straight
        onto TableAero.derivatives), rates non-dimensional as there. Body
        axes. Collective, rpm and tilt held at trim: the rotor's 'bare'
        response, before any governor or controller acts.

        Central differences on the rotor model alone; the wing-induced flow
        at each hub moves with alpha through CL_alpha, so the wing's upwash
        amplification is included."""
        if self.rotors is None:
            return {}
        rho = self.rho if rho is None else rho
        s0, c0 = tr.state, tr.controls
        V = s0.V
        a0 = s0.alpha
        S, b, cc = self.aero.S, self.aero.b, self.aero.c
        q = 0.5 * rho * V * V

        def coeffs(alpha=a0, beta=0.0, p=0.0, qq=0.0, r=0.0, dV=0.0):
            VV = V + dV
            st = State(u=VV * math.cos(alpha) * math.cos(beta), v=VV * math.sin(beta),
                       w=VV * math.sin(alpha) * math.cos(beta), p=p, q=qq, r=r)
            CL = self.aero.coeffs(alpha, beta, deltas=c0.deltas, clamp=True)["CL"]
            F, M, _ = self._rotor_fm(st, c0, rho, CL, about="ref")
            ca, sa = math.cos(alpha), math.sin(alpha)
            return {"CL": (F[0] * sa - F[2] * ca) / (q * S),
                    "CD": (-F[0] * ca - F[2] * sa) / (q * S),
                    "CX": F[0] / (q * S), "CY": F[1] / (q * S),
                    "Cl": M[0] / (q * S * b), "Cm": M[1] / (q * S * cc),
                    "Cn": M[2] / (q * S * b)}

        def d(key, h):
            hi, lo = coeffs(**{key: (a0 + h) if key == "alpha" else h}), \
                coeffs(**{key: (a0 - h) if key == "alpha" else -h})
            return {kk: (hi[kk] - lo[kk]) / (2 * h) for kk in hi}

        da = d("alpha", 1e-3)
        db = d("beta", 1e-3)
        hp, hq = 1e-3 * 2 * V / b, 1e-3 * 2 * V / cc
        dp = {k: v * 2 * V / b for k, v in d("p", hp).items()}
        dq = {k: v * 2 * V / cc for k, v in d("qq", hq).items()}
        dr = {k: v * 2 * V / b for k, v in d("r", hp).items()}
        # speed: dimensional, N per (m/s), at fixed collective and rpm --
        # the propeller's own thrust-speed droop, which damps the phugoid
        du = {k: v * q * S for k, v in d("dV", 0.05).items()}
        c00 = coeffs()
        dx_c = self.dx_cg / cc
        out = {
            "CL_alpha": da["CL"], "CD_alpha": da["CD"], "Cm_alpha": da["Cm"],
            "Cm_alpha_cg": da["Cm"] + dx_c * da["CL"],
            "CY_beta": db["CY"], "Cl_beta": db["Cl"], "Cn_beta": db["Cn"],
            "Cn_beta_cg": db["Cn"] - (self.dx_cg / b) * db["CY"],
            "Cl_p": dp["Cl"], "Cn_p": dp["Cn"], "CY_p": dp["CY"],
            "Cm_q": dq["Cm"], "CL_q": dq["CL"],
            "Cl_r": dr["Cl"], "Cn_r": dr["Cn"], "CY_r": dr["CY"],
            "X_u_N_per_mps": du["CX"], "Z_u_N_per_mps": -du["CL"],
            "CL0": c00["CL"], "Cm0": c00["Cm"], "CX0": c00["CX"],
            "V": V, "alpha_deg": math.degrees(a0),
        }
        return out

    def power_on(self, tr: TrimPoint) -> dict:
        """Neutral point and static margin with the rotors, at this trim.
        Uses the LOCAL airframe slopes at the trim alpha."""
        d = self.aero.derivatives(tr.state.alpha)
        ri = self.rotor_increments(tr) if self.rotors is not None else {}
        cla = d["CL_alpha"] + ri.get("CL_alpha", 0.0)
        cma = d["Cm_alpha"] + ri.get("Cm_alpha", 0.0)
        np_off = -d["Cm_alpha"] / d["CL_alpha"]
        np_on = -cma / cla
        h = self.dx_cg / self.aero.c
        return {"np_off": np_off, "np_on": np_on, "sm_off": np_off - h,
                "sm_on": np_on - h, "CL_alpha_on": cla, "Cm_alpha_ref_on": cma,
                "increments": ri}

    # ------------------------------------------------------------ analytic
    def short_period_estimate(self, v_air: float, alpha: float = 0.0) -> dict:
        """Short-period frequency and damping from the derivatives directly.

        An independent check on the linearisation: this uses the textbook
        two-degree-of-freedom approximation, the eigenvalue route uses the
        full twelve-state Jacobian, and they share no code. If they disagree
        by much, one of them is wrong.
        """
        d = self.aero.derivatives(alpha)
        rho, S, c = self.rho, self.aero.S, self.aero.c
        qS = 0.5 * rho * v_air ** 2 * S
        # Cm_alpha must be referred to the CG, exactly as forces_moments
        # does, or this is not a check on the same aircraft. About 25% MAC
        # the Joby table gives -3.22; about the CG, 0.40 MAC aft, it is
        # -3.22 + 0.40 x 5.84 = -0.88, and the short-period frequency that
        # follows differs by 35%.
        cm_a = d["Cm_alpha"] + (self.dx_cg / c) * d["CL_alpha"]
        Mq = qS * c * c * d["Cm_q"] / (2 * v_air * self.Iyy)
        Ma = qS * c * cm_a / self.Iyy
        Za = -qS * d["CL_alpha"] / (self.m * v_air)
        wn2 = Za * Mq - Ma
        if wn2 <= 0:
            return {"wn_rad_s": None, "zeta": None,
                    "note": "non-oscillatory: Cm_alpha is not negative "
                            "enough against the damping"}
        wn = math.sqrt(wn2)
        return {"wn_rad_s": wn, "zeta": -(Za + Mq) / (2 * wn),
                "period_s": 2 * math.pi / wn,
                "Mq": Mq, "M_alpha": Ma, "Z_alpha": Za,
                "Cm_alpha_about_cg": cm_a}


def _as_list(x, n):
    try:
        return [float(v) for v in x]
    except TypeError:
        return [float(x)] * n


def _solve3(A, b):
    """3x3 solve by Gaussian elimination with partial pivoting."""
    M = [list(A[i]) + [b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(col + 1, 3):
            f = M[r][col] / M[col][col]
            for k in range(col, 4):
                M[r][k] -= f * M[col][k]
    x = [0.0] * 3
    for r in (2, 1, 0):
        x[r] = (M[r][3] - sum(M[r][k] * x[k] for k in range(r + 1, 3))) \
            / M[r][r]
    return x
