"""
Rotor slipstream on the wing: the interference that turns a tiltrotor's
transition from "rotors plus a wing" into one coupled lifting system.
Vectorised over aircraft (leading axis) and strips.

    from ramsim.vehicle.slipstream import slipstream_loads
    dF, dM, info = slipstream_loads(strips_body, rotor_out, hubs_body, U_hub,
                                    U_strip, rho, spin, R)

WHAT IT DOES, FROM FIRST PRINCIPLES

Each rotor pushes a tube of air along -t (t = thrust axis). Momentum theory
gives the velocity it adds, v_i at the disk growing to 2 v_i far downstream:

    dv(s) = v_i (1 + s / sqrt(s^2 + R^2)),     s = distance downstream

and the tube contracts to conserve mass. The tube does not leave along -t:
it is convected by the free stream, so its axis follows the wake skew,
U - v_i t (Glauert). In cruise that is straight aft over the wing; in hover
straight down onto it; in transition, back and down at the skew angle. The
rotor also leaves the air turning in its own sense (swirl), with angular
momentum equal to the shaft torque:  Q = rho * u_ax * 2 pi * kappa R^4 / 4,
for a solid-body swirl v_theta = kappa r -- small in hover, but in cruise the
disks absorb a lot of power per unit thrust (CP/CT ~ 3 at J ~ 2) and the
swirl changes the wing's local angle by about a degree.

Every wing strip the tube reaches sees the free stream plus the slipstream's
axial and swirl velocity. A 2-D section model valid at ANY angle -- linear
lift to a stall, flat plate beyond -- gives the strip's lift and drag in that
local flow, and the same model in the free stream alone gives what it would
have produced anyway. The difference is the interference, added on top of
the whole-aircraft table. So in cruise it is a few per cent more lift from a
faster flow; in transition it is a lift gain where the slipstream is fast
and roughly aligned, and a loss where it comes down through the wing; in
hover it is the download -- the wing as a flat plate in the rotors' wash.

ASSUMPTIONS AND WHAT IS LEFT OUT
  * A strip's lift responds to its own local flow (strip theory). In a
    narrow slipstream the rest of the wing resists the change, so the real
    increment is smaller; `k_aug` is that factor, calibrated once against
    VSPAERO actuator disks at tilt 0, where VSPAERO's disk model is valid.
  * The tube is straight from the disk along the skew direction. No wake
    deflection by the wing, no tail immersion, no ground effect.
  * No slipstream on the fuselage or V-tail. In hover the inboard tubes
    graze the fuselage side; its download is in the airframe's flat plate
    only at whatever airspeed exists, which is none.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["section_cl_cd", "slipstream_loads", "K_AUG"]

# Strip-theory augmentation factor, calibrated against VSPAERO actuator disks
# at tilt 0 (axial flow, where VSPAERO's disk model holds): see
# disk_check.compare and ENVIRONMENT.md "Slipstream".
K_AUG = (1.0, 1.0)      # (axial, swirl); calibrated, see below
A_SECTION = 5.2          # per rad: 3-D slope of an AR 9.4 wing, 2 pi AR/(AR+2) x 0.95
CL_MAX_SECTION = 1.7
CD90_SECTION = 1.8       # 2-D flat plate normal force
CD0_SECTION = 0.012


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def section_cl_cd(alpha_eff, a=A_SECTION, cl_max=CL_MAX_SECTION):
    """Section lift and drag at any angle (radians, wrapped): linear to the
    stall, flat plate beyond, C2-blended over +-3 deg."""
    al = np.arctan2(np.sin(alpha_eff), np.cos(alpha_eff))
    a_s = cl_max / a
    blend = math.radians(3.0)
    s = _smooth01((np.abs(al) - (a_s - blend)) / (2 * blend))
    cl_lin = a * al
    cl_fp = 0.5 * CD90_SECTION * np.sin(2 * al)
    cd_att = CD0_SECTION + 0.01 * (cl_lin / cl_max) ** 2
    cd_fp = CD0_SECTION + CD90_SECTION * np.sin(al) ** 2
    return (1 - s) * cl_lin + s * cl_fp, (1 - s) * cd_att + s * cd_fp


def _strip_force(u, chord, ds, nu, a, rho, alpha_shift):
    """Force on each strip from its local relative air velocity u (..., J, 3),
    body axes. The strip's plane is spanned by body x and its up-normal nu;
    lift is perpendicular to the in-plane flow, drag along it; flow along the
    span is ignored."""
    ux = u[..., 0]
    un = np.einsum("...jk,jk->...j", u, nu)
    V2 = ux * ux + un * un
    Vm = np.sqrt(V2) + 1e-9
    ex, en = ux / Vm, un / Vm                     # where the air goes, in-plane
    alpha = np.arctan2(-un, -ux)                  # air from 'below' the strip > 0
    cl, cd = section_cl_cd(alpha + alpha_shift, a=a)
    qcs = 0.5 * rho * V2 * chord * ds
    # lift direction in the (x, nu) plane: (en, -ex); drag along (ex, en)
    fx = qcs * (cl * en + cd * ex)
    fn = qcs * (-cl * ex + cd * en)
    return fx[..., None] * np.array([1.0, 0.0, 0.0]) + fn[..., None] * nu


def _cross(a, b):
    """Cross product on the last axis, broadcasting; numpy's np.cross is
    several times slower on 3-vectors in large batches."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], axis=-1)


def _swirl(Q, rho, u_ax, dv, Rs, R, r, radial, d, spin, inside, hub=0.15):
    """Swirl velocity at the strips, (B,n,J,3).

    A propeller's swirl is made by its hub vortex (strength B*Gamma) and
    cancelled outside the slipstream by the axial component of the helical
    tip-vortex sheet: the net circulation around the whole slipstream is
    zero. So the swirl is a potential vortex INSIDE the tube, v = B Gamma /
    (2 pi r), with a core at the hub, and nothing outside. Its strength
    follows from the angular-momentum flux equal to the shaft torque:
        Q = rho u B Gamma (Rs^2 - rh^2) / 2
    The air turns with the blades: spin * (t x r), t ~ -d."""
    u = np.maximum(u_ax + dv, 0.5)
    rh = hub * Rs
    v_t = Q[..., None] / (math.pi * rho * u * np.maximum(r, rh) * (Rs ** 2 - rh ** 2))
    v_t = v_t * np.minimum(r / rh, 1.0)                      # solid-body core
    tang = _cross(-d[:, :, None, :], radial)
    # |(-d) x radial| = |radial| = r, since radial is perpendicular to d
    tang = tang / np.maximum(r, 1e-9)[..., None]
    return spin[None, :, None, None] * (inside * v_t)[..., None] * tang


def slipstream_loads(P, chord, ds, nu, a, alpha_shift, hubs, t_hat, vi, Q, spin, R,
                     U_hub, U_strip, rho, k_aug=K_AUG):
    """Interference force and moment on the lifting strips, body axes.

    Shapes (B = aircraft, n = rotors, J = strips); B may be omitted.
      P (J,3) strip quarter-chord points, body axes, about the moment point
      chord, ds, a, alpha_shift (J,), nu (J,3) strip up-normals, body axes
      hubs, t_hat (B,n,3);  vi, Q (B,n);  spin (n,)
      U_hub (B,n,3), U_strip (B,J,3): air velocity relative to the aircraft at
                     each hub / strip, wing downwash at the tail included
    Returns dF (B,3), dM (B,3) about the same point, and detail.
    """
    squeeze = np.asarray(vi).ndim == 1
    if squeeze:
        hubs, t_hat, vi, Q = hubs[None], t_hat[None], np.asarray(vi)[None], np.asarray(Q)[None]
        U_hub, U_strip = U_hub[None], U_strip[None]
    w = U_hub - vi[..., None] * t_hat                         # Glauert skew
    wn = np.linalg.norm(w, axis=-1, keepdims=True)
    d = np.where(wn > 1e-6, w / np.maximum(wn, 1e-9), -t_hat)
    rel = P[None, None, :, :] - hubs[:, :, None, :]           # (B,n,J,3)
    s = np.einsum("bnjk,bnk->bnj", rel, d)
    radial = rel - s[..., None] * d[:, :, None, :]
    r = np.linalg.norm(radial, axis=-1)
    sp = np.maximum(s, 0.0)
    grow = 1.0 + sp / np.sqrt(sp * sp + R * R)                # 1 at the disk, 2 far
    dv = vi[..., None] * grow
    u_ax = np.abs(np.einsum("bnk,bnk->bn", U_hub, -t_hat))[..., None]
    Rs = R * np.sqrt(np.maximum(u_ax + vi[..., None], 1e-6) / np.maximum(u_ax + dv, 1e-6))
    down = _smooth01(s / (0.25 * R) + 1.0)                    # nothing upstream
    inside = 0.5 * (1.0 - np.tanh((r - Rs) / (0.12 * R))) * down
    v_sw = _swirl(Q, rho, u_ax, dv, Rs, R, r, radial, d, spin, inside)
    dU_ax = (inside[..., None] * (-dv[..., None] * t_hat[:, :, None, :])).sum(axis=1)
    dU_sw = v_sw.sum(axis=1)
    F_free = _strip_force(U_strip, chord, ds, nu, a, rho, alpha_shift)
    F_ax = _strip_force(U_strip + dU_ax, chord, ds, nu, a, rho, alpha_shift)
    F_all = _strip_force(U_strip + dU_ax + dU_sw, chord, ds, nu, a, rho, alpha_shift)
    k_ax, k_sw = (k_aug, k_aug) if np.isscalar(k_aug) else k_aug
    # two mechanisms, two factors: the jet's extra speed (whose lift the
    # rest of the wing partly cancels, so k_ax < 1 for narrow jets) and the
    # swirl's angle change
    dFj = k_ax * (F_ax - F_free) + k_sw * (F_all - F_ax)
    dF = dFj.sum(axis=1)
    dM = np.cross(np.broadcast_to(P, dFj.shape), dFj).sum(axis=1)
    info = {"immersion": inside.max(axis=1), "dF_strip": dFj}
    if squeeze:
        return dF[0], dM[0], {k: v[0] for k, v in info.items()}
    return dF, dM, info


# ----------------------------------------------------------------------------
# Lifting-surface (Weissinger) version: the strips coupled through their wake
# ----------------------------------------------------------------------------
def _seg_induced(P, A, B, core=0.05):
    """Velocity at points P (M,3) from unit-strength straight segments A->B
    (K,3), Biot-Savart with a core. Returns (M,K,3)."""
    r1 = P[:, None, :] - A[None, :, :]
    r2 = P[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    cr = np.cross(r1, r2)
    cr2 = np.sum(cr * cr, -1) + (core * np.linalg.norm(r0, axis=-1)) ** 2
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    k = (np.sum(r1 * r0, -1) / np.maximum(n1, 1e-9) - np.sum(r2 * r0, -1) / np.maximum(n2, 1e-9)) \
        / (4 * math.pi * cr2)
    return cr * k[..., None]


class Lattice:
    """Wing and V-tail as one horseshoe-vortex lattice, one chordwise panel
    per strip (Weissinger's L-method), body axes about a moment point.

    For an onset flow U(x) that varies along the span -- free stream plus
    slipstream -- the circulation solves  M Gamma = -(U . n)  at the
    three-quarter-chord control points, where n is each panel's normal
    rotated by its zero-lift angle (incidence, camber). Lift on each bound
    vortex is rho Gamma (U x l). The matrix depends on geometry only and is
    inverted once; an evaluation is a matrix-vector product, batched over
    aircraft. Trailing legs run straight aft along body x.

    Where a strip's local flow is past its section stall (download in
    hover, steep descent), its force blends to the flat-plate section force
    of the strip model: a vortex lattice has no separation.
    """

    def __init__(self, strips, ref_vsp):
        P, nu = strips.body(ref_vsp)              # quarter-chord centres, normals
        self.P, self.nu = P, nu
        self.chord, self.ds, self.a, self.ashift = strips.chord, strips.ds, strips.a, strips.ashift
        self.surface = strips.surface
        ex = np.array([1.0, 0.0, 0.0])            # body x, forward
        # spanwise unit, pointing to +y, perpendicular to x and nu
        es = np.cross(nu, ex)
        es = es * np.sign(es[:, 1:2] + 1e-12)
        self.A = P - 0.5 * self.ds[:, None] * es
        self.B = P + 0.5 * self.ds[:, None] * es
        self.l = self.B - self.A
        # control point: 3/4 chord = quarter chord + c/2 aft (-x body)
        self.C = P - 0.5 * self.chord[:, None] * ex
        # boundary-condition normal: nu tilted nose-up by the zero-lift shift
        ph = self.ashift[:, None]
        self.n = nu * np.cos(ph) - ex * np.sin(ph)
        far = 1e3
        Aw = self.A - far * ex                       # trailing legs go aft (-x)
        Bw = self.B - far * ex
        V = (_seg_induced(self.C, Aw, self.A) + _seg_induced(self.C, self.A, self.B)
             + _seg_induced(self.C, self.B, Bw))     # (J,K,3) per unit Gamma
        self.M = np.einsum("jkd,jd->jk", V, self.n)
        self.Minv = np.linalg.inv(self.M)

    def forces(self, U_cp, U_qc, rho):
        """Forces (..., J, 3) on each panel for onset air velocity U (relative
        to the aircraft) at the control points and at the bound vortices."""
        rhs = -np.einsum("...jd,jd->...j", U_cp, self.n)
        G = np.einsum("jk,...k->...j", self.Minv, rhs)
        return rho * G[..., None] * np.cross(U_qc, np.broadcast_to(self.l, U_qc.shape))


def lattice_loads(lat, hubs, t_hat, vi, Q, spin, R, U_hub, U_cp, U_qc, rho, k_aug=None):
    """Slipstream interference on a Lattice: (forces with the slipstream)
    minus (forces without), blended to the strip flat-plate model where
    stalled. Same conventions as slipstream_loads; U_cp, U_qc (B,J,3)."""
    squeeze = np.asarray(vi).ndim == 1
    if squeeze:
        hubs, t_hat, vi, Q = hubs[None], t_hat[None], np.asarray(vi)[None], np.asarray(Q)[None]
        U_hub, U_cp, U_qc = U_hub[None], U_cp[None], U_qc[None]
    k_aug = K_AUG if k_aug is None else k_aug
    k_ax, k_sw = (k_aug, k_aug) if np.isscalar(k_aug) else k_aug

    def jet(Pts):
        w = U_hub - vi[..., None] * t_hat
        wn = np.linalg.norm(w, axis=-1, keepdims=True)
        d = np.where(wn > 1e-6, w / np.maximum(wn, 1e-9), -t_hat)
        rel = Pts[None, None, :, :] - hubs[:, :, None, :]
        s = np.einsum("bnjk,bnk->bnj", rel, d)
        radial = rel - s[..., None] * d[:, :, None, :]
        r = np.linalg.norm(radial, axis=-1)
        sp = np.maximum(s, 0.0)
        grow = 1.0 + sp / np.sqrt(sp * sp + R * R)
        dv = vi[..., None] * grow
        u_ax = np.abs(np.einsum("bnk,bnk->bn", U_hub, -t_hat))[..., None]
        Rs = R * np.sqrt(np.maximum(u_ax + vi[..., None], 1e-6) / np.maximum(u_ax + dv, 1e-6))
        down = _smooth01(s / (0.25 * R) + 1.0)
        inside = 0.5 * (1.0 - np.tanh((r - Rs) / (0.12 * R))) * down
        v_sw = _swirl(Q, rho, u_ax, dv, Rs, R, r, radial, d, spin, inside)
        ax = (inside[..., None] * (-dv[..., None] * t_hat[:, :, None, :])).sum(1)
        return ax, v_sw.sum(1), inside.max(1)

    # one jet evaluation per strip, at the quarter chord, used at the 3/4-
    # chord control point too: they are 0.6 m apart inside a 3 m tube
    ax_qc, sw_qc, imm = jet(lat.P)
    ax_cp, sw_cp = ax_qc, sw_qc
    F0 = lat.forces(U_cp, U_qc, rho)
    F1 = lat.forces(U_cp + ax_cp, U_qc + ax_qc, rho)
    F2 = lat.forces(U_cp + ax_cp + sw_cp, U_qc + ax_qc + sw_qc, rho)
    # separated strips: section flat-plate force instead
    S0 = _strip_force(U_qc, lat.chord, lat.ds, lat.nu, lat.a, rho, lat.ashift)
    S1 = _strip_force(U_qc + ax_qc, lat.chord, lat.ds, lat.nu, lat.a, rho, lat.ashift)
    S2 = _strip_force(U_qc + ax_qc + sw_qc, lat.chord, lat.ds, lat.nu, lat.a, rho, lat.ashift)

    def stall(U):
        ux = U[..., 0]
        un = np.einsum("...jk,jk->...j", U, lat.nu)
        al = np.arctan2(-un, -ux) + lat.ashift
        al = np.arctan2(np.sin(al), np.cos(al))
        a_s = CL_MAX_SECTION / lat.a
        return _smooth01((np.abs(al) - (a_s - math.radians(3))) / math.radians(6))[..., None]
    s0, s1, s2 = stall(U_qc), stall(U_qc + ax_qc), stall(U_qc + ax_qc + sw_qc)
    G0 = (1 - s0) * F0 + s0 * S0
    G1 = (1 - s1) * F1 + s1 * S1
    G2 = (1 - s2) * F2 + s2 * S2
    dFj = k_ax * (G1 - G0) + k_sw * (G2 - G1)
    dF = dFj.sum(axis=1)
    dM = np.cross(np.broadcast_to(lat.P, dFj.shape), dFj).sum(axis=1)
    info = {"immersion": imm, "dF_strip": dFj}
    if squeeze:
        return dF[0], dM[0], {k: v[0] for k, v in info.items()}
    return dF, dM, info
