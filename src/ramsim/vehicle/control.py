"""
Flight control for the batched 6DoF: from an ATC/vertiport advisory, through
a pilot, to every rotor and surface. Vectorised over aircraft.

    from ramsim.vehicle.assemble import assemble
    from ramsim.vehicle.control import ClosedLoop
    cl = ClosedLoop(assemble(), n=10, start="hover")
    cl.pilot.issue(0.0, i=..., kind="speed", value=112)       # kt
    hist = cl.run(240.0)

THE CHAIN
  advisory --pilot--> targets (V, h, psi) --outer loops--> attitude and force
  commands --inner loop (INDI)--> increments of 5 virtual controls --WLS
  allocation--> 15 effector commands --actuators--> the batched 6DoF.

PILOT (`Pilot`). Joby flies with a pilot on fly-by-wire under simplified
vehicle operations: the pilot does not close the inner loops, they set the
targets the flight computer flies. So the human is modelled where the human
acts -- in executing the advisory:
  * response delay, lognormal per advisory: median 5 s for the first, 2.5 s
    for one within 30 s of the last. These are ICAO's ACAS II standard pilot
    assumptions (Annex 10 Vol IV), used here as the literature default for
    every advisory; routine voice clearances are typically slower, and the
    medians are parameters.
  * targets entered in whole increments: heading 5 deg, speed 5 kt,
    altitude 100 ft.
  * vertical manoeuvre at up to 0.25 g (first) / 0.35 g (subsequent), as
    the same standard; turns at standard rate (3 deg/s, bank <= 25 deg);
    speed changes at <= 0.1 g; vertical speed <= 1000 ft/min.
  `Pilot(mode="autonomous")`: 0.5 s datalink latency, no rounding, same
  manoeuvre limits -- so the cost of the human shows as a difference.

OUTER LOOPS. Airspeed -> longitudinal acceleration. Altitude -> vertical
speed -> vertical acceleration. Together they make a desired specific force,
rotated into body axes. Low speed: the rotors make all of it. At wingborne
speed the wing makes the vertical part, so the vertical channel moves to
pitch attitude (flight-path angle with an integrator) and the rotors' z
command fades out, blended on airspeed. Heading: coordinated turns
(bank from turn rate) at speed; direct yaw-rate control in hover, where the
lateral velocity is held by bank.

INNER LOOP (INDI). Incremental nonlinear dynamic inversion on
nu = [f_x, f_z, p_dot, q_dot, r_dot] (body specific force and angular
acceleration): du = G+ (nu_cmd - nu_measured), applied to the actuators'
current positions. G is the 5 x 15 control effectiveness, by finite
differences of the batched model, refreshed at 5 Hz; INDI tolerates its
errors because it closes on measured acceleration. That is what lets one
law fly from hover, where only rotors act, to cruise, where surfaces do,
without gain tables.

ALLOCATION. Weighted least squares over 15 effectors -- six collectives, six
nacelle tilts, three surface channels (pitch, roll, yaw).
  * Row priority S = [0.5, 2, 3, 3, 1] on (f_x, f_z, p, q, r): attitude, then
    height, then speed, then yaw. A converting aircraft gives up deceleration
    before lift, and turns slowly rather than trade lift for yaw.
  * Effector cost: tilt x(1 + 5 clip((V - 35)/15)), collective
    x(1 + 3 clip((V - 45)/10)). Wingborne, the surfaces carry the moments;
    in the conversion band the ruddervator is still too weak to.
  * Null-space pull toward preferred positions: every nacelle at the
    scheduled tilt, the collectives equal, the surfaces at zero. It is
    projected on the rows tracking uses. (Surfaces once had no preference
    above 10 m/s; the pull then dragged them onto their stops in steady
    flight -- the stability study's first finding.)
    The f_z row drops out once the wing carries > 80% of the weight.
    Differential tilt therefore appears only where it is the cheapest
    moment, which in hover means yaw.
  * Bounds respected inside the solve. A collective or surface pushed past
    its bound (blade stall, thrust or power limit, surface stop) is frozen
    there, and the remaining error goes to the free effectors. Tilt bounds
    are not re-solved (the nacelles are too slow to take a redistribution).

ROTOR SPEED. The scheduled rpm (rotor.omega_by_speed) is the least-power
rpm of LEVEL trim, which leaves no thrust margin: in a climbing conversion
the forward rotors reach their blade-stall cap near 25 m/s and the aircraft
departed nose-down. A governor raises rpm, up to the hover rpm, while any
rotor's collective is within 4 deg of its stall cap, and relaxes it when
there is room (`Controller.governor`, state `f_rpm`). Level flight still
flies the least-power rpm.

FLIGHT-PATH FEEDFORWARD. The schedule's pitch attitude is a level-flight
one, so it fixes alpha; on a commanded climb the nose is raised by the
commanded flight-path angle (faded in over 20-30 m/s) so the wing keeps its
trim alpha instead of flying near zero lift while the rotors carry the
weight.

TILT SCHEDULE. The conversion corridor's least-power path (transition.py),
tilt against airspeed, as the allocator's preferred tilt -- not a hard
command, so it can deviate when it needs the force.

SENSORS (`Sensors`). Perfect by default. The realistic chain -- noise,
delay, angular acceleration differentiated from gyros, the synchronised INDI
filter -- is what the stability study (stability.py) tests against.

ACTUATORS. First-order lag with rate and position limits: collective 0.05 s,
40 deg/s; nacelle tilt 0.15 s, 7 deg/s (dynamics.py's nacelle rate);
surfaces 0.05 s, 60 deg/s, +-20 deg (the swept range).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from ramsim.vehicle.batch import BatchSixDOF

__all__ = ["Pilot", "Actuators", "Sensors", "Controller", "ClosedLoop", "tilt_schedule"]

G = 9.80665
KT = 0.514444
FT = 0.3048
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
D2R = math.pi / 180


# ----------------------------------------------------------------------------
def tilt_schedule(m=None, key="jobys4evtol"):
    """(kt, tilt deg, pitch attitude deg) along the least-power corridor path.
    From the report if it has been built, else computed (slow, ~2 min)."""
    path = os.path.join(ROOT, "build", "report", key + ".json")
    if os.path.exists(path):
        with open(path) as fh:
            T = (json.load(fh).get("transition") or {})
        sch = T.get("min_power_schedule")
    else:
        from ramsim.vehicle.transition import corridor
        sch = corridor(m)["min_power_schedule"]
    # the least-power cells on a 10-deg grid wander (70 at 20 kt, 80 at 30);
    # a controller wants a schedule that only ever tilts forward with speed
    out, lo = [], 90.0
    for s in sch:
        lo = min(lo, s["tilt_deg"])
        out.append((s["kt"], lo, s["theta_deg"]))
    return out


# ----------------------------------------------------------------------------
class Pilot:
    """Advisory -> targets, per aircraft. See the module docstring."""
    QUANT = {"heading": 5.0, "speed": 5.0, "alt": 100.0 * FT}

    def __init__(self, n, mode="human", seed=0, median_first=5.0, median_next=2.5,
                 sigma_ln=0.4, latency_auto=0.5):
        self.n, self.mode = n, mode
        self.rng = np.random.default_rng(seed)
        self.med = (median_first, median_next)
        self.sig = sigma_ln
        self.lat = latency_auto
        self.pending = []                 # (t_apply, i, kind, value)
        self.last_issue = np.full(n, -1e9)
        self.V = np.zeros(n)
        self.h = np.zeros(n)
        self.psi = np.zeros(n)
        self.a_v = np.full(n, 0.25 * G)   # vertical acceleration limit
        self.log = []

    def set(self, V=None, h=None, psi=None):
        if V is not None:
            self.V[:] = V
        if h is not None:
            self.h[:] = h
        if psi is not None:
            self.psi[:] = psi

    def issue(self, t, i, kind, value):
        """kind: 'speed' (kt), 'alt' (m), 'heading' (deg)."""
        for k in np.atleast_1d(i):
            if self.mode == "human":
                follow = t - self.last_issue[k] < 30.0
                med = self.med[1] if follow else self.med[0]
                d = float(med * np.exp(self.sig * self.rng.standard_normal()))
                q = self.QUANT[kind]
                v = round(value / q) * q
                self.a_v[k] = (0.35 if follow else 0.25) * G
            else:
                d, v = self.lat, value
            self.last_issue[k] = t
            self.pending.append((t + d, int(k), kind, v))
            self.log.append({"t_issue": t, "t_apply": t + d, "i": int(k), "kind": kind,
                             "asked": value, "set": v})

    def update(self, t):
        keep = []
        for (ta, k, kind, v) in self.pending:
            if ta <= t:
                if kind == "speed":
                    self.V[k] = v * KT
                elif kind == "alt":
                    self.h[k] = v
                else:
                    self.psi[k] = v * D2R
            else:
                keep.append((ta, k, kind, v))
        self.pending = keep
        return self.V, self.h, self.psi


# ----------------------------------------------------------------------------
class Actuators:
    """15 effectors: collective x6, tilt x6, surface channels (pitch, roll, yaw)."""
    def __init__(self, n_rot=6):
        nr = n_rot
        self.tau = np.array([0.05] * nr + [0.15] * nr + [0.05] * 3)
        self.rate = np.radians([40.0] * nr + [7.0] * nr + [60.0] * 3)
        self.lo = np.radians([-10.0] * nr + [-5.0] * nr + [-20.0] * 3)
        self.hi = np.radians([60.0] * nr + [95.0] * nr + [20.0] * 3)

    def step(self, u, u_cmd, dt):
        u_cmd = np.clip(u_cmd, self.lo, self.hi)
        rate = np.clip((u_cmd - u) / self.tau, -self.rate, self.rate)
        return np.clip(u + rate * dt, self.lo, self.hi)


# ----------------------------------------------------------------------------
class Sensors:
    """What the flight computer sees. The default is perfect: the true state,
    the true state derivative and the true nu, now -- the idealisation every
    scenario before the stability study used.

    The realistic chain, per 0.02 s frame:
      * noise: white, per sample, on body rates, attitude, velocity, height,
        vertical speed and specific force;
      * delay: every measurement is `delay` s old (whole frames);
      * angular acceleration DERIVED, as on a real aircraft: the difference
        of successive measured body rates (adds half a frame of lag and
        amplifies gyro noise by sqrt(2)/dt);
      * INDI filter: nu through a second-order low-pass (two equal first-
        order poles at `f_cut` rad/s). With `sync=True` the actuator position
        the increment is added to goes through the SAME delay and filter --
        the synchronisation every INDI implementation needs (Smeur et al.
        2016, Sieberling et al. 2010): the increment then compares a
        measured acceleration with the input that caused it.

    The sensor's memory is a flat per-aircraft vector (`state`), so the
    stability study can linearise through it.
    """
    NOISE = {"rate": 0.002, "att": 0.002, "vel": 0.05, "h": 0.2, "hdot": 0.1,
             "f": 0.05}          # 1-sigma per sample: rad/s, rad, m/s, m, m/s, m/s^2

    def __init__(self, n, dt=0.02, delay=0.0, f_cut=None, derived=False, sync=True,
                 noise=None, seed=0):
        self.n, self.dt = n, dt
        self.d = int(round(delay / dt))
        self.f_cut, self.derived, self.sync = f_cut, derived, sync
        self.noise = noise                   # None, or dict like NOISE (scaled)
        self.rng = np.random.default_rng(seed)
        self.a = 0.0 if f_cut is None else 1.0 - math.exp(-f_cut * dt)
        self.ny = 12 + 12 + 5 + 15           # X, Xd, nu, u
        self.ns = self.d * self.ny + (3 if derived else 0) + (40 if f_cut else 0)
        self.state = None

    @classmethod
    def typical(cls, n, dt=0.02, seed=0, noise=True, delay=0.02, f_cut=25.0, sync=True):
        """A plausible flight-computer chain: one frame (20 ms) of latency,
        angular acceleration from differentiated gyros, a 25 rad/s second-
        order INDI filter on nu and (synchronised) on the actuator positions,
        and MEMS-grade noise (NOISE)."""
        return cls(n, dt=dt, delay=delay, f_cut=f_cut, derived=True, sync=sync,
                   noise=dict(cls.NOISE) if noise else None, seed=seed)

    @property
    def perfect(self):
        return self.d == 0 and self.f_cut is None and not self.derived and self.noise is None

    def init(self, X, Xd, nu, u):
        y = np.concatenate([X, Xd, nu, u], axis=1)
        parts = [np.tile(y, (1, self.d))] if self.d else []
        if self.derived:
            parts.append(X[:, 3:6])
        if self.f_cut:
            parts += [nu, nu, u[:, :15], u[:, :15]]
        self.state = (np.concatenate(parts, axis=1) if parts
                      else np.zeros((X.shape[0], 0)))

    def draw(self, N):
        if self.noise is None:
            return None
        z = self.rng.standard_normal((N, 12 + 2 + 2))
        return z

    def measure(self, S, X, Xd, nu, u, z=None):
        """Pure: (sensor state, truth, noise draw) -> (X_m, Xd_m, nu_m, u0, S')."""
        X, Xd, nu = X.copy(), Xd.copy(), nu.copy()
        if z is not None:
            sg = self.noise
            X[:, 0:3] += sg["vel"] * z[:, 0:3]
            X[:, 3:6] += sg["rate"] * z[:, 3:6]
            X[:, 6:9] += sg["att"] * z[:, 6:9]
            X[:, 11] += sg["h"] * z[:, 11]
            Xd[:, 11] += sg["hdot"] * z[:, 12]
            nu[:, 0] += sg["f"] * z[:, 14]
            nu[:, 1] += sg["f"] * z[:, 15]
        y = np.concatenate([X, Xd, nu, u], axis=1)
        k, out = 0, []
        if self.d:
            buf = S[:, :self.d * self.ny]
            y_m = buf[:, :self.ny]
            out.append(np.concatenate([buf[:, self.ny:], y], axis=1))
            k = self.d * self.ny
        else:
            y_m = y
        Xm, Xdm, num, u0 = (y_m[:, :12], y_m[:, 12:24], y_m[:, 24:29].copy(), y_m[:, 29:44])
        if not self.sync:
            u0 = u
        if self.derived:
            prev = S[:, k:k + 3]
            num[:, 2:5] = (Xm[:, 3:6] - prev) / self.dt
            out.append(Xm[:, 3:6])
            k += 3
        if self.f_cut:
            a = self.a
            n1, n2 = S[:, k:k + 5], S[:, k + 5:k + 10]
            u1, u2 = S[:, k + 10:k + 25], S[:, k + 25:k + 40]
            n1 = n1 + a * (num - n1)
            n2 = n2 + a * (n1 - n2)
            u1 = u1 + a * (u0 - u1)
            u2 = u2 + a * (u1 - u2)
            num = n2
            u0 = u2 if self.sync else u
            out += [n1, n2, u1, u2]
        S2 = np.concatenate(out, axis=1) if out else S
        return Xm, Xdm, num, u0, S2


# ----------------------------------------------------------------------------
class Controller:
    """Outer loops + INDI + WLS allocation, vectorised over aircraft."""
    N_V = 5

    def __init__(self, b: BatchSixDOF, schedule, act: Actuators, yaw_tilt=True):
        self.b = b
        self.nr = b.n_rot
        self.act = act
        sc = np.array(schedule, float)
        self.s_kt, self.s_tilt, self.s_th = sc[:, 0], np.radians(sc[:, 1]), np.radians(sc[:, 2])
        nr = self.nr
        # effector cost: tilt is slow, so dear; surfaces cheap where they work
        self.W = np.array([1.0] * nr + [1.0] * nr + [0.5] * 3)
        # effector pattern: full effectors = P @ allocated effectors. With
        # yaw_tilt off the six nacelles move as ONE (common tilt only), so
        # hover yaw is left to torque and differential collective.
        ne = 2 * nr + 3
        if yaw_tilt:
            self.P = np.eye(ne)
        else:
            cols = [np.eye(ne)[:, k] for k in range(nr)]
            cols.append(np.r_[np.zeros(nr), np.ones(nr), np.zeros(3)])
            cols += [np.eye(ne)[:, k] for k in range(2 * nr, ne)]
            self.P = np.stack(cols, axis=1)
            self.W = np.r_[self.W[:nr], 3.0 * nr, self.W[2 * nr:]]
        # row weights of nu: attitude first, then height, then speed -- a
        # tiltrotor slowing down must keep its lift and give up deceleration
        # (yaw last: an aircraft short of yaw authority should turn slowly,
        # not trade lift for it)
        self.S = np.array([0.5, 2.0, 3.0, 3.0, 1.0])
        self.h_fd = np.radians([0.5] * nr + [0.5] * nr + [1.0] * 3)
        self.k_pref = 0.05
        self.k_loop = 1.0                      # loop-gain multiplier (margin studies)
        # the stability study's fixes, switchable so their effect can be shown
        self.resolve_surfaces = True           # re-solve surface saturation too
        self.surf_pref_zero = True             # surfaces prefer zero at every speed
        self.gamma_ff = True                   # pitch reference follows commanded path
        self.alpha_margin = 2.0 * D2R          # AoA protection: this far below stall
        # rotor-speed governor: the scheduled rpm is the LEAST-POWER rpm of
        # level trim; manoeuvring (a climbing conversion) needs thrust that
        # rpm cannot make below blade stall. The governor raises rpm, up to
        # the hover rpm, while any rotor's collective is within `rpm_headroom`
        # of its stall cap, and lets it fall back when there is room.
        self.governor = True
        self.rpm_headroom = 4.0 * D2R
        self.rpm_gain = (6.0, 2.0)             # 1/(rad s), raising / relaxing
        self.rpm_slew = 0.3                    # 1/s, on the scale factor
        self.f_rpm = None
        self.T_max = 7000.0                    # N per rotor (build_joby)
        self.P_lim = 0.95 * 6 * 236e3          # W, 95% of installed shaft power
        self.stall_margin = math.radians(10.0)
        self.gains = dict(K_V=0.35, a_lon=0.1 * G, K_h=0.3, vs_max=1000 * FT / 60,
                          K_hd=0.8, K_gam=1.2, K_igam=0.25, K_th=2.0, K_phi=2.0,
                          K_w=np.array([5.0, 5.0, 3.0]), K_psi=0.4, turn_rate=3.0 * D2R,
                          bank_max=25 * D2R, K_vy=0.3, K_psi_h=0.5, r_max_h=15 * D2R,
                          K_beta=1.0)
        self.Igam = None
        self.G = None

    # --- pieces -----------------------------------------------------------
    def U_of(self, u, f_rpm=None):
        nr = self.nr
        U = {"collective": u[:, :nr], "tilt": u[:, nr:2 * nr],
             "deltas": {"pitch": u[:, 2 * nr], "roll": u[:, 2 * nr + 1],
                        "yaw": u[:, 2 * nr + 2]}}
        if f_rpm is not None:
            U["omega_scale"] = f_rpm
        return U

    def nu_of(self, Xd, info):
        f = info["f_body"]
        return np.stack([f[:, 0], f[:, 2], Xd[:, 3], Xd[:, 4], Xd[:, 5]], axis=1)

    def effectiveness(self, X, u, rho=None, wind=None, f_rpm=None):
        """G (N, 5, 15) by forward differences of the batched model."""
        N, ne = u.shape
        Xr = np.tile(X, (ne + 1, 1))
        ur = np.tile(u, (ne + 1, 1))
        for k in range(ne):
            ur[(k + 1) * N:(k + 2) * N, k] += self.h_fd[k]
        rr = None if rho is None else np.tile(np.broadcast_to(rho, (N,)), ne + 1)
        wr = None if wind is None else np.tile(np.broadcast_to(wind, (N, 3)), (ne + 1, 1))
        fr = None if f_rpm is None else np.tile(np.broadcast_to(f_rpm, (N,)), ne + 1)
        Xd, info = self.b.derivative(Xr, self.U_of(ur, fr), rho=rr, info=True, wind=wr)
        nu = self.nu_of(Xd, info).reshape(ne + 1, N, self.N_V)
        Gm = (nu[1:] - nu[0][None]) / self.h_fd[:, None, None]      # (ne, N, 5)
        self.G = np.transpose(Gm, (1, 2, 0))
        return self.G

    def schedule(self, V):
        kt = V / KT
        return (np.interp(kt, self.s_kt, self.s_tilt), np.interp(kt, self.s_kt, self.s_th))

    def allocate(self, e, u, u_pref, row_w, V=None, lo=None, hi=None):
        """WLS increment for nu error e (N,5), row weights row_w (N,5), with
        a null-space pull toward u_pref, and SATURATION-AWARE: an effector the
        solution pushes past its bound (lo, hi: (N,15), stall cap and thrust/
        power protection included) is frozen there and the remaining error
        re-solved over the free ones (redistributed pseudo-inverse, two
        passes). Without this the allocator keeps asking a pinned rotor for
        more, the clip discards it, and the error is never handed to the
        effectors that could still move -- the rotors end up fighting.

        Nacelle tilt is cheap at low airspeed, where it is the only
        longitudinal and yaw effector, and dear at speed, where surfaces act
        faster (the nacelles move at 7 deg/s, and an inversion loop closed
        through a slow effector overshoots). Collective also grows dearer
        with speed: wingborne, differential collective is a pitch couple the
        ruddervator should carry, and a cheap one keeps re-opening a thrust
        split (inboard rotors braking, tail rotors near stall) at 1.6x the
        trim power."""
        N = e.shape[0]
        nr = self.nr
        full = self.P.shape[1] == self.P.shape[0]
        Gr = np.einsum("nvk,kj->nvj", self.G, self.P)            # reduced effectors
        Wf = np.tile(self.W, (N, 1))
        if V is not None and full:
            sp = np.clip((V - 35.0) / 15.0, 0.0, 1.0)[:, None]
            Wf[:, nr:2 * nr] *= 1.0 + 5.0 * sp
            Wf[:, :nr] *= (1.0 + 3.0 * np.clip((V - 45.0) / 10.0, 0.0, 1.0))[:, None]
        Wi0 = 1.0 / Wf
        Gw = Gr * (self.S[None, :, None] * row_w[:, :, None])
        Ga = Gr * (self.S[None, :] * (row_w > 0.2))[:, :, None]
        I5 = 1e-4 * np.eye(self.N_V)[None]

        def solve(Gx, Wi, ex):
            GWi = Gx * Wi[:, None, :]
            Mx = np.einsum("nik,njk->nij", GWi, Gx) + I5
            lam = np.linalg.solve(Mx, ex[..., None])[..., 0]
            return np.einsum("nik,ni->nk", GWi, lam)
        ew = e * self.S[None, :] * row_w
        du = solve(Gw, Wi0, ew)
        free = np.ones_like(Wi0, dtype=bool)
        at_hi = np.zeros_like(free)
        if full and lo is not None:
            fixed = np.zeros_like(du)
            for _ in range(2):
                u1 = u + fixed + du
                sat = free & ((u1 > hi + 1e-12) | (u1 < lo - 1e-12))
                sat[:, nr:2 * nr] = False        # tilt bounds are never re-solved
                if not self.resolve_surfaces:
                    sat[:, 2 * nr:] = False
                if not sat.any():
                    break
                at_hi |= sat & (u1 > hi)
                fixed = np.where(sat, np.clip(u1, lo, hi) - u, fixed)
                free &= ~sat
                # error left after the frozen moves, in weighted units
                e_left = ew - np.einsum("nvk,nk->nv", Gw, np.where(free, 0.0, fixed))
                du = solve(Gw, Wi0 * free, e_left)
            du = np.where(free, du, 0.0) + np.where(free, 0.0, fixed)
        # Null space for the preference pull: projected with every row that
        # tracking uses, so the pull never disturbs a tracked quantity. The
        # vertical-force row drops out once the wing carries the weight (the
        # pitch loop then holds height through alpha); keeping it would let
        # only the slow, costly nacelles hold f_z, and the pull would stall in
        # a rotor fight. The pull acts
        # over the free effectors, plus any pinned one the pull would move
        # AWAY from its bound (a rotor held at the stall cap must still be
        # free to come down).
        Pp = np.linalg.pinv(self.P)
        d = (u_pref - u) @ Pp.T
        ok = free | (at_hi & (d < 0)) | (~free & ~at_hi & (d > 0))
        Wn = Wi0 * ok
        GaWi = Ga * Wn[:, None, :]
        Ma = np.einsum("nik,njk->nij", GaWi, Ga) + I5
        d = d * ok
        lam2 = np.linalg.solve(Ma, np.einsum("nik,nk->ni", Ga, d)[..., None])[..., 0]
        dn = d - np.einsum("nik,ni->nk", GaWi, lam2)
        return (du + self.k_pref * dn) @ self.P.T

    # --- the law ------------------------------------------------------------
    def command(self, X, Xd, nu_meas, u, targets, a_v, dt, T_rotor=None, P_rotor=None,
                phi75=None, u0=None):
        """u: actuator positions now (bounds and preferences); u0: the
        positions the INDI increment is added to -- `u` itself with perfect
        sensors, the delayed/filtered copy with synchronised sensors."""
        g = self.gains
        if u0 is None:
            u0 = u
        N = X.shape[0]
        Vc, hc, psic = targets
        u_, v_, w_ = X[:, 0], X[:, 1], X[:, 2]
        p, q, r = X[:, 3], X[:, 4], X[:, 5]
        phi, th, psi = X[:, 6], X[:, 7], X[:, 8]
        h = -X[:, 11]
        V = np.sqrt(u_ ** 2 + v_ ** 2 + w_ ** 2)
        hdot = -Xd[:, 11]
        beta = np.arcsin(np.clip(v_ / np.maximum(V, 1.0), -1, 1))
        if self.Igam is None:
            self.Igam = np.zeros(N)
        # the wing's share of the vertical job: its MEASURED share of the
        # weight, q S CL(alpha) / W -- not airspeed, which would hand
        # altitude to the wing before the wing is lifting
        from ramsim.vehicle.batch import isa_rho
        alpha = np.arctan2(w_, u_)
        co_ = self.b.aero.coeffs_v(alpha, 0.0)
        CLw = co_["CL"] * (1.0 - co_["stall"])          # attached lift only
        Lw = 0.5 * isa_rho(h) * V * V * self.b.S * CLw
        w = np.clip(Lw / (self.b.mass * G), 0.0, 1.0) * np.clip((V - 20.0) / 10.0, 0.0, 1.0)
        wl = np.clip((V - 10.0) / 10.0, 0.0, 1.0)           # turn by bank vs yaw
        # longitudinal / vertical. The speed loop needs SIGNED forward speed
        # along the heading: in hover the aircraft can drift backwards, and
        # |V| would read that as forward speed and push it further back.
        cth_, sth_ = np.cos(th), np.sin(th)
        V_fwd = u_ * cth_ + (v_ * np.sin(phi) + w_ * np.cos(phi)) * sth_
        # conversion band (20-45 m/s): approach procedure -- decelerate at
        # 0.05 g and descend at no more than 40% of the normal rate, as eVTOL
        # approach profiles do; converting while descending fast stalls the
        # wing before the rotors have taken the weight
        conv = np.clip(np.minimum((V - 15.0) / 5.0, (50.0 - V) / 5.0), 0.0, 1.0)
        dec_lim = g["a_lon"] * (1.0 - 0.5 * conv)
        a_x = np.clip(g["K_V"] * (Vc - V_fwd), -dec_lim, g["a_lon"])
        p_hi = None
        if P_rotor is not None:
            p_hi = P_rotor.sum(axis=1) > self.P_lim
            a_x = np.where(p_hi, np.minimum(a_x, 0.0), a_x)      # power protection
        hdc = np.clip(g["K_h"] * (hc - h), -g["vs_max"] * (1.0 - 0.6 * conv), g["vs_max"])
        a_up = np.clip(g["K_hd"] * (hdc - hdot), -a_v, a_v)
        tilt_ff, th_ff = self.schedule(V)          # airspeed, not forward speed
        gam = np.arcsin(np.clip(hdot / np.maximum(V, 1.0), -1, 1))
        gamc = np.arcsin(np.clip(hdc / np.maximum(V, 1.0), -1, 1))
        on = w > 0.5
        self.Igam = np.where(on, np.clip(self.Igam + g["K_igam"] * (gamc - gam) * dt,
                                         -10 * D2R, 10 * D2R), self.Igam)
        # the schedule's pitch is a LEVEL-flight attitude, i.e. its alpha; on a
        # commanded climb or descent the wing keeps that alpha only if the
        # nose follows the commanded flight path (the command, not the
        # measured path, so this adds no feedback)
        if self.gamma_ff:
            fg = np.clip((V - 20.0) / 10.0, 0.0, 1.0)
            th_ff = th_ff + fg * np.clip(gamc, -10 * D2R, 10 * D2R)
        th_c = th_ff + w * (g["K_gam"] * (gamc - gam) + self.Igam)
        # angle-of-attack protection: never command the wing past its stall
        # (with 2 deg to spare); a pitch-up to hold altitude near the stall
        # would stall it and lose more altitude. Only where the wing is
        # flying (above 20 m/s); in hover alpha means nothing.
        a_lim = self.b.aero.alpha_stall - self.alpha_margin
        gam_p = np.clip(gam, -10 * D2R, 10 * D2R)        # no nose-down chase of a dive
        th_c = np.where(V > 20.0, np.minimum(th_c, gam_p + a_lim), th_c)
        th_c = np.clip(th_c, -15 * D2R, 15 * D2R)
        # lateral / directional
        dpsi = np.arctan2(np.sin(psic - psi), np.cos(psic - psi))
        psid = np.clip(g["K_psi"] * dpsi, -g["turn_rate"], g["turn_rate"])
        phi_turn = np.clip(np.arctan(V * psid / G), -g["bank_max"], g["bank_max"])
        r_turn = G * np.sin(phi) * np.cos(th) / np.maximum(V, 5.0) + g["K_beta"] * beta
        phi_hov = np.clip(-g["K_vy"] * v_ / G * 10.0, -10 * D2R, 10 * D2R)
        r_hov = np.clip(g["K_psi_h"] * dpsi, -g["r_max_h"], g["r_max_h"])
        phi_c = wl * phi_turn + (1 - wl) * phi_hov
        r_c = wl * r_turn + (1 - wl) * r_hov
        p_c = g["K_phi"] * (phi_c - phi)
        q_c = g["K_th"] * (th_c - th)
        dw = g["K_w"][None, :] * (np.stack([p_c, q_c, r_c], 1) - np.stack([p, q, r], 1))
        # desired specific force: (a_x, 0, -a_up) - g, level-heading frame -> body
        fx_e, fz_e = a_x, -a_up - G
        cth, sth, cph, sph = np.cos(th), np.sin(th), np.cos(phi), np.sin(phi)
        fbx = cth * fx_e - sth * fz_e
        fbz = cph * (sth * fx_e + cth * fz_e)
        nu_c = np.stack([fbx, fbz, dw[:, 0], dw[:, 1], dw[:, 2]], axis=1)
        e = nu_c - nu_meas
        # f_x always on the rotors; f_z only as far as the wing is not doing it
        # rotors keep at least 30% of the vertical job: altitude is never left
        # to a wing that is still building lift
        # gone once wingborne (the wing flies the load factor in a turn)
        floor = 0.3 * (1.0 - np.clip((V - 40.0) / 10.0, 0.0, 1.0))
        # and gone entirely at wingborne speed, whatever the measured share
        # reads (it misses tail and slipstream lift): there a vertical step
        # must come through pitch attitude. Left on, a 0.35 g climb command
        # made the allocator chase f_z with the ruddervator -- direct tail
        # lift, which pitches the nose DOWN -- and the aircraft departed.
        wb = 1.0 - np.clip((V - 45.0) / 10.0, 0.0, 1.0)
        row_w = np.stack([np.ones(N), np.maximum(1.0 - w, floor) * wb, np.ones(N), np.ones(N),
                          np.ones(N)], axis=1)
        nr = self.nr
        u_pref = u0.copy()                    # preferences relative to the INDI base
        u_pref[:, :nr] = u0[:, :nr].mean(axis=1, keepdims=True)
        u_pref[:, nr:2 * nr] = tilt_ff[:, None]
        # surfaces: no preference at speed (u_pref = u) -- they are cheap and
        # should simply carry the moment; pulling them to zero against an
        # equal-collective preference makes the rotors fight each other. At
        # low speed, where they do nothing, park them at zero.
        u_pref[:, 2 * nr:] = (0.0 if self.surf_pref_zero else
                              u0[:, 2 * nr:] * np.clip((V - 10.0) / 10.0, 0.0, 1.0)[:, None])
        # Effector bounds, which the allocator respects (see allocate):
        #  * blade stall: collective <= 0.75 R inflow angle + 10 deg. Beyond
        #    it thrust FALLS with pitch, and INDI, trusting the local slope,
        #    would settle on the stalled branch at several times the power.
        #  * a rotor at its thrust limit, or all rotors when total power is at
        #    its limit: no more collective than now.
        lo = np.tile(self.act.lo, (N, 1))
        hi = np.tile(self.act.hi, (N, 1))
        if phi75 is not None:
            hi[:, :nr] = np.minimum(hi[:, :nr], phi75 + self.stall_margin)
            if self.governor and self.f_rpm is not None:
                room = (phi75 + self.stall_margin - u[:, :nr]).min(axis=1)
                eh = self.rpm_headroom - room
                k = np.where(eh > 0, self.rpm_gain[0], self.rpm_gain[1])
                f_max = self.b.rs.omega_by_speed(0.0) / np.maximum(self.b.rs.omega_by_speed(V), 1.0)
                self.f_rpm = np.clip(self.f_rpm + np.clip(k * eh, -self.rpm_slew, self.rpm_slew) * dt,
                                     1.0, f_max)
        if T_rotor is not None:
            at_lim = T_rotor >= self.T_max
            if p_hi is not None:
                at_lim = at_lim | p_hi[:, None]
            hi[:, :nr] = np.where(at_lim, np.minimum(hi[:, :nr], u[:, :nr]), hi[:, :nr])
        hi = np.maximum(hi, np.minimum(u, hi + 1.0))      # never force an instant jump down
        du = self.allocate(e, u0, u_pref, row_w, V=V, lo=lo, hi=np.maximum(hi, lo))
        u_new = np.clip(u0 + self.k_loop * du, lo, np.maximum(hi, lo))
        return u_new, {"th_c": th_c, "phi_c": phi_c, "tilt_ff": tilt_ff, "w": w,
                       "nu_c": nu_c, "e": e, "row_w": row_w, "a_up": a_up, "hdc": hdc}


# ----------------------------------------------------------------------------
class ClosedLoop:
    """N aircraft, pilot + controller + actuators + batched 6DoF."""

    def __init__(self, m, n=1, start="hover", pilot_mode="human", seed=0, yaw_tilt=True,
                 rotor_model="map", slipstream="full", alt_m=0.0, V0=None, wind=None,
                 sensors=None, gust=None):
        self.m = m
        self.b = BatchSixDOF(m, rotor_model=rotor_model, slipstream=slipstream)
        self.act = Actuators(m.rotors.n)
        self.ctl = Controller(self.b, tilt_schedule(m), self.act, yaw_tilt=yaw_tilt)
        self.pilot = Pilot(n, mode=pilot_mode, seed=seed)
        nr = m.rotors.n
        if start == "hover":
            tr = m.trim(0.0, alt_m, tilt=math.pi / 2, pitch="rotors")
        else:
            V0 = V0 or 112 * KT
            tr = m.trim(V0, alt_m)
        X, U = BatchSixDOF.from_trim(tr, n, m.aero.channels, nr)
        X[:, 11] = -alt_m
        u = np.zeros((n, 2 * nr + 3))
        u[:, :nr] = U["collective"]
        u[:, nr:2 * nr] = U["tilt"]
        for k, ch in enumerate(("pitch", "roll", "yaw")):
            if ch in U["deltas"]:
                u[:, 2 * nr + k] = U["deltas"][ch]
        self.X, self.u, self.t = X, u, 0.0
        self.pilot.set(V=tr.state.V, h=alt_m, psi=0.0)
        self.n = n
        self.wind = None if wind is None else np.broadcast_to(np.asarray(wind, float), (n, 3)).copy()
        self.sensors = sensors if sensors is not None else Sensors(n)
        self.gust = gust                     # e.g. a dryden.Dryden; adds to wind
        self.ctl.Igam = np.zeros(n)
        self.ctl.f_rpm = np.ones(n)
        self._sensor_init()

    def _sensor_init(self):
        U = self.ctl.U_of(self.u, self.ctl.f_rpm)
        Xd, info = self.b.derivative(self.X, U, info=True, wind=self.wind)
        self.sensors.init(self.X, Xd, self.ctl.nu_of(Xd, info), self.u)

    def air_wind(self):
        if self.gust is None:
            return self.wind
        V = np.linalg.norm(self.X[:, :3], axis=1)
        g = self.gust.step(V, self.X[:, 8], -self.X[:, 11])
        return g if self.wind is None else self.wind + g

    def step_map(self, X, u, Igam, S, targets, a_v, dt, wind=None, z=None, f_rpm=None):
        """ONE closed-loop frame as a pure function of the loop's state
        (airframe X, actuator positions u, the flight-path integrator Igam,
        sensor memory S), with the effectiveness G held as it is. `run`
        uses it; the stability study finite-differences it."""
        b, ctl = self.b, self.ctl
        if f_rpm is None:
            f_rpm = np.ones(X.shape[0])
        U = ctl.U_of(u, f_rpm)
        Xd, info = b.derivative(X, U, info=True, wind=wind)
        nu = ctl.nu_of(Xd, info)
        Xm, Xdm, num, u0, S2 = self.sensors.measure(S, X, Xd, nu, u, z)
        ctl.Igam = Igam.copy()
        ctl.f_rpm = f_rpm.copy()
        u_cmd, aux = ctl.command(Xm, Xdm, num, u, targets, a_v, dt, T_rotor=info["T"],
                                 P_rotor=info["P"], phi75=info["phi75"], u0=u0)
        u2 = self.act.step(u, u_cmd, dt)
        f2 = ctl.f_rpm.copy()
        X2 = b.step(X, ctl.U_of(u2, f2), dt, wind=wind)
        return X2, u2, ctl.Igam.copy(), S2, (Xd, info, aux, f2)

    def run(self, T, dt=0.02, every=0.2, record=0.2, events=()):
        """events: list of (t, callable(cl)) fired once."""
        ctl = self.ctl
        n_eff = max(1, int(round(every / dt)))
        n_rec = max(1, int(round(record / dt)))
        ev = sorted(events, key=lambda e: e[0])
        hist = []
        steps = int(round(T / dt))
        for k in range(steps):
            while ev and ev[0][0] <= self.t + 1e-9:
                ev.pop(0)[1](self)
            wind = self.air_wind()
            if k % n_eff == 0 or ctl.G is None:
                ctl.effectiveness(self.X, self.u, wind=wind, f_rpm=ctl.f_rpm)
            tg = self.pilot.update(self.t)
            X0, u0_ = self.X, self.u
            z = self.sensors.draw(self.n)
            X2, u2, Ig, S2, (Xd, info, aux, f2) = self.step_map(
                self.X, self.u, ctl.Igam, self.sensors.state, tg, self.pilot.a_v, dt,
                wind=wind, z=z, f_rpm=ctl.f_rpm)
            if k % n_rec == 0:
                X = X0
                V = np.linalg.norm(X[:, :3], axis=1)
                hist.append({"t": self.t, "V": V.copy(), "h": -X[:, 11].copy(),
                             "psi": np.degrees(X[:, 8]), "theta": np.degrees(X[:, 7]),
                             "phi": np.degrees(X[:, 6]), "alpha": np.degrees(np.arctan2(X[:, 2], X[:, 0])),
                             "tilt": np.degrees(u0_[:, 6:12].mean(1)),
                             "tilt_diff": np.degrees(u0_[:, 6:12:2].mean(1) - u0_[:, 7:12:2].mean(1)),
                             "tilt_ff": np.degrees(aux["tilt_ff"]),
                             "coll": np.degrees(u0_[:, :6].mean(1)),
                             "pitch_s": np.degrees(u0_[:, 12]), "yaw_s": np.degrees(u0_[:, 14]),
                             "P_kW": info["P"].sum(1) / 1e3, "T_max": info["T"].max(1),
                             "f_rpm": ctl.f_rpm.copy(),
                             "Vc": tg[0].copy(), "hc": tg[1].copy(), "psic": np.degrees(tg[2])})
            self.X, self.u, ctl.Igam, self.sensors.state, ctl.f_rpm = X2, u2, Ig, S2, f2
            self.t += dt
            if not np.all(np.isfinite(self.X)):
                break
        out = {k: np.array([h[k] for h in hist]) for k in hist[0]}
        return out
