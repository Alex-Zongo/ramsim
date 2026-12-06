"""
Closed-loop stability of the controlled aircraft: is the 6DoF + flight
control stable, by how much, and what breaks it first.

The flight computer runs in 0.02 s frames, so the controlled aircraft IS a
discrete map, z_{k+1} = F(z_k), with z the airframe state (less x, y, which
nothing feeds back), the 15 actuator positions, the flight-path integrator
and the sensor memory (delay line, filters). This module

  * flies the closed loop to an equilibrium at each airspeed (the controller's
    own trim, including where it parks the effectors) and polishes it with
    Newton on z = F(z);
  * linearises F there by central differences -- every piece of the loop at
    once, allocation, saturation logic and sensor chain included, with the
    effectiveness G held (at an equilibrium the INDI error is zero, so a
    change in G moves nothing to first order);
  * reads the eigenvalues as continuous modes, s = ln(lambda)/dt, and names
    each by its participation factors (which states it lives in);
  * finds margins: how much the loop gain can grow or shrink (all 15
    effector channels together, at the actuator input) and how much sensor
    delay it takes before an eigenvalue leaves the unit circle.

    from ramsim.vehicle.assemble import assemble
    from ramsim.vehicle import stability
    pts = stability.equilibria(assemble())          # ~2 min
    res = [stability.analyse(p) for p in pts]
"""
from __future__ import annotations

import math

import numpy as np

from ramsim.vehicle.control import ClosedLoop, Pilot, Sensors, KT

__all__ = ["equilibria", "linearize", "modes", "margins", "analyse", "GROUPS"]

XK = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]          # airframe states kept (not x, y)
# state groups for naming modes
GROUPS = {"u": "speed", "w": "heave", "q": "pitch", "theta": "pitch", "h": "height",
          "v": "sideslip", "p": "roll", "phi": "roll", "r": "yaw", "psi": "heading"}
XNAMES = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "h"]


# ----------------------------------------------------------------------------
def _layout(cl):
    ns = cl.sensors.state.shape[1]
    return {"X": 10, "u": 15, "I": 2, "S": ns, "n": 27 + ns}


def _pack(cl, i=None):
    X, u, Ig, f, S = cl.X, cl.u, cl.ctl.Igam, cl.ctl.f_rpm, cl.sensors.state
    if i is not None:
        X, u, Ig, f, S = X[i:i + 1], u[i:i + 1], Ig[i:i + 1], f[i:i + 1], S[i:i + 1]
    return np.concatenate([X[:, XK], u, Ig[:, None], f[:, None], S], axis=1)


def _unpack(Z, X_ref):
    N = Z.shape[0]
    X = np.tile(X_ref, (N, 1))
    X[:, XK] = Z[:, :10]
    return X, Z[:, 10:25], Z[:, 25], Z[:, 26], Z[:, 27:]


def _F(cl, i, Z, dt=0.02):
    """The frame map for a batch of perturbed states of aircraft i."""
    N = Z.shape[0]
    X, u, Ig, f, S = _unpack(Z, cl.X[i])
    ctl = cl.ctl
    G_save, Ig_save, f_save = ctl.G, ctl.Igam, ctl.f_rpm
    ctl.G = np.repeat(G_save[i:i + 1], N, axis=0)
    tg = tuple(np.full(N, a[i]) for a in (cl.pilot.V, cl.pilot.h, cl.pilot.psi))
    a_v = np.full(N, cl.pilot.a_v[i])
    wind = None if cl.wind is None else np.repeat(cl.wind[i:i + 1], N, axis=0)
    try:
        X2, u2, Ig2, S2, aux = cl.step_map(X, u, Ig, S, tg, a_v, dt, wind=wind, f_rpm=f)
    finally:
        ctl.G, ctl.Igam, ctl.f_rpm = G_save, Ig_save, f_save
    return np.concatenate([X2[:, XK], u2, Ig2[:, None], aux[3][:, None], S2], axis=1)


def _eps(lay):
    e = np.r_[[1e-4] * 3, [1e-5] * 3, [1e-5] * 3, 1e-3, [1e-5] * 15, 1e-6, 1e-6]
    return np.r_[e, np.full(lay["S"], 1e-5)]


def linearize(cl, i=0, dt=0.02):
    """(Phi, z0, F(z0)): the frame-map Jacobian of aircraft i by central
    differences, one batched call."""
    lay = _layout(cl)
    z0 = _pack(cl, i)[0]
    n = z0.size
    h = _eps(lay)
    Z = np.tile(z0, (2 * n + 1, 1))
    for k in range(n):
        Z[1 + k, k] += h[k]
        Z[1 + n + k, k] -= h[k]
    F = _F(cl, i, Z, dt)
    Phi = (F[1:n + 1] - F[n + 1:]).T / (2 * h[None, :])
    return Phi, z0, F[0]


def _set(cl, i, z):
    X, u, Ig, f, S = _unpack(z[None], cl.X[i])
    cl.X[i], cl.u[i], cl.ctl.Igam[i], cl.ctl.f_rpm[i] = X[0], u[0], Ig[0], f[0]
    if S.shape[1]:
        cl.sensors.state[i] = S[0]


def polish(cl, i, iters=4, dt=0.02):
    """Newton on z = F(z) for aircraft i (least squares: a disengaged
    integrator is a neutral state)."""
    res = None
    for _ in range(iters):
        cl.ctl.effectiveness(cl.X[i:i + 1], cl.u[i:i + 1], wind=None if cl.wind is None
                             else cl.wind[i:i + 1], f_rpm=cl.ctl.f_rpm[i:i + 1])
        G1 = cl.ctl.G
        cl.ctl.G = np.repeat(G1, cl.n, axis=0) if cl.n > 1 else G1
        Phi, z0, F0 = linearize(cl, i, dt)
        r = F0 - z0
        res = float(np.abs(r[:10]).max())
        dz = np.linalg.lstsq(Phi - np.eye(z0.size), -r, rcond=1e-8)[0]
        _set(cl, i, z0 + dz)
    return res


# ----------------------------------------------------------------------------
def equilibria(m, hover_speeds=(0, 5, 10, 15, 20, 25, 30, 35, 40, 45),
               cruise_speeds=(50, 112 * KT, 65, 72, 80, 170 * KT), settle=100.0,
               alt_cruise=460.0):
    """Closed-loop equilibria: hover-start aircraft accelerate to each low
    speed at constant height, cruise-start ones change speed at 460 m; both
    then hold. Returns a list of single-aircraft ClosedLoops parked there."""
    out = []
    for start, sp, alt in (("hover", hover_speeds, 0.0), ("cruise", cruise_speeds, alt_cruise)):
        sp = np.asarray(sp, float)
        if sp.size == 0:
            continue
        cl = ClosedLoop(m, n=len(sp), start=start, pilot_mode="autonomous", alt_m=alt)
        cl.pilot.V[:] = sp
        cl.pilot.h[:] = alt
        V0 = 0.0 if start == "hover" else 112 * KT
        cl.run(float(np.abs(sp - V0).max() / (0.1 * 9.81)) + settle, record=5.0)
        for i, v in enumerate(sp):
            c1 = ClosedLoop.__new__(ClosedLoop)
            c1.__dict__.update(cl.__dict__)
            c1.X, c1.u = cl.X[i:i + 1].copy(), cl.u[i:i + 1].copy()
            c1.n = 1
            c1.ctl = _clone_ctl(cl.ctl)
            c1.ctl.Igam = cl.ctl.Igam[i:i + 1].copy()
            c1.ctl.f_rpm = cl.ctl.f_rpm[i:i + 1].copy()
            c1.pilot = Pilot(1, mode="autonomous")
            c1.t = 0.0
            c1.pilot.set(V=v, h=alt, psi=0.0)
            c1.wind = None
            c1.sensors = Sensors(1)
            c1._sensor_init()
            c1.V_target = float(v)
            c1.residual = polish(c1, 0)
            out.append(c1)
    return out


def _clone_ctl(ctl):
    import copy
    c = copy.copy(ctl)
    c.G = None
    return c


def with_sensors(cl, sensors):
    """Copy of a parked single-aircraft loop with a different sensor chain,
    its memory initialised at the equilibrium."""
    c = ClosedLoop.__new__(ClosedLoop)
    c.__dict__.update(cl.__dict__)
    c.X, c.u = cl.X.copy(), cl.u.copy()
    c.ctl = _clone_ctl(cl.ctl)
    c.ctl.Igam = cl.ctl.Igam.copy()
    c.ctl.f_rpm = cl.ctl.f_rpm.copy()
    c.ctl.effectiveness(c.X, c.u, f_rpm=c.ctl.f_rpm)
    c.sensors = sensors
    c._sensor_init()
    return c


# ----------------------------------------------------------------------------
def _groups_of(lay):
    g = [GROUPS[n] for n in XNAMES]
    g += ["collective"] * 6 + ["tilt"] * 6 + ["surface"] * 3 + ["integrator", "rpm"]
    g += ["sensor"] * lay["S"]
    return g


def modes(Phi, lay, dt=0.02, w_max=25.0):
    """Continuous-equivalent modes of the frame map, slowest first, each named
    by the state groups with the largest participation."""
    lam, Vr = np.linalg.eig(Phi)
    Wl = np.linalg.inv(Vr)
    grp = _groups_of(lay)
    out = []
    for k, l in enumerate(lam):
        if abs(l) < 1e-9:
            continue
        s = np.log(l.astype(complex)) / dt
        if abs(s) > w_max or s.imag < -1e-9:
            continue
        part = np.abs(Vr[:, k] * Wl[k, :])
        part = part / max(part.sum(), 1e-30)
        by = {}
        for gname, pv in zip(grp, part):
            by[gname] = by.get(gname, 0.0) + pv
        top = sorted(by.items(), key=lambda kv: -kv[1])
        wn = abs(s)
        zeta = -s.real / wn if wn > 1e-9 else 1.0
        out.append({"re": float(s.real), "im": float(s.imag), "wn": float(wn),
                    "zeta": float(zeta), "abs_lambda": float(abs(l)),
                    "t_half_or_double": (float(math.log(2) / abs(s.real))
                                         if abs(s.real) > 1e-9 else None),
                    "in": [[a, round(b, 3)] for a, b in top[:3]]})
    out.sort(key=lambda d: d["wn"])
    return out


def rho_max(cl, dt=0.02):
    Phi, _, _ = linearize(cl, 0, dt)
    return float(np.abs(np.linalg.eigvals(Phi)).max()), Phi


def margins(cl, k_hi=8.0, d_max=0.4, sync=True):
    """Gain margins (loop gain at the actuator input, all channels) and
    sensor delay margin. Values: the factor / delay at which the largest
    |lambda| first exceeds 1 (None if not within the search range)."""
    ctl = cl.ctl

    def unstable_k(k):
        ctl.k_loop = k
        try:
            r, _ = rho_max(cl)
        finally:
            ctl.k_loop = 1.0
        return r > 1.0 + 1e-6

    def bisect(lo, hi, f, n=10):
        for _ in range(n):
            mid = math.sqrt(lo * hi)
            if f(mid):
                hi = mid
            else:
                lo = mid
        return math.sqrt(lo * hi)
    gm_up = bisect(1.0, k_hi, unstable_k) if unstable_k(k_hi) else None
    gm_dn = bisect(1.0 / k_hi, 1.0, lambda k: not unstable_k(k)) if unstable_k(1.0 / k_hi) else None
    dm = None
    for d in np.arange(0.02, d_max + 1e-9, 0.02):
        c = with_sensors(cl, Sensors(1, delay=float(d), sync=sync))
        r, _ = rho_max(c)
        if r > 1.0 + 1e-6:
            dm = float(d)
            break
    return {"gain_up": gm_up, "gain_down": gm_dn, "delay_s": dm}


def analyse(cl, with_margins=True):
    Phi, z0, F0 = linearize(cl, 0)
    lay = _layout(cl)
    lam = np.linalg.eigvals(Phi)
    out = {"V": float(np.linalg.norm(cl.X[0, :3])), "kt": float(np.linalg.norm(cl.X[0, :3]) / KT),
           "residual": getattr(cl, "residual", None),
           "rho": float(np.abs(lam).max()), "modes": modes(Phi, lay),
           "tilt_deg": float(np.degrees(cl.u[0, 6:12].mean())),
           "theta_deg": float(np.degrees(cl.X[0, 7]))}
    if with_margins:
        out["margins"] = margins(cl)
    return out


# ----------------------------------------------------------------------------
SCENARIOS = {
    # name: (start, alt0, T, events builder, hold?)
    "hover": ("hover", 15.0, 60.0, lambda: [], True),
    "cruise": ("cruise", 460.0, 60.0, lambda: [], True),
    "accel": ("hover", 15.0, 170.0,
              lambda: [(2.0, lambda c: (c.pilot.issue(2.0, list(range(c.n)), "speed", 112.0),
                                        c.pilot.issue(2.0, list(range(c.n)), "alt", 460.0)))],
              False),
    "decel": ("cruise", 460.0, 180.0,
              lambda: [(2.0, lambda c: (c.pilot.issue(2.0, list(range(c.n)), "speed", 0.0),
                                        c.pilot.issue(2.0, list(range(c.n)), "alt", 15.0)))],
              False),
}


def turbulence(m, scenario="hover", intensity="moderate", n=20, seed=0, sensors="typical"):
    """Monte Carlo: n aircraft, each in its own Dryden realisation (and its
    own sensor noise), flying one scenario. intensity None = calm air.
    Returns per-aircraft metrics and their summary."""
    from ramsim.vehicle.dryden import Dryden
    start, alt0, T, evb, hold = SCENARIOS[scenario]
    sen = (Sensors.typical(n, seed=seed + 1) if sensors == "typical"
           else Sensors(n) if sensors in (None, "perfect") else sensors)
    gust = None if intensity is None else Dryden(n, intensity, seed=seed)
    cl = ClosedLoop(m, n=n, start=start, pilot_mode="autonomous", alt_m=alt0,
                    sensors=sen, gust=gust)
    h = cl.run(T, events=evb(), record=0.2)
    V, hh, phi, th = h["V"], h["h"], h["phi"], h["theta"]
    alpha = h["alpha"]
    out = {"t": h["t"]}
    dh = hh - h["hc"]
    if hold:
        out["h_err_max"] = np.abs(dh).max(0)
        out["h_err_rms"] = np.sqrt((dh ** 2).mean(0))
        out["V_err_max"] = np.abs(V - h["Vc"]).max(0)
    else:
        if scenario == "accel":
            # height given back while converting (the climb is commanded)
            run_max = np.maximum.accumulate(hh, axis=0)
            out["dip_m"] = np.where(V < 50.0, run_max - hh, 0.0).max(0)
        else:
            # sinking below the commanded height (the descent is commanded)
            out["dip_m"] = np.maximum(h["hc"] - hh, 0.0).max(0)
        out["V_final"] = V[-1]
        out["h_final"] = hh[-1]
    out["phi_max"] = np.abs(phi).max(0)
    out["theta_max"] = np.abs(th).max(0)
    wb = V > 25.0
    out["alpha_max"] = np.where(wb, alpha, -90.0).max(0)
    out["P_max_kW"] = h["P_kW"].max(0)
    out["E_kWh"] = h["P_kW"].sum(0) * 0.2 / 3600.0
    out["T_max_N"] = h["T_max"].max(0)
    out["f_rpm_max"] = h["f_rpm"].max(0)
    dep = (out["phi_max"] > 45.0) | (out["theta_max"] > 30.0)
    if hold:
        dep |= out["h_err_max"] > 30.0
    else:
        dep |= out["dip_m"] > 30.0
    out["departed"] = dep
    summ = {}
    for k, v in out.items():
        if k == "t":
            continue
        v = np.asarray(v, float)
        summ[k] = {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                   "max": float(v.max())}
    summ["departures"] = int(dep.sum())
    summ["n"] = n
    return {"per": {k: np.asarray(v).tolist() for k, v in out.items() if k != "t"},
            "summary": summ, "series": {"t": h["t"].tolist(),
                                        "h": hh.tolist(), "V": V.tolist(),
                                        "phi": phi.tolist(), "theta": th.tolist()}}
