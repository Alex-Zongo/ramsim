"""
Dryden turbulence, MIL-F-8785C low-altitude form, for the batched 6DoF.

Each aircraft gets its own independent realisation: three translational gust
components along the flight path (u, longitudinal), across it (v) and
vertical (w), rotated into north-east-down with the aircraft's heading and
returned as wind for `BatchSixDOF`.

Spectra (one-sided, rad/m spatial frequency, frozen field flown at V):
    u:   sigma_u^2 2L_u/pi / (1 + (L_u Omega)^2)
    v,w: sigma^2 L/pi (1 + 3 (L Omega)^2) / (1 + (L Omega)^2)^2
realised by the standard shaping filters, driven by unit white noise:
    H_u = sigma_u sqrt(2 L_u / V) / (1 + (L_u/V) s)
    H_v = sigma_v sqrt(L_v / V) (1 + sqrt3 (L_v/V) s) / (1 + (L_v/V) s)^2
Low altitude (h < 1000 ft), with h in ft:
    L_w = h,  L_u = L_v = h / (0.177 + 0.000823 h)^1.2
    sigma_w = 0.1 W20,  sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4
W20, the wind speed at 20 ft: light 15 kt, moderate 30 kt, severe 45 kt.

Limits, stated rather than hidden:
  * translational gusts only. The rotational components (p_g, q_g, r_g)
    and the gust GRADIENT across the 13 m span and the six rotors are not
    modelled: every rotor and strip sees the same gust.
  * Taylor's frozen-field hypothesis needs forward speed; below 10 m/s
    the field is flown at 10 m/s (the usual floor), so hover turbulence has
    the time scale of a 10 m/s pass through it.
  * h is clipped to 10..1000 ft for the scales and intensities.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["Dryden", "W20_KT"]

KT = 0.514444
FT = 0.3048
W20_KT = {"light": 15.0, "moderate": 30.0, "severe": 45.0}


class Dryden:
    def __init__(self, n, intensity="moderate", dt=0.02, seed=0, V_min=10.0):
        self.n, self.dt, self.V_min = n, dt, V_min
        self.W20 = (W20_KT[intensity] if isinstance(intensity, str) else float(intensity)) * KT
        self.rng = np.random.default_rng(seed)
        self.xu = np.zeros(n)
        self.xv = np.zeros((n, 2))
        self.xw = np.zeros((n, 2))
        self.started = False

    def scales(self, h_m):
        h = np.clip(np.asarray(h_m, float) / FT, 10.0, 1000.0)
        k = 0.177 + 0.000823 * h
        Lw = h * FT
        Luv = h / k ** 1.2 * FT
        sw = 0.1 * self.W20 * np.ones_like(h)
        suv = sw / k ** 0.4
        return Luv, Lw, suv, sw

    def _second(self, x, T, eta, dt):
        # x1' = x2,  x2' = (eta - x1 - 2T x2) / T^2   (exact enough: T >> dt)
        x1, x2 = x[:, 0], x[:, 1]
        a1 = x2
        a2 = (eta - x1 - 2 * T * x2) / (T * T)
        return np.stack([x1 + dt * a1, x2 + dt * a2], axis=1)

    def step(self, V, psi, h_m):
        """Advance one frame; returns (n,3) NED gust velocity."""
        dt = self.dt
        V = np.maximum(np.asarray(V, float), self.V_min)
        Luv, Lw, suv, sw = self.scales(h_m)
        Tu, Tv, Tw = Luv / V, Luv / V, Lw / V
        if not self.started:
            # start in the stationary distribution, not from calm
            self.xu = self.rng.standard_normal(self.n) / np.sqrt(2.0 * Tu)
            for x, T in ((self.xv, Tv), (self.xw, Tw)):
                for _ in range(int(6 * T.max() / dt) + 1):
                    x[:] = self._second(x, T, self.rng.standard_normal(self.n) / math.sqrt(dt), dt)
            self.started = True
        z = self.rng.standard_normal((self.n, 3))
        # u: 1/(1 + T s) on unit white noise, exact discretisation;
        # stationary variance 1/(2T)
        a = np.exp(-dt / Tu)
        self.xu = a * self.xu + np.sqrt((1.0 - a * a) / (2.0 * Tu)) * z[:, 0]
        self.xv = self._second(self.xv, Tv, z[:, 1] / math.sqrt(dt), dt)
        self.xw = self._second(self.xw, Tw, z[:, 2] / math.sqrt(dt), dt)
        ug = suv * np.sqrt(2.0 * Tu) * self.xu
        vg = suv * np.sqrt(Tv) * (self.xv[:, 0] + math.sqrt(3.0) * Tv * self.xv[:, 1])
        wg = sw * np.sqrt(Tw) * (self.xw[:, 0] + math.sqrt(3.0) * Tw * self.xw[:, 1])
        c, s_ = np.cos(psi), np.sin(psi)
        # flight-path axes (u along heading, v right, w down) -> NED
        return np.stack([c * ug - s_ * vg, s_ * ug + c * vg, wg], axis=1)
