"""
Wind for the network simulation: directional, altitude-varying, and stochastic.

WHAT THIS REPLACES. `SimParams.headwind_margin_ms` is a SIZING MARGIN -- a scalar
penalty applied to every leg regardless of heading, which is how Hartman, Hartman
& Foster (AIAA 2023-0548) size NASA's UAM reference vehicles with "a 10-knot
headwind during each cruise segment". That is the right thing for sizing and the
wrong thing for operations: a real wind penalises a leg and HELPS its return, so a
scalar margin cannot tell you whether a network is robust to wind, only that every
flight costs more.

WHAT A REALISATION IS. One draw of (mean speed, mean direction) for the day, plus
a gust process along the flight. Sweeping over realisations is how to get a
distribution of operational outcomes; sweeping over simulation seeds is not,
because a filed schedule is deterministic and the seed changes nothing.

MODEL
-----
Mean wind      speed from a Weibull distribution (the standard model for surface
               and low-level wind speed), direction uniform unless a prevailing
               direction is given, in which case it is von Mises about it.
Shear          speed grows with altitude as a power law, exponent 1/7 over a 10 m
               reference height -- the usual engineering approximation for the
               atmospheric boundary layer.
Gusts          an Ornstein-Uhlenbeck perturbation on both components, so gusts are
               correlated in time rather than white noise, with a turbulence
               intensity set as a fraction of the mean.

NOT MODELLED: terrain effects, thermals, wind veer with altitude, frontal passage,
microbursts. This is a steady wind with correlated turbulence, which is enough to
ask whether the operation is robust to wind and not enough to certify anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

REF_HEIGHT_M = 10.0
SHEAR_EXPONENT = 1.0 / 7.0


@dataclass
class WindParams:
    """One wind climate, from which realisations are drawn."""
    mean_speed_ms: float = 5.0        # Weibull scale at the reference height
    weibull_k: float = 2.0            # shape; 2.0 is Rayleigh, the usual default
    prevailing_deg: Optional[float] = None   # direction the wind blows TOWARD
    direction_concentration: float = 2.0     # von Mises kappa; 0 = uniform
    turbulence_intensity: float = 0.12       # gust sigma as a fraction of mean
    gust_timescale_s: float = 60.0           # OU correlation time
    shear: bool = True


@dataclass
class WindField:
    """A single realisation. Deterministic given its seed."""
    params: WindParams = field(default_factory=WindParams)
    seed: int = 0
    dt: float = 4.0

    def __post_init__(self):
        p = self.params
        rng = np.random.default_rng(self.seed)
        self.rng = rng
        self.speed_ref = float(rng.weibull(p.weibull_k) * p.mean_speed_ms)
        if p.prevailing_deg is None or p.direction_concentration <= 0.0:
            self.direction = float(rng.uniform(0.0, 2.0 * math.pi))
        else:
            self.direction = float(rng.vonmises(math.radians(p.prevailing_deg),
                                                p.direction_concentration))
        # OU gust state, shared across the network (one air mass)
        self._gx = 0.0
        self._gy = 0.0
        self._sigma = p.turbulence_intensity * max(self.speed_ref, 1e-6)

    def step(self, dt: float) -> None:
        """Advance the gust process once per simulation step."""
        p = self.params
        if self._sigma <= 0.0:
            return
        theta = dt / max(p.gust_timescale_s, 1e-6)
        a = math.exp(-theta)
        b = self._sigma * math.sqrt(max(1.0 - a * a, 0.0))
        self._gx = a * self._gx + b * float(self.rng.standard_normal())
        self._gy = a * self._gy + b * float(self.rng.standard_normal())

    def vector(self, z_agl: float) -> tuple:
        """Wind vector (wx, wy) [m/s] at this height, blowing TOWARD `direction`."""
        s = self.speed_ref
        if self.params.shear:
            s *= (max(z_agl, REF_HEIGHT_M) / REF_HEIGHT_M) ** SHEAR_EXPONENT
        return (s * math.cos(self.direction) + self._gx,
                s * math.sin(self.direction) + self._gy)

    def summary(self) -> dict:
        return dict(seed=self.seed,
                    speed_ref_ms=self.speed_ref,
                    speed_ref_kt=self.speed_ref / 0.514444,
                    direction_deg=math.degrees(self.direction) % 360.0,
                    turbulence_sigma_ms=self._sigma)


def airspeed_for_ground_speed(gs: float, course: float,
                              wx: float, wy: float) -> float:
    """True airspeed needed to make good `gs` along `course` [m/s].

    The inverse of `ground_speed`, and the function any speed-control law
    actually needs: metering is posed over the ground (be at the fix at this
    time) but commanded in the air (fly this indicated speed). Inverting

        GS = sqrt(V^2 - w_cross^2) + w_along

    gives

        V  = sqrt((GS - w_along)^2 + w_cross^2)

    Setting airspeed directly to a required ground speed -- which is what the
    first cut of the STA control did -- is wrong by the whole along-course wind:
    into a 20 kt headwind it commands 20 kt too slow and the aircraft arrives
    late having been told to hurry.
    """
    ch, sh = math.cos(course), math.sin(course)
    w_along = wx * ch + wy * sh
    w_cross = -wx * sh + wy * ch
    need = gs - w_along
    if need <= 0.0:
        # the tailwind alone already exceeds the required ground speed; the
        # slowest flyable airspeed is the best the aircraft can do
        return 0.0
    return math.hypot(need, w_cross)


def ground_speed(v_air: float, course: float, wx: float, wy: float) -> float:
    """Ground speed achievable along `course` at true airspeed `v_air`.

    The wind triangle. The aircraft crabs so that its ground track stays on the
    course: the cross-course wind is cancelled by heading into it, which costs
    airspeed along the course, and the along-course wind then adds directly.

        w_along = W . course_hat          w_cross = W x course_hat
        GS      = sqrt(V^2 - w_cross^2) + w_along

    If the cross-wind exceeds the airspeed the course cannot be held at all; we
    return a small positive value so the caller degrades rather than divides by
    zero. That case means the aircraft is weathercocked and should divert, which
    is a decision for the simulation, not for this helper.
    """
    ch, sh = math.cos(course), math.sin(course)
    w_along = wx * ch + wy * sh
    w_cross = -wx * sh + wy * ch
    inside = v_air * v_air - w_cross * w_cross
    if inside <= 0.0:
        return 0.1
    return max(math.sqrt(inside) + w_along, 0.1)
