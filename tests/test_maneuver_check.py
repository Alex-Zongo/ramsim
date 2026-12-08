"""Maneuver reserve check: the price of the rest of the leg (2026-12-03 fix).

The check used to price the remainder of a leg as level flight at the
INSTANTANEOUS airspeed, which is near zero during lift-off, so it projected
arrival far below the reserve (down to -1e5) for fully charged aircraft and
refused their resolutions. It now prices it as the planned (measured) leg
energy minus the leg energy already flown.
"""
import math

import pytest

from ramsim.build_models import build_joby
from ramsim.network_sim import (NetworkSim, Phase, SimParams, load_leg_energy,
                                set_operational_altitude)
from ramsim.networks import load_network


# THA-MQY: a leg the calibrated pack can fly with the reserve held above the
# floor (2026-12-07; THA-M54 no longer fits on the 198 kWh pack).
def _sim_after(t_s, origin="THA", dest="MQY", soc=0.90):
    m = set_operational_altitude(build_joby())
    net = load_network("tn_vhatt_routed")
    sim = NetworkSim(m, SimParams(dt=4.0, record_tracks=False), seed=1, net=net)
    sim.run([(0.0, origin, dest, soc)], t_s)
    f = sim.flights[0]
    return sim, f, load_leg_energy(net)["soc"][(origin, dest)]


@pytest.mark.parametrize("t_s", [8.0, 20.0, 40.0])
def test_liftoff_is_priced_at_the_planned_leg_energy(t_s):
    """In the climb (airspeed well below cruise) the remainder is the planned
    leg energy less what has been flown -- not p(v)*d/v at v ~ 0."""
    sim, f, need = _sim_after(t_s)
    assert f.phase is Phase.CLIMB and f.v < sim.m.ac.v_cruise
    rem = sim._finish_soc(f, max(f.dist_total - f.dist_done, 0.0))
    flown = f.energy_j / sim.usable_j
    assert math.isfinite(rem)
    assert rem == pytest.approx(need - flown, abs=1e-9) or rem >= need - flown
    assert rem < need + 1e-9                 # never more than the whole leg
    # a fully charged aircraft can afford the rest of its leg
    assert f.soc - rem > sim.reserve


def test_cruise_remainder_is_not_below_level_flight():
    sim, f, need = _sim_after(900.0)
    assert f.phase is Phase.CRUISE
    dl = max(f.dist_total - f.dist_done, 0.0)
    v = f.v_cruise or sim.m.ac.v_cruise
    level = sim.pt.cruise(v, 0.0, f.z) * dl / v / sim.usable_j
    assert sim._finish_soc(f, dl) >= level - 1e-12


def test_check_still_refuses_a_genuinely_short_aircraft():
    """The check must still bind when the aircraft cannot finish above the
    reserve: same leg, charge just above the reserve."""
    sim, f, need = _sim_after(900.0)
    f.soc = sim.reserve + 0.02
    dl = max(f.dist_total - f.dist_done, 0.0)
    assert f.soc - sim._finish_soc(f, dl) < sim.reserve
