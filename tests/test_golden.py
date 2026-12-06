"""
Golden-output regression tests.

PURPOSE. The package restructure moves every module and rewrites ~100 imports.
A refactor that compiles is not a refactor that is correct -- the failure mode is
a silently different number, not an ImportError. These tests pin the KPIs of a
small deterministic scenario so the move can be proven number-neutral.

Regenerate the baseline deliberately (and only when a change is MEANT to move the
numbers), with an explanation in the commit message:

    uv run python tests/test_golden.py --update
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# path handling lives in conftest.py so the suite runs against the INSTALLED
# package when there is one; the __main__ block below re-applies it for a direct
# `python tests/test_golden.py` invocation, which does not load conftest.
GOLDEN = os.path.join(HERE, "golden_kpis.json")

# KPIs pinned. Deliberately includes both safety metrics: n_intrusions (measured
# separation violations) and n_los (resolver failures), because they move
# independently and a change that alters only one is a change worth noticing.
#
# The second group covers the terminal-area machinery, which the first group is
# blind to: mean_hold_s averages over every flight (most of which never hold) and
# soc_arr_mean is taken at touchdown, so a refactor could break the stack clamp,
# the reserve accounting or the forced exit from the pattern and still match the
# first group exactly. n_held/hold_mean_min/hold_max_min are the holding actually
# flown (conditional on having held, so they do not dilute); hold_pack_frac is
# the share of the usable pack a holder spends going nowhere; n_hold_exhausted
# and n_reserve_breach are the two reserve outcomes; tma_depth_max is how far
# past its declared level structure the busiest stack was driven, which is the
# only guard on the stack clamp.
PINNED = ["n_flights", "n_done", "n_diverted", "n_intrusions", "n_los",
          "n_los_pairs", "n_resolutions", "n_los_energy", "n_los_kinematic",
          "mean_ground_delay_s", "mean_hold_s", "soc_arr_mean",
          "n_held", "hold_mean_min", "hold_max_min", "hold_pack_frac",
          "n_hold_exhausted", "n_reserve_breach", "tma_depth_max"]
TOL = 1e-6


def scenario(network="tn", rate=70.0, hours=1.0, seed=7):
    """A small, fully deterministic run. Short on purpose: this must be fast
    enough that nobody is tempted to skip it."""
    from ramsim.build_models import build_joby
    from ramsim.networks import load_network
    from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                             set_operational_altitude)
    from ramsim.deconfliction import TerminalAwareStrategic, BlueSkyMVP

    m = set_operational_altitude(build_joby("current"))
    net = load_network(network)
    leg = m.max_range_km(soc0=0.90)
    # Filter the demand on the distance actually FLOWN. Without routed=True the
    # range check measures great circles while the aircraft fly the published
    # routes, which on Tennessee are 1.19x longer -- the scenario then fills
    # itself with legs that run out of energy en route and the test measures
    # that mistake instead of the simulator. See README, "Input 2".
    sched = build_schedule(rate, hours, leg, seed=seed, net=net, model=m,
                           routed=bool(getattr(net, "routes", None)))
    sim = NetworkSim(m, SimParams(dt=4.0, fl_band_m=375.0, record_tracks=False),
                     seed=seed, net=net,
                     strategic=TerminalAwareStrategic(1.5),
                     tactical=BlueSkyMVP(coop=0.5))
    res = sim.run(sched, (hours + 0.6) * 3600.0)
    out = {}
    for k in PINNED:
        v = res.get(k)
        out[k] = None if v is None else float(v)
    out["_n_legs_filed"] = float(len(sched))
    return out


def collect():
    # Demand is set high enough that BOTH networks actually generate conflicts and
    # resolutions. A quiet scenario passes this test no matter what the resolver
    # does, which would make it worthless as a regression guard.
    return {"tn": scenario("tn", 70.0, 1.0, 7),
            "nyc": scenario("nyc", 90.0, 1.0, 7)}


def test_golden_kpis():
    """Every pinned KPI must match the stored baseline exactly."""
    assert os.path.exists(GOLDEN), "run tests/test_golden.py --update first"
    with open(GOLDEN) as f:
        want = json.load(f)
    got = collect()
    diffs = []
    for net in sorted(want):
        for k, wv in want[net].items():
            gv = got.get(net, {}).get(k)
            if wv is None or gv is None:
                if wv != gv:
                    diffs.append(f"{net}.{k}: {wv} -> {gv}")
            elif abs(gv - wv) > TOL:
                diffs.append(f"{net}.{k}: {wv} -> {gv}")
    assert not diffs, "KPIs changed:\n  " + "\n  ".join(diffs)


def test_schedule_validator_accepts_reference():
    from ramsim.networks import load_network
    from ramsim.schema import load
    codes = set(load_network("tn").codes)
    agents, n_seg, _ = load(os.path.join(ROOT, "examples", "schedule_sample_tn_1.json"),
                            codes=codes)
    assert len(agents) == 254 and n_seg == 691


def test_schedule_validator_rejects_chain_break():
    from ramsim.schema import validate, ScheduleError
    bad = [{"agent_id": 0, "segments": [
        {"segment": 1, "origin": "A", "destination": "B",
         "departure_time": 0, "arrival_time": 10, "people_transported": 4},
        {"segment": 2, "origin": "C", "destination": "D",
         "departure_time": 20, "arrival_time": 30, "people_transported": 4}]}]
    try:
        validate(bad, codes={"A", "B", "C", "D"})
    except ScheduleError as e:
        assert "chain break" in str(e)
    else:
        raise AssertionError("a chain break must be rejected")


def test_networks_load():
    from ramsim.networks import load_network, available
    assert {"tn", "nyc"} <= set(available())
    tn, nyc = load_network("tn"), load_network("nyc")
    assert len(tn) == 10 and len(nyc) == 7
    # per-vertiport capacity really is per-vertiport (DTM is sourced, others default)
    assert nyc.ops_for("DTM").n_gates == 13
    assert nyc.ops_for("JFK").n_gates == 4


def test_flight_levels_are_geometrically_consistent():
    """Levels may never sit closer than the vertical separation minimum."""
    from ramsim.network_sim import SimParams, derive_levels
    sp = SimParams()
    assert sp.fl_step_m >= sp.sep_vertical_m
    n, step = derive_levels(375.0, 137.0)
    assert (n, step) == (3, 137.0)


if __name__ == "__main__":
    try:
        import ramsim  # noqa: F401
    except ModuleNotFoundError:
        sys.path.insert(0, os.path.join(ROOT, "src"))
    if "--update" in sys.argv:
        data = collect()
        with open(GOLDEN, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        print(f"wrote {GOLDEN}")
        for net, kv in data.items():
            print(f"  [{net}] " + "  ".join(f"{k}={v}" for k, v in kv.items()
                                            if k in ("n_done", "n_intrusions",
                                                     "n_los", "n_resolutions",
                                                     "n_held", "hold_mean_min",
                                                     "n_hold_exhausted",
                                                     "n_reserve_breach",
                                                     "tma_depth_max")))
    else:
        test_golden_kpis(); test_schedule_validator_accepts_reference()
        test_schedule_validator_rejects_chain_break(); test_networks_load()
        test_flight_levels_are_geometrically_consistent()
        print("all golden tests pass")
