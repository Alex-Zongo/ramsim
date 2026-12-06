"""
sensitivity_sweeps.py
=====================
One-parameter-at-a-time sensitivity sweeps on the CALIBRATED JOBY network, on
synthetic controlled demand (isolates each parameter). Emits pgfplots-ready .dat
files to docs/tikz/data/. Sweeps: reserve, flight levels (vertical separation),
capacity slack, gates, chargers, lateral separation.

SEED AVERAGING. Each sweep point is run over several demand realisations (one
schedule per seed) and reported as mean +/- standard deviation, so single-run noise
(which made the first-pass loss-of-separation curve non-monotone) does not get read
as signal. The .dat layout is  x, then (mean, sd) for every KPI.

Outputs measured against the filed schedule:
  served_frac, cancel, divert, mean/max departure delay, airborne hold, LoS,
  resolutions, resolution_rate, arrival SoC.
"""
from __future__ import annotations
import os
import numpy as np

from ramsim.build_models import build_joby
from ramsim.network_sim import (NetworkSim, SimParams, build_schedule,
                         set_operational_altitude, PowerTable, ResolutionTable)
from ramsim.networks import load_network
from ramsim.deconfliction import VertiportCapacityAwareStrategic, MVPResolver
from ramsim.vertiport import OpsParams

NETWORK = os.environ.get("SWEEP_NETWORK", "tn")
RATE = float(os.environ.get("SWEEP_RATE", "70"))
HOURS = 2.0
# Demand realisations averaged at every sweep point. Override without editing:
#   SWEEP_SEEDS=1,2,3,4,5,6 uv run python sensitivity_sweeps.py
SEEDS = [int(s) for s in os.environ.get("SWEEP_SEEDS", "1,2,3").split(",") if s.strip()]
# Where the .dat files go (so an alternate seed set need not clobber the baseline):
OUT = os.environ.get("SWEEP_OUT", "docs/tikz/data")
# Vertical structure is now swept as a BAND: n_fl and fl_step are DERIVED from
# (band, vertical separation) so the stack is always geometrically realisable.
BASE = dict(reserve=10.0, band=375.0, slack=1.5, gates=4, chargers=3, sep=600.0)

# ---- shared vehicle + tables (built once); one schedule per seed -----------
M = set_operational_altitude(build_joby("current"))
PT = PowerTable(M)
RT = ResolutionTable(M, M.ac.v_cruise)
NET = load_network(NETWORK)
LEG_KM = M.max_range_km(soc0=0.90)                       # ~150 km at baseline reserve
SCHEDS = {s: build_schedule(RATE, HOURS, LEG_KM, seed=s, multileg=False,
                            net=NET, model=M) for s in SEEDS}
print(NET.summary())
print(f"Joby range@90% {LEG_KM:.0f} km · rate {RATE:.0f}/h · seeds {SEEDS} · "
      f"{[len(SCHEDS[s]) for s in SEEDS]} flights")

COLS = ["served_frac", "cancel", "divert", "mean_delay", "max_delay",
        # `intrusions` is MEASURED separation violations; `los` counts resolver
        # FAILURES. They differ by 2-4x -- always report the former as safety.
        "intrusions", "hold", "los", "n_res", "res_rate", "soc_arr",
        # WHY conflicts went unresolved -- energy vs kinematic. The energy split is
        # the task's central claim, so it is swept alongside the aggregate LoS count.
        "los_energy", "los_kin", "los_energy_frac"]


def run_one(reserve, band, slack, gates, chargers, sep, seed):
    M.bat.reserve_min_cruise = reserve              # only affects reserve_soc (not PT)
    # fl_band_m makes NetworkSim derive (n_fl, fl_step) from the band and the
    # vertical minimum, so no sweep point asks for a stack that cannot exist.
    sp = SimParams(strategic_on=True, tactical_on=True, fl_band_m=band, dt=4.0,
                   sep_lateral_m=sep, record_tracks=False)             # unlimited fleet
    ops = OpsParams(n_gates=gates, n_chargers=chargers)
    sim = NetworkSim(M, sp, ops=ops, seed=seed, net=NET,
                     strategic=VertiportCapacityAwareStrategic(capacity_slack=slack),
                     tactical=MVPResolver(), pt=PT, rt=RT)
    res = sim.run(SCHEDS[seed], (HOURS + 0.6) * 3600.0)
    ex = sim.executed_schedule(); dem = ex[~ex.is_reposition]
    dep = dem[dem.actual_dep_s.notna()]
    n = max(len(dem), 1)
    return dict(
        served_frac=100 * (dem.status == "served").sum() / n,
        cancel=int((dem.status == "not_departed").sum()),
        divert=int(dem.status.isin(["lost", "recovered_alt"]).sum()),
        mean_delay=dep.dep_delay_s.mean() / 60.0 if len(dep) else 0.0,
        max_delay=dep.dep_delay_s.max() / 60.0 if len(dep) else 0.0,
        hold=dep.hold_min.mean() if len(dep) else 0.0,
        intrusions=int(res["n_intrusions"]),
        los=int(res["n_los"]), n_res=int(res["n_resolutions"]),
        res_rate=100 * res["resolution_rate"],
        los_energy=int(res["n_los_energy"]), los_kin=int(res["n_los_kinematic"]),
        los_energy_frac=100 * res["los_energy_frac"],
        soc_arr=100 * float(np.nanmean(dem.soc_arr.to_numpy(float)))
        if dem.soc_arr.notna().any() else float("nan"))


def run_point(cfg):
    """Run every seed at this configuration -> (mean, sd) per KPI."""
    runs = [run_one(seed=s, **cfg) for s in SEEDS]
    mean = {c: float(np.mean([r[c] for r in runs])) for c in COLS}
    sd = {c: float(np.std([r[c] for r in runs], ddof=0)) for c in COLS}
    return mean, sd


def sweep(name, xkey, xvals):
    rows = []
    for x in xvals:
        cfg = dict(BASE); cfg[xkey] = x
        mean, sd = run_point(cfg)
        rows.append((x, mean, sd))
        print(f"  {name} {xkey}={x}: served {mean['served_frac']:.0f}±{sd['served_frac']:.0f}%  "
              f"cancel {mean['cancel']:.0f}  hold {mean['hold']:.1f}m  "
              f"INTR {mean['intrusions']:.1f}±{sd['intrusions']:.1f}  LoS {mean['los']:.1f} "
              f"(energy {mean['los_energy']:.1f} / kin {mean['los_kin']:.1f})  "
              f"res {mean['n_res']:.0f}  SoC {mean['soc_arr']:.0f}%")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"sweep_{name}.dat")
    hdr = " ".join(f"{c} {c}_sd" for c in COLS)
    with open(path, "w") as f:
        f.write(f"# {xkey} {hdr}\n")
        for x, mean, sd in rows:
            vals = " ".join(f"{mean[c]:.3f} {sd[c]:.3f}" for c in COLS)
            f.write(f"{x} {vals}\n")
    print(f"  wrote {path}")


if __name__ == "__main__":
    sweep("reserve",    "reserve",  [10, 15, 20, 25])
    sweep("band",       "band",     [137, 274, 411, 685])
    sweep("slack",      "slack",    [1.0, 1.5, 2.0, 3.0])
    sweep("gates",      "gates",    [2, 3, 4, 6])
    sweep("chargers",   "chargers", [1, 2, 3, 4])
    sweep("separation", "sep",      [300, 600, 900, 1219])
    print("DONE")
