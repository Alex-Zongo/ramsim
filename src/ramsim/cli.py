"""
ramsim_cli.py
=============
THE integration surface for other teams (see docs/CONTRACT.md).

    uv run python ramsim_cli.py run --schedule schedule_sample_tn_1.json \
        --network tn --vehicle joby --out results/

Input is the schedule format of docs/CONTRACT.md. Output is the five files the
contract promises, including `config_used.yaml` -- which is shipped with every run
because no number here is meaningful without the assumptions that produced it. The
separation minimum alone moves the conflict count ~10x across its defensible range
while leaving service untouched, so a conflict rate quoted on its own is not a result.

Everything crosses the team boundary as FILES. A Python import is available but is
deliberately not the contract: importing couples dependency versions between teams,
and this project has already been bitten by exactly that (traffic <= 2.13 cannot be
imported at all under pandas >= 3.0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

CONTRACT_VERSION = "ramsim/0.1"

# Tactical resolvers. `bluesky` (default) is the faithful cooperative velocity-vector
# MVP; `lateral` is the reduced single-ship offset resolver kept for comparison.
def _tactical(kind):
    # plain import: __import__("deconfliction") was a refactor leftover that the
    # import rewrite could not see, because it sat inside a string literal
    from ramsim import deconfliction as D
    return {"bluesky": D.BlueSkyMVP, "lateral": D.MVPResolver,
            "rightofway": D.RightOfWayMVP}[kind]()


_TACTICAL = {"bluesky": None, "lateral": None, "rightofway": None}  # argparse choices


def cmd_validate(args):
    """Check a schedule against the contract without running anything."""
    from ramsim.networks import load_network
    from ramsim.schema import load, ScheduleError
    codes = set(load_network(args.network).codes)
    try:
        agents, n_seg, warns = load(args.schedule, codes=codes)
    except ScheduleError as e:
        print(f"REJECTED {args.schedule}\n{e}", file=sys.stderr)
        return 1
    print(f"OK  {args.schedule}: {len(agents)} agents, {n_seg} segments, "
          f"network '{args.network}'")
    for w in warns[:10]:
        print("  warn:", w)
    if len(warns) > 10:
        print(f"  ... and {len(warns) - 10} more warnings")
    return 0


def cmd_run(args):
    from ramsim.networks import load_network
    from ramsim.schema import load, ScheduleError
    import ramsim.export_schedule as ex

    net = load_network(args.network)
    codes = set(net.codes)
    # VALIDATE FIRST. A malformed schedule is rejected loudly rather than producing a
    # plausible-looking service rate computed over a silently reduced denominator.
    try:
        agents, n_seg, warns = load(args.schedule, codes=codes)
    except ScheduleError as e:
        print(f"REJECTED {args.schedule}\n{e}", file=sys.stderr)
        return 1
    print(f"[input] {args.schedule}: {len(agents)} agents, {n_seg} segments "
          f"| network '{args.network}' ({len(codes)} vertiports)")
    for w in warns[:5]:
        print("  warn:", w)

    os.makedirs(args.out, exist_ok=True)
    wind = None
    if args.wind_mean_kt > 0:
        from ramsim.wind import WindParams, WindField
        wind = WindField(params=WindParams(
            mean_speed_ms=args.wind_mean_kt * 0.514444,
            prevailing_deg=args.wind_dir_deg,
            direction_concentration=args.wind_dir_concentration,
            turbulence_intensity=args.wind_turbulence), seed=args.wind_seed)

    sim, res = ex.run(args.schedule, vehicle=args.vehicle, dt=args.dt,
                      levels=args.levels, reposition=not args.no_reposition,
                      strategic=args.strategic,
                      max_ground_delay_min=args.max_ground_delay_min,
                      tactical=_tactical(args.tactical), net=net, wind=wind,
                      headwind_margin_ms=args.headwind_margin_kt * 0.514444)
    ex.export(sim, res, args.out)               # executed_schedule + vertiport_* + figures

    # kpis.json -- network totals, with the safety metric named explicitly
    kpis = {k: (float(v) if isinstance(v, (int, float)) else v)
            for k, v in res.items() if not isinstance(v, (list, dict))}
    kpis["_schema"] = CONTRACT_VERSION
    kpis["_safety_metric"] = ("n_intrusions = MEASURED separation violations "
                              "(distinct aircraft pairs). n_los counts resolver "
                              "FAILURES and is NOT the safety number.")
    with open(os.path.join(args.out, "kpis.json"), "w") as f:
        json.dump(kpis, f, indent=2, sort_keys=True)

    # config_used.yaml -- every assumption, shipped with the result
    import yaml
    cfg = {"_schema": CONTRACT_VERSION,
           "schedule": os.path.abspath(args.schedule),
           "network": args.network,
           "vehicle": args.vehicle,
           "strategic": args.strategic,
           "wind_mean_kt": args.wind_mean_kt, "wind_seed": args.wind_seed,
           "wind_dir_deg": args.wind_dir_deg,
           "wind_realisation": (wind.summary() if wind is not None else None),
           "headwind_margin_kt": args.headwind_margin_kt,
           "tactical": type(sim.tactical).__name__,
           "sim_params": {k: v for k, v in asdict(sim.sp).items()
                          if isinstance(v, (int, float, bool, str, type(None)))},
           "ops_defaults": {k: v for k, v in asdict(sim.ops).items()
                            if isinstance(v, (int, float, bool, str, type(None)))},
           "vertiports": {c: {"n_fato": net.ops_for(c).n_fato,
                              "n_gates": net.ops_for(c).n_gates,
                              "n_chargers": net.ops_for(c).n_chargers}
                          for c in net.codes}}
    with open(os.path.join(args.out, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"\n[output] {args.out}/")
    for fn in sorted(os.listdir(args.out)):
        print(f"    {fn}")
    print(f"\n  SAFETY: {int(res.get('n_intrusions', 0))} measured separation "
          f"violations (n_intrusions). n_los={int(res.get('n_los', 0))} counts "
          f"resolver failures and is not the safety number.")
    return 0


def main():
    ap = argparse.ArgumentParser(prog="ramsim", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("validate", cmd_validate)):
        p = sub.add_parser(name)
        p.add_argument("--schedule", required=True, help="schedule JSON (docs/CONTRACT.md)")
        p.add_argument("--network", default="tn",
                       help="tn | tn_direct | nyc | nyc_direct | path to a "
                            "YAML. The _direct twins are the same network and "
                            "airspace with the route structure removed; run a "
                            "schedule against both to price the routing")
        p.set_defaults(func=fn)
        if name == "run":
            p.add_argument("--out", default="results")
            p.add_argument("--vehicle", default="joby")
            p.add_argument("--dt", type=float, default=4.0)
            p.add_argument("--levels", type=int, default=3)
            from ramsim.export_schedule import _STRATEGIC
            p.add_argument("--strategic", default="rbs",
                           choices=list(_STRATEGIC),
                           help="terminal (reactive meter) | rbs (NASA RS "
                                "slots) | scm2 (RS + metering of the merges "
                                "the route structure creates) | none")
            p.add_argument("--tactical", default="rightofway",
                           choices=list(_TACTICAL))
            p.add_argument("--max-ground-delay-min", type=float, default=30.0)
            p.add_argument("--no-reposition", action="store_true")
            # --- wind -------------------------------------------------------
            # A wind REALISATION, not a seed. The filed schedule is deterministic,
            # so repeating a run with a different --seed changes nothing; what
            # varies an outcome is the weather. Sweep --wind-seed.
            p.add_argument("--wind-mean-kt", type=float, default=0.0,
                           help="Weibull scale of the wind speed at 10 m [kt]. "
                                "0 disables wind entirely.")
            p.add_argument("--wind-seed", type=int, default=0,
                           help="wind realisation to draw; sweep this, not --seed")
            p.add_argument("--wind-dir-deg", type=float, default=None,
                           help="prevailing direction the wind blows TOWARD [deg]; "
                                "omitted means uniformly random")
            p.add_argument("--wind-dir-concentration", type=float, default=2.0,
                           help="von Mises kappa about the prevailing direction")
            p.add_argument("--wind-turbulence", type=float, default=0.12,
                           help="gust sigma as a fraction of the mean speed")
            p.add_argument("--headwind-margin-kt", type=float, default=0.0,
                           help="SIZING margin instead of a wind field: a scalar "
                                "penalty on every leg regardless of heading "
                                "(AIAA 2023-0548 uses 10 kt). Not a wind.")
    args = ap.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
