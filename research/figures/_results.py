"""Locating a results directory, and saying something useful when it is absent.

The `results_*` directories are OUTPUTS: they are produced by `ramsim run` and
are not tracked in git, because they are large, regenerable, and go stale the
moment the simulator changes. A figure script that consumes one therefore has
to cope with it not being there yet -- and the unhelpful version of coping is a
FileNotFoundError traceback pointing at a CSV, which tells a newcomer nothing
about which command would have produced it.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# results directory -> the command that regenerates it
REGENERATE = {
    # NOTE: the Tennessee reference schedule is superseded -- it was generated
    # without a capacity constraint and files far more than the network can
    # absorb. It still rebuilds this directory; it is not a service-rate basis.
    # See README, "Input 1".
    "results_4a": "ramsim run --schedule examples/schedule_sample_tn_1.json "
                  "--network tn --vehicle joby --out results_4a/",
    "results_nyc": "ramsim run --schedule examples/schedule_nyc.json "
                   "--network nyc --vehicle joby --out results_nyc/",
    "results_nyc_tput": "ramsim run --schedule "
                        "examples/schedule_NY_1_vertiport-throughput_converted.json "
                        "--network nyc --vehicle joby --out results_nyc_tput/",
    "results_power_trace": "python research/figures/make_power_traces.py nyc "
                           "<schedule> 4",
}


def require(name: str, *files: str) -> str:
    """Absolute path to a results directory, or exit with the command to make it.

    `files` are names that must exist inside it; a directory left half-written
    by an interrupted run is as unusable as a missing one.
    """
    path = name if os.path.isabs(name) else os.path.join(ROOT, name)
    missing = [f for f in files
               if not os.path.exists(os.path.join(path, f))]
    if os.path.isdir(path) and not missing:
        return path

    key = os.path.basename(path.rstrip("/"))
    cmd = REGENERATE.get(key)
    what = (f"{key}/ does not exist" if not os.path.isdir(path)
            else f"{key}/ is missing {', '.join(missing)}")
    sys.exit(
        f"\n{what}.\n\n"
        f"The results_* directories are simulator OUTPUT and are not tracked in\n"
        f"git -- they are regenerable and go stale as soon as the simulator\n"
        f"changes, so they are produced rather than shipped.\n\n"
        + (f"Regenerate it with:\n\n    {cmd}\n" if cmd else
           "Produce it with `ramsim run --out <dir>`.\n"))
