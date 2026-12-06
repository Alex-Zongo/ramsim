"""
ramsim -- energy-coupled traffic simulation of battery-electric eVTOL operations for regional air mobility.

The supported integration surface is the CLI over files (see docs/CONTRACT.md):

    python -m ramsim.cli run --schedule s.json --network tn --out results/

This Python API exists for notebooks and same-team use. It is deliberately NOT the
cross-team contract: importing couples dependency versions between teams, and files
do not.
"""
__version__ = "0.1.0"

from ramsim.networks import load_network, available          # noqa: F401
from ramsim.schema import load as load_schedule, validate, ScheduleError  # noqa: F401

__all__ = ["load_network", "available", "load_schedule", "validate",
           "ScheduleError", "__version__"]
