"""
_demand.py
==========
One statement of what the demand is, shared by every figure generator.

Every Tennessee and New York result in this repository is driven by
INTERNALLY GENERATED demand, not by a filed schedule. The Task 4A Tennessee
file is superseded -- it was produced without a capacity constraint and
over-files the network by about an order of magnitude -- and there is no
filed New York schedule at the densities the deconfliction study needs.

So a figure that does not say what demand produced it is not interpretable,
and `basis()` below is put into the caption of every one.
"""
from __future__ import annotations


def basis(network: str, rate: float, hours: float, seeds=1, seed0: int = 5) -> str:
    """One LaTeX sentence describing the demand behind a figure."""
    lbl = {"nyc": "New York, routed", "nyc_direct": "New York, direct",
           "tn": "Tennessee, routed", "tn_direct": "Tennessee, direct"}.get(
               network, network)
    seedtxt = (f"{seeds} seeds" if seeds > 1 else f"seed {seed0}")
    return (rf"{lbl}. Demand is generated internally: Poisson departures at "
            rf"{rate:.0f} flights/hour over {hours:.0f}\,h, {seedtxt}, uniform "
            rf"over the O-D pairs the vehicle can actually reach. Not a filed "
            r"schedule --- see \texttt{research/figures/\_demand.py}.")


def sweep_basis(network_pair: str, rates, hours: float, seeds: int) -> str:
    return (rf"{network_pair}. Demand generated internally: Poisson departures "
            rf"swept {min(rates):.0f}--{max(rates):.0f} flights/hour over "
            rf"{hours:.0f}\,h, {seeds} seeds, uniform over the reachable O-D "
            rf"pairs. Not a filed schedule.")
